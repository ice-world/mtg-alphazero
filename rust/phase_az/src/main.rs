//! `phase-az`: Native Rust V10 Hybrid Self-Play, Deep O(1)-Fork MCTS, Teacher Collector,
//! Duplicate Swap-Sides Arena, and Throughput Benchmark CLI on top of `phase.rs`.

#![recursion_limit = "512"]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};
use engine::database::CardDatabase;
use engine::game::engine::apply_interaction;
use engine::types::game_state::WaitingFor;
use engine::types::player::PlayerId;
use phase_ai::auto_play::eligible_ai_decision;
use phase_ai::config::{create_config_for_players, Platform};
use phase_ai::search::choose_action_with_issued_contract;
use phase_ai::session::AiSession;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use phase_az::arena::{run_paired_arena, ArenaBaseline, ArenaConfig};
use phase_az::decks::{build_match_state, load_dck_file, LoadedDeck};
use phase_az::features::OracleTextTable;
use phase_az::mcts::MctsConfig;
use phase_az::onnx_eval::{OnnxV9Evaluator, OrtDevice, UniformEvaluator};
use phase_az::reanalyze::{
    run_reanalyze, ReanalyzeConfig, DEFAULT_REANALYZE_MAX_SEARCHES_PER_GAME,
    DEFAULT_REANALYZE_ROLLOUT_TEMP, DEFAULT_REANALYZE_UNCERTAINTY_THRESHOLD,
};
use phase_az::selfplay::{
    parse_difficulty, play_single_game, run_hybrid_selfplay, run_teacher_collection,
    HybridSelfPlayConfig, SeatPolicy, SingleGameConfig, TeacherConfig,
};
use phase_az::trajectory::TrajFormat;
use phase_az::types::PolicyEvaluator;

#[derive(Parser)]
#[command(
    name = "phase-az",
    version,
    about = "V10 Native Rust AlphaZero Hybrid Self-Play, Deep O(1)-Fork MCTS & Duplicate Arena"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Benchmark full-game throughput and O(1) `GameState::clone()` latency.
    Bench {
        /// Path to `card-data.json` or directory containing it.
        #[arg(long)]
        card_data: PathBuf,
        /// Directory containing `.dck` deck files.
        #[arg(long)]
        decks_dir: PathBuf,
        /// Optional comma-separated deck names (defaults to all `.dck` files in `--decks-dir`).
        #[arg(long)]
        decks: Option<String>,
        /// Number of benchmark games to play.
        #[arg(long, default_value_t = 40)]
        games: usize,
        /// Number of rayon worker threads (16 MiB stack each).
        #[arg(long, default_value_t = 2)]
        workers: usize,
        /// Players per game (2 for 1v1 constructed, 4 for Commander).
        #[arg(long, default_value_t = 2)]
        num_players: usize,
        /// Enable Commander format rules (40 life, command zone).
        #[arg(long, default_value_t = false)]
        commander: bool,
        /// PhaseAI difficulty when `--model` is not supplied.
        #[arg(long, default_value = "medium")]
        difficulty: String,
        /// Optional ONNX model manifest JSON (or `uniform`) to benchmark neural inference.
        #[arg(long)]
        model: Option<String>,
        /// Optional path to Oracle text embedding JSON table.
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        /// Optional explicit path to `libonnxruntime.so`.
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        /// Number of `GameState::clone()` iterations for microbenchmark.
        #[arg(long, default_value_t = 50_000)]
        clone_iters: usize,
        /// RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 4000)]
        action_cap: usize,
        #[arg(long, default_value_t = 60)]
        turn_cap: u32,
        #[arg(long, default_value_t = 120)]
        game_timeout_sec: u64,
    },

    /// Stage 0: Collect blazing-fast `PhaseAI` vs `PhaseAI` teacher corpus (`trajectories.jsonl.gz`).
    Teacher {
        #[arg(long)]
        card_data: PathBuf,
        #[arg(long)]
        decks_dir: PathBuf,
        /// Comma-separated deck names (omit to use all `.dck` files in `--decks-dir`).
        #[arg(long)]
        decks: Option<String>,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 100)]
        num_games: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        #[arg(long, default_value = "very_hard")]
        difficulty: String,
        #[arg(long, default_value_t = 2)]
        num_players: usize,
        #[arg(long, default_value_t = false)]
        commander: bool,
        #[arg(long, default_value_t = 1.0)]
        priority_rate: f32,
        #[arg(long, default_value_t = 1.0)]
        combat_rate: f32,
        #[arg(long, default_value_t = 4000)]
        action_cap: usize,
        #[arg(long, default_value_t = 60)]
        turn_cap: u32,
        #[arg(long, default_value_t = 120)]
        game_timeout_sec: u64,
    },

    /// V10 Hybrid Self-Play: Searchless (Entropy-Adaptive Temp) + Deep O(1)-Fork MCTS + PFSP Pool.
    Selfplay {
        #[arg(long)]
        card_data: PathBuf,
        #[arg(long)]
        decks_dir: PathBuf,
        /// Comma-separated deck names (omit to use all `.dck` files in `--decks-dir`).
        #[arg(long)]
        decks: Option<String>,
        /// Path to candidate ONNX manifest JSON (or `uniform`).
        #[arg(long)]
        model: String,
        #[arg(long)]
        out_dir: PathBuf,
        /// Number of Searchless games (zero search, entropy-adaptive temperature).
        #[arg(long, default_value_t = 64)]
        searchless_games: usize,
        /// Number of Deep O(1)-Fork Gumbel MCTS games.
        #[arg(long, default_value_t = 16)]
        mcts_games: usize,
        #[arg(long, default_value_t = 128)]
        mcts_sims: usize,
        /// V11.2 KataGo Playout-Cap fast-search simulation budget (`0` = disabled).
        #[arg(long, default_value_t = 0)]
        mcts_fast_sims: usize,
        /// V11.2 KataGo Playout-Cap probability of running a full MCTS search (`1.0` = always full).
        #[arg(long, default_value_t = 1.0)]
        mcts_full_prob: f32,
        #[arg(long, default_value_t = 12)]
        mcts_depth: usize,
        #[arg(long, default_value_t = 10)]
        mcts_top_m: usize,
        #[arg(long, default_value_t = 24.0)]
        mcts_c_visit: f32,
        #[arg(long, default_value_t = 0.25)]
        mcts_c_scale: f32,
        #[arg(long, default_value_t = 3000)]
        mcts_time_budget_ms: u64,
        /// Disable Gumbel MCTS root min-max Q-value normalization (enabled by default in V10.3).
        #[arg(long, default_value_t = false)]
        no_mcts_min_max_norm: bool,
        /// Minimum Q-value span denominator for Gumbel MCTS min-max normalization.
        #[arg(long, default_value_t = 0.18)]
        mcts_sigma_min_span: f32,
        #[arg(long, default_value_t = 4)]
        determinize_every: usize,
        /// V12: Weight IS-MCTS opponent determinizations with root neural belief predictions.
        #[arg(long, default_value_t = false)]
        belief_determinize: bool,
        /// V12: Number of candidate public-only determinizations scored per refresh.
        #[arg(long, default_value_t = 4)]
        belief_det_candidates: usize,
        /// V12: Softmax temperature for belief-weighted determinization selection.
        #[arg(long, default_value_t = 0.5)]
        belief_det_temp: f32,
        /// V12: Stochastic Horizon Annealing (SHA) simulation budget jitter in [0.0, 0.5] (training selfplay ONLY).
        #[arg(long, default_value_t = 0.0)]
        mcts_sha_jitter: f32,
        /// V12: Intra-tree Virtual-Loss leaf evaluation batch size (`1` = exact sequential parity).
        #[arg(long, default_value_t = 1)]
        mcts_leaf_batch: usize,
        /// V13: Multi-world belief-averaged root IS-MCTS world count (`1` = V12 behavior; V13 uses `3`).
        #[arg(long, default_value_t = 1)]
        mcts_belief_worlds: usize,
        /// V13: Positive counterfactual regret-matching blend weight at root in `[0.0, 0.5]` (`0.0` = disabled; V13 uses `0.25`).
        #[arg(long, default_value_t = 0.0)]
        mcts_root_regret_mix: f32,
        /// V13: Uncertainty-triggered Playout-Cap MCTS scaling weight `alpha` (`0.0` = V12 entropy-tilted; V13 uses `1.0`).
        #[arg(long, default_value_t = 0.0)]
        uncertainty_search_alpha: f32,
        #[arg(long, default_value_t = 0.15)]
        temp_min: f32,
        #[arg(long, default_value_t = 1.0)]
        temp_max: f32,
        /// V10.3 GRPO same-seed rollout group size for the Searchless track (`1` = disabled).
        #[arg(long, default_value_t = 1)]
        grpo_group_size: usize,
        /// V10.3 probability of sampling a 1v1 mirror match (`[d, d]`) when `num_players == 2`.
        #[arg(long, default_value_t = 0.0)]
        mirror_prob: f32,
        /// V10.3 optional comma-separated positive deck sampling weights matching `--decks` length.
        #[arg(long)]
        deck_weights: Option<String>,
        /// V10.3 unbiased epsilon-uniform exploration on minor sub-surfaces during training rollouts.
        #[arg(long, default_value_t = 0.0)]
        subsurface_eps: f32,
        /// V11 VinePPO fraction of Searchless games selected (by deterministic hash) for counterfactual branching.
        #[arg(long, default_value_t = 0.0)]
        vine_game_frac: f32,
        /// V11 VinePPO max highest-entropy fork states branched per selected Searchless game.
        #[arg(long, default_value_t = 2)]
        vine_forks_per_game: usize,
        /// V11 VinePPO max distinct candidate actions rolled out per fork state.
        #[arg(long, default_value_t = 3)]
        vine_branches: usize,
        /// V11.2 VinePPO turn horizon before bootstrapping with the NN Value head (`0` = play to completion).
        #[arg(long, default_value_t = 0)]
        vine_max_turns: u32,
        /// V11.2 VinePPO number of CRN rollout streams averaged per counterfactual fork (clamped `>= 1`).
        #[arg(long, default_value_t = 1)]
        vine_rollouts: usize,
        /// V11.2 VinePPO Boltzmann temperature for constructing target distribution `vine_pi`.
        #[arg(long, default_value_t = 0.25)]
        vine_tau: f32,
        /// V13: Select top highest-uncertainty multi-action decision points for VinePPO forks.
        #[arg(long, default_value_t = false)]
        vine_uncertainty_select: bool,
        /// V13: Low temperature for VinePPO continuation rollouts (`0.0` = legacy `temp_max`; V13 uses `0.15`).
        #[arg(long, default_value_t = 0.0)]
        vine_rollout_temp: f32,
        /// V13: Optional ultra-fast MCTS simulations per critical step inside VinePPO continuation rollouts (`0` = fast Searchless).
        #[arg(long, default_value_t = 0)]
        vine_rollout_sims: usize,
        /// V11 MCTS Sub-Surface Detox: restrict MCTS tree search to priority/attack/block surfaces.
        #[arg(long, default_value_t = false)]
        mcts_exclude_subsurface: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        /// Optional comma-separated PFSP historical opponent model manifest JSON paths.
        #[arg(long)]
        opp_models: Option<String>,
        /// Probability an opponent game faces `PhaseAI`.
        #[arg(long, default_value_t = 0.15)]
        phase_ai_prob: f32,
        #[arg(long, default_value = "medium")]
        phase_ai_difficulty: String,
        /// Probability of pure latest-vs-latest self-play (when `--opp-models` is given).
        #[arg(long, default_value_t = 0.50)]
        latest_self_prob: f32,
        /// Use deterministic argmax for PFSP opponent models.
        #[arg(long, default_value_t = false)]
        opp_greedy: bool,
        #[arg(long, default_value_t = 0.85)]
        nn_value_weight: f32,
        #[arg(long, default_value_t = 2)]
        num_players: usize,
        #[arg(long, default_value_t = false)]
        commander: bool,
        #[arg(long, default_value_t = 4000)]
        action_cap: usize,
        #[arg(long, default_value_t = 60)]
        turn_cap: u32,
        #[arg(long, default_value_t = 300)]
        game_timeout_sec: u64,
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        /// V11.3 trajectory output format: `jsonl` (`trajectories.jsonl.gz`) or `azbin` (`trajectories.azbin.gz`).
        #[arg(long, default_value = "jsonl")]
        traj_format: String,
        /// V11.3 ONNX Runtime execution provider (`auto`, `cpu`, or `cuda`).
        #[arg(long, default_value = "auto")]
        ort_device: String,
        /// V11.3 maximum dynamic batch size for ONNX Runtime batched inference.
        #[arg(long, default_value_t = 32)]
        ort_batch_size: usize,
    },

    /// Honest Paired-Seed Duplicate (`--swap-sides`) Arena Evaluation.
    Eval {
        #[arg(long)]
        card_data: PathBuf,
        #[arg(long)]
        decks_dir: PathBuf,
        /// Comma-separated evaluation deck names (`dev` or `transfer` split).
        #[arg(long)]
        eval_decks: String,
        /// Comma-separated opponent pool deck names.
        #[arg(long)]
        opp_decks: String,
        /// Candidate ONNX manifest JSON (or `uniform`).
        #[arg(long)]
        candidate: String,
        /// Baseline: `phase_ai`, `phase_ai:<difficulty>`, `uniform`, or path to ONNX manifest JSON.
        #[arg(long)]
        baseline: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 10)]
        pairs_per_deck: usize,
        #[arg(long, default_value_t = 160)]
        mcts_sims: usize,
        #[arg(long, default_value_t = 12)]
        mcts_depth: usize,
        #[arg(long, default_value_t = 10)]
        mcts_top_m: usize,
        #[arg(long, default_value_t = 24.0)]
        mcts_c_visit: f32,
        #[arg(long, default_value_t = 0.25)]
        mcts_c_scale: f32,
        #[arg(long, default_value_t = 3500)]
        mcts_time_budget_ms: u64,
        /// Disable Gumbel MCTS root min-max Q-value normalization (enabled by default in V10.3).
        #[arg(long, default_value_t = false)]
        no_mcts_min_max_norm: bool,
        /// Minimum Q-value span denominator for Gumbel MCTS min-max normalization.
        #[arg(long, default_value_t = 0.18)]
        mcts_sigma_min_span: f32,
        #[arg(long, default_value_t = 4)]
        determinize_every: usize,
        /// V12: Weight IS-MCTS opponent determinizations with root neural belief predictions.
        #[arg(long, default_value_t = false)]
        belief_determinize: bool,
        /// V12: Number of candidate public-only determinizations scored per refresh.
        #[arg(long, default_value_t = 4)]
        belief_det_candidates: usize,
        /// V12: Softmax temperature for belief-weighted determinization selection.
        #[arg(long, default_value_t = 0.5)]
        belief_det_temp: f32,
        /// V12: Intra-tree Virtual-Loss leaf evaluation batch size (`1` = exact sequential parity).
        #[arg(long, default_value_t = 1)]
        mcts_leaf_batch: usize,
        /// V13: Multi-world belief-averaged root IS-MCTS world count (`1` = V12 behavior; V13 uses `3`).
        #[arg(long, default_value_t = 1)]
        mcts_belief_worlds: usize,
        /// V13: Positive counterfactual regret-matching blend weight at root in `[0.0, 0.5]` (`0.0` = disabled; V13 uses `0.25`).
        #[arg(long, default_value_t = 0.0)]
        mcts_root_regret_mix: f32,
        /// 1v1 Duplicate Bridge swap-sides mode (Leg 1: Cand vs Base; Leg 2: Base vs Cand, same seed).
        #[arg(long, default_value_t = false)]
        swap_sides: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long, default_value_t = 0.85)]
        nn_value_weight: f32,
        #[arg(long, default_value = "very_hard")]
        baseline_difficulty: String,
        #[arg(long, default_value_t = 2)]
        num_players: usize,
        #[arg(long, default_value_t = false)]
        commander: bool,
        #[arg(long, default_value_t = 4000)]
        action_cap: usize,
        #[arg(long, default_value_t = 60)]
        turn_cap: u32,
        #[arg(long, default_value_t = 300)]
        game_timeout_sec: u64,
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        /// V11.3 ONNX Runtime execution provider (`auto`, `cpu`, or `cuda`).
        #[arg(long, default_value = "auto")]
        ort_device: String,
        /// V11.3 maximum dynamic batch size for ONNX Runtime batched inference.
        #[arg(long, default_value_t = 32)]
        ort_batch_size: usize,
    },

    /// V13 Dual-GPU Async MuZero Reanalyze: replay high-priority/high-uncertainty games with fresh MCTS.
    Reanalyze {
        #[arg(long)]
        card_data: PathBuf,
        #[arg(long)]
        decks_dir: PathBuf,
        /// Optional comma-separated deck names (defaults to all `.dck` files in `--decks-dir`).
        #[arg(long)]
        decks: Option<String>,
        /// Latest ONNX model manifest JSON path (or `uniform`).
        #[arg(long)]
        model: String,
        /// Previous iteration's `reanalyze_seeds.jsonl` written by `phase-az selfplay`.
        #[arg(long)]
        seeds_file: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 120)]
        max_games: usize,
        #[arg(long, default_value_t = 64)]
        mcts_sims: usize,
        #[arg(long, default_value_t = 20)]
        mcts_depth: usize,
        #[arg(long, default_value_t = 10)]
        mcts_top_m: usize,
        #[arg(long, default_value_t = 2400)]
        mcts_time_budget_ms: u64,
        #[arg(long, default_value_t = 24.0)]
        mcts_c_visit: f32,
        #[arg(long, default_value_t = 0.25)]
        mcts_c_scale: f32,
        #[arg(long, default_value_t = 0.18)]
        mcts_sigma_min_span: f32,
        /// Disable Gumbel MCTS root min-max Q-value normalization.
        #[arg(long, default_value_t = false)]
        no_mcts_min_max_norm: bool,
        #[arg(long, default_value_t = 4)]
        determinize_every: usize,
        #[arg(long, default_value_t = false)]
        belief_determinize: bool,
        #[arg(long, default_value_t = 4)]
        belief_det_candidates: usize,
        #[arg(long, default_value_t = 0.5)]
        belief_det_temp: f32,
        #[arg(long, default_value_t = 1)]
        mcts_belief_worlds: usize,
        #[arg(long, default_value_t = 0.0)]
        mcts_root_regret_mix: f32,
        #[arg(long, default_value_t = 1)]
        mcts_leaf_batch: usize,
        #[arg(long, default_value_t = 0.85)]
        nn_value_weight: f32,
        #[arg(long, default_value_t = 300)]
        game_timeout_sec: u64,
        #[arg(long, default_value_t = 4000)]
        action_cap: usize,
        #[arg(long, default_value_t = 60)]
        turn_cap: u32,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        ort_device: String,
        #[arg(long, default_value_t = 32)]
        ort_batch_size: usize,
        #[arg(long, default_value = "azbin")]
        traj_format: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Serve native phase.rs WebSocket & Arena Shell for live Human-vs-AI and AI-vs-AI play.
    Serve {
        /// Path to `card-data.json` or directory containing it.
        #[arg(long)]
        card_data: PathBuf,
        /// Directory containing `.dck` deck files (and optional `pioneer/` subdirectory).
        #[arg(long)]
        decks_dir: PathBuf,
        /// Optional directory to scan for ONNX model manifest `.json` files.
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Optional path to built `phase.rs` React client (`client/dist`).
        #[arg(long)]
        client_dist: Option<PathBuf>,
        /// Optional path to custom Arena Control Shell HTML served at `/az`.
        #[arg(long)]
        shell_html: Option<PathBuf>,
        /// Optional path to Oracle text embedding JSON table.
        #[arg(long)]
        oracle_table: Option<PathBuf>,
        /// Optional explicit path to `libonnxruntime.so`.
        #[arg(long)]
        ort_dylib: Option<PathBuf>,
        /// Host address to bind (default `127.0.0.1`).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port to bind (default `9374`).
        #[arg(long, default_value_t = 9374)]
        port: u16,
        /// Initial match mode: `human-vs-ai` or `ai-vs-ai`.
        #[arg(long, default_value = "human-vs-ai")]
        mode: String,
        /// Initial Seat 0 deck name or `.dck` path.
        #[arg(long)]
        deck_a: Option<String>,
        /// Initial Seat 1 deck name or `.dck` path.
        #[arg(long)]
        deck_b: Option<String>,
        /// Initial Seat 0 ONNX manifest JSON path (or `uniform`).
        #[arg(long)]
        model_a: Option<String>,
        /// Initial Seat 1 ONNX manifest JSON path (or `uniform`).
        #[arg(long)]
        model_b: Option<String>,
        /// Default MCTS simulations per AI decision.
        #[arg(long, default_value_t = 128)]
        mcts_sims: usize,
        /// Default MCTS max strategic depth.
        #[arg(long, default_value_t = 12)]
        mcts_depth: usize,
        /// Default neural vs heuristic value blend weight.
        #[arg(long, default_value_t = 0.85)]
        nn_value_weight: f32,
        /// Default AI pacing delay between moves in milliseconds.
        #[arg(long, default_value_t = 700)]
        step_delay_ms: u64,
        /// Show both AIs' hands face-up to spectators in AI-vs-AI mode.
        #[arg(long, default_value_t = false)]
        open_hands: bool,
        /// Enable Commander format rules (40 life, command zone).
        #[arg(long, default_value_t = false)]
        commander: bool,
        /// Optional deterministic initial match RNG seed.
        #[arg(long)]
        seed: Option<u64>,
    },
}

fn init_rayon_pool(workers: usize) -> Result<(), String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .stack_size(16 * 1024 * 1024)
        .build_global()
        .map_err(|e| format!("failed to build rayon thread pool: {e}"))
}

fn load_card_db(path: &Path) -> Result<CardDatabase, String> {
    let export_path = if path.is_dir() {
        path.join("card-data.json")
    } else {
        path.to_path_buf()
    };
    let t0 = Instant::now();
    let db = CardDatabase::from_export(&export_path).map_err(|e| {
        format!(
            "failed to load card database {}: {e}",
            export_path.display()
        )
    })?;
    println!(
        "[phase-az] loaded card database from {} in {:.2}s",
        export_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(db)
}

fn load_optional_oracle(path: Option<&Path>) -> Result<Option<OracleTextTable>, String> {
    match path {
        Some(p) => {
            let tbl = OracleTextTable::load(p)?;
            println!("[phase-az] loaded OracleTextTable from {}", p.display());
            Ok(Some(tbl))
        }
        None => Ok(None),
    }
}

fn resolve_deck_path(decks_dir: &Path, spec: &str) -> Result<PathBuf, String> {
    let trimmed = spec.trim();
    let direct = PathBuf::from(trimmed);
    if direct.is_file() {
        return Ok(direct);
    }
    let in_dir = decks_dir.join(trimmed);
    if in_dir.is_file() {
        return Ok(in_dir);
    }
    let with_ext = decks_dir.join(format!("{trimmed}.dck"));
    if with_ext.is_file() {
        return Ok(with_ext);
    }
    let in_pioneer = decks_dir.join("pioneer").join(format!("{trimmed}.dck"));
    if in_pioneer.is_file() {
        return Ok(in_pioneer);
    }
    Err(format!(
        "deck '{trimmed}' not found in {} (tried direct, .dck, and pioneer/.dck)",
        decks_dir.display()
    ))
}

fn load_decks(
    decks_dir: &Path,
    decks_csv: Option<&str>,
    db: &CardDatabase,
    oracle: Option<&OracleTextTable>,
) -> Result<Vec<LoadedDeck>, String> {
    let paths: Vec<PathBuf> = match decks_csv {
        Some(csv) if !csv.trim().is_empty() => {
            let mut out = Vec::new();
            for item in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                out.push(resolve_deck_path(decks_dir, item)?);
            }
            out
        }
        _ => {
            let mut discovered: Vec<PathBuf> = fs::read_dir(decks_dir)
                .map_err(|e| format!("failed to read decks dir {}: {e}", decks_dir.display()))?
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("dck"))
                })
                .collect();
            discovered.sort();
            discovered
        }
    };

    if paths.is_empty() {
        return Err(format!("no .dck decks found under {}", decks_dir.display()));
    }

    let mut loaded = Vec::with_capacity(paths.len());
    for p in paths {
        loaded.push(load_dck_file(&p, db, oracle)?);
    }
    println!(
        "[phase-az] loaded {} decks from {}",
        loaded.len(),
        decks_dir.display()
    );
    Ok(loaded)
}

fn load_evaluator(
    spec: &str,
    ort_dylib: Option<&Path>,
) -> Result<Arc<dyn PolicyEvaluator>, String> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("uniform") {
        return Ok(Arc::new(UniformEvaluator::new()));
    }
    let path = Path::new(trimmed);
    let ev = OnnxV9Evaluator::load(path, ort_dylib)?;
    Ok(Arc::new(ev))
}

fn load_evaluator_with_options(
    spec: &str,
    ort_dylib: Option<&Path>,
    ort_device: OrtDevice,
    ort_batch_size: usize,
) -> Result<Arc<dyn PolicyEvaluator>, String> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("uniform") {
        return Ok(Arc::new(UniformEvaluator::new()));
    }
    let path = Path::new(trimmed);
    let ev = OnnxV9Evaluator::load_with_options(path, ort_dylib, ort_device, ort_batch_size)?;
    Ok(Arc::new(ev))
}

fn parse_deck_weights_csv(csv: Option<&str>, expected_len: usize) -> Result<Vec<f32>, String> {
    let Some(raw) = csv.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let v: f32 = item
            .parse()
            .map_err(|e| format!("invalid --deck-weights float '{item}': {e}"))?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!(
                "--deck-weights entries must be finite positive floats, got '{item}'"
            ));
        }
        out.push(v);
    }
    if !out.is_empty() && out.len() != expected_len {
        eprintln!(
            "[phase-az] WARNING: --deck-weights length ({}) != loaded decks ({}); falling back to uniform weights",
            out.len(),
            expected_len
        );
        return Ok(Vec::new());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    db: &CardDatabase,
    decks: &[LoadedDeck],
    oracle: Option<&OracleTextTable>,
    games: usize,
    num_players: usize,
    is_commander: bool,
    difficulty: &str,
    model_spec: Option<&str>,
    ort_dylib: Option<&Path>,
    clone_iters: usize,
    seed: u64,
    action_cap: usize,
    turn_cap: u32,
    game_timeout_sec: u64,
) -> Result<(), String> {
    if decks.is_empty() {
        return Err("no decks loaded for bench".to_string());
    }

    // 1. Mid-game `GameState::clone()` microbenchmark on a 16 MiB rayon worker stack.
    let clone_deck_refs: Vec<&LoadedDeck> =
        (0..num_players).map(|i| &decks[i % decks.len()]).collect();
    let (clone_us, mid_turn, mid_objects) = rayon::join(
        || -> Result<(f64, u32, usize), String> {
            let mut state = build_match_state(db, &clone_deck_refs, seed, is_commander)?;
            let all_players: std::collections::HashSet<PlayerId> =
                (0..num_players).map(|i| PlayerId(i as u8)).collect();
            let ai_cfg = create_config_for_players(
                phase_ai::config::AiDifficulty::Easy,
                Platform::Native,
                num_players as u8,
            );
            let session = AiSession::arc_from_game(&state);
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            for _ in 0..40 {
                if matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
                    break;
                }
                let Some((owner, actor)) = eligible_ai_decision(&state, &all_players) else {
                    break;
                };
                let contract = engine::ai_support::AiDecisionContract::issue(&state, owner);
                let Some(act) = choose_action_with_issued_contract(
                    &state, &ai_cfg, &mut rng, &session, &contract,
                ) else {
                    break;
                };
                if apply_interaction(&mut state, actor, owner, act).is_err() {
                    break;
                }
            }

            let iters = clone_iters.max(1);
            let t_clone = Instant::now();
            for _ in 0..iters {
                let c = black_box(state.clone());
                black_box(c);
            }
            let elapsed_us = t_clone.elapsed().as_secs_f64() * 1_000_000.0;
            Ok((
                elapsed_us / iters as f64,
                state.turn_number,
                state.objects.len(),
            ))
        },
        || (),
    )
    .0?;

    // 2. Full-game parallel benchmark.
    let policy_template: SeatPolicy = match model_spec {
        Some(ms) => {
            let ev = load_evaluator(ms, ort_dylib)?;
            SeatPolicy::Searchless {
                label: format!("searchless:{}", ev.name()),
                evaluator: ev,
                temp_min: 0.2,
                temp_max: 1.0,
                greedy: false,
            }
        }
        None => {
            let diff = parse_difficulty(difficulty);
            SeatPolicy::PhaseAi {
                difficulty: diff,
                label: format!("phase_ai:{diff:?}"),
            }
        }
    };

    let t_games = Instant::now();
    let outcomes: Vec<_> = (0..games)
        .into_par_iter()
        .map(|i| {
            let pod_refs: Vec<&LoadedDeck> = (0..num_players)
                .map(|s| &decks[(i + s) % decks.len()])
                .collect();
            let seat_policies = vec![policy_template.clone(); num_players];
            let cfg = SingleGameConfig {
                game_id: format!("bench{i:04}"),
                seed: seed.wrapping_add(i as u64 + 1),
                is_commander,
                is_teacher: false,
                policy_trainable: false,
                record_seats: vec![false; num_players],
                priority_rate: 0.0,
                combat_rate: 0.0,
                action_cap,
                turn_cap,
                game_timeout_sec,
                measurement_mode: false,
                audit_hands: false,
            };
            play_single_game(db, &pod_refs, &seat_policies, oracle, &cfg)
        })
        .collect();

    let elapsed = t_games.elapsed().as_secs_f64().max(1e-6);
    let natural = outcomes.iter().filter(|o| o.summary.natural).count();
    let avg_turns = if !outcomes.is_empty() {
        outcomes.iter().map(|o| o.summary.turns as f64).sum::<f64>() / outcomes.len() as f64
    } else {
        0.0
    };
    let games_per_sec = games as f64 / elapsed;
    let games_per_hr = games_per_sec * 3600.0;

    let report = serde_json::json!({
        "clone_us": (clone_us * 1000.0).round() / 1000.0,
        "clone_iters": clone_iters,
        "clone_state_turn": mid_turn,
        "clone_state_objects": mid_objects,
        "games": games,
        "natural_games": natural,
        "natural_rate": if games > 0 { natural as f64 / games as f64 } else { 0.0 },
        "elapsed_sec": (elapsed * 100.0).round() / 100.0,
        "games_per_sec": (games_per_sec * 100.0).round() / 100.0,
        "games_per_hour": (games_per_hr * 10.0).round() / 10.0,
        "avg_turns": (avg_turns * 100.0).round() / 100.0,
        "policy": policy_template.label(),
    });

    println!(
        "[bench] GameState::clone() = {:.3} us/clone (turn={mid_turn}, objects={mid_objects}, iters={clone_iters})",
        clone_us
    );
    println!(
        "[bench] {games} games ({natural} natural, {:.1}%) in {:.2}s => {:.2} games/sec ({:.0} games/hr) | avg_turns={:.1} | policy={}",
        if games > 0 { 100.0 * natural as f64 / games as f64 } else { 0.0 },
        elapsed,
        games_per_sec,
        games_per_hr,
        avg_turns,
        policy_template.label(),
    );
    println!("{}", report);
    Ok(())
}

fn run_cli(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Bench {
            card_data,
            decks_dir,
            decks,
            games,
            workers,
            num_players,
            commander,
            difficulty,
            model,
            oracle_table,
            ort_dylib,
            clone_iters,
            seed,
            action_cap,
            turn_cap,
            game_timeout_sec,
        } => {
            init_rayon_pool(workers)?;
            let db = load_card_db(&card_data)?;
            let oracle = load_optional_oracle(oracle_table.as_deref())?;
            let loaded_decks = load_decks(&decks_dir, decks.as_deref(), &db, oracle.as_ref())?;
            run_bench(
                &db,
                &loaded_decks,
                oracle.as_ref(),
                games,
                num_players,
                commander,
                &difficulty,
                model.as_deref(),
                ort_dylib.as_deref(),
                clone_iters,
                seed,
                action_cap,
                turn_cap,
                game_timeout_sec,
            )
        }

        Commands::Teacher {
            card_data,
            decks_dir,
            decks,
            out_dir,
            num_games,
            seed,
            workers,
            oracle_table,
            difficulty,
            num_players,
            commander,
            priority_rate,
            combat_rate,
            action_cap,
            turn_cap,
            game_timeout_sec,
        } => {
            init_rayon_pool(workers)?;
            let db = load_card_db(&card_data)?;
            let oracle = load_optional_oracle(oracle_table.as_deref())?;
            let loaded_decks = load_decks(&decks_dir, decks.as_deref(), &db, oracle.as_ref())?;
            let cfg = TeacherConfig {
                out_dir,
                num_games,
                num_players,
                is_commander: commander,
                difficulty: parse_difficulty(&difficulty),
                priority_rate,
                combat_rate,
                seed,
                action_cap,
                turn_cap,
                game_timeout_sec,
            };
            let done = run_teacher_collection(&db, &loaded_decks, oracle.as_ref(), &cfg)?;
            println!("[teacher] done.json: {}", done);
            Ok(())
        }

        Commands::Selfplay {
            card_data,
            decks_dir,
            decks,
            model,
            out_dir,
            searchless_games,
            mcts_games,
            mcts_sims,
            mcts_fast_sims,
            mcts_full_prob,
            mcts_depth,
            mcts_top_m,
            mcts_c_visit,
            mcts_c_scale,
            mcts_time_budget_ms,
            no_mcts_min_max_norm,
            mcts_sigma_min_span,
            determinize_every,
            belief_determinize,
            belief_det_candidates,
            belief_det_temp,
            mcts_sha_jitter,
            mcts_leaf_batch,
            mcts_belief_worlds,
            mcts_root_regret_mix,
            uncertainty_search_alpha,
            temp_min,
            temp_max,
            grpo_group_size,
            mirror_prob,
            deck_weights,
            subsurface_eps,
            vine_game_frac,
            vine_forks_per_game,
            vine_branches,
            vine_max_turns,
            vine_rollouts,
            vine_tau,
            vine_uncertainty_select,
            vine_rollout_temp,
            vine_rollout_sims,
            mcts_exclude_subsurface,
            seed,
            workers,
            opp_models,
            phase_ai_prob,
            phase_ai_difficulty,
            latest_self_prob,
            opp_greedy,
            nn_value_weight,
            num_players,
            commander,
            action_cap,
            turn_cap,
            game_timeout_sec,
            oracle_table,
            ort_dylib,
            traj_format,
            ort_device,
            ort_batch_size,
        } => {
            let parsed_traj_format: TrajFormat = traj_format.parse()?;
            let parsed_ort_device: OrtDevice = ort_device.parse()?;
            init_rayon_pool(workers)?;
            let db = load_card_db(&card_data)?;
            let oracle = load_optional_oracle(oracle_table.as_deref())?;
            let loaded_decks = load_decks(&decks_dir, decks.as_deref(), &db, oracle.as_ref())?;
            let parsed_deck_weights =
                parse_deck_weights_csv(deck_weights.as_deref(), loaded_decks.len())?;
            let latest_model = load_evaluator_with_options(
                &model,
                ort_dylib.as_deref(),
                parsed_ort_device,
                ort_batch_size,
            )?;

            let mut loaded_opps: Vec<Arc<dyn PolicyEvaluator>> = Vec::new();
            if let Some(csv) = opp_models.as_deref() {
                for item in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    loaded_opps.push(load_evaluator_with_options(
                        item,
                        ort_dylib.as_deref(),
                        parsed_ort_device,
                        ort_batch_size,
                    )?);
                }
            }

            let mcts_config = MctsConfig {
                num_sims: mcts_sims,
                max_depth: mcts_depth,
                max_considered_actions: mcts_top_m,
                c_visit: mcts_c_visit,
                c_scale: mcts_c_scale,
                nn_value_weight,
                time_budget_ms: mcts_time_budget_ms,
                determinize_every,
                eval_mode: false,
                gumbel_min_max_norm: !no_mcts_min_max_norm,
                gumbel_sigma_min_span: mcts_sigma_min_span,
                belief_determinize,
                belief_det_candidates,
                belief_det_temp: if belief_det_temp.is_finite() {
                    belief_det_temp.max(0.0)
                } else {
                    0.5
                },
                sha_jitter: if mcts_sha_jitter.is_finite() {
                    mcts_sha_jitter.clamp(0.0, 0.5)
                } else {
                    0.0
                },
                leaf_batch: mcts_leaf_batch.max(1),
                belief_worlds: mcts_belief_worlds.max(1),
                root_regret_mix: if mcts_root_regret_mix.is_finite() {
                    mcts_root_regret_mix.clamp(0.0, 0.5)
                } else {
                    0.0
                },
                ..MctsConfig::default()
            };

            let cfg = HybridSelfPlayConfig {
                out_dir,
                searchless_games,
                mcts_games,
                num_players,
                is_commander: commander,
                latest_model,
                opp_models: loaded_opps,
                phase_ai_prob,
                phase_ai_difficulty: parse_difficulty(&phase_ai_difficulty),
                latest_self_prob,
                opp_greedy,
                temp_min,
                temp_max,
                mcts_config,
                mcts_fast_sims,
                mcts_full_prob: if mcts_full_prob.is_finite() {
                    mcts_full_prob.clamp(0.0, 1.0)
                } else {
                    1.0
                },
                grpo_group_size: grpo_group_size.max(1),
                mirror_prob,
                deck_weights: parsed_deck_weights,
                subsurface_eps,
                vine_game_frac,
                vine_forks_per_game,
                vine_branches,
                vine_max_turns,
                vine_rollouts: vine_rollouts.max(1),
                vine_tau: if vine_tau.is_finite() {
                    vine_tau
                } else {
                    0.25
                },
                uncertainty_search_alpha: if uncertainty_search_alpha.is_finite() {
                    uncertainty_search_alpha.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                vine_uncertainty_select,
                vine_rollout_temp: if vine_rollout_temp.is_finite() {
                    vine_rollout_temp.max(0.0)
                } else {
                    0.0
                },
                vine_rollout_sims,
                mcts_exclude_subsurface,
                traj_format: parsed_traj_format,
                seed,
                action_cap,
                turn_cap,
                game_timeout_sec,
            };
            let done = run_hybrid_selfplay(&db, &loaded_decks, oracle.as_ref(), &cfg)?;
            println!("[selfplay] done.json: {}", done);
            Ok(())
        }

        Commands::Eval {
            card_data,
            decks_dir,
            eval_decks,
            opp_decks,
            candidate,
            baseline,
            out_dir,
            pairs_per_deck,
            mcts_sims,
            mcts_depth,
            mcts_top_m,
            mcts_c_visit,
            mcts_c_scale,
            mcts_time_budget_ms,
            no_mcts_min_max_norm,
            mcts_sigma_min_span,
            determinize_every,
            belief_determinize,
            belief_det_candidates,
            belief_det_temp,
            mcts_leaf_batch,
            mcts_belief_worlds,
            mcts_root_regret_mix,
            swap_sides,
            seed,
            workers,
            nn_value_weight,
            baseline_difficulty,
            num_players,
            commander,
            action_cap,
            turn_cap,
            game_timeout_sec,
            oracle_table,
            ort_dylib,
            ort_device,
            ort_batch_size,
        } => {
            let parsed_ort_device: OrtDevice = ort_device.parse()?;
            init_rayon_pool(workers)?;
            let db = load_card_db(&card_data)?;
            let oracle = load_optional_oracle(oracle_table.as_deref())?;
            let loaded_eval = load_decks(&decks_dir, Some(&eval_decks), &db, oracle.as_ref())?;
            let loaded_opp = load_decks(&decks_dir, Some(&opp_decks), &db, oracle.as_ref())?;

            let cand_ev = load_evaluator_with_options(
                &candidate,
                ort_dylib.as_deref(),
                parsed_ort_device,
                ort_batch_size,
            )?;
            let cand_label = Path::new(&candidate)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&candidate)
                .to_string();

            let base_trimmed = baseline.trim();
            let base_lower = base_trimmed.to_lowercase();
            let arena_baseline = if base_lower == "phase_ai" || base_lower == "phase-ai" {
                let diff = parse_difficulty(&baseline_difficulty);
                ArenaBaseline::PhaseAi {
                    difficulty: diff,
                    label: format!("PhaseAI({diff:?})"),
                }
            } else if let Some(rest) = base_lower
                .strip_prefix("phase_ai:")
                .or_else(|| base_lower.strip_prefix("phase-ai:"))
            {
                let diff = parse_difficulty(rest);
                ArenaBaseline::PhaseAi {
                    difficulty: diff,
                    label: format!("PhaseAI({diff:?})"),
                }
            } else {
                let ev = load_evaluator_with_options(
                    base_trimmed,
                    ort_dylib.as_deref(),
                    parsed_ort_device,
                    ort_batch_size,
                )?;
                let lbl = Path::new(base_trimmed)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(base_trimmed)
                    .to_string();
                ArenaBaseline::Model {
                    evaluator: ev,
                    label: lbl,
                }
            };

            let mcts_config = MctsConfig {
                num_sims: mcts_sims,
                max_depth: mcts_depth,
                max_considered_actions: mcts_top_m,
                c_visit: mcts_c_visit,
                c_scale: mcts_c_scale,
                nn_value_weight,
                time_budget_ms: mcts_time_budget_ms,
                determinize_every,
                eval_mode: true,
                gumbel_min_max_norm: !no_mcts_min_max_norm,
                gumbel_sigma_min_span: mcts_sigma_min_span,
                belief_determinize,
                belief_det_candidates,
                belief_det_temp: if belief_det_temp.is_finite() {
                    belief_det_temp.max(0.0)
                } else {
                    0.5
                },
                sha_jitter: 0.0,
                leaf_batch: mcts_leaf_batch.max(1),
                belief_worlds: mcts_belief_worlds.max(1),
                root_regret_mix: if mcts_root_regret_mix.is_finite() {
                    mcts_root_regret_mix.clamp(0.0, 0.5)
                } else {
                    0.0
                },
                ..MctsConfig::default()
            };

            let cfg = ArenaConfig {
                out_dir,
                candidate: cand_ev,
                candidate_label: cand_label,
                baseline: arena_baseline,
                pairs_per_deck,
                num_players,
                is_commander: commander,
                swap_sides,
                mcts_config,
                seed,
                action_cap,
                turn_cap,
                game_timeout_sec,
            };
            let _summary = run_paired_arena(&db, &loaded_eval, &loaded_opp, oracle.as_ref(), &cfg)?;
            Ok(())
        }

        Commands::Reanalyze {
            card_data,
            decks_dir,
            decks,
            model,
            seeds_file,
            out_dir,
            max_games,
            mcts_sims,
            mcts_depth,
            mcts_top_m,
            mcts_time_budget_ms,
            mcts_c_visit,
            mcts_c_scale,
            mcts_sigma_min_span,
            no_mcts_min_max_norm,
            determinize_every,
            belief_determinize,
            belief_det_candidates,
            belief_det_temp,
            mcts_belief_worlds,
            mcts_root_regret_mix,
            mcts_leaf_batch,
            nn_value_weight,
            game_timeout_sec,
            action_cap,
            turn_cap,
            workers,
            oracle_table,
            ort_dylib,
            ort_device,
            ort_batch_size,
            traj_format,
            seed,
        } => {
            let parsed_traj_format: TrajFormat = traj_format.parse()?;
            let parsed_ort_device: OrtDevice = ort_device.parse()?;
            init_rayon_pool(workers)?;
            let db = load_card_db(&card_data)?;
            let oracle = load_optional_oracle(oracle_table.as_deref())?;
            let loaded_decks = load_decks(&decks_dir, decks.as_deref(), &db, oracle.as_ref())?;
            let model_ev = load_evaluator_with_options(
                &model,
                ort_dylib.as_deref(),
                parsed_ort_device,
                ort_batch_size,
            )?;

            let mcts_config = MctsConfig {
                num_sims: mcts_sims,
                max_depth: mcts_depth,
                max_considered_actions: mcts_top_m,
                c_visit: mcts_c_visit,
                c_scale: mcts_c_scale,
                nn_value_weight,
                time_budget_ms: mcts_time_budget_ms,
                determinize_every,
                eval_mode: false,
                gumbel_min_max_norm: !no_mcts_min_max_norm,
                gumbel_sigma_min_span: mcts_sigma_min_span,
                belief_determinize,
                belief_det_candidates,
                belief_det_temp: if belief_det_temp.is_finite() {
                    belief_det_temp.max(0.0)
                } else {
                    0.5
                },
                sha_jitter: 0.0,
                leaf_batch: mcts_leaf_batch.max(1),
                belief_worlds: mcts_belief_worlds.max(1),
                root_regret_mix: if mcts_root_regret_mix.is_finite() {
                    mcts_root_regret_mix.clamp(0.0, 0.5)
                } else {
                    0.0
                },
                ..MctsConfig::default()
            };

            let cfg = ReanalyzeConfig {
                out_dir,
                seeds_file,
                model: model_ev,
                max_games,
                mcts_config,
                traj_format: parsed_traj_format,
                seed,
                action_cap,
                turn_cap,
                game_timeout_sec,
                max_searches_per_game: DEFAULT_REANALYZE_MAX_SEARCHES_PER_GAME,
                uncertainty_threshold: DEFAULT_REANALYZE_UNCERTAINTY_THRESHOLD,
                rollout_temp: DEFAULT_REANALYZE_ROLLOUT_TEMP,
            };
            let done = run_reanalyze(&db, &loaded_decks, oracle.as_ref(), &cfg)?;
            println!("[reanalyze] done.json: {}", done);
            Ok(())
        }

        #[cfg(feature = "serve")]
        Commands::Serve {
            card_data,
            decks_dir,
            models_dir,
            client_dist,
            shell_html,
            oracle_table,
            ort_dylib,
            host,
            port,
            mode,
            deck_a,
            deck_b,
            model_a,
            model_b,
            mcts_sims,
            mcts_depth,
            nn_value_weight,
            step_delay_ms,
            open_hands,
            commander,
            seed,
        } => {
            let cfg = phase_az::server::ServeConfig {
                card_data,
                decks_dir,
                models_dir,
                client_dist,
                shell_html,
                oracle_table,
                ort_dylib,
                host,
                port,
                mode,
                deck_a,
                deck_b,
                model_a,
                model_b,
                mcts_sims,
                mcts_depth,
                nn_value_weight,
                step_delay_ms,
                open_hands,
                commander,
                seed,
            };
            phase_az::server::run_server(cfg)
        }

        #[cfg(not(feature = "serve"))]
        Commands::Serve { .. } => Err(
            "phase-az was compiled without the optional `serve` feature; rebuild with `cargo build --manifest-path rust/phase_az/Cargo.toml --features serve`".to_string(),
        ),
    }
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run_cli(cli) {
        eprintln!("[phase-az] ERROR: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_v10_3_selfplay_and_eval_flags() {
        let sp_default = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
        ])
        .expect("default selfplay flags should parse");
        match sp_default.command {
            Commands::Selfplay {
                grpo_group_size,
                mirror_prob,
                deck_weights,
                subsurface_eps,
                no_mcts_min_max_norm,
                mcts_sigma_min_span,
                ..
            } => {
                assert_eq!(grpo_group_size, 1);
                assert!((mirror_prob - 0.0).abs() < 1e-6);
                assert!(deck_weights.is_none());
                assert!((subsurface_eps - 0.0).abs() < 1e-6);
                assert!(!no_mcts_min_max_norm);
                assert!((mcts_sigma_min_span - 0.18).abs() < 1e-6);
            }
            _ => panic!("expected Selfplay command"),
        }

        let sp_custom = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--grpo-group-size",
            "4",
            "--mirror-prob",
            "0.35",
            "--deck-weights",
            "1.2,1.6,0.8",
            "--subsurface-eps",
            "0.10",
            "--no-mcts-min-max-norm",
            "--mcts-sigma-min-span",
            "0.25",
        ])
        .expect("custom selfplay flags should parse");
        match sp_custom.command {
            Commands::Selfplay {
                grpo_group_size,
                mirror_prob,
                deck_weights,
                subsurface_eps,
                no_mcts_min_max_norm,
                mcts_sigma_min_span,
                ..
            } => {
                assert_eq!(grpo_group_size, 4);
                assert!((mirror_prob - 0.35).abs() < 1e-6);
                assert_eq!(deck_weights.as_deref(), Some("1.2,1.6,0.8"));
                assert!((subsurface_eps - 0.10).abs() < 1e-6);
                assert!(no_mcts_min_max_norm);
                assert!((mcts_sigma_min_span - 0.25).abs() < 1e-6);
            }
            _ => panic!("expected Selfplay command"),
        }

        let ev_custom = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
            "--no-mcts-min-max-norm",
            "--mcts-sigma-min-span",
            "0.22",
        ])
        .expect("custom eval flags should parse");
        match ev_custom.command {
            Commands::Eval {
                no_mcts_min_max_norm,
                mcts_sigma_min_span,
                ..
            } => {
                assert!(no_mcts_min_max_norm);
                assert!((mcts_sigma_min_span - 0.22).abs() < 1e-6);
            }
            _ => panic!("expected Eval command"),
        }
    }

    #[test]
    fn parse_deck_weights_csv_handles_valid_mismatch_and_invalid() {
        assert_eq!(
            parse_deck_weights_csv(Some("1.2, 1.6, 0.8"), 3).unwrap(),
            vec![1.2f32, 1.6, 0.8]
        );
        assert!(parse_deck_weights_csv(None, 3).unwrap().is_empty());
        // Mismatched length falls back cleanly to empty (uniform).
        assert!(parse_deck_weights_csv(Some("1.2, 1.6"), 3).unwrap().is_empty());
        // Non-positive or unparseable returns an error.
        assert!(parse_deck_weights_csv(Some("1.2, 0.0, 0.8"), 3).is_err());
        assert!(parse_deck_weights_csv(Some("1.2, -1.0, 0.8"), 3).is_err());
        assert!(parse_deck_weights_csv(Some("1.2, abc, 0.8"), 3).is_err());
    }

    #[test]
    fn cli_parses_v11_vineppo_and_mcts_exclude_subsurface_flags() {
        let sp_default = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
        ])
        .expect("default V11 selfplay flags should parse");
        match sp_default.command {
            Commands::Selfplay {
                vine_game_frac,
                vine_forks_per_game,
                vine_branches,
                mcts_exclude_subsurface,
                ..
            } => {
                assert!((vine_game_frac - 0.0).abs() < 1e-6);
                assert_eq!(vine_forks_per_game, 2);
                assert_eq!(vine_branches, 3);
                assert!(!mcts_exclude_subsurface);
            }
            _ => panic!("expected Selfplay command"),
        }

        let sp_custom = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--vine-game-frac",
            "0.25",
            "--vine-forks-per-game",
            "4",
            "--vine-branches",
            "5",
            "--mcts-exclude-subsurface",
        ])
        .expect("custom V11 selfplay flags should parse");
        match sp_custom.command {
            Commands::Selfplay {
                vine_game_frac,
                vine_forks_per_game,
                vine_branches,
                mcts_exclude_subsurface,
                ..
            } => {
                assert!((vine_game_frac - 0.25).abs() < 1e-6);
                assert_eq!(vine_forks_per_game, 4);
                assert_eq!(vine_branches, 5);
                assert!(mcts_exclude_subsurface);
            }
            _ => panic!("expected Selfplay command"),
        }
    }

    #[test]
    fn cli_parses_v11_2_playout_cap_and_bootstrapped_vineppo_flags() {
        let sp_default = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
        ])
        .expect("default V11.2 selfplay flags should parse");
        match sp_default.command {
            Commands::Selfplay {
                mcts_fast_sims,
                mcts_full_prob,
                vine_max_turns,
                vine_rollouts,
                vine_tau,
                ..
            } => {
                assert_eq!(mcts_fast_sims, 0);
                assert!((mcts_full_prob - 1.0).abs() < 1e-6);
                assert_eq!(vine_max_turns, 0);
                assert_eq!(vine_rollouts, 1);
                assert!((vine_tau - 0.25).abs() < 1e-6);
            }
            _ => panic!("expected Selfplay command"),
        }

        let sp_custom = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--mcts-fast-sims",
            "24",
            "--mcts-full-prob",
            "0.25",
            "--vine-max-turns",
            "4",
            "--vine-rollouts",
            "3",
            "--vine-tau",
            "0.20",
        ])
        .expect("explicit V11.2 selfplay flags should parse");
        match sp_custom.command {
            Commands::Selfplay {
                mcts_fast_sims,
                mcts_full_prob,
                vine_max_turns,
                vine_rollouts,
                vine_tau,
                ..
            } => {
                assert_eq!(mcts_fast_sims, 24);
                assert!((mcts_full_prob - 0.25).abs() < 1e-6);
                assert_eq!(vine_max_turns, 4);
                assert_eq!(vine_rollouts, 3);
                assert!((vine_tau - 0.20).abs() < 1e-6);
            }
            _ => panic!("expected Selfplay command"),
        }
    }

    #[test]
    fn cli_parses_v11_3_traj_format_and_ort_device_flags() {
        let sp_default = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
        ])
        .expect("default V11.3 selfplay flags should parse");
        match sp_default.command {
            Commands::Selfplay {
                traj_format,
                ort_device,
                ort_batch_size,
                ..
            } => {
                assert_eq!(traj_format, "jsonl");
                assert_eq!(ort_device, "auto");
                assert_eq!(ort_batch_size, 32);
                assert_eq!(traj_format.parse::<TrajFormat>().unwrap(), TrajFormat::Jsonl);
                assert_eq!(ort_device.parse::<OrtDevice>().unwrap(), OrtDevice::Auto);
            }
            _ => panic!("expected Selfplay command"),
        }

        let sp_custom = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--traj-format",
            "azbin",
            "--ort-device",
            "cuda",
            "--ort-batch-size",
            "64",
        ])
        .expect("explicit V11.3 selfplay flags should parse");
        match sp_custom.command {
            Commands::Selfplay {
                traj_format,
                ort_device,
                ort_batch_size,
                ..
            } => {
                assert_eq!(traj_format, "azbin");
                assert_eq!(ort_device, "cuda");
                assert_eq!(ort_batch_size, 64);
                assert_eq!(traj_format.parse::<TrajFormat>().unwrap(), TrajFormat::AzBin);
                assert_eq!(ort_device.parse::<OrtDevice>().unwrap(), OrtDevice::Cuda);
            }
            _ => panic!("expected Selfplay command"),
        }

        let ev_default = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
        ])
        .expect("default V11.3 eval flags should parse");
        match ev_default.command {
            Commands::Eval {
                ort_device,
                ort_batch_size,
                ..
            } => {
                assert_eq!(ort_device, "auto");
                assert_eq!(ort_batch_size, 32);
            }
            _ => panic!("expected Eval command"),
        }

        let ev_custom = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
            "--ort-device",
            "cpu",
            "--ort-batch-size",
            "16",
        ])
        .expect("explicit V11.3 eval flags should parse");
        match ev_custom.command {
            Commands::Eval {
                ort_device,
                ort_batch_size,
                ..
            } => {
                assert_eq!(ort_device, "cpu");
                assert_eq!(ort_batch_size, 16);
                assert_eq!(ort_device.parse::<OrtDevice>().unwrap(), OrtDevice::Cpu);
            }
            _ => panic!("expected Eval command"),
        }
    }

    #[test]
    fn cli_parses_v12_belief_det_sha_and_leaf_batch_flags() {
        let sp_default = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
        ])
        .expect("default V12 selfplay flags should parse");
        match sp_default.command {
            Commands::Selfplay {
                belief_determinize,
                belief_det_candidates,
                belief_det_temp,
                mcts_sha_jitter,
                mcts_leaf_batch,
                ..
            } => {
                assert!(!belief_determinize);
                assert_eq!(belief_det_candidates, 4);
                assert!((belief_det_temp - 0.5).abs() < 1e-6);
                assert!((mcts_sha_jitter - 0.0).abs() < 1e-6);
                assert_eq!(mcts_leaf_batch, 1);
            }
            _ => panic!("expected Selfplay command"),
        }

        let sp_custom = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--belief-determinize",
            "--belief-det-candidates",
            "6",
            "--belief-det-temp",
            "0.35",
            "--mcts-sha-jitter",
            "0.25",
            "--mcts-leaf-batch",
            "4",
        ])
        .expect("explicit V12 selfplay flags should parse");
        match sp_custom.command {
            Commands::Selfplay {
                belief_determinize,
                belief_det_candidates,
                belief_det_temp,
                mcts_sha_jitter,
                mcts_leaf_batch,
                ..
            } => {
                assert!(belief_determinize);
                assert_eq!(belief_det_candidates, 6);
                assert!((belief_det_temp - 0.35).abs() < 1e-6);
                assert!((mcts_sha_jitter - 0.25).abs() < 1e-6);
                assert_eq!(mcts_leaf_batch, 4);
            }
            _ => panic!("expected Selfplay command"),
        }

        let ev_custom = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
            "--belief-determinize",
            "--belief-det-candidates",
            "8",
            "--belief-det-temp",
            "0.2",
            "--mcts-leaf-batch",
            "4",
        ])
        .expect("explicit V12 eval flags should parse");
        match ev_custom.command {
            Commands::Eval {
                belief_determinize,
                belief_det_candidates,
                belief_det_temp,
                mcts_leaf_batch,
                ..
            } => {
                assert!(belief_determinize);
                assert_eq!(belief_det_candidates, 8);
                assert!((belief_det_temp - 0.2).abs() < 1e-6);
                assert_eq!(mcts_leaf_batch, 4);
            }
            _ => panic!("expected Eval command"),
        }

        // HARD RULE: `eval` MUST reject `--mcts-sha-jitter`!
        let ev_sha = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
            "--mcts-sha-jitter",
            "0.25",
        ]);
        assert!(ev_sha.is_err(), "eval MUST reject --mcts-sha-jitter");
    }

    #[test]
    fn cli_parses_v13_frontier_selfplay_eval_and_reanalyze_flags() {
        // 1. V13 selfplay flags
        let sp = Cli::try_parse_from([
            "phase-az",
            "selfplay",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--model",
            "uniform",
            "--out-dir",
            "out",
            "--uncertainty-search-alpha",
            "1.0",
            "--vine-uncertainty-select",
            "--vine-rollout-temp",
            "0.15",
            "--vine-rollout-sims",
            "4",
            "--mcts-belief-worlds",
            "3",
            "--mcts-root-regret-mix",
            "0.25",
        ])
        .expect("V13 selfplay flags should parse");
        match sp.command {
            Commands::Selfplay {
                uncertainty_search_alpha,
                vine_uncertainty_select,
                vine_rollout_temp,
                vine_rollout_sims,
                mcts_belief_worlds,
                mcts_root_regret_mix,
                ..
            } => {
                assert!((uncertainty_search_alpha - 1.0).abs() < 1e-6);
                assert!(vine_uncertainty_select);
                assert!((vine_rollout_temp - 0.15).abs() < 1e-6);
                assert_eq!(vine_rollout_sims, 4);
                assert_eq!(mcts_belief_worlds, 3);
                assert!((mcts_root_regret_mix - 0.25).abs() < 1e-6);
            }
            _ => panic!("expected Selfplay command"),
        }

        // 2. V13 eval flags (accepts belief-worlds & regret-mix, rejects selfplay-only flags!)
        let ev = Cli::try_parse_from([
            "phase-az",
            "eval",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--eval-decks",
            "A,B",
            "--opp-decks",
            "C,D",
            "--candidate",
            "uniform",
            "--baseline",
            "phase_ai",
            "--out-dir",
            "out",
            "--belief-determinize",
            "--mcts-belief-worlds",
            "3",
            "--mcts-root-regret-mix",
            "0.25",
        ])
        .expect("V13 eval flags should parse");
        match ev.command {
            Commands::Eval {
                mcts_belief_worlds,
                mcts_root_regret_mix,
                ..
            } => {
                assert_eq!(mcts_belief_worlds, 3);
                assert!((mcts_root_regret_mix - 0.25).abs() < 1e-6);
            }
            _ => panic!("expected Eval command"),
        }

        for forbidden in [
            vec!["--uncertainty-search-alpha", "1.0"],
            vec!["--vine-uncertainty-select"],
            vec!["--vine-rollout-temp", "0.15"],
            vec!["--vine-rollout-sims", "4"],
        ] {
            let mut argv = vec![
                "phase-az",
                "eval",
                "--card-data",
                "cards.json",
                "--decks-dir",
                "decks",
                "--eval-decks",
                "A,B",
                "--opp-decks",
                "C,D",
                "--candidate",
                "uniform",
                "--baseline",
                "phase_ai",
                "--out-dir",
                "out",
            ];
            argv.extend(forbidden.iter().copied());
            assert!(
                Cli::try_parse_from(argv).is_err(),
                "eval MUST reject selfplay-only flag {:?}",
                forbidden
            );
        }

        // 3. V13 reanalyze subcommand with all flags
        let re = Cli::try_parse_from([
            "phase-az",
            "reanalyze",
            "--card-data",
            "cards.json",
            "--decks-dir",
            "decks",
            "--decks",
            "A,B",
            "--model",
            "latest.json",
            "--seeds-file",
            "reanalyze_seeds.jsonl",
            "--out-dir",
            "reanalyze_out",
            "--max-games",
            "120",
            "--mcts-sims",
            "64",
            "--mcts-depth",
            "20",
            "--mcts-top-m",
            "10",
            "--mcts-time-budget-ms",
            "2400",
            "--mcts-c-visit",
            "24.0",
            "--mcts-c-scale",
            "0.25",
            "--mcts-sigma-min-span",
            "0.18",
            "--belief-determinize",
            "--belief-det-candidates",
            "6",
            "--belief-det-temp",
            "0.5",
            "--mcts-belief-worlds",
            "3",
            "--mcts-root-regret-mix",
            "0.25",
            "--mcts-leaf-batch",
            "4",
            "--nn-value-weight",
            "0.85",
            "--game-timeout-sec",
            "300",
            "--workers",
            "4",
            "--oracle-table",
            "oracle.bin",
            "--ort-dylib",
            "libonnxruntime.so",
            "--ort-device",
            "cuda",
            "--ort-batch-size",
            "32",
            "--traj-format",
            "azbin",
            "--seed",
            "1337",
        ])
        .expect("V13 reanalyze flags should parse");
        match re.command {
            Commands::Reanalyze {
                max_games,
                mcts_sims,
                mcts_depth,
                mcts_belief_worlds,
                mcts_root_regret_mix,
                mcts_leaf_batch,
                workers,
                ort_device,
                traj_format,
                seed,
                ..
            } => {
                assert_eq!(max_games, 120);
                assert_eq!(mcts_sims, 64);
                assert_eq!(mcts_depth, 20);
                assert_eq!(mcts_belief_worlds, 3);
                assert!((mcts_root_regret_mix - 0.25).abs() < 1e-6);
                assert_eq!(mcts_leaf_batch, 4);
                assert_eq!(workers, 4);
                assert_eq!(ort_device, "cuda");
                assert_eq!(traj_format, "azbin");
                assert_eq!(seed, 1337);
            }
            _ => panic!("expected Reanalyze command"),
        }
    }
}
