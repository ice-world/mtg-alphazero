//! V10 Hybrid Self-Play Engine & Blazing-Fast PhaseAI Teacher Corpus Collector.
//!
//! Supports three execution tracks parallelized across `rayon`:
//! 1. **Teacher Mode (`run_teacher_collection`)**: `PhaseAI` (`VeryHard` / configurable) vs
//!    `PhaseAI`, recording ALL seats' decisions (`is_teacher=true`, `policy_trainable=true`) at
//!    configurable `priority_rate` / `combat_rate` for fast Stage 0 pretraining.
//! 2. **Hybrid Self-Play (`run_hybrid_selfplay`)**:
//!    - **Searchless Track (`searchless_games`)**: ZERO tree search, ZERO `GameState::clone()`,
//!      using `PolicyEvaluator` + Entropy-Adaptive Value-Uncertainty Temperature
//!      (`arXiv:2608.27757`), recording `behavior_logp`, `behavior_temp`, `prior_pi`, `nn_v_old`,
//!      and privileged labels for 100% of learner decisions (`policy_trainable=true`, `searched=false`).
//!    - **Deep MCTS Track (`mcts_games`)**: Runs deep O(1)-fork Information-Set Gumbel PUCT MCTS
//!      on critical decisions (`priority`, `attack`, `block`, `target`, `mode`, `choice`, `mulligan`),
//!      recording `searched=true`, `mcts_pi`, `mcts_q`, `behavior_logp`.
//!    - **PFSP Opponent Pool**: supports `--opp-models`, `--phase-ai-prob`, `--opp-greedy`, and
//!      `--latest-self-prob`, rotating learner seats uniformly to prevent play/draw bias.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::hash::Hash;
use std::io::{BufWriter, Write as IoWrite};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine::ai_support::{ActionMetadata, AiDecisionContract, CandidateAction, TacticalClass};
use engine::database::CardDatabase;
use engine::game::engine::{
    apply_interaction, apply_verified_ai_priority_pass, verified_ai_stack_pass_player,
};
use engine::types::actions::GameAction;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::phase::Phase;
use engine::types::player::PlayerId;
use phase_ai::auto_play::eligible_ai_decision;
use phase_ai::config::{create_config_for_players, AiConfig, AiDifficulty, Platform};
use phase_ai::contest::settle_headless_contest;
use phase_ai::search::{choose_action_with_issued_contract, fallback_action};
use phase_ai::session::AiSession;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::combat_candidates::enhanced_candidate_actions;
use crate::decks::{build_match_state, LoadedDeck};
use crate::features::{
    compute_state_snapshot, encode_actions, encode_privileged_labels, encode_state_with_history,
    OracleTextTable, PublicHistoryTracker,
};
use crate::mcts::{
    run_gumbel_mcts_with_history_and_mask, should_search_surface_for_state, MctsConfig,
};
use crate::onnx_eval::{entropy_adaptive_temp, softmax_with_temp};
use crate::trajectory::{
    build_trajectory_record, sanitize_f32, GameTrajectoryBuffer, TrajFormat, TrajectoryWriter,
};
use crate::types::{
    EncodedActions, EncodedState, EvalOutput, GameSummaryRecord, PolicyEvaluator,
    ReanalyzeSeedRecord, TrajectoryRecord, DECK_DIM,
};

/// Per-seat policy controller used by teacher collection, hybrid self-play, arena, and bench.
#[derive(Clone)]
pub enum SeatPolicy {
    /// Built-in `phase-ai` heuristic + beam/rollout engine.
    PhaseAi {
        difficulty: AiDifficulty,
        label: String,
    },
    /// V10 Searchless neural policy (zero tree search, zero `GameState` cloning).
    Searchless {
        evaluator: Arc<dyn PolicyEvaluator>,
        temp_min: f32,
        temp_max: f32,
        greedy: bool,
        label: String,
    },
    /// V10 Deep O(1)-Fork Information-Set Gumbel PUCT MCTS.
    Mcts {
        evaluator: Arc<dyn PolicyEvaluator>,
        mcts_config: MctsConfig,
        fallback_temp_min: f32,
        fallback_temp_max: f32,
        label: String,
    },
}

impl SeatPolicy {
    pub fn label(&self) -> &str {
        match self {
            SeatPolicy::PhaseAi { label, .. }
            | SeatPolicy::Searchless { label, .. }
            | SeatPolicy::Mcts { label, .. } => label,
        }
    }
}

/// Options governing a single simulated MTG game.
#[derive(Clone)]
pub struct SingleGameConfig {
    pub game_id: String,
    pub seed: u64,
    pub is_commander: bool,
    pub is_teacher: bool,
    pub policy_trainable: bool,
    /// Per-seat recording flags (`record_seats[s] == true` logs seat `s`'s decisions).
    pub record_seats: Vec<bool>,
    /// Teacher downsampling rates (ignored when `!is_teacher`; hybrid records 100% of learner seats).
    pub priority_rate: f32,
    pub combat_rate: f32,
    pub action_cap: usize,
    pub turn_cap: u32,
    pub game_timeout_sec: u64,
    /// Enable `AiConfig::into_measurement` for strictly wall-clock-independent Arena determinism.
    pub measurement_mode: bool,
    /// Capture sorted opening & post-mulligan kept hands for paired Arena verification.
    pub audit_hands: bool,
}

/// Optional V10.3/V11/V11.2 per-game rollout controls kept separate from [`SingleGameConfig`] so
/// external callers (such as `arena.rs`) remain 100% source-compatible.
#[derive(Debug, Clone)]
pub struct SingleGameExtras {
    /// Optional GRPO same-seed rollout group identifier stamped onto summary & trajectory rows.
    pub grpo_group_id: Option<String>,
    /// Optional policy/sampling RNG seed decoupled from `SingleGameConfig::seed` (deck shuffle seed)
    /// so GRPO group members share identical opening hands while sampling distinct trajectories.
    pub policy_rng_seed: Option<u64>,
    /// Unbiased epsilon-uniform exploration rate applied to eligible sub-surfaces during training
    /// rollouts (`0.0` = disabled; NEVER applied when `greedy` or `eval_mode` is true).
    pub subsurface_eps: f32,
    /// V11 VinePPO max high-entropy fork states branched after main Searchless game completion (`0` = disabled).
    pub vine_forks_per_game: usize,
    /// V11 VinePPO number of distinct actions rolled out per fork state (`< 2` = disabled).
    pub vine_branches: usize,
    /// V11.2 VinePPO turn horizon before bootstrapping with the NN Value head (`0` = rollout to completion).
    pub vine_max_turns: u32,
    /// V11.2 VinePPO number of CRN rollout streams averaged per fork (clamped `>= 1`).
    pub vine_rollouts: usize,
    /// V11.2 VinePPO Boltzmann temperature for constructing target distribution `vine_pi`.
    pub vine_tau: f32,
    /// V11 MCTS Sub-Surface Detox: when `true`, only run MCTS tree search on `"priority"`,
    /// `"attack"`, `"block"`; handle all other sub-surfaces via fast policy + `subsurface_eps`.
    pub mcts_exclude_subsurface: bool,
    /// V11.2 KataGo Playout-Cap fast-search simulation count (`0` = disabled; NEVER used in `eval_mode`).
    pub mcts_fast_sims: usize,
    /// V11.2 KataGo Playout-Cap probability of running full MCTS search (`1.0` = always full; clamped `[0.0, 1.0]`).
    pub mcts_full_prob: f32,
    /// V13 Uncertainty-Triggered Playout-Cap scaling weight `alpha` in `[0.0, 1.0]` (`0.0` = V12 entropy-tilted).
    pub uncertainty_search_alpha: f32,
    /// V13 Uncertainty-Triggered Vine fork selection (`true` = select highest `u(s)` decision points).
    pub vine_uncertainty_select: bool,
    /// V13 VinePPO continuation rollout temperature (`0.0` = legacy `temp_max`; `> 0` e.g. `0.15` for low-variance continuation).
    pub vine_rollout_temp: f32,
    /// V13 Optional ultra-fast MCTS simulations per critical continuation step inside Vine rollouts (`0` = searchless).
    pub vine_rollout_sims: usize,
}

impl Default for SingleGameExtras {
    fn default() -> Self {
        Self {
            grpo_group_id: None,
            policy_rng_seed: None,
            subsurface_eps: 0.0,
            vine_forks_per_game: 0,
            vine_branches: 0,
            vine_max_turns: 0,
            vine_rollouts: 1,
            vine_tau: 0.25,
            mcts_exclude_subsurface: false,
            mcts_fast_sims: 0,
            mcts_full_prob: 1.0,
            uncertainty_search_alpha: 0.0,
            vine_uncertainty_select: false,
            vine_rollout_temp: 0.0,
            vine_rollout_sims: 0,
        }
    }
}

/// Telemetry & audit output of a single simulated game.
#[derive(Debug, Clone)]
pub struct SingleGameOutcome {
    pub summary: GameSummaryRecord,
    pub records: Vec<TrajectoryRecord>,
    pub priority_decisions: usize,
    pub priority_passes: usize,
    pub entropy_sum: f64,
    pub entropy_count: usize,
    pub initial_hands: Option<Vec<Vec<String>>>,
    pub kept_hands: Option<Vec<Vec<String>>>,
    pub first_player: usize,
    pub fast_searched_decisions: usize,
    pub vine_forks: usize,
    pub vine_branches_completed: usize,
    pub vine_records: usize,
    /// V13: Up to 12 highest-uncertainty multi-action decision step indices for Reanalyze.
    pub top_uncertainty_steps: Vec<usize>,
    /// V13: Mean uncertainty score across `top_uncertainty_steps`.
    pub mean_top_uncertainty: f32,
}

/// Configuration for Stage 0 `PhaseAI` teacher corpus collection.
pub struct TeacherConfig {
    pub out_dir: PathBuf,
    pub num_games: usize,
    pub num_players: usize,
    pub is_commander: bool,
    pub difficulty: AiDifficulty,
    pub priority_rate: f32,
    pub combat_rate: f32,
    pub seed: u64,
    pub action_cap: usize,
    pub turn_cap: u32,
    pub game_timeout_sec: u64,
}

/// Configuration for V10/V11/V11.2 Hybrid Self-Play (Searchless Track + Bootstrapped VinePPO +
/// Playout-Cap Deep MCTS Track + PFSP Pool).
pub struct HybridSelfPlayConfig {
    pub out_dir: PathBuf,
    pub searchless_games: usize,
    pub mcts_games: usize,
    pub num_players: usize,
    pub is_commander: bool,
    pub latest_model: Arc<dyn PolicyEvaluator>,
    pub opp_models: Vec<Arc<dyn PolicyEvaluator>>,
    pub phase_ai_prob: f32,
    pub phase_ai_difficulty: AiDifficulty,
    pub latest_self_prob: f32,
    pub opp_greedy: bool,
    pub temp_min: f32,
    pub temp_max: f32,
    pub mcts_config: MctsConfig,
    /// V11.2 KataGo Playout-Cap fast-search simulation count (`0` = disabled).
    pub mcts_fast_sims: usize,
    /// V11.2 KataGo Playout-Cap probability of running full MCTS search (`1.0` = always full).
    pub mcts_full_prob: f32,
    /// V10.3 GRPO same-seed group rollout size for the Searchless track (`1` = disabled).
    pub grpo_group_size: usize,
    /// V10.3 probability of sampling a 1v1 mirror match (`[d, d]`) when `num_players == 2`.
    pub mirror_prob: f32,
    /// V10.3 optional positive deck sampling weights matching `decks.len()` (empty = uniform).
    pub deck_weights: Vec<f32>,
    /// V10.3 unbiased epsilon-uniform exploration on minor sub-surfaces during training rollouts.
    pub subsurface_eps: f32,
    /// V11 VinePPO fraction of Searchless games selected (by deterministic hash) for counterfactual branching.
    pub vine_game_frac: f32,
    /// V11 VinePPO max highest-entropy fork states branched per selected game.
    pub vine_forks_per_game: usize,
    /// V11 VinePPO max distinct branch actions rolled out per fork state.
    pub vine_branches: usize,
    /// V11.2 VinePPO turn horizon before bootstrapping with the NN Value head (`0` = full rollout).
    pub vine_max_turns: u32,
    /// V11.2 VinePPO number of CRN rollout streams averaged per counterfactual fork (clamped `>= 1`).
    pub vine_rollouts: usize,
    /// V11.2 VinePPO Boltzmann temperature for constructing target distribution `vine_pi`.
    pub vine_tau: f32,
    /// V13 Uncertainty-Triggered Playout-Cap scaling weight `alpha` (`0.0` = V12 default; V13 uses `1.0`).
    pub uncertainty_search_alpha: f32,
    /// V13 Uncertainty-Triggered Vine fork selection (`false` = V12 entropy; V13 uses `true`).
    pub vine_uncertainty_select: bool,
    /// V13 VinePPO continuation rollout temperature (`0.0` = legacy `temp_max`; V13 uses `0.15`).
    pub vine_rollout_temp: f32,
    /// V13 Optional ultra-fast MCTS sims inside Vine continuation rollouts (`0` = fast Searchless).
    pub vine_rollout_sims: usize,
    /// V11 MCTS Sub-Surface Detox flag (restrict MCTS tree search to `priority`/`attack`/`block`).
    pub mcts_exclude_subsurface: bool,
    /// V11.3 trajectory serialization format (`TrajFormat::Jsonl` or `TrajFormat::AzBin`).
    pub traj_format: TrajFormat,
    pub seed: u64,
    pub action_cap: usize,
    pub turn_cap: u32,
    pub game_timeout_sec: u64,
}

/// Parse a difficulty string flexibly (accepting `very_hard`, `VeryHard`, `very-hard`, `cedh`, etc.).
pub fn parse_difficulty(label: &str) -> AiDifficulty {
    let normalized: String = label
        .chars()
        .filter(|c| !matches!(c, '_' | '-' | ' '))
        .collect();
    AiDifficulty::from_label(&normalized)
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn quick_surface_tag(wf: &WaitingFor) -> &'static str {
    match wf {
        WaitingFor::Priority { .. } => "priority",
        WaitingFor::DeclareAttackers { .. } => "attack",
        WaitingFor::DeclareBlockers { .. } => "block",
        WaitingFor::MulliganDecision { .. } | WaitingFor::OpeningHandBottomCards { .. } => {
            "mulligan"
        }
        _ => "other",
    }
}

/// Return `true` only on dead-obvious empty-stack non-combat, non-end-step priority windows
/// (`max_prior_prob >= 0.985`). MCTS NEVER skips when the stack is non-empty, during any combat
/// step (`phase.is_combat()`), or during `Phase::End` (e.g. opponent's end step).
#[inline]
pub(crate) fn is_trivial_priority_skip(
    surface: &str,
    phase: Phase,
    stack_empty: bool,
    max_prior_prob: f32,
) -> bool {
    surface == "priority"
        && stack_empty
        && phase != Phase::End
        && !phase.is_combat()
        && max_prior_prob >= 0.985
}

#[inline]
fn infer_tactical_class(action: &GameAction) -> TacticalClass {
    match action {
        GameAction::PassPriority => TacticalClass::Pass,
        GameAction::PlayLand { .. } => TacticalClass::Land,
        GameAction::CastSpell { .. } => TacticalClass::Spell,
        GameAction::DeclareAttackers { .. } => TacticalClass::Attack,
        GameAction::DeclareBlockers { .. } => TacticalClass::Block,
        GameAction::ActivateAbility { .. } => TacticalClass::Ability,
        GameAction::ChooseTarget { .. } => TacticalClass::Target,
        _ => TacticalClass::Selection,
    }
}

#[inline]
pub(crate) fn shannon_entropy(probs: &[f32]) -> f64 {
    let mut h = 0.0f64;
    for &p in probs {
        if p.is_finite() && p > 1e-12 {
            let pf = p as f64;
            h -= pf * pf.ln();
        }
    }
    h
}

#[inline]
fn argmax_index(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        let vf = if v.is_finite() { v } else { f32::NEG_INFINITY };
        if vf > best_v {
            best_v = vf;
            best_i = i;
        }
    }
    best_i
}

#[inline]
pub(crate) fn sample_categorical(probs: &[f32], rng: &mut impl Rng) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let mut total = 0.0f32;
    let mut last_pos = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            total += p;
            last_pos = i;
        }
    }
    if total <= 0.0 {
        return rng.random_range(0..probs.len());
    }
    let mut target = rng.random::<f32>() * total;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            target -= p;
            if target <= 0.0 {
                return i;
            }
        }
    }
    last_pos
}

/// Return `true` for tactical sub-surfaces eligible for unbiased epsilon-uniform exploration
/// during training rollouts. NEVER applies to `priority`, `attack`, `block`, or manual mana
/// payment prompts (`ManaPayment`, `ManaSourceSelection`, etc.).
#[inline]
pub(crate) fn is_subsurface_explore_surface(surface: &str, waiting_for: &WaitingFor) -> bool {
    match surface {
        "choice" | "surveil" | "scry" | "confirm" | "mode" | "mulligan" | "target" | "order" => {
            true
        }
        "tax" => matches!(
            waiting_for,
            WaitingFor::PayCost { .. }
                | WaitingFor::UnlessPayment { .. }
                | WaitingFor::UnlessPaymentChooseCost { .. }
                | WaitingFor::WardDiscardChoice { .. }
                | WaitingFor::WardSacrificeChoice { .. }
                | WaitingFor::CombatTaxPayment { .. }
                | WaitingFor::UnlessBlightChoice { .. }
                | WaitingFor::UnlessBounceChoice { .. }
        ),
        _ => false,
    }
}

/// Mix a categorical distribution `probs` with `eps`-weight uniform exploration:
/// `mu[i] = (1 - eps) * probs[i] + eps / n`, renormalized for exact float sum == 1.0.
pub(crate) fn mix_uniform_exploration(probs: &[f32], eps: f32) -> Vec<f32> {
    let n = probs.len();
    if n == 0 {
        return Vec::new();
    }
    let e = if eps.is_finite() {
        eps.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if e <= 0.0 {
        return probs.to_vec();
    }
    let unif = 1.0 / (n as f32);
    let mut base_sum = 0.0f32;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            base_sum += p;
        }
    }
    let mut mu = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for &p in probs {
        let p_norm = if base_sum > 0.0 && p.is_finite() && p > 0.0 {
            p / base_sum
        } else {
            unif
        };
        let m = (1.0 - e) * p_norm + e * unif;
        mu.push(m);
        sum += m;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for m in &mut mu {
            *m *= inv;
        }
    } else {
        mu.fill(unif);
    }
    mu
}

/// V11 MCTS surface gate: when `mcts_exclude_subsurface` is `true`, restricts MCTS tree search
/// strictly to `"priority"`, `"attack"`, `"block"`; otherwise delegates to `should_search_surface_for_state`.
#[inline]
pub(crate) fn should_run_mcts_for_surface(
    surface: &str,
    waiting_for: &WaitingFor,
    num_candidates: usize,
    mcts_exclude_subsurface: bool,
) -> bool {
    if num_candidates < 2 {
        return false;
    }
    if mcts_exclude_subsurface {
        matches!(surface, "priority" | "attack" | "block")
    } else {
        should_search_surface_for_state(surface, waiting_for, num_candidates)
    }
}

/// Deterministic hash selector for enabling VinePPO counterfactual branching on `vine_game_frac`
/// of Searchless games (100% general, thread-schedule independent).
#[inline]
pub(crate) fn is_vine_game_selected(seed: u64, game_idx: usize, vine_game_frac: f32) -> bool {
    let frac = if vine_game_frac.is_finite() {
        vine_game_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if frac <= 0.0 {
        return false;
    }
    if frac >= 1.0 {
        return true;
    }
    let h = splitmix64(
        seed ^ (game_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x7669_6E65_5050_4F31,
    );
    let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u < (frac as f64)
}

/// Information-theoretic VinePPO fork candidate eligibility (zero card/deck hardcoding):
/// requires `num_candidates >= 2`, `entropy > 0.35`, and a non-mulligan, non-play/draw,
/// non-manual-mana-tapping gameplay decision.
#[inline]
pub(crate) fn is_vine_candidate_eligible(
    surface: &str,
    waiting_for: &WaitingFor,
    num_candidates: usize,
    entropy: f32,
) -> bool {
    if num_candidates < 2 || !entropy.is_finite() || entropy <= 0.35 {
        return false;
    }
    if surface == "mulligan" {
        return false;
    }
    !matches!(
        waiting_for,
        WaitingFor::MulliganDecision { .. }
            | WaitingFor::OpeningHandBottomCards { .. }
            | WaitingFor::BetweenGamesChoosePlayDraw { .. }
            | WaitingFor::ChooseStartingPlayer { .. }
            | WaitingFor::ManaPayment { .. }
            | WaitingFor::ManaSourceSelection { .. }
            | WaitingFor::PayManaAbilityMana { .. }
            | WaitingFor::ManaAbilityManaPayment { .. }
    )
}

/// Select up to `max_forks` highest-entropy fork indices, preferring distinct game turns first.
pub(crate) fn select_vine_fork_indices(
    turns: &[u32],
    entropies: &[f32],
    max_forks: usize,
) -> Vec<usize> {
    let n = turns.len().min(entropies.len());
    if n == 0 || max_forks == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let ea = if entropies[a].is_finite() {
            entropies[a]
        } else {
            f32::NEG_INFINITY
        };
        let eb = if entropies[b].is_finite() {
            entropies[b]
        } else {
            f32::NEG_INFINITY
        };
        eb.total_cmp(&ea).then_with(|| a.cmp(&b))
    });

    let mut chosen = Vec::with_capacity(max_forks.min(n));
    let mut used_turns: HashSet<u32> = HashSet::with_capacity(max_forks.min(n));
    let mut used_idx: HashSet<usize> = HashSet::with_capacity(max_forks.min(n));

    // Pass 1: highest entropy across distinct turns.
    for &idx in &order {
        if chosen.len() >= max_forks {
            break;
        }
        if used_turns.insert(turns[idx]) {
            chosen.push(idx);
            used_idx.insert(idx);
        }
    }
    // Pass 2: fill any remaining quota with next highest-entropy candidates.
    for &idx in &order {
        if chosen.len() >= max_forks {
            break;
        }
        if used_idx.insert(idx) {
            chosen.push(idx);
        }
    }
    chosen
}

/// Select up to `min(max_branches, probs.len())` pairwise distinct action indices for V11.1
/// unbiased VinePPO counterfactual bandit coverage:
/// - Branch 0: always `argmax_index(probs)` (current policy's baseline choice).
/// - Remaining `k - 1` branches: selected **uniformly without replacement** from all remaining
///   legal actions `(0..probs.len()) \ {top_idx}` via partial Fisher-Yates shuffle (zero
///   prior-weighted starvation of low-prior legal actions; if `probs.len() <= max_branches`,
///   all legal actions are covered).
pub(crate) fn select_distinct_vine_actions(
    probs: &[f32],
    max_branches: usize,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let n = probs.len();
    let k = max_branches.min(n);
    if k == 0 {
        return Vec::new();
    }
    let top_idx = argmax_index(probs);
    let mut chosen = Vec::with_capacity(k);
    chosen.push(top_idx);
    if k == 1 {
        return chosen;
    }

    let mut remaining: Vec<usize> = (0..n).filter(|&i| i != top_idx).collect();
    let need = k - 1;
    let rem_len = remaining.len();
    for i in 0..need {
        let j = rng.random_range(i..rem_len);
        remaining.swap(i, j);
        chosen.push(remaining[i]);
    }
    chosen
}

/// Compute the shared V11.1 Common Random Numbers (CRN) rollout seed for VinePPO fork `fork_idx`.
/// Deliberately independent of branch index so every counterfactual branch of the SAME fork
/// replays the exact same downstream policy RNG stream on top of its cloned `GameState`.
#[inline]
pub(crate) fn vine_fork_rollout_seed(policy_rng_seed: u64, fork_idx: usize) -> u64 {
    splitmix64(policy_rng_seed ^ ((fork_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

/// Compute unbiased VinePPO Monte Carlo counterfactual advantages `r_i - mean(r)` over naturally
/// completed branches. Returns `None` if `< 2` branches completed or outcomes have zero variance
/// (`max_r - min_r <= 1e-6`).
#[cfg(test)]
pub(crate) fn compute_vine_advantages(
    outcomes: &[(usize, f32)],
) -> Option<(f32, Vec<(usize, f32, f32)>)> {
    if outcomes.len() < 2 {
        return None;
    }
    let mut min_r = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;
    let mut sum_r = 0.0f32;
    for &(_, r) in outcomes {
        if !r.is_finite() {
            return None;
        }
        min_r = min_r.min(r);
        max_r = max_r.max(r);
        sum_r += r;
    }
    if max_r - min_r <= 1e-6 {
        return None;
    }
    let v_mc = sum_r / (outcomes.len() as f32);
    let advs = outcomes
        .iter()
        .map(|&(a_i, r_i)| (a_i, r_i, r_i - v_mc))
        .collect();
    Some((v_mc, advs))
}

/// V11.2 Entropy-Tilted Playout-Cap full-search probability (100% general information theory).
///
/// Computes normalized prior entropy `norm_ent = H(prior) / ln(n)` in `[0.0, 1.0]` and tilts
/// `base_full_prob` smoothly via `base_full_prob * (0.5 + norm_ent)`, clamped to
/// `[0.10 * base_full_prob, min(2.0 * base_full_prob, 0.95)]`.
#[inline]
pub(crate) fn entropy_tilted_full_prob(base_full_prob: f32, prior_probs: &[f32]) -> f32 {
    let p = if base_full_prob.is_finite() {
        base_full_prob.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let n = prior_probs.len();
    if n < 2 {
        return p;
    }
    let norm_ent = (shannon_entropy(prior_probs) as f32 / (n as f32).ln().max(1e-6)).clamp(0.0, 1.0);
    let lo = 0.10 * p;
    let hi = (2.0 * p).min(0.95).max(lo);
    (p * (0.5 + norm_ent)).clamp(lo, hi)
}

/// V13 purely generic decision uncertainty score for any multi-action state (`|A| > 1`):
/// `u(s) = (H(prior_pi) / ln(|A|)) * (0.5 + val_std_self)`
/// where normalized entropy is in `[0.0, 1.0]` and `0.5 + val_std_self` is in `[0.5, 1.5]`.
/// Returns `0.0` when `|A| <= 1`. Zero card/deck/surface special cases!
#[inline]
pub fn compute_decision_uncertainty(prior_probs: &[f32], val_std_self: f32) -> f32 {
    let n = prior_probs.len();
    if n < 2 {
        return 0.0;
    }
    let norm_ent =
        (shannon_entropy(prior_probs) as f32 / (n as f32).ln().max(1e-6)).clamp(0.0, 1.0);
    let v_std = if val_std_self.is_finite() {
        val_std_self.clamp(0.0, 1.0)
    } else {
        0.5
    };
    norm_ent * (0.5 + v_std)
}

/// V13 Uncertainty-Triggered Playout-Cap full-search probability:
/// when `alpha > 0.0`, computes
/// `p_full = clamp(base_full_prob * (1.0 - alpha + alpha * (0.4 + 1.2 * u)), 0.05, 0.95)`;
/// when `alpha <= 0.0`, falls back identically to V12 [`entropy_tilted_full_prob`].
#[inline]
pub fn uncertainty_scaled_full_prob(
    base_full_prob: f32,
    prior_probs: &[f32],
    val_std_self: f32,
    uncertainty_search_alpha: f32,
) -> f32 {
    let p = if base_full_prob.is_finite() {
        base_full_prob.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let alpha = if uncertainty_search_alpha.is_finite() {
        uncertainty_search_alpha.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if alpha <= 0.0 {
        return entropy_tilted_full_prob(p, prior_probs);
    }
    let u = compute_decision_uncertainty(prior_probs, val_std_self);
    (p * (1.0 - alpha + alpha * (0.4 + 1.2 * u))).clamp(0.05, 0.95)
}

/// V11.2 / V13 KataGo Playout-Cap Randomization draw with optional V13 uncertainty scaling.
///
/// Returns `true` for a full-budget search and `false` for a fast-search cap.
/// NEVER activates in `eval_mode` (Arena eval stays 100% deterministic full search).
#[inline]
pub(crate) fn playout_cap_draw_is_full_with_uncertainty(
    mcts_config: &MctsConfig,
    mcts_fast_sims: usize,
    mcts_full_prob: f32,
    prior_probs: &[f32],
    val_std_self: f32,
    uncertainty_search_alpha: f32,
    rng: &mut impl Rng,
) -> bool {
    if mcts_config.eval_mode {
        return true;
    }
    let full_prob = if mcts_full_prob.is_finite() {
        mcts_full_prob.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if mcts_fast_sims == 0 || mcts_fast_sims >= mcts_config.num_sims || full_prob >= 1.0 {
        return true;
    }
    let eff_full_prob = uncertainty_scaled_full_prob(
        full_prob,
        prior_probs,
        val_std_self,
        uncertainty_search_alpha,
    );
    rng.random::<f32>() < eff_full_prob
}

/// V11.2 backward-compatible KataGo Playout-Cap draw (`uncertainty_search_alpha = 0.0`).
#[cfg(test)]
#[inline]
pub(crate) fn playout_cap_draw_is_full(
    mcts_config: &MctsConfig,
    mcts_fast_sims: usize,
    mcts_full_prob: f32,
    prior_probs: &[f32],
    rng: &mut impl Rng,
) -> bool {
    playout_cap_draw_is_full_with_uncertainty(
        mcts_config,
        mcts_fast_sims,
        mcts_full_prob,
        prior_probs,
        0.5,
        0.0,
        rng,
    )
}

/// Construct the fast-search `MctsConfig` clone for KataGo Playout-Cap Randomization.
#[inline]
pub(crate) fn make_fast_mcts_config(base: &MctsConfig, fast_sims: usize) -> MctsConfig {
    let mut fast = base.clone();
    fast.num_sims = fast_sims;
    fast.time_budget_ms = (base.time_budget_ms / 3).max(250);
    // V12 SHA jitter applies ONLY to full-search decisions, never fast playout-cap decisions.
    fast.sha_jitter = 0.0;
    fast
}

/// Construct a `TrajectoryRecord` for a searched MCTS step with V11.2 KataGo Playout-Cap gating:
/// - Full search (`is_full_search == true`): records `searched = sims_done > 0`, `mcts_pi = Some(...)`,
///   and `policy_trainable = game_policy_trainable`.
/// - Fast search (`is_full_search == false`): records `searched = false`, `mcts_pi = None`, and
///   `policy_trainable = false` so Value/Belief/Aux heads still train without leaking shallow
///   search targets into policy distillation or searchless PG.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_mcts_step_record(
    game_id: &str,
    owner_seat: usize,
    turn_before: u32,
    enc_state: &EncodedState,
    enc_actions: &EncodedActions,
    priv_labels: Option<&crate::types::PrivilegedLabels>,
    actual_chosen: usize,
    is_full_search: bool,
    game_policy_trainable: bool,
    sims_done: usize,
    mcts_pi: Vec<f32>,
    prior_pi: Vec<f32>,
    behavior_logp: f32,
    mcts_q: f32,
    root_value: f32,
) -> TrajectoryRecord {
    let (rec_searched, rec_mcts_pi, rec_pol_trainable) = if is_full_search {
        let has_search = sims_done > 0;
        (
            has_search,
            if has_search { Some(mcts_pi) } else { None },
            game_policy_trainable,
        )
    } else {
        (false, None, false)
    };
    let mut rec = build_trajectory_record(
        game_id,
        owner_seat,
        turn_before,
        enc_state,
        enc_actions,
        priv_labels,
        actual_chosen,
        rec_searched,
        rec_mcts_pi,
        prior_pi,
        behavior_logp,
        1.0,
        mcts_q,
        root_value,
    );
    rec.policy_trainable = rec_pol_trainable;
    rec
}

/// V11.2 Bootstrapped Boltzmann-CE VinePPO target distribution constructor (`vine_pi`).
///
/// Given prior probabilities `prior_probs` over all `n` legal actions, evaluated counterfactual
/// branch returns `branch_q = [(action_idx, mean_return)]`, and Boltzmann temperature `tau`:
/// - Drops forks with `< 2` valid branches or near-tied noisy returns (`std_q < 0.05`).
/// - Uses a soft-floored base prior `0.5 * prior[a] + 0.5 / k` (floored at `1e-4`) so strong
///   counterfactual winners cleanly overturn low-prior deadlocks.
/// - Preserves unsampled action probability mass proportionally when `n > branch_q.len()`.
/// - Returns `Some((vine_pi, adv_span, best_action))` with `vine_pi` strictly normalized to `1.0`.
pub(crate) fn compute_vine_target_pi(
    prior_probs: &[f32],
    branch_q: &[(usize, f32)],
    tau: f32,
) -> Option<(Vec<f32>, f32, usize)> {
    let n = prior_probs.len();
    if branch_q.len() < 2 || n == 0 {
        return None;
    }

    let mut is_sampled = vec![false; n];
    let mut valid: Vec<(usize, f32)> = Vec::with_capacity(branch_q.len());
    for &(a_i, q_i) in branch_q {
        if a_i < n && q_i.is_finite() && !is_sampled[a_i] {
            is_sampled[a_i] = true;
            valid.push((a_i, q_i));
        }
    }
    if valid.len() < 2 {
        return None;
    }

    let k = valid.len() as f32;
    let mut sum_q = 0.0f32;
    let mut min_q = f32::INFINITY;
    let mut max_q = f32::NEG_INFINITY;
    let mut best_action = valid[0].0;
    for &(a_i, q_i) in &valid {
        sum_q += q_i;
        if q_i < min_q {
            min_q = q_i;
        }
        if q_i > max_q {
            max_q = q_i;
            best_action = a_i;
        }
    }
    let mean_q = sum_q / k;
    let var_q: f32 = valid
        .iter()
        .map(|&(_, q_i)| {
            let d = q_i - mean_q;
            d * d
        })
        .sum::<f32>()
        / k;
    let std_q = var_q.max(0.0).sqrt();
    if !std_q.is_finite() || std_q < 0.05 {
        return None;
    }

    let eff_tau = if tau.is_finite() {
        tau.max(0.05)
    } else {
        0.25
    };

    let clean_prior = |idx: usize| -> f32 {
        let p = prior_probs[idx];
        if p.is_finite() && p > 0.0 {
            p
        } else {
            0.0
        }
    };

    let mut log_ws = Vec::with_capacity(valid.len());
    let mut max_lw = f32::NEG_INFINITY;
    for &(a_i, q_i) in &valid {
        let adv_i = (q_i - mean_q).clamp(-2.0, 2.0);
        let base_p = (0.5 * clean_prior(a_i) + 0.5 / k).max(1e-4);
        let lw = base_p.ln() + (adv_i / eff_tau).clamp(-12.0, 12.0);
        if lw > max_lw {
            max_lw = lw;
        }
        log_ws.push(lw);
    }

    let mut eval_probs_s = Vec::with_capacity(valid.len());
    let mut exp_sum = 0.0f32;
    for &lw in &log_ws {
        let w = (lw - max_lw).exp();
        eval_probs_s.push(w);
        exp_sum += w;
    }
    if !exp_sum.is_finite() || exp_sum <= 0.0 {
        return None;
    }
    for w in &mut eval_probs_s {
        *w /= exp_sum;
    }

    let sampled_prior_mass: f32 = valid.iter().map(|&(a_i, _)| clean_prior(a_i)).sum();
    let unsampled_prior_mass: f32 = (0..n)
        .filter(|&a| !is_sampled[a])
        .map(clean_prior)
        .sum();

    let mut vine_pi = vec![0.0f32; n];
    if unsampled_prior_mass <= 1e-6 {
        for (j, &(a_i, _)) in valid.iter().enumerate() {
            vine_pi[a_i] = eval_probs_s[j];
        }
    } else {
        let mass_s = sampled_prior_mass
            .max((k / (n as f32)).min(1.0))
            .clamp(0.50, 1.0);
        let mass_uns = (1.0 - mass_s).max(0.0);
        for (j, &(a_i, _)) in valid.iter().enumerate() {
            vine_pi[a_i] = mass_s * eval_probs_s[j];
        }
        for a in 0..n {
            if !is_sampled[a] {
                vine_pi[a] = mass_uns * (clean_prior(a) / unsampled_prior_mass);
            }
        }
    }

    let mut total = 0.0f32;
    for v in &mut vine_pi {
        if !v.is_finite() || *v < 0.0 {
            *v = 0.0;
        }
        total += *v;
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let inv_total = 1.0 / total;
    for v in &mut vine_pi {
        *v *= inv_total;
    }

    let adv_span = (max_q - min_q).max(0.0);
    Some((vine_pi, adv_span, best_action))
}

/// Default per-`(state_fp, action_fp)` execution limit within a single `(turn_number, phase)`
/// before [`GreedyLoopGuard`] masks a non-Pass action as a zero-progress repetition loop.
pub const DEFAULT_LOOP_GUARD_MAX_REPEATS: u32 = 2;

/// Coarse no-progress `(progress_fp, action_fp)` repeat multiplier relative to `max_repeats`
/// (catches unbounded loops that only toggle tapped/mana/stack state without changing life, hand,
/// graveyard, exile, or battlefield counts; default `2 * 4 = 8`).
pub const LOOP_GUARD_COARSE_MULTIPLIER: u32 = 4;

/// Per-exact-`state_fp` total non-Pass action multiplier relative to `max_repeats`
/// (catches multi-action zero-progress cycles rotating across many actions from the same state;
/// default `2 * 6 = 12`).
pub const LOOP_GUARD_STATE_NON_PASS_MULTIPLIER: u32 = 6;

/// Fast, zero-dependency, 100% deterministic FNV-1a 64-bit hasher finalized with SplitMix64.
#[derive(Clone, Copy)]
struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(Self::PRIME);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64_val(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn finish_mixed(self) -> u64 {
        splitmix64(self.0)
    }
}

impl std::hash::Hasher for Fnv1a64 {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.write_bytes(bytes);
    }
}

impl std::fmt::Write for Fnv1a64 {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

/// Hash strictly public sub-step progress fields of `state.waiting_for` (never hidden hands or
/// library order) so legitimate multi-step progressions like London mulligan counts (`0 -> 1 -> 2`)
/// or multi-slot target selection (`slot 0 -> slot 1`) receive distinct fingerprints while
/// cancel/re-entry cycles collide cleanly.
#[inline]
fn hash_public_waiting_for(wf: &WaitingFor, h: &mut Fnv1a64) {
    std::mem::discriminant(wf).hash(h);
    match wf {
        WaitingFor::MulliganDecision { pending, .. } => {
            h.write_u64_val(pending.len() as u64);
            for entry in pending {
                h.write_u64_val(entry.player.0 as u64);
                h.write_u64_val(entry.mulligan_count as u64);
                h.write_u64_val(entry.free_reveals_taken as u64);
                std::mem::discriminant(&entry.phase).hash(h);
            }
        }
        WaitingFor::TargetSelection { selection, .. } => {
            h.write_u64_val(selection.current_slot as u64);
            h.write_u64_val(selection.selected_slots.len() as u64);
        }
        _ => {}
    }
}

/// 100% general, zero-hardcoding state-repetition loop guard for BOTH stochastic self-play
/// (Searchless & MCTS) AND greedy/MCTS evaluation rollouts.
///
/// Tracks within the active `(turn_number, phase)` using exclusively general public game-state
/// observables (zero card names, deck IDs, ability types, or hidden-information reads):
/// 1. Exact `(state_fp, action_fp)` non-Pass repeat counts (`>= max_repeats` masked), catching
///    all exact 1-cycles and multi-step k-cycles (e.g. start action -> sub-prompt -> cancel -> repeat).
/// 2. Coarse no-progress `(progress_fp, action_fp)` non-Pass repeat counts (`>= max_repeats * 4`
///    masked), catching unbounded loops that only alter mana pool / tapped counts / stack without
///    advancing life, hand, graveyard, exile, or battlefield counts.
/// 3. Total non-Pass executions originating from a single exact `state_fp` (`>= max_repeats * 6`
///    masked), bounding multi-action rotation cycles from an identical zero-progress state.
///
/// Automatically clears whenever `(turn_number, phase)` advances and NEVER masks
/// [`GameAction::PassPriority`].
#[derive(Debug, Default, Clone)]
pub struct GreedyLoopGuard {
    last_turn_phase: Option<(u32, Phase)>,
    counts: HashMap<(u64, u64), u32>,
    progress_counts: HashMap<(u64, u64), u32>,
    state_non_pass_counts: HashMap<u64, u32>,
}

impl GreedyLoopGuard {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute `(exact_state_fp, coarse_progress_fp)` in a single pass from strictly public
    /// game-state observables (NO card/ability names, NO hidden hand contents or library order).
    pub fn fingerprints(state: &GameState) -> (u64, u64) {
        let mut h_exact = Fnv1a64::new();
        let mut h_prog = Fnv1a64::new();

        h_exact.write_u64_val(state.turn_number as u64);
        std::mem::discriminant(&state.phase).hash(&mut h_exact);
        h_exact.write_u64_val(state.active_player.0 as u64);
        h_exact.write_u64_val(state.priority_player.0 as u64);
        hash_public_waiting_for(&state.waiting_for, &mut h_exact);
        h_exact.write_u64_val(state.stack.len() as u64);
        h_exact.write_u64_val(state.battlefield.len() as u64);
        h_exact.write_u64_val(state.exile.len() as u64);

        h_prog.write_u64_val(state.turn_number as u64);
        std::mem::discriminant(&state.phase).hash(&mut h_prog);
        h_prog.write_u64_val(state.active_player.0 as u64);
        h_prog.write_u64_val(state.priority_player.0 as u64);
        hash_public_waiting_for(&state.waiting_for, &mut h_prog);
        h_prog.write_u64_val(state.battlefield.len() as u64);
        h_prog.write_u64_val(state.exile.len() as u64);

        let n_players = state.players.len();
        let mut bf_stack = [0u32; 8];
        let mut tapped_stack = [0u32; 8];
        let mut exile_stack = [0u32; 8];
        let mut bf_heap = Vec::new();
        let mut tapped_heap = Vec::new();
        let mut exile_heap = Vec::new();
        if n_players > 8 {
            bf_heap.resize(n_players, 0);
            tapped_heap.resize(n_players, 0);
            exile_heap.resize(n_players, 0);
        }
        let bf_counts: &mut [u32] = if n_players <= 8 {
            &mut bf_stack[..n_players]
        } else {
            &mut bf_heap[..]
        };
        let tapped_counts: &mut [u32] = if n_players <= 8 {
            &mut tapped_stack[..n_players]
        } else {
            &mut tapped_heap[..]
        };
        let exile_counts: &mut [u32] = if n_players <= 8 {
            &mut exile_stack[..n_players]
        } else {
            &mut exile_heap[..]
        };

        for id in &state.battlefield {
            if let Some(obj) = state.objects.get(id) {
                let seat = obj.controller.0 as usize;
                if seat < n_players {
                    bf_counts[seat] = bf_counts[seat].saturating_add(1);
                    if obj.tapped {
                        tapped_counts[seat] = tapped_counts[seat].saturating_add(1);
                    }
                }
            }
        }
        for id in &state.exile {
            if let Some(obj) = state.objects.get(id) {
                let seat = obj.owner.0 as usize;
                if seat < n_players {
                    exile_counts[seat] = exile_counts[seat].saturating_add(1);
                }
            }
        }

        h_exact.write_u64_val(n_players as u64);
        h_prog.write_u64_val(n_players as u64);
        for (seat, p) in state.players.iter().enumerate() {
            h_exact.write_u64_val(p.life as i64 as u64);
            h_exact.write_u64_val(p.hand.len() as u64);
            h_exact.write_u64_val(p.graveyard.len() as u64);
            h_exact.write_u64_val(exile_counts[seat] as u64);
            h_exact.write_u64_val(bf_counts[seat] as u64);
            h_exact.write_u64_val(tapped_counts[seat] as u64);
            h_exact.write_u64_val(p.mana_pool.total() as u64);

            h_prog.write_u64_val(p.life as i64 as u64);
            h_prog.write_u64_val(p.hand.len() as u64);
            h_prog.write_u64_val(p.graveyard.len() as u64);
            h_prog.write_u64_val(exile_counts[seat] as u64);
            h_prog.write_u64_val(bf_counts[seat] as u64);
        }
        (h_exact.finish_mixed(), h_prog.finish_mixed())
    }

    /// Compute a deterministic 64-bit generic state-progress fingerprint from strictly public
    /// game-state observables (NO card/ability names, NO hidden hand contents or library order).
    #[inline]
    pub fn state_fingerprint(state: &GameState) -> u64 {
        Self::fingerprints(state).0
    }

    /// Compute a coarse 64-bit board/life/zone progress fingerprint (excluding stack depth,
    /// tapped permanent counts, and mana pool totals).
    #[inline]
    pub fn progress_fingerprint(state: &GameState) -> u64 {
        Self::fingerprints(state).1
    }

    /// Compute a deterministic 64-bit fingerprint of a [`GameAction`] via zero-allocation FNV-1a +
    /// SplitMix64 hashing of its `Debug` representation.
    pub fn action_fingerprint(action: &GameAction) -> u64 {
        let mut h = Fnv1a64::new();
        let _ = write!(&mut h, "{action:?}");
        h.finish_mixed()
    }

    #[inline]
    fn sync_turn_phase(&mut self, turn_phase: (u32, Phase)) {
        if self.last_turn_phase != Some(turn_phase) {
            self.counts.clear();
            self.progress_counts.clear();
            self.state_non_pass_counts.clear();
            self.last_turn_phase = Some(turn_phase);
        }
    }

    #[inline]
    fn is_action_banned_with_fps(
        &self,
        turn_phase: (u32, Phase),
        sfp: u64,
        pfp: u64,
        action: &GameAction,
        max_repeats: u32,
    ) -> bool {
        if matches!(action, GameAction::PassPriority) {
            return false;
        }
        if max_repeats == 0 {
            return true;
        }
        if self.last_turn_phase != Some(turn_phase) || self.counts.is_empty() {
            return false;
        }
        let max_state_non_pass = max_repeats.saturating_mul(LOOP_GUARD_STATE_NON_PASS_MULTIPLIER);
        if self.state_non_pass_counts.get(&sfp).copied().unwrap_or(0) >= max_state_non_pass {
            return true;
        }
        let afp = Self::action_fingerprint(action);
        if self.counts.get(&(sfp, afp)).copied().unwrap_or(0) >= max_repeats {
            return true;
        }
        let max_coarse = max_repeats.saturating_mul(LOOP_GUARD_COARSE_MULTIPLIER);
        self.progress_counts.get(&(pfp, afp)).copied().unwrap_or(0) >= max_coarse
    }

    /// Compute per-candidate ban mask for `(turn_phase, sfp, pfp)` and whether at least one
    /// candidate was banned while keeping at least one unbanned candidate legal.
    pub fn banned_mask_with_fps(
        &self,
        turn_phase: (u32, Phase),
        sfp: u64,
        pfp: u64,
        candidates: &[CandidateAction],
        max_repeats: u32,
    ) -> (Vec<bool>, bool) {
        let n = candidates.len();
        if n == 0 {
            return (Vec::new(), false);
        }
        if max_repeats > 0
            && (self.last_turn_phase != Some(turn_phase) || self.counts.is_empty())
        {
            return (vec![false; n], false);
        }
        let mut banned = vec![false; n];
        let mut any_banned = false;
        let mut unbanned_count = 0usize;
        for (i, c) in candidates.iter().enumerate() {
            let b = self.is_action_banned_with_fps(turn_phase, sfp, pfp, &c.action, max_repeats);
            banned[i] = b;
            if b {
                any_banned = true;
            } else {
                unbanned_count += 1;
            }
        }
        if !any_banned || unbanned_count == 0 {
            return (vec![false; n], false);
        }
        (banned, true)
    }

    /// Convenience wrapper around [`Self::banned_mask_with_fps`] computing fingerprints from `state`.
    pub fn banned_mask(
        &self,
        state: &GameState,
        candidates: &[CandidateAction],
        max_repeats: u32,
    ) -> (Vec<bool>, bool) {
        let tp = (state.turn_number, state.phase);
        let (sfp, pfp) = Self::fingerprints(state);
        self.banned_mask_with_fps(tp, sfp, pfp, candidates, max_repeats)
    }

    /// Return the current exact repeat count of `(state_fp, action_fp)` in the active `(turn, phase)`.
    /// Always returns `0` for [`GameAction::PassPriority`] or after any turn/phase transition.
    pub fn repeat_count(&self, state: &GameState, action: &GameAction) -> u32 {
        let turn_phase = (state.turn_number, state.phase);
        let sfp = Self::state_fingerprint(state);
        self.exact_repeat_count_with_sfp(turn_phase, sfp, action)
    }

    /// Return the current coarse no-progress repeat count of `(progress_fp, action_fp)` in the
    /// active `(turn, phase)`. Always returns `0` for [`GameAction::PassPriority`].
    pub fn coarse_repeat_count(&self, state: &GameState, action: &GameAction) -> u32 {
        if matches!(action, GameAction::PassPriority) {
            return 0;
        }
        let turn_phase = (state.turn_number, state.phase);
        if self.last_turn_phase != Some(turn_phase) || self.progress_counts.is_empty() {
            return 0;
        }
        let pfp = Self::progress_fingerprint(state);
        let afp = Self::action_fingerprint(action);
        self.progress_counts.get(&(pfp, afp)).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn exact_repeat_count_with_sfp(
        &self,
        turn_phase: (u32, Phase),
        sfp: u64,
        action: &GameAction,
    ) -> u32 {
        if matches!(action, GameAction::PassPriority) {
            return 0;
        }
        if self.last_turn_phase != Some(turn_phase) || self.counts.is_empty() {
            return 0;
        }
        let afp = Self::action_fingerprint(action);
        self.counts.get(&(sfp, afp)).copied().unwrap_or(0)
    }

    #[inline]
    fn state_non_pass_count(&self, turn_phase: (u32, Phase), sfp: u64) -> u32 {
        if self.last_turn_phase != Some(turn_phase) {
            return 0;
        }
        self.state_non_pass_counts.get(&sfp).copied().unwrap_or(0)
    }

    /// Record an executed action against its pre-action [`GameState`] fingerprints.
    /// [`GameAction::PassPriority`] is never recorded.
    pub fn record_action(&mut self, state: &GameState, action: &GameAction) {
        let turn_phase = (state.turn_number, state.phase);
        if matches!(action, GameAction::PassPriority) {
            self.sync_turn_phase(turn_phase);
            return;
        }
        let (sfp, pfp) = Self::fingerprints(state);
        self.record_action_with_fps(turn_phase, sfp, pfp, action);
    }

    pub(crate) fn record_action_with_fps(
        &mut self,
        turn_phase: (u32, Phase),
        sfp: u64,
        pfp: u64,
        action: &GameAction,
    ) {
        self.sync_turn_phase(turn_phase);
        if matches!(action, GameAction::PassPriority) {
            return;
        }
        let afp = Self::action_fingerprint(action);
        let exact = self.counts.entry((sfp, afp)).or_insert(0);
        *exact = exact.saturating_add(1);
        let coarse = self.progress_counts.entry((pfp, afp)).or_insert(0);
        *coarse = coarse.saturating_add(1);
        let state_tot = self.state_non_pass_counts.entry(sfp).or_insert(0);
        *state_tot = state_tot.saturating_add(1);
    }
}

/// Non-mutating greedy selection with zero-progress loop guard protection.
///
/// Returns `(chosen_idx, masked_any)` where `masked_any` is `true` iff at least one candidate was
/// suppressed by the loop guard while keeping at least one unmasked candidate legal.
pub fn select_greedy_with_loop_guard(
    logits: &[f32],
    candidates: &[CandidateAction],
    state: &GameState,
    guard: &GreedyLoopGuard,
    max_repeats: u32,
) -> (usize, bool) {
    let n = logits.len().min(candidates.len());
    if n == 0 {
        return (0, false);
    }
    let turn_phase = (state.turn_number, state.phase);
    let (sfp, pfp) = GreedyLoopGuard::fingerprints(state);

    let mut best_allowed: Option<(usize, f32)> = None;
    let mut masked_any = false;
    for i in 0..n {
        if guard.is_action_banned_with_fps(
            turn_phase,
            sfp,
            pfp,
            &candidates[i].action,
            max_repeats,
        ) {
            masked_any = true;
            continue;
        }
        let vf = if logits[i].is_finite() {
            logits[i]
        } else {
            f32::NEG_INFINITY
        };
        let take = match best_allowed {
            None => true,
            Some((_, best_v)) => vf > best_v,
        };
        if take {
            best_allowed = Some((i, vf));
        }
    }

    match best_allowed {
        Some((idx, _)) => (idx, masked_any),
        None => (argmax_index(&logits[..n]), false),
    }
}

/// Greedy action selection with zero-progress state-repetition loop protection, returning both the
/// selected index and whether the loop guard masked at least one candidate.
///
/// Picks the highest-logit unbanned candidate (never masking [`GameAction::PassPriority`]),
/// falling back to plain `argmax_index` only if every candidate is masked, and records the
/// selected non-Pass action in `guard`.
pub fn choose_greedy_with_loop_guard_flagged(
    logits: &[f32],
    candidates: &[CandidateAction],
    state: &GameState,
    guard: &mut GreedyLoopGuard,
    max_repeats: u32,
) -> (usize, bool) {
    let n = logits.len().min(candidates.len());
    if n == 0 {
        return (0, false);
    }
    let turn_phase = (state.turn_number, state.phase);
    guard.sync_turn_phase(turn_phase);
    let (sfp, pfp) = GreedyLoopGuard::fingerprints(state);
    let (idx, masked_any) =
        select_greedy_with_loop_guard(logits, candidates, state, guard, max_repeats);
    guard.record_action_with_fps(turn_phase, sfp, pfp, &candidates[idx].action);
    (idx, masked_any)
}

/// Greedy action selection with zero-progress state-repetition loop protection.
///
/// Picks the highest-logit unbanned candidate (never masking [`GameAction::PassPriority`]),
/// falling back to plain `argmax_index` only if every candidate is masked. Increments the repeat
/// counts for the selected non-Pass action.
pub fn choose_greedy_with_loop_guard(
    logits: &[f32],
    candidates: &[CandidateAction],
    state: &GameState,
    guard: &mut GreedyLoopGuard,
    max_repeats: u32,
) -> usize {
    choose_greedy_with_loop_guard_flagged(logits, candidates, state, guard, max_repeats).0
}

/// Mask out any non-Pass candidate banned by `guard` in `probs` (when at least one unmasked
/// candidate remains) and renormalize cleanly. Returns `true` iff at least one candidate was masked.
///
/// Used by BOTH stochastic Searchless/MCTS self-play AND VinePPO rollouts so stochastic sampling
/// never stalls in zero-progress repetition loops; caller records the executed action afterwards.
pub fn mask_looping_probs(
    probs: &mut [f32],
    candidates: &[CandidateAction],
    state: &GameState,
    guard: &GreedyLoopGuard,
    max_repeats: u32,
) -> bool {
    let n = probs.len().min(candidates.len());
    if n == 0 {
        return false;
    }
    let turn_phase = (state.turn_number, state.phase);
    let has_counts = guard.last_turn_phase == Some(turn_phase) && !guard.counts.is_empty();
    if max_repeats > 0 && !has_counts {
        return false;
    }

    let (sfp, pfp) = GreedyLoopGuard::fingerprints(state);
    let mut masked = vec![false; n];
    let mut masked_any = false;
    let mut unmasked_count = 0usize;
    let mut unmasked_prob_sum = 0.0f32;

    for i in 0..n {
        let is_masked = guard.is_action_banned_with_fps(
            turn_phase,
            sfp,
            pfp,
            &candidates[i].action,
            max_repeats,
        );
        masked[i] = is_masked;
        if is_masked {
            masked_any = true;
        } else {
            unmasked_count += 1;
            let p = probs[i];
            if p.is_finite() && p > 0.0 {
                unmasked_prob_sum += p;
            }
        }
    }

    if !masked_any || unmasked_count == 0 {
        return false;
    }

    if unmasked_prob_sum > 0.0 && unmasked_prob_sum.is_finite() {
        let inv = 1.0 / unmasked_prob_sum;
        for i in 0..n {
            if masked[i] {
                probs[i] = 0.0;
            } else if probs[i].is_finite() && probs[i] > 0.0 {
                probs[i] *= inv;
            } else {
                probs[i] = 0.0;
            }
        }
    } else {
        // Low-temperature softmax underflow fallback: assign uniform mass across unmasked actions.
        let unif = 1.0 / (unmasked_count as f32);
        for i in 0..n {
            probs[i] = if masked[i] { 0.0 } else { unif };
        }
    }
    true
}

/// Stochastic temperature-scaled sampling with generic zero-progress loop masking (applied AFTER
/// optional `subsurface_eps` uniform exploration mixing so banned actions always have exact mass 0).
///
/// Returns `(chosen_idx, effective_sample_probs, masked_any)`. Does not mutate `guard` so caller
/// can record the post-`apply_with_ranked_fallback` executed action cleanly once.
#[allow(clippy::too_many_arguments)]
pub fn sample_stochastic_with_loop_guard(
    logits: &[f32],
    temp: f32,
    subsurface_eps: f32,
    candidates: &[CandidateAction],
    state: &GameState,
    guard: &GreedyLoopGuard,
    max_repeats: u32,
    rng: &mut impl Rng,
) -> (usize, Vec<f32>, bool) {
    let mut sp = softmax_with_temp(logits, temp);
    if subsurface_eps > 0.0 && candidates.len() >= 2 {
        sp = mix_uniform_exploration(&sp, subsurface_eps);
    }
    let masked_any = mask_looping_probs(&mut sp, candidates, state, guard, max_repeats);
    let idx = sample_categorical(&sp, rng);
    (idx, sp, masked_any)
}

struct VineForkCandidate {
    state: GameState,
    history: PublicHistoryTracker,
    semantic_owner: PlayerId,
    actor: PlayerId,
    candidates: Vec<CandidateAction>,
    enc_state: EncodedState,
    enc_actions: EncodedActions,
    eval_out: EvalOutput,
    entropy: f32,
    uncertainty: f32,
    seat: usize,
    turn: u32,
}

/// Snapshot sorted card names in each seat's hand (used by paired Arena hand-matching audit).
fn snapshot_hands(state: &GameState) -> Vec<Vec<String>> {
    state
        .players
        .iter()
        .map(|p| {
            let mut names: Vec<String> = p
                .hand
                .iter()
                .filter_map(|id| state.objects.get(id).map(|o| o.name.clone()))
                .collect();
            names.sort_unstable();
            names
        })
        .collect()
}

/// Try applying `chosen` candidate via `apply_interaction`, falling back through remaining
/// candidates in descending `scores` order if the reducer rejects an edge-case choice, and
/// recording the exact applied public action into `history`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_with_ranked_fallback(
    state: &mut GameState,
    history: &mut PublicHistoryTracker,
    actor: PlayerId,
    semantic_owner: PlayerId,
    candidates: &[CandidateAction],
    chosen: usize,
    scores: &[f32],
) -> Result<usize, String> {
    let pending =
        PublicHistoryTracker::prepare_action(state, semantic_owner, &candidates[chosen].action);
    if apply_interaction(
        state,
        actor,
        semantic_owner,
        candidates[chosen].action.clone(),
    )
    .is_ok()
    {
        if let Some(ph) = pending {
            history.finish_action(ph, state);
        }
        return Ok(chosen);
    }

    let mut order: Vec<usize> = (0..candidates.len()).filter(|&i| i != chosen).collect();
    order.sort_by(|&a, &b| {
        let sa = scores.get(a).copied().unwrap_or(f32::NEG_INFINITY);
        let sb = scores.get(b).copied().unwrap_or(f32::NEG_INFINITY);
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    for idx in order {
        let pending_fb =
            PublicHistoryTracker::prepare_action(state, semantic_owner, &candidates[idx].action);
        if apply_interaction(state, actor, semantic_owner, candidates[idx].action.clone()).is_ok() {
            if let Some(ph) = pending_fb {
                history.finish_action(ph, state);
            }
            return Ok(idx);
        }
    }
    Err("all legal candidates rejected by apply_interaction".to_string())
}

/// Fast 0-sim V11.2 VinePPO counterfactual branch rollout from a post-action
/// `(GameState, PublicHistoryTracker)` returning `Some(value_for_fork_seat)` in `[-1.0, 1.0]`
/// (or `None` on timeout/cap/draw/error).
///
/// - Uses low-temperature rollout (`VINE_ROLLOUT_TEMP = 0.15`) + generic [`GreedyLoopGuard`].
/// - On natural `WaitingFor::GameOver { winner }`, returns `+1.0` (win) or `-1.0` (loss), or
///   `None` on draw.
/// - When `max_turns > 0 && state.turn_number >= start_turn.saturating_add(max_turns)`, truncates
///   the rollout on the next `SeatPolicy::Searchless`/`SeatPolicy::Mcts` decision with
///   `candidates.len() >= 1` and bootstraps with the neural network Value head.
#[allow(clippy::too_many_arguments)]
fn rollout_vine_branch_bootstrapped(
    mut state: GameState,
    mut history: PublicHistoryTracker,
    fork_seat: usize,
    start_turn: u32,
    max_turns: u32,
    vine_rollout_temp: f32,
    vine_rollout_sims: usize,
    seat_policies: &[SeatPolicy],
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    ai_session: Option<&Arc<AiSession>>,
    ai_configs: &[AiConfig],
    all_players: &HashSet<PlayerId>,
    max_actions: usize,
    turn_cap: u32,
    deadline: Option<Instant>,
    rng: &mut ChaCha20Rng,
) -> Option<f32> {
    let mut steps = 0usize;
    let mut seat_loop_guards: Vec<GreedyLoopGuard> =
        vec![GreedyLoopGuard::new(); seat_policies.len().max(1)];

    loop {
        if let WaitingFor::GameOver { winner } = &state.waiting_for {
            return winner.map(|w| if w.0 as usize == fork_seat { 1.0f32 } else { -1.0f32 });
        }
        if fork_seat < state.players.len() && state.players[fork_seat].is_eliminated {
            return Some(-1.0f32);
        }

        if matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
            let mut settled = 0usize;
            while matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if settled >= 64 || !settle_headless_contest(&mut state, all_players, rng) {
                    return None;
                }
                settled += 1;
            }
            continue;
        }

        if steps >= max_actions {
            return None;
        }
        if turn_cap > 0 && state.turn_number > turn_cap {
            return None;
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                return None;
            }
        }

        let (semantic_owner, actor) = eligible_ai_decision(&state, all_players)?;
        let owner_seat = semantic_owner.0 as usize;
        let actor_seat = actor.0 as usize;
        let policy = &seat_policies[actor_seat.min(seat_policies.len() - 1)];

        match policy {
            SeatPolicy::PhaseAi { .. } => {
                let session = ai_session?;
                let contract = AiDecisionContract::issue(&state, semantic_owner);
                let action = choose_action_with_issued_contract(
                    &state,
                    &ai_configs[actor_seat],
                    rng,
                    session,
                    &contract,
                )
                .or_else(|| fallback_action(&state, &ai_configs[actor_seat], &contract))?;

                let pending_h =
                    PublicHistoryTracker::prepare_action(&state, semantic_owner, &action);
                let is_stack_recheck_pass =
                    verified_ai_stack_pass_player(&state, &action).is_some();
                let applied = if is_stack_recheck_pass && contract.permits(&state, actor, &action) {
                    apply_verified_ai_priority_pass(&mut state, actor, &contract, action.clone())
                } else {
                    apply_interaction(&mut state, actor, semantic_owner, action.clone())
                };
                if applied.is_ok() {
                    if let Some(ph) = pending_h {
                        history.finish_action(ph, &state);
                    }
                } else {
                    let mut recovered = false;
                    for cand in &contract.candidates {
                        let ph_fb = PublicHistoryTracker::prepare_action(
                            &state,
                            semantic_owner,
                            &cand.action,
                        );
                        if apply_interaction(&mut state, actor, semantic_owner, cand.action.clone())
                            .is_ok()
                        {
                            if let Some(ph) = ph_fb {
                                history.finish_action(ph, &state);
                            }
                            recovered = true;
                            break;
                        }
                    }
                    if !recovered {
                        return None;
                    }
                }
            }
            SeatPolicy::Searchless { evaluator, .. } | SeatPolicy::Mcts { evaluator, .. } => {
                let (is_greedy, policy_temp_max, nn_val_w) = match policy {
                    SeatPolicy::Searchless {
                        greedy, temp_max, ..
                    } => (*greedy, *temp_max, 0.85f32),
                    SeatPolicy::Mcts {
                        mcts_config,
                        fallback_temp_max,
                        ..
                    } => (
                        mcts_config.eval_mode,
                        *fallback_temp_max,
                        mcts_config.nn_value_weight,
                    ),
                    _ => (false, 0.15f32, 0.85f32),
                };
                let eff_rollout_temp = if vine_rollout_temp.is_finite() && vine_rollout_temp > 0.0 {
                    vine_rollout_temp
                } else if policy_temp_max.is_finite() && policy_temp_max > 0.0 {
                    policy_temp_max
                } else {
                    0.15
                };
                let candidates = enhanced_candidate_actions(&state, semantic_owner);
                if max_turns > 0
                    && state.turn_number >= start_turn.saturating_add(max_turns)
                    && !candidates.is_empty()
                {
                    let enc_state = encode_state_with_history(
                        &state,
                        semantic_owner,
                        &seat_deck_profiles[owner_seat],
                        oracle,
                        Some(&history),
                    );
                    let enc_actions =
                        encode_actions(&state, semantic_owner, &enc_state, &candidates);
                    let eval_out = evaluator.evaluate(&enc_state, &enc_actions);
                    if !eval_out.value.is_finite() {
                        return None;
                    }
                    let v_fork = if owner_seat == fork_seat {
                        eval_out.value
                    } else if state.players.len() == 2 {
                        -eval_out.value
                    } else {
                        let n_p = state.players.len();
                        let rel = (fork_seat + n_p - owner_seat) % n_p;
                        if rel < 4 && eval_out.seat_win_probs[rel].is_finite() {
                            2.0 * eval_out.seat_win_probs[rel].clamp(0.0, 1.0) - 1.0
                        } else {
                            -eval_out.value
                        }
                    };
                    return Some(v_fork.clamp(-1.0, 1.0));
                }
                if candidates.is_empty() {
                    let contract = AiDecisionContract::issue(&state, semantic_owner);
                    let act_fb = fallback_action(&state, &ai_configs[actor_seat], &contract)?;
                    let ph_fb =
                        PublicHistoryTracker::prepare_action(&state, semantic_owner, &act_fb);
                    if apply_interaction(&mut state, actor, semantic_owner, act_fb).is_err() {
                        return None;
                    }
                    if let Some(ph) = ph_fb {
                        history.finish_action(ph, &state);
                    }
                } else if candidates.len() == 1 {
                    let ph_one = PublicHistoryTracker::prepare_action(
                        &state,
                        semantic_owner,
                        &candidates[0].action,
                    );
                    if apply_interaction(
                        &mut state,
                        actor,
                        semantic_owner,
                        candidates[0].action.clone(),
                    )
                    .is_err()
                    {
                        return None;
                    }
                    if let Some(ph) = ph_one {
                        history.finish_action(ph, &state);
                    }
                } else {
                    let enc_state = encode_state_with_history(
                        &state,
                        semantic_owner,
                        &seat_deck_profiles[owner_seat],
                        oracle,
                        Some(&history),
                    );
                    let enc_actions =
                        encode_actions(&state, semantic_owner, &enc_state, &candidates);
                    let eval_out = evaluator.evaluate(&enc_state, &enc_actions);
                    let guard_idx = actor_seat.min(seat_loop_guards.len() - 1);
                    let pre_turn_phase = (state.turn_number, state.phase);
                    let (pre_sfp, pre_pfp) = GreedyLoopGuard::fingerprints(&state);
                    let max_p = eval_out
                        .probs
                        .iter()
                        .copied()
                        .filter(|p| p.is_finite())
                        .fold(0.0f32, f32::max);
                    let use_mini_mcts = vine_rollout_sims > 0
                        && !is_greedy
                        && should_search_surface_for_state(
                            enc_actions.surface,
                            &state.waiting_for,
                            candidates.len(),
                        )
                        && !is_trivial_priority_skip(
                            enc_actions.surface,
                            state.phase,
                            state.stack.is_empty(),
                            max_p,
                        );
                    let (chosen_init, fallback_scores) = if use_mini_mcts {
                        let (banned_root, any_banned) = seat_loop_guards[guard_idx]
                            .banned_mask_with_fps(
                                pre_turn_phase,
                                pre_sfp,
                                pre_pfp,
                                &candidates,
                                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                            );
                        let mini_cfg = MctsConfig {
                            num_sims: vine_rollout_sims,
                            max_depth: 6,
                            max_considered_actions: 4,
                            nn_value_weight: nn_val_w,
                            time_budget_ms: 200,
                            determinize_every: 4,
                            eval_mode: false,
                            belief_determinize: false,
                            belief_worlds: 1,
                            root_regret_mix: 0.0,
                            sha_jitter: 0.0,
                            leaf_batch: 1,
                            ..MctsConfig::default()
                        };
                        let mini_seed = rng.random::<u64>();
                        let mcts_res = run_gumbel_mcts_with_history_and_mask(
                            &state,
                            semantic_owner,
                            actor,
                            &candidates,
                            seat_deck_profiles,
                            oracle,
                            Some(&history),
                            evaluator.as_ref(),
                            &mini_cfg,
                            mini_seed,
                            Some(eval_out),
                            if any_banned { Some(&banned_root) } else { None },
                        );
                        (mcts_res.chosen, mcts_res.mcts_pi)
                    } else if is_greedy {
                        let idx = select_greedy_with_loop_guard(
                            &eval_out.logits,
                            &candidates,
                            &state,
                            &seat_loop_guards[guard_idx],
                            DEFAULT_LOOP_GUARD_MAX_REPEATS,
                        )
                        .0;
                        (idx, eval_out.logits)
                    } else {
                        let mut sp = softmax_with_temp(&eval_out.logits, eff_rollout_temp);
                        mask_looping_probs(
                            &mut sp,
                            &candidates,
                            &state,
                            &seat_loop_guards[guard_idx],
                            DEFAULT_LOOP_GUARD_MAX_REPEATS,
                        );
                        (sample_categorical(&sp, rng), eval_out.logits)
                    };
                    let Ok(actual_chosen) = apply_with_ranked_fallback(
                        &mut state,
                        &mut history,
                        actor,
                        semantic_owner,
                        &candidates,
                        chosen_init,
                        &fallback_scores,
                    ) else {
                        return None;
                    };
                    seat_loop_guards[guard_idx].record_action_with_fps(
                        pre_turn_phase,
                        pre_sfp,
                        pre_pfp,
                        &candidates[actual_chosen].action,
                    );
                }
            }
        }
        steps += 1;
    }
}

/// Play one complete MTG game to natural termination (or honest cap/timeout/panic),
/// returning per-game summary, backfilled trajectories, and hand-matching audit metadata.
pub fn play_single_game(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    seat_policies: &[SeatPolicy],
    oracle: Option<&OracleTextTable>,
    cfg: &SingleGameConfig,
) -> SingleGameOutcome {
    play_single_game_with_extras(
        db,
        decks,
        seat_policies,
        oracle,
        cfg,
        &SingleGameExtras::default(),
    )
}

/// Play one complete MTG game with optional V10.3/V11 rollout controls (`grpo_group_id`,
/// decoupled `policy_rng_seed`, unbiased `subsurface_eps`, VinePPO branching, and MCTS detox).
pub fn play_single_game_with_extras(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    seat_policies: &[SeatPolicy],
    oracle: Option<&OracleTextTable>,
    cfg: &SingleGameConfig,
    extras: &SingleGameExtras,
) -> SingleGameOutcome {
    let t0 = Instant::now();
    let num_players = decks.len();
    let deck_names: Vec<String> = decks.iter().map(|d| d.name.clone()).collect();
    let seat_labels: Vec<String> = seat_policies
        .iter()
        .map(|p| p.label().to_string())
        .collect();

    let result = catch_unwind(AssertUnwindSafe(|| {
        play_single_game_inner(db, decks, seat_policies, oracle, cfg, extras, t0)
    }));

    match result {
        Ok(outcome) => outcome,
        Err(panic_payload) => {
            let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            SingleGameOutcome {
                summary: GameSummaryRecord {
                    game_id: cfg.game_id.clone(),
                    seed: cfg.seed,
                    num_players,
                    decks: deck_names,
                    winner_seat: -1,
                    natural: false,
                    status: format!("panic: {msg}"),
                    turns: 0,
                    policy_trainable: false,
                    is_teacher: cfg.is_teacher,
                    elim_order: Vec::new(),
                    seat_policies: seat_labels,
                    decisions: 0,
                    searched_decisions: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    grpo_group_id: extras.grpo_group_id.clone(),
                },
                records: Vec::new(),
                priority_decisions: 0,
                priority_passes: 0,
                entropy_sum: 0.0,
                entropy_count: 0,
                initial_hands: None,
                kept_hands: None,
                first_player: 0,
                fast_searched_decisions: 0,
                vine_forks: 0,
                vine_branches_completed: 0,
                vine_records: 0,
                top_uncertainty_steps: Vec::new(),
                mean_top_uncertainty: 0.0,
            }
        }
    }
}

fn play_single_game_inner(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    seat_policies: &[SeatPolicy],
    oracle: Option<&OracleTextTable>,
    cfg: &SingleGameConfig,
    extras: &SingleGameExtras,
    t0: Instant,
) -> SingleGameOutcome {
    const VINE_CANDIDATE_CAP: usize = 16;

    let num_players = decks.len();
    let deck_names: Vec<String> = decks.iter().map(|d| d.name.clone()).collect();
    let seat_labels: Vec<String> = seat_policies
        .iter()
        .map(|p| p.label().to_string())
        .collect();
    let seat_deck_profiles: Vec<[f32; DECK_DIM]> = decks.iter().map(|d| d.deck_profile).collect();

    let mut state = match build_match_state(db, decks, cfg.seed, cfg.is_commander) {
        Ok(s) => s,
        Err(err) => {
            return SingleGameOutcome {
                summary: GameSummaryRecord {
                    game_id: cfg.game_id.clone(),
                    seed: cfg.seed,
                    num_players,
                    decks: deck_names,
                    winner_seat: -1,
                    natural: false,
                    status: format!("init_error: {err}"),
                    turns: 0,
                    policy_trainable: false,
                    is_teacher: cfg.is_teacher,
                    elim_order: Vec::new(),
                    seat_policies: seat_labels,
                    decisions: 0,
                    searched_decisions: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    grpo_group_id: extras.grpo_group_id.clone(),
                },
                records: Vec::new(),
                priority_decisions: 0,
                priority_passes: 0,
                entropy_sum: 0.0,
                entropy_count: 0,
                initial_hands: None,
                kept_hands: None,
                first_player: 0,
                fast_searched_decisions: 0,
                vine_forks: 0,
                vine_branches_completed: 0,
                vine_records: 0,
                top_uncertainty_steps: Vec::new(),
                mean_top_uncertainty: 0.0,
            };
        }
    };

    let all_players: HashSet<PlayerId> = (0..num_players).map(|i| PlayerId(i as u8)).collect();
    let has_any_phase_ai = seat_policies
        .iter()
        .any(|p| matches!(p, SeatPolicy::PhaseAi { .. }));
    let ai_session: Option<Arc<AiSession>> = if has_any_phase_ai {
        Some(AiSession::arc_from_game(&state))
    } else {
        None
    };
    let ai_configs: Vec<AiConfig> = seat_policies
        .iter()
        .enumerate()
        .map(|(s, pol)| {
            let diff = match pol {
                SeatPolicy::PhaseAi { difficulty, .. } => *difficulty,
                _ => AiDifficulty::Medium,
            };
            let base = create_config_for_players(diff, Platform::Native, num_players as u8);
            if cfg.measurement_mode {
                base.into_measurement(splitmix64(cfg.seed ^ ((s as u64 + 1) << 32)))
            } else {
                base
            }
        })
        .collect();

    let policy_rng_seed = match extras.policy_rng_seed {
        Some(s) => splitmix64(s ^ 0xA5A5_5A5A_1234_5678),
        None => splitmix64(cfg.seed ^ 0xA5A5_5A5A_1234_5678),
    };
    let mut rng = ChaCha20Rng::seed_from_u64(policy_rng_seed);
    let any_recording = cfg.record_seats.iter().any(|&r| r);
    let mut traj_buf = if any_recording {
        Some(
            GameTrajectoryBuffer::new(cfg.game_id.clone(), num_players, cfg.is_teacher)
                .with_grpo_group_id(extras.grpo_group_id.clone()),
        )
    } else {
        None
    };

    let mut history = PublicHistoryTracker::new();
    let mut seat_loop_guards: Vec<GreedyLoopGuard> =
        vec![GreedyLoopGuard::new(); num_players.max(1)];
    let vine_active =
        !cfg.is_teacher && extras.vine_forks_per_game > 0 && extras.vine_branches >= 2;
    let mut vine_candidates: Vec<VineForkCandidate> = if vine_active {
        Vec::with_capacity(VINE_CANDIDATE_CAP)
    } else {
        Vec::new()
    };
    let mut uncertainty_steps: Vec<(usize, f32)> = Vec::with_capacity(64);

    let mut was_eliminated = vec![false; num_players];
    let mut elim_order = Vec::with_capacity(num_players);
    let mut actions_taken = 0usize;
    let mut total_decisions = 0usize;
    let mut searched_decisions = 0usize;
    let mut fast_searched_decisions = 0usize;
    let mut priority_decisions = 0usize;
    let mut priority_passes = 0usize;
    let mut entropy_sum = 0.0f64;
    let mut entropy_count = 0usize;
    let mut initial_hands: Option<Vec<Vec<String>>> = None;
    let mut kept_hands: Option<Vec<Vec<String>>> = None;
    let mut first_player: usize = state.current_starting_player.0 as usize;

    let deadline = if cfg.game_timeout_sec > 0 {
        Some(t0 + Duration::from_secs(cfg.game_timeout_sec))
    } else {
        None
    };

    let mut winner_seat: i32 = -1;
    let mut natural = false;
    let mut status = "unknown".to_string();

    loop {
        // Track elimination order whenever any seat flips to eliminated.
        for s in 0..num_players.min(state.players.len()) {
            if !was_eliminated[s] && state.players[s].is_eliminated {
                was_eliminated[s] = true;
                elim_order.push(s);
            }
        }

        // Audit opening hands & post-mulligan kept hands when requested (paired Arena).
        if cfg.audit_hands {
            if initial_hands.is_none()
                && !state.players.is_empty()
                && state.players.iter().all(|p| !p.hand.is_empty())
            {
                initial_hands = Some(snapshot_hands(&state));
                first_player = state.current_starting_player.0 as usize;
            }
            if kept_hands.is_none()
                && !matches!(
                    state.waiting_for,
                    WaitingFor::MulliganDecision { .. }
                        | WaitingFor::OpeningHandBottomCards { .. }
                        | WaitingFor::ChooseStartingPlayer { .. }
                        | WaitingFor::BetweenGamesChoosePlayDraw { .. }
                )
            {
                kept_hands = Some(snapshot_hands(&state));
                first_player = state.current_starting_player.0 as usize;
            }
        }

        // Terminal check.
        if let WaitingFor::GameOver { winner } = &state.waiting_for {
            match winner {
                Some(w) => {
                    winner_seat = w.0 as i32;
                    natural = true;
                    status = "natural".to_string();
                }
                None => {
                    winner_seat = -1;
                    natural = false;
                    status = "draw".to_string();
                }
            }
            break;
        }

        // Headless settlement for physical contests (e.g. Un-set mini-games).
        if matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
            let mut settled = 0usize;
            while matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if settled >= 64 || !settle_headless_contest(&mut state, &all_players, &mut rng) {
                    status = "contest_cap".to_string();
                    break;
                }
                settled += 1;
            }
            if status == "contest_cap" {
                break;
            }
            continue;
        }

        // Budget guards.
        if actions_taken >= cfg.action_cap {
            status = "action_cap".to_string();
            break;
        }
        if cfg.turn_cap > 0 && state.turn_number > cfg.turn_cap {
            status = "turn_cap".to_string();
            break;
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                status = "timeout".to_string();
                break;
            }
        }

        let Some((semantic_owner, actor)) = eligible_ai_decision(&state, &all_players) else {
            status = "no_actor".to_string();
            break;
        };

        let owner_seat = semantic_owner.0 as usize;
        let actor_seat = actor.0 as usize;
        let policy = &seat_policies[actor_seat.min(seat_policies.len() - 1)];
        let record_this_seat = cfg.record_seats.get(owner_seat).copied().unwrap_or(false);

        match policy {
            SeatPolicy::PhaseAi { .. } => {
                let session = ai_session
                    .as_ref()
                    .expect("AiSession initialized whenever any seat uses PhaseAi");
                let contract = AiDecisionContract::issue(&state, semantic_owner);
                let chosen_action = choose_action_with_issued_contract(
                    &state,
                    &ai_configs[actor_seat],
                    &mut rng,
                    session,
                    &contract,
                )
                .or_else(|| fallback_action(&state, &ai_configs[actor_seat], &contract));

                let Some(action) = chosen_action else {
                    status = "choose_action_none".to_string();
                    break;
                };

                // Optionally encode & record teacher trajectory before mutating `state`.
                let mut pending_rec: Option<(TrajectoryRecord, [f32; 8])> = None;
                if record_this_seat && traj_buf.is_some() {
                    let surf_hint = quick_surface_tag(&state.waiting_for);
                    let keep = match surf_hint {
                        "priority" => {
                            cfg.priority_rate >= 1.0 || rng.random::<f32>() <= cfg.priority_rate
                        }
                        "attack" | "block" => {
                            cfg.combat_rate >= 1.0 || rng.random::<f32>() <= cfg.combat_rate
                        }
                        _ => true,
                    };
                    if keep {
                        let mut candidates = enhanced_candidate_actions(&state, semantic_owner);
                        let chosen_idx = match candidates.iter().position(|c| c.action == action) {
                            Some(idx) => idx,
                            None => {
                                // PhaseAI combat_ai may synthesize a valid combat combination not in
                                // the heuristic candidate subset; append it so BC learns the exact move.
                                candidates.push(CandidateAction {
                                    action: action.clone(),
                                    metadata: ActionMetadata {
                                        semantic_owner: Some(semantic_owner),
                                        actor: Some(actor),
                                        tactical_class: infer_tactical_class(&action),
                                    },
                                });
                                candidates.len() - 1
                            }
                        };
                        if candidates.len() >= 2 {
                            let enc_state = encode_state_with_history(
                                &state,
                                semantic_owner,
                                &seat_deck_profiles[owner_seat],
                                oracle,
                                Some(&history),
                            );
                            let enc_actions =
                                encode_actions(&state, semantic_owner, &enc_state, &candidates);
                            let priv_labels = encode_privileged_labels(
                                &state,
                                semantic_owner,
                                &seat_deck_profiles,
                                oracle,
                            );
                            let snapshot = compute_state_snapshot(&state, semantic_owner);
                            let n_act = candidates.len();
                            let unif = 1.0 / (n_act as f32);
                            let prior_pi = vec![unif; n_act];
                            let mut rec = build_trajectory_record(
                                &cfg.game_id,
                                owner_seat,
                                state.turn_number,
                                &enc_state,
                                &enc_actions,
                                Some(&priv_labels),
                                chosen_idx,
                                false,
                                None,
                                prior_pi,
                                unif.max(1e-8).ln(),
                                1.0,
                                0.0,
                                0.0,
                            );
                            rec.policy_trainable = cfg.policy_trainable;
                            if enc_actions.surface == "priority" {
                                priority_decisions += 1;
                                if matches!(action, GameAction::PassPriority) {
                                    priority_passes += 1;
                                }
                            }
                            pending_rec = Some((rec, snapshot));
                        }
                    }
                }

                let pending_h =
                    PublicHistoryTracker::prepare_action(&state, semantic_owner, &action);
                let is_stack_recheck_pass =
                    verified_ai_stack_pass_player(&state, &action).is_some();
                let applied = if is_stack_recheck_pass && contract.permits(&state, actor, &action) {
                    apply_verified_ai_priority_pass(&mut state, actor, &contract, action.clone())
                } else {
                    apply_interaction(&mut state, actor, semantic_owner, action.clone())
                };

                if applied.is_err() {
                    // Fallback to any legal contract candidate to prevent rare unrepresentable-cost stalls.
                    let mut recovered = false;
                    for cand in &contract.candidates {
                        let ph_fb = PublicHistoryTracker::prepare_action(
                            &state,
                            semantic_owner,
                            &cand.action,
                        );
                        if apply_interaction(&mut state, actor, semantic_owner, cand.action.clone())
                            .is_ok()
                        {
                            if let Some(ph) = ph_fb {
                                history.finish_action(ph, &state);
                            }
                            recovered = true;
                            break;
                        }
                    }
                    if !recovered {
                        status = "apply_failed".to_string();
                        break;
                    }
                } else {
                    if let Some(ph) = pending_h {
                        history.finish_action(ph, &state);
                    }
                    if let Some((rec, snap)) = pending_rec {
                        if let Some(buf) = traj_buf.as_mut() {
                            buf.push(rec, snap);
                        }
                        total_decisions += 1;
                    }
                }
            }

            SeatPolicy::Searchless {
                evaluator,
                temp_min,
                temp_max,
                greedy,
                ..
            } => {
                let candidates = enhanced_candidate_actions(&state, semantic_owner);
                if candidates.is_empty() {
                    let contract = AiDecisionContract::issue(&state, semantic_owner);
                    let fallback = fallback_action(&state, &ai_configs[actor_seat], &contract);
                    let Some(act_fb) = fallback else {
                        status = "no_candidates".to_string();
                        break;
                    };
                    let ph_fb =
                        PublicHistoryTracker::prepare_action(&state, semantic_owner, &act_fb);
                    if apply_interaction(&mut state, actor, semantic_owner, act_fb).is_err() {
                        status = "apply_failed".to_string();
                        break;
                    }
                    if let Some(ph) = ph_fb {
                        history.finish_action(ph, &state);
                    }
                } else if candidates.len() == 1 {
                    let ph_one = PublicHistoryTracker::prepare_action(
                        &state,
                        semantic_owner,
                        &candidates[0].action,
                    );
                    if apply_interaction(
                        &mut state,
                        actor,
                        semantic_owner,
                        candidates[0].action.clone(),
                    )
                    .is_err()
                    {
                        status = "apply_failed".to_string();
                        break;
                    }
                    if let Some(ph) = ph_one {
                        history.finish_action(ph, &state);
                    }
                } else {
                    let enc_state = encode_state_with_history(
                        &state,
                        semantic_owner,
                        &seat_deck_profiles[owner_seat],
                        oracle,
                        Some(&history),
                    );
                    let enc_actions =
                        encode_actions(&state, semantic_owner, &enc_state, &candidates);
                    let eval_out = evaluator.evaluate(&enc_state, &enc_actions);

                    let guard_idx = actor_seat.min(seat_loop_guards.len() - 1);
                    let pre_turn_phase = (state.turn_number, state.phase);
                    let (pre_sfp, pre_pfp) = GreedyLoopGuard::fingerprints(&state);
                    let pre_state_revisited = seat_loop_guards[guard_idx]
                        .state_non_pass_count(pre_turn_phase, pre_sfp)
                        > 0;

                    // Compute V13 generic decision uncertainty and collect high-uncertainty steps
                    // for Reanalyze seeds + VinePPO fork candidates BEFORE mutating `state`
                    // (preserving V12.1 exclusion of revisited zero-progress states!).
                    let ent_f64 = shannon_entropy(&eval_out.probs);
                    let ent_f32 = ent_f64 as f32;
                    let step_u = compute_decision_uncertainty(
                        &eval_out.probs,
                        eval_out.val_std_self(),
                    );
                    if record_this_seat
                        && !pre_state_revisited
                        && should_search_surface_for_state(
                            enc_actions.surface,
                            &state.waiting_for,
                            candidates.len(),
                        )
                    {
                        uncertainty_steps.push((actions_taken, step_u));
                    }
                    let vine_score = if extras.vine_uncertainty_select {
                        step_u
                    } else {
                        ent_f32
                    };
                    if vine_active
                        && record_this_seat
                        && !(*greedy)
                        && !pre_state_revisited
                        && is_vine_candidate_eligible(
                            enc_actions.surface,
                            &state.waiting_for,
                            candidates.len(),
                            vine_score,
                        )
                    {
                        let replace_slot = if vine_candidates.len() < VINE_CANDIDATE_CAP {
                            Some(None)
                        } else {
                            let (min_idx, min_sc) = vine_candidates
                                .iter()
                                .enumerate()
                                .map(|(i, c)| {
                                    (
                                        i,
                                        if extras.vine_uncertainty_select {
                                            c.uncertainty
                                        } else {
                                            c.entropy
                                        },
                                    )
                                })
                                .min_by(|a, b| a.1.total_cmp(&b.1))
                                .unwrap();
                            if vine_score > min_sc {
                                Some(Some(min_idx))
                            } else {
                                None
                            }
                        };
                        if let Some(slot_opt) = replace_slot {
                            let cand_entry = VineForkCandidate {
                                state: state.clone(),
                                history: history.clone(),
                                semantic_owner,
                                actor,
                                candidates: candidates.clone(),
                                enc_state: enc_state.clone(),
                                enc_actions: enc_actions.clone(),
                                eval_out: eval_out.clone(),
                                entropy: ent_f32,
                                uncertainty: step_u,
                                seat: owner_seat,
                                turn: state.turn_number,
                            };
                            match slot_opt {
                                None => vine_candidates.push(cand_entry),
                                Some(idx) => vine_candidates[idx] = cand_entry,
                            }
                        }
                    }

                    let (chosen_init, sample_probs, eff_temp, masked_any) = if *greedy {
                        let (idx, masked) = select_greedy_with_loop_guard(
                            &eval_out.logits,
                            &candidates,
                            &state,
                            &seat_loop_guards[guard_idx],
                            DEFAULT_LOOP_GUARD_MAX_REPEATS,
                        );
                        (idx, eval_out.probs.clone(), 0.0f32, masked)
                    } else {
                        let seat0_p = eval_out.seat_win_probs[0].clamp(0.0, 1.0);
                        let t = entropy_adaptive_temp(seat0_p, *temp_min, *temp_max);
                        if t <= 0.0 {
                            let (idx, masked) = select_greedy_with_loop_guard(
                                &eval_out.logits,
                                &candidates,
                                &state,
                                &seat_loop_guards[guard_idx],
                                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                            );
                            (idx, eval_out.probs.clone(), 0.0f32, masked)
                        } else {
                            let eps = if extras.subsurface_eps > 0.0
                                && is_subsurface_explore_surface(
                                    enc_actions.surface,
                                    &state.waiting_for,
                                ) {
                                extras.subsurface_eps
                            } else {
                                0.0
                            };
                            let (idx, sp, masked) = sample_stochastic_with_loop_guard(
                                &eval_out.logits,
                                t,
                                eps,
                                &candidates,
                                &state,
                                &seat_loop_guards[guard_idx],
                                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                                &mut rng,
                            );
                            (idx, sp, t, masked)
                        }
                    };

                    // Extract privileged labels and 8d snapshot BEFORE mutating `state`.
                    let (priv_labels, snapshot) = if record_this_seat && traj_buf.is_some() {
                        (
                            Some(encode_privileged_labels(
                                &state,
                                semantic_owner,
                                &seat_deck_profiles,
                                oracle,
                            )),
                            compute_state_snapshot(&state, semantic_owner),
                        )
                    } else {
                        (None, [0.0; 8])
                    };

                    let turn_before = state.turn_number;
                    let Ok(actual_chosen) = apply_with_ranked_fallback(
                        &mut state,
                        &mut history,
                        actor,
                        semantic_owner,
                        &candidates,
                        chosen_init,
                        &eval_out.logits,
                    ) else {
                        status = "apply_failed".to_string();
                        break;
                    };
                    let repeat_before = seat_loop_guards[guard_idx].exact_repeat_count_with_sfp(
                        pre_turn_phase,
                        pre_sfp,
                        &candidates[actual_chosen].action,
                    );
                    seat_loop_guards[guard_idx].record_action_with_fps(
                        pre_turn_phase,
                        pre_sfp,
                        pre_pfp,
                        &candidates[actual_chosen].action,
                    );
                    let loop_guard_intervened = masked_any || repeat_before >= 1;

                    if record_this_seat {
                        let behavior_logp = sample_probs
                            .get(actual_chosen)
                            .copied()
                            .unwrap_or(1.0 / candidates.len() as f32)
                            .max(1e-8)
                            .ln();
                        if enc_actions.surface == "priority" {
                            priority_decisions += 1;
                            if matches!(candidates[actual_chosen].action, GameAction::PassPriority)
                            {
                                priority_passes += 1;
                            }
                        }
                        entropy_sum += ent_f64;
                        entropy_count += 1;
                        total_decisions += 1;

                        if let Some(buf) = traj_buf.as_mut() {
                            let mut rec = build_trajectory_record(
                                &cfg.game_id,
                                owner_seat,
                                turn_before,
                                &enc_state,
                                &enc_actions,
                                priv_labels.as_ref(),
                                actual_chosen,
                                false,
                                None,
                                eval_out.probs,
                                behavior_logp,
                                eff_temp,
                                eval_out.value,
                                eval_out.value,
                            );
                            rec.policy_trainable = cfg.policy_trainable && !loop_guard_intervened;
                            buf.push(rec, snapshot);
                        }
                    }
                }
            }

            SeatPolicy::Mcts {
                evaluator,
                mcts_config,
                fallback_temp_min,
                fallback_temp_max,
                ..
            } => {
                let candidates = enhanced_candidate_actions(&state, semantic_owner);
                if candidates.is_empty() {
                    let contract = AiDecisionContract::issue(&state, semantic_owner);
                    let fallback = fallback_action(&state, &ai_configs[actor_seat], &contract);
                    let Some(act_fb) = fallback else {
                        status = "no_candidates".to_string();
                        break;
                    };
                    let ph_fb =
                        PublicHistoryTracker::prepare_action(&state, semantic_owner, &act_fb);
                    if apply_interaction(&mut state, actor, semantic_owner, act_fb).is_err() {
                        status = "apply_failed".to_string();
                        break;
                    }
                    if let Some(ph) = ph_fb {
                        history.finish_action(ph, &state);
                    }
                } else if candidates.len() == 1 {
                    let ph_one = PublicHistoryTracker::prepare_action(
                        &state,
                        semantic_owner,
                        &candidates[0].action,
                    );
                    if apply_interaction(
                        &mut state,
                        actor,
                        semantic_owner,
                        candidates[0].action.clone(),
                    )
                    .is_err()
                    {
                        status = "apply_failed".to_string();
                        break;
                    }
                    if let Some(ph) = ph_one {
                        history.finish_action(ph, &state);
                    }
                } else {
                    let enc_state = encode_state_with_history(
                        &state,
                        semantic_owner,
                        &seat_deck_profiles[owner_seat],
                        oracle,
                        Some(&history),
                    );
                    let enc_actions =
                        encode_actions(&state, semantic_owner, &enc_state, &candidates);
                    let root_eval = evaluator.evaluate(&enc_state, &enc_actions);

                    let (priv_labels, snapshot) = if record_this_seat && traj_buf.is_some() {
                        (
                            Some(encode_privileged_labels(
                                &state,
                                semantic_owner,
                                &seat_deck_profiles,
                                oracle,
                            )),
                            compute_state_snapshot(&state, semantic_owner),
                        )
                    } else {
                        (None, [0.0; 8])
                    };

                    let turn_before = state.turn_number;
                    let max_prior_prob = root_eval
                        .probs
                        .iter()
                        .copied()
                        .filter(|p| p.is_finite())
                        .fold(0.0f32, f32::max);
                    // Skip MCTS only on dead-obvious empty-stack non-combat, non-end-step priority windows
                    // (>=98.5% prior confidence); when `mcts_exclude_subsurface` is true, also restrict
                    // MCTS tree search strictly to `priority`, `attack`, `block`.
                    let trivial_priority = is_trivial_priority_skip(
                        enc_actions.surface,
                        state.phase,
                        state.stack.is_empty(),
                        max_prior_prob,
                    );
                    let do_search = mcts_config.num_sims > 0
                        && !trivial_priority
                        && should_run_mcts_for_surface(
                            enc_actions.surface,
                            &state.waiting_for,
                            candidates.len(),
                            extras.mcts_exclude_subsurface,
                        );

                    let guard_idx = actor_seat.min(seat_loop_guards.len() - 1);
                    let pre_turn_phase = (state.turn_number, state.phase);
                    let (pre_sfp, pre_pfp) = GreedyLoopGuard::fingerprints(&state);
                    let pre_state_revisited = seat_loop_guards[guard_idx]
                        .state_non_pass_count(pre_turn_phase, pre_sfp)
                        > 0;
                    let root_val_std_self = root_eval.val_std_self();
                    if record_this_seat
                        && !pre_state_revisited
                        && should_search_surface_for_state(
                            enc_actions.surface,
                            &state.waiting_for,
                            candidates.len(),
                        )
                    {
                        let step_u =
                            compute_decision_uncertainty(&root_eval.probs, root_val_std_self);
                        uncertainty_steps.push((actions_taken, step_u));
                    }

                    if do_search {
                        let (banned_root, any_banned) = seat_loop_guards[guard_idx]
                            .banned_mask_with_fps(
                                pre_turn_phase,
                                pre_sfp,
                                pre_pfp,
                                &candidates,
                                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                            );
                        let is_full_search = playout_cap_draw_is_full_with_uncertainty(
                            mcts_config,
                            extras.mcts_fast_sims,
                            extras.mcts_full_prob,
                            &root_eval.probs,
                            root_val_std_self,
                            extras.uncertainty_search_alpha,
                            &mut rng,
                        );
                        let fast_cfg_opt = if is_full_search {
                            None
                        } else {
                            Some(make_fast_mcts_config(mcts_config, extras.mcts_fast_sims))
                        };
                        let active_mcts_cfg = fast_cfg_opt.as_ref().unwrap_or(mcts_config);

                        let sim_base_seed = extras.policy_rng_seed.unwrap_or(cfg.seed);
                        let sim_seed = splitmix64(
                            sim_base_seed
                                ^ (actions_taken as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                ^ (owner_seat as u64 + 1),
                        );
                        let mcts_res = run_gumbel_mcts_with_history_and_mask(
                            &state,
                            semantic_owner,
                            actor,
                            &candidates,
                            &seat_deck_profiles,
                            oracle,
                            Some(&history),
                            evaluator.as_ref(),
                            active_mcts_cfg,
                            sim_seed,
                            Some(root_eval),
                            if any_banned { Some(&banned_root) } else { None },
                        );

                        let Ok(actual_chosen) = apply_with_ranked_fallback(
                            &mut state,
                            &mut history,
                            actor,
                            semantic_owner,
                            &candidates,
                            mcts_res.chosen,
                            &mcts_res.mcts_pi,
                        ) else {
                            status = "apply_failed".to_string();
                            break;
                        };
                        let repeat_before = seat_loop_guards[guard_idx]
                            .exact_repeat_count_with_sfp(
                                pre_turn_phase,
                                pre_sfp,
                                &candidates[actual_chosen].action,
                            );
                        seat_loop_guards[guard_idx].record_action_with_fps(
                            pre_turn_phase,
                            pre_sfp,
                            pre_pfp,
                            &candidates[actual_chosen].action,
                        );
                        let loop_guard_intervened = any_banned || repeat_before >= 1;

                        if record_this_seat {
                            let behavior_logp = mcts_res
                                .mcts_pi
                                .get(actual_chosen)
                                .copied()
                                .unwrap_or(1.0 / candidates.len() as f32)
                                .max(1e-8)
                                .ln();
                            if enc_actions.surface == "priority" {
                                priority_decisions += 1;
                                if matches!(
                                    candidates[actual_chosen].action,
                                    GameAction::PassPriority
                                ) {
                                    priority_passes += 1;
                                }
                            }
                            entropy_sum += shannon_entropy(&mcts_res.mcts_pi);
                            entropy_count += 1;
                            total_decisions += 1;
                            if mcts_res.sims_done > 0 {
                                if is_full_search {
                                    searched_decisions += 1;
                                } else {
                                    fast_searched_decisions += 1;
                                }
                            }

                            if let Some(buf) = traj_buf.as_mut() {
                                let rec = build_mcts_step_record(
                                    &cfg.game_id,
                                    owner_seat,
                                    turn_before,
                                    &enc_state,
                                    &enc_actions,
                                    priv_labels.as_ref(),
                                    actual_chosen,
                                    is_full_search && !loop_guard_intervened,
                                    cfg.policy_trainable && !loop_guard_intervened,
                                    mcts_res.sims_done,
                                    mcts_res.mcts_pi,
                                    mcts_res.prior_pi,
                                    behavior_logp,
                                    mcts_res.mcts_q,
                                    mcts_res.root_value,
                                );
                                buf.push(rec, snapshot);
                            }
                        }
                    } else {
                        // Non-searched minor/detoxed sub-surface: fast policy + generic loop guard.
                        let (chosen_init, sample_probs, eff_temp, masked_any) =
                            if mcts_config.eval_mode {
                                let (idx, masked) = select_greedy_with_loop_guard(
                                    &root_eval.logits,
                                    &candidates,
                                    &state,
                                    &seat_loop_guards[guard_idx],
                                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                                );
                                (idx, root_eval.probs.clone(), 0.0, masked)
                            } else {
                                let seat0_p = root_eval.seat_win_probs[0].clamp(0.0, 1.0);
                                let t = entropy_adaptive_temp(
                                    seat0_p,
                                    *fallback_temp_min,
                                    *fallback_temp_max,
                                );
                                if t <= 0.0 {
                                    let (idx, masked) = select_greedy_with_loop_guard(
                                        &root_eval.logits,
                                        &candidates,
                                        &state,
                                        &seat_loop_guards[guard_idx],
                                        DEFAULT_LOOP_GUARD_MAX_REPEATS,
                                    );
                                    (idx, root_eval.probs.clone(), 0.0, masked)
                                } else {
                                    let eps = if extras.subsurface_eps > 0.0
                                        && is_subsurface_explore_surface(
                                            enc_actions.surface,
                                            &state.waiting_for,
                                        ) {
                                        extras.subsurface_eps
                                    } else {
                                        0.0
                                    };
                                    let (idx, sp, masked) = sample_stochastic_with_loop_guard(
                                        &root_eval.logits,
                                        t,
                                        eps,
                                        &candidates,
                                        &state,
                                        &seat_loop_guards[guard_idx],
                                        DEFAULT_LOOP_GUARD_MAX_REPEATS,
                                        &mut rng,
                                    );
                                    (idx, sp, t, masked)
                                }
                            };

                        let Ok(actual_chosen) = apply_with_ranked_fallback(
                            &mut state,
                            &mut history,
                            actor,
                            semantic_owner,
                            &candidates,
                            chosen_init,
                            &root_eval.logits,
                        ) else {
                            status = "apply_failed".to_string();
                            break;
                        };
                        let repeat_before = seat_loop_guards[guard_idx]
                            .exact_repeat_count_with_sfp(
                                pre_turn_phase,
                                pre_sfp,
                                &candidates[actual_chosen].action,
                            );
                        seat_loop_guards[guard_idx].record_action_with_fps(
                            pre_turn_phase,
                            pre_sfp,
                            pre_pfp,
                            &candidates[actual_chosen].action,
                        );
                        let loop_guard_intervened = masked_any || repeat_before >= 1;

                        if record_this_seat {
                            let behavior_logp = sample_probs
                                .get(actual_chosen)
                                .copied()
                                .unwrap_or(1.0 / candidates.len() as f32)
                                .max(1e-8)
                                .ln();
                            entropy_sum += shannon_entropy(&root_eval.probs);
                            entropy_count += 1;
                            total_decisions += 1;

                            if let Some(buf) = traj_buf.as_mut() {
                                let mut rec = build_trajectory_record(
                                    &cfg.game_id,
                                    owner_seat,
                                    turn_before,
                                    &enc_state,
                                    &enc_actions,
                                    priv_labels.as_ref(),
                                    actual_chosen,
                                    false,
                                    None,
                                    root_eval.probs,
                                    behavior_logp,
                                    eff_temp,
                                    root_eval.value,
                                    root_eval.value,
                                );
                                rec.policy_trainable =
                                    cfg.policy_trainable && !loop_guard_intervened;
                                buf.push(rec, snapshot);
                            }
                        }
                    }
                }
            }
        }

        actions_taken += 1;
        if let Some(buf) = traj_buf.as_mut() {
            buf.maybe_record_t3_health(&state);
        }
    }

    let mut final_records = match traj_buf {
        Some(buf) => buf.finalize(&state, winner_seat),
        None => Vec::new(),
    };
    let searched_final = final_records
        .iter()
        .filter(|r| r.searched)
        .count()
        .max(searched_decisions);
    let main_decisions = final_records.len().max(total_decisions);

    // V11.2 Bootstrapped Boltzmann-CE VinePPO: run multi-rollout CRN counterfactual rollouts from
    // highest-entropy Searchless fork states after the main game finishes naturally and within timeout.
    let mut vine_forks = 0usize;
    let mut vine_branches_completed = 0usize;
    let mut vine_records = 0usize;
    let within_timeout = deadline.is_none_or(|dl| Instant::now() < dl);
    if vine_active && natural && winner_seat >= 0 && within_timeout && !vine_candidates.is_empty() {
        let turns: Vec<u32> = vine_candidates.iter().map(|c| c.turn).collect();
        let scores: Vec<f32> = vine_candidates
            .iter()
            .map(|c| {
                if extras.vine_uncertainty_select {
                    c.uncertainty
                } else {
                    c.entropy
                }
            })
            .collect();
        let fork_idxs = select_vine_fork_indices(&turns, &scores, extras.vine_forks_per_game);
        let max_branch_actions = cfg.action_cap.min(2000).max(1);
        let n_rollouts = extras.vine_rollouts.max(1);

        for f_idx in fork_idxs {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    break;
                }
            }
            let fork = &vine_candidates[f_idx];
            let branch_actions =
                select_distinct_vine_actions(&fork.eval_out.probs, extras.vine_branches, &mut rng);
            if branch_actions.len() < 2 {
                continue;
            }

            // Pre-apply each branch action once from the cloned fork state.
            let mut valid_branches: Vec<(usize, GameState, PublicHistoryTracker)> =
                Vec::with_capacity(branch_actions.len());
            for &a_i in &branch_actions {
                let mut b_state = fork.state.clone();
                let mut b_history = fork.history.clone();
                let ph = PublicHistoryTracker::prepare_action(
                    &b_state,
                    fork.semantic_owner,
                    &fork.candidates[a_i].action,
                );
                if apply_interaction(
                    &mut b_state,
                    fork.actor,
                    fork.semantic_owner,
                    fork.candidates[a_i].action.clone(),
                )
                .is_err()
                {
                    continue;
                }
                if let Some(p) = ph {
                    b_history.finish_action(p, &b_state);
                }
                valid_branches.push((a_i, b_state, b_history));
            }
            if valid_branches.len() < 2 {
                continue;
            }
            vine_forks += 1;

            let mut branch_sums = vec![0.0f32; valid_branches.len()];
            let mut branch_counts = vec![0usize; valid_branches.len()];

            // V11.2 CRN multi-rollout streams: all branches in rollout `r_idx` share the exact
            // same downstream policy RNG seed `b_seed`.
            for r_idx in 0..n_rollouts {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        break;
                    }
                }
                let b_seed = vine_fork_rollout_seed(
                    policy_rng_seed,
                    f_idx.wrapping_mul(31).wrapping_add(r_idx),
                );
                let mut round_rets: Vec<Option<f32>> = vec![None; valid_branches.len()];
                let mut hit_deadline = false;
                for (b_pos, (_, post_state, post_history)) in valid_branches.iter().enumerate() {
                    if let Some(dl) = deadline {
                        if Instant::now() >= dl {
                            hit_deadline = true;
                            break;
                        }
                    }
                    let mut b_rng = ChaCha20Rng::seed_from_u64(b_seed);
                    if let Some(ret) = rollout_vine_branch_bootstrapped(
                        post_state.clone(),
                        post_history.clone(),
                        fork.seat,
                        fork.turn,
                        extras.vine_max_turns,
                        extras.vine_rollout_temp,
                        extras.vine_rollout_sims,
                        seat_policies,
                        &seat_deck_profiles,
                        oracle,
                        ai_session.as_ref(),
                        &ai_configs,
                        &all_players,
                        max_branch_actions,
                        cfg.turn_cap,
                        deadline,
                        &mut b_rng,
                    ) {
                        vine_branches_completed += 1;
                        round_rets[b_pos] = Some(ret);
                    }
                }
                // Keep strict CRN pairing across completed rounds when deadline expires mid-round
                // on `r_idx > 0`; on `r_idx == 0`, keep all completed branches from round 0.
                if hit_deadline && r_idx > 0 {
                    break;
                }
                for (b_pos, ret_opt) in round_rets.into_iter().enumerate() {
                    if let Some(ret) = ret_opt {
                        branch_sums[b_pos] += ret;
                        branch_counts[b_pos] += 1;
                    }
                }
                if hit_deadline {
                    break;
                }
            }

            let mut branch_q: Vec<(usize, f32)> = Vec::with_capacity(valid_branches.len());
            for (b_pos, (a_i, _, _)) in valid_branches.iter().enumerate() {
                if branch_counts[b_pos] > 0 {
                    branch_q.push((*a_i, branch_sums[b_pos] / (branch_counts[b_pos] as f32)));
                }
            }

            if let Some((vine_pi, adv_span, best_action)) =
                compute_vine_target_pi(&fork.eval_out.probs, &branch_q, extras.vine_tau)
            {
                let best_q = branch_q
                    .iter()
                    .find(|&&(a, _)| a == best_action)
                    .map(|&(_, q)| q)
                    .unwrap_or(0.0);
                let priv_labels = encode_privileged_labels(
                    &fork.state,
                    fork.semantic_owner,
                    &seat_deck_profiles,
                    oracle,
                );
                let n_act = fork.candidates.len();
                let prior_p = fork
                    .eval_out
                    .probs
                    .get(best_action)
                    .copied()
                    .unwrap_or(1.0 / (n_act.max(1) as f32));
                let behavior_logp = prior_p.max(1e-6).ln();
                let mut rec = build_trajectory_record(
                    &cfg.game_id,
                    fork.seat,
                    fork.turn,
                    &fork.enc_state,
                    &fork.enc_actions,
                    Some(&priv_labels),
                    best_action,
                    false,
                    Some(vine_pi),
                    fork.eval_out.probs.clone(),
                    behavior_logp,
                    1.0,
                    sanitize_f32(best_q),
                    fork.eval_out.value,
                );
                rec.is_vine_mc = true;
                rec.policy_trainable = true;
                rec.vine_adv = Some(sanitize_f32(adv_span));
                rec.grpo_group_id = None;
                final_records.push(rec);
                vine_records += 1;
            }
        }
    }

    let summary = GameSummaryRecord {
        game_id: cfg.game_id.clone(),
        seed: cfg.seed,
        num_players,
        decks: deck_names,
        winner_seat,
        natural,
        status,
        turns: state.turn_number,
        policy_trainable: cfg.policy_trainable && natural,
        is_teacher: cfg.is_teacher,
        elim_order,
        seat_policies: seat_labels,
        decisions: main_decisions,
        searched_decisions: searched_final,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        grpo_group_id: extras.grpo_group_id.clone(),
    };

    uncertainty_steps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut top_uncertainty_steps: Vec<usize> = Vec::with_capacity(12);
    let mut top_u_sum = 0.0f32;
    for (step_idx, u_val) in uncertainty_steps {
        if top_uncertainty_steps.len() >= 12 {
            break;
        }
        if !top_uncertainty_steps.contains(&step_idx) {
            top_uncertainty_steps.push(step_idx);
            top_u_sum += u_val;
        }
    }
    let mean_top_uncertainty = if top_uncertainty_steps.is_empty() {
        0.0
    } else {
        top_u_sum / (top_uncertainty_steps.len() as f32)
    };

    SingleGameOutcome {
        summary,
        records: final_records,
        priority_decisions,
        priority_passes,
        entropy_sum,
        entropy_count,
        initial_hands,
        kept_hands,
        first_player,
        fast_searched_decisions,
        vine_forks,
        vine_branches_completed,
        vine_records,
        top_uncertainty_steps,
        mean_top_uncertainty,
    }
}

/// Sample `num_players` decks from `pool` (preferring distinct decks when `pool.len() >= num_players`).
fn sample_pod_indices(pool_len: usize, num_players: usize, rng: &mut impl Rng) -> Vec<usize> {
    if pool_len == 0 {
        return Vec::new();
    }
    if pool_len >= num_players {
        let mut idxs: Vec<usize> = (0..pool_len).collect();
        idxs.shuffle(rng);
        idxs.truncate(num_players);
        idxs
    } else {
        (0..num_players)
            .map(|_| rng.random_range(0..pool_len))
            .collect()
    }
}

/// Sample `num_players` deck indices using optional positive `weights` and 1v1 `mirror_prob`.
///
/// - Falls back to uniform weights if `weights` is empty, has length != `pool_len`, or has no
///   positive finite entries.
/// - For `num_players == 2` and `rng.random::<f32>() < mirror_prob.clamp(0.0, 1.0)`, draws one
///   deck `d` from the weighted categorical distribution and returns `vec![d, d]` (mirror match).
/// - Otherwise draws `num_players` distinct decks without replacement when `pool_len >= num_players`.
pub(crate) fn sample_weighted_pod_indices(
    pool_len: usize,
    num_players: usize,
    weights: &[f32],
    mirror_prob: f32,
    rng: &mut impl Rng,
) -> Vec<usize> {
    if pool_len == 0 || num_players == 0 {
        return Vec::new();
    }

    let norm_weights: Vec<f32> = if weights.len() == pool_len {
        let cleaned: Vec<f32> = weights
            .iter()
            .map(|&w| if w.is_finite() && w > 0.0 { w } else { 0.0 })
            .collect();
        let total: f32 = cleaned.iter().copied().sum();
        if total > 0.0 && total.is_finite() {
            cleaned.into_iter().map(|w| w / total).collect()
        } else {
            vec![1.0 / (pool_len as f32); pool_len]
        }
    } else {
        vec![1.0 / (pool_len as f32); pool_len]
    };

    let mp = if mirror_prob.is_finite() {
        mirror_prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if num_players == 2 && mp > 0.0 && rng.random::<f32>() < mp {
        let d = sample_categorical(&norm_weights, rng);
        return vec![d, d];
    }

    if pool_len >= num_players {
        let mut picked = Vec::with_capacity(num_players);
        let mut available = vec![true; pool_len];
        let mut rem_weights = norm_weights;
        for _ in 0..num_players {
            let rem_sum: f32 = rem_weights.iter().copied().sum();
            let candidate = if rem_sum > 0.0 && rem_sum.is_finite() {
                sample_categorical(&rem_weights, rng)
            } else {
                let rem_idxs: Vec<usize> = (0..pool_len).filter(|&i| available[i]).collect();
                rem_idxs[rng.random_range(0..rem_idxs.len())]
            };
            let chosen = if available[candidate] {
                candidate
            } else {
                let rem_idxs: Vec<usize> = (0..pool_len).filter(|&i| available[i]).collect();
                rem_idxs[rng.random_range(0..rem_idxs.len())]
            };
            available[chosen] = false;
            rem_weights[chosen] = 0.0;
            picked.push(chosen);
        }
        picked
    } else {
        (0..num_players)
            .map(|_| sample_categorical(&norm_weights, rng))
            .collect()
    }
}

/// Stage 0: Run parallel `PhaseAI` vs `PhaseAI` teacher corpus collection, recording ALL seats.
pub fn run_teacher_collection(
    db: &CardDatabase,
    decks: &[LoadedDeck],
    oracle: Option<&OracleTextTable>,
    cfg: &TeacherConfig,
) -> Result<serde_json::Value, String> {
    if decks.is_empty() {
        return Err("no decks provided for teacher collection".to_string());
    }
    let writer = TrajectoryWriter::create(&cfg.out_dir)?;
    let t0 = Instant::now();
    let completed = AtomicUsize::new(0);
    let natural_cnt = AtomicUsize::new(0);

    // Pre-schedule deterministic game seeds & pods on the main thread for reproducibility.
    let mut sched_rng = ChaCha20Rng::seed_from_u64(cfg.seed);
    let schedule: Vec<(usize, u64, Vec<usize>)> = (0..cfg.num_games)
        .map(|i| {
            let g_seed = splitmix64(cfg.seed.wrapping_add(i as u64 + 1));
            let pod = sample_pod_indices(decks.len(), cfg.num_players, &mut sched_rng);
            (i, g_seed, pod)
        })
        .collect();

    let diff_label = format!("phase_ai:{:?}", cfg.difficulty);
    let report_every = (cfg.num_games / 10).clamp(1, 50);

    let outcomes: Vec<Result<SingleGameOutcome, String>> = schedule
        .into_par_iter()
        .map(|(idx, g_seed, pod_idxs)| {
            let pod_refs: Vec<&LoadedDeck> = pod_idxs.iter().map(|&pi| &decks[pi]).collect();
            let seat_policies: Vec<SeatPolicy> = (0..cfg.num_players)
                .map(|_| SeatPolicy::PhaseAi {
                    difficulty: cfg.difficulty,
                    label: diff_label.clone(),
                })
                .collect();
            let game_cfg = SingleGameConfig {
                game_id: format!("t{idx:06}"),
                seed: g_seed,
                is_commander: cfg.is_commander,
                is_teacher: true,
                policy_trainable: true,
                record_seats: vec![true; cfg.num_players],
                priority_rate: cfg.priority_rate,
                combat_rate: cfg.combat_rate,
                action_cap: cfg.action_cap,
                turn_cap: cfg.turn_cap,
                game_timeout_sec: cfg.game_timeout_sec,
                measurement_mode: false,
                audit_hands: false,
            };

            let outcome = play_single_game(db, &pod_refs, &seat_policies, oracle, &game_cfg);
            writer.write_game(&outcome.summary, &outcome.records)?;

            let done_now = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if outcome.summary.natural {
                natural_cnt.fetch_add(1, Ordering::Relaxed);
            }
            if done_now % report_every == 0 || done_now == cfg.num_games {
                let dt = t0.elapsed().as_secs_f64().max(1e-3);
                let nat = natural_cnt.load(Ordering::Relaxed);
                let gph = (nat as f64) / (dt / 3600.0);
                println!(
                    "[teacher] {done_now}/{} games | natural={nat} ({:.1}%) | {:.0} games/hr",
                    cfg.num_games,
                    100.0 * nat as f64 / done_now as f64,
                    gph
                );
            }
            Ok(outcome)
        })
        .collect();

    let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut tot_pri = 0usize;
    let mut tot_pass = 0usize;
    let mut tot_decisions = 0usize;
    let mut seat0_wins = 0usize;
    let mut nat_games = 0usize;

    for res in outcomes {
        let out = res?;
        *status_counts.entry(out.summary.status.clone()).or_insert(0) += 1;
        tot_pri += out.priority_decisions;
        tot_pass += out.priority_passes;
        tot_decisions += out.summary.decisions;
        if out.summary.natural && out.summary.winner_seat >= 0 {
            nat_games += 1;
            if out.summary.winner_seat == 0 {
                seat0_wins += 1;
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
    let mut extra = serde_json::Map::new();
    extra.insert("mode".into(), serde_json::json!("teacher"));
    extra.insert("difficulty".into(), serde_json::json!(diff_label));
    extra.insert("num_players".into(), serde_json::json!(cfg.num_players));
    extra.insert("is_commander".into(), serde_json::json!(cfg.is_commander));
    extra.insert(
        "elapsed_sec".into(),
        serde_json::json!((elapsed * 100.0).round() / 100.0),
    );
    extra.insert(
        "games_per_hour".into(),
        serde_json::json!(((nat_games as f64 / (elapsed / 3600.0)) * 10.0).round() / 10.0),
    );
    extra.insert(
        "decisions_per_sec".into(),
        serde_json::json!(((tot_decisions as f64 / elapsed) * 10.0).round() / 10.0),
    );
    extra.insert(
        "natural_rate".into(),
        serde_json::json!(if cfg.num_games > 0 {
            nat_games as f64 / cfg.num_games as f64
        } else {
            0.0
        }),
    );
    extra.insert("seat0_wins".into(), serde_json::json!(seat0_wins));
    extra.insert(
        "pass_prob".into(),
        serde_json::json!(if tot_pri > 0 {
            tot_pass as f64 / tot_pri as f64
        } else {
            0.0
        }),
    );
    extra.insert("status_counts".into(), serde_json::json!(status_counts));

    writer.finish_and_write_done(extra)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HybridTrack {
    Searchless,
    Mcts,
}

#[derive(Clone, Debug)]
struct ScheduledHybridGame {
    idx: usize,
    seed: u64,
    policy_rng_seed: Option<u64>,
    grpo_group_id: Option<String>,
    temp_min: f32,
    temp_max: f32,
    track: HybridTrack,
    pod_idxs: Vec<usize>,
    /// `None` => all seats are latest self-play (all seats recorded).
    /// `Some(seat)` => league game where `seat` is latest learner and other seats are PFSP/PhaseAI.
    league_learner_seat: Option<usize>,
    opp_is_phase_ai: bool,
    opp_model_idx: Option<usize>,
}

/// Compute the V10.3 Within-Group Portfolio Temperature Ladder `(temp_min, temp_max)` for
/// member `member_idx` in a GRPO group of size `group_size`.
///
/// For `group_size > 1`, scales base `(temp_min, temp_max)` by
/// `scale = 0.55 + 0.85 * (member_idx / (group_size - 1))` (for `K=4`: `[0.55, 0.833, 1.117, 1.40]`),
/// clamped to `[0.15, 1.65]` with `temp_max >= temp_min`.
pub(crate) fn grpo_member_temps(
    base_temp_min: f32,
    base_temp_max: f32,
    member_idx: usize,
    group_size: usize,
) -> (f32, f32) {
    if group_size <= 1 {
        let t_min = base_temp_min.max(0.0);
        let t_max = base_temp_max.max(t_min);
        return (t_min, t_max);
    }
    let frac = (member_idx.min(group_size - 1) as f32) / ((group_size - 1) as f32);
    let scale = 0.55 + 0.85 * frac;
    let t_min = (base_temp_min * scale).clamp(0.15, 1.65);
    let t_max = (base_temp_max * scale).clamp(t_min, 1.65);
    (t_min, t_max)
}

#[allow(clippy::too_many_arguments)]
fn schedule_hybrid_games(
    deck_count: usize,
    num_players: usize,
    searchless_games: usize,
    mcts_games: usize,
    grpo_group_size: usize,
    seed: u64,
    deck_weights: &[f32],
    mirror_prob: f32,
    phase_ai_prob: f32,
    latest_self_prob: f32,
    opp_model_count: usize,
    temp_min: f32,
    temp_max: f32,
) -> Vec<ScheduledHybridGame> {
    let total_games = searchless_games + mcts_games;
    let mut sched_rng = ChaCha20Rng::seed_from_u64(seed);
    let mut schedule: Vec<ScheduledHybridGame> = Vec::with_capacity(total_games);

    let phase_prob = phase_ai_prob.clamp(0.0, 1.0);
    let latest_prob = latest_self_prob.clamp(0.0, 1.0 - phase_prob);
    let k = grpo_group_size.max(1);
    let shard_tag = seed & 0xFFFF;
    let seats_mod = num_players.max(1);

    let draw_matchup = |seat_counter: usize, rng: &mut ChaCha20Rng| {
        let u = rng.random::<f32>();
        if u < phase_prob {
            (Some(seat_counter % seats_mod), true, None)
        } else if u < phase_prob + latest_prob || opp_model_count == 0 {
            (None, false, None)
        } else {
            let m_idx = rng.random_range(0..opp_model_count);
            (Some(seat_counter % seats_mod), false, Some(m_idx))
        }
    };

    // 1. Searchless track (`0..searchless_games`): GRPO same-seed groups when `k > 1`.
    if k > 1 {
        let num_groups = searchless_games.div_ceil(k);
        for group_idx in 0..num_groups {
            let g_seed = splitmix64(seed.wrapping_add(group_idx as u64 + 1));
            let pod_idxs = sample_weighted_pod_indices(
                deck_count,
                num_players,
                deck_weights,
                mirror_prob,
                &mut sched_rng,
            );
            let (league_learner_seat, opp_is_phase_ai, opp_model_idx) =
                draw_matchup(group_idx, &mut sched_rng);
            let group_id = format!("s{shard_tag:04x}_g{group_idx:05}");

            for member_idx in 0..k {
                let i = group_idx * k + member_idx;
                if i >= searchless_games {
                    break;
                }
                let policy_rng_seed = Some(g_seed ^ splitmix64(member_idx as u64 + 1));
                let (m_tmin, m_tmax) = grpo_member_temps(temp_min, temp_max, member_idx, k);
                schedule.push(ScheduledHybridGame {
                    idx: i,
                    seed: g_seed,
                    policy_rng_seed,
                    grpo_group_id: Some(group_id.clone()),
                    temp_min: m_tmin,
                    temp_max: m_tmax,
                    track: HybridTrack::Searchless,
                    pod_idxs: pod_idxs.clone(),
                    league_learner_seat,
                    opp_is_phase_ai,
                    opp_model_idx,
                });
            }
        }
    } else {
        for i in 0..searchless_games {
            let g_seed = splitmix64(seed.wrapping_add(i as u64 + 1));
            let pod_idxs = sample_weighted_pod_indices(
                deck_count,
                num_players,
                deck_weights,
                mirror_prob,
                &mut sched_rng,
            );
            let (league_learner_seat, opp_is_phase_ai, opp_model_idx) =
                draw_matchup(i, &mut sched_rng);
            schedule.push(ScheduledHybridGame {
                idx: i,
                seed: g_seed,
                policy_rng_seed: None,
                grpo_group_id: None,
                temp_min,
                temp_max,
                track: HybridTrack::Searchless,
                pod_idxs,
                league_learner_seat,
                opp_is_phase_ai,
                opp_model_idx,
            });
        }
    }

    // 2. MCTS track (`searchless_games..total_games`): independent diverse seeds, `grpo_group_id = None`.
    for i in searchless_games..total_games {
        let g_seed = splitmix64(seed.wrapping_add(i as u64 + 1));
        let pod_idxs = sample_weighted_pod_indices(
            deck_count,
            num_players,
            deck_weights,
            mirror_prob,
            &mut sched_rng,
        );
        let (league_learner_seat, opp_is_phase_ai, opp_model_idx) =
            draw_matchup(i, &mut sched_rng);
        schedule.push(ScheduledHybridGame {
            idx: i,
            seed: g_seed,
            policy_rng_seed: None,
            grpo_group_id: None,
            temp_min,
            temp_max,
            track: HybridTrack::Mcts,
            pod_idxs,
            league_learner_seat,
            opp_is_phase_ai,
            opp_model_idx,
        });
    }

    schedule
}

/// V10/V10.3 Hybrid Self-Play: runs Searchless (Entropy-Adaptive Temp + optional GRPO same-seed
/// groups) + Deep O(1)-Fork MCTS tracks with PFSP historical opponent pool, adaptive deck weights,
/// optional 1v1 mirror matches, unbiased sub-surface exploration, and PhaseAI anchoring.
pub fn run_hybrid_selfplay(
    db: &CardDatabase,
    decks: &[LoadedDeck],
    oracle: Option<&OracleTextTable>,
    cfg: &HybridSelfPlayConfig,
) -> Result<serde_json::Value, String> {
    if decks.is_empty() {
        return Err("no decks provided for hybrid self-play".to_string());
    }
    let total_games = cfg.searchless_games + cfg.mcts_games;
    if total_games == 0 {
        return Err("both searchless_games and mcts_games are 0".to_string());
    }

    let writer = TrajectoryWriter::create_with_format(&cfg.out_dir, cfg.traj_format)?;
    let t0 = Instant::now();
    let completed = AtomicUsize::new(0);
    let natural_cnt = AtomicUsize::new(0);

    let effective_grpo_k = cfg.grpo_group_size.max(1);
    let schedule = schedule_hybrid_games(
        decks.len(),
        cfg.num_players,
        cfg.searchless_games,
        cfg.mcts_games,
        effective_grpo_k,
        cfg.seed,
        &cfg.deck_weights,
        cfg.mirror_prob,
        cfg.phase_ai_prob,
        cfg.latest_self_prob,
        cfg.opp_models.len(),
        cfg.temp_min,
        cfg.temp_max,
    );
    let scheduled_mirror_games = schedule
        .iter()
        .filter(|j| j.pod_idxs.len() == 2 && j.pod_idxs[0] == j.pod_idxs[1])
        .count();
    let scheduled_grpo_groups = if effective_grpo_k > 1 {
        cfg.searchless_games.div_ceil(effective_grpo_k)
    } else {
        0
    };

    let report_every = (total_games / 10).clamp(1, 50);

    // LPT (Longest-Processing-Time-First) dynamic work queue:
    // Put slow MCTS games FIRST and fast Searchless games SECOND, and pull dynamically via an
    // atomic cursor across all rayon worker threads so every core starts on MCTS at t=0 and
    // seamlessly fills tail idle slots with 0.5s Searchless games (zero tail straggler waste).
    let mut exec_order: Vec<usize> = Vec::with_capacity(total_games);
    for (idx, job) in schedule.iter().enumerate() {
        if matches!(job.track, HybridTrack::Mcts) {
            exec_order.push(idx);
        }
    }
    for (idx, job) in schedule.iter().enumerate() {
        if matches!(job.track, HybridTrack::Searchless) {
            exec_order.push(idx);
        }
    }
    let next_cursor = AtomicUsize::new(0);
    let num_workers = rayon::current_num_threads().max(1).min(total_games.max(1));

    let worker_batches: Vec<Vec<Result<(ScheduledHybridGame, SingleGameOutcome), String>>> =
        (0..num_workers)
            .into_par_iter()
            .map(|_| {
                let mut local_out: Vec<Result<(ScheduledHybridGame, SingleGameOutcome), String>> =
                    Vec::new();
                loop {
                    let pos = next_cursor.fetch_add(1, Ordering::Relaxed);
                    if pos >= total_games {
                        break;
                    }
                    let job = schedule[exec_order[pos]].clone();
                    let pod_refs: Vec<&LoadedDeck> =
                        job.pod_idxs.iter().map(|&pi| &decks[pi]).collect();

                    let make_learner_policy = || match job.track {
                        HybridTrack::Searchless => SeatPolicy::Searchless {
                            evaluator: Arc::clone(&cfg.latest_model),
                            temp_min: job.temp_min,
                            temp_max: job.temp_max,
                            greedy: false,
                            label: format!("searchless:{}", cfg.latest_model.name()),
                        },
                        HybridTrack::Mcts => SeatPolicy::Mcts {
                            evaluator: Arc::clone(&cfg.latest_model),
                            mcts_config: cfg.mcts_config.clone(),
                            fallback_temp_min: job.temp_min,
                            fallback_temp_max: job.temp_max,
                            label: format!(
                                "mcts({}):{}",
                                cfg.mcts_config.num_sims,
                                cfg.latest_model.name()
                            ),
                        },
                    };

                    let mut seat_policies = Vec::with_capacity(cfg.num_players);
                    let mut record_seats = vec![false; cfg.num_players];

                    match job.league_learner_seat {
                        None => {
                            // Pure latest-vs-latest self-play: record ALL seats.
                            for s in 0..cfg.num_players {
                                seat_policies.push(make_learner_policy());
                                record_seats[s] = true;
                            }
                        }
                        Some(learner_seat) => {
                            for s in 0..cfg.num_players {
                                if s == learner_seat {
                                    seat_policies.push(make_learner_policy());
                                    record_seats[s] = true;
                                } else if job.opp_is_phase_ai {
                                    seat_policies.push(SeatPolicy::PhaseAi {
                                        difficulty: cfg.phase_ai_difficulty,
                                        label: format!("phase_ai:{:?}", cfg.phase_ai_difficulty),
                                    });
                                } else if let Some(mi) = job.opp_model_idx {
                                    let opp_ev = Arc::clone(&cfg.opp_models[mi]);
                                    seat_policies.push(SeatPolicy::Searchless {
                                        label: format!("pfsp:{}", opp_ev.name()),
                                        evaluator: opp_ev,
                                        temp_min: cfg.temp_min,
                                        temp_max: cfg.temp_max,
                                        greedy: cfg.opp_greedy,
                                    });
                                } else {
                                    seat_policies.push(make_learner_policy());
                                }
                            }
                        }
                    }

                    let prefix = match job.track {
                        HybridTrack::Searchless => "sl",
                        HybridTrack::Mcts => "mc",
                    };
                    let game_cfg = SingleGameConfig {
                        game_id: format!("{prefix}{:06}", job.idx),
                        seed: job.seed,
                        is_commander: cfg.is_commander,
                        is_teacher: false,
                        policy_trainable: true,
                        record_seats,
                        priority_rate: 1.0,
                        combat_rate: 1.0,
                        action_cap: cfg.action_cap,
                        turn_cap: cfg.turn_cap,
                        game_timeout_sec: cfg.game_timeout_sec,
                        measurement_mode: false,
                        audit_hands: false,
                    };
                    let enable_vine = matches!(job.track, HybridTrack::Searchless)
                        && cfg.vine_forks_per_game > 0
                        && cfg.vine_branches >= 2
                        && is_vine_game_selected(cfg.seed, job.idx, cfg.vine_game_frac);
                    let eff_mcts_full_prob = if cfg.mcts_full_prob.is_finite() {
                        cfg.mcts_full_prob.clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let eff_vine_rollouts = cfg.vine_rollouts.max(1);
                    let eff_vine_tau = if cfg.vine_tau.is_finite() {
                        cfg.vine_tau.max(0.05)
                    } else {
                        0.25
                    };
                    let game_extras = SingleGameExtras {
                        grpo_group_id: job.grpo_group_id.clone(),
                        policy_rng_seed: job.policy_rng_seed,
                        subsurface_eps: cfg.subsurface_eps,
                        vine_forks_per_game: if enable_vine {
                            cfg.vine_forks_per_game
                        } else {
                            0
                        },
                        vine_branches: if enable_vine { cfg.vine_branches } else { 0 },
                        vine_max_turns: cfg.vine_max_turns,
                        vine_rollouts: eff_vine_rollouts,
                        vine_tau: eff_vine_tau,
                        mcts_exclude_subsurface: cfg.mcts_exclude_subsurface,
                        mcts_fast_sims: if matches!(job.track, HybridTrack::Mcts) {
                            cfg.mcts_fast_sims
                        } else {
                            0
                        },
                        mcts_full_prob: if matches!(job.track, HybridTrack::Mcts) {
                            eff_mcts_full_prob
                        } else {
                            1.0
                        },
                        uncertainty_search_alpha: if matches!(job.track, HybridTrack::Mcts) {
                            if cfg.uncertainty_search_alpha.is_finite() {
                                cfg.uncertainty_search_alpha.clamp(0.0, 1.0)
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        },
                        vine_uncertainty_select: cfg.vine_uncertainty_select,
                        vine_rollout_temp: if cfg.vine_rollout_temp.is_finite() {
                            cfg.vine_rollout_temp.max(0.0)
                        } else {
                            0.0
                        },
                        vine_rollout_sims: cfg.vine_rollout_sims,
                    };

                    let outcome = play_single_game_with_extras(
                        db,
                        &pod_refs,
                        &seat_policies,
                        oracle,
                        &game_cfg,
                        &game_extras,
                    );
                    if let Err(err) = writer.write_game(&outcome.summary, &outcome.records) {
                        local_out.push(Err(err));
                        continue;
                    }

                    let done_now = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    if outcome.summary.natural {
                        natural_cnt.fetch_add(1, Ordering::Relaxed);
                    }
                    if done_now % report_every == 0 || done_now == total_games {
                        let dt = t0.elapsed().as_secs_f64().max(1e-3);
                        let nat = natural_cnt.load(Ordering::Relaxed);
                        let gph = (nat as f64) / (dt / 3600.0);
                        println!(
                            "[selfplay] {done_now}/{total_games} games (sl={}, mcts={}) | natural={nat} ({:.1}%) | {:.0} games/hr",
                            cfg.searchless_games,
                            cfg.mcts_games,
                            100.0 * nat as f64 / done_now as f64,
                            gph
                        );
                    }
                    local_out.push(Ok((job, outcome)));
                }
                local_out
            })
            .collect();
    let outcomes: Vec<Result<(ScheduledHybridGame, SingleGameOutcome), String>> = worker_batches
        .into_iter()
        .flatten()
        .collect();

    let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut nat_games = 0usize;
    let mut sl_nat = 0usize;
    let mut mc_nat = 0usize;
    let mut tot_decisions = 0usize;
    let mut tot_searched = 0usize;
    let mut tot_fast_searched = 0usize;
    let mut tot_pri = 0usize;
    let mut tot_pass = 0usize;
    let mut ent_sum = 0.0f64;
    let mut ent_cnt = 0usize;
    let mut league_games = 0usize;
    let mut league_wins = 0usize;
    let mut vs_phase_games = 0usize;
    let mut vs_phase_wins = 0usize;
    let mut seat0_wins = 0usize;
    let mut tot_vine_forks = 0usize;
    let mut tot_vine_branches_completed = 0usize;
    let mut tot_vine_records = 0usize;
    let mut deck_nat_games: BTreeMap<String, usize> = BTreeMap::new();
    let mut deck_nat_wins: BTreeMap<String, usize> = BTreeMap::new();
    let mut completed_games: Vec<(ScheduledHybridGame, SingleGameOutcome)> =
        Vec::with_capacity(outcomes.len());

    for res in outcomes {
        let (job, out) = res?;
        *status_counts.entry(out.summary.status.clone()).or_insert(0) += 1;
        tot_decisions += out.summary.decisions;
        tot_searched += out.summary.searched_decisions;
        tot_fast_searched += out.fast_searched_decisions;
        tot_pri += out.priority_decisions;
        tot_pass += out.priority_passes;
        ent_sum += out.entropy_sum;
        ent_cnt += out.entropy_count;
        tot_vine_forks += out.vine_forks;
        tot_vine_branches_completed += out.vine_branches_completed;
        tot_vine_records += out.vine_records;

        if out.summary.natural && out.summary.winner_seat >= 0 {
            nat_games += 1;
            match job.track {
                HybridTrack::Searchless => sl_nat += 1,
                HybridTrack::Mcts => mc_nat += 1,
            }
            if out.summary.winner_seat == 0 {
                seat0_wins += 1;
            }
            let w_seat = out.summary.winner_seat as usize;
            for (seat_i, dname) in out.summary.decks.iter().enumerate() {
                *deck_nat_games.entry(dname.clone()).or_insert(0) += 1;
                if seat_i == w_seat {
                    *deck_nat_wins.entry(dname.clone()).or_insert(0) += 1;
                }
            }
            if let Some(l_seat) = job.league_learner_seat {
                league_games += 1;
                let won = w_seat == l_seat;
                if won {
                    league_wins += 1;
                }
                if job.opp_is_phase_ai {
                    vs_phase_games += 1;
                    if won {
                        vs_phase_wins += 1;
                    }
                }
            }
        }
        completed_games.push((job, out));
    }

    // V13: Write lightweight `reanalyze_seeds.jsonl` alongside `games_summary.jsonl` so GPU 1
    // `phase-az reanalyze` can replay high-priority / high-uncertainty / empirically low-WR games.
    let reanalyze_seeds_path = cfg.out_dir.join("reanalyze_seeds.jsonl");
    let mut reanalyze_seeds_written = 0usize;
    {
        let seed_file = File::create(&reanalyze_seeds_path).map_err(|e| {
            format!(
                "failed to create {}: {e}",
                reanalyze_seeds_path.display()
            )
        })?;
        let mut seed_buf = BufWriter::with_capacity(64 * 1024, seed_file);
        for (job, out) in &completed_games {
            let is_mirror = job.pod_idxs.len() >= 2
                && job.pod_idxs.iter().all(|&d| d == job.pod_idxs[0]);
            let mut min_deck_wr = 0.5f32;
            for dname in &out.summary.decks {
                let g = deck_nat_games.get(dname).copied().unwrap_or(0);
                if g >= 2 {
                    let w = deck_nat_wins.get(dname).copied().unwrap_or(0);
                    min_deck_wr = min_deck_wr.min((w as f32) / (g as f32));
                }
            }
            let mut priority = out.mean_top_uncertainty.clamp(0.0, 1.5);
            if !is_mirror {
                priority += 0.35;
            }
            if out.summary.natural && out.summary.winner_seat >= 0 {
                if let Some(ls) = job.league_learner_seat {
                    if out.summary.winner_seat as usize != ls {
                        priority += 0.60;
                    } else {
                        priority += 0.10;
                    }
                } else {
                    priority += 0.25;
                }
            } else {
                priority *= 0.20;
            }
            priority += 0.50 * (0.50 - min_deck_wr).max(0.0);

            let seed_rec = ReanalyzeSeedRecord {
                game_id: out.summary.game_id.clone(),
                game_seed: job.seed,
                decks: out.summary.decks.clone(),
                opp_model_idx: job.opp_model_idx,
                is_mirror,
                natural: out.summary.natural,
                winner_seat: out.summary.winner_seat,
                learner_seat: job.league_learner_seat,
                loss_or_low_wr_priority: (priority * 10000.0).round() / 10000.0,
                top_uncertainty_steps: out.top_uncertainty_steps.clone(),
                mean_top_uncertainty: (out.mean_top_uncertainty * 10000.0).round() / 10000.0,
                num_players: cfg.num_players,
                is_commander: cfg.is_commander,
            };
            serde_json::to_writer(&mut seed_buf, &seed_rec).map_err(|e| {
                format!("failed to serialize reanalyze_seeds record: {e}")
            })?;
            seed_buf
                .write_all(b"
")
                .map_err(|e| format!("failed to write newline to reanalyze_seeds.jsonl: {e}"))?;
            reanalyze_seeds_written += 1;
        }
        seed_buf
            .flush()
            .map_err(|e| format!("failed to flush reanalyze_seeds.jsonl: {e}"))?;
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-3);
    let pass_prob = if tot_pri > 0 {
        tot_pass as f64 / tot_pri as f64
    } else {
        0.0
    };
    let mean_entropy = if ent_cnt > 0 {
        ent_sum / ent_cnt as f64
    } else {
        0.0
    };
    let league_wr = if league_games > 0 {
        league_wins as f64 / league_games as f64
    } else {
        0.0
    };
    let vs_phase_wr = if vs_phase_games > 0 {
        vs_phase_wins as f64 / vs_phase_games as f64
    } else {
        0.0
    };
    let done_mcts_full_prob = if cfg.mcts_full_prob.is_finite() {
        cfg.mcts_full_prob.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let done_vine_rollouts = cfg.vine_rollouts.max(1);
    let done_vine_tau = if cfg.vine_tau.is_finite() {
        cfg.vine_tau.max(0.05)
    } else {
        0.25
    };

    let mut extra = serde_json::Map::new();
    extra.insert("mode".into(), serde_json::json!("hybrid"));
    extra.insert("model".into(), serde_json::json!(cfg.latest_model.name()));
    extra.insert("num_players".into(), serde_json::json!(cfg.num_players));
    extra.insert("is_commander".into(), serde_json::json!(cfg.is_commander));
    extra.insert(
        "searchless_games".into(),
        serde_json::json!(cfg.searchless_games),
    );
    extra.insert("mcts_games".into(), serde_json::json!(cfg.mcts_games));
    extra.insert(
        "mcts_fast_sims".into(),
        serde_json::json!(cfg.mcts_fast_sims),
    );
    extra.insert(
        "mcts_full_prob".into(),
        serde_json::json!(done_mcts_full_prob),
    );
    extra.insert(
        "fast_searched_decisions".into(),
        serde_json::json!(tot_fast_searched),
    );
    extra.insert(
        "grpo_group_size".into(),
        serde_json::json!(effective_grpo_k),
    );
    extra.insert(
        "grpo_groups".into(),
        serde_json::json!(scheduled_grpo_groups),
    );
    extra.insert(
        "mirror_prob".into(),
        serde_json::json!(cfg.mirror_prob.clamp(0.0, 1.0)),
    );
    extra.insert(
        "mirror_games".into(),
        serde_json::json!(scheduled_mirror_games),
    );
    extra.insert(
        "subsurface_eps".into(),
        serde_json::json!(cfg.subsurface_eps.clamp(0.0, 1.0)),
    );
    extra.insert(
        "mcts_exclude_subsurface".into(),
        serde_json::json!(cfg.mcts_exclude_subsurface),
    );
    extra.insert(
        "belief_determinize".into(),
        serde_json::json!(cfg.mcts_config.belief_determinize),
    );
    extra.insert(
        "belief_det_candidates".into(),
        serde_json::json!(cfg.mcts_config.belief_det_candidates),
    );
    extra.insert(
        "belief_det_temp".into(),
        serde_json::json!(cfg.mcts_config.belief_det_temp),
    );
    extra.insert(
        "mcts_sha_jitter".into(),
        serde_json::json!(cfg.mcts_config.sha_jitter.clamp(0.0, 0.5)),
    );
    extra.insert(
        "mcts_leaf_batch".into(),
        serde_json::json!(cfg.mcts_config.leaf_batch.max(1)),
    );
    extra.insert(
        "mcts_belief_worlds".into(),
        serde_json::json!(cfg.mcts_config.belief_worlds.max(1)),
    );
    extra.insert(
        "mcts_root_regret_mix".into(),
        serde_json::json!(cfg.mcts_config.root_regret_mix.clamp(0.0, 0.5)),
    );
    extra.insert(
        "uncertainty_search_alpha".into(),
        serde_json::json!(cfg.uncertainty_search_alpha.clamp(0.0, 1.0)),
    );
    extra.insert(
        "vine_uncertainty_select".into(),
        serde_json::json!(cfg.vine_uncertainty_select),
    );
    extra.insert(
        "vine_rollout_temp".into(),
        serde_json::json!(cfg.vine_rollout_temp.max(0.0)),
    );
    extra.insert(
        "vine_rollout_sims".into(),
        serde_json::json!(cfg.vine_rollout_sims),
    );
    extra.insert(
        "reanalyze_seeds_written".into(),
        serde_json::json!(reanalyze_seeds_written),
    );
    extra.insert(
        "vine_game_frac".into(),
        serde_json::json!(cfg.vine_game_frac.clamp(0.0, 1.0)),
    );
    extra.insert(
        "vine_max_turns".into(),
        serde_json::json!(cfg.vine_max_turns),
    );
    extra.insert("vine_rollouts".into(), serde_json::json!(done_vine_rollouts));
    extra.insert("vine_tau".into(), serde_json::json!(done_vine_tau));
    extra.insert("vine_forks".into(), serde_json::json!(tot_vine_forks));
    extra.insert(
        "vine_branches_completed".into(),
        serde_json::json!(tot_vine_branches_completed),
    );
    extra.insert("vine_records".into(), serde_json::json!(tot_vine_records));
    extra.insert("searchless_natural".into(), serde_json::json!(sl_nat));
    extra.insert("mcts_natural".into(), serde_json::json!(mc_nat));
    extra.insert("total_decisions".into(), serde_json::json!(tot_decisions));
    extra.insert("searched_decisions".into(), serde_json::json!(tot_searched));
    extra.insert(
        "searchless_decisions".into(),
        serde_json::json!(tot_decisions.saturating_sub(tot_searched)),
    );
    extra.insert(
        "elapsed_sec".into(),
        serde_json::json!((elapsed * 100.0).round() / 100.0),
    );
    extra.insert(
        "games_per_hour".into(),
        serde_json::json!(((nat_games as f64 / (elapsed / 3600.0)) * 10.0).round() / 10.0),
    );
    extra.insert(
        "decisions_per_sec".into(),
        serde_json::json!(((tot_decisions as f64 / elapsed) * 10.0).round() / 10.0),
    );
    extra.insert(
        "natural_rate".into(),
        serde_json::json!(nat_games as f64 / total_games as f64),
    );
    extra.insert("seat0_wins".into(), serde_json::json!(seat0_wins));
    extra.insert("league_games".into(), serde_json::json!(league_games));
    extra.insert("league_wins".into(), serde_json::json!(league_wins));
    extra.insert(
        "league_seat_win_rate".into(),
        serde_json::json!((league_wr * 10000.0).round() / 10000.0),
    );
    extra.insert(
        "vs_phase_ai_games".into(),
        serde_json::json!(vs_phase_games),
    );
    extra.insert("vs_phase_ai_wins".into(), serde_json::json!(vs_phase_wins));
    extra.insert(
        "vs_phase_ai_win_rate".into(),
        serde_json::json!((vs_phase_wr * 10000.0).round() / 10000.0),
    );
    extra.insert(
        "pass_prob".into(),
        serde_json::json!((pass_prob * 10000.0).round() / 10000.0),
    );
    extra.insert(
        "mean_entropy".into(),
        serde_json::json!((mean_entropy * 10000.0).round() / 10000.0),
    );
    extra.insert("status_counts".into(), serde_json::json!(status_counts));

    println!(
        "[selfplay] DONE: natural={nat_games}/{total_games} | decisions={tot_decisions} (searched={tot_searched}, fast_searched={tot_fast_searched}, vine_recs={tot_vine_records} from {tot_vine_forks} forks/{tot_vine_branches_completed} branches) | \
         pass_prob={:.3} | entropy={:.3} | league_wr={league_wins}/{league_games} ({:.1}%) | \
         vs_phase_ai={vs_phase_wins}/{vs_phase_games} ({:.1}%)",
        pass_prob,
        mean_entropy,
        league_wr * 100.0,
        vs_phase_wr * 100.0,
    );

    writer.finish_and_write_done(extra)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trivial_priority_skip_never_skips_end_step_combat_or_non_empty_stack() {
        // End step (e.g. opponent's EoT) must NEVER skip even at 0.999 prior confidence.
        assert!(!is_trivial_priority_skip("priority", Phase::End, true, 0.999));

        // All combat steps must NEVER skip even at 0.999 prior confidence.
        for combat_phase in [
            Phase::BeginCombat,
            Phase::DeclareAttackers,
            Phase::DeclareBlockers,
            Phase::CombatDamage,
            Phase::EndCombat,
        ] {
            assert!(!is_trivial_priority_skip("priority", combat_phase, true, 0.999));
        }

        // Non-empty stack must NEVER skip even in main phases.
        assert!(!is_trivial_priority_skip(
            "priority",
            Phase::PreCombatMain,
            false,
            0.999
        ));
        assert!(!is_trivial_priority_skip(
            "priority",
            Phase::PostCombatMain,
            false,
            0.999
        ));

        // Non-priority surfaces must NEVER skip.
        for surface in ["attack", "block", "confirm", "tax", "order"] {
            assert!(!is_trivial_priority_skip(
                surface,
                Phase::PreCombatMain,
                true,
                0.999
            ));
        }
    }

    #[test]
    fn trivial_priority_skip_uses_0_985_threshold_on_empty_stack_main_phases() {
        assert!(!is_trivial_priority_skip(
            "priority",
            Phase::PreCombatMain,
            true,
            0.97
        ));
        assert!(!is_trivial_priority_skip(
            "priority",
            Phase::PreCombatMain,
            true,
            0.9849
        ));
        assert!(is_trivial_priority_skip(
            "priority",
            Phase::PreCombatMain,
            true,
            0.985
        ));
        assert!(is_trivial_priority_skip(
            "priority",
            Phase::PostCombatMain,
            true,
            0.995
        ));
        assert!(is_trivial_priority_skip(
            "priority",
            Phase::Upkeep,
            true,
            0.99
        ));
    }

    #[test]
    fn weighted_pod_sampling_respects_mirror_prob_weights_and_distinctness() {
        let mut rng = ChaCha20Rng::seed_from_u64(1337);
        let weights = [5.0f32, 1.0, 1.0, 1.0];
        let trials = 12_000usize;
        let mut mirrors = 0usize;
        let mut deck0_appearances = 0usize;
        let mut deck3_appearances = 0usize;

        for _ in 0..trials {
            let pod = sample_weighted_pod_indices(4, 2, &weights, 0.35, &mut rng);
            assert_eq!(pod.len(), 2);
            if pod[0] == pod[1] {
                mirrors += 1;
            }
            for &d in &pod {
                assert!(d < 4);
                if d == 0 {
                    deck0_appearances += 1;
                } else if d == 3 {
                    deck3_appearances += 1;
                }
            }
        }
        let mirror_rate = mirrors as f64 / trials as f64;
        assert!(
            (mirror_rate - 0.35).abs() < 0.025,
            "expected empirical mirror rate ~0.35, got {mirror_rate:.4}"
        );
        assert!(
            deck0_appearances > deck3_appearances * 2,
            "expected heavy weight on deck 0 ({deck0_appearances}) >> deck 3 ({deck3_appearances})"
        );

        // Non-mirror mode (`mirror_prob = 0.0`) must ALWAYS return pairwise distinct indices (2P & 4P).
        for num_players in [2usize, 4usize] {
            for _ in 0..2_000 {
                let pod = sample_weighted_pod_indices(6, num_players, &[8.0, 4.0, 2.0, 1.0, 1.0, 1.0], 0.0, &mut rng);
                assert_eq!(pod.len(), num_players);
                let unique: HashSet<usize> = pod.iter().copied().collect();
                assert_eq!(unique.len(), num_players, "non-mirror pod must be distinct: {pod:?}");
            }
        }

        // Fallback to uniform when weights are empty or mismatched in length.
        for bad_weights in [&[][..], &[1.0, 2.0][..], &[0.0, 0.0, 0.0, 0.0][..]] {
            let pod = sample_weighted_pod_indices(4, 2, bad_weights, 0.0, &mut rng);
            assert_eq!(pod.len(), 2);
            assert_ne!(pod[0], pod[1]);
        }

        // `mirror_prob = 1.0` in 1v1 always yields mirror matches `[d, d]`.
        for _ in 0..200 {
            let pod = sample_weighted_pod_indices(4, 2, &weights, 1.0, &mut rng);
            assert_eq!(pod.len(), 2);
            assert_eq!(pod[0], pod[1]);
        }
    }

    #[test]
    fn grpo_group_scheduling_shares_deal_and_ladders_temperature_with_unique_shard_ids() {
        let sched_a = schedule_hybrid_games(
            6,
            2,
            12, // 3 groups of K=4
            4,  // 4 independent MCTS games
            4,
            0x1234,
            &[2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            0.25,
            0.50,
            0.25,
            3,
            0.25,
            1.0,
        );
        assert_eq!(sched_a.len(), 16);

        // Verify Searchless track GRPO groups (indices 0..12).
        for group_idx in 0..3usize {
            let members = &sched_a[group_idx * 4..(group_idx + 1) * 4];
            let expected_gid = format!("s1234_g{group_idx:05}");
            let base_seed = members[0].seed;
            let base_pod = &members[0].pod_idxs;
            let base_seat = members[0].league_learner_seat;
            let base_phase = members[0].opp_is_phase_ai;
            let base_opp = members[0].opp_model_idx;

            let mut policy_seeds = HashSet::new();
            for (m, job) in members.iter().enumerate() {
                assert_eq!(job.track, HybridTrack::Searchless);
                assert_eq!(job.grpo_group_id.as_deref(), Some(expected_gid.as_str()));
                assert_eq!(job.seed, base_seed, "group members must share exact deal seed");
                assert_eq!(&job.pod_idxs, base_pod, "group members must share exact pod matchup");
                assert_eq!(job.league_learner_seat, base_seat);
                assert_eq!(job.opp_is_phase_ai, base_phase);
                assert_eq!(job.opp_model_idx, base_opp);

                let expected_pol_seed = base_seed ^ splitmix64(m as u64 + 1);
                assert_eq!(job.policy_rng_seed, Some(expected_pol_seed));
                assert!(policy_seeds.insert(expected_pol_seed));

                assert!(job.temp_min >= 0.15 && job.temp_min <= 1.65);
                assert!(job.temp_max >= job.temp_min && job.temp_max <= 1.65);
                if m > 0 {
                    assert!(
                        job.temp_min >= members[m - 1].temp_min,
                        "temp_min must be non-decreasing across group members"
                    );
                    assert!(
                        job.temp_max > members[m - 1].temp_max,
                        "temp_max must strictly increase across group members"
                    );
                }
            }
        }

        // Verify exact K=4 temperature ladder endpoints for base (0.20, 1.00).
        let (tmin0, tmax0) = grpo_member_temps(0.20, 1.00, 0, 4);
        let (tmin3, tmax3) = grpo_member_temps(0.20, 1.00, 3, 4);
        assert!((tmin0 - 0.15).abs() < 1e-6);
        assert!((tmax0 - 0.55).abs() < 1e-6);
        assert!((tmin3 - 0.28).abs() < 1e-6);
        assert!((tmax3 - 1.40).abs() < 1e-6);

        // Verify MCTS track games (12..16) keep `grpo_group_id == None` and independent seeds.
        let sl_seeds: HashSet<u64> = sched_a[..12].iter().map(|j| j.seed).collect();
        let mut mc_seeds = HashSet::new();
        for job in &sched_a[12..] {
            assert_eq!(job.track, HybridTrack::Mcts);
            assert!(job.grpo_group_id.is_none());
            assert!(job.policy_rng_seed.is_none());
            assert!(!sl_seeds.contains(&job.seed));
            assert!(mc_seeds.insert(job.seed));
        }

        // Verify distinct shard seeds produce disjoint `grpo_group_id` sets.
        let sched_b = schedule_hybrid_games(
            6, 2, 8, 0, 4, 0x1235, &[], 0.0, 1.0, 0.0, 0, 0.20, 1.0,
        );
        let ids_a: HashSet<&str> = sched_a
            .iter()
            .filter_map(|j| j.grpo_group_id.as_deref())
            .collect();
        let ids_b: HashSet<&str> = sched_b
            .iter()
            .filter_map(|j| j.grpo_group_id.as_deref())
            .collect();
        assert!(!ids_a.is_empty() && !ids_b.is_empty());
        assert!(ids_a.is_disjoint(&ids_b), "shard group IDs must never collide");

        // Verify balanced seat rotation across consecutive GRPO league groups (`phase_ai_prob = 1.0`).
        assert_eq!(sched_b[0].league_learner_seat, Some(0));
        assert_eq!(sched_b[4].league_learner_seat, Some(1));

        // Verify `grpo_group_size = 1` disables GRPO cleanly.
        let sched_off = schedule_hybrid_games(
            6, 2, 6, 2, 1, 42, &[], 0.0, 0.2, 0.5, 2, 0.15, 1.0,
        );
        assert!(sched_off.iter().all(|j| j.grpo_group_id.is_none()));
        assert!(sched_off.iter().all(|j| j.policy_rng_seed.is_none()));
    }

    #[test]
    fn subsurface_epsilon_uniform_mixing_is_unbiased_and_surface_gated() {
        let base_probs = [0.97f32, 0.02, 0.008, 0.002];
        let eps = 0.12f32;
        let mu = mix_uniform_exploration(&base_probs, eps);
        assert_eq!(mu.len(), base_probs.len());

        let sum: f32 = mu.iter().copied().sum();
        assert!((sum - 1.0).abs() < 1e-6, "mixed mu must sum to 1.0, got {sum}");

        let floor = eps / (base_probs.len() as f32);
        for (i, &m) in mu.iter().enumerate() {
            assert!(
                m >= floor - 1e-6,
                "mu[{i}] = {m} fell below uniform floor eps/n = {floor}"
            );
            let expected = (1.0 - eps) * base_probs[i] + floor;
            assert!(
                (m - expected).abs() < 1e-5,
                "mu[{i}] = {m} != expected {expected}"
            );
            let behavior_logp = mu[i].max(1e-8).ln();
            assert!((behavior_logp - m.ln()).abs() < 1e-6);
        }

        // `eps == 0.0` leaves distribution untouched.
        assert_eq!(mix_uniform_exploration(&base_probs, 0.0), base_probs.to_vec());

        // Surface gating checks.
        let wf_priority = WaitingFor::Priority {
            player: PlayerId(0),
        };
        for eligible in [
            "choice", "surveil", "scry", "confirm", "mode", "mulligan", "target", "order",
        ] {
            assert!(
                is_subsurface_explore_surface(eligible, &wf_priority),
                "expected surface '{eligible}' to be eligible"
            );
        }
        for excluded in ["priority", "attack", "block"] {
            assert!(
                !is_subsurface_explore_surface(excluded, &wf_priority),
                "expected surface '{excluded}' to be excluded"
            );
        }

        // Tactical tax prompts ARE eligible, manual ManaPayment is NOT.
        let wf_mana_pay = WaitingFor::ManaPayment {
            player: PlayerId(0),
            convoke_mode: None,
        };
        assert!(!is_subsurface_explore_surface("tax", &wf_mana_pay));

        let wf_combat_tax = WaitingFor::CombatTaxPayment {
            player: PlayerId(0),
            context: engine::types::game_state::CombatTaxContext::Attacking,
            total_cost: engine::types::mana::ManaCost::zero(),
            per_creature: Vec::new(),
            pending: engine::types::game_state::CombatTaxPending::Block {
                assignments: Vec::new(),
            },
        };
        assert!(is_subsurface_explore_surface("tax", &wf_combat_tax));
    }

    #[test]
    fn vineppo_counterfactual_advantages_distinct_actions_and_fork_selection() {
        // 1. Advantage baseline math & variance gating
        assert!(compute_vine_advantages(&[]).is_none());
        assert!(compute_vine_advantages(&[(0, 1.0)]).is_none());
        assert!(compute_vine_advantages(&[(0, 1.0), (1, 1.0), (2, 1.0)]).is_none());
        assert!(compute_vine_advantages(&[(0, -1.0), (1, -1.0)]).is_none());

        let (v_mc, advs) =
            compute_vine_advantages(&[(2, 1.0), (0, -1.0), (4, -1.0)]).expect("non-zero variance");
        assert!((v_mc - (-1.0 / 3.0)).abs() < 1e-6);
        assert_eq!(advs.len(), 3);
        assert_eq!(advs[0].0, 2);
        assert!((advs[0].2 - (4.0 / 3.0)).abs() < 1e-5);
        assert!((advs[1].2 - (-2.0 / 3.0)).abs() < 1e-5);
        assert!((advs[2].2 - (-2.0 / 3.0)).abs() < 1e-5);
        let sum_adv: f32 = advs.iter().map(|&(_, _, a)| a).sum();
        assert!(sum_adv.abs() < 1e-5, "VinePPO advantages must be zero-mean, got {sum_adv}");

        // 2. Distinct action selection: always includes argmax and strictly distinct actions
        let mut rng = ChaCha20Rng::seed_from_u64(20261212);
        let probs = [0.10f32, 0.55, 0.25, 0.08, 0.02];
        for _ in 0..200 {
            let picked = select_distinct_vine_actions(&probs, 3, &mut rng);
            assert_eq!(picked.len(), 3);
            assert_eq!(picked[0], 1, "highest-prob action must always be included");
            let uniq: HashSet<usize> = picked.iter().copied().collect();
            assert_eq!(uniq.len(), 3, "selected branch actions must be strictly distinct");
        }
        // Clamps to num_candidates and covers ALL legal actions when probs.len() <= max_branches
        let small = select_distinct_vine_actions(&[0.7, 0.3], 5, &mut rng);
        assert_eq!(small, vec![0, 1]);
        for _ in 0..50 {
            let all_four = select_distinct_vine_actions(&[0.05, 0.10, 0.84, 0.01], 4, &mut rng);
            assert_eq!(all_four.len(), 4);
            assert_eq!(all_four[0], 2);
            assert_eq!(
                all_four.iter().copied().collect::<HashSet<_>>(),
                HashSet::from([0, 1, 2, 3])
            );
            let over_cap = select_distinct_vine_actions(&[0.05, 0.10, 0.84, 0.01], 8, &mut rng);
            assert_eq!(over_cap.len(), 4);
            assert_eq!(over_cap[0], 2);
            assert_eq!(
                over_cap.iter().copied().collect::<HashSet<_>>(),
                HashSet::from([0, 1, 2, 3])
            );
        }
        // Degenerate peaked distribution still selects strictly distinct actions
        let peaked = select_distinct_vine_actions(&[0.0, 1.0, 0.0, 0.0], 3, &mut rng);
        assert_eq!(peaked.len(), 3);
        assert_eq!(peaked[0], 1);
        assert_eq!(peaked.iter().copied().collect::<HashSet<_>>().len(), 3);

        // CRN fork seed is deterministic per (policy_rng_seed, f_idx) and distinct across forks
        let s0_a = vine_fork_rollout_seed(0xCAFE_BABE, 0);
        let s0_b = vine_fork_rollout_seed(0xCAFE_BABE, 0);
        let s1 = vine_fork_rollout_seed(0xCAFE_BABE, 1);
        assert_eq!(s0_a, s0_b);
        assert_ne!(s0_a, s1);

        // 3. Fork selection prefers distinct turns before backfilling duplicate turns
        let turns = [3u32, 3, 5, 2, 5];
        let ents = [1.4f32, 1.3, 1.1, 0.8, 1.05];
        let forks_2 = select_vine_fork_indices(&turns, &ents, 2);
        assert_eq!(forks_2, vec![0, 2], "must pick highest-entropy from distinct turns 3 and 5");
        let forks_4 = select_vine_fork_indices(&turns, &ents, 4);
        assert_eq!(forks_4, vec![0, 2, 3, 1], "must pick turns 3, 5, 2 then backfill idx 1");

        // 4. Deterministic game hash selector & eligibility gate
        assert!(!is_vine_game_selected(42, 0, 0.0));
        assert!(is_vine_game_selected(42, 0, 1.0));
        let mut selected = 0usize;
        for idx in 0..4000 {
            let a = is_vine_game_selected(99, idx, 0.25);
            let b = is_vine_game_selected(99, idx, 0.25);
            assert_eq!(a, b);
            if a {
                selected += 1;
            }
        }
        let frac = selected as f64 / 4000.0;
        assert!((frac - 0.25).abs() < 0.03, "expected ~0.25 vine frac, got {frac:.4}");

        let wf_pri = WaitingFor::Priority { player: PlayerId(0) };
        let wf_play_draw = WaitingFor::BetweenGamesChoosePlayDraw {
            player: PlayerId(0),
            game_number: 2,
            score: Default::default(),
        };
        assert!(is_vine_candidate_eligible("priority", &wf_pri, 3, 0.6));
        assert!(!is_vine_candidate_eligible("priority", &wf_pri, 3, 0.35));
        assert!(!is_vine_candidate_eligible("priority", &wf_pri, 1, 0.9));
        assert!(!is_vine_candidate_eligible("mulligan", &wf_pri, 2, 0.9));
        assert!(!is_vine_candidate_eligible("choice", &wf_play_draw, 2, 0.9));
    }

    #[test]
    fn vineppo_unbiased_bandit_branch_selection_covers_low_prior_actions() {
        // 5 legal actions where index 0 is argmax (p=0.990) and index 4 has ultra-low prior (p=0.001).
        // With k=3, branch 0 is always argmax (idx 0) and the remaining k-1=2 branches are drawn
        // uniformly without replacement from {1, 2, 3, 4}, giving exact inclusion prob (k-1)/(n-1) = 0.50
        // for EVERY non-argmax action regardless of prior!
        let probs = [0.990f32, 0.004, 0.003, 0.002, 0.001];
        let trials = 400usize;
        let mut rng = ChaCha20Rng::seed_from_u64(20261213);
        let mut counts = [0usize; 5];

        for _ in 0..trials {
            let picked = select_distinct_vine_actions(&probs, 3, &mut rng);
            assert_eq!(picked.len(), 3);
            assert_eq!(picked[0], 0, "branch 0 must always be argmax");
            let uniq: HashSet<usize> = picked.iter().copied().collect();
            assert_eq!(uniq.len(), 3, "branches must be pairwise distinct");
            for &idx in &picked {
                counts[idx] += 1;
            }
        }

        assert_eq!(counts[0], trials, "argmax must be selected in 100% of trials");
        for (i, &cnt) in counts.iter().enumerate().skip(1) {
            let rate = cnt as f64 / trials as f64;
            assert!(
                (rate - 0.50).abs() < 0.09,
                "expected unbiased ~0.50 inclusion rate for non-argmax action {i} (p={}), got {rate:.4} ({cnt}/{trials})",
                probs[i]
            );
        }
    }

    fn make_test_candidate(action: GameAction) -> CandidateAction {
        CandidateAction {
            metadata: ActionMetadata {
                semantic_owner: Some(PlayerId(0)),
                actor: Some(PlayerId(0)),
                tactical_class: infer_tactical_class(&action),
            },
            action,
        }
    }

    fn make_test_ability_action(obj_id: u64, ability_index: usize) -> GameAction {
        GameAction::ActivateAbility {
            source_id: engine::types::identifiers::ObjectId(obj_id),
            ability_index,
            payment_mode: Default::default(),
        }
    }

    #[test]
    fn greedy_loop_guard_masks_one_cycle_and_falls_back_to_second_best() {
        let mut state = GameState::new_two_player(101);
        state.turn_number = 3;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let act_a = make_test_ability_action(10, 0);
        let act_b = make_test_ability_action(20, 0);
        let cands = vec![
            make_test_candidate(act_a.clone()),
            make_test_candidate(act_b.clone()),
            make_test_candidate(GameAction::PassPriority),
        ];
        let logits = [5.0f32, 2.0, 1.0];
        let mut guard = GreedyLoopGuard::new();

        // 1st and 2nd attempts allow top-logit action A.
        assert_eq!(
            choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
            0
        );
        assert_eq!(guard.repeat_count(&state, &act_a), 1);
        assert_eq!(
            choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
            0
        );
        assert_eq!(guard.repeat_count(&state, &act_a), 2);

        // 3rd attempt with unchanged state masks A and falls back to 2nd-best action B.
        assert_eq!(
            choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
            1
        );
        assert_eq!(guard.repeat_count(&state, &act_b), 1);
        assert_eq!(
            choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
            1
        );
        assert_eq!(guard.repeat_count(&state, &act_b), 2);

        // Once both A and B are masked, falls back cleanly to PassPriority.
        assert_eq!(
            choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
            2
        );
    }

    #[test]
    fn greedy_loop_guard_masks_two_cycle_same_and_alternating_states() {
        use engine::types::identifiers::ObjectId;
        use engine::types::mana::{ManaType, ManaUnit};

        let mut state0 = GameState::new_two_player(202);
        state0.turn_number = 4;
        state0.phase = Phase::PreCombatMain;
        state0.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let act_a = make_test_ability_action(30, 0);
        let act_b = make_test_ability_action(40, 0);
        let cands = vec![
            make_test_candidate(act_a),
            make_test_candidate(act_b),
            make_test_candidate(GameAction::PassPriority),
        ];

        // Part A: same-state 2-cycle (A -> B -> A -> B -> masked to PassPriority).
        let mut guard_same = GreedyLoopGuard::new();
        let logits_a = [5.0f32, 4.0, 1.0];
        let logits_b = [4.0f32, 5.0, 1.0];
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_a, &cands, &state0, &mut guard_same, 2),
            0
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_b, &cands, &state0, &mut guard_same, 2),
            1
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_a, &cands, &state0, &mut guard_same, 2),
            0
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_b, &cands, &state0, &mut guard_same, 2),
            1
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_a, &cands, &state0, &mut guard_same, 2),
            2,
            "both A and B hit max_repeats=2 so 5th step must fall back to PassPriority"
        );

        // Part B: alternating-state 2-cycle (S0 -A-> S1 -B-> S0 -A-> S1 -B-> S0 masked).
        let mut state1 = state0.clone();
        state1.players[0]
            .mana_pool
            .add(ManaUnit::new(ManaType::Colorless, ObjectId(1), false, Vec::new()));
        assert_ne!(
            GreedyLoopGuard::state_fingerprint(&state0),
            GreedyLoopGuard::state_fingerprint(&state1)
        );

        let mut guard_alt = GreedyLoopGuard::new();
        let logits_s0 = [5.0f32, 0.5, 1.0];
        let logits_s1 = [0.5f32, 5.0, 1.0];
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s0, &cands, &state0, &mut guard_alt, 2),
            0
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s1, &cands, &state1, &mut guard_alt, 2),
            1
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s0, &cands, &state0, &mut guard_alt, 2),
            0
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s1, &cands, &state1, &mut guard_alt, 2),
            1
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s0, &cands, &state0, &mut guard_alt, 2),
            2,
            "(S0, A) must be masked on 3rd cycle visit and fall back to PassPriority"
        );
        assert_eq!(
            choose_greedy_with_loop_guard(&logits_s1, &cands, &state1, &mut guard_alt, 2),
            2,
            "(S1, B) must be masked on 3rd cycle visit and fall back to PassPriority"
        );
    }

    #[test]
    fn greedy_loop_guard_never_masks_pass_priority() {
        let mut state = GameState::new_two_player(303);
        state.turn_number = 2;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let cands = vec![
            make_test_candidate(GameAction::PassPriority),
            make_test_candidate(make_test_ability_action(50, 0)),
        ];
        let logits = [5.0f32, 1.0];
        let mut guard = GreedyLoopGuard::new();

        for step in 0..12 {
            assert_eq!(
                choose_greedy_with_loop_guard(&logits, &cands, &state, &mut guard, 2),
                0,
                "PassPriority must NEVER be masked (step {step})"
            );
            guard.record_action(&state, &GameAction::PassPriority);
            assert_eq!(guard.repeat_count(&state, &GameAction::PassPriority), 0);
        }

        let mut probs = [0.95f32, 0.05];
        mask_looping_probs(&mut probs, &cands, &state, &guard, 2);
        assert!((probs[0] - 0.95).abs() < 1e-6);
        assert!((probs[1] - 0.05).abs() < 1e-6);
    }

    #[test]
    fn greedy_loop_guard_resets_on_state_progress_and_turn_phase_changes() {
        use engine::game::game_object::GameObject;
        use engine::types::identifiers::{CardId, ObjectId};
        use engine::types::mana::{ManaType, ManaUnit};
        use engine::types::zones::Zone;

        let mut state = GameState::new_two_player(404);
        state.turn_number = 5;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let act_a = make_test_ability_action(60, 0);
        let cands = vec![
            make_test_candidate(act_a),
            make_test_candidate(GameAction::PassPriority),
        ];
        let logits = [5.0f32, 1.0];
        let mut guard = GreedyLoopGuard::new();

        let exhaust_and_verify_masked = |s: &GameState, g: &mut GreedyLoopGuard, label: &str| {
            assert_eq!(
                choose_greedy_with_loop_guard(&logits, &cands, s, g, 2),
                0,
                "{label}: 1st use must be allowed"
            );
            assert_eq!(
                choose_greedy_with_loop_guard(&logits, &cands, s, g, 2),
                0,
                "{label}: 2nd use must be allowed"
            );
            assert_eq!(
                choose_greedy_with_loop_guard(&logits, &cands, s, g, 2),
                1,
                "{label}: 3rd unchanged use must be masked"
            );
        };

        // Baseline state -> masked on 3rd attempt.
        exhaust_and_verify_masked(&state, &mut guard, "baseline");

        // 1. Life change changes fingerprint -> action allowed again.
        state.players[0].life -= 1;
        exhaust_and_verify_masked(&state, &mut guard, "life_change");

        // 2. Hand count change -> action allowed again.
        state.players[0].hand.push_back(ObjectId(501));
        exhaust_and_verify_masked(&state, &mut guard, "hand_change");

        // 3. Graveyard count change -> action allowed again.
        state.players[0].graveyard.push_back(ObjectId(502));
        exhaust_and_verify_masked(&state, &mut guard, "graveyard_change");

        // 4. Exile count change -> action allowed again.
        state.exile.push_back(ObjectId(503));
        exhaust_and_verify_masked(&state, &mut guard, "exile_change");

        // 5. Battlefield permanent count AND tapped permanent count changes -> allowed again.
        let perm_id = ObjectId(504);
        let perm = GameObject::new(
            perm_id,
            CardId(1),
            PlayerId(0),
            String::new(),
            Zone::Battlefield,
        );
        state.objects.insert(perm_id, perm);
        state.battlefield.push_back(perm_id);
        exhaust_and_verify_masked(&state, &mut guard, "battlefield_add");

        state.objects.get_mut(&perm_id).unwrap().tapped = true;
        exhaust_and_verify_masked(&state, &mut guard, "battlefield_tap");

        // 6. Mana pool total change -> action allowed again.
        state.players[0]
            .mana_pool
            .add(ManaUnit::new(ManaType::Colorless, perm_id, false, Vec::new()));
        exhaust_and_verify_masked(&state, &mut guard, "mana_pool_change");

        // 7. Phase advance clears the guard map completely.
        let before_phase_state = state.clone();
        assert!(guard.counts.len() >= 7);
        state.phase = Phase::PostCombatMain;
        exhaust_and_verify_masked(&state, &mut guard, "post_combat_main");
        assert_eq!(
            guard.counts.len(),
            1,
            "phase advance must clear all prior-phase entries from guard map"
        );
        assert_eq!(
            guard.repeat_count(&before_phase_state, &cands[0].action),
            0
        );

        // 8. Turn advance clears the guard map completely.
        state.turn_number += 1;
        exhaust_and_verify_masked(&state, &mut guard, "turn_advance");
        assert_eq!(
            guard.counts.len(),
            1,
            "turn advance must clear all prior-turn entries from guard map"
        );
    }

    #[test]
    fn greedy_loop_guard_mask_looping_probs_and_all_masked_fallback() {
        let mut state = GameState::new_two_player(505);
        state.turn_number = 6;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let act_a = make_test_ability_action(70, 0);
        let act_b = make_test_ability_action(71, 0);
        let cands_with_pass = vec![
            make_test_candidate(act_a.clone()),
            make_test_candidate(act_b.clone()),
            make_test_candidate(GameAction::PassPriority),
        ];

        let mut guard = GreedyLoopGuard::new();
        guard.record_action(&state, &act_a);
        guard.record_action(&state, &act_a);

        // Standard masking & exact renormalization.
        let mut probs = [0.90f32, 0.08, 0.02];
        mask_looping_probs(&mut probs, &cands_with_pass, &state, &guard, 2);
        assert_eq!(probs[0], 0.0, "looping action A must be zeroed");
        assert!((probs[1] - 0.80).abs() < 1e-5, "got {}", probs[1]);
        assert!((probs[2] - 0.20).abs() < 1e-5, "got {}", probs[2]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        // Extreme low-temperature underflow fallback (remaining probs == 0.0 -> uniform over unmasked).
        let mut underflow_probs = [1.0f32, 0.0, 0.0];
        mask_looping_probs(&mut underflow_probs, &cands_with_pass, &state, &guard, 2);
        assert_eq!(underflow_probs[0], 0.0);
        assert!((underflow_probs[1] - 0.5).abs() < 1e-6);
        assert!((underflow_probs[2] - 0.5).abs() < 1e-6);

        // All-masked fallback (no PassPriority, every candidate at count >= max_repeats).
        guard.record_action(&state, &act_b);
        guard.record_action(&state, &act_b);
        let cands_no_pass = vec![make_test_candidate(act_a), make_test_candidate(act_b)];
        let mut all_masked_probs = [0.75f32, 0.25];
        mask_looping_probs(&mut all_masked_probs, &cands_no_pass, &state, &guard, 2);
        assert!((all_masked_probs[0] - 0.75).abs() < 1e-6);
        assert!((all_masked_probs[1] - 0.25).abs() < 1e-6);

        // Greedy fallback returns plain argmax when every candidate is masked.
        let chosen_fb =
            choose_greedy_with_loop_guard(&[3.5f32, 1.0], &cands_no_pass, &state, &mut guard, 2);
        assert_eq!(chosen_fb, 0);
    }

    #[test]
    fn mcts_exclude_subsurface_gates_only_priority_attack_block() {
        let wf_pri = WaitingFor::Priority { player: PlayerId(0) };
        let wf_surveil = WaitingFor::SurveilChoice {
            player: PlayerId(0),
            cards: vec![engine::types::identifiers::ObjectId(1)],
        };
        let wf_scry = WaitingFor::ScryChoice {
            player: PlayerId(0),
            cards: vec![engine::types::identifiers::ObjectId(1)],
        };

        // Detox enabled: ONLY priority/attack/block (with >=2 candidates) run MCTS
        for major in ["priority", "attack", "block"] {
            assert!(should_run_mcts_for_surface(major, &wf_pri, 2, true));
            assert!(!should_run_mcts_for_surface(major, &wf_pri, 1, true));
        }
        for sub in [
            "choice", "surveil", "scry", "target", "mode", "confirm", "order", "tax", "mulligan",
        ] {
            assert!(
                !should_run_mcts_for_surface(sub, &wf_pri, 4, true),
                "mcts_exclude_subsurface=true must skip MCTS on '{sub}'"
            );
        }
        assert!(!should_run_mcts_for_surface("surveil", &wf_surveil, 2, true));
        assert!(!should_run_mcts_for_surface("scry", &wf_scry, 2, true));

        // Detox disabled: V10 behavior searches surveil/scry/choice/target as before
        assert!(should_run_mcts_for_surface("surveil", &wf_surveil, 2, false));
        assert!(should_run_mcts_for_surface("scry", &wf_scry, 2, false));
        assert!(should_run_mcts_for_surface("choice", &wf_pri, 3, false));
        assert!(should_run_mcts_for_surface("target", &wf_pri, 3, false));
    }

    #[test]
    fn engine_sanity_izzet_phoenix_and_dimir_control_with_public_history() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use crate::decks::load_dck_file;
                use crate::onnx_eval::UniformEvaluator;
                use crate::types::{HISTORY_DIM, MAX_HISTORY_LEN};
                use std::path::PathBuf;

                let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .expect("rust/")
                    .parent()
                    .expect("repo root")
                    .to_path_buf();
                let db = CardDatabase::from_export(
                    &root.join(".runtime/phase/client/public/card-data.json"),
                )
                .expect("load card-data.json");

                // Verify Treasure Cruise (Delve) and Artist's Talent exist cleanly in card DB
                let tc_face = db
                    .get_face_by_name("Treasure Cruise")
                    .expect("Treasure Cruise in card-data.json");
                assert!(
                    tc_face
                        .keywords
                        .contains(&engine::types::keywords::Keyword::Delve),
                    "Expected Treasure Cruise to have Keyword::Delve, got {:?}",
                    tc_face.keywords
                );
                let at_face = db
                    .get_face_by_name("Artist's Talent")
                    .expect("Artist's Talent in card-data.json");
                assert!(
                    !at_face.triggers.is_empty() || !at_face.abilities.is_empty(),
                    "Expected Artist's Talent triggers/abilities in DB"
                );

                let phoenix = load_dck_file(
                    &root.join("decks/pioneer/IzzetPhoenix.dck"),
                    &db,
                    None,
                )
                .expect("load IzzetPhoenix.dck");
                let dimir = load_dck_file(
                    &root.join("decks/pioneer/DimirControl.dck"),
                    &db,
                    None,
                )
                .expect("load DimirControl.dck");

                // 1. Direct Treasure Cruise Delve sanity check:
                // Give Seat 0 an Island + 7 graveyard cards + Treasure Cruise in hand, verify
                // Treasure Cruise is castable via Delve and PublicHistoryTracker captures it cleanly.
                {
                    use engine::game::game_object::GameObject;
                    use engine::types::identifiers::ObjectId;
                    use engine::types::zones::Zone;

                    let mut delve_state =
                        build_match_state(&db, &[&phoenix, &dimir], 20261214, false)
                            .expect("build delve match state");
                    // Fast-forward cleanly past mulligans (both Keep) and to Seat 0's PreCombatMain priority!
                    for _ in 0..40 {
                        if delve_state.phase == Phase::PreCombatMain
                            && delve_state.active_player == PlayerId(0)
                            && matches!(
                                delve_state.waiting_for,
                                WaitingFor::Priority {
                                    player: PlayerId(0)
                                }
                            )
                        {
                            break;
                        }
                        let Some((owner, actor)) = eligible_ai_decision(
                            &delve_state,
                            &HashSet::from([PlayerId(0), PlayerId(1)]),
                        ) else {
                            break;
                        };
                        let cands = enhanced_candidate_actions(&delve_state, owner);
                        let chosen_act = cands
                            .iter()
                            .find(|c| {
                                matches!(
                                    c.action,
                                    GameAction::MulliganDecision {
                                        choice: engine::types::actions::MulliganChoice::Keep
                                    } | GameAction::PassPriority
                                )
                            })
                            .or_else(|| cands.first());
                        if let Some(act) = chosen_act {
                            let _ = apply_interaction(
                                &mut delve_state,
                                actor,
                                owner,
                                act.action.clone(),
                            );
                        } else {
                            break;
                        }
                    }

                    // Find or place Treasure Cruise into Seat 0's hand, 1 untapped Island on battlefield,
                    // and 7 non-Cruise cards into Seat 0's graveyard for Delve!
                    let tc_oid = delve_state
                        .objects
                        .values()
                        .find(|o| o.owner == PlayerId(0) && o.name == "Treasure Cruise")
                        .map(|o| o.id)
                        .expect("Treasure Cruise object in IzzetPhoenix match");
                    let island_oid = delve_state
                        .objects
                        .values()
                        .find(|o| o.owner == PlayerId(0) && o.name == "Island")
                        .map(|o| o.id)
                        .expect("Island object in IzzetPhoenix match");

                    // Move Island to battlefield (untapped)
                    delve_state.players[0].hand.retain(|&id| id != island_oid);
                    delve_state.players[0].library.retain(|&id| id != island_oid);
                    delve_state.players[0].graveyard.retain(|&id| id != island_oid);
                    if !delve_state.battlefield.contains(&island_oid) {
                        delve_state.battlefield.push_back(island_oid);
                    }
                    if let Some(obj) = delve_state.objects.get_mut(&island_oid) {
                        obj.zone = Zone::Battlefield;
                        obj.controller = PlayerId(0);
                        obj.tapped = false;
                    }

                    // Move Treasure Cruise to hand
                    delve_state.players[0].library.retain(|&id| id != tc_oid);
                    delve_state.players[0].graveyard.retain(|&id| id != tc_oid);
                    if !delve_state.players[0].hand.contains(&tc_oid) {
                        delve_state.players[0].hand.push_back(tc_oid);
                    }
                    if let Some(obj) = delve_state.objects.get_mut(&tc_oid) {
                        obj.zone = Zone::Hand;
                    }

                    // Move 7 library cards into graveyard for Delve payment
                    let mut moved_gy = 0usize;
                    while moved_gy < 7 {
                        let Some(cid) = delve_state.players[0].library.pop_front() else {
                            break;
                        };
                        if cid == tc_oid || cid == island_oid {
                            continue;
                        }
                        if let Some(obj) = delve_state.objects.get_mut(&cid) {
                            obj.zone = Zone::Graveyard;
                        }
                        delve_state.players[0].graveyard.push_back(cid);
                        moved_gy += 1;
                    }
                    engine::game::layers::evaluate_layers(&mut delve_state);
                    assert!(delve_state.players[0].graveyard.len() >= 7);

                    let cands = enhanced_candidate_actions(&delve_state, PlayerId(0));
                    let tc_cast = cands
                        .iter()
                        .find(|c| {
                            matches!(
                                c.action,
                                GameAction::CastSpell { object_id, .. } if object_id == tc_oid
                            )
                        })
                        .unwrap_or_else(|| {
                            panic!(
                                "Treasure Cruise (oid={tc_oid:?}) must be castable via Delve with 1 Island + {} GY cards! phase={:?}, wf={:?}, cands={:?}",
                                delve_state.players[0].graveyard.len(),
                                delve_state.phase,
                                delve_state.waiting_for,
                                cands.iter().map(|c| &c.action).collect::<Vec<_>>(),
                            )
                        });

                    let mut delve_hist = PublicHistoryTracker::new();
                    let ph = PublicHistoryTracker::prepare_action(
                        &delve_state,
                        PlayerId(0),
                        &tc_cast.action,
                    );
                    apply_interaction(
                        &mut delve_state,
                        PlayerId(0),
                        PlayerId(0),
                        tc_cast.action.clone(),
                    )
                    .expect("CastSpell(Treasure Cruise) via Delve must succeed without panic");
                    if let Some(p) = ph {
                        delve_hist.finish_action(p, &delve_state);
                    }
                    let (h_rows, h_mask) = delve_hist.encode_for_observer(PlayerId(0), delve_state.turn_number);
                    assert_eq!(h_mask, vec![1.0]);
                    assert_eq!(h_rows[0][5], 1.0, "CastSpell flag for Treasure Cruise");
                    assert_eq!(h_rows[0][9], 1.0, "Treasure Cruise CMC 8/8 = 1.0");
                    assert_eq!(h_rows[0][12], 1.0, "Treasure Cruise is noncreature spell");
                    // Step Delve payment prompts cleanly without panics and verify resolution draws 3
                    let _ = core::mem::size_of::<(GameObject, ObjectId)>();
                    let mut delve_steps = 0usize;
                    let mut saw_delve_payment = false;
                    for _ in 0..24 {
                        if matches!(
                            delve_state.waiting_for,
                            WaitingFor::ManaPayment {
                                convoke_mode: Some(engine::types::game_state::ConvokeMode::Delve),
                                ..
                            }
                        ) {
                            saw_delve_payment = true;
                        }
                        if matches!(
                            delve_state.waiting_for,
                            WaitingFor::Priority { .. } | WaitingFor::GameOver { .. }
                        ) {
                            break;
                        }
                        let Some((owner, actor)) = eligible_ai_decision(
                            &delve_state,
                            &HashSet::from([PlayerId(0), PlayerId(1)]),
                        ) else {
                            break;
                        };
                        let next_cands = enhanced_candidate_actions(&delve_state, owner);
                        // Prefer TapForConvoke (Delve exiles) then mana taps
                        let chosen = next_cands
                            .iter()
                            .find(|c| matches!(c.action, GameAction::TapForConvoke { .. }))
                            .or_else(|| next_cands.first());
                        if let Some(c) = chosen {
                            let ph2 = PublicHistoryTracker::prepare_action(
                                &delve_state,
                                owner,
                                &c.action,
                            );
                            if apply_interaction(
                                &mut delve_state,
                                actor,
                                owner,
                                c.action.clone(),
                            )
                            .is_ok()
                            {
                                if let Some(p) = ph2 {
                                    delve_hist.finish_action(p, &delve_state);
                                }
                                delve_steps += 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    assert!(saw_delve_payment, "expected Delve ManaPayment prompt");
                    assert!(
                        delve_steps >= 8,
                        "expected 7 Delve exiles + 1 blue mana payment step, got {delve_steps}"
                    );
                    assert_eq!(delve_state.stack.len(), 1, "Treasure Cruise should be on the stack");
                    assert_eq!(delve_state.exile.len(), 7, "Delve should have exiled 7 graveyard cards");
                    assert_eq!(
                        delve_hist.len(),
                        1,
                        "Delve TapForConvoke micro-payments must not flood the 8-slot PublicHistoryTracker"
                    );
                }

                // 2. PhaseAI vs PhaseAI sanity game: executes cleanly with PublicHistoryTracker
                let pai_policies = vec![
                    SeatPolicy::PhaseAi {
                        difficulty: AiDifficulty::Easy,
                        label: "phase_ai:Easy".to_string(),
                    },
                    SeatPolicy::PhaseAi {
                        difficulty: AiDifficulty::Easy,
                        label: "phase_ai:Easy".to_string(),
                    },
                ];
                let pai_cfg = SingleGameConfig {
                    game_id: "sanity_pai".to_string(),
                    seed: 20261212,
                    is_commander: false,
                    is_teacher: true,
                    policy_trainable: true,
                    record_seats: vec![true, true],
                    priority_rate: 1.0,
                    combat_rate: 1.0,
                    action_cap: 300,
                    turn_cap: 8,
                    game_timeout_sec: 30,
                    measurement_mode: false,
                    audit_hands: false,
                };
                let pai_out = play_single_game(&db, &[&phoenix, &dimir], &pai_policies, None, &pai_cfg);
                assert!(
                    !pai_out.summary.status.starts_with("panic:")
                        && !pai_out.summary.status.starts_with("init_error:"),
                    "IzzetPhoenix vs DimirControl PhaseAI failed: {}",
                    pai_out.summary.status
                );
                assert!(pai_out.summary.turns >= 2, "expected multiple turns executed");
                let with_hist = pai_out
                    .records
                    .iter()
                    .filter(|r| !r.history.is_empty())
                    .count();
                assert!(
                    with_hist > 0,
                    "expected PublicHistoryTracker to populate non-empty history rows"
                );
                for rec in &pai_out.records {
                    assert!(rec.history.len() <= MAX_HISTORY_LEN);
                    for row in &rec.history {
                        assert_eq!(row.len(), HISTORY_DIM);
                        assert!(row.iter().all(|v| v.is_finite()));
                    }
                }

                // 3. Searchless UniformEvaluator + VinePPO sanity game
                let unif: Arc<dyn PolicyEvaluator> = Arc::new(UniformEvaluator::new());
                let sl_policies = vec![
                    SeatPolicy::Searchless {
                        evaluator: Arc::clone(&unif),
                        temp_min: 0.4,
                        temp_max: 1.0,
                        greedy: false,
                        label: "searchless:uniform".to_string(),
                    },
                    SeatPolicy::Searchless {
                        evaluator: Arc::clone(&unif),
                        temp_min: 0.4,
                        temp_max: 1.0,
                        greedy: false,
                        label: "searchless:uniform".to_string(),
                    },
                ];
                let sl_cfg = SingleGameConfig {
                    game_id: "sanity_vine".to_string(),
                    seed: 20261213,
                    is_commander: false,
                    is_teacher: false,
                    policy_trainable: true,
                    record_seats: vec![true, true],
                    priority_rate: 1.0,
                    combat_rate: 1.0,
                    action_cap: 300,
                    turn_cap: 8,
                    game_timeout_sec: 30,
                    measurement_mode: false,
                    audit_hands: false,
                };
                let sl_extras = SingleGameExtras {
                    vine_forks_per_game: 1,
                    vine_branches: 2,
                    ..SingleGameExtras::default()
                };
                let sl_out = play_single_game_with_extras(
                    &db,
                    &[&phoenix, &dimir],
                    &sl_policies,
                    None,
                    &sl_cfg,
                    &sl_extras,
                );
                assert!(
                    !sl_out.summary.status.starts_with("panic:")
                        && !sl_out.summary.status.starts_with("init_error:"),
                    "IzzetPhoenix vs DimirControl Searchless+VinePPO failed: {}",
                    sl_out.summary.status
                );
                assert!(sl_out.summary.turns >= 2);
                for rec in &sl_out.records {
                    if rec.is_vine_mc {
                        assert!(rec.vine_adv.is_some());
                        assert!(!rec.searched);
                        assert!(rec.policy_trainable);
                        assert!(rec.mcts_pi.is_some());
                        assert!(rec.grpo_group_id.is_none());
                    }
                }

                // 4. V11.2 Playout-Cap fast-search live sanity check (`mcts_full_prob = 0.0`)
                let mut pc_mcts_cfg = MctsConfig::default();
                pc_mcts_cfg.num_sims = 6;
                pc_mcts_cfg.max_depth = 2;
                pc_mcts_cfg.max_considered_actions = 4;
                pc_mcts_cfg.time_budget_ms = 500;
                pc_mcts_cfg.eval_mode = false;
                let mcts_policies = vec![
                    SeatPolicy::Mcts {
                        evaluator: Arc::clone(&unif),
                        mcts_config: pc_mcts_cfg.clone(),
                        fallback_temp_min: 0.2,
                        fallback_temp_max: 0.8,
                        label: "mcts(6):uniform".to_string(),
                    },
                    SeatPolicy::Mcts {
                        evaluator: Arc::clone(&unif),
                        mcts_config: pc_mcts_cfg,
                        fallback_temp_min: 0.2,
                        fallback_temp_max: 0.8,
                        label: "mcts(6):uniform".to_string(),
                    },
                ];
                let pc_cfg = SingleGameConfig {
                    game_id: "sanity_playout_cap".to_string(),
                    seed: 20261215,
                    is_commander: false,
                    is_teacher: false,
                    policy_trainable: true,
                    record_seats: vec![true, true],
                    priority_rate: 1.0,
                    combat_rate: 1.0,
                    action_cap: 30,
                    turn_cap: 2,
                    game_timeout_sec: 20,
                    measurement_mode: false,
                    audit_hands: false,
                };
                let pc_fast_extras = SingleGameExtras {
                    mcts_fast_sims: 2,
                    mcts_full_prob: 0.0,
                    ..SingleGameExtras::default()
                };
                let pc_fast_out = play_single_game_with_extras(
                    &db,
                    &[&phoenix, &dimir],
                    &mcts_policies,
                    None,
                    &pc_cfg,
                    &pc_fast_extras,
                );
                assert!(
                    pc_fast_out.fast_searched_decisions > 0,
                    "expected fast_searched_decisions > 0 when mcts_full_prob=0.0"
                );
                assert_eq!(
                    pc_fast_out.summary.searched_decisions, 0,
                    "fast-search steps must never count as full searched_decisions"
                );
                let gated_fast_recs = pc_fast_out
                    .records
                    .iter()
                    .filter(|r| !r.policy_trainable)
                    .count();
                assert_eq!(
                    gated_fast_recs, pc_fast_out.fast_searched_decisions,
                    "every fast-search record must have policy_trainable=false"
                );
                for rec in &pc_fast_out.records {
                    if !rec.policy_trainable {
                        assert!(!rec.searched);
                        assert!(rec.mcts_pi.is_none());
                    }
                }
            })
            .expect("spawn sanity thread")
            .join()
            .expect("sanity thread panicked");
    }

    #[test]
    fn v11_2_compute_vine_target_pi_drops_ties_breaks_low_prior_deadlock_and_preserves_unsampled_mass()
    {
        // 1. Drops empty, <2 branches, non-finite, and near-tied noisy forks (std_q < 0.05).
        assert!(compute_vine_target_pi(&[], &[(0, 1.0), (1, -1.0)], 0.25).is_none());
        assert!(compute_vine_target_pi(&[0.5, 0.5], &[(0, 1.0)], 0.25).is_none());
        assert!(compute_vine_target_pi(&[0.5, 0.5], &[(0, 0.5), (1, 0.5)], 0.25).is_none());
        // std_q = 0.02 < 0.05 -> must drop.
        assert!(compute_vine_target_pi(&[0.6, 0.4], &[(0, 0.20), (1, 0.24)], 0.25).is_none());
        // Duplicate / out-of-bounds leaving <2 valid entries -> must drop.
        assert!(compute_vine_target_pi(&[0.5, 0.5], &[(0, 1.0), (0, -1.0)], 0.25).is_none());
        assert!(compute_vine_target_pi(&[0.5, 0.5], &[(0, 1.0), (9, -1.0)], 0.25).is_none());

        // 2. Breaks low-prior deadlock: prior=[0.85, 0.02, 0.10, 0.03] with action 1 winning +0.8
        // vs argmax action 0 losing -0.4 must yield vine_pi[1] > 0.50!
        let prior = [0.85f32, 0.02, 0.10, 0.03];
        let (vine_pi_sub, span_sub, best_sub) =
            compute_vine_target_pi(&prior, &[(0, -0.4), (1, 0.8)], 0.25)
                .expect("strong counterfactual fork must produce vine_pi");
        assert_eq!(vine_pi_sub.len(), 4);
        assert_eq!(best_sub, 1);
        assert!((span_sub - 1.2).abs() < 1e-5);
        assert!(
            vine_pi_sub[1] > 0.50,
            "expected vine_pi[1] > 0.50 to break low-prior deadlock, got {:.4} (full={vine_pi_sub:?})",
            vine_pi_sub[1]
        );
        assert!(
            vine_pi_sub[1] > vine_pi_sub[0] * 10.0,
            "winner action 1 ({:.4}) should dominate losing argmax 0 ({:.4})",
            vine_pi_sub[1],
            vine_pi_sub[0]
        );
        let sum_sub: f32 = vine_pi_sub.iter().copied().sum();
        assert!(
            (sum_sub - 1.0).abs() < 1e-6,
            "vine_pi must strictly sum to 1.0, got {sum_sub}"
        );
        assert!(vine_pi_sub.iter().all(|&p| p.is_finite() && p >= 0.0));

        // Same deadlock test when all 4 actions are evaluated (n == k):
        let (vine_pi_all, span_all, best_all) =
            compute_vine_target_pi(&prior, &[(0, -0.4), (1, 0.8), (2, -0.2), (3, -0.3)], 0.25)
                .expect("all-4 fork must produce vine_pi");
        assert_eq!(best_all, 1);
        assert!((span_all - 1.2).abs() < 1e-5);
        assert!(
            vine_pi_all[1] > 0.50,
            "expected vine_pi[1] > 0.50 with all 4 actions evaluated, got {:.4}",
            vine_pi_all[1]
        );
        let sum_all: f32 = vine_pi_all.iter().copied().sum();
        assert!((sum_all - 1.0).abs() < 1e-6);

        // 3. Preserves unsampled action mass proportionally when n > k.
        let prior_uns = [0.25f32, 0.15, 0.45, 0.15];
        let (vine_pi_uns, _, best_uns) =
            compute_vine_target_pi(&prior_uns, &[(0, -0.5), (1, 0.5)], 0.25)
                .expect("partial branch evaluation should succeed");
        assert_eq!(best_uns, 1);
        // sampled_prior_mass = 0.40, k/n = 0.50 -> mass_s = 0.50, mass_uns = 0.50.
        // unsampled ratio 0.45 / 0.15 = 3.0 -> vine_pi[2] = 0.375, vine_pi[3] = 0.125.
        let mass_sampled = vine_pi_uns[0] + vine_pi_uns[1];
        let mass_unsampled = vine_pi_uns[2] + vine_pi_uns[3];
        assert!(
            (mass_sampled - 0.50).abs() < 1e-5,
            "expected mass_s=0.50, got {mass_sampled}"
        );
        assert!(
            (mass_unsampled - 0.50).abs() < 1e-5,
            "expected mass_uns=0.50, got {mass_unsampled}"
        );
        assert!(
            (vine_pi_uns[2] - 0.375).abs() < 1e-5 && (vine_pi_uns[3] - 0.125).abs() < 1e-5,
            "unsampled mass must preserve exact prior ratio: {:?}",
            vine_pi_uns
        );
        let sum_uns: f32 = vine_pi_uns.iter().copied().sum();
        assert!((sum_uns - 1.0).abs() < 1e-6);

        // 4. Zero unsampled prior mass allocates 1.0 to evaluated set S cleanly.
        let prior_zero_uns = [0.60f32, 0.40, 0.0, 0.0];
        let (vine_pi_zu, _, best_zu) =
            compute_vine_target_pi(&prior_zero_uns, &[(0, -0.6), (1, 0.6)], 0.25)
                .expect("zero unsampled mass should allocate 1.0 to S");
        assert_eq!(best_zu, 1);
        assert_eq!(vine_pi_zu[2], 0.0);
        assert_eq!(vine_pi_zu[3], 0.0);
        assert!(((vine_pi_zu[0] + vine_pi_zu[1]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn v11_2_playout_cap_fast_vs_full_search_record_gating_and_eval_safety() {
        let mut rng = ChaCha20Rng::seed_from_u64(20261213);
        let uniform_prior = [0.25f32, 0.25, 0.25, 0.25];
        let mid_prior = [0.70f32, 0.15, 0.10, 0.05];
        let peaked_prior = [0.97f32, 0.01, 0.01, 0.01];

        // 0. Entropy-tilted full_prob monotonicity & exact bounds `[0.10*p, min(2.0*p, 0.95)]`.
        for p in [0.15f32, 0.25, 0.50, 0.80] {
            let eff_unif = entropy_tilted_full_prob(p, &uniform_prior);
            let eff_mid = entropy_tilted_full_prob(p, &mid_prior);
            let eff_peak = entropy_tilted_full_prob(p, &peaked_prior);
            let lo = 0.10 * p;
            let hi = (2.0 * p).min(0.95);
            assert!(
                eff_unif > eff_mid && eff_mid > eff_peak,
                "expected strict entropy monotonicity for p={p}: unif={eff_unif:.4}, mid={eff_mid:.4}, peak={eff_peak:.4}"
            );
            for (lbl, v) in [("unif", eff_unif), ("mid", eff_mid), ("peak", eff_peak)] {
                assert!(
                    v >= lo - 1e-6 && v <= hi + 1e-6,
                    "p={p} {lbl}={v:.4} escaped bounds [{lo:.4}, {hi:.4}]"
                );
            }
        }
        // Extreme upper clamp check: p=0.80 with uniform prior (0.80*1.5=1.20) clamps to 0.95.
        assert!((entropy_tilted_full_prob(0.80, &uniform_prior) - 0.95).abs() < 1e-6);
        // Zero base probability yields 0.0.
        assert_eq!(entropy_tilted_full_prob(0.0, &uniform_prior), 0.0);

        // 1. NEVER triggers in eval_mode, when fast_sims == 0, fast_sims >= num_sims, or full_prob >= 1.0.
        let mut eval_cfg = MctsConfig::default();
        eval_cfg.num_sims = 128;
        eval_cfg.eval_mode = true;
        for _ in 0..200 {
            assert!(
                playout_cap_draw_is_full(&eval_cfg, 24, 0.25, &peaked_prior, &mut rng),
                "eval_mode must ALWAYS run full search"
            );
        }

        let mut train_cfg = MctsConfig::default();
        train_cfg.num_sims = 128;
        train_cfg.time_budget_ms = 3000;
        train_cfg.eval_mode = false;
        assert!(playout_cap_draw_is_full(
            &train_cfg,
            0,
            0.25,
            &peaked_prior,
            &mut rng
        ));
        assert!(playout_cap_draw_is_full(
            &train_cfg,
            128,
            0.25,
            &peaked_prior,
            &mut rng
        ));
        assert!(playout_cap_draw_is_full(
            &train_cfg,
            256,
            0.25,
            &peaked_prior,
            &mut rng
        ));
        assert!(playout_cap_draw_is_full(
            &train_cfg,
            24,
            1.0,
            &peaked_prior,
            &mut rng
        ));

        // 2. Empirical draw frequency matches entropy-tilted eff_full_prob on both uniform & peaked priors.
        let trials = 4_000usize;
        let expected_unif = entropy_tilted_full_prob(0.25, &uniform_prior) as f64;
        let expected_peak = entropy_tilted_full_prob(0.25, &peaked_prior) as f64;
        let unif_hits = (0..trials)
            .filter(|_| playout_cap_draw_is_full(&train_cfg, 24, 0.25, &uniform_prior, &mut rng))
            .count();
        let peak_hits = (0..trials)
            .filter(|_| playout_cap_draw_is_full(&train_cfg, 24, 0.25, &peaked_prior, &mut rng))
            .count();
        let emp_unif = unif_hits as f64 / trials as f64;
        let emp_peak = peak_hits as f64 / trials as f64;
        assert!(
            (emp_unif - expected_unif).abs() < 0.03,
            "expected uniform empirical full-search rate ~{expected_unif:.4}, got {emp_unif:.4}"
        );
        assert!(
            (emp_peak - expected_peak).abs() < 0.03,
            "expected peaked empirical full-search rate ~{expected_peak:.4}, got {emp_peak:.4}"
        );
        assert!(
            emp_unif > emp_peak + 0.10,
            "uniform prior full-search rate ({emp_unif:.4}) must substantially exceed peaked ({emp_peak:.4})"
        );

        // 3. Fast MCTS config sets num_sims and clamps time_budget_ms = (base / 3).max(250).
        let fast_cfg_3000 = make_fast_mcts_config(&train_cfg, 24);
        assert_eq!(fast_cfg_3000.num_sims, 24);
        assert_eq!(fast_cfg_3000.time_budget_ms, 1000);
        let mut small_budget_cfg = train_cfg.clone();
        small_budget_cfg.time_budget_ms = 600;
        let fast_cfg_600 = make_fast_mcts_config(&small_budget_cfg, 16);
        assert_eq!(fast_cfg_600.num_sims, 16);
        assert_eq!(fast_cfg_600.time_budget_ms, 250);

        // 4. Record gating: fast search emits searched=false, policy_trainable=false, mcts_pi=None;
        //    full search emits searched=true, policy_trainable=true, mcts_pi=Some(...).
        let enc_state = EncodedState {
            global: [0.0; crate::types::GLOBAL_DIM],
            opponents: [[0.0; crate::types::OPP_DIM]; crate::types::OPP_SLOTS],
            seat_alive: [1.0, 1.0, 0.0, 0.0],
            self_deck: [0.0; DECK_DIM],
            entities: vec![[0.0; crate::types::ENTITY_DIM]],
            entity_mask: vec![1.0],
            entity_object_ids: vec![0],
            history: vec![[0.0; crate::types::HISTORY_DIM]],
            history_mask: vec![0.0],
        };
        let enc_actions = EncodedActions {
            actions: vec![[0.0; crate::types::ACTION_DIM]; 3],
            offsets: vec![0.0; 3],
            target_seats: vec![-1; 3],
            target_entities: vec![-1; 3],
            group_ids: vec![0, 1, 2],
            surface: "priority",
        };

        let fast_rec = build_mcts_step_record(
            "mc000001",
            0,
            4,
            &enc_state,
            &enc_actions,
            None,
            1,
            false,
            true,
            24,
            vec![0.1, 0.8, 0.1],
            vec![0.3, 0.4, 0.3],
            0.8f32.ln(),
            0.35,
            0.20,
        );
        assert!(!fast_rec.searched, "fast-search record must set searched=false");
        assert!(
            !fast_rec.policy_trainable,
            "fast-search record must set policy_trainable=false"
        );
        assert!(
            fast_rec.mcts_pi.is_none(),
            "fast-search record must set mcts_pi=None"
        );
        let fast_json = serde_json::to_value(&fast_rec).unwrap();
        assert_eq!(
            fast_json.get("policy_trainable").and_then(|v| v.as_bool()),
            Some(false)
        );
        assert!(fast_json.get("mcts_pi").is_none());

        let full_rec = build_mcts_step_record(
            "mc000001",
            0,
            4,
            &enc_state,
            &enc_actions,
            None,
            1,
            true,
            true,
            128,
            vec![0.05, 0.90, 0.05],
            vec![0.3, 0.4, 0.3],
            0.9f32.ln(),
            0.42,
            0.20,
        );
        assert!(full_rec.searched, "full-search record must set searched=true");
        assert!(
            full_rec.policy_trainable,
            "full-search record must keep policy_trainable=true"
        );
        assert_eq!(full_rec.mcts_pi.as_deref(), Some(&[0.05f32, 0.90, 0.05][..]));
        let full_json = serde_json::to_value(&full_rec).unwrap();
        assert!(full_json.get("policy_trainable").is_none());
        assert!(full_json.get("mcts_pi").is_some());
    }

    #[test]
    fn v12_1_stochastic_loop_guard_breaks_two_cycle_and_flags_escape() {
        use engine::types::identifiers::ObjectId;
        let mut s0 = GameState::new_two_player(601);
        s0.turn_number = 3;
        s0.phase = Phase::PreCombatMain;
        s0.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let mut s1 = s0.clone();
        s1.waiting_for = WaitingFor::ScryChoice {
            player: PlayerId(0),
            cards: vec![ObjectId(88)],
        };
        assert_ne!(
            GreedyLoopGuard::state_fingerprint(&s0),
            GreedyLoopGuard::state_fingerprint(&s1),
            "Priority and sub-prompt states must produce distinct fingerprints"
        );

        let cast_act = make_test_ability_action(20, 0);
        let cancel_act = GameAction::CancelCast;
        let commit_act = make_test_ability_action(21, 0);
        let cands_s0 = vec![
            make_test_candidate(cast_act.clone()),
            make_test_candidate(GameAction::PassPriority),
        ];
        let cands_s1 = vec![
            make_test_candidate(cancel_act.clone()),
            make_test_candidate(commit_act.clone()),
        ];

        // Model overwhelmingly prefers CastSpell at S0 and CancelCast at S1 (exact Cast->Cancel 2-cycle).
        let logits_s0 = [8.0f32, -8.0];
        let logits_s1 = [8.0f32, -8.0];
        let mut guard = GreedyLoopGuard::new();
        let mut rng = ChaCha20Rng::seed_from_u64(42);

        // Visits 1 and 2: stochastic sampling executes Cast -> Cancel twice.
        for rep in 0..2u32 {
            let (idx0, sp0, masked0) = sample_stochastic_with_loop_guard(
                &logits_s0,
                0.5,
                0.15,
                &cands_s0,
                &s0,
                &guard,
                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                &mut rng,
            );
            assert!(!masked0, "rep {rep}: S0 must not mask before max_repeats");
            assert!(sp0[0] > 0.8);
            let _ = idx0;
            // Force recording the looping choice to test deterministic cycle breaking.
            guard.record_action(&s0, &cast_act);

            let (idx1, sp1, masked1) = sample_stochastic_with_loop_guard(
                &logits_s1,
                0.5,
                0.15,
                &cands_s1,
                &s1,
                &guard,
                DEFAULT_LOOP_GUARD_MAX_REPEATS,
                &mut rng,
            );
            assert!(!masked1, "rep {rep}: S1 must not mask before max_repeats");
            assert!(sp1[0] > 0.8);
            let _ = idx1;
            guard.record_action(&s1, &cancel_act);
        }

        // Visit 3 at S0: Cast is banned -> exact mass 0.0 EVEN with subsurface_eps=0.15,
        // forcing PassPriority with masked_any=true!
        let (idx0_esc, sp0_esc, masked0_esc) = sample_stochastic_with_loop_guard(
            &logits_s0,
            0.5,
            0.15,
            &cands_s0,
            &s0,
            &guard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
            &mut rng,
        );
        assert!(masked0_esc, "3rd visit to S0 must flag loop-guard intervention");
        assert_eq!(
            sp0_esc[0], 0.0,
            "banned looping action must have exact 0.0 probability even with subsurface_eps > 0"
        );
        assert!((sp0_esc[1] - 1.0).abs() < 1e-6);
        assert_eq!(idx0_esc, 1, "must deterministically escape to PassPriority");

        // Visit 3 at S1: CancelCast is banned -> exact mass 0.0, forcing commit_act with masked_any=true!
        let (idx1_esc, sp1_esc, masked1_esc) = sample_stochastic_with_loop_guard(
            &logits_s1,
            0.5,
            0.15,
            &cands_s1,
            &s1,
            &guard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
            &mut rng,
        );
        assert!(masked1_esc, "3rd visit to S1 must flag loop-guard intervention");
        assert_eq!(sp1_esc[0], 0.0);
        assert!((sp1_esc[1] - 1.0).abs() < 1e-6);
        assert_eq!(idx1_esc, 1, "must deterministically escape CancelCast to commit action");

        // Greedy flagged helper must also report masked_any = true on loop escape.
        let (g_idx, g_masked) = select_greedy_with_loop_guard(
            &logits_s0,
            &cands_s0,
            &s0,
            &guard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
        );
        assert_eq!(g_idx, 1);
        assert!(g_masked);
    }

    #[test]
    fn v12_1_loop_guard_coarse_progress_cap_and_state_non_pass_cap() {
        use engine::game::game_object::GameObject;
        use engine::types::identifiers::{CardId, ObjectId};
        use engine::types::mana::{ManaType, ManaUnit};
        use engine::types::zones::Zone;
        let mut state = GameState::new_two_player(602);
        state.turn_number = 4;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority {
            player: PlayerId(0),
        };

        let perm_id = ObjectId(700);
        let perm = GameObject::new(
            perm_id,
            CardId(1),
            PlayerId(0),
            String::new(),
            Zone::Battlefield,
        );
        state.objects.insert(perm_id, perm);
        state.battlefield.push_back(perm_id);

        let act_mana = make_test_ability_action(700, 0);
        let cands = vec![
            make_test_candidate(act_mana.clone()),
            make_test_candidate(GameAction::PassPriority),
        ];
        let logits = [5.0f32, 1.0];
        let mut guard = GreedyLoopGuard::new();

        // Simulate an unbounded mana-only cycle where mana_pool changes every step (so exact state_fp
        // changes each step), yet life/hand/gy/exile/bf never change (coarse progress_fp stays fixed).
        let max_coarse = DEFAULT_LOOP_GUARD_MAX_REPEATS * LOOP_GUARD_COARSE_MULTIPLIER;
        for step in 0..max_coarse {
            state.players[0]
                .mana_pool
                .add(ManaUnit::new(ManaType::Colorless, perm_id, false, Vec::new()));
            let (chosen, masked) = choose_greedy_with_loop_guard_flagged(
                &logits,
                &cands,
                &state,
                &mut guard,
                DEFAULT_LOOP_GUARD_MAX_REPEATS,
            );
            assert_eq!(chosen, 0, "step {step} below coarse cap must be allowed");
            assert!(!masked);
        }
        // Next step with yet another mana_pool total still shares the same coarse progress_fp -> masked!
        state.players[0]
            .mana_pool
            .add(ManaUnit::new(ManaType::Colorless, perm_id, false, Vec::new()));
        let (chosen_cap, masked_cap) = choose_greedy_with_loop_guard_flagged(
            &logits,
            &cands,
            &state,
            &mut guard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
        );
        assert_eq!(chosen_cap, 1, "coarse no-progress cap must fall back to PassPriority");
        assert!(masked_cap, "coarse no-progress cap must report masked=true");

        // Real life progress immediately resets the coarse progress_fp -> allowed again.
        state.players[0].life -= 1;
        let (chosen_after_prog, masked_after_prog) = choose_greedy_with_loop_guard_flagged(
            &logits,
            &cands,
            &state,
            &mut guard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
        );
        assert_eq!(chosen_after_prog, 0);
        assert!(!masked_after_prog);

        // Multi-action rotation cap at identical exact state_fp (max_repeats * 6 = 12).
        let mut guard_rot = GreedyLoopGuard::new();
        let max_state_tot = DEFAULT_LOOP_GUARD_MAX_REPEATS * LOOP_GUARD_STATE_NON_PASS_MULTIPLIER;
        for i in 0..max_state_tot {
            let distinct_act = make_test_ability_action(800 + i as u64, 0);
            guard_rot.record_action(&state, &distinct_act);
        }
        let fresh_act = make_test_ability_action(999, 0);
        let cands_rot = vec![
            make_test_candidate(fresh_act),
            make_test_candidate(GameAction::PassPriority),
        ];
        let (chosen_rot, masked_rot) = select_greedy_with_loop_guard(
            &[9.0, 0.0],
            &cands_rot,
            &state,
            &guard_rot,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
        );
        assert_eq!(chosen_rot, 1, "state-level non-pass cap must force PassPriority");
        assert!(masked_rot);
    }

    #[test]
    fn v12_1_loop_guard_distinguishes_london_mulligan_counts() {
        use engine::types::game_state::{MulliganDecisionEntry, MulliganDecisionPhase};

        let make_mull_state = |count: u8| {
            let mut s = GameState::new_two_player(603);
            s.turn_number = 1;
            s.phase = Phase::Untap;
            s.waiting_for = WaitingFor::MulliganDecision {
                pending: vec![MulliganDecisionEntry {
                    player: PlayerId(0),
                    mulligan_count: count,
                    free_reveals_taken: 0,
                    phase: MulliganDecisionPhase::Declare,
                }],
                free_first_mulligan: false,
                declared: Vec::new(),
            };
            s
        };

        let s0 = make_mull_state(0);
        let s1 = make_mull_state(1);
        let s2 = make_mull_state(2);
        let s3 = make_mull_state(3);
        let fps: HashSet<u64> = [&s0, &s1, &s2, &s3]
            .iter()
            .map(|s| GreedyLoopGuard::state_fingerprint(s))
            .collect();
        assert_eq!(
            fps.len(),
            4,
            "London mulligan counts 0..=3 must yield 4 distinct state fingerprints"
        );

        let mull_act = GameAction::MulliganDecision {
            choice: engine::types::actions::MulliganChoice::Mulligan,
        };
        let keep_act = GameAction::MulliganDecision {
            choice: engine::types::actions::MulliganChoice::Keep,
        };
        let cands = vec![make_test_candidate(mull_act), make_test_candidate(keep_act)];
        let logits = [5.0f32, 0.0];
        let mut guard = GreedyLoopGuard::new();

        for (step, st) in [&s0, &s1, &s2, &s3].iter().enumerate() {
            let (chosen, masked) = choose_greedy_with_loop_guard_flagged(
                &logits,
                &cands,
                st,
                &mut guard,
                DEFAULT_LOOP_GUARD_MAX_REPEATS,
            );
            assert_eq!(chosen, 0, "legitimate mulligan #{step} must not be masked");
            assert!(!masked, "legitimate mulligan #{step} must not flag loop escape");
        }
    }

    #[test]
    fn v13_uncertainty_score_playout_cap_and_vine_select() {
        // |A| <= 1 -> exact 0.0 uncertainty
        assert_eq!(compute_decision_uncertainty(&[], 0.9), 0.0);
        assert_eq!(compute_decision_uncertainty(&[1.0], 0.9), 0.0);

        // Uniform 4-action prior has normalized entropy = 1.0 -> u = 0.5 + val_std_self
        let unif4 = [0.25f32, 0.25, 0.25, 0.25];
        let u_lo_std = compute_decision_uncertainty(&unif4, 0.0);
        let u_hi_std = compute_decision_uncertainty(&unif4, 1.0);
        assert!((u_lo_std - 0.5).abs() < 1e-5, "got {u_lo_std}");
        assert!((u_hi_std - 1.5).abs() < 1e-5, "got {u_hi_std}");

        // Peaked prior has very low uncertainty even at high val_std
        let peaked4 = [0.97f32, 0.01, 0.01, 0.01];
        let u_peaked = compute_decision_uncertainty(&peaked4, 1.0);
        assert!(u_peaked < u_lo_std, "peaked={u_peaked} should be < unif_lo={u_lo_std}");

        // Playout-Cap scaling: alpha = 0.0 matches exact V12 entropy_tilted_full_prob
        let p_v12 = entropy_tilted_full_prob(0.45, &unif4);
        let p_a0 = uncertainty_scaled_full_prob(0.45, &unif4, 0.9, 0.0);
        assert!((p_v12 - p_a0).abs() < 1e-6);

        // alpha = 1.0: exact formula clamp(0.45 * (0.4 + 1.2 * u), 0.05, 0.95)
        let p_lo = uncertainty_scaled_full_prob(0.45, &peaked4, 0.0, 1.0);
        let p_mid = uncertainty_scaled_full_prob(0.45, &unif4, 0.0, 1.0); // u=0.5 -> 0.45 * 1.0 = 0.45
        let p_hi = uncertainty_scaled_full_prob(0.45, &unif4, 1.0, 1.0); // u=1.5 -> 0.45 * 2.2 = 0.99 -> 0.95
        assert!(p_lo >= 0.05 && p_lo < 0.25, "p_lo={p_lo}");
        assert!((p_mid - 0.45).abs() < 1e-5, "p_mid={p_mid}");
        assert!((p_hi - 0.95).abs() < 1e-5, "p_hi={p_hi}");

        // eval_mode ALWAYS forces full search regardless of alpha/uncertainty
        let eval_cfg = MctsConfig {
            num_sims: 96,
            eval_mode: true,
            ..MctsConfig::default()
        };
        let mut rng = ChaCha20Rng::seed_from_u64(777);
        for _ in 0..32 {
            assert!(playout_cap_draw_is_full_with_uncertainty(
                &eval_cfg, 16, 0.20, &peaked4, 0.0, 1.0, &mut rng
            ));
        }

        // Vine uncertainty selection prioritizes equal-entropy higher-val_std forks
        let turns = [3u32, 4, 5];
        let u_scores = [
            compute_decision_uncertainty(&unif4, 0.1), // 0.6
            compute_decision_uncertainty(&unif4, 0.9), // 1.4
            compute_decision_uncertainty(&unif4, 0.5), // 1.0
        ];
        let picked = select_vine_fork_indices(&turns, &u_scores, 2);
        assert_eq!(picked, vec![1, 2]);
    }
}
