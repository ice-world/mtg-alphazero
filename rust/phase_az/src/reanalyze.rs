//! V13 Dual-GPU Async MuZero Reanalyze (`phase-az reanalyze`).
//!
//! Reads `reanalyze_seeds.jsonl` written by a previous `phase-az selfplay` iteration, prioritizes
//! high-uncertainty / empirically low-WR / loss / non-mirror hard games, replays them with the
//! latest neural checkpoint (preserving V12.1's generic [`GreedyLoopGuard`]), runs fresh
//! `mcts_sims`-sim Multi-World Belief-Averaged & Regret-Matched Gumbel IS-MCTS on high-uncertainty
//! decision points, and emits clean `trajectories.azbin.gz` + `games_summary.jsonl` + `done.json`.
//!
//! Designed to execute independently on `CUDA_VISIBLE_DEVICES=1` (GPU 1) in parallel with GPU 0
//! self-play with ZERO card/deck/surface hardcoding and ZERO hidden-information leakage.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine::ai_support::AiDecisionContract;
use engine::database::CardDatabase;
use engine::game::engine::apply_interaction;
use engine::types::actions::GameAction;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::player::PlayerId;
use phase_ai::config::{create_config_for_players, AiConfig, AiDifficulty, Platform};
use phase_ai::contest::settle_headless_contest;
use phase_ai::search::fallback_action;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::combat_candidates::enhanced_candidate_actions;
use crate::decks::{build_match_state, LoadedDeck};
use crate::features::{
    compute_state_snapshot, encode_actions, encode_privileged_labels, encode_state_with_history,
    OracleTextTable, PublicHistoryTracker,
};
use crate::mcts::{
    next_decision_binding, run_gumbel_mcts_with_history_and_mask, should_search_surface_for_state,
    MctsConfig,
};
use crate::onnx_eval::softmax_with_temp;
use crate::selfplay::{
    apply_with_ranked_fallback, build_mcts_step_record, compute_decision_uncertainty,
    is_trivial_priority_skip, mask_looping_probs, sample_categorical, shannon_entropy, splitmix64,
    GreedyLoopGuard, DEFAULT_LOOP_GUARD_MAX_REPEATS,
};
use crate::trajectory::{
    build_trajectory_record, GameTrajectoryBuffer, TrajFormat, TrajectoryWriter,
};
use crate::types::{
    GameSummaryRecord, PolicyEvaluator, ReanalyzeSeedRecord, TrajectoryRecord, DECK_DIM,
};

/// Default per-game cap on freshly re-searched MCTS decisions during Reanalyze.
pub const DEFAULT_REANALYZE_MAX_SEARCHES_PER_GAME: usize = 16;
/// Default generic uncertainty threshold `u(s)` triggering fresh MCTS during Reanalyze replay.
pub const DEFAULT_REANALYZE_UNCERTAINTY_THRESHOLD: f32 = 0.45;
/// Default low-temperature continuation sampling temperature for non-searched Reanalyze steps.
pub const DEFAULT_REANALYZE_ROLLOUT_TEMP: f32 = 0.15;

/// Configuration for `phase-az reanalyze`.
pub struct ReanalyzeConfig {
    pub out_dir: PathBuf,
    pub seeds_file: PathBuf,
    pub model: Arc<dyn PolicyEvaluator>,
    pub max_games: usize,
    pub mcts_config: MctsConfig,
    pub traj_format: TrajFormat,
    pub seed: u64,
    pub action_cap: usize,
    pub turn_cap: u32,
    pub game_timeout_sec: u64,
    pub max_searches_per_game: usize,
    pub uncertainty_threshold: f32,
    pub rollout_temp: f32,
}

struct ReanalyzeGameOutcome {
    summary: GameSummaryRecord,
    records: Vec<TrajectoryRecord>,
    priority_decisions: usize,
    priority_passes: usize,
    entropy_sum: f64,
    entropy_count: usize,
}

/// Load `reanalyze_seeds.jsonl`, filter to deals whose decks are available in `deck_map`,
/// deduplicate identical `(game_seed, decks)` deals (keeping highest priority), sort by natural
/// completion + descending `loss_or_low_wr_priority`, and select up to `max_games` entries.
pub fn load_and_select_reanalyze_seeds(
    seeds_file: &Path,
    deck_map: &HashMap<&str, &LoadedDeck>,
    max_games: usize,
    seed: u64,
) -> Result<Vec<ReanalyzeSeedRecord>, String> {
    if max_games == 0 {
        return Ok(Vec::new());
    }
    let file = File::open(seeds_file).map_err(|e| {
        format!(
            "failed to open reanalyze seeds file {}: {e}",
            seeds_file.display()
        )
    })?;
    let reader = BufReader::new(file);

    let mut dedup: HashMap<(u64, Vec<String>), ReanalyzeSeedRecord> = HashMap::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| {
            format!(
                "failed reading line {} of {}: {e}",
                line_idx + 1,
                seeds_file.display()
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: ReanalyzeSeedRecord = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if rec.decks.len() < 2
            || !rec
                .decks
                .iter()
                .all(|d| deck_map.contains_key(d.as_str()))
        {
            continue;
        }
        let key = (rec.game_seed, rec.decks.clone());
        match dedup.get(&key) {
            Some(prev) => {
                let better = (rec.natural && !prev.natural)
                    || (rec.natural == prev.natural
                        && rec.loss_or_low_wr_priority > prev.loss_or_low_wr_priority);
                if better {
                    dedup.insert(key, rec);
                }
            }
            None => {
                dedup.insert(key, rec);
            }
        }
    }

    let mut selected: Vec<ReanalyzeSeedRecord> = dedup.into_values().collect();
    selected.sort_by(|a, b| {
        b.natural
            .cmp(&a.natural)
            .then_with(|| {
                let pa = if a.loss_or_low_wr_priority.is_finite() {
                    a.loss_or_low_wr_priority
                } else {
                    f32::NEG_INFINITY
                };
                let pb = if b.loss_or_low_wr_priority.is_finite() {
                    b.loss_or_low_wr_priority
                } else {
                    f32::NEG_INFINITY
                };
                pb.total_cmp(&pa)
            })
            .then_with(|| {
                let ha = splitmix64(seed ^ a.game_seed);
                let hb = splitmix64(seed ^ b.game_seed);
                ha.cmp(&hb)
            })
    });
    selected.truncate(max_games);
    Ok(selected)
}

fn replay_and_reanalyze_game(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    oracle: Option<&OracleTextTable>,
    seed_rec: &ReanalyzeSeedRecord,
    game_idx: usize,
    cfg: &ReanalyzeConfig,
) -> ReanalyzeGameOutcome {
    let t0 = Instant::now();
    let game_id = format!("reanalyze_g{:06}", game_idx);
    let num_players = decks.len();
    let deck_names: Vec<String> = decks.iter().map(|d| d.name.clone()).collect();
    let seat_labels: Vec<String> = vec![
        format!("ReanalyzeMCTS-{}({})", cfg.mcts_config.num_sims, cfg.model.name());
        num_players
    ];

    let res = catch_unwind(AssertUnwindSafe(|| {
        replay_and_reanalyze_inner(
            db,
            decks,
            oracle,
            seed_rec,
            &game_id,
            &deck_names,
            &seat_labels,
            cfg,
            t0,
        )
    }));

    match res {
        Ok(out) => out,
        Err(panic_payload) => {
            let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            ReanalyzeGameOutcome {
                summary: GameSummaryRecord {
                    game_id,
                    seed: seed_rec.game_seed,
                    num_players,
                    decks: deck_names,
                    winner_seat: -1,
                    natural: false,
                    status: format!("panic: {msg}"),
                    turns: 0,
                    policy_trainable: false,
                    is_teacher: false,
                    elim_order: Vec::new(),
                    seat_policies: seat_labels,
                    decisions: 0,
                    searched_decisions: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    grpo_group_id: None,
                },
                records: Vec::new(),
                priority_decisions: 0,
                priority_passes: 0,
                entropy_sum: 0.0,
                entropy_count: 0,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn replay_and_reanalyze_inner(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    oracle: Option<&OracleTextTable>,
    seed_rec: &ReanalyzeSeedRecord,
    game_id: &str,
    deck_names: &[String],
    seat_labels: &[String],
    cfg: &ReanalyzeConfig,
    t0: Instant,
) -> ReanalyzeGameOutcome {
    let num_players = decks.len();
    let seat_deck_profiles: Vec<[f32; DECK_DIM]> = decks.iter().map(|d| d.deck_profile).collect();

    let mut state: GameState = match build_match_state(
        db,
        decks,
        seed_rec.game_seed,
        seed_rec.is_commander,
    ) {
        Ok(s) => s,
        Err(err) => {
            return ReanalyzeGameOutcome {
                summary: GameSummaryRecord {
                    game_id: game_id.to_string(),
                    seed: seed_rec.game_seed,
                    num_players,
                    decks: deck_names.to_vec(),
                    winner_seat: -1,
                    natural: false,
                    status: format!("init_error: {err}"),
                    turns: 0,
                    policy_trainable: false,
                    is_teacher: false,
                    elim_order: Vec::new(),
                    seat_policies: seat_labels.to_vec(),
                    decisions: 0,
                    searched_decisions: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    grpo_group_id: None,
                },
                records: Vec::new(),
                priority_decisions: 0,
                priority_passes: 0,
                entropy_sum: 0.0,
                entropy_count: 0,
            };
        }
    };

    let all_players: HashSet<PlayerId> = (0..num_players).map(|i| PlayerId(i as u8)).collect();
    let ai_configs: Vec<AiConfig> = (0..num_players)
        .map(|_| create_config_for_players(AiDifficulty::Medium, Platform::Native, num_players as u8))
        .collect();
    let mut rng = ChaCha20Rng::seed_from_u64(
        splitmix64(cfg.seed ^ seed_rec.game_seed ^ 0x5245_414E_414C_595A),
    );
    let mut history = PublicHistoryTracker::new();
    let mut seat_loop_guards: Vec<GreedyLoopGuard> =
        vec![GreedyLoopGuard::new(); num_players.max(1)];
    let mut traj_buf = GameTrajectoryBuffer::new(game_id, num_players, false);

    let target_steps: HashSet<usize> = seed_rec.top_uncertainty_steps.iter().copied().collect();
    let max_searches = if cfg.max_searches_per_game > 0 {
        cfg.max_searches_per_game
    } else {
        DEFAULT_REANALYZE_MAX_SEARCHES_PER_GAME
    };
    let u_thresh = if cfg.uncertainty_threshold.is_finite() {
        cfg.uncertainty_threshold.max(0.0)
    } else {
        DEFAULT_REANALYZE_UNCERTAINTY_THRESHOLD
    };
    let rollout_temp = if cfg.rollout_temp.is_finite() && cfg.rollout_temp > 0.0 {
        cfg.rollout_temp
    } else {
        DEFAULT_REANALYZE_ROLLOUT_TEMP
    };

    let deadline = if cfg.game_timeout_sec > 0 {
        Some(t0 + Duration::from_secs(cfg.game_timeout_sec))
    } else {
        None
    };

    let mut elim_order: Vec<usize> = Vec::new();
    let mut elim_seen: Vec<bool> = vec![false; num_players];
    let mut actions_taken = 0usize;
    let mut total_decisions = 0usize;
    let mut searched_decisions = 0usize;
    let mut priority_decisions = 0usize;
    let mut priority_passes = 0usize;
    let mut entropy_sum = 0.0f64;
    let mut entropy_count = 0usize;
    let mut status = "natural".to_string();

    loop {
        if let WaitingFor::GameOver { .. } = &state.waiting_for {
            break;
        }
        if matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
            let mut settled = 0usize;
            while matches!(state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if settled >= 64 || !settle_headless_contest(&mut state, &all_players, &mut rng) {
                    status = "contest_stalled".to_string();
                    break;
                }
                settled += 1;
            }
            if status != "natural" {
                break;
            }
            if let WaitingFor::GameOver { .. } = &state.waiting_for {
                break;
            }
        }

        for (i, pl) in state.players.iter().enumerate() {
            if i < elim_seen.len() && pl.is_eliminated && !elim_seen[i] {
                elim_seen[i] = true;
                elim_order.push(i);
            }
        }

        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                status = "timeout".to_string();
                break;
            }
        }
        if actions_taken >= cfg.action_cap {
            status = "action_cap".to_string();
            break;
        }
        if state.turn_number > cfg.turn_cap {
            status = "turn_cap".to_string();
            break;
        }

        let Some((semantic_owner, actor)) = next_decision_binding(&state) else {
            status = "no_decision_owner".to_string();
            break;
        };
        let owner_seat = semantic_owner.0 as usize;
        let actor_seat = actor.0 as usize;
        let guard_idx = actor_seat.min(seat_loop_guards.len() - 1);

        let candidates = enhanced_candidate_actions(&state, semantic_owner);
        if candidates.is_empty() {
            let contract = AiDecisionContract::issue(&state, semantic_owner);
            let Some(act_fb) = fallback_action(&state, &ai_configs[actor_seat], &contract) else {
                status = "no_candidates".to_string();
                break;
            };
            let ph_fb = PublicHistoryTracker::prepare_action(&state, semantic_owner, &act_fb);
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
            if apply_interaction(&mut state, actor, semantic_owner, candidates[0].action.clone())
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
            let enc_actions = encode_actions(&state, semantic_owner, &enc_state, &candidates);
            let root_eval = cfg.model.evaluate(&enc_state, &enc_actions);

            // Train-only privileged labels (NEVER fed into inference or MCTS!).
            let priv_labels = encode_privileged_labels(
                &state,
                semantic_owner,
                &seat_deck_profiles,
                oracle,
            );
            let snapshot = compute_state_snapshot(&state, semantic_owner);

            let turn_before = state.turn_number;
            let pre_turn_phase = (state.turn_number, state.phase);
            let (pre_sfp, pre_pfp) = GreedyLoopGuard::fingerprints(&state);

            let max_prior_prob = root_eval
                .probs
                .iter()
                .copied()
                .filter(|p| p.is_finite())
                .fold(0.0f32, f32::max);
            let trivial_priority = is_trivial_priority_skip(
                enc_actions.surface,
                state.phase,
                state.stack.is_empty(),
                max_prior_prob,
            );
            let searchable_surface = should_search_surface_for_state(
                enc_actions.surface,
                &state.waiting_for,
                candidates.len(),
            );
            let step_u = compute_decision_uncertainty(&root_eval.probs, root_eval.val_std_self());

            let near_target_step = target_steps.contains(&actions_taken)
                || target_steps.contains(&actions_taken.saturating_sub(1))
                || target_steps.contains(&(actions_taken + 1));

            let do_reanalyze_search = cfg.mcts_config.num_sims > 0
                && searchable_surface
                && !trivial_priority
                && searched_decisions < max_searches
                && (near_target_step || step_u >= u_thresh);

            if do_reanalyze_search {
                let (banned_root, any_banned) = seat_loop_guards[guard_idx].banned_mask_with_fps(
                    pre_turn_phase,
                    pre_sfp,
                    pre_pfp,
                    &candidates,
                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                );
                let sim_seed = splitmix64(
                    seed_rec.game_seed
                        ^ cfg.seed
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
                    cfg.model.as_ref(),
                    &cfg.mcts_config,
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
                let loop_guard_intervened = any_banned || repeat_before >= 1;

                let behavior_logp = mcts_res
                    .mcts_pi
                    .get(actual_chosen)
                    .copied()
                    .unwrap_or(1.0 / candidates.len() as f32)
                    .max(1e-8)
                    .ln();
                if enc_actions.surface == "priority" {
                    priority_decisions += 1;
                    if matches!(candidates[actual_chosen].action, GameAction::PassPriority) {
                        priority_passes += 1;
                    }
                }
                entropy_sum += shannon_entropy(&mcts_res.mcts_pi);
                entropy_count += 1;
                total_decisions += 1;
                if mcts_res.sims_done > 0 && !loop_guard_intervened {
                    searched_decisions += 1;
                }

                let rec = build_mcts_step_record(
                    game_id,
                    owner_seat,
                    turn_before,
                    &enc_state,
                    &enc_actions,
                    Some(&priv_labels),
                    actual_chosen,
                    !loop_guard_intervened,
                    !loop_guard_intervened,
                    mcts_res.sims_done,
                    mcts_res.mcts_pi,
                    mcts_res.prior_pi,
                    behavior_logp,
                    mcts_res.mcts_q,
                    mcts_res.root_value,
                );
                traj_buf.push(rec, snapshot);
            } else {
                // Non-searched low-uncertainty continuation step: clean low-temp policy + loop guard.
                let mut sp = softmax_with_temp(&root_eval.logits, rollout_temp);
                let _masked = mask_looping_probs(
                    &mut sp,
                    &candidates,
                    &state,
                    &seat_loop_guards[guard_idx],
                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                );
                let chosen_init = sample_categorical(&sp, &mut rng);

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
                seat_loop_guards[guard_idx].record_action_with_fps(
                    pre_turn_phase,
                    pre_sfp,
                    pre_pfp,
                    &candidates[actual_chosen].action,
                );

                let behavior_logp = sp
                    .get(actual_chosen)
                    .copied()
                    .unwrap_or(1.0 / candidates.len() as f32)
                    .max(1e-8)
                    .ln();
                if enc_actions.surface == "priority" {
                    priority_decisions += 1;
                    if matches!(candidates[actual_chosen].action, GameAction::PassPriority) {
                        priority_passes += 1;
                    }
                }
                entropy_sum += shannon_entropy(&root_eval.probs);
                entropy_count += 1;
                total_decisions += 1;

                let mut rec = build_trajectory_record(
                    game_id,
                    owner_seat,
                    turn_before,
                    &enc_state,
                    &enc_actions,
                    Some(&priv_labels),
                    actual_chosen,
                    false,
                    None,
                    root_eval.probs,
                    behavior_logp,
                    rollout_temp,
                    root_eval.value,
                    root_eval.value,
                );
                // Keep policy distillation strictly on freshly re-searched MCTS decisions.
                rec.policy_trainable = false;
                traj_buf.push(rec, snapshot);
            }
        }

        actions_taken += 1;
    }

    for (i, pl) in state.players.iter().enumerate() {
        if i < elim_seen.len() && pl.is_eliminated && !elim_seen[i] {
            elim_seen[i] = true;
            elim_order.push(i);
        }
    }

    let (natural, winner_seat) = match &state.waiting_for {
        WaitingFor::GameOver { winner: Some(w) } if status == "natural" => (true, w.0 as i32),
        WaitingFor::GameOver { winner: None } if status == "natural" => {
            status = "draw".to_string();
            (false, -1)
        }
        _ => (false, -1),
    };

    let final_records = traj_buf.finalize(&state, winner_seat);
    let searched_final = final_records
        .iter()
        .filter(|r| r.searched)
        .count()
        .max(searched_decisions);

    ReanalyzeGameOutcome {
        summary: GameSummaryRecord {
            game_id: game_id.to_string(),
            seed: seed_rec.game_seed,
            num_players,
            decks: deck_names.to_vec(),
            winner_seat,
            natural,
            status,
            turns: state.turn_number,
            policy_trainable: natural,
            is_teacher: false,
            elim_order,
            seat_policies: seat_labels.to_vec(),
            decisions: final_records.len().max(total_decisions),
            searched_decisions: searched_final,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            grpo_group_id: None,
        },
        records: final_records,
        priority_decisions,
        priority_passes,
        entropy_sum,
        entropy_count,
    }
}

/// Run V13 Dual-GPU Async MuZero Reanalyze across up to `cfg.max_games` highest-priority seeds
/// from `cfg.seeds_file`, writing `trajectories.azbin.gz` (or `.jsonl.gz`), `games_summary.jsonl`,
/// and `done.json` into `cfg.out_dir`.
pub fn run_reanalyze(
    db: &CardDatabase,
    decks: &[LoadedDeck],
    oracle: Option<&OracleTextTable>,
    cfg: &ReanalyzeConfig,
) -> Result<serde_json::Value, String> {
    if decks.is_empty() {
        return Err("no decks provided for reanalyze".to_string());
    }
    let deck_map: HashMap<&str, &LoadedDeck> =
        decks.iter().map(|d| (d.name.as_str(), d)).collect();
    let selected =
        load_and_select_reanalyze_seeds(&cfg.seeds_file, &deck_map, cfg.max_games, cfg.seed)?;
    let writer = TrajectoryWriter::create_with_format(&cfg.out_dir, cfg.traj_format)?;
    let total_games = selected.len();
    let t0 = Instant::now();

    if total_games == 0 {
        let mut extra = serde_json::Map::new();
        extra.insert("mode".into(), serde_json::json!("reanalyze"));
        extra.insert("model".into(), serde_json::json!(cfg.model.name()));
        extra.insert("reanalyze_games".into(), serde_json::json!(0));
        extra.insert("natural_games".into(), serde_json::json!(0));
        extra.insert("searched_decisions".into(), serde_json::json!(0));
        return writer.finish_and_write_done(extra);
    }

    println!(
        "[reanalyze] starting {} high-priority games (model={}, mcts_sims={}, depth={}, belief_det={}, belief_worlds={}, regret_mix={:.2}, leaf_batch={}, fmt={})",
        total_games,
        cfg.model.name(),
        cfg.mcts_config.num_sims,
        cfg.mcts_config.max_depth,
        cfg.mcts_config.belief_determinize,
        cfg.mcts_config.belief_worlds.max(1),
        cfg.mcts_config.root_regret_mix.clamp(0.0, 0.5),
        cfg.mcts_config.leaf_batch.max(1),
        cfg.traj_format.as_str(),
    );

    let completed = AtomicUsize::new(0);
    let natural_cnt = AtomicUsize::new(0);
    let report_every = (total_games / 10).max(1);

    let outcomes: Vec<Result<ReanalyzeGameOutcome, String>> = selected
        .par_iter()
        .enumerate()
        .map(|(idx, seed_rec)| {
            let pod_refs: Vec<&LoadedDeck> = seed_rec
                .decks
                .iter()
                .map(|name| {
                    *deck_map
                        .get(name.as_str())
                        .expect("pre-filtered deck must exist in deck_map")
                })
                .collect();
            let outcome = replay_and_reanalyze_game(db, &pod_refs, oracle, seed_rec, idx, cfg);
            writer.write_game(&outcome.summary, &outcome.records)?;

            let done_now = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if outcome.summary.natural {
                natural_cnt.fetch_add(1, Ordering::Relaxed);
            }
            if done_now % report_every == 0 || done_now == total_games {
                let dt = t0.elapsed().as_secs_f64().max(1e-3);
                let nat = natural_cnt.load(Ordering::Relaxed);
                let gph = (nat as f64) / (dt / 3600.0);
                println!(
                    "[reanalyze] {done_now}/{total_games} games | natural={nat} ({:.1}%) | {:.0} games/hr",
                    100.0 * nat as f64 / done_now as f64,
                    gph
                );
            }
            Ok(outcome)
        })
        .collect();

    let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut nat_games = 0usize;
    let mut tot_decisions = 0usize;
    let mut tot_searched = 0usize;
    let mut tot_pri = 0usize;
    let mut tot_pass = 0usize;
    let mut ent_sum = 0.0f64;
    let mut ent_cnt = 0usize;

    for res in outcomes {
        let out = res?;
        *status_counts.entry(out.summary.status.clone()).or_insert(0) += 1;
        if out.summary.natural && out.summary.winner_seat >= 0 {
            nat_games += 1;
        }
        tot_decisions += out.summary.decisions;
        tot_searched += out.summary.searched_decisions;
        tot_pri += out.priority_decisions;
        tot_pass += out.priority_passes;
        ent_sum += out.entropy_sum;
        ent_cnt += out.entropy_count;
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

    let mut extra = serde_json::Map::new();
    extra.insert("mode".into(), serde_json::json!("reanalyze"));
    extra.insert("model".into(), serde_json::json!(cfg.model.name()));
    extra.insert("reanalyze_games".into(), serde_json::json!(total_games));
    extra.insert("natural_games".into(), serde_json::json!(nat_games));
    extra.insert(
        "natural_rate".into(),
        serde_json::json!(nat_games as f64 / total_games as f64),
    );
    extra.insert("total_decisions".into(), serde_json::json!(tot_decisions));
    extra.insert("searched_decisions".into(), serde_json::json!(tot_searched));
    extra.insert("mcts_sims".into(), serde_json::json!(cfg.mcts_config.num_sims));
    extra.insert(
        "mcts_depth".into(),
        serde_json::json!(cfg.mcts_config.max_depth),
    );
    extra.insert(
        "belief_determinize".into(),
        serde_json::json!(cfg.mcts_config.belief_determinize),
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
        "mcts_leaf_batch".into(),
        serde_json::json!(cfg.mcts_config.leaf_batch.max(1)),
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
        "pass_prob".into(),
        serde_json::json!((pass_prob * 10000.0).round() / 10000.0),
    );
    extra.insert(
        "mean_entropy".into(),
        serde_json::json!((mean_entropy * 10000.0).round() / 10000.0),
    );
    extra.insert("status_counts".into(), serde_json::json!(status_counts));

    println!(
        "[reanalyze] DONE: natural={nat_games}/{total_games} | decisions={tot_decisions} (searched={tot_searched}) | pass_prob={:.3} | entropy={:.3} | {:.1}s",
        pass_prob,
        mean_entropy,
        elapsed,
    );

    writer.finish_and_write_done(extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decks::load_dck_file;
    use crate::onnx_eval::UniformEvaluator;
    use crate::selfplay::{run_hybrid_selfplay, HybridSelfPlayConfig};
    use std::fs;
    use std::io::Write;

    #[test]
    fn v13_reanalyze_seed_selection_dedups_and_orders_by_priority() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_v13_reanalyze_sel_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let seeds_path = tmp_dir.join("reanalyze_seeds.jsonl");

        let rows = vec![
            ReanalyzeSeedRecord {
                game_id: "sl000000".into(),
                game_seed: 100,
                decks: vec!["DeckA".into(), "DeckB".into()],
                opp_model_idx: None,
                is_mirror: false,
                natural: true,
                winner_seat: 0,
                learner_seat: Some(0),
                loss_or_low_wr_priority: 0.40,
                top_uncertainty_steps: vec![4, 8],
                mean_top_uncertainty: 0.30,
                num_players: 2,
                is_commander: false,
            },
            // Same deal duplicate with higher priority -> must replace lower-priority duplicate
            ReanalyzeSeedRecord {
                game_id: "sl000001".into(),
                game_seed: 100,
                decks: vec!["DeckA".into(), "DeckB".into()],
                opp_model_idx: None,
                is_mirror: false,
                natural: true,
                winner_seat: 1,
                learner_seat: Some(0),
                loss_or_low_wr_priority: 1.25,
                top_uncertainty_steps: vec![5, 10],
                mean_top_uncertainty: 0.65,
                num_players: 2,
                is_commander: false,
            },
            // Non-natural game -> ranked after natural games
            ReanalyzeSeedRecord {
                game_id: "sl000002".into(),
                game_seed: 200,
                decks: vec!["DeckA".into(), "DeckB".into()],
                opp_model_idx: None,
                is_mirror: false,
                natural: false,
                winner_seat: -1,
                learner_seat: Some(0),
                loss_or_low_wr_priority: 9.9,
                top_uncertainty_steps: vec![1],
                mean_top_uncertainty: 0.9,
                num_players: 2,
                is_commander: false,
            },
            // Unknown deck -> filtered out
            ReanalyzeSeedRecord {
                game_id: "sl000003".into(),
                game_seed: 300,
                decks: vec!["MissingDeck".into(), "DeckB".into()],
                opp_model_idx: None,
                is_mirror: false,
                natural: true,
                winner_seat: 0,
                learner_seat: Some(0),
                loss_or_low_wr_priority: 5.0,
                top_uncertainty_steps: vec![2],
                mean_top_uncertainty: 0.9,
                num_players: 2,
                is_commander: false,
            },
            // Second natural deal with medium priority
            ReanalyzeSeedRecord {
                game_id: "sl000004".into(),
                game_seed: 400,
                decks: vec!["DeckB".into(), "DeckA".into()],
                opp_model_idx: Some(0),
                is_mirror: false,
                natural: true,
                winner_seat: 1,
                learner_seat: Some(0),
                loss_or_low_wr_priority: 0.90,
                top_uncertainty_steps: vec![7],
                mean_top_uncertainty: 0.55,
                num_players: 2,
                is_commander: false,
            },
        ];
        {
            let mut f = File::create(&seeds_path).unwrap();
            for r in &rows {
                writeln!(f, "{}", serde_json::to_string(r).unwrap()).unwrap();
            }
        }

        let deck_a = LoadedDeck {
            name: "DeckA".into(),
            mainboard: Vec::new(),
            sideboard: Vec::new(),
            deck_profile: [0.0; DECK_DIM],
        };
        let deck_b = LoadedDeck {
            name: "DeckB".into(),
            mainboard: Vec::new(),
            sideboard: Vec::new(),
            deck_profile: [0.0; DECK_DIM],
        };
        let mut deck_map: HashMap<&str, &LoadedDeck> = HashMap::new();
        deck_map.insert("DeckA", &deck_a);
        deck_map.insert("DeckB", &deck_b);

        let picked = load_and_select_reanalyze_seeds(&seeds_path, &deck_map, 2, 42).unwrap();
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0].game_seed, 100);
        assert!((picked[0].loss_or_low_wr_priority - 1.25).abs() < 1e-6);
        assert_eq!(picked[1].game_seed, 400);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn v13_reanalyze_e2e_smoke_from_selfplay_seeds() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .expect("rust/")
                    .parent()
                    .expect("repo root")
                    .to_path_buf();
                let card_data = repo_root.join(".runtime/phase/client/public/card-data.json");
                if !card_data.is_file() {
                    return;
                }
                let db = CardDatabase::from_export(&card_data).expect("load card-data.json");
                let deck_a = load_dck_file(
                    &repo_root.join("decks/pioneer/RedDeckWins.dck"),
                    &db,
                    None,
                )
                .expect("load RedDeckWins.dck");
                let deck_b = load_dck_file(
                    &repo_root.join("decks/pioneer/MonoWhiteHumans.dck"),
                    &db,
                    None,
                )
                .expect("load MonoWhiteHumans.dck");
                let decks = vec![deck_a, deck_b];

                let tmp_dir = std::env::temp_dir().join(format!(
                    "phase_az_v13_reanalyze_e2e_{}",
                    std::process::id()
                ));
                let _ = fs::remove_dir_all(&tmp_dir);
                let sp_dir = tmp_dir.join("selfplay");
                let re_dir = tmp_dir.join("reanalyze");

                let model: Arc<dyn PolicyEvaluator> = Arc::new(UniformEvaluator::new());
                let sp_cfg = HybridSelfPlayConfig {
                    out_dir: sp_dir.clone(),
                    searchless_games: 2,
                    mcts_games: 0,
                    num_players: 2,
                    is_commander: false,
                    latest_model: Arc::clone(&model),
                    opp_models: Vec::new(),
                    phase_ai_prob: 0.0,
                    phase_ai_difficulty: AiDifficulty::Medium,
                    latest_self_prob: 1.0,
                    opp_greedy: false,
                    temp_min: 0.15,
                    temp_max: 0.8,
                    mcts_config: MctsConfig {
                        num_sims: 8,
                        max_depth: 6,
                        time_budget_ms: 400,
                        ..MctsConfig::default()
                    },
                    mcts_fast_sims: 0,
                    mcts_full_prob: 1.0,
                    grpo_group_size: 1,
                    mirror_prob: 0.0,
                    deck_weights: Vec::new(),
                    subsurface_eps: 0.0,
                    vine_game_frac: 0.0,
                    vine_forks_per_game: 0,
                    vine_branches: 0,
                    vine_max_turns: 0,
                    vine_rollouts: 1,
                    vine_tau: 0.25,
                    uncertainty_search_alpha: 1.0,
                    vine_uncertainty_select: true,
                    vine_rollout_temp: 0.15,
                    vine_rollout_sims: 0,
                    mcts_exclude_subsurface: false,
                    traj_format: TrajFormat::AzBin,
                    seed: 1301,
                    action_cap: 1500,
                    turn_cap: 30,
                    game_timeout_sec: 60,
                };
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .stack_size(16 * 1024 * 1024)
                    .build()
                    .expect("build 16 MiB rayon pool");

                let sp_done = pool.install(|| {
                    run_hybrid_selfplay(&db, &decks, None, &sp_cfg)
                        .expect("run_hybrid_selfplay must succeed")
                });
                let seeds_file = sp_dir.join("reanalyze_seeds.jsonl");
                assert!(
                    seeds_file.is_file(),
                    "selfplay must write reanalyze_seeds.jsonl"
                );
                assert_eq!(sp_done["reanalyze_seeds_written"].as_u64(), Some(2));

                let re_cfg = ReanalyzeConfig {
                    out_dir: re_dir.clone(),
                    seeds_file: seeds_file.clone(),
                    model,
                    max_games: 1,
                    mcts_config: MctsConfig {
                        num_sims: 8,
                        max_depth: 6,
                        max_considered_actions: 4,
                        time_budget_ms: 500,
                        belief_determinize: false,
                        belief_worlds: 3,
                        root_regret_mix: 0.25,
                        leaf_batch: 2,
                        ..MctsConfig::default()
                    },
                    traj_format: TrajFormat::AzBin,
                    seed: 1302,
                    action_cap: 1500,
                    turn_cap: 30,
                    game_timeout_sec: 60,
                    max_searches_per_game: 4,
                    uncertainty_threshold: 0.45,
                    rollout_temp: 0.15,
                };
                let re_done = pool.install(|| {
                    run_reanalyze(&db, &decks, None, &re_cfg).expect("run_reanalyze must succeed")
                });
                assert_eq!(re_done["mode"].as_str(), Some("reanalyze"));
                assert_eq!(re_done["reanalyze_games"].as_u64(), Some(1));
                assert!(
                    re_done["searched_decisions"].as_u64().unwrap_or(0) > 0,
                    "reanalyze must produce searched MCTS decisions, got {re_done}"
                );
                assert!(re_dir.join("trajectories.azbin.gz").is_file());
                assert!(re_dir.join("games_summary.jsonl").is_file());
                assert!(re_dir.join("done.json").is_file());

                let _ = fs::remove_dir_all(&tmp_dir);
            })
            .expect("spawn v13 reanalyze smoke thread")
            .join()
            .expect("v13 reanalyze smoke thread panicked");
    }
}
