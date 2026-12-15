//! Honest Paired-Seed Duplicate (`--swap-sides`) Arena Evaluation.
//!
//! Mirrors `src/mtg_alphazero/arena.py` exactly:
//! - Pairs identical RNG seeds, opening hands, library orders, and starting player across legs.
//! - In `--swap-sides` mode (1v1 Duplicate Bridge):
//!   - Leg 1: Seat `s` = Candidate (`deck_a`), Seat `1-s` = Baseline (`deck_b`)
//!   - Leg 2: Seat `s` = Baseline (`deck_a`), Seat `1-s` = Candidate (`deck_b`)
//! - Verifies `same_openings_and_first` and `same_kept_hands` (post-mulligan).
//! - Reports natural vs total legs honestly (never dropping timeouts or failures silently).
//! - Computes Wilson 95% CIs, deck-stratified paired bootstrap 95% CI, exact two-sided McNemar
//!   p-value, per-deck breakdown, and writes `pairs.jsonl` + `arena_summary.json`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use engine::database::CardDatabase;
use phase_ai::config::AiDifficulty;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::decks::LoadedDeck;
use crate::features::OracleTextTable;
use crate::mcts::MctsConfig;
use crate::selfplay::{play_single_game, SeatPolicy, SingleGameConfig, SingleGameOutcome};
use crate::types::PolicyEvaluator;

/// Baseline opponent specification for Arena evaluation.
#[derive(Clone)]
pub enum ArenaBaseline {
    PhaseAi {
        difficulty: AiDifficulty,
        label: String,
    },
    Model {
        evaluator: Arc<dyn PolicyEvaluator>,
        label: String,
    },
}

impl ArenaBaseline {
    pub fn label(&self) -> &str {
        match self {
            ArenaBaseline::PhaseAi { label, .. } | ArenaBaseline::Model { label, .. } => label,
        }
    }
}

/// Configuration for a paired-seed Arena evaluation run.
pub struct ArenaConfig {
    pub out_dir: PathBuf,
    pub candidate: Arc<dyn PolicyEvaluator>,
    pub candidate_label: String,
    pub baseline: ArenaBaseline,
    pub pairs_per_deck: usize,
    pub num_players: usize,
    pub is_commander: bool,
    pub swap_sides: bool,
    pub mcts_config: MctsConfig,
    pub seed: u64,
    pub action_cap: usize,
    pub turn_cap: u32,
    pub game_timeout_sec: u64,
}

/// Single paired deal row written to `pairs.jsonl` (matching `src/mtg_alphazero/arena.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairRecord {
    pub pair_idx: usize,
    pub deck: String,
    pub seed: u64,
    pub seat: usize,
    pub pod: Vec<String>,
    pub same_openings_and_first: bool,
    pub same_kept_hands: bool,
    pub cand_ending: String,
    pub base_ending: String,
    pub cand_win: Option<i32>,
    pub base_win: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swap_sides: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_win_swap: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_win_swap: Option<i32>,
}

/// Per-deck Arena summary breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckArenaStats {
    pub planned_pairs: usize,
    pub complete_pairs: usize,
    pub cand_wins: usize,
    pub base_wins: usize,
    pub cand_win_rate: f64,
    pub base_win_rate: f64,
    pub win_rate_diff: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_cand_wins: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_total_games: Option<usize>,
}

/// Top-level `arena_summary.json` matching `src/mtg_alphazero/arena.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaSummary {
    pub candidate: String,
    pub baseline: String,
    pub planned_pairs: usize,
    pub matched_openings: usize,
    pub matched_opening_hands: usize,
    pub matched_kept_hands: usize,
    pub complete_pairs: usize,
    pub natural_legs: usize,
    pub total_legs: usize,
    pub cand_wins: usize,
    pub base_wins: usize,
    pub cand_win_rate: f64,
    pub base_win_rate: f64,
    pub cand_wilson_95: [f64; 2],
    pub base_wilson_95: [f64; 2],
    pub win_rate_diff: f64,
    pub cand_only_wins: usize,
    pub base_only_wins: usize,
    pub paired_bootstrap_95: [f64; 2],
    pub mcnemar_p: f64,
    pub elapsed_sec: f64,
    pub per_deck: BTreeMap<String, DeckArenaStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swap_sides: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_total_games: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_cand_wins: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_base_wins: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_cand_win_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_base_win_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h2h_cand_wilson_95: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweeps_2_0: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub splits_1_1: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweeps_0_2: Option<usize>,
}

#[inline]
fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

#[inline]
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Wilson score 95% confidence interval for a binomial proportion.
pub fn wilson_ci(wins: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    const Z: f64 = 1.959963984540054;
    let nf = n as f64;
    let p = wins as f64 / nf;
    let z2 = Z * Z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (Z * ((p * (1.0 - p) + z2 / (4.0 * nf)) / nf).sqrt()) / denom;
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// Exact two-sided McNemar test p-value from discordant pair counts `(b, c)`.
///
/// Computed in log-space with log-sum-exp so it stays accurate without overflow/underflow
/// for arbitrarily large `n = b + c`.
pub fn exact_mcnemar_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let mut log_terms = Vec::with_capacity(k + 1);
    let mut log_t = -(n as f64) * std::f64::consts::LN_2;
    log_terms.push(log_t);
    for i in 1..=k {
        log_t += ((n - i + 1) as f64).ln() - (i as f64).ln();
        log_terms.push(log_t);
    }
    let max_log = log_terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = log_terms.iter().map(|&lt| (lt - max_log).exp()).sum();
    let tail = (max_log + sum_exp.ln()).exp();
    (2.0 * tail).min(1.0)
}

/// Linear-interpolated percentile matching `numpy.percentile`.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Deck-stratified paired bootstrap 95% CI on mean win-rate difference (`cand - base`).
pub fn paired_bootstrap_ci(
    pairs_by_deck: &BTreeMap<String, Vec<f64>>,
    n_resamples: usize,
    seed: u64,
) -> (f64, f64) {
    let arrays: Vec<&[f64]> = pairs_by_deck
        .values()
        .filter(|v| !v.is_empty())
        .map(Vec::as_slice)
        .collect();
    let total_n: usize = arrays.iter().map(|a| a.len()).sum();
    if total_n == 0 || n_resamples == 0 {
        return (0.0, 0.0);
    }

    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut diffs = Vec::with_capacity(n_resamples);
    let inv_n = 1.0 / (total_n as f64);
    for _ in 0..n_resamples {
        let mut sum = 0.0f64;
        for arr in &arrays {
            let m = arr.len();
            for _ in 0..m {
                sum += arr[rng.random_range(0..m)];
            }
        }
        diffs.push(sum * inv_n);
    }
    diffs.sort_by(|a, b| a.total_cmp(b));
    (
        percentile_sorted(&diffs, 2.5),
        percentile_sorted(&diffs, 97.5),
    )
}

#[derive(Clone)]
struct ScheduledDeal {
    pair_idx: usize,
    deck_name: String,
    seed: u64,
    seat: usize,
    /// Indices into eval_decks (`true`) or opp_decks (`false`).
    pod_deck_refs: Vec<(bool, usize)>,
    pod_names: Vec<String>,
}

#[derive(Clone, Copy)]
enum ArenaLeg {
    Cand,
    Base,
}

/// Execute a paired-seed Arena evaluation across `eval_decks` vs `opp_decks`, writing
/// `pairs.jsonl` and `arena_summary.json` into `cfg.out_dir`.
pub fn run_paired_arena(
    db: &CardDatabase,
    eval_decks: &[LoadedDeck],
    opp_decks: &[LoadedDeck],
    oracle: Option<&OracleTextTable>,
    cfg: &ArenaConfig,
) -> Result<ArenaSummary, String> {
    if eval_decks.is_empty() {
        return Err("no eval decks provided for arena".to_string());
    }
    if cfg.num_players < 2 || cfg.num_players > 4 {
        return Err(format!(
            "num_players must be in [2, 4], got {}",
            cfg.num_players
        ));
    }
    if cfg.swap_sides && cfg.num_players != 2 {
        return Err(format!(
            "--swap-sides duplicate arena requires num_players == 2, got {}",
            cfg.num_players
        ));
    }
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create {}: {e}", cfg.out_dir.display()))?;

    let t0 = Instant::now();
    let total_pairs = eval_decks.len() * cfg.pairs_per_deck;

    // Generate unique deterministic seeds in [1_000_000_000, 1_900_000_000) mirroring arena.py.
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed);
    let mut used_seeds: HashSet<u64> = HashSet::with_capacity(total_pairs * 2);
    let mut deals: Vec<ScheduledDeal> = Vec::with_capacity(total_pairs);

    let mut pair_idx = 0usize;
    for (eval_idx, eval_deck) in eval_decks.iter().enumerate() {
        for k in 0..cfg.pairs_per_deck {
            let pair_seed = loop {
                let s = rng.random_range(1_000_000_000u64..1_900_000_000u64);
                if used_seeds.insert(s) {
                    break s;
                }
            };
            let seat = k % cfg.num_players;
            let mut pod_rng = ChaCha20Rng::seed_from_u64(pair_seed);
            let need = cfg.num_players - 1;

            let non_mirror: Vec<usize> = opp_decks
                .iter()
                .enumerate()
                .filter(|(_, d)| d.name != eval_deck.name)
                .map(|(i, _)| i)
                .collect();

            let mut pod_refs: Vec<(bool, usize)> = if non_mirror.len() >= need {
                let mut pool = non_mirror;
                pool.shuffle(&mut pod_rng);
                pool.into_iter().take(need).map(|i| (false, i)).collect()
            } else if !opp_decks.is_empty() {
                (0..need)
                    .map(|_| (false, pod_rng.random_range(0..opp_decks.len())))
                    .collect()
            } else {
                vec![(true, eval_idx); need]
            };

            pod_refs.insert(seat, (true, eval_idx));
            let pod_names: Vec<String> = pod_refs
                .iter()
                .map(|&(is_eval, idx)| {
                    if is_eval {
                        eval_decks[idx].name.clone()
                    } else {
                        opp_decks[idx].name.clone()
                    }
                })
                .collect();

            deals.push(ScheduledDeal {
                pair_idx,
                deck_name: eval_deck.name.clone(),
                seed: pair_seed,
                seat,
                pod_deck_refs: pod_refs,
                pod_names,
            });
            pair_idx += 1;
        }
    }

    let swap_tag = if cfg.swap_sides {
        " [SWAP-SIDES H2H]"
    } else {
        ""
    };
    println!(
        "[arena]{swap_tag} {} paired deals ({}P{} | {} decks x {}) | cand={} vs base={} | mcts_sims={} (c_visit={:.1}, c_scale={:.2}, belief_det={}, det_k={}, belief_worlds={}, regret_mix={:.2}, leaf_batch={})",
        deals.len(),
        cfg.num_players,
        if cfg.is_commander { " Commander" } else { " Constructed" },
        eval_decks.len(),
        cfg.pairs_per_deck,
        cfg.candidate_label,
        cfg.baseline.label(),
        cfg.mcts_config.num_sims,
        cfg.mcts_config.c_visit,
        cfg.mcts_config.c_scale,
        cfg.mcts_config.belief_determinize,
        cfg.mcts_config.belief_det_candidates,
        cfg.mcts_config.belief_worlds.max(1),
        cfg.mcts_config.root_regret_mix.clamp(0.0, 0.5),
        cfg.mcts_config.leaf_batch.max(1),
    );

    let mut eval_mcts_cfg = cfg.mcts_config.clone();
    eval_mcts_cfg.eval_mode = true;
    // HARD RULE: SHA jitter is NEVER enabled during Arena evaluation.
    eval_mcts_cfg.sha_jitter = 0.0;

    let make_cand_policy = || -> SeatPolicy {
        if eval_mcts_cfg.num_sims > 0 {
            SeatPolicy::Mcts {
                evaluator: Arc::clone(&cfg.candidate),
                mcts_config: eval_mcts_cfg.clone(),
                fallback_temp_min: 0.0,
                fallback_temp_max: 0.0,
                label: format!("cand:{}", cfg.candidate_label),
            }
        } else {
            SeatPolicy::Searchless {
                evaluator: Arc::clone(&cfg.candidate),
                temp_min: 0.0,
                temp_max: 0.0,
                greedy: true,
                label: format!("cand:{}", cfg.candidate_label),
            }
        }
    };

    let make_base_policy = || -> SeatPolicy {
        match &cfg.baseline {
            ArenaBaseline::PhaseAi { difficulty, label } => SeatPolicy::PhaseAi {
                difficulty: *difficulty,
                label: label.clone(),
            },
            ArenaBaseline::Model { evaluator, label } => {
                if eval_mcts_cfg.num_sims > 0 {
                    SeatPolicy::Mcts {
                        evaluator: Arc::clone(evaluator),
                        mcts_config: eval_mcts_cfg.clone(),
                        fallback_temp_min: 0.0,
                        fallback_temp_max: 0.0,
                        label: format!("base:{label}"),
                    }
                } else {
                    SeatPolicy::Searchless {
                        evaluator: Arc::clone(evaluator),
                        temp_min: 0.0,
                        temp_max: 0.0,
                        greedy: true,
                        label: format!("base:{label}"),
                    }
                }
            }
        }
    };

    // Flatten all (pair, leg) jobs so rayon load-balances legs dynamically across all workers.
    let mut leg_jobs: Vec<(usize, ArenaLeg)> = Vec::with_capacity(deals.len() * 2);
    for d_idx in 0..deals.len() {
        leg_jobs.push((d_idx, ArenaLeg::Cand));
        leg_jobs.push((d_idx, ArenaLeg::Base));
    }

    let total_legs = leg_jobs.len();
    let done_legs = AtomicUsize::new(0);
    let report_every = (total_legs / 10).clamp(1, 20);

    let leg_results: Vec<(usize, ArenaLeg, SingleGameOutcome)> = leg_jobs
        .into_par_iter()
        .map(|(deal_idx, leg)| {
            let deal = &deals[deal_idx];
            let pod_refs: Vec<&LoadedDeck> = deal
                .pod_deck_refs
                .iter()
                .map(|&(is_eval, idx)| {
                    if is_eval {
                        &eval_decks[idx]
                    } else {
                        &opp_decks[idx]
                    }
                })
                .collect();

            let mut seat_policies = Vec::with_capacity(cfg.num_players);
            for s in 0..cfg.num_players {
                let is_cand = match (cfg.swap_sides, leg) {
                    (true, ArenaLeg::Cand) => s == deal.seat,
                    (true, ArenaLeg::Base) => s != deal.seat,
                    (false, ArenaLeg::Cand) => s == deal.seat,
                    (false, ArenaLeg::Base) => false,
                };
                if is_cand {
                    seat_policies.push(make_cand_policy());
                } else {
                    seat_policies.push(make_base_policy());
                }
            }

            let leg_suffix = match leg {
                ArenaLeg::Cand => "cand",
                ArenaLeg::Base => "base",
            };
            let game_cfg = SingleGameConfig {
                game_id: format!("p{:04}-{leg_suffix}", deal.pair_idx),
                seed: deal.seed,
                is_commander: cfg.is_commander,
                is_teacher: false,
                policy_trainable: false,
                record_seats: vec![false; cfg.num_players],
                priority_rate: 0.0,
                combat_rate: 0.0,
                action_cap: cfg.action_cap,
                turn_cap: cfg.turn_cap,
                game_timeout_sec: cfg.game_timeout_sec,
                measurement_mode: true,
                audit_hands: true,
            };

            let outcome = play_single_game(db, &pod_refs, &seat_policies, oracle, &game_cfg);
            let done_now = done_legs.fetch_add(1, Ordering::Relaxed) + 1;
            if done_now % report_every == 0 || done_now == total_legs {
                println!(
                    "[arena] progress {done_now}/{total_legs} legs ({:.1}s)",
                    t0.elapsed().as_secs_f64()
                );
            }
            (deal_idx, leg, outcome)
        })
        .collect();

    let mut cand_outcomes: Vec<Option<SingleGameOutcome>> = vec![None; deals.len()];
    let mut base_outcomes: Vec<Option<SingleGameOutcome>> = vec![None; deals.len()];
    let mut natural_legs = 0usize;

    for (deal_idx, leg, outcome) in leg_results {
        if outcome.summary.natural && outcome.summary.winner_seat >= 0 {
            natural_legs += 1;
        }
        match leg {
            ArenaLeg::Cand => cand_outcomes[deal_idx] = Some(outcome),
            ArenaLeg::Base => base_outcomes[deal_idx] = Some(outcome),
        }
    }

    let mut pair_records: Vec<PairRecord> = Vec::with_capacity(deals.len());
    for (idx, deal) in deals.iter().enumerate() {
        let cr = cand_outcomes[idx].as_ref().expect("cand leg executed");
        let br = base_outcomes[idx].as_ref().expect("base leg executed");

        let same_openings = cr.initial_hands.is_some()
            && cr.initial_hands == br.initial_hands
            && cr.first_player == br.first_player;
        let same_kept = cr.kept_hands.is_some()
            && cr.kept_hands == br.kept_hands
            && cr.first_player == br.first_player;

        let cand_win = if cr.summary.natural && cr.summary.winner_seat >= 0 {
            Some(i32::from(cr.summary.winner_seat as usize == deal.seat))
        } else {
            None
        };
        let base_win = if br.summary.natural && br.summary.winner_seat >= 0 {
            Some(i32::from(br.summary.winner_seat as usize == deal.seat))
        } else {
            None
        };

        let (swap_flag, cand_win_swap, base_win_swap) = if cfg.swap_sides {
            let opp_seat = 1 - deal.seat;
            let cws = if br.summary.natural && br.summary.winner_seat >= 0 {
                Some(i32::from(br.summary.winner_seat as usize == opp_seat))
            } else {
                None
            };
            let bws = if cr.summary.natural && cr.summary.winner_seat >= 0 {
                Some(i32::from(cr.summary.winner_seat as usize == opp_seat))
            } else {
                None
            };
            (Some(true), cws, bws)
        } else {
            (None, None, None)
        };

        pair_records.push(PairRecord {
            pair_idx: deal.pair_idx,
            deck: deal.deck_name.clone(),
            seed: deal.seed,
            seat: deal.seat,
            pod: deal.pod_names.clone(),
            same_openings_and_first: same_openings,
            same_kept_hands: same_kept,
            cand_ending: cr.summary.status.clone(),
            base_ending: br.summary.status.clone(),
            cand_win,
            base_win,
            swap_sides: swap_flag,
            cand_win_swap,
            base_win_swap,
        });
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let summary = summarize_pair_records(
        &pair_records,
        &cfg.candidate_label,
        cfg.baseline.label(),
        natural_legs,
        total_legs,
        elapsed,
    );

    // Write pairs.jsonl
    let pairs_path = cfg.out_dir.join("pairs.jsonl");
    let mut pairs_buf = String::with_capacity(pair_records.len() * 256);
    for pr in &pair_records {
        let line = serde_json::to_string(pr)
            .map_err(|e| format!("failed to serialize pair record: {e}"))?;
        pairs_buf.push_str(&line);
        pairs_buf.push('\n');
    }
    fs::write(&pairs_path, pairs_buf)
        .map_err(|e| format!("failed to write {}: {e}", pairs_path.display()))?;

    // Atomically write arena_summary.json
    let summary_tmp = cfg.out_dir.join(".arena_summary.json.tmp");
    let summary_path = cfg.out_dir.join("arena_summary.json");
    let summary_json = serde_json::to_string_pretty(&summary)
        .map_err(|e| format!("failed to serialize arena_summary.json: {e}"))?;
    fs::write(&summary_tmp, summary_json)
        .map_err(|e| format!("failed to write {}: {e}", summary_tmp.display()))?;
    fs::rename(&summary_tmp, &summary_path)
        .map_err(|e| format!("failed to rename arena_summary.json: {e}"))?;

    let h2h_str = if summary.swap_sides == Some(true) {
        format!(
            " | H2H={}/{} ({:.1}%) [2-0:{}, 1-1:{}, 0-2:{}]",
            summary.h2h_cand_wins.unwrap_or(0),
            summary.h2h_total_games.unwrap_or(0),
            summary.h2h_cand_win_rate.unwrap_or(0.0) * 100.0,
            summary.sweeps_2_0.unwrap_or(0),
            summary.splits_1_1.unwrap_or(0),
            summary.sweeps_0_2.unwrap_or(0),
        )
    } else {
        String::new()
    };
    println!(
        "[arena] complete={}/{} (matched_opening_hands={}, matched_kept_hands={}, natural_legs={}/{}) | \
         cand={}/{} ({:.1}%) vs base={}/{} ({:.1}%) | diff={:+.1}pp | boot95=[{:+.1}, {:+.1}]pp | p={:.4}{h2h_str}",
        summary.complete_pairs,
        summary.planned_pairs,
        summary.matched_opening_hands,
        summary.matched_kept_hands,
        summary.natural_legs,
        summary.total_legs,
        summary.cand_wins,
        summary.complete_pairs,
        summary.cand_win_rate * 100.0,
        summary.base_wins,
        summary.complete_pairs,
        summary.base_win_rate * 100.0,
        summary.win_rate_diff * 100.0,
        summary.paired_bootstrap_95[0] * 100.0,
        summary.paired_bootstrap_95[1] * 100.0,
        summary.mcnemar_p,
    );

    Ok(summary)
}

/// Aggregate paired Arena records into exact Wilson CIs, deck-stratified bootstrap CI,
/// McNemar p-value, and per-deck breakdown.
pub fn summarize_pair_records(
    pair_records: &[PairRecord],
    candidate: &str,
    baseline: &str,
    natural_legs: usize,
    total_legs: usize,
    elapsed_sec: f64,
) -> ArenaSummary {
    let mut sorted_pairs = pair_records.to_vec();
    sorted_pairs.sort_by_key(|r| r.pair_idx);

    let is_swap = sorted_pairs.iter().any(|r| r.swap_sides == Some(true));
    let mut pairs_by_deck: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut planned_by_deck: BTreeMap<String, usize> = BTreeMap::new();
    let mut cand_by_deck: BTreeMap<String, usize> = BTreeMap::new();
    let mut base_by_deck: BTreeMap<String, usize> = BTreeMap::new();
    let mut h2h_cand_by_deck: BTreeMap<String, usize> = BTreeMap::new();
    let mut h2h_tot_by_deck: BTreeMap<String, usize> = BTreeMap::new();

    let mut matched_openings = 0usize;
    let mut matched_kept_hands = 0usize;
    let mut complete_pairs = 0usize;
    let mut cand_wins = 0usize;
    let mut base_wins = 0usize;
    let mut cand_only = 0usize;
    let mut base_only = 0usize;
    let mut h2h_cand_wins = 0usize;
    let mut h2h_base_wins = 0usize;

    for pr in &sorted_pairs {
        *planned_by_deck.entry(pr.deck.clone()).or_insert(0) += 1;
        pairs_by_deck.entry(pr.deck.clone()).or_default();
        if pr.same_openings_and_first {
            matched_openings += 1;
        }
        if pr.same_kept_hands {
            matched_kept_hands += 1;
        }
        if let (Some(cw), Some(bw)) = (pr.cand_win, pr.base_win) {
            if pr.same_openings_and_first {
                complete_pairs += 1;
                cand_wins += cw as usize;
                base_wins += bw as usize;
                *cand_by_deck.entry(pr.deck.clone()).or_insert(0) += cw as usize;
                *base_by_deck.entry(pr.deck.clone()).or_insert(0) += bw as usize;
                if cw == 1 && bw == 0 {
                    cand_only += 1;
                } else if bw == 1 && cw == 0 {
                    base_only += 1;
                }
                pairs_by_deck
                    .entry(pr.deck.clone())
                    .or_default()
                    .push((cw - bw) as f64);

                if is_swap {
                    let c_add = (cw as usize) + pr.cand_win_swap.unwrap_or(1 - bw) as usize;
                    let b_add = (bw as usize) + pr.base_win_swap.unwrap_or(1 - cw) as usize;
                    h2h_cand_wins += c_add;
                    h2h_base_wins += b_add;
                    *h2h_cand_by_deck.entry(pr.deck.clone()).or_insert(0) += c_add;
                    *h2h_tot_by_deck.entry(pr.deck.clone()).or_insert(0) += 2;
                }
            }
        }
    }

    let diff = if complete_pairs > 0 {
        (cand_wins as f64 - base_wins as f64) / complete_pairs as f64
    } else {
        0.0
    };
    let (boot_lo, boot_hi) = paired_bootstrap_ci(&pairs_by_deck, 10_000, 20261203);
    let p_val = exact_mcnemar_p(cand_only, base_only);
    let (cw_lo, cw_hi) = wilson_ci(cand_wins, complete_pairs);
    let (bw_lo, bw_hi) = wilson_ci(base_wins, complete_pairs);

    let mut per_deck: BTreeMap<String, DeckArenaStats> = BTreeMap::new();
    for (deck, planned) in &planned_by_deck {
        let comp = pairs_by_deck.get(deck).map_or(0, Vec::len);
        let cw = *cand_by_deck.get(deck).unwrap_or(&0);
        let bw = *base_by_deck.get(deck).unwrap_or(&0);
        let cwr = if comp > 0 {
            cw as f64 / comp as f64
        } else {
            0.0
        };
        let bwr = if comp > 0 {
            bw as f64 / comp as f64
        } else {
            0.0
        };
        per_deck.insert(
            deck.clone(),
            DeckArenaStats {
                planned_pairs: *planned,
                complete_pairs: comp,
                cand_wins: cw,
                base_wins: bw,
                cand_win_rate: round4(cwr),
                base_win_rate: round4(bwr),
                win_rate_diff: round4(cwr - bwr),
                h2h_cand_wins: if is_swap {
                    Some(*h2h_cand_by_deck.get(deck).unwrap_or(&0))
                } else {
                    None
                },
                h2h_total_games: if is_swap {
                    Some(*h2h_tot_by_deck.get(deck).unwrap_or(&0))
                } else {
                    None
                },
            },
        );
    }

    let (
        swap_flag,
        h2h_total_games,
        h2h_cw_opt,
        h2h_bw_opt,
        h2h_cwr_opt,
        h2h_bwr_opt,
        h2h_wilson_opt,
        sweeps_2_0,
        splits_1_1,
        sweeps_0_2,
    ) = if is_swap {
        let h2h_tot = 2 * complete_pairs;
        let (h_lo, h_hi) = wilson_ci(h2h_cand_wins, h2h_tot);
        (
            Some(true),
            Some(h2h_tot),
            Some(h2h_cand_wins),
            Some(h2h_base_wins),
            Some(if h2h_tot > 0 {
                round4(h2h_cand_wins as f64 / h2h_tot as f64)
            } else {
                0.0
            }),
            Some(if h2h_tot > 0 {
                round4(h2h_base_wins as f64 / h2h_tot as f64)
            } else {
                0.0
            }),
            Some([round4(h_lo), round4(h_hi)]),
            Some(cand_only),
            Some(complete_pairs.saturating_sub(cand_only + base_only)),
            Some(base_only),
        )
    } else {
        (None, None, None, None, None, None, None, None, None, None)
    };

    ArenaSummary {
        candidate: candidate.to_string(),
        baseline: baseline.to_string(),
        planned_pairs: sorted_pairs.len(),
        matched_openings,
        matched_opening_hands: matched_openings,
        matched_kept_hands,
        complete_pairs,
        natural_legs,
        total_legs,
        cand_wins,
        base_wins,
        cand_win_rate: if complete_pairs > 0 {
            round4(cand_wins as f64 / complete_pairs as f64)
        } else {
            0.0
        },
        base_win_rate: if complete_pairs > 0 {
            round4(base_wins as f64 / complete_pairs as f64)
        } else {
            0.0
        },
        cand_wilson_95: [round4(cw_lo), round4(cw_hi)],
        base_wilson_95: [round4(bw_lo), round4(bw_hi)],
        win_rate_diff: round4(diff),
        cand_only_wins: cand_only,
        base_only_wins: base_only,
        paired_bootstrap_95: [round4(boot_lo), round4(boot_hi)],
        mcnemar_p: round4(p_val),
        elapsed_sec: round2(elapsed_sec),
        per_deck,
        swap_sides: swap_flag,
        h2h_total_games,
        h2h_cand_wins: h2h_cw_opt,
        h2h_base_wins: h2h_bw_opt,
        h2h_cand_win_rate: h2h_cwr_opt,
        h2h_base_win_rate: h2h_bwr_opt,
        h2h_cand_wilson_95: h2h_wilson_opt,
        sweeps_2_0,
        splits_1_1,
        sweeps_0_2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_mcnemar_matches_binomial_truth() {
        assert!((exact_mcnemar_p(0, 0) - 1.0).abs() < 1e-12);
        // 5-0 => 2 * 0.5^5 = 0.0625
        assert!((exact_mcnemar_p(5, 0) - 0.0625).abs() < 1e-12);
        // 10-2 => 2 * (1 + 12 + 66) / 4096 = 158 / 4096
        let expected = 158.0 / 4096.0;
        assert!((exact_mcnemar_p(10, 2) - expected).abs() < 1e-12);
        // Large N does not overflow/NaN
        let p_large = exact_mcnemar_p(130, 70);
        assert!(p_large.is_finite() && p_large > 0.0 && p_large < 1e-4);
    }

    #[test]
    fn wilson_and_bootstrap_bounds_are_valid() {
        let (lo, hi) = wilson_ci(30, 50);
        assert!(lo > 0.45 && lo < 0.60 && hi > 0.60 && hi < 0.74);

        let mut by_deck = BTreeMap::new();
        by_deck.insert("DeckA".to_string(), vec![1.0, 1.0, 0.0, 1.0]);
        by_deck.insert("DeckB".to_string(), vec![0.0, 1.0, 1.0, 0.0]);
        let (blo, bhi) = paired_bootstrap_ci(&by_deck, 2000, 42);
        assert!(blo >= 0.0 && bhi <= 1.0 && blo <= bhi);
    }
}
