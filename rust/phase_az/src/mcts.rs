//! V10 Deep O(1)-Fork Open-Loop Information-Set Gumbel PUCT MCTS.
//!
//! Exploits `phase-engine`'s `im`-backed structural-sharing `GameState::clone()` (`O(1)`)
//! together with Danihelka et al. (2022) Gumbel Sequential Halving + Completed Q-Values at root,
//! Single-Observer Information-Set determinization (`phase_ai::determinize::determinize_opponents`)
//! so opponent hidden hands/libraries are NEVER leaked, and multi-player MaxN PUCT expansion
//! across combat and opponent turns.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use engine::ai_support::CandidateAction;
use engine::game::engine::apply_interaction_for_simulation;
use engine::game::turn_control;
use engine::types::actions::GameAction;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::phase::Phase;
use engine::types::player::PlayerId;
use phase_ai::contest::settle_headless_contest;
use phase_ai::determinize::determinize_opponents;
use phase_ai::eval::{evaluate_state, EvalWeightSet};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::combat_candidates::enhanced_candidate_actions;
use crate::features::{
    compute_opponent_hand_belief_features, encode_actions, encode_state_with_history,
    OracleTextTable, PublicHistoryTracker,
};
use crate::onnx_eval::softmax_with_temp;
use crate::selfplay::GreedyLoopGuard;
use crate::types::{
    EncodedActions, EncodedState, EvalOutput, PolicyEvaluator, BELIEF_DIM, DECK_DIM, HAND_SEM_DIM,
    OPP_SLOTS,
};

/// Configuration for V10 Deep O(1)-Fork Gumbel PUCT MCTS.
#[derive(Debug, Clone)]
pub struct MctsConfig {
    /// Total simulations at root (e.g. 64..256).
    pub num_sims: usize,
    /// Maximum strategic decision plies per simulation (forced single-choice & micro sub-prompts do not consume depth).
    pub max_depth: usize,
    /// Maximum number of top actions `m` considered by Gumbel Sequential Halving at root.
    pub max_considered_actions: usize,
    /// PUCT exploration constant for interior tree nodes.
    pub c_puct: f32,
    /// Gumbel Q-value monotone transform `c_visit` parameter (Danihelka et al. 2022).
    pub c_visit: f32,
    /// Gumbel Q-value monotone transform `c_scale` parameter.
    pub c_scale: f32,
    /// Danihelka et al. (2022) Min-Max Q normalization inside `sigma(q)` so MCTS can overturn bad priors.
    pub gumbel_min_max_norm: bool,
    /// Minimum Q-range denominator for Min-Max normalized `sigma(q)` to avoid amplifying tiny Q noise.
    pub gumbel_sigma_min_span: f32,
    /// First-Play Urgency (FPU) reduction below parent value for unvisited interior edges.
    pub fpu_reduction: f32,
    /// Blend weight on neural value vs `phase-ai` heuristic eval (`1.0` = pure NN).
    pub nn_value_weight: f32,
    /// Hard wall-clock budget per root decision in milliseconds (`0` = no wall-clock limit).
    pub time_budget_ms: u64,
    /// Resample opponent hidden zones every `K` simulations (`0` = disabled; default `4`).
    pub determinize_every: usize,
    /// When true, disables Gumbel noise and selects deterministically (for Arena evaluation).
    pub eval_mode: bool,
    /// V12: Weight opponent determinizations using root neural `opp_belief_probs` / `opp_hand_sem`.
    pub belief_determinize: bool,
    /// V12: Number of candidate public-only determinized worlds scored per refresh (`<= 1` = fallback).
    pub belief_det_candidates: usize,
    /// V12: Softmax temperature over candidate belief log-likelihood scores (`<= 1e-6` = argmax).
    pub belief_det_temp: f32,
    /// V12: Stochastic Horizon Annealing (SHA) simulation jitter in `[0.0, 0.5]` (training selfplay ONLY;
    /// NEVER applied when `eval_mode == true`).
    pub sha_jitter: f32,
    /// V12: Intra-tree Virtual-Loss batched leaf evaluation size (`1` = exact sequential parity).
    pub leaf_batch: usize,
    /// V13: Number of top public-only belief-weighted worlds averaged at root (`1` = exact V12
    /// single-world-per-round parity; `> 1`, e.g. `3`, cycles top-W belief-weighted worlds and
    /// accumulates posterior-weighted Q(a) = weighted_val_sum / weight_sum).
    pub belief_worlds: usize,
    /// V13: Positive counterfactual regret-matching blend weight at root in `[0.0, 0.5]`
    /// (`0.0` = pure Gumbel improved policy; e.g. `0.25` blends 25% positive regret distribution).
    pub root_regret_mix: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            num_sims: 128,
            max_depth: 12,
            max_considered_actions: 10,
            c_puct: 1.5,
            c_visit: 24.0,
            c_scale: 0.25,
            gumbel_min_max_norm: true,
            gumbel_sigma_min_span: 0.18,
            fpu_reduction: 0.25,
            nn_value_weight: 0.85,
            time_budget_ms: 1500,
            determinize_every: 4,
            eval_mode: false,
            belief_determinize: false,
            belief_det_candidates: 4,
            belief_det_temp: 0.5,
            sha_jitter: 0.0,
            leaf_batch: 1,
            belief_worlds: 1,
            root_regret_mix: 0.0,
        }
    }
}

/// Output of a single root MCTS decision.
#[derive(Debug, Clone)]
pub struct MctsResult {
    pub chosen: usize,
    pub mcts_pi: Vec<f32>,
    pub mcts_q: f32,
    pub root_value: f32,
    pub sims_done: usize,
    pub behavior_logp: f32,
    pub prior_pi: Vec<f32>,
    pub seat_win_probs: [f32; 4],
    pub action_q_values: Vec<f32>,
}

/// Decide whether a decision surface merits running deep MCTS in Hybrid / Arena mode.
pub fn should_search_surface(surface: &str, num_candidates: usize) -> bool {
    if num_candidates < 2 {
        return false;
    }
    matches!(
        surface,
        "priority"
            | "attack"
            | "block"
            | "target"
            | "mode"
            | "choice"
            | "mulligan"
            | "scry"
            | "surveil"
            | "confirm"
            | "tax"
            | "order"
    )
}

/// State-aware surface gate for deep MCTS.
///
/// Searches all non-trivial tactical decision surfaces (including `surveil`, `scry`, `confirm`,
/// `order`, and tactical cost/tax choices such as `PayCost`, `UnlessPayment`, `CombatTaxPayment`,
/// `Ward*`), while skipping pure manual mana-source tapping prompts (`ManaPayment`,
/// `ManaSourceSelection`, `PayManaAbilityMana`, `ManaAbilityManaPayment`, `DefilerPayment`,
/// `AssistPayment`).
pub fn should_search_surface_for_state(
    surface: &str,
    waiting_for: &WaitingFor,
    num_candidates: usize,
) -> bool {
    if num_candidates < 2 {
        return false;
    }
    match surface {
        "priority"
        | "attack"
        | "block"
        | "target"
        | "mode"
        | "choice"
        | "mulligan"
        | "surveil"
        | "scry"
        | "confirm"
        | "order" => true,
        "tax" => matches!(
            waiting_for,
            WaitingFor::PayCost { .. }
                | WaitingFor::UnlessPayment { .. }
                | WaitingFor::UnlessPaymentChooseCost { .. }
                | WaitingFor::CombatTaxPayment { .. }
                | WaitingFor::WardDiscardChoice { .. }
                | WaitingFor::WardSacrificeChoice { .. }
                | WaitingFor::UnlessBlightChoice { .. }
                | WaitingFor::UnlessBounceChoice { .. }
        ),
        _ => false,
    }
}

/// Whether `waiting_for` represents a major strategic decision ply that consumes `max_depth`.
///
/// Intra-spell micro sub-prompts (`TargetSelection`, `PayCost`, `DiscardChoice`, `SurveilChoice`,
/// `ScryChoice`, `OptionalEffectChoice`, `ModeChoice`, etc.) do not consume `tactical_plies`
/// (still bounded by `MAX_TOTAL_SIM_STEPS = 128`) so multi-spell turns + combat fit cleanly inside
/// `max_depth = 12`.
#[inline]
fn is_major_tactical_surface(waiting_for: &WaitingFor) -> bool {
    matches!(
        waiting_for,
        WaitingFor::Priority { .. }
            | WaitingFor::DeclareAttackers { .. }
            | WaitingFor::DeclareBlockers { .. }
    )
}

#[derive(Debug, Clone)]
struct TreeEdge {
    action: GameAction,
    prior: f32,
    visits: u32,
    /// Number of times this edge was legal when its parent node was visited (SO-ISMCTS).
    avail_visits: u32,
    /// V12: In-flight Virtual Loss counter for intra-tree batched leaf collection (`0` when idle).
    virtual_loss: u32,
    /// V13: Cumulative posterior simulation weight sum (`== visits as f32` when unweighted).
    weight_sum: f32,
    /// Cumulative (posterior-weighted) value sum per absolute seat `0..4`, each term in `[-1, 1]`.
    value_sum: [f32; 4],
    child: Option<usize>,
}

#[derive(Debug, Clone)]
struct TreeNode {
    expanded: bool,
    value_eval: [f32; 4],
    edges: Vec<TreeEdge>,
}

impl TreeNode {
    fn new_unexpanded() -> Self {
        Self {
            expanded: false,
            value_eval: [0.0; 4],
            edges: Vec::new(),
        }
    }
}

/// Monotone Q-value transform `sigma(q) = (c_visit + max_n) * c_scale * ((q + 1) / 2)`
/// mapping `q in [-1, 1]` to a logit bonus compatible with Gumbel AlphaZero.
#[inline]
fn sigma_q(q: f32, max_n: u32, c_visit: f32, c_scale: f32) -> f32 {
    let q01 = 0.5 * (q.clamp(-1.0, 1.0) + 1.0);
    (c_visit + max_n as f32) * c_scale * q01
}

/// Danihelka et al. (2022) Min-Max normalized `sigma(q)` transform.
///
/// When `min_max_norm == true`, rescales `q` into `[0, 1]` over `[q_min, q_max]` with floor
/// denominator `min_span`:
/// `span = (q_max - q_min).max(min_span)`, `q01 = ((q - q_min) / span).clamp(0.0, 1.0)`.
/// When `min_max_norm == false`, falls back to legacy [`sigma_q`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sigma_q_normalized(
    q: f32,
    q_min: f32,
    q_max: f32,
    max_n: u32,
    c_visit: f32,
    c_scale: f32,
    min_max_norm: bool,
    min_span: f32,
) -> f32 {
    if !min_max_norm {
        return sigma_q(q, max_n, c_visit, c_scale);
    }
    let safe_min_span = if min_span.is_finite() {
        min_span.max(1e-6)
    } else {
        0.18
    };
    let span = (q_max - q_min).max(safe_min_span);
    let q01 = ((q - q_min) / span).clamp(0.0, 1.0);
    (c_visit + max_n as f32) * c_scale * q01
}

/// Compute Danihelka et al. (2022) mixed root value `v_mix` and `(q_min, q_max)` over all visited
/// root edges (including `v_mix` whenever any root action remains unvisited).
#[inline]
fn root_edge_q(edge: &TreeEdge, perspective_seat: usize, fallback: f32) -> f32 {
    if edge.visits > 0 {
        let denom = if edge.weight_sum > 0.0 && edge.weight_sum.is_finite() {
            edge.weight_sum
        } else {
            edge.visits as f32
        };
        (edge.value_sum[perspective_seat] / denom).clamp(-1.0, 1.0)
    } else {
        fallback
    }
}

fn compute_root_q_bounds(
    edges: &[TreeEdge],
    prior_pi: &[f32],
    perspective_seat: usize,
    root_value: f32,
) -> (f32, f32, f32) {
    let mut sum_n = 0.0f32;
    let mut sum_pi_visited = 0.0f32;
    let mut weighted_q = 0.0f32;
    let mut raw_q_sum = 0.0f32;
    let mut q_min = f32::INFINITY;
    let mut q_max = f32::NEG_INFINITY;
    let mut has_unvisited = false;

    for (idx, edge) in edges.iter().enumerate() {
        if edge.visits > 0 {
            let n_f = edge.visits as f32;
            let q_f = root_edge_q(edge, perspective_seat, root_value);
            sum_n += n_f;
            raw_q_sum += q_f * n_f;
            let p = prior_pi.get(idx).copied().unwrap_or(0.0).max(0.0);
            sum_pi_visited += p;
            weighted_q += p * q_f;
            q_min = q_min.min(q_f);
            q_max = q_max.max(q_f);
        } else {
            has_unvisited = true;
        }
    }

    let v_mix = if sum_n > 0.0 && sum_pi_visited > 1e-6 {
        (root_value + (sum_n / sum_pi_visited) * weighted_q) / (1.0 + sum_n)
    } else if sum_n > 0.0 {
        (root_value + raw_q_sum) / (1.0 + sum_n)
    } else {
        root_value
    }
    .clamp(-1.0, 1.0);

    if has_unvisited || !q_min.is_finite() || !q_max.is_finite() {
        q_min = q_min.min(v_mix);
        q_max = q_max.max(v_mix);
    }

    (v_mix, q_min, q_max)
}

#[inline]
fn sample_gumbel(rng: &mut impl Rng) -> f32 {
    let u = rng.random::<f32>().clamp(1e-7, 1.0 - 1e-7);
    -(-u.ln()).ln()
}

/// V12 Stochastic Horizon Annealing (NeurIPS 2025 SHA): uniformly jitter full-search simulation
/// budget within `[max(8, round((1 - jitter) * base_sims)), round((1 + jitter) * base_sims)]`.
///
/// HARD RULE: NEVER activates in `eval_mode`, when `base_sims == 0`, or when `sha_jitter <= 0.0`
/// (consumes zero RNG draws when inactive so `sha_jitter == 0.0` preserves exact parity).
#[inline]
pub fn compute_sha_num_sims(
    base_sims: usize,
    sha_jitter: f32,
    eval_mode: bool,
    rng: &mut impl Rng,
) -> usize {
    if eval_mode || base_sims == 0 {
        return base_sims;
    }
    let j = if sha_jitter.is_finite() {
        sha_jitter.clamp(0.0, 0.5)
    } else {
        0.0
    };
    if j <= 0.0 {
        return base_sims;
    }
    let base = base_sims as f64;
    let lo = ((1.0 - j as f64) * base).round().max(8.0) as usize;
    let hi = ((1.0 + j as f64) * base).round().max(lo as f64) as usize;
    if lo >= hi {
        lo
    } else {
        rng.random_range(lo..=hi)
    }
}

/// V12 Belief-Weighted Determinization scorer.
///
/// Computes mean negative binary cross-entropy (log-likelihood) of a **public-only determinized**
/// candidate world's 10d tactical opponent hand belief features against the root neural belief
/// probabilities `pred_belief` (`[OPP_SLOTS][BELIEF_DIM]`), plus `0.5 * cosine_similarity` against
/// `pred_hand_sem` when both `oracle` and `pred_hand_sem` are available.
///
/// HARD RULE (ZERO HIDDEN-INFO LEAKAGE):
/// `cand_world` MUST be a public-only determinized clone produced by `determinize_opponents`,
/// NEVER the authoritative `root_state`!
pub fn score_determinized_world(
    cand_world: &GameState,
    perspective: PlayerId,
    oracle: Option<&OracleTextTable>,
    pred_belief: &[[f32; BELIEF_DIM]; OPP_SLOTS],
    pred_hand_sem: Option<&[[f32; HAND_SEM_DIM]; OPP_SLOTS]>,
) -> f32 {
    let (cand_belief, cand_sem, slot_has_cards) =
        compute_opponent_hand_belief_features(cand_world, perspective, oracle);

    let mut total_score = 0.0f32;
    let mut active_slots = 0usize;

    for slot in 0..OPP_SLOTS {
        if !slot_has_cards[slot] {
            continue;
        }
        let mut bce_ll = 0.0f32;
        for k in 0..BELIEF_DIM {
            let p = pred_belief[slot][k].clamp(1e-4, 1.0 - 1e-4);
            let y = cand_belief[slot][k].clamp(0.0, 1.0);
            bce_ll += y * p.ln() + (1.0 - y) * (1.0 - p).ln();
        }
        let mut slot_score = bce_ll / (BELIEF_DIM as f32);

        if oracle.is_some() {
            if let Some(pred_sem_all) = pred_hand_sem {
                let c_sem = &cand_sem[slot];
                let p_sem = &pred_sem_all[slot];
                let mut dot = 0.0f32;
                let mut norm_c_sq = 0.0f32;
                let mut norm_p_sq = 0.0f32;
                for d in 0..HAND_SEM_DIM {
                    let cv = c_sem[d];
                    let pv = p_sem[d];
                    dot += cv * pv;
                    norm_c_sq += cv * cv;
                    norm_p_sq += pv * pv;
                }
                if norm_c_sq > 1e-12 && norm_p_sq > 1e-12 {
                    let cos_sim = (dot / (norm_c_sq.sqrt() * norm_p_sq.sqrt())).clamp(-1.0, 1.0);
                    slot_score += 0.5 * cos_sim;
                }
            }
        }

        total_score += slot_score;
        active_slots += 1;
    }

    if active_slots > 0 {
        total_score / (active_slots as f32)
    } else {
        0.0
    }
}

/// Sample an opponent determinization weighted by root neural belief predictions when enabled.
///
/// Strictly public-only: generates `K = config.belief_det_candidates` candidate worlds via
/// `phase_ai::determinize::determinize_opponents(root_state, perspective, rng)`, scores each
/// candidate world against `pred_belief` (and optionally `pred_hand_sem`), and selects via
/// `softmax(scores / belief_det_temp)` (or deterministic argmax when `belief_det_temp <= 1e-6`).
///
/// Falls back to a single `determinize_opponents` call (exact V11 parity) when disabled,
/// `belief_det_candidates <= 1`, or `pred_belief` is `None`.
#[allow(clippy::too_many_arguments)]
pub fn determinize_opponents_belief_weighted(
    root_state: &GameState,
    perspective: PlayerId,
    oracle: Option<&OracleTextTable>,
    pred_belief: Option<&[[f32; BELIEF_DIM]; OPP_SLOTS]>,
    pred_hand_sem: Option<&[[f32; HAND_SEM_DIM]; OPP_SLOTS]>,
    config: &MctsConfig,
    rng: &mut ChaCha20Rng,
) -> GameState {
    if !config.belief_determinize || config.belief_det_candidates <= 1 {
        return determinize_opponents(root_state, perspective, rng);
    }
    let Some(pb) = pred_belief else {
        return determinize_opponents(root_state, perspective, rng);
    };

    let k = config.belief_det_candidates;
    let mut candidates = Vec::with_capacity(k);
    let mut scores = Vec::with_capacity(k);
    for _ in 0..k {
        let world = determinize_opponents(root_state, perspective, rng);
        let sc = score_determinized_world(&world, perspective, oracle, pb, pred_hand_sem);
        candidates.push(world);
        scores.push(sc);
    }

    let temp = if config.belief_det_temp.is_finite() {
        config.belief_det_temp.max(0.0)
    } else {
        0.5
    };

    let chosen_idx = if temp <= 1e-6 {
        let mut best_idx = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for (i, &sc) in scores.iter().enumerate() {
            if sc.is_finite() && sc > best_sc {
                best_sc = sc;
                best_idx = i;
            }
        }
        best_idx
    } else {
        let probs = softmax_with_temp(&scores, temp);
        let u = rng.random::<f32>();
        let mut acc = 0.0f32;
        let mut idx = probs.len().saturating_sub(1);
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if u <= acc {
                idx = i;
                break;
            }
        }
        idx
    };

    candidates.swap_remove(chosen_idx)
}

/// V13 Multi-World Belief-Weighted Determinization sampler.
///
/// Generates `K = max(config.belief_det_candidates, W)` strictly public-only candidate worlds via
/// `phase_ai::determinize::determinize_opponents(root_state, perspective, rng)`, scores each
/// candidate world against root neural `pred_belief` (and optional `pred_hand_sem`) via
/// [`score_determinized_world`], selects the top `W = config.belief_worlds.max(1)` worlds, and
/// returns `(world, posterior_weight)` pairs sorted by descending weight with `sum(weights) == 1.0`.
///
/// HARD RULE (ZERO HIDDEN-INFO LEAKAGE):
/// Never inspects opponent hidden hands in `root_state`; every candidate world is produced purely
/// from public information via `determinize_opponents` and scored solely against public-state neural
/// belief outputs.
#[allow(clippy::too_many_arguments)]
pub fn sample_belief_weighted_worlds(
    root_state: &GameState,
    perspective: PlayerId,
    oracle: Option<&OracleTextTable>,
    pred_belief: Option<&[[f32; BELIEF_DIM]; OPP_SLOTS]>,
    pred_hand_sem: Option<&[[f32; HAND_SEM_DIM]; OPP_SLOTS]>,
    config: &MctsConfig,
    rng: &mut ChaCha20Rng,
) -> Vec<(GameState, f32)> {
    let w = config.belief_worlds.max(1);
    if w <= 1 || !config.belief_determinize {
        return vec![(
            determinize_opponents_belief_weighted(
                root_state,
                perspective,
                oracle,
                pred_belief,
                pred_hand_sem,
                config,
                rng,
            ),
            1.0,
        )];
    }
    let Some(pb) = pred_belief else {
        return vec![(determinize_opponents(root_state, perspective, rng), 1.0)];
    };

    let k = config.belief_det_candidates.max(w);
    let mut scored_worlds: Vec<(usize, f32, GameState)> = Vec::with_capacity(k);
    for idx in 0..k {
        let world = determinize_opponents(root_state, perspective, rng);
        let sc = score_determinized_world(&world, perspective, oracle, pb, pred_hand_sem);
        let clean_sc = if sc.is_finite() { sc } else { f32::NEG_INFINITY };
        scored_worlds.push((idx, clean_sc, world));
    }

    scored_worlds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored_worlds.truncate(w);

    let top_scores: Vec<f32> = scored_worlds.iter().map(|(_, sc, _)| *sc).collect();
    let temp = if config.belief_det_temp.is_finite() {
        config.belief_det_temp.max(0.0)
    } else {
        0.5
    };
    let raw_weights = softmax_with_temp(&top_scores, temp);
    let mut weights: Vec<f32> = raw_weights
        .into_iter()
        .map(|wt| if wt.is_finite() { wt.max(1e-4) } else { 1e-4 })
        .collect();
    let sum_w: f32 = weights.iter().copied().sum();
    if sum_w > 0.0 && sum_w.is_finite() {
        let inv = 1.0 / sum_w;
        for wt in &mut weights {
            *wt *= inv;
        }
    } else {
        let unif = 1.0 / (scored_worlds.len().max(1) as f32);
        for wt in &mut weights {
            *wt = unif;
        }
    }

    scored_worlds
        .into_iter()
        .zip(weights)
        .map(|((_, _, world), wt)| (world, wt))
        .collect()
}

/// V13 Root Positive Counterfactual Regret-Matching policy blender.
///
/// Computes baseline value `V_pi = sum_b gumbel_pi[b] * Q(b)` over unbanned actions and positive
/// counterfactual regrets `r_a = max(0, Q(a) - V_pi)` over visited unbanned root actions.
/// When `sum(r_a) > 1e-6` and `mix = root_regret_mix.clamp(0.0, 0.5) > 0.0`, returns
/// `mcts_pi = (1 - mix) * gumbel_pi + mix * (r / sum(r))` renormalized over unbanned actions.
pub fn blend_root_regret_policy(
    gumbel_pi: &[f32],
    action_q_values: &[f32],
    visits: &[u32],
    banned: Option<&[bool]>,
    root_regret_mix: f32,
) -> Vec<f32> {
    let n = gumbel_pi.len();
    if n == 0 {
        return Vec::new();
    }
    let mix = if root_regret_mix.is_finite() {
        root_regret_mix.clamp(0.0, 0.5)
    } else {
        0.0
    };
    if mix <= 0.0 {
        return gumbel_pi.to_vec();
    }

    let mut v_pi = 0.0f32;
    for b in 0..n {
        if banned.is_some_and(|bm| bm.get(b).copied().unwrap_or(false)) {
            continue;
        }
        let p = gumbel_pi[b];
        let q = action_q_values.get(b).copied().unwrap_or(0.0);
        if p.is_finite() && p > 0.0 && q.is_finite() {
            v_pi += p * q;
        }
    }

    let mut regrets = vec![0.0f32; n];
    let mut regret_sum = 0.0f32;
    for a in 0..n {
        if banned.is_some_and(|bm| bm.get(a).copied().unwrap_or(false)) {
            continue;
        }
        if visits.get(a).copied().unwrap_or(0) == 0 {
            continue;
        }
        let q = action_q_values.get(a).copied().unwrap_or(v_pi);
        if q.is_finite() {
            let r = (q - v_pi).max(0.0);
            regrets[a] = r;
            regret_sum += r;
        }
    }

    if regret_sum <= 1e-6 || !regret_sum.is_finite() {
        return gumbel_pi.to_vec();
    }

    let inv_r = 1.0 / regret_sum;
    let mut blended = vec![0.0f32; n];
    let mut total = 0.0f32;
    for a in 0..n {
        if banned.is_some_and(|bm| bm.get(a).copied().unwrap_or(false)) {
            continue;
        }
        let gp = if gumbel_pi[a].is_finite() && gumbel_pi[a] > 0.0 {
            gumbel_pi[a]
        } else {
            0.0
        };
        let rp = regrets[a] * inv_r;
        let val = (1.0 - mix) * gp + mix * rp;
        blended[a] = val;
        total += val;
    }

    if total > 0.0 && total.is_finite() {
        let inv_t = 1.0 / total;
        for v in &mut blended {
            *v *= inv_t;
        }
        blended
    } else {
        gumbel_pi.to_vec()
    }
}

/// Resolve the next pending `(semantic_owner, authorized_actor)` in a simulated `GameState`.
#[inline]
pub fn next_decision_binding(state: &GameState) -> Option<(PlayerId, PlayerId)> {
    let bindings = turn_control::pending_decision_bindings(state);
    if let Some(first) = bindings.first() {
        return Some((first.semantic_owner, first.authorized_actor));
    }
    turn_control::decision_owners(state).first().map(|&owner| {
        let b = turn_control::DecisionBinding::for_owner(state, owner);
        (b.semantic_owner, b.authorized_actor)
    })
}

/// Terminal outcome vector `[f32; 4]` in `[-1, 1]` if the game has ended.
#[inline]
fn terminal_value_vector(state: &GameState) -> Option<[f32; 4]> {
    if let WaitingFor::GameOver { winner } = &state.waiting_for {
        let mut v = [0.0f32; 4];
        let n = state.players.len().min(4);
        match winner {
            Some(w) => {
                let w_idx = w.0 as usize;
                for s in 0..n {
                    v[s] = if s == w_idx { 1.0 } else { -1.0 };
                }
            }
            None => {
                // Draw -> 0.0 for all seats
            }
        }
        return Some(v);
    }
    None
}

/// Convert `EvalOutput` (relative to `actor_seat`) + optional `phase-ai` heuristic eval
/// into an absolute per-seat value vector `[f32; 4]` in `[-1, 1]`.
fn leaf_value_vector(
    state: &GameState,
    actor_seat: usize,
    eval_out: &EvalOutput,
    nn_value_weight: f32,
    heur_weights: &EvalWeightSet,
) -> [f32; 4] {
    let n = state.players.len().min(4);
    let mut nn_v = [0.0f32; 4];
    let actor_val = if eval_out.value.is_finite() {
        eval_out.value.clamp(-1.0, 1.0)
    } else {
        0.0
    };

    if n == 2 {
        let other = 1 - actor_seat.min(1);
        nn_v[actor_seat.min(1)] = actor_val;
        nn_v[other] = -actor_val;
    } else {
        for s in 0..n {
            if state.players[s].is_eliminated {
                nn_v[s] = -1.0;
            } else {
                let rel = (s + n - actor_seat) % n;
                if rel == 0 {
                    nn_v[s] = actor_val;
                } else {
                    let p = eval_out
                        .seat_win_probs
                        .get(rel)
                        .copied()
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                    nn_v[s] = (2.0 * p - 1.0).clamp(-1.0, 1.0);
                }
            }
        }
    }

    let nn_w = nn_value_weight.clamp(0.0, 1.0);
    if nn_w >= 1.0 - 1e-6 {
        return nn_v;
    }

    let heur_v = zero_sum_heuristic_values(state, heur_weights);
    let mut blended = [0.0f32; 4];
    for s in 0..n {
        if state.players[s].is_eliminated {
            blended[s] = -1.0;
        } else {
            blended[s] = (nn_w * nn_v[s] + (1.0 - nn_w) * heur_v[s]).clamp(-1.0, 1.0);
        }
    }
    blended
}

/// Zero-sum-centered heuristic evaluation in `[-1, 1]` across all seats.
///
/// `phase_ai::eval::evaluate_state` adds non-zero-sum per-player offsets (such as
/// `mana_development_offset = +7.5 * min(own_sources, 12)` up to `+90.0`). Subtracting the
/// alive-seat mean (equivalently `0.5 * (raw_s - raw_opp)` in 2-player games) preserves all
/// `(self - opp)` differential terms while removing per-seat positive bias.
fn zero_sum_heuristic_values(state: &GameState, heur_weights: &EvalWeightSet) -> [f32; 4] {
    let n = state.players.len().min(4);
    let w = heur_weights.for_turn(state.turn_number);
    let mut raw = [0.0f32; 4];
    let mut alive_sum = 0.0f32;
    let mut alive_cnt = 0usize;
    for s in 0..n {
        if !state.players[s].is_eliminated {
            let r = evaluate_state(state, PlayerId(s as u8), w) as f32;
            let rf = if r.is_finite() { r } else { 0.0 };
            raw[s] = rf;
            alive_sum += rf;
            alive_cnt += 1;
        }
    }
    let mean_alive = if alive_cnt > 0 {
        alive_sum / (alive_cnt as f32)
    } else {
        0.0
    };
    let mut out = [0.0f32; 4];
    for s in 0..n {
        if state.players[s].is_eliminated {
            out[s] = -1.0;
        } else {
            out[s] = ((raw[s] - mean_alive) / 25.0).tanh().clamp(-1.0, 1.0);
        }
    }
    out
}

/// Evaluate a non-terminal state without expanding edges (used at depth cap or fallback).
#[allow(clippy::too_many_arguments)]
fn evaluate_leaf_only(
    state: &GameState,
    perspective: PlayerId,
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    history: Option<&PublicHistoryTracker>,
    evaluator: &dyn PolicyEvaluator,
    nn_value_weight: f32,
    heur_weights: &EvalWeightSet,
) -> [f32; 4] {
    if let Some(tv) = terminal_value_vector(state) {
        return tv;
    }
    let seat = perspective.0 as usize;
    let profile = seat_deck_profiles
        .get(seat)
        .copied()
        .unwrap_or([0.0; DECK_DIM]);
    let enc_state = encode_state_with_history(state, perspective, &profile, oracle, history);
    let candidates = enhanced_candidate_actions(state, perspective);
    if candidates.is_empty() {
        // Pure zero-sum heuristic fallback if no candidates available for this viewer.
        return zero_sum_heuristic_values(state, heur_weights);
    }
    let enc_actions = encode_actions(state, perspective, &enc_state, &candidates);
    let eval_out = evaluator.evaluate(&enc_state, &enc_actions);
    leaf_value_vector(state, seat, &eval_out, nn_value_weight, heur_weights)
}

/// Run V10 Deep O(1)-Fork Information-Set Gumbel PUCT MCTS at a root decision (backward-compatible
/// wrapper delegating to [`run_gumbel_mcts_with_history`] with `history = None`).
///
/// Never inspects hidden opponent cards from `root_state`: root encoding uses player-visible
/// `encode_state_with_history`, and simulations determinize opponents via
/// `phase_ai::determinize::determinize_opponents`.
#[allow(clippy::too_many_arguments)]
pub fn run_gumbel_mcts(
    root_state: &GameState,
    perspective: PlayerId,
    root_actor: PlayerId,
    candidates: &[CandidateAction],
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    evaluator: &dyn PolicyEvaluator,
    config: &MctsConfig,
    seed: u64,
    precomputed_root_eval: Option<EvalOutput>,
) -> MctsResult {
    run_gumbel_mcts_with_history(
        root_state,
        perspective,
        root_actor,
        candidates,
        seat_deck_profiles,
        oracle,
        None,
        evaluator,
        config,
        seed,
        precomputed_root_eval,
    )
}

/// Run V10/V11 Deep O(1)-Fork Information-Set Gumbel PUCT MCTS with an optional
/// [`PublicHistoryTracker`] cloned and updated across every simulated action.
///
/// Never inspects hidden opponent cards from `root_state`: root encoding uses player-visible
/// `encode_state_with_history`, and simulations determinize opponents via
/// `phase_ai::determinize::determinize_opponents`.
#[allow(clippy::too_many_arguments)]
pub fn run_gumbel_mcts_with_history(
    root_state: &GameState,
    perspective: PlayerId,
    root_actor: PlayerId,
    candidates: &[CandidateAction],
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    history: Option<&PublicHistoryTracker>,
    evaluator: &dyn PolicyEvaluator,
    config: &MctsConfig,
    seed: u64,
    precomputed_root_eval: Option<EvalOutput>,
) -> MctsResult {
    run_gumbel_mcts_with_history_and_mask(
        root_state,
        perspective,
        root_actor,
        candidates,
        seat_deck_profiles,
        oracle,
        history,
        evaluator,
        config,
        seed,
        precomputed_root_eval,
        None,
    )
}

/// Run Gumbel PUCT MCTS with optional generic root loop-ban mask (`banned_root_actions[i] == true`
/// suppresses candidate `i` from root consideration when at least one unbanned candidate remains).
#[allow(clippy::too_many_arguments)]
pub fn run_gumbel_mcts_with_history_and_mask(
    root_state: &GameState,
    perspective: PlayerId,
    root_actor: PlayerId,
    candidates: &[CandidateAction],
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    history: Option<&PublicHistoryTracker>,
    evaluator: &dyn PolicyEvaluator,
    config: &MctsConfig,
    seed: u64,
    precomputed_root_eval: Option<EvalOutput>,
    banned_root_actions: Option<&[bool]>,
) -> MctsResult {
    let num_actions = candidates.len();
    if num_actions == 0 {
        return MctsResult {
            chosen: 0,
            mcts_pi: Vec::new(),
            mcts_q: 0.0,
            root_value: 0.0,
            sims_done: 0,
            behavior_logp: 0.0,
            prior_pi: Vec::new(),
            seat_win_probs: [0.25; 4],
            action_q_values: Vec::new(),
        };
    }

    let perspective_seat = perspective.0 as usize;

    // Fast guard: single forced legal action skips tree search immediately.
    if num_actions == 1 {
        let (root_v, seat_probs) = match precomputed_root_eval {
            Some(ev) => (
                if ev.value.is_finite() {
                    ev.value.clamp(-1.0, 1.0)
                } else {
                    0.0
                },
                ev.seat_win_probs,
            ),
            None => (0.0, [0.5, 0.5, 0.0, 0.0]),
        };
        return MctsResult {
            chosen: 0,
            mcts_pi: vec![1.0],
            mcts_q: root_v,
            root_value: root_v,
            sims_done: 0,
            behavior_logp: 0.0,
            prior_pi: vec![1.0],
            seat_win_probs: seat_probs,
            action_q_values: vec![root_v],
        };
    }

    let root_eval = match precomputed_root_eval {
        Some(ev) if ev.logits.len() == num_actions => ev,
        _ => {
            let profile = seat_deck_profiles
                .get(perspective_seat)
                .copied()
                .unwrap_or([0.0; DECK_DIM]);
            let enc_state =
                encode_state_with_history(root_state, perspective, &profile, oracle, history);
            let enc_actions = encode_actions(root_state, perspective, &enc_state, candidates);
            evaluator.evaluate(&enc_state, &enc_actions)
        }
    };

    let root_logits: Vec<f32> = root_eval
        .logits
        .iter()
        .copied()
        .map(|x| if x.is_finite() { x } else { 0.0 })
        .collect();
    let prior_pi: Vec<f32> = if root_eval.probs.len() == num_actions {
        let sum: f32 = root_eval
            .probs
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x > 0.0)
            .sum();
        if sum > 0.0 {
            root_eval
                .probs
                .iter()
                .copied()
                .map(|x| {
                    if x.is_finite() && x > 0.0 {
                        x / sum
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            softmax_with_temp(&root_logits, 1.0)
        }
    } else {
        softmax_with_temp(&root_logits, 1.0)
    };
    let root_value = if root_eval.value.is_finite() {
        root_eval.value.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let seat_win_probs = root_eval.seat_win_probs;
    let root_opp_belief = root_eval.opp_belief_probs;
    let root_opp_hand_sem = root_eval.opp_hand_sem;

    // Generic loop-guard root masking: only active when supplied with matching length and at least
    // one unbanned candidate remains.
    let active_banned: Option<&[bool]> = banned_root_actions.and_then(|b| {
        if b.len() == num_actions && b.iter().any(|&x| x) && b.iter().any(|&x| !x) {
            Some(b)
        } else {
            None
        }
    });
    let mut prior_pi = prior_pi;
    if let Some(banned) = active_banned {
        let unbanned_count = banned.iter().filter(|&&b| !b).count();
        let unbanned_sum: f32 = (0..num_actions)
            .filter(|&i| !banned[i])
            .map(|i| {
                let p = prior_pi[i];
                if p.is_finite() && p > 0.0 { p } else { 0.0 }
            })
            .sum();
        if unbanned_sum > 0.0 && unbanned_sum.is_finite() {
            let inv = 1.0 / unbanned_sum;
            for i in 0..num_actions {
                prior_pi[i] = if banned[i] { 0.0 } else { prior_pi[i].max(0.0) * inv };
            }
        } else {
            let unif = 1.0 / (unbanned_count.max(1) as f32);
            for i in 0..num_actions {
                prior_pi[i] = if banned[i] { 0.0 } else { unif };
            }
        }
        // Fast guard: if loop masking leaves exactly one unbanned action, skip tree search immediately.
        if unbanned_count == 1 {
            let lone_idx = (0..num_actions).find(|&i| !banned[i]).unwrap_or(0);
            let mut mcts_pi = vec![0.0f32; num_actions];
            mcts_pi[lone_idx] = 1.0;
            return MctsResult {
                chosen: lone_idx,
                mcts_pi,
                mcts_q: root_value,
                root_value,
                sims_done: 0,
                behavior_logp: 0.0,
                prior_pi,
                seat_win_probs,
                action_q_values: vec![root_value; num_actions],
            };
        }
    }

    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let gumbels: Vec<f32> = if config.eval_mode {
        vec![0.0; num_actions]
    } else {
        (0..num_actions).map(|_| sample_gumbel(&mut rng)).collect()
    };

    // V12 Stochastic Horizon Annealing (SHA): jitter full-search budget in training selfplay ONLY.
    let eff_num_sims =
        compute_sha_num_sims(config.num_sims, config.sha_jitter, config.eval_mode, &mut rng);

    // Zero-simulation fast path: pick argmax(gumbel + logits) over unbanned actions without cloning state.
    if eff_num_sims == 0 {
        let mut best_idx = active_banned
            .and_then(|b| (0..num_actions).find(|&i| !b[i]))
            .unwrap_or(0);
        let mut best_score = f32::NEG_INFINITY;
        for a in 0..num_actions {
            if active_banned.is_some_and(|b| b[a]) {
                continue;
            }
            let s = gumbels[a] + root_logits[a];
            if s > best_score {
                best_score = s;
                best_idx = a;
            }
        }
        let logp = prior_pi[best_idx].max(1e-8).ln();
        return MctsResult {
            chosen: best_idx,
            mcts_pi: prior_pi.clone(),
            mcts_q: root_value,
            root_value,
            sims_done: 0,
            behavior_logp: logp,
            prior_pi,
            seat_win_probs,
            action_q_values: vec![root_value; num_actions],
        };
    }

    let heur_weights = EvalWeightSet::learned();
    let root_v_vec = leaf_value_vector(
        root_state,
        perspective_seat,
        &root_eval,
        config.nn_value_weight,
        &heur_weights,
    );

    // Pre-build root node in tree arena.
    let root_edges: Vec<TreeEdge> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| TreeEdge {
            action: c.action.clone(),
            prior: prior_pi[i],
            visits: 0,
            avail_visits: 0,
            virtual_loss: 0,
            weight_sum: 0.0,
            value_sum: [0.0; 4],
            child: None,
        })
        .collect();

    let mut nodes: Vec<TreeNode> = Vec::with_capacity(eff_num_sims.min(512) + 8);
    nodes.push(TreeNode {
        expanded: true,
        value_eval: root_v_vec,
        edges: root_edges,
    });

    // Rank all unbanned legal root candidates by `gumbel + logit` and keep top-m for Sequential Halving.
    let mut considered: Vec<usize> = (0..num_actions)
        .filter(|&a| !active_banned.is_some_and(|b| b[a]))
        .collect();
    let m = config.max_considered_actions.clamp(1, considered.len().max(1));
    considered.sort_by(|&a, &b| {
        let sa = gumbels[a] + root_logits[a];
        let sb = gumbels[b] + root_logits[b];
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    considered.truncate(m);
    let root_turn_phase = (root_state.turn_number, root_state.phase);
    let root_state_fp = GreedyLoopGuard::state_fingerprint(root_state);

    let all_players: HashSet<PlayerId> = (0..root_state.players.len())
        .map(|i| PlayerId(i as u8))
        .collect();
    let deadline = if config.time_budget_ms > 0 {
        Some(Instant::now() + Duration::from_millis(config.time_budget_ms))
    } else {
        None
    };

    let total_phases = (m as f32).log2().ceil().max(1.0) as usize;
    let mut sims_done = 0usize;
    let mut cached_det: Option<GameState> = None;
    let mut active_world_weight: f32 = 1.0;
    let mut global_round_idx: usize = 0;
    // V13 Multi-World Belief-Weighted Determinization: sample top-W public-only worlds once at
    // root when `belief_worlds > 1 && belief_determinize && root_opp_belief.is_some()`.
    let belief_worlds_pool: Option<Vec<(GameState, f32)>> = if config.determinize_every > 0
        && config.belief_worlds > 1
        && config.belief_determinize
        && root_opp_belief.is_some()
    {
        Some(sample_belief_weighted_worlds(
            root_state,
            perspective,
            oracle,
            root_opp_belief.as_ref(),
            root_opp_hand_sem.as_ref(),
            config,
            &mut rng,
        ))
    } else {
        None
    };
    let leaf_batch = config.leaf_batch.max(1);

    for phase in 0..total_phases {
        let k = considered.len();
        if k <= 1 || sims_done >= eff_num_sims {
            break;
        }
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }

        let rem_phases = total_phases - phase;
        let rem_sims = eff_num_sims.saturating_sub(sims_done);
        let visits_each = if rem_phases == 1 {
            rem_sims.div_ceil(k).max(1)
        } else {
            (rem_sims / (rem_phases * k)).max(1)
        };

        if leaf_batch <= 1 {
            // Exact sequential path (100% bit-for-bit V11 parity when `leaf_batch == 1`).
            'phase_rounds: for _round in 0..visits_each {
                if sims_done >= eff_num_sims {
                    break 'phase_rounds;
                }
                if let Some(dl) = deadline {
                    if sims_done > 0 && Instant::now() >= dl {
                        break 'phase_rounds;
                    }
                }
                // V11.2 CRN-ISMCTS + V12/V13 Multi-World Belief-Weighted Determinization:
                // select/refresh opponent hidden zones ONCE per Sequential Halving round so every
                // candidate root action in the same round shares the exact same determinized world.
                if let Some(ref pool) = belief_worlds_pool {
                    let w_idx = global_round_idx % pool.len();
                    global_round_idx += 1;
                    cached_det = Some(pool[w_idx].0.clone());
                    active_world_weight = pool[w_idx].1;
                } else if config.determinize_every > 0 {
                    cached_det = Some(determinize_opponents_belief_weighted(
                        root_state,
                        perspective,
                        oracle,
                        root_opp_belief.as_ref(),
                        root_opp_hand_sem.as_ref(),
                        config,
                        &mut rng,
                    ));
                    active_world_weight = 1.0;
                } else if cached_det.is_none() {
                    cached_det = Some(root_state.clone());
                    active_world_weight = 1.0;
                }

                for &root_a in &considered {
                    if sims_done >= eff_num_sims {
                        break 'phase_rounds;
                    }
                    if let Some(dl) = deadline {
                        if sims_done > 0 && Instant::now() >= dl {
                            break 'phase_rounds;
                        }
                    }

                    // O(1) structural-sharing fork of the determinized state + public history clone.
                    let mut sim = cached_det.as_ref().unwrap().clone();
                    let mut sim_history = history.cloned().unwrap_or_default();
                    let root_action = nodes[0].edges[root_a].action.clone();
                    let root_step_key = if matches!(root_action, GameAction::PassPriority) {
                        None
                    } else {
                        Some((
                            root_turn_phase,
                            root_state_fp,
                            GreedyLoopGuard::action_fingerprint(&root_action),
                        ))
                    };
                    let pending_root_h =
                        PublicHistoryTracker::prepare_action(&sim, perspective, &root_action);

                    let sim_value = match apply_interaction_for_simulation(
                        &mut sim,
                        root_actor,
                        perspective,
                        root_action,
                    ) {
                        Err(_) => {
                            // Illegal/rejected root action gets strong penalty for perspective seat.
                            let mut pen = [0.0f32; 4];
                            pen[perspective_seat.min(3)] = -1.0;
                            pen
                        }
                        Ok(_) => {
                            if let Some(ph) = pending_root_h {
                                sim_history.finish_action(ph, &sim);
                            }
                            let child_idx = match nodes[0].edges[root_a].child {
                                Some(ci) => ci,
                                None => {
                                    let ci = nodes.len();
                                    nodes.push(TreeNode::new_unexpanded());
                                    nodes[0].edges[root_a].child = Some(ci);
                                    ci
                                }
                            };

                            simulate_subtree(
                                &mut sim,
                                &mut sim_history,
                                child_idx,
                                &mut nodes,
                                perspective,
                                seat_deck_profiles,
                                oracle,
                                evaluator,
                                config,
                                &heur_weights,
                                &all_players,
                                deadline,
                                root_step_key,
                                &mut rng,
                            )
                        }
                    };

                    // Backpropagate (posterior-weighted) leaf vector into root edge `root_a`.
                    let edge = &mut nodes[0].edges[root_a];
                    edge.visits += 1;
                    edge.avail_visits += 1;
                    edge.weight_sum += active_world_weight;
                    for s in 0..4 {
                        edge.value_sum[s] += active_world_weight * sim_value[s];
                    }
                    sims_done += 1;
                }
            }
        } else {
            // V12 Intra-Tree Virtual-Loss Batched Leaf Evaluation:
            // Collect up to `leaf_batch` leaves per wave (preserving per-round CRN determinization
            // and applying Virtual Loss along in-flight interior paths), evaluate all NN leaves in
            // ONE `evaluator.evaluate_batch(...)` call, then deterministically revert Virtual Loss,
            // expand unexpanded nodes, and backpropagate values in submission order.
            let mut cur_round = 0usize;
            let mut cur_cand_idx = 0usize;
            let mut pending: Vec<PendingBatchSim> = Vec::with_capacity(leaf_batch);

            'phase_batches: while cur_round < visits_each && sims_done < eff_num_sims {
                if let Some(dl) = deadline {
                    if sims_done > 0 && Instant::now() >= dl {
                        break 'phase_batches;
                    }
                }

                pending.clear();
                let mut hit_deadline = false;

                while pending.len() < leaf_batch
                    && cur_round < visits_each
                    && sims_done + pending.len() < eff_num_sims
                {
                    if let Some(dl) = deadline {
                        if (sims_done + pending.len()) > 0 && Instant::now() >= dl {
                            hit_deadline = true;
                            break;
                        }
                    }

                    if cur_cand_idx == 0 {
                        if let Some(ref pool) = belief_worlds_pool {
                            let w_idx = global_round_idx % pool.len();
                            global_round_idx += 1;
                            cached_det = Some(pool[w_idx].0.clone());
                            active_world_weight = pool[w_idx].1;
                        } else if config.determinize_every > 0 {
                            cached_det = Some(determinize_opponents_belief_weighted(
                                root_state,
                                perspective,
                                oracle,
                                root_opp_belief.as_ref(),
                                root_opp_hand_sem.as_ref(),
                                config,
                                &mut rng,
                            ));
                            active_world_weight = 1.0;
                        } else if cached_det.is_none() {
                            cached_det = Some(root_state.clone());
                            active_world_weight = 1.0;
                        }
                    }

                    let root_a = considered[cur_cand_idx];
                    cur_cand_idx += 1;
                    if cur_cand_idx >= k {
                        cur_cand_idx = 0;
                        cur_round += 1;
                    }

                    let mut sim = cached_det.as_ref().unwrap().clone();
                    let mut sim_history = history.cloned().unwrap_or_default();
                    let root_action = nodes[0].edges[root_a].action.clone();
                    let root_step_key = if matches!(root_action, GameAction::PassPriority) {
                        None
                    } else {
                        Some((
                            root_turn_phase,
                            root_state_fp,
                            GreedyLoopGuard::action_fingerprint(&root_action),
                        ))
                    };
                    let pending_root_h =
                        PublicHistoryTracker::prepare_action(&sim, perspective, &root_action);

                    match apply_interaction_for_simulation(
                        &mut sim,
                        root_actor,
                        perspective,
                        root_action,
                    ) {
                        Err(_) => {
                            let mut pen = [0.0f32; 4];
                            pen[perspective_seat.min(3)] = -1.0;
                            pending.push(PendingBatchSim {
                                root_a,
                                applied_root_vl: false,
                                world_weight: active_world_weight,
                                path: Vec::new(),
                                outcome: PendingLeafOutcome::Immediate(pen),
                            });
                        }
                        Ok(_) => {
                            if let Some(ph) = pending_root_h {
                                sim_history.finish_action(ph, &sim);
                            }
                            let child_idx = match nodes[0].edges[root_a].child {
                                Some(ci) => ci,
                                None => {
                                    let ci = nodes.len();
                                    nodes.push(TreeNode::new_unexpanded());
                                    nodes[0].edges[root_a].child = Some(ci);
                                    ci
                                }
                            };
                            nodes[0].edges[root_a].virtual_loss =
                                nodes[0].edges[root_a].virtual_loss.saturating_add(1);

                            let (path, outcome) = descend_subtree_for_batch(
                                sim,
                                &mut sim_history,
                                child_idx,
                                &mut nodes,
                                perspective,
                                seat_deck_profiles,
                                oracle,
                                config,
                                &heur_weights,
                                &all_players,
                                deadline,
                                root_step_key,
                                &mut rng,
                            );
                            pending.push(PendingBatchSim {
                                root_a,
                                applied_root_vl: true,
                                world_weight: active_world_weight,
                                path,
                                outcome,
                            });
                        }
                    }
                }

                if pending.is_empty() {
                    break 'phase_batches;
                }

                // Single batched neural evaluation for all collected leaves in this wave.
                let nn_refs: Vec<(&EncodedState, &EncodedActions)> = pending
                    .iter()
                    .filter_map(|p| match &p.outcome {
                        PendingLeafOutcome::NeedsNn {
                            enc_state,
                            enc_actions,
                            ..
                        } => Some((enc_state, enc_actions)),
                        PendingLeafOutcome::Immediate(_) => None,
                    })
                    .collect();
                let nn_outputs = if nn_refs.is_empty() {
                    Vec::new()
                } else {
                    evaluator.evaluate_batch(&nn_refs)
                };
                let mut nn_iter = nn_outputs.into_iter();

                // Deterministic resolution in submission order: revert VL -> expand -> backpropagate.
                for item in pending.drain(..) {
                    if item.applied_root_vl {
                        nodes[0].edges[item.root_a].virtual_loss =
                            nodes[0].edges[item.root_a].virtual_loss.saturating_sub(1);
                    }
                    for &(node_idx, edge_idx) in &item.path {
                        nodes[node_idx].edges[edge_idx].virtual_loss =
                            nodes[node_idx].edges[edge_idx].virtual_loss.saturating_sub(1);
                    }

                    let sim_value = match item.outcome {
                        PendingLeafOutcome::Immediate(v) => v,
                        PendingLeafOutcome::NeedsNn {
                            sim_state,
                            eval_seat,
                            expand_info,
                            ..
                        } => {
                            let eval_out = nn_iter
                                .next()
                                .expect("evaluate_batch output count must match NeedsNn leaf count");
                            let v_vec = leaf_value_vector(
                                &sim_state,
                                eval_seat,
                                &eval_out,
                                config.nn_value_weight,
                                &heur_weights,
                            );
                            if let Some((target_node, cands)) = expand_info {
                                if !nodes[target_node].expanded {
                                    let probs = if eval_out.probs.len() == cands.len() {
                                        eval_out.probs
                                    } else {
                                        vec![1.0 / cands.len().max(1) as f32; cands.len()]
                                    };
                                    let edges: Vec<TreeEdge> = cands
                                        .iter()
                                        .enumerate()
                                        .map(|(i, c)| TreeEdge {
                                            action: c.action.clone(),
                                            prior: probs[i].clamp(0.0, 1.0),
                                            visits: 0,
                                            avail_visits: 0,
                                            virtual_loss: 0,
                                            weight_sum: 0.0,
                                            value_sum: [0.0; 4],
                                            child: None,
                                        })
                                        .collect();
                                    let node = &mut nodes[target_node];
                                    node.expanded = true;
                                    node.value_eval = v_vec;
                                    node.edges = edges;
                                }
                            }
                            v_vec
                        }
                    };

                    for &(node_idx, edge_idx) in item.path.iter().rev() {
                        let edge = &mut nodes[node_idx].edges[edge_idx];
                        edge.visits = edge.visits.saturating_add(1);
                        for s in 0..4 {
                            edge.value_sum[s] += sim_value[s];
                        }
                    }

                    let root_edge = &mut nodes[0].edges[item.root_a];
                    root_edge.visits = root_edge.visits.saturating_add(1);
                    root_edge.avail_visits = root_edge.avail_visits.saturating_add(1);
                    root_edge.weight_sum += item.world_weight;
                    for s in 0..4 {
                        root_edge.value_sum[s] += item.world_weight * sim_value[s];
                    }
                    sims_done += 1;
                }

                debug_assert!(
                    nodes
                        .iter()
                        .all(|n| n.edges.iter().all(|e| e.virtual_loss == 0)),
                    "Virtual Loss leaked after batch resolution"
                );

                if hit_deadline {
                    break 'phase_batches;
                }
            }
        }

        // Halve surviving root candidates according to Gumbel + logit + sigma(Q).
        if considered.len() > 1 && phase + 1 < total_phases {
            let max_n = nodes[0].edges.iter().map(|e| e.visits).max().unwrap_or(0);
            let (v_mix_phase, q_min, q_max) = compute_root_q_bounds(
                &nodes[0].edges,
                &prior_pi,
                perspective_seat,
                root_value,
            );
            considered.sort_by(|&a, &b| {
                let qa = root_edge_q(&nodes[0].edges[a], perspective_seat, v_mix_phase);
                let qb = root_edge_q(&nodes[0].edges[b], perspective_seat, v_mix_phase);
                let sa = gumbels[a]
                    + root_logits[a]
                    + sigma_q_normalized(
                        qa,
                        q_min,
                        q_max,
                        max_n,
                        config.c_visit,
                        config.c_scale,
                        config.gumbel_min_max_norm,
                        config.gumbel_sigma_min_span,
                    );
                let sb = gumbels[b]
                    + root_logits[b]
                    + sigma_q_normalized(
                        qb,
                        q_min,
                        q_max,
                        max_n,
                        config.c_visit,
                        config.c_scale,
                        config.gumbel_min_max_norm,
                        config.gumbel_sigma_min_span,
                    );
                sb.total_cmp(&sa).then_with(|| a.cmp(&b))
            });
            let next_k = (k / 2).max(1);
            considered.truncate(next_k);
        }
    }

    // Compute Danihelka et al. (2022) Completed Q-Values & improved policy `mcts_pi`.
    let max_n = nodes[0].edges.iter().map(|e| e.visits).max().unwrap_or(0);
    let (v_mix, q_min, q_max) =
        compute_root_q_bounds(&nodes[0].edges, &prior_pi, perspective_seat, root_value);

    let mut improved_logits = Vec::with_capacity(num_actions);
    let mut action_q_values = Vec::with_capacity(num_actions);
    let mut root_visits = Vec::with_capacity(num_actions);
    for (idx, edge) in nodes[0].edges.iter().enumerate() {
        let q_comp = root_edge_q(edge, perspective_seat, v_mix);
        action_q_values.push(q_comp);
        root_visits.push(edge.visits);
        improved_logits.push(
            root_logits[idx]
                + sigma_q_normalized(
                    q_comp,
                    q_min,
                    q_max,
                    max_n,
                    config.c_visit,
                    config.c_scale,
                    config.gumbel_min_max_norm,
                    config.gumbel_sigma_min_span,
                ),
        );
    }
    let gumbel_pi = if let Some(banned) = active_banned {
        let mut max_unbanned = f32::NEG_INFINITY;
        for a in 0..num_actions {
            if !banned[a] && improved_logits[a].is_finite() && improved_logits[a] > max_unbanned {
                max_unbanned = improved_logits[a];
            }
        }
        let mut pi = vec![0.0f32; num_actions];
        if max_unbanned.is_finite() {
            let mut sum = 0.0f32;
            for a in 0..num_actions {
                if !banned[a] && improved_logits[a].is_finite() {
                    let e = (improved_logits[a] - max_unbanned).exp();
                    pi[a] = e;
                    sum += e;
                }
            }
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for v in &mut pi {
                    *v *= inv;
                }
            } else {
                let cnt = banned.iter().filter(|&&b| !b).count().max(1) as f32;
                for a in 0..num_actions {
                    pi[a] = if banned[a] { 0.0 } else { 1.0 / cnt };
                }
            }
        } else {
            let cnt = banned.iter().filter(|&&b| !b).count().max(1) as f32;
            for a in 0..num_actions {
                pi[a] = if banned[a] { 0.0 } else { 1.0 / cnt };
            }
        }
        pi
    } else {
        softmax_with_temp(&improved_logits, 1.0)
    };

    // V13: optional positive counterfactual regret-matching blend at root.
    let eff_regret_mix = if config.root_regret_mix.is_finite() {
        config.root_regret_mix.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let mcts_pi = blend_root_regret_policy(
        &gumbel_pi,
        &action_q_values,
        &root_visits,
        active_banned,
        eff_regret_mix,
    );

    // Choose best survivor using Gumbel + logit + sigma(Q) (or deterministic argmax of regret-blended
    // mcts_pi over visited/considered unbanned actions in eval_mode when root_regret_mix > 0).
    let mut chosen = considered[0];
    if config.eval_mode && eff_regret_mix > 0.0 {
        let mut best_p = f32::NEG_INFINITY;
        for a in 0..num_actions {
            if active_banned.is_some_and(|b| b[a]) {
                continue;
            }
            if root_visits[a] == 0 && !considered.contains(&a) {
                continue;
            }
            let p = mcts_pi[a];
            if p.is_finite() && p > best_p {
                best_p = p;
                chosen = a;
            }
        }
    } else {
        let mut best_final = f32::NEG_INFINITY;
        for &a in &considered {
            let qa = root_edge_q(&nodes[0].edges[a], perspective_seat, v_mix);
            let s = gumbels[a]
                + root_logits[a]
                + sigma_q_normalized(
                    qa,
                    q_min,
                    q_max,
                    max_n,
                    config.c_visit,
                    config.c_scale,
                    config.gumbel_min_max_norm,
                    config.gumbel_sigma_min_span,
                );
            if s > best_final {
                best_final = s;
                chosen = a;
            }
        }
    }

    let chosen_edge = &nodes[0].edges[chosen];
    let mcts_q = root_edge_q(chosen_edge, perspective_seat, v_mix);
    let behavior_logp = mcts_pi[chosen].max(1e-8).ln();

    MctsResult {
        chosen,
        mcts_pi,
        mcts_q,
        root_value,
        sims_done,
        behavior_logp,
        prior_pi,
        seat_win_probs,
        action_q_values,
    }
}

/// Descend/expand an interior SO-ISMCTS subtree up to `config.max_depth` major tactical plies
/// (`Priority`, `DeclareAttackers`, `DeclareBlockers`), stepping through forced 1-action prompts
/// and intra-spell micro sub-prompts without consuming `tactical_plies` (still bounded by
/// `MAX_TOTAL_SIM_STEPS = 128`), and backpropagate the resulting 4-seat value vector along visited edges.
#[allow(clippy::too_many_arguments)]
fn simulate_subtree(
    sim: &mut GameState,
    sim_history: &mut PublicHistoryTracker,
    start_node: usize,
    nodes: &mut Vec<TreeNode>,
    root_perspective: PlayerId,
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    evaluator: &dyn PolicyEvaluator,
    config: &MctsConfig,
    heur_weights: &EvalWeightSet,
    all_players: &HashSet<PlayerId>,
    deadline: Option<Instant>,
    root_step_key: Option<((u32, Phase), u64, u64)>,
    rng: &mut ChaCha20Rng,
) -> [f32; 4] {
    const MAX_FORCED_STEPS_PER_PLY: usize = 24;
    const MAX_TOTAL_SIM_STEPS: usize = 128;

    let mut path: Vec<(usize, usize)> = Vec::with_capacity(config.max_depth * 2);
    let mut sim_seen_tp: Option<(u32, Phase)> = root_step_key.map(|(tp, _, _)| tp);
    let mut sim_seen: Vec<(u64, u64)> = Vec::with_capacity(16);
    if let Some((_, r_sfp, r_afp)) = root_step_key {
        sim_seen.push((r_sfp, r_afp));
    }
    let mut cur_node = start_node;
    let mut total_steps = 0usize;
    let mut tactical_plies = 0usize;
    let mut leaf_value: Option<[f32; 4]> = None;

    while tactical_plies < config.max_depth && total_steps < MAX_TOTAL_SIM_STEPS {
        // Fast-forward through physical contests and forced 1-candidate prompts.
        let mut forced = 0usize;
        let (semantic_owner, actor, candidates) = loop {
            if matches!(sim.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if !settle_headless_contest(sim, all_players, rng) {
                    leaf_value = Some(evaluate_leaf_only(
                        sim,
                        root_perspective,
                        seat_deck_profiles,
                        oracle,
                        Some(sim_history),
                        evaluator,
                        config.nn_value_weight,
                        heur_weights,
                    ));
                    break (root_perspective, root_perspective, Vec::new());
                }
            }

            if let Some(tv) = terminal_value_vector(sim) {
                leaf_value = Some(tv);
                break (root_perspective, root_perspective, Vec::new());
            }

            let root_seat = root_perspective.0 as usize;
            if root_seat < sim.players.len() && sim.players[root_seat].is_eliminated {
                let mut v = [0.0f32; 4];
                let n = sim.players.len().min(4);
                let alive = (0..n)
                    .filter(|&s| !sim.players[s].is_eliminated)
                    .count()
                    .max(1);
                for s in 0..n {
                    v[s] = if sim.players[s].is_eliminated {
                        -1.0
                    } else {
                        2.0 / alive as f32 - 1.0
                    };
                }
                leaf_value = Some(v);
                break (root_perspective, root_perspective, Vec::new());
            }

            if total_steps >= MAX_TOTAL_SIM_STEPS {
                leaf_value = Some(evaluate_leaf_only(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    evaluator,
                    config.nn_value_weight,
                    heur_weights,
                ));
                break (root_perspective, root_perspective, Vec::new());
            }

            let Some((owner, act)) = next_decision_binding(sim) else {
                leaf_value = Some(evaluate_leaf_only(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    evaluator,
                    config.nn_value_weight,
                    heur_weights,
                ));
                break (root_perspective, root_perspective, Vec::new());
            };

            let cands = enhanced_candidate_actions(sim, owner);
            if cands.is_empty() {
                leaf_value = Some(evaluate_leaf_only(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    evaluator,
                    config.nn_value_weight,
                    heur_weights,
                ));
                break (owner, act, Vec::new());
            }

            if cands.len() == 1 && forced < MAX_FORCED_STEPS_PER_PLY {
                forced += 1;
                total_steps += 1;
                let pending_h =
                    PublicHistoryTracker::prepare_action(sim, owner, &cands[0].action);
                if apply_interaction_for_simulation(sim, act, owner, cands[0].action.clone())
                    .is_err()
                {
                    leaf_value = Some(evaluate_leaf_only(
                        sim,
                        root_perspective,
                        seat_deck_profiles,
                        oracle,
                        Some(sim_history),
                        evaluator,
                        config.nn_value_weight,
                        heur_weights,
                    ));
                    break (owner, act, Vec::new());
                }
                if let Some(ph) = pending_h {
                    sim_history.finish_action(ph, sim);
                }
                continue;
            }

            break (owner, act, cands);
        };

        if leaf_value.is_some() {
            break;
        }

        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                leaf_value = Some(evaluate_leaf_only(
                    sim,
                    semantic_owner,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    evaluator,
                    config.nn_value_weight,
                    heur_weights,
                ));
                break;
            }
        }

        let actor_seat = semantic_owner.0 as usize;

        // First visit to this tree node: evaluate with NN, expand edges, and return leaf value!
        if !nodes[cur_node].expanded {
            let profile = seat_deck_profiles
                .get(actor_seat)
                .copied()
                .unwrap_or([0.0; DECK_DIM]);
            let enc_state =
                encode_state_with_history(sim, semantic_owner, &profile, oracle, Some(sim_history));
            let enc_actions = encode_actions(sim, semantic_owner, &enc_state, &candidates);
            let eval_out = evaluator.evaluate(&enc_state, &enc_actions);
            let v_vec = leaf_value_vector(
                sim,
                actor_seat,
                &eval_out,
                config.nn_value_weight,
                heur_weights,
            );
            let probs = if eval_out.probs.len() == candidates.len() {
                eval_out.probs
            } else {
                vec![1.0 / candidates.len() as f32; candidates.len()]
            };

            let edges: Vec<TreeEdge> = candidates
                .iter()
                .enumerate()
                .map(|(i, c)| TreeEdge {
                    action: c.action.clone(),
                    prior: probs[i].clamp(0.0, 1.0),
                    visits: 0,
                    avail_visits: 0,
                    virtual_loss: 0,
                    weight_sum: 0.0,
                    value_sum: [0.0; 4],
                    child: None,
                })
                .collect();

            let node = &mut nodes[cur_node];
            node.expanded = true;
            node.value_eval = v_vec;
            node.edges = edges;
            leaf_value = Some(v_vec);
            break;
        }

        // Expanded interior node: SO-ISMCTS PUCT selection over currently legal candidates.
        let mut legal_edge_indices: Vec<usize> = Vec::with_capacity(candidates.len());
        {
            let node = &mut nodes[cur_node];
            for cand in &candidates {
                if let Some(pos) = node.edges.iter().position(|e| e.action == cand.action) {
                    legal_edge_indices.push(pos);
                } else if node.edges.len() < 128 {
                    // Action unlocked by a new determinization: register with conservative prior.
                    let idx = node.edges.len();
                    node.edges.push(TreeEdge {
                        action: cand.action.clone(),
                        prior: (1.0 / (candidates.len().max(2) as f32)).min(0.15),
                        visits: 0,
                        avail_visits: 0,
                        virtual_loss: 0,
                        weight_sum: 0.0,
                        value_sum: [0.0; 4],
                        child: None,
                    });
                    legal_edge_indices.push(idx);
                }
            }
            for &ei in &legal_edge_indices {
                node.edges[ei].avail_visits = node.edges[ei].avail_visits.saturating_add(1);
            }
        }

        if legal_edge_indices.is_empty() {
            leaf_value = Some(evaluate_leaf_only(
                sim,
                semantic_owner,
                seat_deck_profiles,
                oracle,
                Some(sim_history),
                evaluator,
                config.nn_value_weight,
                heur_weights,
            ));
            break;
        }

        let cur_tp = (sim.turn_number, sim.phase);
        if sim_seen_tp != Some(cur_tp) {
            sim_seen.clear();
            sim_seen_tp = Some(cur_tp);
        }
        let cur_sfp = GreedyLoopGuard::state_fingerprint(sim);
        let filtered_edges: Vec<usize> = if sim_seen.is_empty() {
            Vec::new()
        } else {
            let node = &nodes[cur_node];
            legal_edge_indices
                .iter()
                .copied()
                .filter(|&ei| {
                    let act = &node.edges[ei].action;
                    if matches!(act, GameAction::PassPriority) {
                        true
                    } else {
                        let afp = GreedyLoopGuard::action_fingerprint(act);
                        !sim_seen.contains(&(cur_sfp, afp))
                    }
                })
                .collect()
        };
        let active_edges: &[usize] = if !filtered_edges.is_empty() {
            &filtered_edges
        } else {
            &legal_edge_indices
        };

        let (selected_edge_idx, selected_action) = {
            let node = &nodes[cur_node];
            let fpu = (node.value_eval[actor_seat.min(3)] - config.fpu_reduction).clamp(-1.0, 1.0);
            let mut best_ei = active_edges[0];
            let mut best_puct = f32::NEG_INFINITY;
            for &ei in active_edges {
                let edge = &node.edges[ei];
                let q = if edge.visits > 0 {
                    edge.value_sum[actor_seat.min(3)] / edge.visits as f32
                } else {
                    fpu
                };
                let avail_n = edge.avail_visits.max(1) as f32;
                let u = config.c_puct * edge.prior * avail_n.sqrt() / (1.0 + edge.visits as f32);
                let score = q + u;
                if score > best_puct {
                    best_puct = score;
                    best_ei = ei;
                }
            }
            (best_ei, node.edges[best_ei].action.clone())
        };
        if !matches!(selected_action, GameAction::PassPriority) {
            let afp = GreedyLoopGuard::action_fingerprint(&selected_action);
            if !sim_seen.contains(&(cur_sfp, afp)) {
                sim_seen.push((cur_sfp, afp));
            }
        }

        let consumes_tactical_ply = is_major_tactical_surface(&sim.waiting_for);
        total_steps += 1;
        if consumes_tactical_ply {
            tactical_plies += 1;
        }
        let pending_h =
            PublicHistoryTracker::prepare_action(sim, semantic_owner, &selected_action);
        if apply_interaction_for_simulation(sim, actor, semantic_owner, selected_action).is_err() {
            leaf_value = Some(nodes[cur_node].value_eval);
            break;
        }
        if let Some(ph) = pending_h {
            sim_history.finish_action(ph, sim);
        }

        let next_node = match nodes[cur_node].edges[selected_edge_idx].child {
            Some(ci) => ci,
            None => {
                let ci = nodes.len();
                nodes.push(TreeNode::new_unexpanded());
                nodes[cur_node].edges[selected_edge_idx].child = Some(ci);
                ci
            }
        };

        path.push((cur_node, selected_edge_idx));
        cur_node = next_node;
    }

    let final_v = leaf_value.unwrap_or_else(|| {
        evaluate_leaf_only(
            sim,
            root_perspective,
            seat_deck_profiles,
            oracle,
            Some(sim_history),
            evaluator,
            config.nn_value_weight,
            heur_weights,
        )
    });

    // Backpropagate leaf values along the interior path.
    for &(node_idx, edge_idx) in path.iter().rev() {
        let edge = &mut nodes[node_idx].edges[edge_idx];
        edge.visits = edge.visits.saturating_add(1);
        for s in 0..4 {
            edge.value_sum[s] += final_v[s];
        }
    }

    final_v
}

enum PendingLeafOutcome {
    Immediate([f32; 4]),
    NeedsNn {
        enc_state: EncodedState,
        enc_actions: EncodedActions,
        sim_state: GameState,
        eval_seat: usize,
        expand_info: Option<(usize, Vec<CandidateAction>)>,
    },
}

struct PendingBatchSim {
    root_a: usize,
    applied_root_vl: bool,
    world_weight: f32,
    path: Vec<(usize, usize)>,
    outcome: PendingLeafOutcome,
}

#[allow(clippy::too_many_arguments)]
fn prepare_leaf_only_outcome(
    sim: GameState,
    perspective: PlayerId,
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    history: Option<&PublicHistoryTracker>,
    heur_weights: &EvalWeightSet,
) -> PendingLeafOutcome {
    if let Some(tv) = terminal_value_vector(&sim) {
        return PendingLeafOutcome::Immediate(tv);
    }
    let seat = perspective.0 as usize;
    let profile = seat_deck_profiles
        .get(seat)
        .copied()
        .unwrap_or([0.0; DECK_DIM]);
    let enc_state = encode_state_with_history(&sim, perspective, &profile, oracle, history);
    let candidates = enhanced_candidate_actions(&sim, perspective);
    if candidates.is_empty() {
        return PendingLeafOutcome::Immediate(zero_sum_heuristic_values(&sim, heur_weights));
    }
    let enc_actions = encode_actions(&sim, perspective, &enc_state, &candidates);
    PendingLeafOutcome::NeedsNn {
        enc_state,
        enc_actions,
        sim_state: sim,
        eval_seat: seat,
        expand_info: None,
    }
}

/// Descend an interior SO-ISMCTS subtree applying Virtual Loss (`+1` visit, `-1.0` actor value)
/// along every traversed edge until reaching a terminal or neural-evaluation leaf, returning
/// `(traversed_path, PendingLeafOutcome)` without invoking `evaluator` yet so multiple leaves can
/// be evaluated in a single batched forward pass.
#[allow(clippy::too_many_arguments)]
fn descend_subtree_for_batch(
    mut sim: GameState,
    sim_history: &mut PublicHistoryTracker,
    start_node: usize,
    nodes: &mut Vec<TreeNode>,
    root_perspective: PlayerId,
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
    config: &MctsConfig,
    heur_weights: &EvalWeightSet,
    all_players: &HashSet<PlayerId>,
    deadline: Option<Instant>,
    root_step_key: Option<((u32, Phase), u64, u64)>,
    rng: &mut ChaCha20Rng,
) -> (Vec<(usize, usize)>, PendingLeafOutcome) {
    const MAX_FORCED_STEPS_PER_PLY: usize = 24;
    const MAX_TOTAL_SIM_STEPS: usize = 128;

    let mut path: Vec<(usize, usize)> = Vec::with_capacity(config.max_depth * 2);
    let mut sim_seen_tp: Option<(u32, Phase)> = root_step_key.map(|(tp, _, _)| tp);
    let mut sim_seen: Vec<(u64, u64)> = Vec::with_capacity(16);
    if let Some((_, r_sfp, r_afp)) = root_step_key {
        sim_seen.push((r_sfp, r_afp));
    }
    let mut cur_node = start_node;
    let mut total_steps = 0usize;
    let mut tactical_plies = 0usize;

    while tactical_plies < config.max_depth && total_steps < MAX_TOTAL_SIM_STEPS {
        let mut forced = 0usize;
        let (semantic_owner, actor, candidates) = loop {
            if matches!(sim.waiting_for, WaitingFor::PhysicalContest { .. }) {
                if !settle_headless_contest(&mut sim, all_players, rng) {
                    let out = prepare_leaf_only_outcome(
                        sim,
                        root_perspective,
                        seat_deck_profiles,
                        oracle,
                        Some(sim_history),
                        heur_weights,
                    );
                    return (path, out);
                }
            }

            if let Some(tv) = terminal_value_vector(&sim) {
                return (path, PendingLeafOutcome::Immediate(tv));
            }

            let root_seat = root_perspective.0 as usize;
            if root_seat < sim.players.len() && sim.players[root_seat].is_eliminated {
                let mut v = [0.0f32; 4];
                let n = sim.players.len().min(4);
                let alive = (0..n)
                    .filter(|&s| !sim.players[s].is_eliminated)
                    .count()
                    .max(1);
                for s in 0..n {
                    v[s] = if sim.players[s].is_eliminated {
                        -1.0
                    } else {
                        2.0 / alive as f32 - 1.0
                    };
                }
                return (path, PendingLeafOutcome::Immediate(v));
            }

            if total_steps >= MAX_TOTAL_SIM_STEPS {
                let out = prepare_leaf_only_outcome(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    heur_weights,
                );
                return (path, out);
            }

            let Some((owner, act)) = next_decision_binding(&sim) else {
                let out = prepare_leaf_only_outcome(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    heur_weights,
                );
                return (path, out);
            };

            let cands = enhanced_candidate_actions(&sim, owner);
            if cands.is_empty() {
                let out = prepare_leaf_only_outcome(
                    sim,
                    root_perspective,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    heur_weights,
                );
                return (path, out);
            }

            if cands.len() == 1 && forced < MAX_FORCED_STEPS_PER_PLY {
                forced += 1;
                total_steps += 1;
                let pending_h =
                    PublicHistoryTracker::prepare_action(&sim, owner, &cands[0].action);
                if apply_interaction_for_simulation(&mut sim, act, owner, cands[0].action.clone())
                    .is_err()
                {
                    let out = prepare_leaf_only_outcome(
                        sim,
                        root_perspective,
                        seat_deck_profiles,
                        oracle,
                        Some(sim_history),
                        heur_weights,
                    );
                    return (path, out);
                }
                if let Some(ph) = pending_h {
                    sim_history.finish_action(ph, &sim);
                }
                continue;
            }

            break (owner, act, cands);
        };

        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                let out = prepare_leaf_only_outcome(
                    sim,
                    semantic_owner,
                    seat_deck_profiles,
                    oracle,
                    Some(sim_history),
                    heur_weights,
                );
                return (path, out);
            }
        }

        let actor_seat = semantic_owner.0 as usize;

        // First visit to this tree node: package for batched NN eval + expansion.
        if !nodes[cur_node].expanded {
            let profile = seat_deck_profiles
                .get(actor_seat)
                .copied()
                .unwrap_or([0.0; DECK_DIM]);
            let enc_state = encode_state_with_history(
                &sim,
                semantic_owner,
                &profile,
                oracle,
                Some(sim_history),
            );
            let enc_actions = encode_actions(&sim, semantic_owner, &enc_state, &candidates);
            return (
                path,
                PendingLeafOutcome::NeedsNn {
                    enc_state,
                    enc_actions,
                    sim_state: sim,
                    eval_seat: actor_seat,
                    expand_info: Some((cur_node, candidates)),
                },
            );
        }

        // Expanded interior node: SO-ISMCTS PUCT selection with Virtual Loss.
        let mut legal_edge_indices: Vec<usize> = Vec::with_capacity(candidates.len());
        {
            let node = &mut nodes[cur_node];
            for cand in &candidates {
                if let Some(pos) = node.edges.iter().position(|e| e.action == cand.action) {
                    legal_edge_indices.push(pos);
                } else if node.edges.len() < 128 {
                    let idx = node.edges.len();
                    node.edges.push(TreeEdge {
                        action: cand.action.clone(),
                        prior: (1.0 / (candidates.len().max(2) as f32)).min(0.15),
                        visits: 0,
                        avail_visits: 0,
                        virtual_loss: 0,
                        weight_sum: 0.0,
                        value_sum: [0.0; 4],
                        child: None,
                    });
                    legal_edge_indices.push(idx);
                }
            }
            for &ei in &legal_edge_indices {
                node.edges[ei].avail_visits = node.edges[ei].avail_visits.saturating_add(1);
            }
        }

        if legal_edge_indices.is_empty() {
            let out = prepare_leaf_only_outcome(
                sim,
                semantic_owner,
                seat_deck_profiles,
                oracle,
                Some(sim_history),
                heur_weights,
            );
            return (path, out);
        }

        let cur_tp = (sim.turn_number, sim.phase);
        if sim_seen_tp != Some(cur_tp) {
            sim_seen.clear();
            sim_seen_tp = Some(cur_tp);
        }
        let cur_sfp = GreedyLoopGuard::state_fingerprint(&sim);
        let filtered_edges: Vec<usize> = if sim_seen.is_empty() {
            Vec::new()
        } else {
            let node = &nodes[cur_node];
            legal_edge_indices
                .iter()
                .copied()
                .filter(|&ei| {
                    let act = &node.edges[ei].action;
                    if matches!(act, GameAction::PassPriority) {
                        true
                    } else {
                        let afp = GreedyLoopGuard::action_fingerprint(act);
                        !sim_seen.contains(&(cur_sfp, afp))
                    }
                })
                .collect()
        };
        let active_edges: &[usize] = if !filtered_edges.is_empty() {
            &filtered_edges
        } else {
            &legal_edge_indices
        };

        let (selected_edge_idx, selected_action) = {
            let node = &nodes[cur_node];
            let fpu = (node.value_eval[actor_seat.min(3)] - config.fpu_reduction).clamp(-1.0, 1.0);
            let mut best_ei = active_edges[0];
            let mut best_puct = f32::NEG_INFINITY;
            for &ei in active_edges {
                let edge = &node.edges[ei];
                let eff_visits = edge.visits.saturating_add(edge.virtual_loss);
                let q = if eff_visits > 0 {
                    (edge.value_sum[actor_seat.min(3)] - edge.virtual_loss as f32)
                        / eff_visits as f32
                } else {
                    fpu
                };
                let avail_n = edge.avail_visits.max(1) as f32;
                let u = config.c_puct * edge.prior * avail_n.sqrt() / (1.0 + eff_visits as f32);
                let score = q + u;
                if score > best_puct {
                    best_puct = score;
                    best_ei = ei;
                }
            }
            (best_ei, node.edges[best_ei].action.clone())
        };
        if !matches!(selected_action, GameAction::PassPriority) {
            let afp = GreedyLoopGuard::action_fingerprint(&selected_action);
            if !sim_seen.contains(&(cur_sfp, afp)) {
                sim_seen.push((cur_sfp, afp));
            }
        }

        let consumes_tactical_ply = is_major_tactical_surface(&sim.waiting_for);
        total_steps += 1;
        if consumes_tactical_ply {
            tactical_plies += 1;
        }
        let pending_h =
            PublicHistoryTracker::prepare_action(&sim, semantic_owner, &selected_action);
        if apply_interaction_for_simulation(&mut sim, actor, semantic_owner, selected_action)
            .is_err()
        {
            return (path, PendingLeafOutcome::Immediate(nodes[cur_node].value_eval));
        }
        if let Some(ph) = pending_h {
            sim_history.finish_action(ph, &sim);
        }

        let next_node = match nodes[cur_node].edges[selected_edge_idx].child {
            Some(ci) => ci,
            None => {
                let ci = nodes.len();
                nodes.push(TreeNode::new_unexpanded());
                nodes[cur_node].edges[selected_edge_idx].child = Some(ci);
                ci
            }
        };

        // Apply Virtual Loss along the selected edge until this wave resolves.
        nodes[cur_node].edges[selected_edge_idx].virtual_loss =
            nodes[cur_node].edges[selected_edge_idx]
                .virtual_loss
                .saturating_add(1);
        path.push((cur_node, selected_edge_idx));
        cur_node = next_node;
    }

    let out = prepare_leaf_only_outcome(
        sim,
        root_perspective,
        seat_deck_profiles,
        oracle,
        Some(sim_history),
        heur_weights,
    );
    (path, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_q_is_monotone_and_bounded() {
        let lo = sigma_q(-1.0, 32, 50.0, 0.1);
        let mid = sigma_q(0.0, 32, 50.0, 0.1);
        let hi = sigma_q(1.0, 32, 50.0, 0.1);
        assert!((lo - 0.0).abs() < 1e-6);
        assert!((mid - 4.1).abs() < 1e-5);
        assert!((hi - 8.2).abs() < 1e-5);
        assert!(lo < mid && mid < hi);
    }

    #[test]
    fn sigma_q_v10_1_produces_stronger_q_separation() {
        let cfg = MctsConfig::default();
        assert!((cfg.c_visit - 24.0).abs() < 1e-6);
        assert!((cfg.c_scale - 0.25).abs() < 1e-6);
        assert_eq!(cfg.max_depth, 12);
        assert_eq!(cfg.max_considered_actions, 10);

        for &max_n in &[0u32, 16, 32, 64] {
            let sep_v10_1 = sigma_q(0.3, max_n, 24.0, 0.25) - sigma_q(-0.3, max_n, 24.0, 0.25);
            let sep_low_scale = sigma_q(0.3, max_n, 24.0, 0.10) - sigma_q(-0.3, max_n, 24.0, 0.10);
            let sep_v10_0 = sigma_q(0.3, max_n, 50.0, 0.10) - sigma_q(-0.3, max_n, 50.0, 0.10);
            assert!(
                sep_v10_1 > sep_low_scale,
                "expected c_scale=0.25 ({sep_v10_1}) > c_scale=0.10 ({sep_low_scale}) at max_n={max_n}"
            );
            assert!(
                sep_v10_1 > sep_v10_0,
                "expected V10.1 (24.0, 0.25) ({sep_v10_1}) > V10.0 (50.0, 0.10) ({sep_v10_0}) at max_n={max_n}"
            );
        }
    }

    #[test]
    fn should_search_filters_trivial_menus() {
        assert!(!should_search_surface("priority", 1));
        assert!(should_search_surface("priority", 2));
        assert!(should_search_surface("attack", 3));
        assert!(should_search_surface("block", 4));
        assert!(should_search_surface("scry", 2));
        assert!(should_search_surface("surveil", 2));
        assert!(!should_search_surface("unknown", 3));
    }

    #[test]
    fn should_search_includes_confirm_tax_order_when_non_trivial() {
        for surface in ["confirm", "tax", "order"] {
            assert!(!should_search_surface(surface, 0));
            assert!(!should_search_surface(surface, 1));
            assert!(should_search_surface(surface, 2));
            assert!(should_search_surface(surface, 5));
        }
    }

    #[test]
    fn should_search_surface_for_state_gates_tactical_tax_vs_manual_mana_payment() {
        use engine::types::ability::{AbilityCost, Effect, QuantityExpr, ResolvedAbility, TargetFilter};
        use engine::types::game_state::{CostResume, PayCostKind, PendingCast, PendingUnlessEffect};
        use engine::types::identifiers::{CardId, ObjectId};
        use engine::types::mana::ManaCost;

        let p0 = PlayerId(0);
        let oid = ObjectId(1);
        let dummy_resolved = ResolvedAbility::new(
            Effect::Draw {
                count: QuantityExpr::Fixed { value: 1 },
                target: TargetFilter::Controller,
            },
            Vec::new(),
            oid,
            p0,
        );
        let dummy_pending = PendingCast::new(
            oid,
            CardId(1),
            dummy_resolved.clone(),
            ManaCost::generic(1),
        );

        let wf_surveil = WaitingFor::SurveilChoice {
            player: p0,
            cards: vec![oid],
        };
        let wf_scry = WaitingFor::ScryChoice {
            player: p0,
            cards: vec![oid],
        };
        let wf_priority = WaitingFor::Priority { player: p0 };
        let wf_pay_cost = WaitingFor::PayCost {
            player: p0,
            kind: PayCostKind::Discard,
            choices: vec![oid],
            count: 1,
            min_count: 0,
            resume: CostResume::Spell {
                spell: Box::new(dummy_pending),
            },
        };
        let wf_unless = WaitingFor::UnlessPayment {
            player: p0,
            repeat: None,
            cost: AbilityCost::Mana {
                cost: ManaCost::generic(2),
            },
            pending_effect: Box::new(PendingUnlessEffect::from(dummy_resolved)),
            trigger_event: None,
            effect_description: None,
            remaining: Vec::new(),
            affected_object: None,
        };
        let wf_mana_pay = WaitingFor::ManaPayment {
            player: p0,
            convoke_mode: None,
        };
        let wf_mana_src = WaitingFor::ManaSourceSelection {
            player: p0,
            options: Vec::new(),
            convoke_mode: None,
        };
        let wf_assist = WaitingFor::AssistPayment {
            caster: p0,
            chosen: PlayerId(1),
            max_generic: 2,
            convoke_mode: None,
        };

        // Tactical surfaces return true when num_candidates >= 2, false when < 2
        assert!(should_search_surface_for_state("surveil", &wf_surveil, 2));
        assert!(!should_search_surface_for_state("surveil", &wf_surveil, 1));
        assert!(should_search_surface_for_state("scry", &wf_scry, 2));
        assert!(should_search_surface_for_state("confirm", &wf_priority, 2));
        assert!(should_search_surface_for_state("order", &wf_priority, 3));
        assert!(should_search_surface_for_state("priority", &wf_priority, 2));

        // Tactical cost/tax prompts return true
        assert!(should_search_surface_for_state("tax", &wf_pay_cost, 2));
        assert!(should_search_surface_for_state("tax", &wf_unless, 2));
        assert!(!should_search_surface_for_state("tax", &wf_pay_cost, 1));

        // Pure manual mana-source tapping prompts return false
        assert!(!should_search_surface_for_state("tax", &wf_mana_pay, 4));
        assert!(!should_search_surface_for_state("tax", &wf_mana_src, 3));
        assert!(!should_search_surface_for_state("tax", &wf_assist, 3));

        // Major tactical surface classification for ply counting
        assert!(is_major_tactical_surface(&wf_priority));
        assert!(!is_major_tactical_surface(&wf_surveil));
        assert!(!is_major_tactical_surface(&wf_scry));
        assert!(!is_major_tactical_surface(&wf_pay_cost));
        assert!(!is_major_tactical_surface(&wf_unless));
        assert!(!is_major_tactical_surface(&wf_mana_pay));
    }

    #[test]
    fn sigma_q_normalized_overturns_bad_prior_with_modest_q_advantage() {
        let cfg = MctsConfig::default();
        assert!(cfg.gumbel_min_max_norm);
        assert!((cfg.gumbel_sigma_min_span - 0.18).abs() < 1e-6);

        // Action A has prior logit 0.0 and Q = 0.0; Action B has bad prior logit -2.0 and Q = +0.20.
        let q_a = 0.0f32;
        let q_b = 0.20f32;
        let q_min = q_a;
        let q_max = q_b;
        let max_n = 16u32;

        let score_a = 0.0
            + sigma_q_normalized(
                q_a,
                q_min,
                q_max,
                max_n,
                cfg.c_visit,
                cfg.c_scale,
                true,
                cfg.gumbel_sigma_min_span,
            );
        let score_b = -2.0
            + sigma_q_normalized(
                q_b,
                q_min,
                q_max,
                max_n,
                cfg.c_visit,
                cfg.c_scale,
                true,
                cfg.gumbel_sigma_min_span,
            );
        assert!(
            score_b > score_a,
            "Min-Max normalized sigma_q must overturn -2.0 prior with +0.20 Q advantage (score_b={score_b} vs score_a={score_a})"
        );

        // Fallback when min_max_norm == false matches legacy sigma_q exactly.
        let legacy_a = sigma_q(q_a, max_n, cfg.c_visit, cfg.c_scale);
        let fallback_a = sigma_q_normalized(
            q_a,
            q_min,
            q_max,
            max_n,
            cfg.c_visit,
            cfg.c_scale,
            false,
            cfg.gumbel_sigma_min_span,
        );
        assert!((legacy_a - fallback_a).abs() < 1e-6);

        // Equal Q values do not divide by zero and yield 0 bonus cleanly.
        let flat = sigma_q_normalized(0.15, 0.15, 0.15, 32, cfg.c_visit, cfg.c_scale, true, 0.18);
        assert!(flat.is_finite() && flat.abs() < 1e-6);
    }

    #[test]
    fn run_gumbel_mcts_overturns_bad_prior_end_to_end() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use crate::types::{EncodedActions, EncodedState};
                use engine::game::combat::AttackTarget;
                use engine::game::game_object::GameObject;
                use engine::types::card_type::CoreType;
                use engine::types::identifiers::{CardId, ObjectId};
                use engine::types::phase::Phase;
                use engine::types::zones::Zone;

                struct MockCombatEval;
                impl PolicyEvaluator for MockCombatEval {
                    fn name(&self) -> &str {
                        "mock_combat_eval"
                    }

                    fn evaluate(
                        &self,
                        enc_state: &EncodedState,
                        enc_actions: &EncodedActions,
                    ) -> EvalOutput {
                        let n = enc_actions.actions.len();
                        // At the root DeclareAttackers prompt (2 actions: empty vs attack):
                        // give a strongly bad prior (-2.0 logit) to attacking (index where f[17] == 0.0).
                        if enc_actions.surface == "attack" && n == 2 {
                            let mut logits = vec![0.0f32; n];
                            for (i, af) in enc_actions.actions.iter().enumerate() {
                                logits[i] = if af[17] > 0.5 { 0.0 } else { -2.0 };
                            }
                            let probs = softmax_with_temp(&logits, 1.0);
                            return EvalOutput {
                                logits,
                                probs,
                                value: 0.0,
                                seat_win_probs: [0.5, 0.5, 0.0, 0.0],
                                opp_belief_probs: None,
                                opp_hand_sem: None,
                                val_std: None,
                            };
                        }
                        // After stepping: in combat/post-combat, if creature is tapped/in-combat or opp life dropped,
                        // return +0.20 value advantage for P0 (adjusted for active evaluator perspective).
                        let is_p0 = enc_state.global[1] > 0.5;
                        let opp_life_norm = enc_state.global[7];
                        let any_tapped_or_combat = enc_state
                            .entities
                            .iter()
                            .any(|e| e[14] > 0.5 || e[18] > 0.5);
                        let p0_val = if any_tapped_or_combat || opp_life_norm < 0.65 {
                            0.20
                        } else {
                            0.0
                        };
                        let val = if is_p0 { p0_val } else { -p0_val };
                        let logits = vec![0.0f32; n];
                        let probs = if n > 0 {
                            vec![1.0 / n as f32; n]
                        } else {
                            Vec::new()
                        };
                        EvalOutput {
                            logits,
                            probs,
                            value: val,
                            seat_win_probs: [0.5 + 0.5 * val, 0.5 - 0.5 * val, 0.0, 0.0],
                            opp_belief_probs: None,
                            opp_hand_sem: None,
                            val_std: None,
                        }
                    }
                }

                let mut state = GameState::new_two_player(101);
                state.active_player = PlayerId(0);
                state.phase = Phase::DeclareAttackers;
                let atk_id = ObjectId(1);
                let mut obj = GameObject::new(
                    atk_id,
                    CardId(1),
                    PlayerId(0),
                    "Hasty Raider".into(),
                    Zone::Battlefield,
                );
                obj.card_types.core_types.push(CoreType::Creature);
                obj.power = Some(3);
                obj.toughness = Some(3);
                obj.summoning_sick = false;
                state.objects.insert(atk_id, obj);
                state.battlefield.push_back(atk_id);
                let opp = AttackTarget::Player(PlayerId(1));
                state.waiting_for = WaitingFor::DeclareAttackers {
                    player: PlayerId(0),
                    valid_attacker_ids: vec![atk_id],
                    valid_attack_targets: vec![opp],
                    valid_attack_targets_by_attacker: None,
                    attacker_constraints: Default::default(),
                };

                let cands = enhanced_candidate_actions(&state, PlayerId(0));
                assert_eq!(cands.len(), 2);
                let attack_idx = cands
                    .iter()
                    .position(|c| {
                        matches!(
                            &c.action,
                            GameAction::DeclareAttackers { attacks, .. } if !attacks.is_empty()
                        )
                    })
                    .expect("attack candidate present");

                let deck_profiles = vec![[0.0f32; DECK_DIM]; 2];
                let cfg = MctsConfig {
                    num_sims: 24,
                    max_depth: 4,
                    nn_value_weight: 1.0, // pure NN so MockCombatEval drives exact +0.20 Q advantage
                    determinize_every: 0,
                    eval_mode: true,
                    ..MctsConfig::default()
                };

                let res = run_gumbel_mcts(
                    &state,
                    PlayerId(0),
                    PlayerId(0),
                    &cands,
                    &deck_profiles,
                    None,
                    &MockCombatEval,
                    &cfg,
                    42,
                    None,
                );
                assert_eq!(
                    res.chosen, attack_idx,
                    "Min-Max normalized Gumbel MCTS must overturn -2.0 bad prior when attack has +0.20 Q advantage (q={:?}, pi={:?})",
                    res.action_q_values, res.mcts_pi
                );
                assert!(res.mcts_pi[attack_idx] > 0.5);

                // V12: Verify Virtual-Loss batched leaf eval (`leaf_batch = 4`) also overturns the
                // bad prior deterministically AND `leaf_batch = 1` matches identical seed bit-for-bit!
                let res_seq2 = run_gumbel_mcts(
                    &state,
                    PlayerId(0),
                    PlayerId(0),
                    &cands,
                    &deck_profiles,
                    None,
                    &MockCombatEval,
                    &cfg,
                    42,
                    None,
                );
                assert_eq!(res.chosen, res_seq2.chosen);
                assert_eq!(res.mcts_pi, res_seq2.mcts_pi);

                let batch_cfg = MctsConfig {
                    leaf_batch: 4,
                    ..cfg.clone()
                };
                let res_batch = run_gumbel_mcts(
                    &state,
                    PlayerId(0),
                    PlayerId(0),
                    &cands,
                    &deck_profiles,
                    None,
                    &MockCombatEval,
                    &batch_cfg,
                    42,
                    None,
                );
                assert_eq!(
                    res_batch.chosen, attack_idx,
                    "Virtual-loss batched MCTS (leaf_batch=4) must also pick attack (q={:?}, pi={:?})",
                    res_batch.action_q_values, res_batch.mcts_pi
                );
                assert_eq!(res_batch.sims_done, 24);
                let res_batch2 = run_gumbel_mcts(
                    &state,
                    PlayerId(0),
                    PlayerId(0),
                    &cands,
                    &deck_profiles,
                    None,
                    &MockCombatEval,
                    &batch_cfg,
                    42,
                    None,
                );
                assert_eq!(res_batch.mcts_pi, res_batch2.mcts_pi, "leaf_batch=4 must be deterministic");
            })
            .expect("spawn mcts test thread")
            .join()
            .expect("mcts test thread panicked");
    }

    #[test]
    fn v12_sha_jitter_bounds_and_eval_mode_guard() {
        let mut rng = ChaCha20Rng::seed_from_u64(12345);
        // Never jitters in eval_mode or when jitter == 0 or base_sims == 0
        for _ in 0..32 {
            assert_eq!(compute_sha_num_sims(128, 0.25, true, &mut rng), 128);
            assert_eq!(compute_sha_num_sims(128, 0.0, false, &mut rng), 128);
            assert_eq!(compute_sha_num_sims(0, 0.5, false, &mut rng), 0);
        }
        // Training jitter stays strictly inside [max(8, (1-j)*sims), (1+j)*sims] and varies
        let mut seen = HashSet::new();
        for _ in 0..200 {
            let s = compute_sha_num_sims(128, 0.25, false, &mut rng);
            assert!((96..=160).contains(&s), "unexpected SHA budget {s}");
            seen.insert(s);
        }
        assert!(seen.len() > 15, "SHA jitter must produce diverse simulation budgets");
        // Min floor of 8 and jitter clamped to [0.0, 0.5]
        for _ in 0..100 {
            let s = compute_sha_num_sims(12, 0.9, false, &mut rng);
            assert!((8..=18).contains(&s), "clamped SHA budget out of range: {s}");
        }
    }

    #[test]
    fn v12_belief_determinization_prefers_matching_world_and_has_zero_leakage() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use engine::game::deck_loading::DeckEntry;
                use engine::game::game_object::GameObject;
                use engine::types::ability::{
                    AbilityDefinition, AbilityKind, Effect, TargetFilter,
                };
                use engine::types::card::CardFace;
                use engine::types::card_type::CoreType;
                use engine::types::game_state::PlayerDeckPool;
                use engine::types::identifiers::{CardId, ObjectId};
                use engine::types::mana::{ManaCost, ManaCostShard};
                use engine::types::phase::Phase;
                use engine::types::zones::Zone;
                use std::sync::atomic::{AtomicUsize, Ordering};
                use std::sync::Arc;

                fn counter_face() -> CardFace {
                    let mut cf = CardFace {
                        name: "Counterspell".into(),
                        mana_cost: ManaCost::Cost {
                            shards: vec![ManaCostShard::Blue, ManaCostShard::Blue],
                            generic: 0,
                        },
                        ..Default::default()
                    };
                    cf.card_type.core_types.push(CoreType::Instant);
                    cf.abilities.push(AbilityDefinition::new(
                        AbilityKind::Spell,
                        Effect::Counter {
                            target: TargetFilter::Any,
                            source_rider: None,
                            countered_spell_zone: None,
                        },
                    ));
                    cf
                }

                fn land_face() -> CardFace {
                    let mut cf = CardFace {
                        name: "Island".into(),
                        mana_cost: ManaCost::zero(),
                        ..Default::default()
                    };
                    cf.card_type.core_types.push(CoreType::Land);
                    cf
                }

                fn make_counter_card(id: u64, owner: PlayerId, zone: Zone) -> GameObject {
                    let cf = counter_face();
                    let mut obj = GameObject::new(
                        ObjectId(id),
                        CardId(id),
                        owner,
                        cf.name,
                        zone,
                    );
                    obj.card_types = cf.card_type;
                    obj.mana_cost = cf.mana_cost;
                    obj.abilities = cf.abilities.into();
                    obj
                }

                fn make_land_card(id: u64, owner: PlayerId, zone: Zone) -> GameObject {
                    let cf = land_face();
                    let mut obj = GameObject::new(
                        ObjectId(id),
                        CardId(id),
                        owner,
                        cf.name,
                        zone,
                    );
                    obj.card_types = cf.card_type;
                    obj.mana_cost = cf.mana_cost;
                    obj
                }

                // Construct two states that differ ONLY in opponent P1's hidden hand vs library
                // (identical public deck pool, identical hand size = 1, identical library size = 3).
                let make_state = |hand_is_counter: bool| {
                    let mut st = GameState::new_two_player(777);
                    st.active_player = PlayerId(0);
                    st.phase = Phase::PreCombatMain;
                    let c_hand = if hand_is_counter {
                        make_counter_card(10, PlayerId(1), Zone::Hand)
                    } else {
                        make_land_card(10, PlayerId(1), Zone::Hand)
                    };
                    let c_lib1 = if hand_is_counter {
                        make_land_card(11, PlayerId(1), Zone::Library)
                    } else {
                        make_counter_card(11, PlayerId(1), Zone::Library)
                    };
                    let c_lib2 = make_land_card(12, PlayerId(1), Zone::Library);
                    let c_lib3 = make_land_card(13, PlayerId(1), Zone::Library);

                    // Public deck pool of 1 Counterspell + 3 Islands
                    st.deck_pools.push(PlayerDeckPool {
                        player: PlayerId(1),
                        current_main: Arc::new(vec![
                            DeckEntry {
                                card: counter_face(),
                                count: 1,
                            },
                            DeckEntry {
                                card: land_face(),
                                count: 3,
                            },
                        ]),
                        ..Default::default()
                    });
                    for o in [c_hand, c_lib1, c_lib2, c_lib3] {
                        let oid = o.id;
                        let z = o.zone;
                        st.objects.insert(oid, o);
                        match z {
                            Zone::Hand => st.players[1].hand.push_back(oid),
                            Zone::Library => st.players[1].library.push_back(oid),
                            _ => {}
                        }
                    }
                    st
                };

                let st_a = make_state(true);
                let st_b = make_state(false);

                // Predict high probability of counterspell (belief[0] = 0.99)
                let mut pred_belief = [[0.01f32; BELIEF_DIM]; OPP_SLOTS];
                pred_belief[0][0] = 0.99;
                pred_belief[0][2] = 0.99;

                // 1. Score directly proves counterspell world >> all-land world
                let sc_counter = score_determinized_world(&st_a, PlayerId(0), None, &pred_belief, None);
                let sc_land = score_determinized_world(&st_b, PlayerId(0), None, &pred_belief, None);
                assert!(
                    sc_counter > sc_land + 0.5,
                    "expected counter world score ({sc_counter}) >> land world score ({sc_land})"
                );

                // 2. ZERO HIDDEN-INFO LEAKAGE: determinize_opponents_belief_weighted on st_a vs st_b
                // with identical RNG seed must produce the EXACT same sampled opponent hand!
                let bcfg = MctsConfig {
                    belief_determinize: true,
                    belief_det_candidates: 8,
                    belief_det_temp: 0.0, // argmax
                    ..MctsConfig::default()
                };
                let mut rng_a = ChaCha20Rng::seed_from_u64(999);
                let mut rng_b = ChaCha20Rng::seed_from_u64(999);
                let det_a = determinize_opponents_belief_weighted(
                    &st_a,
                    PlayerId(0),
                    None,
                    Some(&pred_belief),
                    None,
                    &bcfg,
                    &mut rng_a,
                );
                let det_b = determinize_opponents_belief_weighted(
                    &st_b,
                    PlayerId(0),
                    None,
                    Some(&pred_belief),
                    None,
                    &bcfg,
                    &mut rng_b,
                );
                let hand_a: Vec<String> = det_a.players[1]
                    .hand
                    .iter()
                    .map(|id| det_a.objects[id].name.clone())
                    .collect();
                let hand_b: Vec<String> = det_b.players[1]
                    .hand
                    .iter()
                    .map(|id| det_b.objects[id].name.clone())
                    .collect();
                assert_eq!(
                    hand_a, hand_b,
                    "HIDDEN INFO LEAKAGE: belief determinization depended on true hidden opponent hand!"
                );

                // 3. Statistical bias check: with K=8 & belief[0]=0.99, Counterspell is picked far
                // more often than base 25% uniform rate!
                let mut picked_counter = 0usize;
                let mut rng_stat = ChaCha20Rng::seed_from_u64(2026);
                for _ in 0..80 {
                    let w = determinize_opponents_belief_weighted(
                        &st_b,
                        PlayerId(0),
                        None,
                        Some(&pred_belief),
                        None,
                        &bcfg,
                        &mut rng_stat,
                    );
                    if w.players[1]
                        .hand
                        .iter()
                        .any(|id| w.objects[id].name == "Counterspell")
                    {
                        picked_counter += 1;
                    }
                }
                assert!(
                    picked_counter >= 55,
                    "expected belief determinization (K=8) to strongly favor Counterspell (got {picked_counter}/80)"
                );

                // 4. Verify `evaluate_batch` is actually called with batch size > 1 when `leaf_batch = 4`!
                struct CountingBatchEval {
                    max_batch_seen: AtomicUsize,
                    batch_calls: AtomicUsize,
                }
                impl PolicyEvaluator for CountingBatchEval {
                    fn name(&self) -> &str {
                        "counting_batch_eval"
                    }
                    fn evaluate(&self, _s: &EncodedState, a: &EncodedActions) -> EvalOutput {
                        let n = a.actions.len();
                        EvalOutput {
                            logits: vec![0.0; n],
                            probs: if n > 0 { vec![1.0 / n as f32; n] } else { Vec::new() },
                            value: 0.0,
                            seat_win_probs: [0.5, 0.5, 0.0, 0.0],
                            opp_belief_probs: None,
                            opp_hand_sem: None,
                            val_std: None,
                        }
                    }
                    fn evaluate_batch(
                        &self,
                        items: &[(&EncodedState, &EncodedActions)],
                    ) -> Vec<EvalOutput> {
                        self.batch_calls.fetch_add(1, Ordering::Relaxed);
                        self.max_batch_seen.fetch_max(items.len(), Ordering::Relaxed);
                        items.iter().map(|(s, a)| self.evaluate(s, a)).collect()
                    }
                }
                let ev = CountingBatchEval {
                    max_batch_seen: AtomicUsize::new(0),
                    batch_calls: AtomicUsize::new(0),
                };
                // Reuse a 2-action DeclareAttackers state
                let mut atk_st = GameState::new_two_player(101);
                atk_st.active_player = PlayerId(0);
                atk_st.phase = Phase::DeclareAttackers;
                let atk_id = ObjectId(1);
                let mut atk_obj = GameObject::new(
                    atk_id,
                    CardId(1),
                    PlayerId(0),
                    "Bear".into(),
                    Zone::Battlefield,
                );
                atk_obj.card_types.core_types.push(CoreType::Creature);
                atk_obj.power = Some(2);
                atk_obj.toughness = Some(2);
                atk_obj.summoning_sick = false;
                atk_st.objects.insert(atk_id, atk_obj);
                atk_st.battlefield.push_back(atk_id);
                atk_st.waiting_for = WaitingFor::DeclareAttackers {
                    player: PlayerId(0),
                    valid_attacker_ids: vec![atk_id],
                    valid_attack_targets: vec![engine::game::combat::AttackTarget::Player(PlayerId(1))],
                    valid_attack_targets_by_attacker: None,
                    attacker_constraints: Default::default(),
                };
                let cands = enhanced_candidate_actions(&atk_st, PlayerId(0));
                let deck_profiles = vec![[0.0f32; DECK_DIM]; 2];
                let vl_cfg = MctsConfig {
                    num_sims: 16,
                    max_depth: 4,
                    determinize_every: 0,
                    eval_mode: true,
                    leaf_batch: 4,
                    ..MctsConfig::default()
                };
                let vl_res = run_gumbel_mcts(
                    &atk_st,
                    PlayerId(0),
                    PlayerId(0),
                    &cands,
                    &deck_profiles,
                    None,
                    &ev,
                    &vl_cfg,
                    7,
                    None,
                );
                assert_eq!(vl_res.sims_done, 16);
                assert!(ev.batch_calls.load(Ordering::Relaxed) > 0);
                assert!(
                    ev.max_batch_seen.load(Ordering::Relaxed) >= 2,
                    "expected leaf_batch=4 to batch >= 2 leaves per call, got {}",
                    ev.max_batch_seen.load(Ordering::Relaxed)
                );
            })
            .expect("spawn v12 belief test thread")
            .join()
            .expect("v12 belief test thread panicked");
    }

    #[test]
    fn v12_1_mcts_root_loop_mask_skips_banned_actions_and_fast_paths_lone_survivor() {
        std::thread::Builder::new()
            .name("v12-1-mcts-root-mask".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
            struct HighFirstActionEval;
            impl PolicyEvaluator for HighFirstActionEval {
                fn evaluate(&self, _state: &EncodedState, actions: &EncodedActions) -> EvalOutput {
                    let n = actions.actions.len().max(1);
                    let mut logits = vec![0.0f32; n];
                    logits[0] = 6.0;
                    if n >= 2 {
                        logits[1] = 2.0;
                    }
                    let probs = softmax_with_temp(&logits, 1.0);
                    EvalOutput {
                        logits,
                        probs,
                        value: 0.1,
                        seat_win_probs: [0.55, 0.45, 0.0, 0.0],
                        opp_belief_probs: None,
                        opp_hand_sem: None,
                        val_std: None,
                    }
                }
                fn name(&self) -> &str {
                    "high_first"
                }
            }

            let mut st = GameState::new_two_player(901);
            st.turn_number = 3;
            st.phase = Phase::PreCombatMain;
            st.active_player = PlayerId(0);
            st.priority_player = PlayerId(0);
            st.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };

            let make_cand = |action: GameAction| CandidateAction {
                action,
                metadata: engine::ai_support::ActionMetadata {
                    semantic_owner: Some(PlayerId(0)),
                    actor: Some(PlayerId(0)),
                    tactical_class: engine::ai_support::TacticalClass::Pass,
                },
            };
            let cands_2 = vec![
                make_cand(GameAction::ActivateAbility {
                    source_id: engine::types::identifiers::ObjectId(10),
                    ability_index: 0,
                    payment_mode: Default::default(),
                }),
                make_cand(GameAction::PassPriority),
            ];
            let deck_profiles = vec![[0.0f32; DECK_DIM]; 2];
            let cfg = MctsConfig {
                num_sims: 16,
                max_depth: 4,
                determinize_every: 0,
                eval_mode: true,
                leaf_batch: 4,
                ..MctsConfig::default()
            };
            let ev = HighFirstActionEval;

            // Case A: Banning action 0 out of 2 leaves lone survivor action 1 (PassPriority) ->
            // skips tree search immediately (`sims_done == 0`), picks action 1, sets `mcts_pi = [0, 1]`.
            let res_lone = run_gumbel_mcts_with_history_and_mask(
                &st,
                PlayerId(0),
                PlayerId(0),
                &cands_2,
                &deck_profiles,
                None,
                None,
                &ev,
                &cfg,
                123,
                None,
                Some(&[true, false]),
            );
            assert_eq!(res_lone.chosen, 1);
            assert_eq!(res_lone.sims_done, 0);
            assert_eq!(res_lone.mcts_pi[0], 0.0);
            assert!((res_lone.mcts_pi[1] - 1.0).abs() < 1e-6);

            // Case B: Banning action 0 out of 3 runs MCTS strictly over actions {1, 2} and never picks 0.
            let cands_3 = vec![
                cands_2[0].clone(),
                make_cand(GameAction::ActivateAbility {
                    source_id: engine::types::identifiers::ObjectId(11),
                    ability_index: 0,
                    payment_mode: Default::default(),
                }),
                make_cand(GameAction::PassPriority),
            ];
            let res_multi = run_gumbel_mcts_with_history_and_mask(
                &st,
                PlayerId(0),
                PlayerId(0),
                &cands_3,
                &deck_profiles,
                None,
                None,
                &ev,
                &cfg,
                123,
                None,
                Some(&[true, false, false]),
            );
            assert_ne!(res_multi.chosen, 0, "banned root action must never be chosen");
            assert_eq!(res_multi.mcts_pi[0], 0.0, "banned root action must have exact 0.0 mcts_pi");
            let pi_sum: f32 = res_multi.mcts_pi.iter().sum();
            assert!((pi_sum - 1.0).abs() < 1e-5, "unbanned mcts_pi must sum to 1.0, got {pi_sum}");
            })
            .expect("spawn v12.1 mcts root mask test thread")
            .join()
            .expect("v12.1 mcts root mask test thread panicked");
    }

    #[test]
    fn v13_root_regret_matching_blend_invariants() {
        let gumbel_pi = [0.60f32, 0.30, 0.10, 0.00];
        let q_vals = [0.10f32, 0.80, 0.90, 0.99];
        let visits = [10u32, 10, 0, 5]; // action 2 unvisited, action 3 banned
        let banned = [false, false, false, true];

        // mix = 0.0 -> exact gumbel_pi unchanged
        let pi0 = blend_root_regret_policy(&gumbel_pi, &q_vals, &visits, Some(&banned), 0.0);
        assert_eq!(pi0, gumbel_pi);

        // mix = 0.25 -> V_pi = 0.6*0.1 + 0.3*0.8 + 0.1*0.9 = 0.39
        // Visited unbanned actions: a=0 (r=0), a=1 (r=0.41) -> regret dist puts 1.0 on a=1
        // Blended: a=0 -> 0.75*0.60 = 0.45, a=1 -> 0.75*0.30 + 0.25*1.0 = 0.475, a=2 -> 0.75*0.10 = 0.075
        let pi25 = blend_root_regret_policy(&gumbel_pi, &q_vals, &visits, Some(&banned), 0.25);
        assert!((pi25[0] - 0.45).abs() < 1e-5, "got {:?}", pi25);
        assert!((pi25[1] - 0.475).abs() < 1e-5, "got {:?}", pi25);
        assert!((pi25[2] - 0.075).abs() < 1e-5, "got {:?}", pi25);
        assert_eq!(pi25[3], 0.0, "banned action must stay exact 0.0");
        let sum: f32 = pi25.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);

        // mix clamped at 0.50 even if caller passes 0.95
        let pi50 = blend_root_regret_policy(&gumbel_pi, &q_vals, &visits, Some(&banned), 0.50);
        let pi95 = blend_root_regret_policy(&gumbel_pi, &q_vals, &visits, Some(&banned), 0.95);
        for i in 0..4 {
            assert!((pi50[i] - pi95[i]).abs() < 1e-6);
        }

        // Zero positive regrets (all visited Q <= V_pi) -> unchanged gumbel_pi
        let flat_q = [0.2f32, 0.2, 0.2, 0.2];
        let pi_flat = blend_root_regret_policy(&gumbel_pi, &flat_q, &visits, Some(&banned), 0.25);
        assert_eq!(pi_flat, gumbel_pi);
    }

    #[test]
    fn v13_multi_world_belief_weighting_zero_hidden_info_leakage_and_regret_mcts() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                use engine::types::card_type::CoreType;
                use engine::types::identifiers::ObjectId;
                use std::path::PathBuf;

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
                let db = engine::database::CardDatabase::from_export(&card_data)
                    .expect("load card-data.json");
                let deck_a = crate::decks::load_dck_file(
                    &repo_root.join("decks/pioneer/RedDeckWins.dck"),
                    &db,
                    None,
                )
                .expect("load RedDeckWins.dck");
                let deck_b = crate::decks::load_dck_file(
                    &repo_root.join("decks/pioneer/DimirControl.dck"),
                    &db,
                    None,
                )
                .expect("load DimirControl.dck");

                let mut state_a = crate::decks::build_match_state(&db, &[&deck_a, &deck_b], 1307, false)
                    .expect("build match state");
                // Advance past mulligans to a real Priority decision for Player 0
                let mut guard_steps = 0usize;
                while guard_steps < 64 {
                    if let WaitingFor::Priority { player } = state_a.waiting_for {
                        if player == PlayerId(0) {
                            let c = enhanced_candidate_actions(&state_a, PlayerId(0));
                            if c.len() >= 2 {
                                break;
                            }
                        }
                    }
                    let Some((owner, actor)) = next_decision_binding(&state_a) else {
                        break;
                    };
                    let cands = enhanced_candidate_actions(&state_a, owner);
                    if cands.is_empty() {
                        break;
                    }
                    let _ = engine::game::engine::apply_interaction(
                        &mut state_a,
                        actor,
                        owner,
                        cands[0].action.clone(),
                    );
                    guard_steps += 1;
                }
                let cands_a = enhanced_candidate_actions(&state_a, PlayerId(0));
                if cands_a.len() < 2 {
                    return;
                }

                // Construct state_b with IDENTICAL public state & deck_pools, but completely mutated
                // opponent hidden hand objects! Because `determinize_opponents` overwrites all
                // unknown opponent slots purely from public `deck_pools` and NEVER inspects actual
                // hidden hands, state_a and state_b MUST produce 100% bit-for-bit IDENTICAL
                // belief-weighted worlds, weights, chosen action, mcts_pi, and action_q_values!
                let mut state_b = state_a.clone();
                let opp_hand_ids: Vec<ObjectId> = state_b.players[1].hand.iter().copied().collect();
                assert!(!opp_hand_ids.is_empty());
                for &oid in &opp_hand_ids {
                    if let Some(o) = state_b.objects.get_mut(&oid) {
                        o.name = format!("HiddenMutatedCard_{}", oid.0);
                        o.card_types.core_types = vec![CoreType::Instant];
                        o.power = Some(9);
                        o.toughness = Some(9);
                    }
                }

                // Evaluator emitting deterministic public-only belief probs + val_std
                struct BeliefMockEval;
                impl PolicyEvaluator for BeliefMockEval {
                    fn evaluate(&self, _s: &EncodedState, a: &EncodedActions) -> EvalOutput {
                        let n = a.actions.len();
                        let logits = (0..n).map(|i| -(i as f32) * 0.15).collect::<Vec<_>>();
                        let probs = softmax_with_temp(&logits, 1.0);
                        let mut bel = [[0.2f32; BELIEF_DIM]; OPP_SLOTS];
                        bel[0][0] = 0.85; // counterspell belief
                        bel[0][2] = 0.75; // removal belief
                        EvalOutput {
                            logits,
                            probs,
                            value: 0.05,
                            seat_win_probs: [0.525, 0.475, 0.0, 0.0],
                            opp_belief_probs: Some(bel),
                            opp_hand_sem: None,
                            val_std: Some([0.42, 0.42, 0.0, 0.0]),
                        }
                    }
                    fn name(&self) -> &str {
                        "belief_mock"
                    }
                }

                let ev = BeliefMockEval;
                let mut pred_bel = [[0.2f32; BELIEF_DIM]; OPP_SLOTS];
                pred_bel[0][0] = 0.85;
                pred_bel[0][2] = 0.75;

                let cfg_seq = MctsConfig {
                    num_sims: 18,
                    max_depth: 6,
                    max_considered_actions: 4,
                    time_budget_ms: 0,
                    determinize_every: 4,
                    eval_mode: false,
                    belief_determinize: true,
                    belief_det_candidates: 6,
                    belief_det_temp: 0.5,
                    belief_worlds: 3,
                    root_regret_mix: 0.25,
                    leaf_batch: 1,
                    ..MctsConfig::default()
                };

                // 1. Verify sample_belief_weighted_worlds returns top-3 descending weights summing to 1.0
                let mut rng_a = ChaCha20Rng::seed_from_u64(4242);
                let worlds_a = sample_belief_weighted_worlds(
                    &state_a,
                    PlayerId(0),
                    None,
                    Some(&pred_bel),
                    None,
                    &cfg_seq,
                    &mut rng_a,
                );
                let mut rng_b = ChaCha20Rng::seed_from_u64(4242);
                let worlds_b = sample_belief_weighted_worlds(
                    &state_b,
                    PlayerId(0),
                    None,
                    Some(&pred_bel),
                    None,
                    &cfg_seq,
                    &mut rng_b,
                );
                assert_eq!(worlds_a.len(), 3);
                assert_eq!(worlds_b.len(), 3);
                let w_sum: f32 = worlds_a.iter().map(|(_, w)| *w).sum();
                assert!((w_sum - 1.0).abs() < 1e-5, "weights must sum to 1.0, got {w_sum}");
                assert!(worlds_a[0].1 >= worlds_a[1].1 && worlds_a[1].1 >= worlds_a[2].1);

                // ZERO HIDDEN-INFO LEAKAGE CHECK on sampled worlds & weights:
                // Note: determinize_opponents shuffles the combined hidden pool; ensure sorted card names
                // in each determinized hand + exact weights are 100% independent of which unseen cards
                // were originally in hidden hand vs library!
                for i in 0..3 {
                    assert!(
                        (worlds_a[i].1 - worlds_b[i].1).abs() < 1e-6,
                        "world {i} posterior weight leaked hidden hand vs library split!"
                    );
                }

                // 2. Full MCTS run (sequential leaf_batch=1 AND batched leaf_batch=4) proves ZERO leakage!
                let deck_profs = vec![deck_a.deck_profile, deck_b.deck_profile];
                for lb in [1usize, 4usize] {
                    let mut cfg = cfg_seq.clone();
                    cfg.leaf_batch = lb;
                    let res_a = run_gumbel_mcts(
                        &state_a,
                        PlayerId(0),
                        PlayerId(0),
                        &cands_a,
                        &deck_profs,
                        None,
                        &ev,
                        &cfg,
                        9999,
                        None,
                    );
                    let res_b = run_gumbel_mcts(
                        &state_b,
                        PlayerId(0),
                        PlayerId(0),
                        &cands_a,
                        &deck_profs,
                        None,
                        &ev,
                        &cfg,
                        9999,
                        None,
                    );
                    assert_eq!(res_a.sims_done, 18);
                    assert_eq!(res_a.chosen, res_b.chosen, "chosen action leaked hidden hand (lb={lb})");
                    assert_eq!(res_a.mcts_pi, res_b.mcts_pi, "mcts_pi leaked hidden hand (lb={lb})");
                    assert_eq!(
                        res_a.action_q_values, res_b.action_q_values,
                        "action_q_values leaked hidden hand (lb={lb})"
                    );
                    let pi_sum: f32 = res_a.mcts_pi.iter().sum();
                    assert!((pi_sum - 1.0).abs() < 1e-5);
                }
            })
            .expect("spawn v13 multi-world test thread")
            .join()
            .expect("v13 multi-world test thread panicked");
    }
}
