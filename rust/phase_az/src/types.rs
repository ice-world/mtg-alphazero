//! Shared V9/V10 data contracts between `phase-az` Rust engine bridge and Python `mtg_alphazero`.
//!
//! All feature dimensions MUST stay strictly aligned with `src/mtg_alphazero/features.py`
//! and `src/mtg_alphazero/model.py` (`AlphaZeroV5TransformerNet` V9 schema).

use serde::{Deserialize, Serialize};

pub const GLOBAL_DIM: usize = 52;
pub const OPP_SLOTS: usize = 3;
pub const OPP_DIM: usize = 30;
pub const MAX_ENTITIES: usize = 64;
pub const ENTITY_DIM: usize = 82;
pub const DECK_DIM: usize = 56;
pub const ACTION_DIM: usize = 62;
pub const BELIEF_DIM: usize = 10;
pub const DECK_BELIEF_DIM: usize = 56;
pub const HAND_SEM_DIM: usize = 32;
pub const ORACLE_PRIV_DIM: usize = 52;
pub const AUX_DELTA_DIM: usize = 8;
pub const HISTORY_LEN: usize = 8;
pub const MAX_HISTORY_LEN: usize = 32;
pub const HISTORY_DIM: usize = 16;
pub const OPP_HAND_MAX_TOKENS: usize = 7;
pub const OPP_HAND_TOKEN_DIM: usize = 36;

/// Strictly player-visible encoded observation (NEVER includes opponent hidden hands or library order).
#[derive(Debug, Clone)]
pub struct EncodedState {
    pub global: [f32; GLOBAL_DIM],
    pub opponents: [[f32; OPP_DIM]; OPP_SLOTS],
    pub seat_alive: [f32; 4],
    pub self_deck: [f32; DECK_DIM],
    /// Up to `MAX_ENTITIES` visible objects (always >= 1 row; zero-padded dummy row if board/hand empty).
    pub entities: Vec<[f32; ENTITY_DIM]>,
    /// True mask for valid entity slots (`entities.len()` elements).
    pub entity_mask: Vec<f32>,
    /// Mapping from engine ObjectId (`u64`) to entity row index (`0..entities.len()`) for target linking.
    pub entity_object_ids: Vec<u64>,
    /// Up to `MAX_HISTORY_LEN` (32) recent publicly visible non-pass events (always >= 1 row; 1 zero
    /// dummy row if empty, newest-first: index `0` = most recent public event).
    pub history: Vec<[f32; HISTORY_DIM]>,
    /// Mask for valid history slots (`history.len()` elements: `1.0` valid, `0.0` dummy/pad).
    pub history_mask: Vec<f32>,
}

/// Encoded legal candidate actions for a single decision point.
#[derive(Debug, Clone)]
pub struct EncodedActions {
    pub actions: Vec<[f32; ACTION_DIM]>,
    pub offsets: Vec<f32>,
    pub target_seats: Vec<i64>,
    pub target_entities: Vec<i64>,
    pub group_ids: Vec<i64>,
    pub surface: &'static str,
}

/// Training-only privileged opponent labels (logged strictly for offline Oracle Critic / Belief training;
/// NEVER fed into `PolicyEvaluator` inference).
#[derive(Debug, Clone)]
pub struct PrivilegedLabels {
    pub opp_belief: [[f32; BELIEF_DIM]; OPP_SLOTS],
    pub opp_deck_target: [[f32; DECK_BELIEF_DIM]; OPP_SLOTS],
    pub opp_hand_sem_target: [[f32; HAND_SEM_DIM]; OPP_SLOTS],
    pub opp_oracle_priv: [[f32; ORACLE_PRIV_DIM]; OPP_SLOTS],
    /// V13 TRAIN-ONLY token-level privileged opponent hidden hand encoding:
    /// `OPP_SLOTS` (3) slots, each holding `0..=OPP_HAND_MAX_TOKENS` (7) card tokens of width
    /// `OPP_HAND_TOKEN_DIM` (36 = 32d Dense32 BGE oracle emb + 4d card stats).
    /// NEVER fed into `PolicyEvaluator` inference or MCTS!
    pub opp_hand_tokens: Vec<Vec<[f32; OPP_HAND_TOKEN_DIM]>>,
}

impl Default for PrivilegedLabels {
    fn default() -> Self {
        Self {
            opp_belief: [[0.0; BELIEF_DIM]; OPP_SLOTS],
            opp_deck_target: [[0.0; DECK_BELIEF_DIM]; OPP_SLOTS],
            opp_hand_sem_target: [[0.0; HAND_SEM_DIM]; OPP_SLOTS],
            opp_oracle_priv: [[0.0; ORACLE_PRIV_DIM]; OPP_SLOTS],
            opp_hand_tokens: vec![Vec::new(); OPP_SLOTS],
        }
    }
}

/// Neural network evaluation output for a single state + legal action menu.
#[derive(Debug, Clone)]
pub struct EvalOutput {
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub value: f32,
    pub seat_win_probs: [f32; 4],
    /// Optional V12 neural opponent 10d tactical hand belief probabilities (`[OPP_SLOTS][BELIEF_DIM]`).
    /// Always `None` for legacy V9/V10/V11 ONNX bundles without belief outputs.
    pub opp_belief_probs: Option<[[f32; BELIEF_DIM]; OPP_SLOTS]>,
    /// Optional V12 neural opponent 32d hand semantic centroids (`[OPP_SLOTS][HAND_SEM_DIM]`).
    /// Always `None` for legacy V9/V10/V11 ONNX bundles without belief outputs.
    pub opp_hand_sem: Option<[[f32; HAND_SEM_DIM]; OPP_SLOTS]>,
    /// Optional V13 HL-Gauss distributional value standard deviation per seat (`[4]`, float32).
    /// Always `None` for legacy V9/V10/V11/V12 ONNX bundles without a `val_std` output.
    pub val_std: Option<[f32; 4]>,
}

impl EvalOutput {
    /// Return self-seat distributional value uncertainty `val_std[0]` when exposed by a V13 ONNX
    /// model, or fall back to the analytic Bernoulli uncertainty `sqrt(max(0, 1 - v^2))` for
    /// legacy V9-V12 bundles. Result is always finite and clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn val_std_self(&self) -> f32 {
        if let Some(arr) = self.val_std {
            let s = arr[0];
            if s.is_finite() {
                return s.clamp(0.0, 1.0);
            }
        }
        let v = if self.value.is_finite() {
            self.value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (1.0 - v * v).max(0.0).sqrt()
    }
}

/// Stateless thread-safe policy+value evaluator interface.
pub trait PolicyEvaluator: Send + Sync {
    fn evaluate(&self, state: &EncodedState, actions: &EncodedActions) -> EvalOutput;
    /// Evaluate a batch of `(state, actions)` pairs in order.
    /// Defaults to sequential `evaluate` calls; `OnnxV9Evaluator` overrides with true batched ONNX
    /// inference across both CPU session pool and CUDA dynamic-batch worker backends.
    fn evaluate_batch(&self, items: &[(&EncodedState, &EncodedActions)]) -> Vec<EvalOutput> {
        items.iter().map(|(s, a)| self.evaluate(s, a)).collect()
    }
    /// Maximum public action-history length consumed by this evaluator (default `MAX_HISTORY_LEN`).
    fn history_len(&self) -> usize {
        MAX_HISTORY_LEN
    }
    fn name(&self) -> &str;
}

#[inline]
fn default_true() -> bool {
    true
}

#[inline]
fn is_true(v: &bool) -> bool {
    *v
}

/// Single decision record written to `trajectories.jsonl.gz` (compatible with `replay_buffer.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub game_id: String,
    pub seat: usize,
    pub turn: u32,
    pub surface: String,
    pub state: Vec<f32>,
    pub opponents: Vec<Vec<f32>>,
    pub seat_alive: Vec<f32>,
    pub self_deck: Vec<f32>,
    pub entities: Vec<Vec<f32>>,
    /// V11/V12 Universal public action-history ring buffer (only valid events, `0..=32` rows, newest-first).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Vec<f32>>,
    pub actions: Vec<Vec<f32>>,
    pub offsets: Vec<f32>,
    pub target_seats: Vec<i64>,
    pub target_entities: Vec<i64>,
    pub group_ids: Vec<i64>,
    pub chosen: usize,
    pub searched: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcts_pi: Option<Vec<f32>>,
    pub prior_pi: Vec<f32>,
    /// V10 Searchless RL: log probability of `chosen` under the actual sampling behavior distribution.
    pub behavior_logp: f32,
    /// V10 Searchless RL: effective entropy-adaptive temperature applied at this step.
    pub behavior_temp: f32,
    pub mcts_q: f32,
    pub nn_v_old: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_delta: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opp_belief: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opp_deck_target: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opp_hand_sem_target: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opp_oracle_priv: Option<Vec<Vec<f32>>>,
    /// V13 TRAIN-ONLY token-level privileged opponent hidden hand tokens (`[3][0..=7][36]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opp_hand_tokens: Option<Vec<Vec<Vec<f32>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mulligan_t3_ok: Option<f32>,
    /// V10.3 GRPO same-seed rollout group identifier (omitted when `grpo_group_size <= 1` or MCTS track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grpo_group_id: Option<String>,
    /// V11 VinePPO unbiased Monte Carlo counterfactual advantage (`r_i - v_mc`, or V11.2 `adv_span`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vine_adv: Option<f32>,
    /// V11 VinePPO flag marking records produced by counterfactual Monte Carlo rollouts.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_vine_mc: bool,
    /// V11.2 KataGo Playout-Cap per-record policy training gate (defaults to `true` and omitted on
    /// wire when `true`; set to `false` on fast-search records so Value/Belief/Aux heads still train
    /// without leaking shallow search into policy distillation or searchless PG).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub policy_trainable: bool,
    pub is_v5: bool,
}

/// Per-game summary row written to `games_summary.jsonl` (compatible with `replay_buffer.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameSummaryRecord {
    pub game_id: String,
    pub seed: u64,
    pub num_players: usize,
    pub decks: Vec<String>,
    pub winner_seat: i32,
    pub natural: bool,
    pub status: String,
    pub turns: u32,
    pub policy_trainable: bool,
    pub is_teacher: bool,
    pub elim_order: Vec<usize>,
    pub seat_policies: Vec<String>,
    pub decisions: usize,
    pub searched_decisions: usize,
    pub elapsed_ms: u64,
    /// V10.3 GRPO same-seed rollout group identifier (omitted when `grpo_group_size <= 1` or MCTS track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grpo_group_id: Option<String>,
}

#[inline]
fn default_num_players_2() -> usize {
    2
}

/// V13 lightweight per-game seed metadata written by `phase-az selfplay` to `reanalyze_seeds.jsonl`
/// and consumed by `phase-az reanalyze` for Dual-GPU Async MuZero Reanalyze.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReanalyzeSeedRecord {
    pub game_id: String,
    pub game_seed: u64,
    pub decks: Vec<String>,
    #[serde(default)]
    pub opp_model_idx: Option<usize>,
    pub is_mirror: bool,
    pub natural: bool,
    pub winner_seat: i32,
    #[serde(default)]
    pub learner_seat: Option<usize>,
    pub loss_or_low_wr_priority: f32,
    pub top_uncertainty_steps: Vec<usize>,
    #[serde(default)]
    pub mean_top_uncertainty: f32,
    #[serde(default = "default_num_players_2")]
    pub num_players: usize,
    #[serde(default)]
    pub is_commander: bool,
}
