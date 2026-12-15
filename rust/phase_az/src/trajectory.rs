//! Per-game trajectory accumulation, next-turn `state_delta` & `mulligan_t3_ok` backfill,
//! and thread-safe buffered gzip JSONL / zero-JSON `AZR1` binary writing compatible with
//! `src/mtg_alphazero/replay_buffer.py`.

use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;

use engine::types::game_state::{GameState, WaitingFor};
use engine::types::player::PlayerId;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Serialize;

use crate::features::evaluate_mulligan_t3_health;
use crate::types::{
    EncodedActions, EncodedState, GameSummaryRecord, PrivilegedLabels, TrajectoryRecord,
    AUX_DELTA_DIM, MAX_HISTORY_LEN, OPP_HAND_MAX_TOKENS, OPP_HAND_TOKEN_DIM, OPP_SLOTS,
};

/// Sanitize a single floating-point value so JSON serialization never emits `null` for NaN/Inf.
#[inline]
pub fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_slice(slice: &[f32]) -> Vec<f32> {
    slice.iter().copied().map(sanitize_f32).collect()
}

/// Construct a [`TrajectoryRecord`] from encoded state/actions and optional privileged labels.
#[allow(clippy::too_many_arguments)]
pub fn build_trajectory_record(
    game_id: &str,
    seat: usize,
    turn: u32,
    enc_state: &EncodedState,
    enc_actions: &EncodedActions,
    priv_labels: Option<&PrivilegedLabels>,
    chosen: usize,
    searched: bool,
    mcts_pi: Option<Vec<f32>>,
    prior_pi: Vec<f32>,
    behavior_logp: f32,
    behavior_temp: f32,
    mcts_q: f32,
    nn_v_old: f32,
) -> TrajectoryRecord {
    let state = sanitize_slice(&enc_state.global);
    let opponents = enc_state
        .opponents
        .iter()
        .map(|row| sanitize_slice(row))
        .collect();
    let seat_alive = sanitize_slice(&enc_state.seat_alive);
    let self_deck = sanitize_slice(&enc_state.self_deck);
    let entities = enc_state
        .entities
        .iter()
        .map(|row| sanitize_slice(row))
        .collect();
    let mut history = Vec::new();
    for (i, row) in enc_state.history.iter().enumerate() {
        if enc_state.history_mask.get(i).copied().unwrap_or(0.0) > 0.5
            && history.len() < MAX_HISTORY_LEN
        {
            history.push(sanitize_slice(row));
        }
    }
    let actions = enc_actions
        .actions
        .iter()
        .map(|row| sanitize_slice(row))
        .collect();
    let offsets = sanitize_slice(&enc_actions.offsets);

    let (opp_belief, opp_deck_target, opp_hand_sem_target, opp_oracle_priv, opp_hand_tokens) =
        match priv_labels {
            Some(p) => {
                let mut tok_slots = Vec::with_capacity(OPP_SLOTS);
                for slot in 0..OPP_SLOTS {
                    let cards = p
                        .opp_hand_tokens
                        .get(slot)
                        .map(|v| {
                            v.iter()
                                .take(OPP_HAND_MAX_TOKENS)
                                .map(|r| sanitize_slice(r))
                                .collect::<Vec<Vec<f32>>>()
                        })
                        .unwrap_or_default();
                    tok_slots.push(cards);
                }
                (
                    Some(p.opp_belief.iter().map(|r| sanitize_slice(r)).collect()),
                    Some(
                        p.opp_deck_target
                            .iter()
                            .map(|r| sanitize_slice(r))
                            .collect(),
                    ),
                    Some(
                        p.opp_hand_sem_target
                            .iter()
                            .map(|r| sanitize_slice(r))
                            .collect(),
                    ),
                    Some(
                        p.opp_oracle_priv
                            .iter()
                            .map(|r| sanitize_slice(r))
                            .collect(),
                    ),
                    Some(tok_slots),
                )
            }
            None => (None, None, None, None, None),
        };

    let clean_mcts_pi = mcts_pi.map(|pi| sanitize_slice(&pi));
    let clean_prior_pi = sanitize_slice(&prior_pi);
    let clean_logp = if behavior_logp.is_finite() {
        behavior_logp.clamp(-20.0, 0.0)
    } else {
        -10.0
    };
    let clean_temp = if behavior_temp.is_finite() && behavior_temp >= 0.0 {
        behavior_temp
    } else {
        1.0
    };

    TrajectoryRecord {
        game_id: game_id.to_string(),
        seat,
        turn,
        surface: enc_actions.surface.to_string(),
        state,
        opponents,
        seat_alive,
        self_deck,
        entities,
        history,
        actions,
        offsets,
        target_seats: enc_actions.target_seats.clone(),
        target_entities: enc_actions.target_entities.clone(),
        group_ids: enc_actions.group_ids.clone(),
        chosen,
        searched,
        mcts_pi: clean_mcts_pi,
        prior_pi: clean_prior_pi,
        behavior_logp: clean_logp,
        behavior_temp: clean_temp,
        mcts_q: sanitize_f32(mcts_q).clamp(-1.0, 1.0),
        nn_v_old: sanitize_f32(nn_v_old).clamp(-1.0, 1.0),
        state_delta: None,
        opp_belief,
        opp_deck_target,
        opp_hand_sem_target,
        opp_oracle_priv,
        opp_hand_tokens,
        mulligan_t3_ok: None,
        grpo_group_id: None,
        vine_adv: None,
        is_vine_mc: false,
        policy_trainable: true,
        is_v5: true,
    }
}

struct BufferedStep {
    record: TrajectoryRecord,
    snapshot: [f32; AUX_DELTA_DIM],
}

/// Per-game trajectory collector that tracks 8d observable snapshots and Turn-3 mulligan health,
/// then backfills `state_delta` and `mulligan_t3_ok` once the game completes.
pub struct GameTrajectoryBuffer {
    game_id: String,
    num_players: usize,
    is_teacher: bool,
    grpo_group_id: Option<String>,
    steps: Vec<BufferedStep>,
    /// Per-seat Turn-3 mulligan health: `Some(1.0)` once >=3 lands/mana observed by own T3,
    /// `Some(0.0)` once own T3 finishes without reaching 3 mana, `None` while still undecided.
    mulligan_t3_health: Vec<Option<f32>>,
    /// Tracks whether each seat has taken at least one non-mulligan observation.
    seat_observed_gameplay: Vec<bool>,
}

impl GameTrajectoryBuffer {
    pub fn new(game_id: impl Into<String>, num_players: usize, is_teacher: bool) -> Self {
        let n = num_players.max(1);
        Self {
            game_id: game_id.into(),
            num_players: n,
            is_teacher,
            grpo_group_id: None,
            steps: Vec::with_capacity(128),
            mulligan_t3_health: vec![None; n],
            seat_observed_gameplay: vec![false; n],
        }
    }

    /// Attach an optional V10.3 GRPO group ID that will be stamped onto every pushed record.
    pub fn with_grpo_group_id(mut self, grpo_group_id: Option<String>) -> Self {
        self.grpo_group_id = grpo_group_id;
        self
    }

    pub fn game_id(&self) -> &str {
        &self.game_id
    }

    pub fn is_teacher(&self) -> bool {
        self.is_teacher
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn searched_count(&self) -> usize {
        self.steps.iter().filter(|s| s.record.searched).count()
    }

    pub fn push(&mut self, mut record: TrajectoryRecord, snapshot: [f32; AUX_DELTA_DIM]) {
        if record.grpo_group_id.is_none() {
            record.grpo_group_id = self.grpo_group_id.clone();
        }
        self.steps.push(BufferedStep { record, snapshot });
    }

    /// Observe live game state after an action to latch Turn-3 mana/land health for each seat.
    ///
    /// Once seat `s` reaches its own Turn 3 (`turns_taken == 3`), if `evaluate_mulligan_t3_health`
    /// reports healthy (`>= 0.5`), we latch `Some(1.0)` (allowing land drops during Turn 3 to count).
    /// Once seat `s` begins its 4th turn (`turns_taken >= 4`), any seat still undecided is locked
    /// to its final health check (`1.0` or `0.0`).
    pub fn maybe_record_t3_health(&mut self, state: &GameState) {
        if matches!(
            state.waiting_for,
            WaitingFor::MulliganDecision { .. }
                | WaitingFor::OpeningHandBottomCards { .. }
                | WaitingFor::ChooseStartingPlayer { .. }
        ) {
            return;
        }

        let n = self.num_players.min(state.players.len());
        for seat in 0..n {
            if self.mulligan_t3_health[seat].is_some() {
                continue;
            }
            let turns_taken = state.players[seat].turns_taken;
            if turns_taken >= 1 {
                self.seat_observed_gameplay[seat] = true;
            }
            let pid = PlayerId(seat as u8);
            if turns_taken == 3 {
                let health = evaluate_mulligan_t3_health(state, pid);
                if health >= 0.5 {
                    self.mulligan_t3_health[seat] = Some(1.0);
                }
            } else if turns_taken >= 4 {
                let health = evaluate_mulligan_t3_health(state, pid);
                self.mulligan_t3_health[seat] = Some(if health >= 0.5 { 1.0 } else { 0.0 });
            }
        }
    }

    /// Finalize all buffered steps: stamp `mulligan_t3_ok` on mulligan records and backfill
    /// `state_delta[t] = clamp(snap[next_cycle_or_next_step] - snap[t], -2.0, 2.0)` per seat.
    pub fn finalize(mut self, final_state: &GameState, winner_seat: i32) -> Vec<TrajectoryRecord> {
        let n = self.num_players.min(final_state.players.len());
        for seat in 0..n {
            if self.mulligan_t3_health[seat].is_some() {
                continue;
            }
            let turns_taken = final_state.players[seat].turns_taken;
            let pid = PlayerId(seat as u8);
            let health = evaluate_mulligan_t3_health(final_state, pid);
            if health >= 0.5 {
                self.mulligan_t3_health[seat] = Some(1.0);
            } else if winner_seat >= 0 && seat == winner_seat as usize && turns_taken <= 3 {
                // Fast victory on T1-T3 implies the kept hand functioned cleanly.
                self.mulligan_t3_health[seat] = Some(1.0);
            } else if turns_taken >= 2 && self.seat_observed_gameplay[seat] {
                self.mulligan_t3_health[seat] = Some(if health >= 0.5 { 1.0 } else { 0.0 });
            }
        }

        backfill_deltas_and_mulligan(&mut self.steps, self.num_players, &self.mulligan_t3_health);
        self.steps.into_iter().map(|s| s.record).collect()
    }
}

fn backfill_deltas_and_mulligan(
    steps: &mut [BufferedStep],
    num_players: usize,
    mulligan_t3_health: &[Option<f32>],
) {
    let n_seats = num_players.max(1);
    let cycle_stride = n_seats as u32;

    let mut per_seat_indices: Vec<Vec<usize>> = vec![Vec::new(); n_seats];
    for (idx, step) in steps.iter().enumerate() {
        if step.record.seat < n_seats {
            per_seat_indices[step.record.seat].push(idx);
        }
    }

    for (seat, idxs) in per_seat_indices.iter().enumerate() {
        let t3_val = mulligan_t3_health.get(seat).copied().flatten();
        let m = idxs.len();
        let mut ptr_next_cycle = 0usize;

        for (pos, &cur_idx) in idxs.iter().enumerate() {
            if steps[cur_idx].record.surface == "mulligan" {
                if let Some(v) = t3_val {
                    if v >= 0.0 {
                        steps[cur_idx].record.mulligan_t3_ok = Some(v);
                    }
                }
                continue;
            }

            if pos + 1 >= m {
                continue;
            }

            let cur_turn = steps[cur_idx].record.turn;
            let target_turn = cur_turn.saturating_add(cycle_stride);
            if ptr_next_cycle < pos + 1 {
                ptr_next_cycle = pos + 1;
            }
            while ptr_next_cycle < m && steps[idxs[ptr_next_cycle]].record.turn < target_turn {
                ptr_next_cycle += 1;
            }

            // Prefer the first decision >= 1 full own turn cycle later; if the game ends
            // before the next cycle, fall back to the immediate next decision for this seat.
            let future_idx = if ptr_next_cycle < m {
                idxs[ptr_next_cycle]
            } else {
                idxs[pos + 1]
            };

            let cur_snap = steps[cur_idx].snapshot;
            let fut_snap = steps[future_idx].snapshot;
            let mut delta = Vec::with_capacity(AUX_DELTA_DIM);
            for k in 0..AUX_DELTA_DIM {
                let d = sanitize_f32(fut_snap[k] - cur_snap[k]).clamp(-2.0, 2.0);
                delta.push(d);
            }
            steps[cur_idx].record.state_delta = Some(delta);
        }
    }
}

/// JSONL wire row for `trajectories.jsonl.gz` carrying both canonical V10 [`TrajectoryRecord`]
/// fields and backward-compatible V9 aliases (`nn_v`, `teacher`) for `replay_buffer.py`.
#[derive(Serialize)]
struct TrajectoryWireLine<'a> {
    #[serde(flatten)]
    record: &'a TrajectoryRecord,
    nn_v: f32,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    teacher: bool,
}

/// JSONL wire row for `games_summary.jsonl` carrying both canonical V10 [`GameSummaryRecord`]
/// fields and backward-compatible V9 aliases (`id`, `win`, `seat`, `pod`, `ending`) so
/// existing `replay_buffer.py` loads natural games cleanly while excluding timeouts/errors.
#[derive(Serialize)]
struct GameSummaryWireLine<'a> {
    #[serde(flatten)]
    summary: &'a GameSummaryRecord,
    id: &'a str,
    win: Option<i32>,
    seat: usize,
    pod: &'a [String],
    ending: &'a str,
}

/// Output serialization format for trajectory replay streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrajFormat {
    /// Legacy newline-delimited gzipped JSON (`trajectories.jsonl.gz`).
    #[default]
    Jsonl,
    /// V11.3 zero-JSON framed Little-Endian binary replay stream (`trajectories.azbin.gz`).
    AzBin,
}

impl TrajFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            TrajFormat::Jsonl => "jsonl",
            TrajFormat::AzBin => "azbin",
        }
    }

    pub fn filename(&self) -> &'static str {
        match self {
            TrajFormat::Jsonl => "trajectories.jsonl.gz",
            TrajFormat::AzBin => "trajectories.azbin.gz",
        }
    }
}

impl fmt::Display for TrajFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TrajFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jsonl" => Ok(TrajFormat::Jsonl),
            "azbin" => Ok(TrajFormat::AzBin),
            other => Err(format!(
                "invalid trajectory format '{other}' (expected 'jsonl' or 'azbin')"
            )),
        }
    }
}

pub const AZR1_MAGIC: &[u8; 4] = b"AZR1";
pub const AZR1_FLAG_SEARCHED: u16 = 0x0001;
pub const AZR1_FLAG_POLICY_TRAINABLE: u16 = 0x0002;
pub const AZR1_FLAG_IS_TEACHER: u16 = 0x0004;
pub const AZR1_FLAG_IS_VINE_MC: u16 = 0x0008;
pub const AZR1_FLAG_HAS_MCTS_PI: u16 = 0x0010;
pub const AZR1_FLAG_HAS_SELF_DECK: u16 = 0x0020;
pub const AZR1_FLAG_HAS_HISTORY: u16 = 0x0040;
pub const AZR1_FLAG_HAS_STATE_DELTA: u16 = 0x0080;
pub const AZR1_FLAG_HAS_OPP_BELIEF: u16 = 0x0100;
pub const AZR1_FLAG_HAS_OPP_DECK_TARGET: u16 = 0x0200;
pub const AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET: u16 = 0x0400;
pub const AZR1_FLAG_HAS_OPP_ORACLE_PRIV: u16 = 0x0800;
pub const AZR1_FLAG_HAS_VINE_ADV: u16 = 0x1000;
pub const AZR1_FLAG_HAS_BEHAVIOR_LOGP: u16 = 0x2000;
pub const AZR1_FLAG_HAS_OPP_HAND_TOKENS: u16 = 0x4000;

#[inline]
fn to_u16_dim(val: usize, name: &str) -> Result<u16, String> {
    u16::try_from(val).map_err(|_| format!("AZR1 dimension {name}={val} exceeds u16::MAX"))
}

#[inline]
fn push_u16_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(u16::MAX as usize);
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.extend_from_slice(&bytes[..len]);
}

#[inline]
fn push_f32_slice(out: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        out.extend_from_slice(&sanitize_f32(v).to_le_bytes());
    }
}

#[inline]
fn push_f32_rows(out: &mut Vec<u8>, rows: &[Vec<f32>], cols: usize) {
    for row in rows {
        let take = row.len().min(cols);
        for &v in &row[..take] {
            out.extend_from_slice(&sanitize_f32(v).to_le_bytes());
        }
        for _ in take..cols {
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
    }
}

#[inline]
fn push_i16_slice(out: &mut Vec<u8>, vals: &[i64], n_act: usize, default_seq: bool) {
    if vals.len() == n_act {
        for &v in vals {
            let clamped = v.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            out.extend_from_slice(&clamped.to_le_bytes());
        }
    } else if default_seq {
        for i in 0..n_act {
            let clamped = (i as i64).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            out.extend_from_slice(&clamped.to_le_bytes());
        }
    } else {
        for _ in 0..n_act {
            out.extend_from_slice(&(-1i16).to_le_bytes());
        }
    }
}

/// Encode a single [`TrajectoryRecord`] + [`GameSummaryRecord`] into an exact `AZR1` v1
/// Little-Endian framed binary record, appending directly to `out`.
///
/// Frame layout (NO stream header, enabling raw byte concatenation of `.azbin.gz` shards):
/// - Frame header (8 bytes): `b"AZR1"` + `payload_len: u32 LE`
/// - 3 length-prefixed UTF-8 strings (`u16 LE` + bytes): `game_id`, `grpo_group_id`, `surface`
/// - Fixed scalar block (55 bytes, `<BHiiiiiffffffff`)
/// - Dimension block (30 bytes, `<15H`)
/// - Required contiguous LE arrays (`state`, `opponents`, `seat_alive[4]`, `entities`,
///   `entity_mask`, `actions`, `offsets`, `target_seats[i16]`, `target_entities[i16]`,
///   `group_ids[i16]`, `prior_pi`)
/// - Optional contiguous LE arrays (written iff flag bit is 1 and dim > 0)
pub fn encode_azbin_frame(
    summary: &GameSummaryRecord,
    rec: &TrajectoryRecord,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let state_dim = rec.state.len();
    let opp_slots = rec.opponents.len();
    let opp_dim = rec.opponents.first().map_or(0, Vec::len);
    let (n_ent, ent_dim) = match rec.entities.first() {
        Some(first) if !first.is_empty() => (rec.entities.len(), first.len()),
        _ => (0, 0),
    };
    let n_act = rec.actions.len();
    let act_dim = rec.actions.first().map_or(0, Vec::len);

    let mut flags: u16 = 0;
    if rec.searched {
        flags |= AZR1_FLAG_SEARCHED;
    }
    let rec_pol_trainable = rec.policy_trainable && (rec.is_vine_mc || summary.policy_trainable);
    if rec_pol_trainable {
        flags |= AZR1_FLAG_POLICY_TRAINABLE;
    }
    let rec_is_teacher = !rec.is_vine_mc && summary.is_teacher;
    if rec_is_teacher {
        flags |= AZR1_FLAG_IS_TEACHER;
    }
    if rec.is_vine_mc {
        flags |= AZR1_FLAG_IS_VINE_MC;
    }

    let has_mcts_pi = rec
        .mcts_pi
        .as_ref()
        .is_some_and(|v| v.len() == n_act && n_act > 0);
    if has_mcts_pi {
        flags |= AZR1_FLAG_HAS_MCTS_PI;
    }

    let has_self_deck = !rec.self_deck.is_empty();
    let deck_dim = if has_self_deck {
        flags |= AZR1_FLAG_HAS_SELF_DECK;
        rec.self_deck.len()
    } else {
        0
    };

    let (hist_len, hist_dim) = match rec.history.first() {
        Some(first) if !first.is_empty() => {
            flags |= AZR1_FLAG_HAS_HISTORY;
            (rec.history.len(), first.len())
        }
        _ => (0, 0),
    };

    let delta_dim = match rec.state_delta.as_ref() {
        Some(v) if !v.is_empty() => {
            flags |= AZR1_FLAG_HAS_STATE_DELTA;
            v.len()
        }
        _ => 0,
    };

    let belief_dim = match rec.opp_belief.as_ref() {
        Some(v) if v.len() == opp_slots && !v.is_empty() && !v[0].is_empty() => {
            flags |= AZR1_FLAG_HAS_OPP_BELIEF;
            v[0].len()
        }
        _ => 0,
    };

    let odt_dim = match rec.opp_deck_target.as_ref() {
        Some(v) if v.len() == opp_slots && !v.is_empty() && !v[0].is_empty() => {
            flags |= AZR1_FLAG_HAS_OPP_DECK_TARGET;
            v[0].len()
        }
        _ => 0,
    };

    let ohs_dim = match rec.opp_hand_sem_target.as_ref() {
        Some(v) if v.len() == opp_slots && !v.is_empty() && !v[0].is_empty() => {
            flags |= AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET;
            v[0].len()
        }
        _ => 0,
    };

    let orc_shape: Option<(usize, usize)> = rec.opp_oracle_priv.as_ref().and_then(|v| {
        if !v.is_empty() && !v[0].is_empty() {
            Some((v.len(), v[0].len()))
        } else {
            None
        }
    });
    let orc_dim = if let Some((r, c)) = orc_shape {
        flags |= AZR1_FLAG_HAS_OPP_ORACLE_PRIV;
        r * c
    } else {
        0
    };

    let has_opp_hand_tokens = rec
        .opp_hand_tokens
        .as_ref()
        .is_some_and(|slots| slots.len() == OPP_SLOTS);
    if has_opp_hand_tokens {
        flags |= AZR1_FLAG_HAS_OPP_HAND_TOKENS;
    }

    let vine_adv_val = match rec.vine_adv {
        Some(v) if v.is_finite() => {
            flags |= AZR1_FLAG_HAS_VINE_ADV;
            v
        }
        Some(_) => {
            flags |= AZR1_FLAG_HAS_VINE_ADV;
            0.0
        }
        None => 0.0,
    };

    let behavior_logp_val = if rec.behavior_logp.is_finite() {
        if rec.behavior_logp < 0.0 {
            flags |= AZR1_FLAG_HAS_BEHAVIOR_LOGP;
        }
        rec.behavior_logp
    } else {
        0.0
    };
    let behavior_temp_val = if rec.behavior_temp.is_finite() && rec.behavior_temp >= 0.0 {
        rec.behavior_temp
    } else {
        1.0
    };

    let n_pl = summary.num_players.clamp(2, 4) as i32;
    let seat_i32 = rec.seat as i32;
    let (outcome_z, winner_seat_rel, elim_rank) = if summary.natural && summary.winner_seat >= 0 {
        let won = seat_i32 == summary.winner_seat;
        let z = if won { 1.0f32 } else { -1.0f32 };
        let w_rel = (summary.winner_seat - seat_i32).rem_euclid(n_pl);
        let rank = if won {
            0
        } else if let Some(elim_pos) = summary.elim_order.iter().position(|&s| s == rec.seat) {
            (n_pl - 1 - elim_pos as i32).clamp(1, 3)
        } else {
            -1
        };
        (z, w_rel, rank)
    } else {
        (0.0f32, -1i32, -1i32)
    };

    let turns_remaining_log = if summary.natural {
        let diff = (summary.turns as f32 - rec.turn as f32).max(0.0);
        diff.ln_1p()
    } else {
        -1.0f32
    };

    let mulligan_t3_val = rec
        .mulligan_t3_ok
        .filter(|v| v.is_finite())
        .unwrap_or(-1.0f32);

    let dims: [u16; 15] = [
        to_u16_dim(state_dim, "state_dim")?,
        to_u16_dim(opp_slots, "opp_slots")?,
        to_u16_dim(opp_dim, "opp_dim")?,
        to_u16_dim(n_ent, "n_ent")?,
        to_u16_dim(ent_dim, "ent_dim")?,
        to_u16_dim(n_act, "n_act")?,
        to_u16_dim(act_dim, "act_dim")?,
        to_u16_dim(hist_len, "hist_len")?,
        to_u16_dim(hist_dim, "hist_dim")?,
        to_u16_dim(deck_dim, "deck_dim")?,
        to_u16_dim(belief_dim, "belief_dim")?,
        to_u16_dim(odt_dim, "odt_dim")?,
        to_u16_dim(ohs_dim, "ohs_dim")?,
        to_u16_dim(orc_dim, "orc_dim")?,
        to_u16_dim(delta_dim, "delta_dim")?,
    ];

    let grpo_str = if rec.is_vine_mc {
        ""
    } else {
        rec.grpo_group_id
            .as_deref()
            .or(summary.grpo_group_id.as_deref())
            .unwrap_or("")
    };

    // Frame header: 4-byte magic + 4-byte payload_len placeholder
    let frame_start = out.len();
    out.extend_from_slice(AZR1_MAGIC);
    out.extend_from_slice(&0u32.to_le_bytes());
    let payload_start = out.len();

    // 1. 3 length-prefixed UTF-8 strings
    push_u16_str(out, &rec.game_id);
    push_u16_str(out, grpo_str);
    push_u16_str(out, &rec.surface);

    // 2. Fixed Scalar Block (55 bytes: <BHiiiiiffffffff)
    out.push(rec.seat.min(u8::MAX as usize) as u8);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(rec.turn as i32).to_le_bytes());
    out.extend_from_slice(&(rec.chosen as i32).to_le_bytes());
    out.extend_from_slice(&winner_seat_rel.to_le_bytes());
    out.extend_from_slice(&elim_rank.to_le_bytes());
    out.extend_from_slice(&n_pl.to_le_bytes());
    out.extend_from_slice(&outcome_z.to_le_bytes());
    out.extend_from_slice(&turns_remaining_log.to_le_bytes());
    out.extend_from_slice(&sanitize_f32(rec.mcts_q).to_le_bytes());
    out.extend_from_slice(&sanitize_f32(rec.nn_v_old).to_le_bytes());
    out.extend_from_slice(&behavior_logp_val.to_le_bytes());
    out.extend_from_slice(&behavior_temp_val.to_le_bytes());
    out.extend_from_slice(&mulligan_t3_val.to_le_bytes());
    out.extend_from_slice(&vine_adv_val.to_le_bytes());

    // 3. Dimension Block (30 bytes: 15 x u16 LE)
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }

    // 4. Required Contiguous Little-Endian Arrays (1..11 in exact order)
    // 1) state: f32[state_dim]
    push_f32_slice(out, &rec.state);
    // 2) opponents: f32[opp_slots * opp_dim]
    if opp_slots > 0 && opp_dim > 0 {
        push_f32_rows(out, &rec.opponents, opp_dim);
    }
    // 3) seat_alive: f32[4]
    for i in 0..4 {
        let v = rec.seat_alive.get(i).copied().map(sanitize_f32).unwrap_or(0.0);
        out.extend_from_slice(&v.to_le_bytes());
    }
    // 4) entities: f32[n_ent * ent_dim] + 5) entity_mask: f32[n_ent]
    if n_ent > 0 && ent_dim > 0 {
        push_f32_rows(out, &rec.entities, ent_dim);
        for row in &rec.entities {
            let mask_val = if row.iter().any(|&v| v.is_finite() && v != 0.0) {
                1.0f32
            } else {
                0.0f32
            };
            out.extend_from_slice(&mask_val.to_le_bytes());
        }
    }
    // 6) actions: f32[n_act * act_dim]
    if n_act > 0 && act_dim > 0 {
        push_f32_rows(out, &rec.actions, act_dim);
    }
    // 7) offsets: f32[n_act]
    if rec.offsets.len() == n_act {
        push_f32_slice(out, &rec.offsets);
    } else {
        for _ in 0..n_act {
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
    }
    // 8) target_seats: i16[n_act]
    push_i16_slice(out, &rec.target_seats, n_act, false);
    // 9) target_entities: i16[n_act]
    push_i16_slice(out, &rec.target_entities, n_act, false);
    // 10) group_ids: i16[n_act]
    push_i16_slice(out, &rec.group_ids, n_act, true);
    // 11) prior_pi: f32[n_act]
    if rec.prior_pi.len() == n_act {
        push_f32_slice(out, &rec.prior_pi);
    } else {
        let unif = if n_act > 0 { 1.0f32 / (n_act as f32) } else { 0.0f32 };
        for _ in 0..n_act {
            out.extend_from_slice(&unif.to_le_bytes());
        }
    }

    // 5. Optional Contiguous Little-Endian Arrays (12..19 in exact order)
    // 12) mcts_pi: f32[n_act]
    if has_mcts_pi {
        if let Some(ref pi) = rec.mcts_pi {
            push_f32_slice(out, pi);
        }
    }
    // 13) self_deck: f32[deck_dim]
    if deck_dim > 0 {
        push_f32_slice(out, &rec.self_deck);
    }
    // 14) history: f32[hist_len * hist_dim]
    if hist_len > 0 && hist_dim > 0 {
        push_f32_rows(out, &rec.history, hist_dim);
    }
    // 15) state_delta: f32[delta_dim]
    if delta_dim > 0 {
        if let Some(ref d) = rec.state_delta {
            push_f32_slice(out, d);
        }
    }
    // 16) opp_belief: f32[opp_slots * belief_dim]
    if belief_dim > 0 {
        if let Some(ref ob) = rec.opp_belief {
            push_f32_rows(out, ob, belief_dim);
        }
    }
    // 17) opp_deck_target: f32[opp_slots * odt_dim]
    if odt_dim > 0 {
        if let Some(ref odt) = rec.opp_deck_target {
            push_f32_rows(out, odt, odt_dim);
        }
    }
    // 18) opp_hand_sem_target: f32[opp_slots * ohs_dim]
    if ohs_dim > 0 {
        if let Some(ref ohs) = rec.opp_hand_sem_target {
            push_f32_rows(out, ohs, ohs_dim);
        }
    }
    // 19) opp_oracle_priv: f32[orc_dim]
    if let Some((_, cols)) = orc_shape {
        if let Some(ref orc) = rec.opp_oracle_priv {
            push_f32_rows(out, orc, cols);
        }
    }
    // 20) V13 opp_hand_tokens: when AZR1_FLAG_HAS_OPP_HAND_TOKENS (0x4000) is set,
    // write 3 opponent slots sequentially: `u8 count (0..=7)` + `count * 36` LE f32 values.
    if has_opp_hand_tokens {
        if let Some(ref slot_tokens) = rec.opp_hand_tokens {
            for slot in 0..OPP_SLOTS {
                let cards = slot_tokens.get(slot).map(Vec::as_slice).unwrap_or(&[]);
                let count = cards.len().min(OPP_HAND_MAX_TOKENS);
                out.push(count as u8);
                for tok in cards.iter().take(count) {
                    for i in 0..OPP_HAND_TOKEN_DIM {
                        let v = tok.get(i).copied().map(sanitize_f32).unwrap_or(0.0);
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }

    // Back-patch exact payload_len
    let payload_len = out.len() - payload_start;
    let payload_len_u32 = u32::try_from(payload_len)
        .map_err(|_| format!("AZR1 payload length {payload_len} exceeds u32::MAX"))?;
    out[frame_start + 4..frame_start + 8].copy_from_slice(&payload_len_u32.to_le_bytes());
    Ok(())
}

struct WriterInner {
    traj_gz: Option<GzEncoder<BufWriter<File>>>,
    summary_buf: BufWriter<File>,
    num_games: usize,
    natural_games: usize,
    total_records: usize,
    searched_records: usize,
    searchless_records: usize,
    teacher_records: usize,
}

/// Thread-safe buffered writer for `trajectories.jsonl.gz` or `trajectories.azbin.gz`,
/// `games_summary.jsonl`, and `done.json`.
///
/// Serialization is performed on the caller's worker thread before acquiring the internal mutex,
/// minimizing lock contention under high `rayon` concurrency.
pub struct TrajectoryWriter {
    out_dir: PathBuf,
    traj_path: PathBuf,
    format: TrajFormat,
    inner: Mutex<WriterInner>,
}

impl TrajectoryWriter {
    pub fn create(out_dir: &Path) -> Result<Self, String> {
        Self::create_with_format(out_dir, TrajFormat::Jsonl)
    }

    pub fn create_with_format(out_dir: &Path, format: TrajFormat) -> Result<Self, String> {
        fs::create_dir_all(out_dir)
            .map_err(|e| format!("failed to create output dir {}: {e}", out_dir.display()))?;
        let traj_path = out_dir.join(format.filename());
        let summary_path = out_dir.join("games_summary.jsonl");

        let traj_file = File::create(&traj_path)
            .map_err(|e| format!("failed to create {}: {e}", traj_path.display()))?;
        let traj_gz = GzEncoder::new(
            BufWriter::with_capacity(256 * 1024, traj_file),
            Compression::fast(),
        );

        let summary_file = File::create(&summary_path)
            .map_err(|e| format!("failed to create {}: {e}", summary_path.display()))?;
        let summary_buf = BufWriter::with_capacity(64 * 1024, summary_file);

        Ok(Self {
            out_dir: out_dir.to_path_buf(),
            traj_path,
            format,
            inner: Mutex::new(WriterInner {
                traj_gz: Some(traj_gz),
                summary_buf,
                num_games: 0,
                natural_games: 0,
                total_records: 0,
                searched_records: 0,
                searchless_records: 0,
                teacher_records: 0,
            }),
        })
    }

    /// Write one completed game's summary row and (if natural) its trajectory rows.
    /// Non-natural games (timeout, action cap, panic, draw) are ALWAYS logged in
    /// `games_summary.jsonl` with `natural: false` / `win: null` for honest reporting.
    pub fn write_game(
        &self,
        summary: &GameSummaryRecord,
        records: &[TrajectoryRecord],
    ) -> Result<(), String> {
        let win_alias = if summary.natural && summary.winner_seat >= 0 {
            Some(if summary.winner_seat == 0 { 1 } else { 0 })
        } else {
            None
        };
        let summary_wire = GameSummaryWireLine {
            summary,
            id: &summary.game_id,
            win: win_alias,
            seat: 0,
            pod: &summary.decks,
            ending: &summary.status,
        };
        let mut summary_bytes = serde_json::to_vec(&summary_wire)
            .map_err(|e| format!("failed to serialize game summary: {e}"))?;
        summary_bytes.push(b'\n');

        // Pre-serialize all trajectory records outside the lock.
        let mut traj_bytes = Vec::new();
        let mut game_records = 0usize;
        let mut game_searched = 0usize;
        let mut game_searchless = 0usize;
        let mut game_teacher = 0usize;

        if summary.natural && summary.winner_seat >= 0 && !records.is_empty() {
            traj_bytes.reserve(records.len() * 1024);
            for rec in records {
                // Skip degenerate single-action records defensively; replay_buffer requires >= 2 actions.
                if rec.actions.len() < 2 {
                    continue;
                }
                match self.format {
                    TrajFormat::Jsonl => {
                        let wire = TrajectoryWireLine {
                            record: rec,
                            nn_v: rec.nn_v_old,
                            teacher: summary.is_teacher,
                        };
                        serde_json::to_writer(&mut traj_bytes, &wire)
                            .map_err(|e| format!("failed to serialize trajectory record: {e}"))?;
                        traj_bytes.push(b'\n');
                    }
                    TrajFormat::AzBin => {
                        encode_azbin_frame(summary, rec, &mut traj_bytes)?;
                    }
                }
                game_records += 1;
                if summary.is_teacher {
                    game_teacher += 1;
                } else if rec.searched {
                    game_searched += 1;
                } else {
                    game_searchless += 1;
                }
            }
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "TrajectoryWriter mutex poisoned".to_string())?;
        guard
            .summary_buf
            .write_all(&summary_bytes)
            .map_err(|e| format!("failed writing games_summary.jsonl: {e}"))?;
        if !traj_bytes.is_empty() {
            let gz = guard
                .traj_gz
                .as_mut()
                .ok_or_else(|| "TrajectoryWriter already finalized".to_string())?;
            gz.write_all(&traj_bytes)
                .map_err(|e| format!("failed writing {}: {e}", self.format.filename()))?;
        }
        guard.num_games += 1;
        if summary.natural && summary.winner_seat >= 0 {
            guard.natural_games += 1;
        }
        guard.total_records += game_records;
        guard.searched_records += game_searched;
        guard.searchless_records += game_searchless;
        guard.teacher_records += game_teacher;
        Ok(())
    }

    /// Flush & finalize gzip stream (writing the valid gzip trailer) and atomically write `done.json`.
    pub fn finish_and_write_done(
        &self,
        extra_fields: serde_json::Map<String, serde_json::Value>,
    ) -> Result<serde_json::Value, String> {
        let (
            num_games,
            natural_games,
            total_records,
            searched_records,
            searchless_records,
            teacher_records,
        ) = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| "TrajectoryWriter mutex poisoned".to_string())?;
            if let Some(gz) = guard.traj_gz.take() {
                let mut buf_file = gz
                    .finish()
                    .map_err(|e| format!("failed finalizing {}: {e}", self.format.filename()))?;
                buf_file
                    .flush()
                    .map_err(|e| format!("failed flushing {}: {e}", self.format.filename()))?;
            }
            guard
                .summary_buf
                .flush()
                .map_err(|e| format!("failed flushing games_summary.jsonl: {e}"))?;
            (
                guard.num_games,
                guard.natural_games,
                guard.total_records,
                guard.searched_records,
                guard.searchless_records,
                guard.teacher_records,
            )
        };

        let gz_bytes = fs::metadata(&self.traj_path).map(|m| m.len()).unwrap_or(0);

        let mut meta = serde_json::Map::new();
        meta.insert("num_games".into(), serde_json::json!(num_games));
        meta.insert("natural_games".into(), serde_json::json!(natural_games));
        meta.insert("total_records".into(), serde_json::json!(total_records));
        meta.insert(
            "searched_records".into(),
            serde_json::json!(searched_records),
        );
        meta.insert(
            "searchless_records".into(),
            serde_json::json!(searchless_records),
        );
        meta.insert("teacher_records".into(), serde_json::json!(teacher_records));
        meta.insert("traj_format".into(), serde_json::json!(self.format.as_str()));
        meta.insert("traj_file".into(), serde_json::json!(self.format.filename()));
        meta.insert("gz_bytes".into(), serde_json::json!(gz_bytes));
        for (k, v) in extra_fields {
            meta.insert(k, v);
        }

        let done_val = serde_json::Value::Object(meta);
        let done_tmp = self.out_dir.join(".done.json.tmp");
        let done_path = self.out_dir.join("done.json");
        let serialized = serde_json::to_string_pretty(&done_val)
            .map_err(|e| format!("failed to serialize done.json: {e}"))?;
        fs::write(&done_tmp, serialized)
            .map_err(|e| format!("failed to write {}: {e}", done_tmp.display()))?;
        fs::rename(&done_tmp, &done_path).map_err(|e| {
            format!(
                "failed to rename {} -> {}: {e}",
                done_tmp.display(),
                done_path.display()
            )
        })?;

        Ok(done_val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_record(seat: usize, turn: u32, surface: &str) -> TrajectoryRecord {
        TrajectoryRecord {
            game_id: "g0".to_string(),
            seat,
            turn,
            surface: surface.to_string(),
            state: vec![0.0; 52],
            opponents: vec![vec![0.0; 30]; 3],
            seat_alive: vec![1.0, 1.0, 0.0, 0.0],
            self_deck: vec![0.0; 56],
            entities: vec![vec![0.0; 82]],
            history: Vec::new(),
            actions: vec![vec![0.0; 62]; 2],
            offsets: vec![0.0, 0.0],
            target_seats: vec![-1, -1],
            target_entities: vec![-1, -1],
            group_ids: vec![0, 1],
            chosen: 0,
            searched: false,
            mcts_pi: None,
            prior_pi: vec![0.5, 0.5],
            behavior_logp: -0.693,
            behavior_temp: 0.5,
            mcts_q: 0.0,
            nn_v_old: 0.0,
            state_delta: None,
            opp_belief: None,
            opp_deck_target: None,
            opp_hand_sem_target: None,
            opp_oracle_priv: None,
            opp_hand_tokens: None,
            mulligan_t3_ok: None,
            grpo_group_id: None,
            vine_adv: None,
            is_vine_mc: false,
            policy_trainable: true,
            is_v5: true,
        }
    }

    #[test]
    fn backfills_next_cycle_state_delta_and_mulligan_health() {
        let mut steps = vec![
            BufferedStep {
                record: dummy_record(0, 1, "mulligan"),
                snapshot: [0.0; 8],
            },
            BufferedStep {
                record: dummy_record(0, 1, "priority"),
                snapshot: [1.0, 1.0, 0.0, 0.0, 0.7, 0.0, 0.1, 0.0],
            },
            BufferedStep {
                record: dummy_record(0, 2, "priority"),
                snapshot: [1.0, 0.9, 0.2, 0.0, 0.6, 0.1, 0.2, 0.0],
            },
            BufferedStep {
                record: dummy_record(0, 3, "priority"),
                snapshot: [0.9, 0.7, 0.5, 0.1, 0.5, 0.2, 0.3, 0.0],
            },
        ];

        backfill_deltas_and_mulligan(&mut steps, 2, &[Some(1.0), Some(0.0)]);
        assert_eq!(steps[0].record.mulligan_t3_ok, Some(1.0));
        assert!(steps[0].record.state_delta.is_none());
        // Step at turn 1 with num_players=2 looks ahead to turn >= 3 (index 3).
        let d1 = steps[1].record.state_delta.as_ref().unwrap();
        assert!((d1[0] - (-0.1)).abs() < 1e-5);
        assert!((d1[2] - 0.5).abs() < 1e-5);
        // Step at turn 2 falls back to immediate next step (index 3).
        let d2 = steps[2].record.state_delta.as_ref().unwrap();
        assert!((d2[2] - 0.3).abs() < 1e-5);
        // Last step has no future step.
        assert!(steps[3].record.state_delta.is_none());
    }

    #[test]
    fn grpo_group_id_stamping_and_wire_serde_backward_compat() {
        let mut buf = GameTrajectoryBuffer::new("sl000000", 2, false)
            .with_grpo_group_id(Some("s002a_g00003".to_string()));
        buf.push(dummy_record(0, 1, "priority"), [0.0; 8]);
        assert_eq!(
            buf.steps[0].record.grpo_group_id.as_deref(),
            Some("s002a_g00003")
        );

        let with_group = serde_json::to_value(&TrajectoryWireLine {
            record: &buf.steps[0].record,
            nn_v: 0.0,
            teacher: false,
        })
        .unwrap();
        assert_eq!(
            with_group.get("grpo_group_id").and_then(|v| v.as_str()),
            Some("s002a_g00003")
        );

        let without_group = serde_json::to_value(&TrajectoryWireLine {
            record: &dummy_record(0, 1, "priority"),
            nn_v: 0.0,
            teacher: false,
        })
        .unwrap();
        assert!(without_group.get("grpo_group_id").is_none());

        let summary_none = GameSummaryRecord {
            game_id: "g0".to_string(),
            seed: 42,
            num_players: 2,
            decks: vec!["A".into(), "B".into()],
            winner_seat: 0,
            natural: true,
            status: "natural".to_string(),
            turns: 5,
            policy_trainable: true,
            is_teacher: false,
            elim_order: vec![1],
            seat_policies: vec!["sl".into(), "sl".into()],
            decisions: 10,
            searched_decisions: 0,
            elapsed_ms: 12,
            grpo_group_id: None,
        };
        let s_none_val = serde_json::to_value(&GameSummaryWireLine {
            summary: &summary_none,
            id: &summary_none.game_id,
            win: Some(1),
            seat: 0,
            pod: &summary_none.decks,
            ending: &summary_none.status,
        })
        .unwrap();
        assert!(s_none_val.get("grpo_group_id").is_none());

        let mut summary_some = summary_none.clone();
        summary_some.grpo_group_id = Some("s002a_g00003".to_string());
        let s_some_val = serde_json::to_value(&GameSummaryWireLine {
            summary: &summary_some,
            id: &summary_some.game_id,
            win: Some(1),
            seat: 0,
            pod: &summary_some.decks,
            ending: &summary_some.status,
        })
        .unwrap();
        assert_eq!(
            s_some_val.get("grpo_group_id").and_then(|v| v.as_str()),
            Some("s002a_g00003")
        );
    }

    #[test]
    fn v11_history_and_vine_fields_wire_serde_backward_compat() {
        let base = dummy_record(0, 2, "priority");
        let base_val = serde_json::to_value(&base).unwrap();
        // Empty history, non-vine, and default policy_trainable=true records omit optional keys cleanly.
        assert!(base_val.get("history").is_none());
        assert!(base_val.get("vine_adv").is_none());
        assert!(base_val.get("is_vine_mc").is_none());
        assert!(base_val.get("policy_trainable").is_none());

        // Legacy V10/V11 JSON without V11.2 keys deserializes with defaults.
        let roundtrip: TrajectoryRecord = serde_json::from_value(base_val).unwrap();
        assert!(roundtrip.history.is_empty());
        assert!(roundtrip.vine_adv.is_none());
        assert!(!roundtrip.is_vine_mc);
        assert!(roundtrip.policy_trainable);

        // V11.2 Playout-Cap fast-search record explicitly emits `"policy_trainable": false` and roundtrips.
        let mut fast_rec = dummy_record(0, 3, "priority");
        fast_rec.policy_trainable = false;
        let fast_val = serde_json::to_value(&fast_rec).unwrap();
        assert_eq!(
            fast_val.get("policy_trainable").and_then(|v| v.as_bool()),
            Some(false)
        );
        let fast_rt: TrajectoryRecord = serde_json::from_value(fast_val).unwrap();
        assert!(!fast_rt.policy_trainable);

        // V11 VinePPO + populated history serializes cleanly and roundtrips.
        let mut vine = dummy_record(1, 4, "priority");
        vine.history = vec![vec![1.0; 16], vec![0.5; 16]];
        vine.vine_adv = Some(0.6667);
        vine.is_vine_mc = true;
        vine.grpo_group_id = None;
        let vine_val = serde_json::to_value(&vine).unwrap();
        assert_eq!(vine_val.get("history").unwrap().as_array().unwrap().len(), 2);
        assert!((vine_val.get("vine_adv").unwrap().as_f64().unwrap() - 0.6667).abs() < 1e-4);
        assert_eq!(vine_val.get("is_vine_mc").unwrap().as_bool(), Some(true));
        assert!(vine_val.get("grpo_group_id").is_none());
        assert!(vine_val.get("policy_trainable").is_none());
    }

    fn read_u16_le(buf: &[u8], pos: &mut usize) -> u16 {
        let v = u16::from_le_bytes(buf[*pos..*pos + 2].try_into().unwrap());
        *pos += 2;
        v
    }

    fn read_u32_le(buf: &[u8], pos: &mut usize) -> u32 {
        let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_i16_le(buf: &[u8], pos: &mut usize) -> i16 {
        let v = i16::from_le_bytes(buf[*pos..*pos + 2].try_into().unwrap());
        *pos += 2;
        v
    }

    fn read_i32_le(buf: &[u8], pos: &mut usize) -> i32 {
        let v = i32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_f32_le(buf: &[u8], pos: &mut usize) -> f32 {
        let v = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        v
    }

    fn read_u16_str(buf: &[u8], pos: &mut usize) -> String {
        let len = read_u16_le(buf, pos) as usize;
        let s = std::str::from_utf8(&buf[*pos..*pos + len])
            .unwrap()
            .to_string();
        *pos += len;
        s
    }

    #[test]
    fn azr1_binary_encoding_exact_layout_flags_and_optional_arrays() {
        assert_eq!(TrajFormat::default(), TrajFormat::Jsonl);
        assert_eq!(TrajFormat::from_str("jsonl").unwrap(), TrajFormat::Jsonl);
        assert_eq!(TrajFormat::from_str("AZBIN").unwrap(), TrajFormat::AzBin);
        assert!(TrajFormat::from_str("parquet").is_err());

        // 4-player game: seat 2 lost, eliminated 1st (elim_order = [2, 3, 0]), winner = seat 1
        // => winner_seat_rel = (1 - 2) mod 4 = 3, elim_rank = 4 - 1 - 0 = 3, outcome_z = -1.0
        let summary = GameSummaryRecord {
            game_id: "mc000007".to_string(),
            seed: 999,
            num_players: 4,
            decks: vec!["D0".into(), "D1".into(), "D2".into(), "D3".into()],
            winner_seat: 1,
            natural: true,
            status: "natural".to_string(),
            turns: 11,
            policy_trainable: true,
            is_teacher: false,
            elim_order: vec![2, 3, 0],
            seat_policies: vec!["mcts".into(); 4],
            decisions: 30,
            searched_decisions: 12,
            elapsed_ms: 45,
            grpo_group_id: Some("s0001_g00002".to_string()),
        };

        let mut rec = dummy_record(2, 5, "attack");
        rec.game_id = "mc000007".to_string();
        rec.state = (0..52).map(|i| (i as f32) * 0.01).collect();
        rec.opponents = (0..3)
            .map(|s| (0..30).map(|j| (s * 100 + j) as f32 * 0.001).collect())
            .collect();
        rec.seat_alive = vec![1.0, 1.0, 1.0, 0.0];
        rec.self_deck = (0..56).map(|i| (i as f32) * 0.02).collect();
        // 2 entities: entity 0 non-zero (mask=1.0), entity 1 all-zero (mask=0.0)
        let mut e0 = vec![0.0f32; 82];
        e0[0] = 1.0;
        e0[7] = 0.42;
        rec.entities = vec![e0, vec![0.0f32; 82]];
        rec.history = vec![vec![0.25f32; 16], vec![0.5f32; 16], vec![0.75f32; 16]];
        rec.actions = vec![vec![0.1f32; 62], vec![0.2f32; 62], vec![0.3f32; 62]];
        rec.offsets = vec![0.0, 0.15, -0.25];
        rec.target_seats = vec![-1, 1, 100_000]; // tests i16 clamp to i16::MAX
        rec.target_entities = vec![-1, 0, -100_000]; // tests i16 clamp to i16::MIN
        rec.group_ids = vec![0, 1, 1];
        rec.chosen = 1;
        rec.searched = true;
        rec.mcts_pi = Some(vec![0.1, 0.7, 0.2]);
        rec.prior_pi = vec![0.2, 0.5, 0.3];
        rec.behavior_logp = -0.35667494;
        rec.behavior_temp = 0.75;
        rec.mcts_q = 0.42;
        rec.nn_v_old = -0.18;
        rec.state_delta = Some(vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]);
        rec.opp_belief = Some(vec![vec![0.1; 10], vec![0.2; 10], vec![0.3; 10]]);
        rec.opp_deck_target = Some(vec![vec![0.4; 56], vec![0.5; 56], vec![0.6; 56]]);
        rec.opp_hand_sem_target = Some(vec![vec![0.05; 32], vec![0.06; 32], vec![0.07; 32]]);
        rec.opp_oracle_priv = Some(vec![vec![0.11; 52], vec![0.22; 52], vec![0.33; 52]]);
        rec.mulligan_t3_ok = Some(1.0);
        rec.grpo_group_id = Some("s0001_g00002".to_string());
        rec.vine_adv = Some(0.55);
        rec.is_vine_mc = false;
        rec.policy_trainable = true;

        let mut frame = Vec::new();
        encode_azbin_frame(&summary, &rec, &mut frame).expect("encode_azbin_frame");

        // Verify frame header
        assert_eq!(&frame[0..4], b"AZR1");
        let mut pos = 4usize;
        let payload_len = read_u32_le(&frame, &mut pos) as usize;
        assert_eq!(
            frame.len(),
            8 + payload_len,
            "frame byte length must equal 8 + payload_len"
        );

        // Verify 3 strings
        assert_eq!(read_u16_str(&frame, &mut pos), "mc000007");
        assert_eq!(read_u16_str(&frame, &mut pos), "s0001_g00002");
        assert_eq!(read_u16_str(&frame, &mut pos), "attack");

        // Verify exact 55-byte scalar block (<BHiiiiiffffffff)
        let scalar_start = pos;
        let seat = frame[pos];
        pos += 1;
        let flags = read_u16_le(&frame, &mut pos);
        let turn = read_i32_le(&frame, &mut pos);
        let chosen = read_i32_le(&frame, &mut pos);
        let winner_seat_rel = read_i32_le(&frame, &mut pos);
        let elim_rank = read_i32_le(&frame, &mut pos);
        let num_players = read_i32_le(&frame, &mut pos);
        let outcome_z = read_f32_le(&frame, &mut pos);
        let turns_remaining_log = read_f32_le(&frame, &mut pos);
        let mcts_q = read_f32_le(&frame, &mut pos);
        let nn_v_old = read_f32_le(&frame, &mut pos);
        let behavior_logp = read_f32_le(&frame, &mut pos);
        let behavior_temp = read_f32_le(&frame, &mut pos);
        let mulligan_t3 = read_f32_le(&frame, &mut pos);
        let vine_adv = read_f32_le(&frame, &mut pos);
        assert_eq!(pos - scalar_start, 55, "scalar block must be exact 55 bytes");

        assert_eq!(seat, 2);
        let expected_flags = AZR1_FLAG_SEARCHED
            | AZR1_FLAG_POLICY_TRAINABLE
            | AZR1_FLAG_HAS_MCTS_PI
            | AZR1_FLAG_HAS_SELF_DECK
            | AZR1_FLAG_HAS_HISTORY
            | AZR1_FLAG_HAS_STATE_DELTA
            | AZR1_FLAG_HAS_OPP_BELIEF
            | AZR1_FLAG_HAS_OPP_DECK_TARGET
            | AZR1_FLAG_HAS_OPP_HAND_SEM_TARGET
            | AZR1_FLAG_HAS_OPP_ORACLE_PRIV
            | AZR1_FLAG_HAS_VINE_ADV
            | AZR1_FLAG_HAS_BEHAVIOR_LOGP;
        assert_eq!(flags, expected_flags);
        assert_eq!(turn, 5);
        assert_eq!(chosen, 1);
        assert_eq!(winner_seat_rel, 3);
        assert_eq!(elim_rank, 3);
        assert_eq!(num_players, 4);
        assert!((outcome_z - (-1.0)).abs() < 1e-6);
        assert!((turns_remaining_log - (6.0f32).ln_1p()).abs() < 1e-6);
        assert!((mcts_q - 0.42).abs() < 1e-6);
        assert!((nn_v_old - (-0.18)).abs() < 1e-6);
        assert!((behavior_logp - (-0.35667494)).abs() < 1e-6);
        assert!((behavior_temp - 0.75).abs() < 1e-6);
        assert!((mulligan_t3 - 1.0).abs() < 1e-6);
        assert!((vine_adv - 0.55).abs() < 1e-6);

        // Verify exact 30-byte dimension block (15 x u16 LE)
        let dims_start = pos;
        let mut dims = [0u16; 15];
        for d in &mut dims {
            *d = read_u16_le(&frame, &mut pos);
        }
        assert_eq!(pos - dims_start, 30, "dimension block must be exact 30 bytes");
        assert_eq!(
            dims,
            [52, 3, 30, 2, 82, 3, 62, 3, 16, 56, 10, 56, 32, 156, 8]
        );

        // Verify required arrays (1..11)
        // 1. state[52]
        let st0 = read_f32_le(&frame, &mut pos);
        assert!((st0 - 0.0).abs() < 1e-6);
        pos += 51 * 4;
        // 2. opponents[3*30]
        pos += 3 * 30 * 4;
        // 3. seat_alive[4]
        let sa = [
            read_f32_le(&frame, &mut pos),
            read_f32_le(&frame, &mut pos),
            read_f32_le(&frame, &mut pos),
            read_f32_le(&frame, &mut pos),
        ];
        assert_eq!(sa, [1.0, 1.0, 1.0, 0.0]);
        // 4. entities[2*82]
        assert!((read_f32_le(&frame, &mut pos) - 1.0).abs() < 1e-6);
        pos += (2 * 82 - 1) * 4;
        // 5. entity_mask[2]
        assert_eq!(read_f32_le(&frame, &mut pos), 1.0);
        assert_eq!(read_f32_le(&frame, &mut pos), 0.0);
        // 6. actions[3*62]
        pos += 3 * 62 * 4;
        // 7. offsets[3]
        assert!((read_f32_le(&frame, &mut pos) - 0.0).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - 0.15).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - (-0.25)).abs() < 1e-6);
        // 8. target_seats[3] (i16)
        assert_eq!(read_i16_le(&frame, &mut pos), -1);
        assert_eq!(read_i16_le(&frame, &mut pos), 1);
        assert_eq!(read_i16_le(&frame, &mut pos), i16::MAX);
        // 9. target_entities[3] (i16)
        assert_eq!(read_i16_le(&frame, &mut pos), -1);
        assert_eq!(read_i16_le(&frame, &mut pos), 0);
        assert_eq!(read_i16_le(&frame, &mut pos), i16::MIN);
        // 10. group_ids[3] (i16)
        assert_eq!(read_i16_le(&frame, &mut pos), 0);
        assert_eq!(read_i16_le(&frame, &mut pos), 1);
        assert_eq!(read_i16_le(&frame, &mut pos), 1);
        // 11. prior_pi[3]
        assert!((read_f32_le(&frame, &mut pos) - 0.2).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - 0.5).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - 0.3).abs() < 1e-6);

        // Verify optional arrays (12..19)
        // 12. mcts_pi[3]
        assert!((read_f32_le(&frame, &mut pos) - 0.1).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - 0.7).abs() < 1e-6);
        assert!((read_f32_le(&frame, &mut pos) - 0.2).abs() < 1e-6);
        // 13. self_deck[56]
        pos += 56 * 4;
        // 14. history[3*16]
        assert!((read_f32_le(&frame, &mut pos) - 0.25).abs() < 1e-6);
        pos += (3 * 16 - 1) * 4;
        // 15. state_delta[8]
        assert!((read_f32_le(&frame, &mut pos) - 0.1).abs() < 1e-6);
        pos += 7 * 4;
        // 16. opp_belief[3*10]
        assert!((read_f32_le(&frame, &mut pos) - 0.1).abs() < 1e-6);
        pos += (3 * 10 - 1) * 4;
        // 17. opp_deck_target[3*56]
        assert!((read_f32_le(&frame, &mut pos) - 0.4).abs() < 1e-6);
        pos += (3 * 56 - 1) * 4;
        // 18. opp_hand_sem_target[3*32]
        assert!((read_f32_le(&frame, &mut pos) - 0.05).abs() < 1e-6);
        pos += (3 * 32 - 1) * 4;
        // 19. opp_oracle_priv[156]
        assert!((read_f32_le(&frame, &mut pos) - 0.11).abs() < 1e-6);
        pos += (52 - 1) * 4;
        assert!((read_f32_le(&frame, &mut pos) - 0.22).abs() < 1e-6);
        pos += (52 - 1) * 4;
        assert!((read_f32_le(&frame, &mut pos) - 0.33).abs() < 1e-6);
        pos += (52 - 1) * 4;

        assert_eq!(pos, frame.len(), "must consume exact frame payload bytes");

        // Also test minimal record with ALL optional arrays absent & behavior_logp=0.0 & vine_mc=true
        let mut min_rec = dummy_record(0, 1, "priority");
        min_rec.self_deck.clear();
        min_rec.entities.clear();
        min_rec.behavior_logp = 0.0;
        min_rec.is_vine_mc = true;
        min_rec.policy_trainable = false;
        let mut min_frame = Vec::new();
        encode_azbin_frame(&summary, &min_rec, &mut min_frame).expect("encode minimal frame");
        let mut mp = 0usize;
        assert_eq!(&min_frame[0..4], b"AZR1");
        mp += 4;
        let m_plen = read_u32_le(&min_frame, &mut mp) as usize;
        assert_eq!(min_frame.len(), 8 + m_plen);
        assert_eq!(read_u16_str(&min_frame, &mut mp), "g0");
        assert_eq!(read_u16_str(&min_frame, &mut mp), ""); // VinePPO never inherits summary grpo_group_id
        assert_eq!(read_u16_str(&min_frame, &mut mp), "priority");
        mp += 1; // seat
        let m_flags = read_u16_le(&min_frame, &mut mp);
        assert_eq!(m_flags, AZR1_FLAG_IS_VINE_MC);
        mp += 52; // rest of 55-byte scalar block
        let mut m_dims = [0u16; 15];
        for d in &mut m_dims {
            *d = read_u16_le(&min_frame, &mut mp);
        }
        assert_eq!(m_dims, [52, 3, 30, 0, 0, 2, 62, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn azr1_writer_done_json_and_multi_member_gzip_concatenation() {
        use flate2::read::MultiGzDecoder;
        use std::io::Read;

        let base = std::env::temp_dir().join(format!(
            "phase_az_azr1_concat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let dir1 = base.join("shard1");
        let dir2 = base.join("shard2");
        let dir_jsonl = base.join("jsonl_default");

        let make_summary = |gid: &str, winner: i32| GameSummaryRecord {
            game_id: gid.to_string(),
            seed: 42,
            num_players: 2,
            decks: vec!["A".into(), "B".into()],
            winner_seat: winner,
            natural: true,
            status: "natural".to_string(),
            turns: 6,
            policy_trainable: true,
            is_teacher: false,
            elim_order: vec![if winner == 0 { 1 } else { 0 }],
            seat_policies: vec!["sl".into(), "sl".into()],
            decisions: 4,
            searched_decisions: 0,
            elapsed_ms: 10,
            grpo_group_id: None,
        };

        // Shard 1 (AzBin): 2 records
        let w1 = TrajectoryWriter::create_with_format(&dir1, TrajFormat::AzBin).unwrap();
        let mut r1a = dummy_record(0, 1, "priority");
        r1a.game_id = "s1_g0".to_string();
        let mut r1b = dummy_record(1, 2, "block");
        r1b.game_id = "s1_g0".to_string();
        w1.write_game(&make_summary("s1_g0", 0), &[r1a, r1b]).unwrap();
        let done1 = w1.finish_and_write_done(serde_json::Map::new()).unwrap();
        assert_eq!(done1.get("traj_format").and_then(|v| v.as_str()), Some("azbin"));
        assert_eq!(
            done1.get("traj_file").and_then(|v| v.as_str()),
            Some("trajectories.azbin.gz")
        );
        assert!(done1.get("gz_bytes").and_then(|v| v.as_u64()).unwrap() > 0);
        assert!(dir1.join("trajectories.azbin.gz").is_file());

        // Shard 2 (AzBin): 1 record
        let w2 = TrajectoryWriter::create_with_format(&dir2, TrajFormat::AzBin).unwrap();
        let mut r2a = dummy_record(0, 3, "attack");
        r2a.game_id = "s2_g0".to_string();
        w2.write_game(&make_summary("s2_g0", 1), &[r2a]).unwrap();
        let done2 = w2.finish_and_write_done(serde_json::Map::new()).unwrap();
        assert_eq!(done2.get("total_records").and_then(|v| v.as_u64()), Some(1));

        // Default writer (Jsonl): verify backward compat & done.json fields
        let wj = TrajectoryWriter::create(&dir_jsonl).unwrap();
        wj.write_game(&make_summary("j_g0", 0), &[dummy_record(0, 1, "priority")])
            .unwrap();
        let done_j = wj.finish_and_write_done(serde_json::Map::new()).unwrap();
        assert_eq!(done_j.get("traj_format").and_then(|v| v.as_str()), Some("jsonl"));
        assert_eq!(
            done_j.get("traj_file").and_then(|v| v.as_str()),
            Some("trajectories.jsonl.gz")
        );
        assert!(done_j.get("gz_bytes").and_then(|v| v.as_u64()).unwrap() > 0);
        assert!(dir_jsonl.join("trajectories.jsonl.gz").is_file());

        // Raw byte-for-byte concatenation of shard1 + shard2 gzip files into multi-member gzip stream
        let mut merged_gz = fs::read(dir1.join("trajectories.azbin.gz")).unwrap();
        merged_gz.extend_from_slice(&fs::read(dir2.join("trajectories.azbin.gz")).unwrap());

        let mut dec = MultiGzDecoder::new(&merged_gz[..]);
        let mut raw_stream = Vec::new();
        dec.read_to_end(&mut raw_stream)
            .expect("MultiGzDecoder must cleanly decompress concatenated .azbin.gz shards");

        // Parse every concatenated AZR1 frame from raw_stream
        let mut pos = 0usize;
        let mut parsed_meta: Vec<(String, String, u8, i32)> = Vec::new();
        while pos < raw_stream.len() {
            assert_eq!(&raw_stream[pos..pos + 4], b"AZR1");
            pos += 4;
            let plen = read_u32_le(&raw_stream, &mut pos) as usize;
            let frame_end = pos + plen;
            assert!(frame_end <= raw_stream.len());
            let mut fpos = pos;
            let gid = read_u16_str(&raw_stream, &mut fpos);
            let _grpo = read_u16_str(&raw_stream, &mut fpos);
            let surf = read_u16_str(&raw_stream, &mut fpos);
            let seat = raw_stream[fpos];
            fpos += 1;
            let _flags = read_u16_le(&raw_stream, &mut fpos);
            let turn = read_i32_le(&raw_stream, &mut fpos);
            parsed_meta.push((gid, surf, seat, turn));
            pos = frame_end;
        }
        assert_eq!(pos, raw_stream.len());
        assert_eq!(
            parsed_meta,
            vec![
                ("s1_g0".to_string(), "priority".to_string(), 0, 1),
                ("s1_g0".to_string(), "block".to_string(), 1, 2),
                ("s2_g0".to_string(), "attack".to_string(), 0, 3),
            ]
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn v12_extended_history_32_roundtrips_jsonl_and_azbin() {
        use crate::types::{EncodedActions, EncodedState, HISTORY_DIM, MAX_HISTORY_LEN};
        use flate2::read::GzDecoder;
        use std::io::Read;

        let enc_state = EncodedState {
            global: [0.1; 52],
            opponents: [[0.2; 30]; 3],
            seat_alive: [1.0, 1.0, 0.0, 0.0],
            self_deck: [0.05; 56],
            entities: vec![[0.3; 82]],
            entity_mask: vec![1.0],
            entity_object_ids: vec![1],
            history: (0..MAX_HISTORY_LEN)
                .map(|i| {
                    let mut row = [0.0f32; HISTORY_DIM];
                    row[0] = (i % 2) as f32;
                    row[1] = (i as f32) / (MAX_HISTORY_LEN as f32);
                    row[5] = 1.0;
                    row
                })
                .collect(),
            history_mask: vec![1.0; MAX_HISTORY_LEN],
        };
        let enc_actions = EncodedActions {
            actions: vec![[0.0; 62], [0.25; 62]],
            offsets: vec![0.0, 0.0],
            target_seats: vec![-1, -1],
            target_entities: vec![-1, -1],
            group_ids: vec![0, 1],
            surface: "priority",
        };
        let rec = build_trajectory_record(
            "v12_h32",
            0,
            12,
            &enc_state,
            &enc_actions,
            None,
            1,
            true,
            Some(vec![0.2, 0.8]),
            vec![0.4, 0.6],
            -0.22,
            1.0,
            0.35,
            0.15,
        );
        assert_eq!(rec.history.len(), MAX_HISTORY_LEN);
        assert_eq!(rec.history[0].len(), HISTORY_DIM);
        assert!((rec.history[31][1] - 31.0 / 32.0).abs() < 1e-6);

        // Verify JSONL serialization preserves all 32 rows
        let json_str = serde_json::to_string(&rec).expect("serialize rec");
        let rec_rt: TrajectoryRecord = serde_json::from_str(&json_str).expect("deserialize rec");
        assert_eq!(rec_rt.history.len(), MAX_HISTORY_LEN);

        // Verify AZR1 binary frame encodes hist_len=32 cleanly
        let summary = GameSummaryRecord {
            game_id: "v12_h32".to_string(),
            seed: 7,
            num_players: 2,
            decks: vec!["A".to_string(), "B".to_string()],
            winner_seat: 0,
            natural: true,
            status: "natural".to_string(),
            turns: 15,
            policy_trainable: true,
            is_teacher: false,
            elim_order: vec![1],
            seat_policies: vec!["cand".to_string(), "base".to_string()],
            decisions: 1,
            searched_decisions: 1,
            elapsed_ms: 10,
            grpo_group_id: None,
        };
        let base = std::env::temp_dir().join(format!("phase_az_v12_h32_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let writer = TrajectoryWriter::create_with_format(&base, TrajFormat::AzBin).unwrap();
        writer.write_game(&summary, &[rec]).unwrap();
        let _ = writer.finish_and_write_done(serde_json::Map::new()).unwrap();

        let gz_bytes = fs::read(base.join("trajectories.azbin.gz")).unwrap();
        let mut raw = Vec::new();
        GzDecoder::new(&gz_bytes[..]).read_to_end(&mut raw).unwrap();
        assert_eq!(&raw[0..4], b"AZR1");
        let mut pos = 8usize;
        let _gid = read_u16_str(&raw, &mut pos);
        let _grpo = read_u16_str(&raw, &mut pos);
        let _surf = read_u16_str(&raw, &mut pos);
        pos += 55; // Fixed scalar block
        let mut dims = [0u16; 15];
        for d in &mut dims {
            *d = read_u16_le(&raw, &mut pos);
        }
        assert_eq!(dims[7] as usize, MAX_HISTORY_LEN, "AZR1 hist_len must be 32");
        assert_eq!(dims[8] as usize, HISTORY_DIM, "AZR1 hist_dim must be 16");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn v13_azr1_opp_hand_tokens_flag_0x4000_roundtrip_and_jsonl() {
        let summary = GameSummaryRecord {
            game_id: "mc_v13".to_string(),
            seed: 1313,
            num_players: 2,
            decks: vec!["DeckA".into(), "DeckB".into()],
            winner_seat: 0,
            natural: true,
            status: "natural".to_string(),
            turns: 8,
            policy_trainable: true,
            is_teacher: false,
            elim_order: vec![1],
            seat_policies: vec!["MCTS".into(), "MCTS".into()],
            decisions: 1,
            searched_decisions: 1,
            elapsed_ms: 50,
            grpo_group_id: None,
        };

        let mut tok_s0_c0 = vec![0.0f32; OPP_HAND_TOKEN_DIM];
        tok_s0_c0[0] = 0.25;
        tok_s0_c0[31] = -0.75;
        tok_s0_c0[32] = 0.3;
        tok_s0_c0[33] = 1.0;
        let mut tok_s0_c1 = vec![0.0f32; OPP_HAND_TOKEN_DIM];
        tok_s0_c1[5] = 0.5;
        tok_s0_c1[34] = 1.0;

        let mut slot2_cards = Vec::new();
        for c in 0..OPP_HAND_MAX_TOKENS {
            let mut t = vec![0.0f32; OPP_HAND_TOKEN_DIM];
            t[c] = (c as f32 + 1.0) * 0.125;
            t[35] = 0.45;
            slot2_cards.push(t);
        }

        let mut rec = dummy_record(0, 4, "priority");
        rec.searched = true;
        rec.mcts_pi = Some(vec![0.3, 0.7]);
        rec.opp_oracle_priv = Some(vec![vec![0.1; 52], vec![0.2; 52], vec![0.3; 52]]);
        rec.opp_hand_tokens = Some(vec![
            vec![tok_s0_c0.clone(), tok_s0_c1.clone()],
            Vec::new(),
            slot2_cards.clone(),
        ]);

        // 1. JSONL roundtrip preserves opp_hand_tokens
        let json_line = serde_json::to_string(&rec).expect("serialize JSONL");
        assert!(json_line.contains("\"opp_hand_tokens\""));
        let decoded_json: TrajectoryRecord =
            serde_json::from_str(&json_line).expect("deserialize JSONL");
        assert_eq!(decoded_json.opp_hand_tokens, rec.opp_hand_tokens);

        // 2. AZR1 binary frame roundtrip with AZR1_FLAG_HAS_OPP_HAND_TOKENS (0x4000)
        let mut frame = Vec::new();
        encode_azbin_frame(&summary, &rec, &mut frame).expect("encode_azbin_frame");
        assert_eq!(&frame[0..4], b"AZR1");
        let mut pos = 4usize;
        let payload_len = read_u32_le(&frame, &mut pos) as usize;
        assert_eq!(frame.len(), 8 + payload_len);

        let _gid = read_u16_str(&frame, &mut pos);
        let _grpo = read_u16_str(&frame, &mut pos);
        let _surf = read_u16_str(&frame, &mut pos);
        pos += 1; // seat
        let flags = read_u16_le(&frame, &mut pos);
        assert_ne!(
            flags & AZR1_FLAG_HAS_OPP_HAND_TOKENS,
            0,
            "AZR1_FLAG_HAS_OPP_HAND_TOKENS (0x4000) must be set"
        );
        pos += 52; // rest of 55-byte scalar block

        let mut dims = [0u16; 15];
        for d in &mut dims {
            *d = read_u16_le(&frame, &mut pos);
        }
        let state_dim = dims[0] as usize;
        let opp_slots = dims[1] as usize;
        let opp_dim = dims[2] as usize;
        let n_ent = dims[3] as usize;
        let ent_dim = dims[4] as usize;
        let n_act = dims[5] as usize;
        let act_dim = dims[6] as usize;
        let deck_dim = dims[9] as usize;
        let orc_dim = dims[13] as usize;

        // Skip required arrays 1..11 + optional arrays 12, 13, 19
        pos += state_dim * 4;
        pos += opp_slots * opp_dim * 4;
        pos += 4 * 4;
        pos += n_ent * ent_dim * 4 + n_ent * 4;
        pos += n_act * act_dim * 4;
        pos += n_act * 4;
        pos += n_act * 2 * 3;
        pos += n_act * 4; // prior_pi
        pos += n_act * 4; // mcts_pi
        pos += deck_dim * 4; // self_deck
        pos += orc_dim * 4; // opp_oracle_priv

        // Decode section 20: 3 opponent slots sequentially (`u8 count` + `count * 36` LE f32s)
        let mut decoded_slots: Vec<Vec<Vec<f32>>> = Vec::with_capacity(OPP_SLOTS);
        for _ in 0..OPP_SLOTS {
            let cnt = frame[pos] as usize;
            pos += 1;
            assert!(cnt <= OPP_HAND_MAX_TOKENS);
            let mut slot_vec = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let mut tok = Vec::with_capacity(OPP_HAND_TOKEN_DIM);
                for _ in 0..OPP_HAND_TOKEN_DIM {
                    tok.push(read_f32_le(&frame, &mut pos));
                }
                slot_vec.push(tok);
            }
            decoded_slots.push(slot_vec);
        }
        assert_eq!(pos, frame.len(), "decoder must consume exact frame end");
        assert_eq!(decoded_slots[0].len(), 2);
        assert_eq!(decoded_slots[1].len(), 0);
        assert_eq!(decoded_slots[2].len(), OPP_HAND_MAX_TOKENS);
        assert_eq!(decoded_slots[0][0], tok_s0_c0);
        assert_eq!(decoded_slots[0][1], tok_s0_c1);
        assert_eq!(decoded_slots[2], slot2_cards);
    }
}
