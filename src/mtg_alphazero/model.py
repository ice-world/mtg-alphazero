"""PyTorch AlphaZero Policy-Value Networks (V1 MLP and V3 4-Seat Relational Attention)
with exact Java JSON export parity (< 1e-5 max abs diff)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    ACTION_DIM,
    ACTION_FEATURES,
    ENTITY_DIM,
    ENTITY_FEATURES,
    GLOBAL_DIM,
    GLOBAL_FEATURES,
    MAX_ENTITIES,
    OPP_DIM,
    OPP_FEATURES,
    OPP_SLOTS,
    STATE_DIM,
    STATE_FEATURES,
    V1_ACTION_DIM,
    V3_ACTION_DIM,
    V5_ACTION_DIM,
    V5_ACTION_FEATURES,
    V5_AUX_DELTA_DIM,
    V5_AUX_DELTA_FEATURES,
    V5_ENTITY_DIM,
    V5_ENTITY_FEATURES,
    V5_GLOBAL_DIM,
    V5_GLOBAL_FEATURES,
    V5_MAX_ENTITIES,
    V5_OPP_DIM,
    V5_OPP_FEATURES,
    V7_BELIEF_DIM,
    V8_BELIEF_DIM,
    V8_BELIEF_FEATURES,
    V8_OPP_DIM,
    V8_OPP_FEATURES,
    V9_ACTION_DIM,
    V9_ACTION_FEATURES,
    V9_BELIEF_DIM,
    V9_BELIEF_FEATURES,
    V9_DECK_BELIEF_DIM,
    V9_DECK_DIM,
    V9_DECK_FEATURES,
    V9_DECK_STRUCT_DIM,
    V9_ENTITY_DIM,
    V9_ENTITY_FEATURES,
    V9_GLOBAL_DIM,
    V9_GLOBAL_FEATURES,
    V9_HAND_SEM_DIM,
    V9_OPP_DIM,
    V9_OPP_FEATURES,
    V9_ORACLE_PRIV_DIM,
    V11_HISTORY_DIM,
    V11_HISTORY_FEATURES,
    V11_HISTORY_LEN,
)
from .replay_buffer import (
    V13_OPP_HAND_MAX_TOKENS,
    V13_OPP_HAND_TOKEN_DIM,
)

MODEL_FORMAT = "alphazero_mlp_v1"
MODEL_FORMAT_V3 = "alphazero_v3_attn"
MODEL_FORMAT_V4 = "alphazero_v4_entity"
MODEL_FORMAT_V5 = "alphazero_v5_transformer"
MODEL_FORMAT_V5_ONNX = "alphazero_v5_onnx"
V12_HISTORY_LEN: int = 32

DEFAULT_LAND_AND_SPELL_PRIORS = {
    25: -0.35,  # land_enters_tapped (mild penalty vs untapped lands)
    26: 0.45,   # land_color_count (prefer color flexibility)
    27: 0.60,   # land_fixes_missing_color (prioritize fixing missing hand color)
    28: 0.35,   # land_matches_hand_pips
    29: 0.20,   # spell_is_instant_or_sorcery
    30: 0.50,   # spell_is_ramp_or_mana
    31: 0.00,   # surface_is_combat
    32: 0.50,   # is_activated_ability
    33: 0.00,   # has_sacrifice_cost
    34: 0.40,   # sac_is_token_or_dying_blocker
    35: 0.25,   # is_board_wipe_or_mass_effect
    36: 0.40,   # is_counterspell
    37: -0.10,  # land_enters_tapped_conditional
    38: 0.35,   # target_owner_is_threat_leader
    39: 0.00,   # avoidable_delegate
    40: 0.25,   # target_is_graveyard_or_exile
    41: 0.20,   # x_cost_norm
    42: 0.35,   # is_tactical_combat_plan (gang-block / split-attack / planeswalker / evasive)
    43: 0.45,   # combat_kills_or_lethal_bonus
    # V5 priors (44..55)
    44: 0.20,   # is_alt_cost
    45: 0.55,   # is_free_cast (Force of Will / Fierce Guardianship / Flare)
    46: 0.10,   # is_costly_mana_ability
    47: 0.30,   # is_multi_target_or_x_target
    48: 0.30,   # is_multi_mode_or_spree
    49: 0.40,   # is_battle_attack
    50: 0.15,   # is_hold_priority_own_stack
    51: 0.00,   # pointer_is_stop_or_confirm
    52: 0.00,   # pointer_step_norm
    53: -0.10,  # extra_cost_exile_hand
    54: -0.10,  # extra_cost_discard_or_gy
    55: -0.15,  # extra_cost_life_norm
    # V9 priors (56..61)
    56: 0.35,   # deck_synergy_hit_density (CoCo / Storm / Knight-Errant / Light-Paws)
    57: 0.25,   # preserves_hold_up_mana (keep instant/counter mana open)
    58: 0.30,   # post_attack_crackback_safe
    59: 0.40,   # attack_kills_planeswalker
    60: 0.30,   # block_uses_sac_or_death_fodder
    61: -0.20,  # combat_into_opp_open_trap
}


class AlphaZeroPolicyValueNet(nn.Module):
    """V1 Residual state-action AlphaZero network matching java/AlphaZeroNet.java (alphazero_mlp_v1)."""

    model_format: str = MODEL_FORMAT

    def __init__(self, hidden_dim: int = 64, state_dim: int = STATE_DIM, action_dim: int = V1_ACTION_DIM) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Residual skip over action features (enables clean warm-start from 25-param baseline)
        self.skip_w = nn.Parameter(torch.zeros(action_dim))

        # 2-layer residual state encoder
        self.state_fc1 = nn.Linear(state_dim, hidden_dim)
        self.state_ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.state_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.state_ln2 = nn.LayerNorm(hidden_dim, eps=1e-5)

        # Value head -> [-1, 1]
        val_hidden = max(16, hidden_dim // 2)
        self.val_fc1 = nn.Linear(hidden_dim, val_hidden)
        self.val_fc2 = nn.Linear(val_hidden, 1)

        # Action encoder + state-action fusion policy head
        self.act_fc = nn.Linear(action_dim, hidden_dim)
        self.act_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fuse_fc = nn.Linear(2 * hidden_dim, hidden_dim)
        self.pol_fc = nn.Linear(hidden_dim, 1)

    def encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Encode visible state [B, STATE_DIM] -> [B, H]."""
        s = state[:, : self.state_dim]
        h1 = F.silu(self.state_ln1(self.state_fc1(s)))
        h2 = F.silu(self.state_ln2(self.state_fc2(h1)))
        return h1 + h2

    def value_from_encoded(self, hs: torch.Tensor) -> torch.Tensor:
        """Predict game outcome value [B, H] -> [B] in [-1, 1]."""
        vh = F.silu(self.val_fc1(hs))
        return torch.tanh(self.val_fc2(vh)).squeeze(-1)

    def forward(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for padded batches."""
        hs = self.encode_state(state)
        values = self.value_from_encoded(hs)

        acts = actions[:, :, : self.action_dim]
        ha = F.silu(self.act_ln(self.act_fc(acts)))
        hs_exp = hs.unsqueeze(1).expand(-1, acts.size(1), -1)
        z = F.silu(self.fuse_fc(torch.cat([hs_exp, ha], dim=-1)))
        mlp_logits = self.pol_fc(z).squeeze(-1)
        skip_logits = torch.einsum("bak,k->ba", acts, self.skip_w) + offsets
        logits = skip_logits + mlp_logits

        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        return logits, values

    def warm_start_from_linear_baseline(self, baseline_path: Path | str, mlp_init_scale: float = 0.05) -> None:
        """Initialize skip weights from a proven 25-param baseline and shrink MLP heads for stable iter 0."""
        data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        weights = data["weights"]
        with torch.no_grad():
            self.skip_w.zero_()
            n = min(len(weights), self.action_dim)
            self.skip_w[:n] = torch.tensor(weights[:n], dtype=self.skip_w.dtype)
            for idx, val in DEFAULT_LAND_AND_SPELL_PRIORS.items():
                if idx >= len(weights) and idx < self.action_dim:
                    self.skip_w[idx] = val
            self.pol_fc.weight.mul_(mlp_init_scale)
            self.pol_fc.bias.zero_()
            self.val_fc2.weight.mul_(mlp_init_scale)
            self.val_fc2.bias.zero_()

    def export_java_json(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Export model weights to the exact JSON schema read by java/AlphaZeroNet.java."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        params = {k: v.detach().cpu().to(torch.float64).tolist() for k, v in sd.items()}
        payload: dict[str, Any] = {
            "format": MODEL_FORMAT,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "state_features": list(STATE_FEATURES[: self.state_dim]),
            "action_features": list(ACTION_FEATURES[: self.action_dim]),
            "params": params,
        }
        if metadata:
            payload["metadata"] = metadata
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out_path

    def save_bundle(self, pt_path: Path | str, json_path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        pt_p = Path(pt_path)
        pt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": MODEL_FORMAT,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
            },
            pt_p,
        )
        self.export_java_json(json_path, metadata=metadata)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        device: torch.device | str = "cpu",
    ) -> tuple["AlphaZeroPolicyValueNet", dict[str, Any]]:
        model, meta = load_any_checkpoint(path, device=device)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model, meta


def hierarchical_log_softmax(
    logits: torch.Tensor,
    group_ids: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-level expected-logit hierarchical log-softmax over ability groups and within-group targets.

    For each group g:
        w_{j|g} = softmax_{k in g}(logits_k)
        s_grp(g) = sum_{j in g} w_{j|g} * logits_j
        log P(i) = log softmax_g(s_grp(g(i))) + log softmax_{j in g(i)}(logits_j)

    Eliminates target-count dilution/inflation while reducing identically to log_softmax when
    every valid action has a unique group_id.
    """
    bsz, n_act = logits.shape
    valid = action_mask if action_mask is not None else torch.ones((bsz, n_act), dtype=torch.bool, device=logits.device)
    if group_ids is None:
        masked = logits.masked_fill(~valid, -1e9)
        return F.log_softmax(masked, dim=-1).masked_fill(~valid, -1e9)

    same_g = (group_ids.unsqueeze(2) == group_ids.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    grp_mat = logits.unsqueeze(1).expand(-1, n_act, -1).masked_fill(~same_g, -1e9)
    within_lse = torch.logsumexp(grp_mat, dim=-1)
    log_p_within = torch.where(valid, logits - within_lse, torch.zeros_like(logits))
    w_within = torch.softmax(grp_mat, dim=-1) * same_g.float()
    s_grp = (w_within * logits.unsqueeze(1)).sum(dim=-1)

    tri_strict = torch.tril(torch.ones((n_act, n_act), dtype=torch.bool, device=logits.device), diagonal=-1)
    has_earlier = (same_g & tri_strict.unsqueeze(0)).any(dim=-1)
    is_first = valid & (~has_earlier)
    distinct_scores = s_grp.masked_fill(~is_first, -1e9)
    grp_lse = torch.logsumexp(distinct_scores, dim=-1, keepdim=True)
    log_p_grp = torch.where(valid, s_grp - grp_lse, torch.full_like(logits, -1e9))
    return torch.where(valid, log_p_grp + log_p_within, torch.full_like(logits, -1e9))


class AlphaZeroV3Net(nn.Module):
    """V3 4-Seat Relational Attention + Target-Seat Binding + Multi-Task Value AlphaZero network.

    Numerically matches java/AlphaZeroNet.java (format='alphazero_v3_attn', < 1e-5 max abs diff).
    Auxiliary rank and turns heads are training-only and ignored during Java MCTS inference.
    """

    model_format: str = MODEL_FORMAT_V3

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        global_dim: int = GLOBAL_DIM,
        opp_slots: int = OPP_SLOTS,
        opp_dim: int = OPP_DIM,
        action_dim: int = V3_ACTION_DIM,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.global_dim = global_dim
        self.opp_slots = opp_slots
        self.opp_dim = opp_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Residual skip over action features for exact warm-start from 25-param baseline
        self.skip_w = nn.Parameter(torch.zeros(action_dim))

        # Seat encoders: self (slot 0) + 3 shared opponent encoders (slots 1..3)
        self.self_fc = nn.Linear(global_dim, hidden_dim)
        self.self_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_fc = nn.Linear(opp_dim, hidden_dim)
        self.opp_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_ctx_fc = nn.Linear(hidden_dim, hidden_dim)

        # 1-layer Pre-LN 4-seat Multi-Head Self-Attention + FFN
        self.seat_attn_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.seat_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.seat_out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.seat_ffn_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.seat_ffn_fc1 = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.seat_ffn_fc2 = nn.Linear(2 * hidden_dim, hidden_dim)

        # Primary 4-seat permutation-equivariant winner head -> softmax over alive seats
        val_hidden = max(16, hidden_dim // 2)
        self.win_fc1 = nn.Linear(hidden_dim, val_hidden)
        self.win_fc2 = nn.Linear(val_hidden, 1)

        # Training-only auxiliary heads (never used in MCTS value evaluation)
        self.rank_fc = nn.Linear(hidden_dim, 4)
        self.turns_fc = nn.Linear(hidden_dim, 1)

        # Target-aware & set-context policy head
        self.act_fc = nn.Linear(action_dim, hidden_dim)
        self.act_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fuse_fc = nn.Linear(4 * hidden_dim, hidden_dim)
        self.pol_fc = nn.Linear(hidden_dim, 1)

    def encode_seats(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 4 seats with Pre-LN MHA + FFN.

        Args:
            global_state: [B, GLOBAL_DIM]
            opponents: [B, 3, OPP_DIM]
            seat_alive: [B, 4] float/bool mask (slot 0 = self, slots 1..3 = opponents)

        Returns:
            seats: [B, 4, H] attended seat embeddings (dead seats zeroed)
            table_ctx: [B, H] self + mean(alive opponents)
        """
        alive = seat_alive.float()  # [B, 4]
        e0 = F.silu(self.self_ln(self.self_fc(global_state)))  # [B, H]
        ctx = self.opp_ctx_fc(e0).unsqueeze(1)  # [B, 1, H]
        opp_h = F.silu(self.opp_ln(self.opp_fc(opponents) + ctx))  # [B, 3, H]
        opp_h = opp_h * alive[:, 1:].unsqueeze(-1)
        seats = torch.cat([e0.unsqueeze(1), opp_h], dim=1)  # [B, 4, H]

        # Pre-LN Multi-Head Self-Attention over the 4 seats
        bsz, n_seats, hdim = seats.shape
        x = self.seat_attn_ln(seats)
        qkv = self.seat_qkv(x)  # [B, 4, 3H]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, n_seats, self.num_heads, self.head_dim).transpose(1, 2)  # [B, nh, 4, dh]
        k = k.view(bsz, n_seats, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_seats, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, nh, 4, 4]
        key_mask = (alive > 0.5).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 4]
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_seats, hdim)
        seats = seats + self.seat_out_proj(attn_out)

        # Pre-LN FFN
        ffn_x = self.seat_ffn_ln(seats)
        ffn_out = self.seat_ffn_fc2(F.silu(self.seat_ffn_fc1(ffn_x)))
        seats = (seats + ffn_out) * alive.unsqueeze(-1)

        alive_opp_cnt = alive[:, 1:].sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 1]
        table_ctx = seats[:, 0] + seats[:, 1:].sum(dim=1) / alive_opp_cnt  # [B, H]
        return seats, table_ctx

    def value_heads(
        self,
        seats: torch.Tensor,
        seat_alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 4-seat winner logits/probs, scalar MCTS value, and training auxiliary heads."""
        alive = seat_alive.float() > 0.5  # [B, 4]
        vh = F.silu(self.win_fc1(seats))  # [B, 4, val_h]
        seat_win_logits = self.win_fc2(vh).squeeze(-1)  # [B, 4]
        seat_win_logits = seat_win_logits.masked_fill(~alive, -1e9)
        seat_win_probs = torch.softmax(seat_win_logits, dim=-1)  # [B, 4]
        scalar_value = 2.0 * seat_win_probs[:, 0] - 1.0  # [-1, +1]

        u0 = seats[:, 0]
        rank_logits = self.rank_fc(u0)  # [B, 4]
        turns_pred = self.turns_fc(u0).squeeze(-1)  # [B]
        return seat_win_logits, seat_win_probs, scalar_value, rank_logits, turns_pred

    def forward_v3(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        target_seats: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full V3 forward pass returning policy logits, hierarchical log_probs, and multi-task values."""
        seats, table_ctx = self.encode_seats(global_state, opponents, seat_alive)
        seat_win_logits, seat_win_probs, values, rank_logits, turns_pred = self.value_heads(seats, seat_alive)

        bsz, n_act, _ = actions.shape
        acts = actions[:, :, : self.action_dim]
        ha = F.silu(self.act_ln(self.act_fc(acts)))  # [B, A, H]
        if action_mask is not None:
            m_f = action_mask.float().unsqueeze(-1)  # [B, A, 1]
            menu_mean = (ha * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            menu_mean = ha.mean(dim=1, keepdim=True)
        ha_rel = ha - menu_mean  # [B, A, H]

        # Target-seat gather: index 0..3 -> seats[:, k], index -1 -> table_ctx (slot 4)
        seat_table = torch.cat([seats, table_ctx.unsqueeze(1)], dim=1)  # [B, 5, H]
        if target_seats is None:
            tgt_idx = torch.full((bsz, n_act), 4, dtype=torch.long, device=acts.device)
        else:
            valid_tgt = (target_seats >= 0) & (target_seats < 4)
            tgt_idx = torch.where(valid_tgt, target_seats.clamp(0, 3), torch.full_like(target_seats, 4))
        u_tgt = torch.gather(seat_table, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))  # [B, A, H]
        u0_exp = seats[:, 0].unsqueeze(1).expand(-1, n_act, -1)

        fused = F.silu(self.fuse_fc(torch.cat([u0_exp, u_tgt, ha, ha_rel], dim=-1)))  # [B, A, H]
        mlp_logits = self.pol_fc(fused).squeeze(-1)  # [B, A]
        skip_logits = torch.einsum("bak,k->ba", acts, self.skip_w) + offsets
        logits = skip_logits + mlp_logits

        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        log_probs = hierarchical_log_softmax(logits, group_ids=group_ids, action_mask=action_mask)

        return {
            "logits": logits,
            "log_probs": log_probs,
            "values": values,
            "seat_win_logits": seat_win_logits,
            "seat_win_probs": seat_win_probs,
            "rank_logits": rank_logits,
            "turns_pred": turns_pred,
        }

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        target_seats: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_v3(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            actions=actions,
            offsets=offsets,
            target_seats=target_seats,
            action_mask=action_mask,
        )
        return out["logits"], out["values"]

    def warm_start_from_linear_baseline(self, baseline_path: Path | str, mlp_init_scale: float = 0.05) -> None:
        """Initialize skip weights from the proven 25-param baseline + V3 priors and shrink residual heads."""
        data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        weights = data["weights"]
        with torch.no_grad():
            self.skip_w.zero_()
            n = min(len(weights), self.action_dim)
            self.skip_w[:n] = torch.tensor(weights[:n], dtype=self.skip_w.dtype)
            for idx, val in DEFAULT_LAND_AND_SPELL_PRIORS.items():
                if idx >= len(weights) and idx < self.action_dim:
                    self.skip_w[idx] = val
            self.pol_fc.weight.mul_(mlp_init_scale)
            self.pol_fc.bias.zero_()
            self.win_fc2.weight.mul_(mlp_init_scale)
            self.win_fc2.bias.zero_()

    def export_java_json(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Export V3 weights to the exact JSON schema read by java/AlphaZeroNet.java."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        # Omit training-only auxiliary heads from Java runtime JSON to keep checkpoints lean
        params = {
            k: v.detach().cpu().to(torch.float64).tolist()
            for k, v in sd.items()
            if not k.startswith(("rank_fc.", "turns_fc."))
        }
        payload: dict[str, Any] = {
            "format": MODEL_FORMAT_V3,
            "global_dim": self.global_dim,
            "opp_slots": self.opp_slots,
            "opp_dim": self.opp_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "global_features": list(GLOBAL_FEATURES[: self.global_dim]),
            "opp_features": list(OPP_FEATURES[: self.opp_dim]),
            "action_features": list(ACTION_FEATURES[: self.action_dim]),
            "params": params,
        }
        if metadata:
            payload["metadata"] = metadata
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out_path

    def save_bundle(self, pt_path: Path | str, json_path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        pt_p = Path(pt_path)
        pt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": MODEL_FORMAT_V3,
                "global_dim": self.global_dim,
                "opp_slots": self.opp_slots,
                "opp_dim": self.opp_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "num_heads": self.num_heads,
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
            },
            pt_p,
        )
        self.export_java_json(json_path, metadata=metadata)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        device: torch.device | str = "cpu",
    ) -> tuple["AlphaZeroV3Net", dict[str, Any]]:
        model, meta = load_any_checkpoint(path, device=device)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model, meta


class _GradScale(torch.autograd.Function):
    """Forward identity, backward gradient scaling (zero inference/Java parity change)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale >= 1.0 or not x.requires_grad:
        return x
    if scale <= 0.0:
        return x.detach()
    return _GradScale.apply(x, scale)


class AlphaZeroV4Net(nn.Module):
    """V4+Text Entity-Aware 4-Seat Cross-Attention + Target-Entity Binding + Regularized Value Head.

    Sees up to 24 player-visible card entities x 52 dims (20 core attributes + 16 live Forge AST
    ability features + 16 frozen universal Oracle-text SVD features), attends seats over visible
    entities before 4-seat relational self-attention, binds actions to both target seat AND target
    entity, and applies train-only dropout on the 4-seat value head to prevent value memorization.
    Numerically matches java/AlphaZeroNet.java (format='alphazero_v4_entity', < 1e-5 max abs diff).
    """

    model_format: str = MODEL_FORMAT_V4

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        global_dim: int = GLOBAL_DIM,
        opp_slots: int = OPP_SLOTS,
        opp_dim: int = OPP_DIM,
        entity_dim: int = ENTITY_DIM,
        action_dim: int = ACTION_DIM,
        value_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.global_dim = global_dim
        self.opp_slots = opp_slots
        self.opp_dim = opp_dim
        self.entity_dim = entity_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.value_dropout = max(0.0, min(0.6, float(value_dropout)))

        # Residual skip over action features for exact warm-start from 25-param baseline + V4 priors
        self.skip_w = nn.Parameter(torch.zeros(action_dim))

        # Seat encoders: self (slot 0) + 3 shared opponent encoders (slots 1..3)
        self.self_fc = nn.Linear(global_dim, hidden_dim)
        self.self_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_fc = nn.Linear(opp_dim, hidden_dim)
        self.opp_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_ctx_fc = nn.Linear(hidden_dim, hidden_dim)

        # Entity encoder + 1-layer Pre-LN Seat-to-Entity Cross-Attention
        self.ent_fc = nn.Linear(entity_dim, hidden_dim)
        self.ent_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.ent_q_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.ent_q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ent_kv_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.ent_kv_proj = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.ent_out_proj = nn.Linear(hidden_dim, hidden_dim)

        # 1-layer Pre-LN 4-seat Multi-Head Self-Attention + FFN
        self.seat_attn_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.seat_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.seat_out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.seat_ffn_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.seat_ffn_fc1 = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.seat_ffn_fc2 = nn.Linear(2 * hidden_dim, hidden_dim)

        # Primary 4-seat permutation-equivariant winner head (regularized with train-only dropout)
        val_hidden = max(16, hidden_dim // 2)
        self.win_fc1 = nn.Linear(hidden_dim, val_hidden)
        self.win_fc2 = nn.Linear(val_hidden, 1)

        # Training-only auxiliary heads (omitted from Java runtime JSON)
        self.rank_fc = nn.Linear(hidden_dim, 4)
        self.turns_fc = nn.Linear(hidden_dim, 1)

        # Target-Seat + Target-Entity + Set-Context Policy Head (5*H -> H -> 1)
        self.act_fc = nn.Linear(action_dim, hidden_dim)
        self.act_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fuse_fc = nn.Linear(5 * hidden_dim, hidden_dim)
        self.pol_fc = nn.Linear(hidden_dim, 1)

    def encode_seats_and_entities(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode 4 seats + visible entities with Seat->Entity Cross-Attention and 4-Seat Self-Attention."""
        alive = seat_alive.float()  # [B, 4]
        bsz = global_state.size(0)
        e0 = F.silu(self.self_ln(self.self_fc(global_state)))  # [B, H]
        ctx = self.opp_ctx_fc(e0).unsqueeze(1)  # [B, 1, H]
        opp_h = F.silu(self.opp_ln(self.opp_fc(opponents) + ctx)) * alive[:, 1:].unsqueeze(-1)  # [B, 3, H]
        seats = torch.cat([e0.unsqueeze(1), opp_h], dim=1)  # [B, 4, H]

        if entities is None or entities.size(1) == 0:
            ent_h = torch.zeros((bsz, 0, self.hidden_dim), dtype=seats.dtype, device=seats.device)
            ent_mean = torch.zeros((bsz, self.hidden_dim), dtype=seats.dtype, device=seats.device)
        else:
            e_mask = (
                entity_mask.float()
                if entity_mask is not None
                else torch.ones((bsz, entities.size(1)), dtype=seats.dtype, device=seats.device)
            )
            e_valid = e_mask > 0.5  # [B, E]
            ent_h = F.silu(self.ent_ln(self.ent_fc(entities))) * e_mask.unsqueeze(-1)  # [B, E, H]

            has_any = e_valid.any(dim=-1)  # [B]
            if has_any.any():
                n_ent = ent_h.size(1)
                q = self.ent_q_proj(self.ent_q_ln(seats))  # [B, 4, H]
                kv = self.ent_kv_proj(self.ent_kv_ln(ent_h))  # [B, E, 2H]
                k, v = kv.chunk(2, dim=-1)
                q = q.view(bsz, 4, self.num_heads, self.head_dim).transpose(1, 2)  # [B, nh, 4, dh]
                k = k.view(bsz, n_ent, self.num_heads, self.head_dim).transpose(1, 2)  # [B, nh, E, dh]
                v = v.view(bsz, n_ent, self.num_heads, self.head_dim).transpose(1, 2)

                scale = 1.0 / math.sqrt(self.head_dim)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, nh, 4, E]
                scores = scores.masked_fill(~e_valid.unsqueeze(1).unsqueeze(2), -1e9)
                attn = torch.softmax(scores, dim=-1)
                # Zero out attention weights on rows with zero valid entities to avoid phantom softmax(uniform)
                attn = attn * has_any.float().view(bsz, 1, 1, 1)
                cross_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, 4, self.hidden_dim)
                cross_proj = self.ent_out_proj(cross_out) * has_any.float().view(bsz, 1, 1)
                seats = (seats + cross_proj) * alive.unsqueeze(-1)

            ent_cnt = e_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            ent_mean = (ent_h * e_mask.unsqueeze(-1)).sum(dim=1) / ent_cnt

        # 4-Seat Pre-LN Multi-Head Self-Attention
        x = self.seat_attn_ln(seats)
        qkv = self.seat_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, 4, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, 4, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, 4, self.num_heads, self.head_dim).transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        key_mask = (alive > 0.5).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, 4, self.hidden_dim)
        seats = seats + self.seat_out_proj(attn_out)

        # Pre-LN FFN
        ffn_x = self.seat_ffn_ln(seats)
        ffn_out = self.seat_ffn_fc2(F.silu(self.seat_ffn_fc1(ffn_x)))
        seats = (seats + ffn_out) * alive.unsqueeze(-1)

        alive_opp_cnt = alive[:, 1:].sum(dim=-1, keepdim=True).clamp_min(1.0)
        table_ctx = seats[:, 0] + seats[:, 1:].sum(dim=1) / alive_opp_cnt
        return seats, table_ctx, ent_h, ent_mean

    def value_heads(
        self,
        seats: torch.Tensor,
        seat_alive: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 4-seat winner logits/probs, scalar MCTS value, and training auxiliary heads."""
        alive = seat_alive.float() > 0.5
        val_seats = F.dropout(seats, p=self.value_dropout, training=self.training)
        vh = F.dropout(F.silu(self.win_fc1(val_seats)), p=self.value_dropout, training=self.training)
        seat_win_logits = self.win_fc2(vh).squeeze(-1)
        seat_win_logits = seat_win_logits.masked_fill(~alive, -1e9)
        seat_win_probs = torch.softmax(seat_win_logits, dim=-1)
        scalar_value = 2.0 * seat_win_probs[:, 0] - 1.0

        u0 = val_seats[:, 0]
        rank_logits = self.rank_fc(u0)
        turns_pred = self.turns_fc(u0).squeeze(-1)
        return seat_win_logits, seat_win_probs, scalar_value, rank_logits, turns_pred

    def forward_v4(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        target_seats: torch.Tensor | None = None,
        target_entities: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        value_trunk_grad_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Full V4 forward pass with entity cross-attention, target-entity binding, and hierarchical softmax."""
        seats, table_ctx, ent_h, ent_mean = self.encode_seats_and_entities(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            entities=entities,
            entity_mask=entity_mask,
        )
        seats_for_val = _scale_grad(seats, value_trunk_grad_scale)
        seat_win_logits, seat_win_probs, values, rank_logits, turns_pred = self.value_heads(seats_for_val, seat_alive)

        bsz, n_act, _ = actions.shape
        acts = actions[:, :, : self.action_dim]
        ha = F.silu(self.act_ln(self.act_fc(acts)))  # [B, A, H]
        if action_mask is not None:
            m_f = action_mask.float().unsqueeze(-1)
            menu_mean = (ha * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            menu_mean = ha.mean(dim=1, keepdim=True)
        ha_rel = ha - menu_mean

        # Target-seat gather: 0..3 -> seats[:, k], -1 -> table_ctx (slot 4)
        seat_table = torch.cat([seats, table_ctx.unsqueeze(1)], dim=1)  # [B, 5, H]
        if target_seats is None:
            tgt_s_idx = torch.full((bsz, n_act), 4, dtype=torch.long, device=acts.device)
        else:
            valid_s = (target_seats >= 0) & (target_seats < 4)
            tgt_s_idx = torch.where(valid_s, target_seats.clamp(0, 3), torch.full_like(target_seats, 4))
        u_tgt_seat = torch.gather(seat_table, 1, tgt_s_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))

        # Target-entity gather: 0..E-1 (if valid) -> ent_h[:, k], else -> ent_mean (slot E)
        n_ent = ent_h.size(1)
        ent_table = torch.cat([ent_h, ent_mean.unsqueeze(1)], dim=1)  # [B, E+1, H]
        if target_entities is None or n_ent == 0:
            tgt_e_idx = torch.full((bsz, n_act), n_ent, dtype=torch.long, device=acts.device)
        else:
            in_bounds = (target_entities >= 0) & (target_entities < n_ent)
            clamped_e = target_entities.clamp(0, max(0, n_ent - 1))
            if entity_mask is not None:
                ent_is_valid = torch.gather(entity_mask > 0.5, 1, clamped_e)
                in_bounds = in_bounds & ent_is_valid
            tgt_e_idx = torch.where(in_bounds, clamped_e, torch.full_like(target_entities, n_ent))
        u_tgt_ent = torch.gather(ent_table, 1, tgt_e_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))

        u0_exp = seats[:, 0].unsqueeze(1).expand(-1, n_act, -1)
        fused = F.silu(self.fuse_fc(torch.cat([u0_exp, u_tgt_seat, u_tgt_ent, ha, ha_rel], dim=-1)))
        mlp_logits = self.pol_fc(fused).squeeze(-1)
        skip_logits = torch.einsum("bak,k->ba", acts, self.skip_w) + offsets
        logits = skip_logits + mlp_logits

        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        log_probs = hierarchical_log_softmax(logits, group_ids=group_ids, action_mask=action_mask)

        return {
            "logits": logits,
            "log_probs": log_probs,
            "values": values,
            "seat_win_logits": seat_win_logits,
            "seat_win_probs": seat_win_probs,
            "rank_logits": rank_logits,
            "turns_pred": turns_pred,
        }

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        target_seats: torch.Tensor | None = None,
        target_entities: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_v4(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            actions=actions,
            offsets=offsets,
            entities=entities,
            entity_mask=entity_mask,
            target_seats=target_seats,
            target_entities=target_entities,
            action_mask=action_mask,
        )
        return out["logits"], out["values"]

    def warm_start_from_linear_baseline(self, baseline_path: Path | str, mlp_init_scale: float = 0.05) -> None:
        """Initialize skip weights from the proven 25-param baseline + V4 priors and shrink residual heads."""
        data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        weights = data["weights"]
        with torch.no_grad():
            self.skip_w.zero_()
            n = min(len(weights), self.action_dim)
            self.skip_w[:n] = torch.tensor(weights[:n], dtype=self.skip_w.dtype)
            for idx, val in DEFAULT_LAND_AND_SPELL_PRIORS.items():
                if idx >= len(weights) and idx < self.action_dim:
                    self.skip_w[idx] = val
            self.pol_fc.weight.mul_(mlp_init_scale)
            self.pol_fc.bias.zero_()
            self.win_fc2.weight.mul_(mlp_init_scale)
            self.win_fc2.bias.zero_()

    def export_java_json(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Export V4 weights to the exact JSON schema read by java/AlphaZeroNet.java."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = self.state_dict()
        params = {
            k: v.detach().cpu().to(torch.float64).tolist()
            for k, v in sd.items()
            if not k.startswith(("rank_fc.", "turns_fc."))
        }
        payload: dict[str, Any] = {
            "format": MODEL_FORMAT_V4,
            "global_dim": self.global_dim,
            "opp_slots": self.opp_slots,
            "opp_dim": self.opp_dim,
            "entity_dim": self.entity_dim,
            "max_entities": MAX_ENTITIES,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "global_features": list(GLOBAL_FEATURES[: self.global_dim]),
            "opp_features": list(OPP_FEATURES[: self.opp_dim]),
            "entity_features": list(ENTITY_FEATURES[: self.entity_dim]),
            "action_features": list(ACTION_FEATURES[: self.action_dim]),
            "params": params,
        }
        if metadata:
            payload["metadata"] = metadata
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out_path

    def save_bundle(self, pt_path: Path | str, json_path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        pt_p = Path(pt_path)
        pt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": MODEL_FORMAT_V4,
                "global_dim": self.global_dim,
                "opp_slots": self.opp_slots,
                "opp_dim": self.opp_dim,
                "entity_dim": self.entity_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "num_heads": self.num_heads,
                "value_dropout": self.value_dropout,
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
            },
            pt_p,
        )
        self.export_java_json(json_path, metadata=metadata)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        device: torch.device | str = "cpu",
    ) -> tuple["AlphaZeroV4Net", dict[str, Any]]:
        model, meta = load_any_checkpoint(path, device=device)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model, meta


def hl_gauss_targets(
    targets: torch.Tensor,
    bin_centers: torch.Tensor,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Convert scalar value targets into HL-Gauss categorical bin distributions (Farebrother et al., ICML 2024).

    Computes exact Gaussian CDF mass (`torch.erf`) over uniform bin edges centered at `bin_centers`
    (e.g., `torch.linspace(-1.0, 1.0, value_bins)`), truncated and normalized onto the support.

    Args:
        targets: Scalar value targets of arbitrary shape `[*]` (clamped to `[bin_centers[0], bin_centers[-1]]`).
        bin_centers: 1D ascending uniform bin centers `[K]`.
        sigma_ratio: Ratio `sigma / bin_width` (default `0.75`).

    Returns:
        Float32 categorical target distribution of shape `[*, K]` summing to `1.0` along the last dim.
    """
    centers = bin_centers.to(device=targets.device, dtype=torch.float32).reshape(-1)
    num_bins = int(centers.numel())
    if num_bins < 1:
        raise ValueError("bin_centers must be non-empty")
    if num_bins == 1:
        return torch.ones((*targets.shape, 1), device=targets.device, dtype=torch.float32)

    c_min = centers[0]
    c_max = centers[-1]
    bin_width = (c_max - c_min) / float(num_bins - 1)
    half_w = 0.5 * bin_width
    step_idx = torch.arange(num_bins + 1, device=targets.device, dtype=torch.float32)
    edges = (c_min - half_w) + step_idx * bin_width
    sigma = max(1e-6, float(sigma_ratio)) * bin_width
    y = targets.to(device=targets.device, dtype=torch.float32).clamp(c_min, c_max).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - y) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)


class _V5TransformerBlock(nn.Module):
    """ONNX-clean Pre-LN Multi-Head Self-Attention + SiLU FFN block over [4 seats + E entities]."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.attn_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_fc1 = nn.Linear(d_model, ffn_dim)
        self.ffn_fc2 = nn.Linear(ffn_dim, d_model)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D], token_mask: [B, T] float in {0.0, 1.0}."""
        bsz, seq_len, _ = x.shape
        h = self.attn_ln(x)
        qkv = self.qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, nh, T, T]
        key_bias = (1.0 - token_mask).unsqueeze(1).unsqueeze(2) * (-1e9)
        attn = torch.softmax(scores + key_bias, dim=-1)
        attn = self.attn_drop(attn)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + self.attn_drop(self.out_proj(attn_out))

        ffn_h = self.ffn_fc2(self.ffn_drop(F.silu(self.ffn_fc1(self.ffn_ln(x)))))
        x = (x + self.ffn_drop(ffn_h)) * token_mask.unsqueeze(-1)
        return x


class _V11MoETransformerBlock(nn.Module):
    """ONNX-clean DeepSeek-MoE Pre-LN Transformer block (1 Shared Expert + Top-K Routed Specialist Experts).

    Dynamically gathers only the Top-K active expert weights per batch item (`w1[topk_idx]`, `w2[topk_idx]`)
    so ONNX CPU inference performs ZERO FLOPs on inactive experts.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        shared_ffn: int,
        expert_ffn: int,
        num_experts: int,
        top_k: int,
        dropout: float = 0.0,
        resid_scale: float = 1.0 / math.sqrt(2.0),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.shared_ffn = shared_ffn
        self.expert_ffn = expert_ffn
        self.num_experts = num_experts
        self.top_k = top_k

        self.attn_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_ln = nn.LayerNorm(d_model, eps=1e-5)
        # 1 Shared dense expert (always active for universal MTG mechanics)
        self.sh_fc1 = nn.Linear(d_model, shared_ffn)
        self.sh_fc2 = nn.Linear(shared_ffn, d_model)
        # E stacked routed specialist experts: w1 [E, D, F], b1 [E, F], w2 [E, F, D], b2 [E, D]
        self.w1 = nn.Parameter(torch.empty(num_experts, d_model, expert_ffn))
        self.b1 = nn.Parameter(torch.zeros(num_experts, expert_ffn))
        self.w2 = nn.Parameter(torch.empty(num_experts, expert_ffn, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_experts, d_model))
        self.ffn_drop = nn.Dropout(dropout)

        nn.init.normal_(self.w1, mean=0.0, std=0.02)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)
        with torch.no_grad():
            self.w2.mul_(resid_scale)
            self.sh_fc2.weight.mul_(resid_scale)
            self.sh_fc2.bias.zero_()

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
        expert_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, T, D], token_mask: [B, T] float.

        Supports:
        - Sequence-level MoE (`expert_w is None`): `topk_idx: [B, K]`, `topk_w: [B, K]` (gathers only active K experts).
        - Token-level MoE (`expert_w is not None`): `expert_w: [B, T, E]` sparse top-k weights over the same
          `[E, D, F]` / `[E, F, D]` expert weights via batched GEMM (avoids O(B*T*K*D*F) memory blow-up).
        """
        bsz, seq_len, _ = x.shape
        h = self.attn_ln(x)
        qkv = self.qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, nh, T, T]
        key_bias = (1.0 - token_mask).unsqueeze(1).unsqueeze(2) * (-1e9)
        attn = torch.softmax(scores + key_bias, dim=-1)
        attn = self.attn_drop(attn)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        x = x + self.attn_drop(self.out_proj(attn_out))

        hn = self.ffn_ln(x)  # [B, T, D]
        sh = self.sh_fc2(self.ffn_drop(F.silu(self.sh_fc1(hn))))  # [B, T, D]

        if expert_w is not None:
            hn_flat = hn.reshape(1, -1, self.d_model)  # [1, B*T, D]
            ff_mid = self.ffn_drop(F.silu(torch.matmul(hn_flat, self.w1) + self.b1.unsqueeze(1)))  # [E, B*T, F]
            ff_out = torch.matmul(ff_mid, self.w2) + self.b2.unsqueeze(1)  # [E, B*T, D]
            ew_t = expert_w.reshape(-1, self.num_experts).transpose(0, 1).unsqueeze(-1)  # [E, B*T, 1]
            if ew_t.dtype != ff_out.dtype:
                ew_t = ew_t.to(dtype=ff_out.dtype)
            routed = (ff_out * ew_t).sum(dim=0).reshape(bsz, seq_len, self.d_model)  # [B, T, D]
        else:
            w1_sel = self.w1[topk_idx]                  # [B, K, D, F]
            b1_sel = self.b1[topk_idx].unsqueeze(2)     # [B, K, 1, F]
            w2_sel = self.w2[topk_idx]                  # [B, K, F, D]
            b2_sel = self.b2[topk_idx].unsqueeze(2)     # [B, K, 1, D]

            ff_mid = self.ffn_drop(F.silu(torch.matmul(hn.unsqueeze(1), w1_sel) + b1_sel))
            ff = torch.matmul(ff_mid, w2_sel) + b2_sel  # [B, K, T, D]
            routed = (ff * topk_w.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, T, D]
        x = (x + self.ffn_drop(sh + routed)) * token_mask.unsqueeze(-1)
        return x


class _V5EncoderOnnxWrapper(nn.Module):
    """Exportable Graph 1 (`*_encoder.onnx` for V5/V7/V8): runs 1x per state and caches embeddings (+ optional beliefs)."""

    def __init__(
        self,
        net: "AlphaZeroV5TransformerNet",
        export_belief: bool = False,
        export_hand_sem: bool = False,
        export_val_std: bool = False,
    ) -> None:
        super().__init__()
        self.net = net
        self.export_belief = bool(export_belief)
        self.export_hand_sem = bool(export_hand_sem)
        self.export_val_std = bool(export_val_std)

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        enc = self.net.encode_v5(global_state, opponents, seat_alive, entities, entity_mask)
        outs: tuple[torch.Tensor, ...] = (
            enc["seats"],
            enc["table_ctx"],
            enc["ent_h"],
            enc["ent_mean"],
            enc["init_ar_ctx"],
            enc["seat_win_probs"],
            enc["values"],
        )
        if self.export_belief:
            outs = outs + (enc["opp_belief_probs"],)
        if self.export_hand_sem:
            outs = outs + (enc["opp_hand_sem"],)
        if self.export_val_std:
            outs = outs + (enc["val_std"],)
        return outs


class _V9EncoderOnnxWrapper(nn.Module):
    """Exportable Graph 1 (`*_encoder.onnx` for V9): adds `[SELF_DECK]` input and dual-layer opp belief outputs.

    Strictly public/player-visible inputs ONLY; NEVER references the training-only Oracle Critic!
    """

    def __init__(self, net: "AlphaZeroV5TransformerNet", export_val_std: bool = False) -> None:
        super().__init__()
        self.net = net
        self.export_val_std = bool(export_val_std)

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        self_deck: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        enc = self.net.encode_v5(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            entities=entities,
            entity_mask=entity_mask,
            self_deck=self_deck,
        )
        outs: tuple[torch.Tensor, ...] = (
            enc["seats"],
            enc["table_ctx"],
            enc["ent_h"],
            enc["ent_mean"],
            enc["init_ar_ctx"],
            enc["seat_win_probs"],
            enc["values"],
            enc["opp_belief_probs"],
            enc["opp_deck_belief"],
            enc["opp_hand_sem"],
        )
        if self.export_val_std:
            outs = outs + (enc["val_std"],)
        return outs


class _V11EncoderOnnxWrapper(nn.Module):
    """Exportable Graph 1 (`*_encoder.onnx` for V11/V12/V13): adds public action `history` + `history_mask` inputs.

    Strictly public/player-visible inputs ONLY; NEVER references the training-only Oracle Critic,
    Token-Level Oracle Hand Cross-Attention, Latent World Model, or MoE auxiliary load-balancing loss!
    """

    def __init__(self, net: "AlphaZeroV5TransformerNet", export_val_std: bool = False) -> None:
        super().__init__()
        self.net = net
        self.export_val_std = bool(export_val_std)

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        self_deck: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        enc = self.net.encode_v5(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            entities=entities,
            entity_mask=entity_mask,
            self_deck=self_deck,
            history=history,
            history_mask=history_mask,
        )
        outs: tuple[torch.Tensor, ...] = (
            enc["seats"],
            enc["table_ctx"],
            enc["ent_h"],
            enc["ent_mean"],
            enc["init_ar_ctx"],
            enc["seat_win_probs"],
            enc["values"],
            enc["opp_belief_probs"],
            enc["opp_deck_belief"],
            enc["opp_hand_sem"],
        )
        if self.export_val_std:
            outs = outs + (enc["val_std"],)
        return outs


class _V5PointerOnnxWrapper(nn.Module):
    """Exportable Graph 2 (`*_pointer.onnx`): lightweight AlphaStar autoregressive pointer step (<0.15ms)."""

    def __init__(self, net: "AlphaZeroV5TransformerNet") -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        seats: torch.Tensor,
        table_ctx: torch.Tensor,
        ent_h: torch.Tensor,
        ent_mean: torch.Tensor,
        entity_mask: torch.Tensor,
        ar_ctx: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        target_seats: torch.Tensor,
        target_entities: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net.pointer_step_v5(
            seats=seats,
            table_ctx=table_ctx,
            ent_h=ent_h,
            ent_mean=ent_mean,
            entity_mask=entity_mask,
            ar_ctx=ar_ctx,
            actions=actions,
            offsets=offsets,
            target_seats=target_seats,
            target_entities=target_entities,
            action_mask=action_mask,
        )


def _onnx_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """ONNX-opset-17 clean L2 normalization along the last dimension."""
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class AlphaZeroV5TransformerNet(nn.Module):
    """V5/V7/V8/V9/V11 Entity Transformer (+ Optional V11 Public History & DeepSeek-MoE) + AlphaStar Pointer + Dual-Layer Belief.

    - Encodes [1 self + 3 opp (+ V9 [SELF_DECK]) (+ V11 public history tokens) + up to 64 card entities] via L Pre-LN blocks.
    - V9 adds order-invariant own-deck self-awareness (`self_deck`, 56d), dual-layer opponent prediction
      (`opp_deck_belief` 3x56d + `opp_belief_probs` 3x10d + `opp_hand_sem` 3x32d), and explicit
      stop-grad belief-to-decision conditioning feeding opponent reads directly into Value, Policy & ArPointer.
    - V11 optionally adds universal public MTG action-history tokens (`history`, H x 16d) and a DeepSeek-MoE
      routed FFN (1 shared expert + K-of-E continuous state+deck-structure routed experts; zero deck/card IDs).
    - Exports strictly player-visible dual-graph ONNX (`*_encoder.onnx` + `*_pointer.onnx`).
    - Includes training-only Cardsformer state-delta head, 1v1 mulligan_t3 head, MoE load-balancing aux loss,
      and Entity-Level Suphx Privileged Oracle Critic (NEVER exported to ONNX; zero inference hidden-info leakage).
    """

    model_format: str = MODEL_FORMAT_V5

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int | None = None,
        global_dim: int = V5_GLOBAL_DIM,
        opp_slots: int = OPP_SLOTS,
        opp_dim: int = V5_OPP_DIM,
        entity_dim: int = V5_ENTITY_DIM,
        action_dim: int = V5_ACTION_DIM,
        aux_delta_dim: int = V5_AUX_DELTA_DIM,
        belief_dim: int = V7_BELIEF_DIM,
        deck_dim: int = 0,
        hand_sem_dim: int = 0,
        deck_belief_dim: int = 0,
        oracle_priv_dim: int = 0,
        belief_conditioning: bool = False,
        dropout: float = 0.05,
        value_dropout: float = 0.25,
        history_dim: int = 0,
        history_len: int = V11_HISTORY_LEN,
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_shared_ffn: int = 0,
        moe_expert_ffn: int = 0,
        moe_token_level: bool = False,
        moe_aux_free_bias_lr: float = 0.0,
        value_bins: int = 0,
        hl_gauss_sigma_ratio: float = 0.75,
        oracle_hand_token_dim: int = 0,
        oracle_hand_max_tokens: int = V13_OPP_HAND_MAX_TOKENS,
        world_model_enabled: bool = False,
        export_val_std: bool | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        val_bins_i = max(0, int(value_bins))
        if val_bins_i == 1:
            raise ValueError("value_bins must be 0 (disabled) or >= 2")
        self.d_model = hidden_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else 2 * hidden_dim
        self.global_dim = global_dim
        self.opp_slots = opp_slots
        self.opp_dim = opp_dim
        self.entity_dim = entity_dim
        self.action_dim = action_dim
        self.aux_delta_dim = aux_delta_dim
        self.belief_dim = max(V7_BELIEF_DIM, int(belief_dim))
        self.deck_dim = max(0, int(deck_dim))
        self.hand_sem_dim = max(0, int(hand_sem_dim))
        self.deck_belief_dim = max(0, int(deck_belief_dim))
        self.oracle_priv_dim = max(0, int(oracle_priv_dim))
        self.belief_conditioning = bool(belief_conditioning)
        self.dropout_p = max(0.0, min(0.4, float(dropout)))
        self.value_dropout = max(0.0, min(0.6, float(value_dropout)))
        self.history_dim = max(0, int(history_dim))
        self.history_len = max(1, int(history_len))
        self.moe_num_experts = max(0, int(moe_num_experts))
        self.moe_top_k = (
            max(1, min(int(moe_top_k), self.moe_num_experts))
            if self.moe_num_experts > 0
            else max(0, int(moe_top_k))
        )
        self.moe_shared_ffn = (
            (int(moe_shared_ffn) or hidden_dim) if self.moe_num_experts > 0 else max(0, int(moe_shared_ffn))
        )
        self.moe_expert_ffn = (
            (int(moe_expert_ffn) or hidden_dim) if self.moe_num_experts > 0 else max(0, int(moe_expert_ffn))
        )
        self.moe_token_level = bool(moe_token_level) if self.moe_num_experts > 0 else False
        self.moe_aux_free_bias_lr = max(0.0, float(moe_aux_free_bias_lr)) if self.moe_num_experts > 0 else 0.0
        self.value_bins = val_bins_i
        self.hl_gauss_sigma_ratio = max(1e-3, float(hl_gauss_sigma_ratio))
        self.oracle_hand_token_dim = max(0, int(oracle_hand_token_dim))
        self.oracle_hand_max_tokens = max(1, int(oracle_hand_max_tokens))
        self.world_model_enabled = bool(world_model_enabled)
        if export_val_std is None:
            self.export_val_std = bool(
                self.value_bins > 0 and (self.oracle_hand_token_dim > 0 or self.world_model_enabled)
            )
        else:
            self.export_val_std = bool(export_val_std) and (self.value_bins > 0)

        # Residual skip over action features (supports clean baseline warm-start)
        self.skip_w = nn.Parameter(torch.zeros(action_dim))

        # Input projections + learnable token-type embeddings (0=self, 1..3=opp slots, 4=entity)
        self.self_fc = nn.Linear(global_dim, hidden_dim)
        self.self_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_fc = nn.Linear(opp_dim, hidden_dim)
        self.opp_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.opp_ctx_fc = nn.Linear(hidden_dim, hidden_dim)
        self.ent_fc = nn.Linear(entity_dim, hidden_dim)
        self.ent_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.token_type_emb = nn.Parameter(torch.randn(5, hidden_dim) * 0.02)

        # V9 [SELF_DECK] order-invariant remaining-library token
        if self.deck_dim > 0:
            self.deck_fc = nn.Linear(self.deck_dim, hidden_dim)
            self.deck_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
            self.deck_type_emb = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
            self.deck_ar_fc = nn.Linear(hidden_dim, hidden_dim)

        # V11 public MTG action-history event tokens (index 0 = most recent public event; strictly zero hidden info)
        if self.history_dim > 0:
            self.hist_fc = nn.Linear(self.history_dim, hidden_dim)
            self.hist_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
            self.hist_type_emb = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
            self.hist_pos_emb = nn.Parameter(torch.randn(self.history_len, hidden_dim) * 0.02)

        # L-layer Pre-LN Entity Transformer (V5/V9 dense FFN or V11 DeepSeek-MoE FFN)
        if self.moe_num_experts > 0:
            resid_scale = 1.0 / math.sqrt(2.0 * max(1, num_layers))
            self.blocks = nn.ModuleList(
                [
                    _V11MoETransformerBlock(
                        hidden_dim,
                        num_heads,
                        shared_ffn=self.moe_shared_ffn,
                        expert_ffn=self.moe_expert_ffn,
                        num_experts=self.moe_num_experts,
                        top_k=self.moe_top_k,
                        dropout=self.dropout_p,
                        resid_scale=resid_scale,
                    )
                    for _ in range(num_layers)
                ]
            )
            # General continuous router (ZERO deck IDs / ZERO card IDs!)
            # V11 sequence-level routes from [s0, sd_tok] (2*D); V12 token-level routes per-token (D -> E)
            router_hidden = max(64, hidden_dim // 2)
            router_in_dim = hidden_dim if self.moe_token_level else (2 * hidden_dim)
            self.moe_router_fc1 = nn.Linear(router_in_dim, router_hidden)
            self.moe_router_fc2 = nn.Linear(router_hidden, self.moe_num_experts)
            # DeepSeek-V3 auxiliary-loss-free load-balancing bias (affects top-k selection ONLY, never gating weights)
            self.register_buffer("moe_expert_bias", torch.zeros(self.moe_num_experts, dtype=torch.float32))
        else:
            self.blocks = nn.ModuleList(
                [_V5TransformerBlock(hidden_dim, num_heads, self.ffn_dim, dropout=self.dropout_p) for _ in range(num_layers)]
            )
        self.final_ln = nn.LayerNorm(hidden_dim, eps=1e-5)

        # Initial autoregressive context projection: cat([self, table_ctx, ent_mean]) -> D
        self.ar_init_fc = nn.Linear(3 * hidden_dim, hidden_dim)
        self.ar_init_ln = nn.LayerNorm(hidden_dim, eps=1e-5)

        # 4-seat permutation-equivariant Winner Value Head + optional V12 HL-Gauss Categorical Value Head
        val_hidden = max(32, hidden_dim // 2)
        self.win_fc1 = nn.Linear(hidden_dim, val_hidden)
        self.win_fc2 = nn.Linear(val_hidden, 1)
        if self.value_bins > 0:
            self.val_bins_fc = nn.Linear(val_hidden, self.value_bins)
            nn.init.normal_(self.val_bins_fc.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.val_bins_fc.bias)
            self.register_buffer(
                "val_bin_centers",
                torch.linspace(-1.0, 1.0, self.value_bins, dtype=torch.float32),
            )
        self.rank_fc = nn.Linear(hidden_dim, 4)
        self.turns_fc = nn.Linear(hidden_dim, 1)
        if self.deck_dim > 0:
            self.mulligan_t3_fc = nn.Linear(hidden_dim, 1)

        # AlphaStar Autoregressive Pointer Decoder + Gated Context Updater
        self.act_fc = nn.Linear(action_dim, hidden_dim)
        self.act_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fuse_fc = nn.Linear(5 * hidden_dim, hidden_dim)
        self.pol_fc = nn.Linear(hidden_dim, 1)
        self.ptr_q = nn.Linear(hidden_dim, hidden_dim)
        self.ptr_k = nn.Linear(hidden_dim, hidden_dim)

        self.ar_gate_fc = nn.Linear(2 * hidden_dim, hidden_dim)
        self.ar_upd_fc = nn.Linear(2 * hidden_dim, hidden_dim)
        self.ar_upd_ln = nn.LayerNorm(hidden_dim, eps=1e-5)

        # Training-only Cardsformer Auxiliary Post-Action/Next-Turn State-Delta Head (NOT exported to ONNX)
        self.delta_fc1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.delta_fc2 = nn.Linear(hidden_dim, aux_delta_dim)

        # Opponent Tactical Hand Belief Head (3d V7, 6d V8, 10d V9; sigmoid probs exported in ONNX)
        belief_hidden = max(32, hidden_dim // 2)
        self.belief_fc1 = nn.Linear(hidden_dim, belief_hidden)
        self.belief_fc2 = nn.Linear(belief_hidden, self.belief_dim)

        # V9 Opponent Hidden-Hand Semantic Centroid Head (32d L2-normalized dense Oracle mean)
        if self.hand_sem_dim > 0:
            self.hand_sem_fc1 = nn.Linear(hidden_dim, belief_hidden)
            self.hand_sem_fc2 = nn.Linear(belief_hidden, self.hand_sem_dim)

        # V9 Opponent Deck Profile Belief Head (24d structural densities + 32d semantic centroid = 56d)
        self.deck_belief_struct_dim = min(V9_DECK_STRUCT_DIM, self.deck_belief_dim)
        self.deck_belief_sem_dim = max(0, self.deck_belief_dim - self.deck_belief_struct_dim)
        if self.deck_belief_dim > 0:
            deck_bel_hidden = max(64, hidden_dim // 2)
            self.deck_belief_fc1 = nn.Linear(hidden_dim, deck_bel_hidden)
            self.deck_belief_struct_fc = nn.Linear(deck_bel_hidden, self.deck_belief_struct_dim)
            if self.deck_belief_sem_dim > 0:
                self.deck_belief_sem_fc = nn.Linear(deck_bel_hidden, self.deck_belief_sem_dim)

        # V9 Explicit Belief-to-Decision Conditioning (stop-grad belief projection back into seats)
        if self.belief_conditioning:
            cond_in_dim = self.belief_dim + self.hand_sem_dim + self.deck_belief_dim
            self.belief_cond_fc = nn.Linear(cond_in_dim, hidden_dim)
            self.belief_cond_ln = nn.LayerNorm(hidden_dim, eps=1e-5)
            self.belief_self_fc = nn.Linear(hidden_dim, hidden_dim)

        # Training-only Suphx Privileged Oracle Critic (NEVER exported to ONNX; zero inference hidden-info leakage!)
        if self.oracle_priv_dim > 0:
            # Per-seat input: [s_det (H), all_opp_priv (3*P), seat_own_priv (P), seat_id_onehot (4)]
            # Explicitly breaks per-seat softmax cancellation so opponent hidden-hand strength directly shifts
            # seat-relative win probabilities even on symmetric public boards!
            oracle_in_dim = hidden_dim + (opp_slots + 1) * self.oracle_priv_dim + 4
            oracle_mid = max(64, hidden_dim // 2)
            self.oracle_fc1 = nn.Linear(oracle_in_dim, oracle_mid)
            self.oracle_ln = nn.LayerNorm(oracle_mid, eps=1e-5)
            self.oracle_fc_mid = nn.Linear(oracle_mid, val_hidden)
            self.oracle_fc2 = nn.Linear(val_hidden, 1)
        else:
            oracle_in_dim = hidden_dim + opp_slots * self.belief_dim
            self.oracle_fc1 = nn.Linear(oracle_in_dim, val_hidden)
            self.oracle_fc2 = nn.Linear(val_hidden, 1)

        # V13 Training-only Token-Level Privileged Opponent Hand Cross-Attention (NEVER exported to ONNX!)
        if self.oracle_hand_token_dim > 0:
            hand_heads = 4 if hidden_dim % 4 == 0 else (2 if hidden_dim % 2 == 0 else 1)
            self.oracle_hand_proj = nn.Linear(self.oracle_hand_token_dim, hidden_dim)
            self.oracle_hand_slot_emb = nn.Parameter(torch.zeros(opp_slots, 1, hidden_dim))
            self.oracle_hand_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=hand_heads,
                batch_first=True,
            )
            # Zero-initialized residual gate so warm-starting from V12 starts identically to V12 with zero shock
            self.oracle_hand_gate = nn.Linear(hidden_dim, val_hidden)
            nn.init.zeros_(self.oracle_hand_gate.weight)
            nn.init.zeros_(self.oracle_hand_gate.bias)

        # V13 Training-only EfficientZero-Style Latent Next-Turn World-Model Dynamics Head (NEVER exported to ONNX!)
        if self.world_model_enabled:
            self.world_act_proj = nn.Linear(action_dim, hidden_dim)
            self.world_dyn_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim, eps=1e-5),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

    @property
    def is_v9(self) -> bool:
        return self.deck_dim > 0 or self.deck_belief_dim > 0 or self.hand_sem_dim > 0

    @property
    def is_v11(self) -> bool:
        return self.history_dim > 0 or self.moe_num_experts > 0

    @property
    def is_v12(self) -> bool:
        return (
            self.value_bins > 0
            or self.moe_token_level
            or self.moe_aux_free_bias_lr > 0.0
            or self.history_len > V11_HISTORY_LEN
        )

    @property
    def is_v13(self) -> bool:
        return self.oracle_hand_token_dim > 0 or self.world_model_enabled or self.export_val_std

    @torch.no_grad()
    def update_moe_expert_bias(
        self,
        expert_load: torch.Tensor,
        lr: float | None = None,
        clamp_val: float = 0.5,
    ) -> torch.Tensor | None:
        """DeepSeek-V3 auxiliary-loss-free load-balancing bias update.

        Adjusts `moe_expert_bias` by `lr * sign(target_load - expert_load)` where
        `target_load = 1.0 / moe_num_experts`, clamped to `[-clamp_val, +clamp_val]`.
        """
        if self.moe_num_experts <= 0 or not hasattr(self, "moe_expert_bias"):
            return None
        eff_lr = self.moe_aux_free_bias_lr if lr is None else float(lr)
        if eff_lr <= 0.0:
            return self.moe_expert_bias
        load = expert_load.detach().to(device=self.moe_expert_bias.device, dtype=self.moe_expert_bias.dtype)
        if load.shape != self.moe_expert_bias.shape:
            raise ValueError(
                f"expert_load shape {tuple(load.shape)} != moe_expert_bias shape {tuple(self.moe_expert_bias.shape)}"
            )
        target_load = 1.0 / float(self.moe_num_experts)
        delta = eff_lr * torch.sign(target_load - load)
        bound = abs(float(clamp_val))
        self.moe_expert_bias.add_(delta).clamp_(-bound, bound)
        return self.moe_expert_bias

    def encode_v5(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        value_trunk_grad_scale: float = 1.0,
        self_deck: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the L-layer Entity Transformer once per state and produce value + beliefs + cached embeddings."""
        bsz = global_state.size(0)
        alive = seat_alive.float()  # [B, 4]
        opp_alive = alive[:, 1:4].unsqueeze(-1)  # [B, 3, 1]
        e_mask = entity_mask.float()  # [B, E] (E >= 1)

        s0 = F.silu(self.self_ln(self.self_fc(global_state[:, : self.global_dim]))) + self.token_type_emb[0]  # [B, D]
        ctx = self.opp_ctx_fc(s0).unsqueeze(1)  # [B, 1, D]
        opp_h = (
            F.silu(self.opp_ln(self.opp_fc(opponents[:, :, : self.opp_dim]) + ctx))
            + self.token_type_emb[1:4].unsqueeze(0)
        ) * opp_alive
        ent_in = (
            F.silu(self.ent_ln(self.ent_fc(entities[:, :, : self.entity_dim]))) + self.token_type_emb[4]
        ) * e_mask.unsqueeze(-1)

        sd_tok: torch.Tensor | None = None
        if self.deck_dim > 0:
            if self_deck is None:
                sd_in = torch.zeros((bsz, self.deck_dim), dtype=global_state.dtype, device=global_state.device)
            else:
                sd_in = self_deck[:, : self.deck_dim]
            sd_tok = F.silu(self.deck_ln(self.deck_fc(sd_in))) + self.deck_type_emb  # [B, D]

        hist_in: torch.Tensor | None = None
        h_mask: torch.Tensor | None = None
        h_len: Any = 0
        if self.history_dim > 0:
            if history is None or (not torch.onnx.is_in_onnx_export() and history.size(1) == 0):
                h_in = torch.zeros((bsz, 1, self.history_dim), dtype=global_state.dtype, device=global_state.device)
                h_mask = torch.zeros((bsz, 1), dtype=alive.dtype, device=alive.device)
            else:
                h_in = history[:, : self.history_len, : self.history_dim]
                if history_mask is None:
                    h_mask = torch.ones((bsz, h_in.shape[1]), dtype=alive.dtype, device=alive.device)
                else:
                    h_mask = history_mask[:, : self.history_len].float()
            h_len = h_in.shape[1]
            pos = self.hist_pos_emb[:h_len]  # [H, D]
            hist_in = (
                F.silu(self.hist_ln(self.hist_fc(h_in)))
                + self.hist_type_emb.unsqueeze(0)
                + pos.unsqueeze(0)
            ) * h_mask.unsqueeze(-1)

        token_parts = [s0.unsqueeze(1), opp_h]
        mask_parts = [alive]
        if sd_tok is not None:
            token_parts.append(sd_tok.unsqueeze(1))
            mask_parts.append(torch.ones((bsz, 1), dtype=alive.dtype, device=alive.device))
        if hist_in is not None and h_mask is not None:
            token_parts.append(hist_in)
            mask_parts.append(h_mask)
        token_parts.append(ent_in)
        mask_parts.append(e_mask)
        tokens = torch.cat(token_parts, dim=1)
        token_mask = torch.cat(mask_parts, dim=1)

        moe_aux_loss: torch.Tensor | None = None
        moe_router_probs: torch.Tensor | None = None
        moe_expert_load: torch.Tensor | None = None
        if self.moe_num_experts > 0:
            if self.moe_token_level:
                router_logits = self.moe_router_fc2(F.silu(self.moe_router_fc1(tokens)))  # [B, T, E_moe]
                router_probs = torch.softmax(router_logits, dim=-1)  # [B, T, E_moe]
                bias = (
                    self.moe_expert_bias
                    if self.moe_expert_bias.dtype == router_probs.dtype
                    else self.moe_expert_bias.to(dtype=router_probs.dtype)
                )
                routing_scores = router_probs + bias  # [B, T, E_moe] (bias affects selection ONLY)
                _, topk_idx = torch.topk(routing_scores, self.moe_top_k, dim=-1)  # [B, T, K]
                topk_w = torch.gather(router_probs, dim=-1, index=topk_idx)  # [B, T, K] unbiased probs
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                expert_w = torch.zeros_like(router_probs).scatter(-1, topk_idx, topk_w)  # [B, T, E_moe]

                if not torch.onnx.is_in_onnx_export():
                    one_hot = (
                        F.one_hot(topk_idx, num_classes=self.moe_num_experts).float().sum(dim=-2)
                        / float(self.moe_top_k)
                    )  # [B, T, E_moe]
                    t_w = token_mask.float().unsqueeze(-1)  # [B, T, 1]
                    t_denom = t_w.sum(dim=(0, 1)).clamp(min=1.0)
                    f_i = (one_hot * t_w).sum(dim=(0, 1)) / t_denom
                    p_i = (router_probs.float() * t_w).sum(dim=(0, 1)) / t_denom
                    moe_aux_loss = (float(self.moe_num_experts) * (f_i.detach() * p_i).sum() - 1.0).clamp(min=0.0)
                    moe_router_probs = router_probs
                    moe_expert_load = f_i.detach()

                for blk in self.blocks:
                    tokens = blk(tokens, token_mask, topk_idx, topk_w, expert_w=expert_w)
            else:
                router_sd = sd_tok if sd_tok is not None else torch.zeros_like(s0)
                router_in = torch.cat([s0, router_sd], dim=-1)  # [B, 2*D]
                router_logits = self.moe_router_fc2(F.silu(self.moe_router_fc1(router_in)))  # [B, E_moe]
                router_probs = torch.softmax(router_logits, dim=-1)  # [B, E_moe]
                bias = (
                    self.moe_expert_bias
                    if self.moe_expert_bias.dtype == router_probs.dtype
                    else self.moe_expert_bias.to(dtype=router_probs.dtype)
                )
                routing_scores = router_probs + bias  # [B, E_moe] (bias affects selection ONLY)
                _, topk_idx = torch.topk(routing_scores, self.moe_top_k, dim=-1)  # [B, K]
                topk_w = torch.gather(router_probs, dim=-1, index=topk_idx)  # [B, K] unbiased probs
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

                if not torch.onnx.is_in_onnx_export():
                    one_hot = (
                        F.one_hot(topk_idx, num_classes=self.moe_num_experts).float().sum(dim=1)
                        / float(self.moe_top_k)
                    )  # [B, E_moe]
                    f_i = one_hot.mean(dim=0)
                    p_i = router_probs.float().mean(dim=0)
                    moe_aux_loss = (float(self.moe_num_experts) * (f_i.detach() * p_i).sum() - 1.0).clamp(min=0.0)
                    moe_router_probs = router_probs
                    moe_expert_load = f_i.detach()

                for blk in self.blocks:
                    tokens = blk(tokens, token_mask, topk_idx, topk_w)
        else:
            for blk in self.blocks:
                tokens = blk(tokens, token_mask)
        tokens = self.final_ln(tokens) * token_mask.unsqueeze(-1)

        seats_raw = tokens[:, :4, :]
        if self.deck_dim > 0:
            self_deck_h: torch.Tensor | None = tokens[:, 4, :]
            ent_h = tokens[:, 5 + h_len :, :] if self.history_dim > 0 else tokens[:, 5:, :]
        else:
            self_deck_h = None
            ent_h = tokens[:, 4 + h_len :, :] if self.history_dim > 0 else tokens[:, 4:, :]

        alive_opp_cnt = alive[:, 1:].sum(dim=1, keepdim=True).clamp(min=1.0)

        # 1. Pure-public opponent belief heads (computed BEFORE belief conditioning to avoid feedback cycle)
        opp_bel_in = _scale_grad(seats_raw[:, 1:4, :], value_trunk_grad_scale)
        opp_bel_in = F.dropout(opp_bel_in, p=self.value_dropout, training=self.training)
        opp_belief_logits = self.belief_fc2(F.silu(self.belief_fc1(opp_bel_in)))
        opp_belief_probs = torch.sigmoid(opp_belief_logits) * opp_alive

        opp_hand_sem: torch.Tensor | None = None
        if self.hand_sem_dim > 0:
            opp_hand_sem_raw = self.hand_sem_fc2(F.silu(self.hand_sem_fc1(opp_bel_in)))
            opp_hand_sem = _onnx_l2_normalize(opp_hand_sem_raw) * opp_alive

        opp_deck_struct_logits: torch.Tensor | None = None
        opp_deck_sem: torch.Tensor | None = None
        opp_deck_belief: torch.Tensor | None = None
        if self.deck_belief_dim > 0:
            db_h = F.silu(self.deck_belief_fc1(opp_bel_in))
            opp_deck_struct_logits = self.deck_belief_struct_fc(db_h)
            opp_deck_struct_probs = torch.sigmoid(opp_deck_struct_logits) * opp_alive
            if self.deck_belief_sem_dim > 0:
                opp_deck_sem_raw = self.deck_belief_sem_fc(db_h)
                opp_deck_sem = _onnx_l2_normalize(opp_deck_sem_raw) * opp_alive
                opp_deck_belief = torch.cat([opp_deck_struct_probs, opp_deck_sem], dim=-1)
            else:
                opp_deck_belief = opp_deck_struct_probs

        # 2. V9 Explicit Belief-to-Decision Conditioning (stop-grad protects belief calibration)
        if self.belief_conditioning:
            bel_parts = [opp_belief_probs.detach()]
            if opp_hand_sem is not None:
                bel_parts.append(opp_hand_sem.detach())
            if opp_deck_belief is not None:
                bel_parts.append(opp_deck_belief.detach())
            bel_vec = torch.cat(bel_parts, dim=-1)  # [B, 3, cond_in_dim]
            bel_opp_emb = F.silu(self.belief_cond_ln(self.belief_cond_fc(bel_vec))) * opp_alive
            bel_summary = bel_opp_emb.sum(dim=1) / alive_opp_cnt  # [B, D]
            seat0_cond = seats_raw[:, 0, :] + self.belief_self_fc(bel_summary)
            opps_cond = (seats_raw[:, 1:4, :] + bel_opp_emb) * opp_alive
            seats = torch.cat([seat0_cond.unsqueeze(1), opps_cond], dim=1)
        else:
            seats = seats_raw

        table_ctx = seats[:, 0] + seats[:, 1:].sum(dim=1) / alive_opp_cnt
        ent_cnt = e_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        ent_mean = (ent_h * e_mask.unsqueeze(-1)).sum(dim=1) / ent_cnt

        ar_init_raw = self.ar_init_fc(torch.cat([seats[:, 0], table_ctx, ent_mean], dim=-1))
        if self_deck_h is not None:
            ar_init_raw = ar_init_raw + self.deck_ar_fc(self_deck_h)
        init_ar_ctx = F.silu(self.ar_init_ln(ar_init_raw))

        # 3. 4-seat Winner Value Head + optional V12 HL-Gauss Categorical Value Head + training aux heads
        val_seats = _scale_grad(seats, value_trunk_grad_scale)
        val_seats = F.dropout(val_seats, p=self.value_dropout, training=self.training)
        vh = F.dropout(F.silu(self.win_fc1(val_seats)), p=self.value_dropout, training=self.training)
        seat_win_logits = self.win_fc2(vh).squeeze(-1) + (1.0 - alive) * (-1e9)
        seat_win_probs = torch.softmax(seat_win_logits, dim=-1)
        win_values = 2.0 * seat_win_probs[:, 0] - 1.0

        val_bins_logits: torch.Tensor | None = None
        hl_gauss_values: torch.Tensor | None = None
        if self.value_bins > 0:
            val_bins_logits = self.val_bins_fc(vh)  # [B, 4, value_bins]
            val_bins_probs = torch.softmax(val_bins_logits, dim=-1)  # [B, 4, value_bins]
            centers = (
                self.val_bin_centers
                if self.val_bin_centers.dtype == val_bins_probs.dtype
                else self.val_bin_centers.to(dtype=val_bins_probs.dtype)
            )
            hl_gauss_mean = torch.matmul(val_bins_probs, centers)  # [B, 4]
            hl_gauss_values = hl_gauss_mean * alive  # [B, 4] in [-1, 1]
            diff = centers - hl_gauss_mean.unsqueeze(-1)  # [B, 4, K]
            val_var = (val_bins_probs * (diff * diff)).sum(dim=-1).clamp(min=0.0)  # [B, 4]
            val_std = torch.sqrt(val_var + 1e-8) * alive  # [B, 4]
            values = 0.5 * win_values + 0.5 * hl_gauss_values[:, 0]
        else:
            values = win_values
            values_4seat = (2.0 * seat_win_probs - 1.0) * alive  # [B, 4]
            val_std = torch.sqrt((1.0 - values_4seat * values_4seat).clamp(min=0.0) + 1e-8) * alive  # [B, 4]

        u0_val = val_seats[:, 0]
        rank_logits = self.rank_fc(u0_val)
        turns_pred = self.turns_fc(u0_val).squeeze(-1)

        out: dict[str, torch.Tensor] = {
            "seats": seats,
            "table_ctx": table_ctx,
            "ent_h": ent_h,
            "ent_mean": ent_mean,
            "init_ar_ctx": init_ar_ctx,
            "seat_win_logits": seat_win_logits,
            "seat_win_probs": seat_win_probs,
            "values": values,
            "val_std": val_std,
            "rank_logits": rank_logits,
            "turns_pred": turns_pred,
            "opp_belief_logits": opp_belief_logits,
            "opp_belief_probs": opp_belief_probs,
        }
        if val_bins_logits is not None and hl_gauss_values is not None:
            out["val_bins_logits"] = val_bins_logits
            out["hl_gauss_values"] = hl_gauss_values
        if opp_hand_sem is not None:
            out["opp_hand_sem"] = opp_hand_sem
        if opp_deck_belief is not None:
            out["opp_deck_belief"] = opp_deck_belief
        if opp_deck_struct_logits is not None:
            out["opp_deck_struct_logits"] = opp_deck_struct_logits
        if opp_deck_sem is not None:
            out["opp_deck_sem"] = opp_deck_sem
        if self.deck_dim > 0:
            out["mulligan_t3_logit"] = self.mulligan_t3_fc(u0_val).squeeze(-1)
        if moe_aux_loss is not None:
            out["moe_aux_loss"] = moe_aux_loss
        if moe_router_probs is not None:
            out["moe_router_probs"] = moe_router_probs
        if moe_expert_load is not None:
            out["moe_expert_load"] = moe_expert_load
        return out

    def _oracle_hand_cross_attn(
        self,
        q_seat0: torch.Tensor,
        opp_alive: torch.Tensor,
        opp_hand_tokens: torch.Tensor,
        opp_hand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly training-only cross-attention from detached seat 0 over hidden opponent hand cards.

        Returns a `[B, 1, val_hidden]` zero-initialized residual (exact zero vector with zero NaN in
        both forward and backward whenever a row has 0 valid hidden opponent cards).
        """
        bsz = q_seat0.size(0)
        tok = opp_hand_tokens.to(device=q_seat0.device, dtype=q_seat0.dtype)
        if tok.ndim == 4:
            n_slots, n_cards, c_dim = tok.size(1), tok.size(2), tok.size(3)
            if c_dim < self.oracle_hand_token_dim:
                pad_c = torch.zeros(
                    (bsz, n_slots, n_cards, self.oracle_hand_token_dim - c_dim),
                    dtype=tok.dtype,
                    device=tok.device,
                )
                tok = torch.cat([tok, pad_c], dim=-1)
            elif c_dim > self.oracle_hand_token_dim:
                tok = tok[:, :, :, : self.oracle_hand_token_dim]
            if n_slots < self.opp_slots:
                pad_s = torch.zeros(
                    (bsz, self.opp_slots - n_slots, n_cards, self.oracle_hand_token_dim),
                    dtype=tok.dtype,
                    device=tok.device,
                )
                tok = torch.cat([tok, pad_s], dim=1)
            elif n_slots > self.opp_slots:
                tok = tok[:, : self.opp_slots, :, :]

            if opp_hand_mask is not None:
                m = opp_hand_mask.to(device=q_seat0.device, dtype=torch.float32)
                if m.ndim == 2:
                    m = m.reshape(bsz, self.opp_slots, n_cards)
                if m.size(1) < self.opp_slots:
                    m = torch.cat(
                        [m, torch.zeros((bsz, self.opp_slots - m.size(1), m.size(2)), device=m.device)],
                        dim=1,
                    )
                elif m.size(1) > self.opp_slots:
                    m = m[:, : self.opp_slots, :]
                if m.size(2) < n_cards:
                    m = torch.cat(
                        [m, torch.zeros((bsz, self.opp_slots, n_cards - m.size(2)), device=m.device)],
                        dim=2,
                    )
                elif m.size(2) > n_cards:
                    m = m[:, :, :n_cards]
                m = (m > 0.5).float()
            else:
                m = (tok.abs().sum(dim=-1) > 0.0).float()

            # Mask out dead opponent slots strictly
            m = m * (opp_alive > 0.5).float()  # [B, 3, M]
            proj = F.silu(self.oracle_hand_proj(tok))
            slot_emb = self.oracle_hand_slot_emb.unsqueeze(0).to(dtype=proj.dtype)
            kv = (proj + slot_emb) * m.to(dtype=proj.dtype).unsqueeze(-1)
            kv = kv.reshape(bsz, self.opp_slots * n_cards, self.d_model)
            m_flat = m.reshape(bsz, self.opp_slots * n_cards)
        elif tok.ndim == 3:
            n_tok, c_dim = tok.size(1), tok.size(2)
            if c_dim < self.oracle_hand_token_dim:
                pad_c = torch.zeros(
                    (bsz, n_tok, self.oracle_hand_token_dim - c_dim),
                    dtype=tok.dtype,
                    device=tok.device,
                )
                tok = torch.cat([tok, pad_c], dim=-1)
            elif c_dim > self.oracle_hand_token_dim:
                tok = tok[:, :, : self.oracle_hand_token_dim]
            if opp_hand_mask is not None:
                m_flat = (opp_hand_mask.to(device=q_seat0.device, dtype=torch.float32).reshape(bsz, -1) > 0.5).float()
                if m_flat.size(1) < n_tok:
                    m_flat = torch.cat(
                        [m_flat, torch.zeros((bsz, n_tok - m_flat.size(1)), device=m_flat.device)],
                        dim=1,
                    )
                else:
                    m_flat = m_flat[:, :n_tok]
            else:
                m_flat = (tok.abs().sum(dim=-1) > 0.0).float()
            proj = F.silu(self.oracle_hand_proj(tok))
            kv = proj * m_flat.to(dtype=proj.dtype).unsqueeze(-1)
        else:
            raise ValueError(f"opp_hand_tokens must be 3D or 4D, got shape {tuple(tok.shape)}")

        if kv.size(1) == 0:
            return torch.zeros(
                (bsz, 1, self.oracle_hand_gate.out_features),
                dtype=q_seat0.dtype,
                device=q_seat0.device,
            )

        has_any = m_flat.sum(dim=-1) > 0.5  # [B] bool
        # Vectorized zero-sync safe key_padding_mask: unmask slot 0 on 0-card rows so softmax never sees all -inf
        kpm = ~(m_flat > 0.5)
        unmask_first = torch.zeros_like(kpm)
        unmask_first[:, 0] = ~has_any
        safe_kpm = kpm & (~unmask_first)

        q = q_seat0 if q_seat0.dtype == kv.dtype else q_seat0.to(dtype=kv.dtype)
        attn_out, _ = self.oracle_hand_attn(q, kv, kv, key_padding_mask=safe_kpm, need_weights=False)
        has_any_f = has_any.to(dtype=attn_out.dtype).view(bsz, 1, 1)
        attn_out = attn_out * has_any_f
        gated = self.oracle_hand_gate(attn_out)
        return gated * has_any.to(dtype=gated.dtype).view(bsz, 1, 1)

    def oracle_critic_forward(
        self,
        seats: torch.Tensor,
        seat_alive: torch.Tensor,
        true_opp_hand: torch.Tensor,
        opp_hand_tokens: torch.Tensor | None = None,
        opp_hand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Training-only Suphx Privileged Oracle Critic (NEVER exported to ONNX).

        Accepts either V8 true_opp_hand `[B, 3, belief_dim]` (when `oracle_priv_dim == 0`) or V9
        rich Entity-Level privileged tensor `[B, 3, 52]` (hidden hand stats + 32d hidden hand Oracle
        semantic centroid + top-3 library land density) when `oracle_priv_dim > 0`, plus optional
        V13 token-level opponent hand cards `opp_hand_tokens` `[B, 3, 7, 36]` & `opp_hand_mask` `[B, 3, 7]`.
        Detaches the shared public trunk so privileged gradients NEVER leak back into public weights.
        """
        alive = seat_alive.float()  # [B, 4]
        bsz = seats.size(0)
        opp_alive = alive[:, 1:4].unsqueeze(-1)  # [B, 3, 1]
        priv_dim = self.oracle_priv_dim if self.oracle_priv_dim > 0 else self.belief_dim
        priv_in = true_opp_hand.float()
        if priv_in.size(-1) < priv_dim:
            pad = torch.zeros(
                (bsz, self.opp_slots, priv_dim - priv_in.size(-1)),
                dtype=priv_in.dtype,
                device=priv_in.device,
            )
            priv_in = torch.cat([priv_in, pad], dim=-1)
        else:
            priv_in = priv_in[:, :, :priv_dim]
        masked_priv = priv_in * opp_alive
        priv_all = masked_priv.reshape(bsz, 1, self.opp_slots * priv_dim).expand(bsz, 4, -1)
        # Strictly detach public trunk so privileged hand info can only teach via explicit KL distillation / AWR
        s_det = F.dropout(seats.detach(), p=self.value_dropout, training=self.training)
        if self.oracle_priv_dim > 0:
            self_zero = torch.zeros((bsz, 1, priv_dim), dtype=masked_priv.dtype, device=masked_priv.device)
            seat_own_priv = torch.cat([self_zero, masked_priv], dim=1)  # [B, 4, priv_dim]
            seat_id = torch.eye(4, dtype=masked_priv.dtype, device=masked_priv.device).unsqueeze(0).expand(bsz, -1, -1)
            oracle_x = torch.cat([s_det, priv_all, seat_own_priv, seat_id], dim=-1)
            h1 = F.dropout(
                F.silu(self.oracle_ln(self.oracle_fc1(oracle_x))),
                p=self.value_dropout,
                training=self.training,
            )
            oh = F.dropout(F.silu(self.oracle_fc_mid(h1)), p=self.value_dropout, training=self.training)
        else:
            oh = F.dropout(
                F.silu(self.oracle_fc1(torch.cat([s_det, priv_all], dim=-1))),
                p=self.value_dropout,
                training=self.training,
            )
        if self.oracle_hand_token_dim > 0 and opp_hand_tokens is not None:
            hand_res = self._oracle_hand_cross_attn(
                q_seat0=s_det[:, 0:1, :],
                opp_alive=opp_alive,
                opp_hand_tokens=opp_hand_tokens,
                opp_hand_mask=opp_hand_mask,
            )
            oh = torch.cat([oh[:, 0:1, :] + hand_res.to(dtype=oh.dtype), oh[:, 1:, :]], dim=1)
        oracle_logits = self.oracle_fc2(oh).squeeze(-1) + (1.0 - alive) * (-1e9)
        oracle_probs = torch.softmax(oracle_logits, dim=-1)
        oracle_values = 2.0 * oracle_probs[:, 0] - 1.0
        return {
            "oracle_seat_logits": oracle_logits,
            "oracle_seat_probs": oracle_probs,
            "oracle_values": oracle_values,
        }

    def predict_next_latent(
        self,
        table_ctx: torch.Tensor,
        chosen_action_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Training-only EfficientZero-style latent next-turn world-model predictor (NEVER exported to ONNX).

        Maps `(table_ctx [B, D], chosen_action_feat [B, action_dim]) -> L2-normalized predicted next-turn
        latent `[B, D]` in float32.
        """
        if not self.world_model_enabled:
            raise RuntimeError("predict_next_latent requires world_model_enabled=True")
        act = chosen_action_feat.to(device=table_ctx.device, dtype=table_ctx.dtype)
        if act.size(-1) < self.action_dim:
            pad = torch.zeros(
                (*act.shape[:-1], self.action_dim - act.size(-1)),
                dtype=act.dtype,
                device=act.device,
            )
            act = torch.cat([act, pad], dim=-1)
        elif act.size(-1) > self.action_dim:
            act = act[..., : self.action_dim]
        a_emb = F.silu(self.world_act_proj(act))
        dyn_in = torch.cat([table_ctx.to(dtype=a_emb.dtype), a_emb], dim=-1)
        pred_raw = table_ctx.to(dtype=a_emb.dtype) + self.world_dyn_mlp(dyn_in)
        return F.normalize(pred_raw.float(), dim=-1, eps=1e-6)

    def pointer_step_v5(
        self,
        seats: torch.Tensor,
        table_ctx: torch.Tensor,
        ent_h: torch.Tensor,
        ent_mean: torch.Tensor,
        entity_mask: torch.Tensor,
        ar_ctx: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        target_seats: torch.Tensor,
        target_entities: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single autoregressive pointer step scoring A candidates and returning next_ar_ctx[B, A, D]."""
        act_mask_f = action_mask.float()  # [B, A]
        acts = actions[:, :, : self.action_dim]
        ha = F.silu(self.act_ln(self.act_fc(acts)))  # [B, A, D]

        m_f = act_mask_f.unsqueeze(-1)
        menu_mean = (ha * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        ha_rel = ha - menu_mean

        # Dynamic-shape-safe target-seat gather (0..3 -> seats, else -> table_ctx at index 4)
        seat_table = torch.cat([seats, table_ctx.unsqueeze(1)], dim=1)  # [B, 5, D]
        valid_s = (target_seats >= 0) & (target_seats < 4)
        tgt_s_idx = torch.where(valid_s, torch.clamp(target_seats, 0, 3), torch.full_like(target_seats, 4))
        u_tgt_seat = torch.gather(seat_table, 1, tgt_s_idx.unsqueeze(-1).expand(-1, -1, self.d_model))

        # Dynamic-shape-safe target-entity gather (0..E-1 if valid -> ent_h, else -> ent_mean at index E)
        ent_table = torch.cat([ent_h, ent_mean.unsqueeze(1)], dim=1)  # [B, E+1, D]
        n_ent_t = torch.ones_like(entity_mask, dtype=torch.long).sum(dim=1, keepdim=True)  # [B, 1] == E
        max_e = n_ent_t - 1
        clamped_e = torch.minimum(torch.clamp(target_entities, min=0), max_e)
        ent_valid_at_idx = torch.gather(entity_mask.float(), 1, clamped_e) > 0.5
        in_bounds = (target_entities >= 0) & (target_entities < n_ent_t) & ent_valid_at_idx
        tgt_e_idx = torch.where(in_bounds, clamped_e, n_ent_t.expand_as(target_entities))
        u_tgt_ent = torch.gather(ent_table, 1, tgt_e_idx.unsqueeze(-1).expand(-1, -1, self.d_model))

        ar_exp = ar_ctx.unsqueeze(1).expand(-1, acts.shape[1], -1)  # [B, A, D]
        fused = F.silu(self.fuse_fc(torch.cat([ar_exp, u_tgt_seat, u_tgt_ent, ha, ha_rel], dim=-1)))

        # AlphaStar Bilinear Pointer + Residual Action Skip + MLP Logits
        q_ptr = self.ptr_q(ar_ctx).unsqueeze(1)  # [B, 1, D]
        k_ptr = self.ptr_k(u_tgt_ent + ha)  # [B, A, D]
        ptr_dot = (q_ptr * k_ptr).sum(dim=-1) * (1.0 / math.sqrt(self.d_model))
        skip_logits = torch.matmul(acts, self.skip_w) + offsets
        logits = skip_logits + self.pol_fc(fused).squeeze(-1) + ptr_dot
        logits = logits + (1.0 - act_mask_f) * (-1e9)

        # Gated Residual update producing next_ar_ctx[B, A, D] for autoregressive chaining
        ar_in = torch.cat([ar_exp, fused], dim=-1)
        ar_gate = torch.sigmoid(self.ar_gate_fc(ar_in))
        ar_upd = F.silu(self.ar_upd_fc(ar_in))
        next_ar_ctx = self.ar_upd_ln(ar_exp + ar_gate * (ar_upd - ar_exp))
        return logits, next_ar_ctx

    def predict_state_delta(self, init_ar_ctx: torch.Tensor, chosen_next_ar_ctx: torch.Tensor) -> torch.Tensor:
        """Training-only Cardsformer auxiliary head predicting 8-dim post-action / next-turn state delta."""
        h = F.silu(self.delta_fc1(torch.cat([init_ar_ctx, chosen_next_ar_ctx], dim=-1)))
        return self.delta_fc2(h)

    def forward_v5(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        target_seats: torch.Tensor | None = None,
        target_entities: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        group_ids: torch.Tensor | None = None,
        ar_ctx: torch.Tensor | None = None,
        chosen_indices: torch.Tensor | None = None,
        value_trunk_grad_scale: float = 1.0,
        self_deck: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        true_opp_hand: torch.Tensor | None = None,
        opp_hand_tokens: torch.Tensor | None = None,
        opp_hand_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full V5/V8/V9/V11/V12/V13 forward pass + Cardsformer aux delta + optional train-only Oracle Critic."""
        bsz, n_act, _ = actions.shape
        device = actions.device
        dtype = actions.dtype

        if entities is None or entities.size(1) == 0:
            entities = torch.zeros((bsz, 1, self.entity_dim), dtype=dtype, device=device)
            entity_mask = torch.zeros((bsz, 1), dtype=dtype, device=device)
        elif entity_mask is None:
            entity_mask = torch.ones((bsz, entities.size(1)), dtype=dtype, device=device)
        else:
            entity_mask = entity_mask.float()

        if target_seats is None:
            target_seats = torch.full((bsz, n_act), -1, dtype=torch.long, device=device)
        if target_entities is None:
            target_entities = torch.full((bsz, n_act), -1, dtype=torch.long, device=device)
        if action_mask is None:
            action_mask_f = torch.ones((bsz, n_act), dtype=dtype, device=device)
            action_mask_b: torch.Tensor | None = None
        else:
            action_mask_f = action_mask.float()
            action_mask_b = action_mask > 0.5

        enc = self.encode_v5(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            entities=entities,
            entity_mask=entity_mask,
            value_trunk_grad_scale=value_trunk_grad_scale,
            self_deck=self_deck,
            history=history,
            history_mask=history_mask,
        )
        cur_ar_ctx = enc["init_ar_ctx"] if ar_ctx is None else ar_ctx
        logits, next_ar_ctx = self.pointer_step_v5(
            seats=enc["seats"],
            table_ctx=enc["table_ctx"],
            ent_h=enc["ent_h"],
            ent_mean=enc["ent_mean"],
            entity_mask=entity_mask,
            ar_ctx=cur_ar_ctx,
            actions=actions,
            offsets=offsets,
            target_seats=target_seats,
            target_entities=target_entities,
            action_mask=action_mask_f,
        )
        log_probs = hierarchical_log_softmax(logits, group_ids=group_ids, action_mask=action_mask_b)

        out: dict[str, torch.Tensor] = {
            **enc,
            "logits": logits,
            "log_probs": log_probs,
            "next_ar_ctx": next_ar_ctx,
        }
        if chosen_indices is not None:
            c_idx = chosen_indices.clamp(0, max(0, n_act - 1)).view(bsz, 1, 1).expand(-1, 1, self.d_model)
            chosen_ar = torch.gather(next_ar_ctx, 1, c_idx).squeeze(1)
            out["state_delta_pred"] = self.predict_state_delta(enc["init_ar_ctx"], chosen_ar)
        if true_opp_hand is not None or (opp_hand_tokens is not None and self.oracle_hand_token_dim > 0):
            if true_opp_hand is None:
                priv_dim = self.oracle_priv_dim if self.oracle_priv_dim > 0 else self.belief_dim
                priv_in = torch.zeros((bsz, self.opp_slots, priv_dim), dtype=dtype, device=device)
            else:
                priv_in = true_opp_hand
            out.update(
                self.oracle_critic_forward(
                    seats=enc["seats"],
                    seat_alive=seat_alive,
                    true_opp_hand=priv_in,
                    opp_hand_tokens=opp_hand_tokens,
                    opp_hand_mask=opp_hand_mask,
                )
            )
        return out

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        actions: torch.Tensor,
        offsets: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        target_seats: torch.Tensor | None = None,
        target_entities: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        self_deck: torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        opp_hand_tokens: torch.Tensor | None = None,
        opp_hand_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_v5(
            global_state=global_state,
            opponents=opponents,
            seat_alive=seat_alive,
            actions=actions,
            offsets=offsets,
            entities=entities,
            entity_mask=entity_mask,
            target_seats=target_seats,
            target_entities=target_entities,
            action_mask=action_mask,
            self_deck=self_deck,
            history=history,
            history_mask=history_mask,
            opp_hand_tokens=opp_hand_tokens,
            opp_hand_mask=opp_hand_mask,
        )
        return out["logits"], out["values"]

    def warm_start_from_linear_baseline(self, baseline_path: Path | str, mlp_init_scale: float = 0.05) -> None:
        """Initialize skip weights from the 25-param baseline + V5/V9 priors and shrink residual heads."""
        data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        weights = data["weights"]
        with torch.no_grad():
            self.skip_w.zero_()
            n = min(len(weights), self.action_dim)
            self.skip_w[:n] = torch.tensor(weights[:n], dtype=self.skip_w.dtype)
            for idx, val in DEFAULT_LAND_AND_SPELL_PRIORS.items():
                if idx >= len(weights) and idx < self.action_dim:
                    self.skip_w[idx] = val
            self.pol_fc.weight.mul_(mlp_init_scale)
            self.pol_fc.bias.zero_()
            self.ptr_q.weight.mul_(mlp_init_scale)
            self.ptr_q.bias.zero_()
            self.win_fc2.weight.mul_(mlp_init_scale)
            self.win_fc2.bias.zero_()
            if self.value_bins > 0:
                self.val_bins_fc.weight.mul_(mlp_init_scale)
                self.val_bins_fc.bias.zero_()

    def export_onnx_v5(
        self,
        manifest_path: Path | str,
        metadata: dict[str, Any] | None = None,
        opset_version: int = 17,
        export_belief: bool | None = None,
        export_val_std: bool | None = None,
    ) -> Path:
        """Export V5/V8/V9/V11/V12/V13 dual-graph ONNX bundle (`*_encoder.onnx`, `*_pointer.onnx`) + manifest JSON."""
        manifest_p = Path(manifest_path)
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        stem = manifest_p.stem
        enc_name = f"{stem}_encoder.onnx"
        ptr_name = f"{stem}_pointer.onnx"
        enc_path = manifest_p.parent / enc_name
        ptr_path = manifest_p.parent / ptr_name

        use_v9_graph = self.deck_dim > 0 and self.deck_belief_dim > 0 and self.hand_sem_dim > 0
        if self.history_dim > 0 and not use_v9_graph:
            raise ValueError(
                "V11 history ONNX export requires V9 heads (deck_dim > 0, deck_belief_dim > 0, hand_sem_dim > 0)."
            )
        use_v11_graph = self.history_dim > 0 and use_v9_graph
        include_belief = (
            bool(export_belief)
            if export_belief is not None
            else (use_v9_graph or self.belief_dim >= V8_BELIEF_DIM or self.opp_dim >= V8_OPP_DIM)
        )
        include_val_std = (
            (self.export_val_std if export_val_std is None else bool(export_val_std))
            and (self.value_bins > 0)
        )

        was_training = self.training
        orig_device = next(self.parameters()).device
        self.eval()
        self.to("cpu")
        try:
            ptr_wrapper = _V5PointerOnnxWrapper(self).eval()

            enc_b = 2 if (self.moe_num_experts > 0 or self.history_dim > 0) else 1
            d_global = torch.zeros((enc_b, self.global_dim), dtype=torch.float32)
            d_opp = torch.zeros((enc_b, self.opp_slots, self.opp_dim), dtype=torch.float32)
            d_alive = torch.ones((enc_b, 4), dtype=torch.float32)
            d_ent = torch.zeros((enc_b, 4, self.entity_dim), dtype=torch.float32)
            d_emask = torch.ones((enc_b, 4), dtype=torch.float32)

            with torch.no_grad():
                if use_v11_graph:
                    enc_v11 = _V11EncoderOnnxWrapper(self, export_val_std=include_val_std).eval()
                    d_deck = torch.zeros((enc_b, self.deck_dim), dtype=torch.float32)
                    trace_h = min(4, self.history_len)
                    d_hist = torch.zeros((enc_b, trace_h, self.history_dim), dtype=torch.float32)
                    d_hmask = torch.ones((enc_b, trace_h), dtype=torch.float32)
                    enc_input_names = [
                        "global_state",
                        "opponents",
                        "seat_alive",
                        "self_deck",
                        "entities",
                        "entity_mask",
                        "history",
                        "history_mask",
                    ]
                    enc_output_names = [
                        "seats",
                        "table_ctx",
                        "ent_h",
                        "ent_mean",
                        "init_ar_ctx",
                        "seat_win_probs",
                        "values",
                        "opp_belief_probs",
                        "opp_deck_belief",
                        "opp_hand_sem",
                    ]
                    enc_dynamic_axes: dict[str, dict[int, str]] = {
                        "global_state": {0: "B"},
                        "opponents": {0: "B"},
                        "seat_alive": {0: "B"},
                        "self_deck": {0: "B"},
                        "entities": {0: "B", 1: "E"},
                        "entity_mask": {0: "B", 1: "E"},
                        "history": {0: "B", 1: "H"},
                        "history_mask": {0: "B", 1: "H"},
                        "seats": {0: "B"},
                        "table_ctx": {0: "B"},
                        "ent_h": {0: "B", 1: "E"},
                        "ent_mean": {0: "B"},
                        "init_ar_ctx": {0: "B"},
                        "seat_win_probs": {0: "B"},
                        "values": {0: "B"},
                        "opp_belief_probs": {0: "B"},
                        "opp_deck_belief": {0: "B"},
                        "opp_hand_sem": {0: "B"},
                    }
                    if include_val_std:
                        enc_output_names.append("val_std")
                        enc_dynamic_axes["val_std"] = {0: "B"}
                    torch.onnx.export(
                        enc_v11,
                        (d_global, d_opp, d_alive, d_deck, d_ent, d_emask, d_hist, d_hmask),
                        str(enc_path),
                        input_names=enc_input_names,
                        output_names=enc_output_names,
                        dynamic_axes=enc_dynamic_axes,
                        opset_version=opset_version,
                        do_constant_folding=True,
                        dynamo=False,
                    )
                elif use_v9_graph:
                    enc_v9 = _V9EncoderOnnxWrapper(self, export_val_std=include_val_std).eval()
                    d_deck = torch.zeros((enc_b, self.deck_dim), dtype=torch.float32)
                    enc_input_names = [
                        "global_state",
                        "opponents",
                        "seat_alive",
                        "self_deck",
                        "entities",
                        "entity_mask",
                    ]
                    enc_output_names = [
                        "seats",
                        "table_ctx",
                        "ent_h",
                        "ent_mean",
                        "init_ar_ctx",
                        "seat_win_probs",
                        "values",
                        "opp_belief_probs",
                        "opp_deck_belief",
                        "opp_hand_sem",
                    ]
                    enc_dynamic_axes = {
                        "global_state": {0: "B"},
                        "opponents": {0: "B"},
                        "seat_alive": {0: "B"},
                        "self_deck": {0: "B"},
                        "entities": {0: "B", 1: "E"},
                        "entity_mask": {0: "B", 1: "E"},
                        "seats": {0: "B"},
                        "table_ctx": {0: "B"},
                        "ent_h": {0: "B", 1: "E"},
                        "ent_mean": {0: "B"},
                        "init_ar_ctx": {0: "B"},
                        "seat_win_probs": {0: "B"},
                        "values": {0: "B"},
                        "opp_belief_probs": {0: "B"},
                        "opp_deck_belief": {0: "B"},
                        "opp_hand_sem": {0: "B"},
                    }
                    if include_val_std:
                        enc_output_names.append("val_std")
                        enc_dynamic_axes["val_std"] = {0: "B"}
                    torch.onnx.export(
                        enc_v9,
                        (d_global, d_opp, d_alive, d_deck, d_ent, d_emask),
                        str(enc_path),
                        input_names=enc_input_names,
                        output_names=enc_output_names,
                        dynamic_axes=enc_dynamic_axes,
                        opset_version=opset_version,
                        do_constant_folding=True,
                        dynamo=False,
                    )
                else:
                    include_hand_sem = bool(include_belief and self.hand_sem_dim > 0)
                    enc_wrapper = _V5EncoderOnnxWrapper(
                        self,
                        export_belief=include_belief,
                        export_hand_sem=include_hand_sem,
                        export_val_std=include_val_std,
                    ).eval()
                    enc_output_names = [
                        "seats",
                        "table_ctx",
                        "ent_h",
                        "ent_mean",
                        "init_ar_ctx",
                        "seat_win_probs",
                        "values",
                    ]
                    enc_dynamic_axes = {
                        "global_state": {0: "B"},
                        "opponents": {0: "B"},
                        "seat_alive": {0: "B"},
                        "entities": {0: "B", 1: "E"},
                        "entity_mask": {0: "B", 1: "E"},
                        "seats": {0: "B"},
                        "table_ctx": {0: "B"},
                        "ent_h": {0: "B", 1: "E"},
                        "ent_mean": {0: "B"},
                        "init_ar_ctx": {0: "B"},
                        "seat_win_probs": {0: "B"},
                        "values": {0: "B"},
                    }
                    if include_belief:
                        enc_output_names.append("opp_belief_probs")
                        enc_dynamic_axes["opp_belief_probs"] = {0: "B"}
                    if include_hand_sem:
                        enc_output_names.append("opp_hand_sem")
                        enc_dynamic_axes["opp_hand_sem"] = {0: "B"}
                    if include_val_std:
                        enc_output_names.append("val_std")
                        enc_dynamic_axes["val_std"] = {0: "B"}

                    torch.onnx.export(
                        enc_wrapper,
                        (d_global, d_opp, d_alive, d_ent, d_emask),
                        str(enc_path),
                        input_names=["global_state", "opponents", "seat_alive", "entities", "entity_mask"],
                        output_names=enc_output_names,
                        dynamic_axes=enc_dynamic_axes,
                        opset_version=opset_version,
                        do_constant_folding=True,
                        dynamo=False,
                    )

                d_seats = torch.zeros((1, 4, self.d_model), dtype=torch.float32)
                d_tctx = torch.zeros((1, self.d_model), dtype=torch.float32)
                d_enth = torch.zeros((1, 4, self.d_model), dtype=torch.float32)
                d_entm = torch.zeros((1, self.d_model), dtype=torch.float32)
                d_ptr_emask = torch.ones((1, 4), dtype=torch.float32)
                d_ar = torch.zeros((1, self.d_model), dtype=torch.float32)
                d_acts = torch.zeros((1, 5, self.action_dim), dtype=torch.float32)
                d_offs = torch.zeros((1, 5), dtype=torch.float32)
                d_ts = torch.tensor([[-1, -1, 0, 1, 2]], dtype=torch.long)
                d_te = torch.tensor([[-1, -1, 0, 1, 3]], dtype=torch.long)
                d_amask = torch.ones((1, 5), dtype=torch.float32)

                torch.onnx.export(
                    ptr_wrapper,
                    (d_seats, d_tctx, d_enth, d_entm, d_ptr_emask, d_ar, d_acts, d_offs, d_ts, d_te, d_amask),
                    str(ptr_path),
                    input_names=[
                        "seats",
                        "table_ctx",
                        "ent_h",
                        "ent_mean",
                        "entity_mask",
                        "ar_ctx",
                        "actions",
                        "offsets",
                        "target_seats",
                        "target_entities",
                        "action_mask",
                    ],
                    output_names=["logits", "next_ar_ctx"],
                    dynamic_axes={
                        "seats": {0: "B"},
                        "table_ctx": {0: "B"},
                        "ent_h": {0: "B", 1: "E"},
                        "ent_mean": {0: "B"},
                        "entity_mask": {0: "B", 1: "E"},
                        "ar_ctx": {0: "B"},
                        "actions": {0: "B", 1: "A"},
                        "offsets": {0: "B", 1: "A"},
                        "target_seats": {0: "B", 1: "A"},
                        "target_entities": {0: "B", 1: "A"},
                        "action_mask": {0: "B", 1: "A"},
                        "logits": {0: "B", 1: "A"},
                        "next_ar_ctx": {0: "B", 1: "A"},
                    },
                    opset_version=opset_version,
                    do_constant_folding=True,
                    dynamo=False,
                )
        finally:
            self.to(orig_device)
            self.train(was_training)

        payload: dict[str, Any] = {
            "format": MODEL_FORMAT_V5_ONNX,
            "encoder_onnx": enc_name,
            "pointer_onnx": ptr_name,
            "global_dim": self.global_dim,
            "opp_slots": self.opp_slots,
            "opp_dim": self.opp_dim,
            "entity_dim": self.entity_dim,
            "max_entities": V5_MAX_ENTITIES,
            "action_dim": self.action_dim,
            "belief_dim": self.belief_dim,
            "deck_dim": self.deck_dim,
            "hand_sem_dim": self.hand_sem_dim,
            "deck_belief_dim": self.deck_belief_dim,
            "belief_conditioning": self.belief_conditioning,
            "history_dim": self.history_dim,
            "history_len": self.history_len,
            "value_bins": self.value_bins,
            "hl_gauss_sigma_ratio": self.hl_gauss_sigma_ratio,
            "moe_num_experts": self.moe_num_experts,
            "moe_top_k": self.moe_top_k,
            "moe_shared_ffn": self.moe_shared_ffn,
            "moe_expert_ffn": self.moe_expert_ffn,
            "moe_token_level": self.moe_token_level,
            "moe_aux_free_bias_lr": self.moe_aux_free_bias_lr,
            "has_belief_outputs": bool(use_v11_graph or use_v9_graph or include_belief),
            "has_val_std_output": bool(include_val_std),
            "hidden_dim": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "global_features": list(V9_GLOBAL_FEATURES[: self.global_dim]),
            "opp_features": list(V9_OPP_FEATURES[: self.opp_dim]),
            "entity_features": list(V9_ENTITY_FEATURES[: self.entity_dim]),
            "action_features": list(V9_ACTION_FEATURES[: self.action_dim]),
            "aux_delta_features": list(V5_AUX_DELTA_FEATURES[: self.aux_delta_dim]),
            "belief_features": list(V9_BELIEF_FEATURES[: self.belief_dim]),
        }
        if self.deck_dim > 0:
            payload["deck_features"] = list(V9_DECK_FEATURES[: self.deck_dim])
        if self.history_dim > 0:
            payload["history_features"] = list(V11_HISTORY_FEATURES[: self.history_dim])
        if metadata:
            payload["metadata"] = metadata
        manifest_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return manifest_p

    def export_java_json(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Unified export entry point: for V5/V8/V9/V11, writes ONNX dual-graph + manifest JSON at `path`."""
        return self.export_onnx_v5(path, metadata=metadata)

    def warm_start_from_v7_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Smoothly inflate a V5/V7/V8 checkpoint into a wider V8 or V9 model.

        Copies all matching weights and overlapping input/output slices exactly while zero-initializing
        newly added feature columns / heads so initial policy, value, and beliefs start cleanly.
        """
        src_model, meta = load_any_checkpoint(path, device="cpu")
        if not isinstance(src_model, AlphaZeroV5TransformerNet):
            raise TypeError(f"Expected AlphaZeroV5TransformerNet checkpoint, got {type(src_model).__name__}")
        src_sd = src_model.state_dict()
        dst_sd = self.state_dict()
        with torch.no_grad():
            for k, dst_t in dst_sd.items():
                if k not in src_sd:
                    continue
                src_t = src_sd[k]
                if src_t.shape == dst_t.shape:
                    dst_t.copy_(src_t)
                elif (
                    k in ("self_fc.weight", "opp_fc.weight", "ent_fc.weight", "act_fc.weight")
                    and src_t.size(0) == dst_t.size(0)
                    and src_t.size(1) <= dst_t.size(1)
                ):
                    dst_t.zero_()
                    dst_t[:, : src_t.size(1)].copy_(src_t)
                elif k == "skip_w" and src_t.size(0) <= dst_t.size(0):
                    dst_t.zero_()
                    dst_t[: src_t.size(0)].copy_(src_t)
                elif k == "belief_fc2.weight" and src_t.size(1) == dst_t.size(1) and src_t.size(0) <= dst_t.size(0):
                    dst_t.zero_()
                    dst_t[: src_t.size(0), :].copy_(src_t)
                elif k == "belief_fc2.bias" and src_t.size(0) <= dst_t.size(0):
                    dst_t.zero_()
                    dst_t[: src_t.size(0)].copy_(src_t)
            # Zero-init V9 additive residual projections if not present in source checkpoint
            if self.deck_dim > 0 and "deck_ar_fc.weight" not in src_sd:
                self.deck_ar_fc.weight.zero_()
                self.deck_ar_fc.bias.zero_()
            if self.belief_conditioning and "belief_self_fc.weight" not in src_sd:
                self.belief_self_fc.weight.zero_()
                self.belief_self_fc.bias.zero_()
                self.belief_cond_fc.weight.mul_(0.05)
                self.belief_cond_fc.bias.zero_()
        return meta

    def save_bundle(self, pt_path: Path | str, json_path: Path | str, metadata: dict[str, Any] | None = None) -> None:
        pt_p = Path(pt_path)
        pt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": MODEL_FORMAT_V5,
                "global_dim": self.global_dim,
                "opp_slots": self.opp_slots,
                "opp_dim": self.opp_dim,
                "entity_dim": self.entity_dim,
                "action_dim": self.action_dim,
                "aux_delta_dim": self.aux_delta_dim,
                "belief_dim": self.belief_dim,
                "deck_dim": self.deck_dim,
                "hand_sem_dim": self.hand_sem_dim,
                "deck_belief_dim": self.deck_belief_dim,
                "oracle_priv_dim": self.oracle_priv_dim,
                "oracle_hand_token_dim": self.oracle_hand_token_dim,
                "oracle_hand_max_tokens": self.oracle_hand_max_tokens,
                "world_model_enabled": self.world_model_enabled,
                "export_val_std": self.export_val_std,
                "belief_conditioning": self.belief_conditioning,
                "history_dim": self.history_dim,
                "history_len": self.history_len,
                "value_bins": self.value_bins,
                "hl_gauss_sigma_ratio": self.hl_gauss_sigma_ratio,
                "moe_num_experts": self.moe_num_experts,
                "moe_top_k": self.moe_top_k,
                "moe_shared_ffn": self.moe_shared_ffn,
                "moe_expert_ffn": self.moe_expert_ffn,
                "moe_token_level": self.moe_token_level,
                "moe_aux_free_bias_lr": self.moe_aux_free_bias_lr,
                "hidden_dim": self.d_model,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "ffn_dim": self.ffn_dim,
                "dropout": self.dropout_p,
                "value_dropout": self.value_dropout,
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
            },
            pt_p,
        )
        self.export_onnx_v5(json_path, metadata=metadata)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path | str,
        device: torch.device | str = "cpu",
    ) -> tuple["AlphaZeroV5TransformerNet", dict[str, Any]]:
        model, meta = load_any_checkpoint(path, device=device)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(model).__name__}")
        return model, meta


def warm_start_model_weights(
    model: nn.Module,
    ckpt_path: Path | str,
) -> dict[str, Any]:
    """Shape-safe warm-start from an older checkpoint (e.g., V11 `iter_019.pt` -> V12 Frontier).

    - Loads all exact shape-matching tensors directly (including MoE expert FFN weights `w1`/`b1`/`w2`/`b2`).
    - Adapts `hist_pos_emb` when `history_len` grows (e.g., `8 -> 32`): copies `[:old_len]` and zero-inits
      remaining positions; also adapts narrow input projections (`self_fc`, `opp_fc`, `ent_fc`, `act_fc`,
      `skip_w`, `belief_fc2`) when inflating older V5-V9 checkpoints.
    - Safely keeps newly added V12 heads (`val_bins_fc`, `val_bin_centers`, `moe_expert_bias`, and the
      token-level router when `moe_router_fc1.weight` shape differs) cleanly initialized.

    Returns a JSON-serializable summary dict with `loaded`, `adapted`, `skipped`, `unused_source`,
    counts (`n_loaded`, `n_adapted`, `n_skipped`), `details`, and `source_metadata`.
    """
    p = Path(ckpt_path)
    if p.suffix == ".json":
        sibling_pt = p.with_suffix(".pt")
        if sibling_pt.is_file():
            p = sibling_pt
        else:
            raise FileNotFoundError(
                f"warm_start_model_weights requires a .pt checkpoint (no sibling .pt found for {ckpt_path})"
            )
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
        src_sd: dict[str, torch.Tensor] = ckpt["state_dict"]
        src_fmt = str(ckpt.get("format", "unknown"))
        src_meta = dict(ckpt.get("metadata") or {})
    elif isinstance(ckpt, dict):
        src_sd = ckpt
        src_fmt = "state_dict"
        src_meta = {}
    else:
        raise TypeError(f"Unsupported checkpoint payload type in {p}: {type(ckpt).__name__}")

    dst_sd = model.state_dict()
    loaded: list[str] = []
    adapted: list[str] = []
    skipped: list[str] = []
    details: dict[str, str] = {}

    # If the MoE router input shape changed (e.g., V11 sequence router [R, 2*D] -> V12 token router [R, D]),
    # keep the entire new token router cleanly initialized so fc2 is never mismatched with fresh fc1 weights.
    router_shape_changed = (
        "moe_router_fc1.weight" in dst_sd
        and "moe_router_fc1.weight" in src_sd
        and dst_sd["moe_router_fc1.weight"].shape != src_sd["moe_router_fc1.weight"].shape
    )
    router_keys = {
        "moe_router_fc1.weight",
        "moe_router_fc1.bias",
        "moe_router_fc2.weight",
        "moe_router_fc2.bias",
    }

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if router_shape_changed and k in router_keys:
                skipped.append(k)
                src_s = tuple(src_sd[k].shape) if k in src_sd else None
                details[k] = f"router_mode_changed(src={src_s}, dst={tuple(dst_t.shape)})"
                continue
            if k not in src_sd:
                skipped.append(k)
                details[k] = f"missing_in_source(dst={tuple(dst_t.shape)})"
                continue

            src_t = src_sd[k]
            if src_t.shape == dst_t.shape:
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                loaded.append(k)
            elif (
                k == "hist_pos_emb"
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.size(1) == dst_t.size(1)
            ):
                n_copy = min(src_t.size(0), dst_t.size(0))
                dst_t.zero_()
                dst_t[:n_copy].copy_(src_t[:n_copy].to(device=dst_t.device, dtype=dst_t.dtype))
                adapted.append(k)
                details[k] = f"copied_rows[:{n_copy}]_zero_init_rest(src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"
            elif (
                k in ("self_fc.weight", "opp_fc.weight", "ent_fc.weight", "act_fc.weight")
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.size(0) == dst_t.size(0)
                and src_t.size(1) <= dst_t.size(1)
            ):
                dst_t.zero_()
                dst_t[:, : src_t.size(1)].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                adapted.append(k)
                details[k] = f"copied_cols[:{src_t.size(1)}](src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"
            elif k == "skip_w" and src_t.ndim == 1 and dst_t.ndim == 1 and src_t.size(0) <= dst_t.size(0):
                dst_t.zero_()
                dst_t[: src_t.size(0)].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                adapted.append(k)
                details[k] = f"copied_slice[:{src_t.size(0)}](src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"
            elif (
                k == "belief_fc2.weight"
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.size(1) == dst_t.size(1)
                and src_t.size(0) <= dst_t.size(0)
            ):
                dst_t.zero_()
                dst_t[: src_t.size(0), :].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                adapted.append(k)
                details[k] = f"copied_rows[:{src_t.size(0)}](src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"
            elif k == "belief_fc2.bias" and src_t.ndim == 1 and dst_t.ndim == 1 and src_t.size(0) <= dst_t.size(0):
                dst_t.zero_()
                dst_t[: src_t.size(0)].copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                adapted.append(k)
                details[k] = f"copied_slice[:{src_t.size(0)}](src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"
            else:
                skipped.append(k)
                details[k] = f"shape_mismatch(src={tuple(src_t.shape)}, dst={tuple(dst_t.shape)})"

        # Ensure newly added V12 buffers/heads stay cleanly initialized if absent from source
        if hasattr(model, "moe_expert_bias") and "moe_expert_bias" in skipped:
            model.moe_expert_bias.zero_()
        if hasattr(model, "val_bin_centers") and "val_bin_centers" in skipped:
            v_bins = int(getattr(model, "value_bins", model.val_bin_centers.numel()))
            model.val_bin_centers.copy_(
                torch.linspace(-1.0, 1.0, v_bins, device=model.val_bin_centers.device, dtype=model.val_bin_centers.dtype)
            )
        if getattr(model, "deck_dim", 0) > 0 and "deck_ar_fc.weight" in skipped:
            model.deck_ar_fc.weight.zero_()
            model.deck_ar_fc.bias.zero_()
        if getattr(model, "belief_conditioning", False) and "belief_self_fc.weight" in skipped:
            model.belief_self_fc.weight.zero_()
            model.belief_self_fc.bias.zero_()
            model.belief_cond_fc.weight.mul_(0.05)
            model.belief_cond_fc.bias.zero_()
        if getattr(model, "oracle_hand_token_dim", 0) > 0 and "oracle_hand_gate.weight" in skipped:
            model.oracle_hand_gate.weight.zero_()
            model.oracle_hand_gate.bias.zero_()
            if hasattr(model, "oracle_hand_slot_emb") and "oracle_hand_slot_emb" in skipped:
                model.oracle_hand_slot_emb.zero_()

    unused_source = [k for k in src_sd if k not in dst_sd]
    return {
        "source_path": str(p),
        "source_format": src_fmt,
        "loaded": loaded,
        "adapted": adapted,
        "skipped": skipped,
        "unused_source": unused_source,
        "n_loaded": len(loaded),
        "n_adapted": len(adapted),
        "n_skipped": len(skipped),
        "details": details,
        "source_metadata": src_meta,
    }


def build_model(
    model_cfg: dict[str, Any],
) -> AlphaZeroPolicyValueNet | AlphaZeroV3Net | AlphaZeroV4Net | AlphaZeroV5TransformerNet:
    """Instantiate V13/V12 Frontier, V11 MoE/History, V9/V8/V5 Transformer, V4 entity-attention, V3, or V1 MLP."""
    arch = str(model_cfg.get("arch", "v4")).lower()
    if arch in (
        "v13",
        "v13_frontier",
        "v13_moe",
        "v13_transformer",
        "v13_moe_transformer",
        "v12",
        "v12_frontier",
        "v12_moe",
        "v12_transformer",
        "v12_moe_transformer",
        "v11",
        "v11_moe",
        "v11_transformer",
        "v11_moe_transformer",
        "v9",
        "v9_transformer",
        "v8",
        "v8_transformer",
        "v5",
        "v5_transformer",
        MODEL_FORMAT_V5,
        MODEL_FORMAT_V5_ONNX,
    ):
        is_v13 = arch in ("v13", "v13_frontier", "v13_moe", "v13_transformer", "v13_moe_transformer")
        is_v12 = is_v13 or arch in ("v12", "v12_frontier", "v12_moe", "v12_transformer", "v12_moe_transformer")
        is_v11 = is_v12 or arch in ("v11", "v11_moe", "v11_transformer", "v11_moe_transformer")
        is_v9 = is_v11 or arch in ("v9", "v9_transformer")
        is_v8 = arch in ("v8", "v8_transformer")
        hidden_dim = int(model_cfg.get("hidden_dim", 256))
        raw_export_val_std = model_cfg.get("export_val_std", None)
        export_val_std_arg: bool | None = (
            bool(raw_export_val_std) if raw_export_val_std is not None else (True if is_v13 else None)
        )
        return AlphaZeroV5TransformerNet(
            hidden_dim=hidden_dim,
            num_layers=int(model_cfg.get("num_layers", 4)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ffn_dim=int(model_cfg.get("ffn_dim", 2 * hidden_dim)),
            global_dim=int(model_cfg.get("global_dim", V9_GLOBAL_DIM if is_v9 else V5_GLOBAL_DIM)),
            opp_slots=int(model_cfg.get("opp_slots", OPP_SLOTS)),
            opp_dim=int(model_cfg.get("opp_dim", V9_OPP_DIM if is_v9 else (V8_OPP_DIM if is_v8 else V5_OPP_DIM))),
            entity_dim=int(model_cfg.get("entity_dim", V9_ENTITY_DIM if is_v9 else V5_ENTITY_DIM)),
            action_dim=int(model_cfg.get("action_dim", V9_ACTION_DIM if is_v9 else V5_ACTION_DIM)),
            aux_delta_dim=int(model_cfg.get("aux_delta_dim", V5_AUX_DELTA_DIM)),
            belief_dim=int(
                model_cfg.get("belief_dim", V9_BELIEF_DIM if is_v9 else (V8_BELIEF_DIM if is_v8 else V7_BELIEF_DIM))
            ),
            deck_dim=int(model_cfg.get("deck_dim", V9_DECK_DIM if is_v9 else 0)),
            hand_sem_dim=int(model_cfg.get("hand_sem_dim", V9_HAND_SEM_DIM if is_v9 else 0)),
            deck_belief_dim=int(model_cfg.get("deck_belief_dim", V9_DECK_BELIEF_DIM if is_v9 else 0)),
            oracle_priv_dim=int(model_cfg.get("oracle_priv_dim", V9_ORACLE_PRIV_DIM if is_v9 else 0)),
            belief_conditioning=bool(model_cfg.get("belief_conditioning", is_v9)),
            dropout=float(model_cfg.get("dropout", 0.05)),
            value_dropout=float(model_cfg.get("value_dropout", 0.25)),
            history_dim=int(model_cfg.get("history_dim", V11_HISTORY_DIM if is_v11 else 0)),
            history_len=int(model_cfg.get("history_len", V12_HISTORY_LEN if is_v12 else V11_HISTORY_LEN)),
            moe_num_experts=int(model_cfg.get("moe_num_experts", 8 if is_v11 else 0)),
            moe_top_k=int(model_cfg.get("moe_top_k", 2)),
            moe_shared_ffn=int(model_cfg.get("moe_shared_ffn", hidden_dim if is_v11 else 0)),
            moe_expert_ffn=int(model_cfg.get("moe_expert_ffn", hidden_dim if is_v11 else 0)),
            moe_token_level=bool(model_cfg.get("moe_token_level", is_v12)),
            moe_aux_free_bias_lr=float(model_cfg.get("moe_aux_free_bias_lr", 0.005 if is_v12 else 0.0)),
            value_bins=int(model_cfg.get("value_bins", 21 if is_v12 else 0)),
            hl_gauss_sigma_ratio=float(model_cfg.get("hl_gauss_sigma_ratio", 0.75)),
            oracle_hand_token_dim=int(
                model_cfg.get("oracle_hand_token_dim", V13_OPP_HAND_TOKEN_DIM if is_v13 else 0)
            ),
            oracle_hand_max_tokens=int(model_cfg.get("oracle_hand_max_tokens", V13_OPP_HAND_MAX_TOKENS)),
            world_model_enabled=bool(model_cfg.get("world_model_enabled", is_v13)),
            export_val_std=export_val_std_arg,
        )
    hidden_dim = int(model_cfg.get("hidden_dim", 64))
    if arch in ("v4", "v4_entity", MODEL_FORMAT_V4):
        return AlphaZeroV4Net(
            hidden_dim=hidden_dim,
            num_heads=int(model_cfg.get("num_heads", 4)),
            global_dim=int(model_cfg.get("global_dim", GLOBAL_DIM)),
            opp_slots=int(model_cfg.get("opp_slots", OPP_SLOTS)),
            opp_dim=int(model_cfg.get("opp_dim", OPP_DIM)),
            entity_dim=int(model_cfg.get("entity_dim", ENTITY_DIM)),
            action_dim=int(model_cfg.get("action_dim", ACTION_DIM)),
            value_dropout=float(model_cfg.get("value_dropout", 0.25)),
        )
    if arch in ("v3", "v3_attn", MODEL_FORMAT_V3):
        return AlphaZeroV3Net(
            hidden_dim=hidden_dim,
            num_heads=int(model_cfg.get("num_heads", 4)),
            global_dim=int(model_cfg.get("global_dim", GLOBAL_DIM)),
            opp_slots=int(model_cfg.get("opp_slots", OPP_SLOTS)),
            opp_dim=int(model_cfg.get("opp_dim", OPP_DIM)),
            action_dim=int(model_cfg.get("action_dim", V3_ACTION_DIM)),
        )
    if arch in ("v1", "mlp_v1", MODEL_FORMAT):
        return AlphaZeroPolicyValueNet(
            hidden_dim=hidden_dim,
            state_dim=int(model_cfg.get("state_dim", STATE_DIM)),
            action_dim=int(model_cfg.get("action_dim", V1_ACTION_DIM)),
        )
    raise ValueError(f"Unknown model arch: {arch!r}")


def load_any_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
) -> tuple[AlphaZeroPolicyValueNet | AlphaZeroV3Net | AlphaZeroV4Net | AlphaZeroV5TransformerNet, dict[str, Any]]:
    """Load V1, V3, V4, V5, V7, V8, V9, or V11 checkpoint from .pt bundle or exported .json file."""
    p = Path(path)
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        fmt = obj.get("format")
        if fmt == MODEL_FORMAT_V5_ONNX:
            sibling_pt = p.with_suffix(".pt")
            if sibling_pt.is_file():
                return load_any_checkpoint(sibling_pt, device=device)
            raise FileNotFoundError(
                f"V5/V9/V11 ONNX manifest {p} is inference-only; training requires sibling PyTorch checkpoint {sibling_pt}."
            )
        if fmt == MODEL_FORMAT_V4:
            model = AlphaZeroV4Net(
                hidden_dim=int(obj["hidden_dim"]),
                num_heads=int(obj.get("num_heads", 4)),
                global_dim=int(obj["global_dim"]),
                opp_slots=int(obj["opp_slots"]),
                opp_dim=int(obj["opp_dim"]),
                entity_dim=int(obj["entity_dim"]),
                action_dim=int(obj["action_dim"]),
            )
            sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in obj["params"].items()}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith(("rank_fc.", "turns_fc."))]
            if bad_missing or unexpected:
                raise RuntimeError(f"V4 JSON state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
            model.to(device)
            return model, obj.get("metadata", {})
        if fmt == MODEL_FORMAT_V3:
            model = AlphaZeroV3Net(
                hidden_dim=int(obj["hidden_dim"]),
                num_heads=int(obj.get("num_heads", 4)),
                global_dim=int(obj["global_dim"]),
                opp_slots=int(obj["opp_slots"]),
                opp_dim=int(obj["opp_dim"]),
                action_dim=int(obj["action_dim"]),
            )
            sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in obj["params"].items()}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith(("rank_fc.", "turns_fc."))]
            if bad_missing or unexpected:
                raise RuntimeError(f"V3 JSON state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
            model.to(device)
            return model, obj.get("metadata", {})
        if fmt == MODEL_FORMAT:
            model = AlphaZeroPolicyValueNet(
                hidden_dim=int(obj["hidden_dim"]),
                state_dim=int(obj["state_dim"]),
                action_dim=int(obj["action_dim"]),
            )
            sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in obj["params"].items()}
            model.load_state_dict(sd)
            model.to(device)
            return model, obj.get("metadata", {})
        raise ValueError(f"Unsupported checkpoint JSON format: {fmt!r}")

    ckpt = torch.load(p, map_location=device, weights_only=True)
    fmt = ckpt.get("format", MODEL_FORMAT)
    if fmt == MODEL_FORMAT_V5:
        sd_raw = ckpt["state_dict"]
        inferred_belief_dim = int(
            ckpt.get(
                "belief_dim",
                sd_raw["belief_fc2.bias"].shape[0] if "belief_fc2.bias" in sd_raw else V7_BELIEF_DIM,
            )
        )
        inferred_value_bins = int(
            ckpt.get(
                "value_bins",
                sd_raw["val_bins_fc.bias"].shape[0] if "val_bins_fc.bias" in sd_raw else 0,
            )
        )
        ckpt_hidden_dim = int(ckpt["hidden_dim"])
        inferred_moe_token_level = bool(
            ckpt.get(
                "moe_token_level",
                (
                    "moe_router_fc1.weight" in sd_raw
                    and sd_raw["moe_router_fc1.weight"].ndim == 2
                    and sd_raw["moe_router_fc1.weight"].shape[1] == ckpt_hidden_dim
                ),
            )
        )
        inferred_oracle_hand_token_dim = int(
            ckpt.get(
                "oracle_hand_token_dim",
                sd_raw["oracle_hand_proj.weight"].shape[1]
                if "oracle_hand_proj.weight" in sd_raw and sd_raw["oracle_hand_proj.weight"].ndim == 2
                else 0,
            )
        )
        inferred_oracle_hand_max_tokens = int(ckpt.get("oracle_hand_max_tokens", V13_OPP_HAND_MAX_TOKENS))
        inferred_world_model_enabled = bool(
            ckpt.get("world_model_enabled", "world_act_proj.weight" in sd_raw)
        )
        raw_ckpt_export_val_std = ckpt.get("export_val_std", None)
        inferred_export_val_std: bool | None = (
            bool(raw_ckpt_export_val_std) if raw_ckpt_export_val_std is not None else None
        )
        model = AlphaZeroV5TransformerNet(
            hidden_dim=ckpt_hidden_dim,
            num_layers=int(ckpt.get("num_layers", 4)),
            num_heads=int(ckpt.get("num_heads", 8)),
            ffn_dim=int(ckpt.get("ffn_dim", 2 * ckpt_hidden_dim)),
            global_dim=int(ckpt["global_dim"]),
            opp_slots=int(ckpt["opp_slots"]),
            opp_dim=int(ckpt["opp_dim"]),
            entity_dim=int(ckpt["entity_dim"]),
            action_dim=int(ckpt["action_dim"]),
            aux_delta_dim=int(ckpt.get("aux_delta_dim", V5_AUX_DELTA_DIM)),
            belief_dim=inferred_belief_dim,
            deck_dim=int(ckpt.get("deck_dim", 0)),
            hand_sem_dim=int(ckpt.get("hand_sem_dim", 0)),
            deck_belief_dim=int(ckpt.get("deck_belief_dim", 0)),
            oracle_priv_dim=int(ckpt.get("oracle_priv_dim", 0)),
            belief_conditioning=bool(ckpt.get("belief_conditioning", False)),
            dropout=float(ckpt.get("dropout", 0.05)),
            value_dropout=float(ckpt.get("value_dropout", 0.25)),
            history_dim=int(ckpt.get("history_dim", 0)),
            history_len=int(ckpt.get("history_len", V11_HISTORY_LEN)),
            moe_num_experts=int(ckpt.get("moe_num_experts", 0)),
            moe_top_k=int(ckpt.get("moe_top_k", 2)),
            moe_shared_ffn=int(ckpt.get("moe_shared_ffn", 0)),
            moe_expert_ffn=int(ckpt.get("moe_expert_ffn", 0)),
            moe_token_level=inferred_moe_token_level,
            moe_aux_free_bias_lr=float(ckpt.get("moe_aux_free_bias_lr", 0.0)),
            value_bins=inferred_value_bins,
            hl_gauss_sigma_ratio=float(ckpt.get("hl_gauss_sigma_ratio", 0.75)),
            oracle_hand_token_dim=inferred_oracle_hand_token_dim,
            oracle_hand_max_tokens=inferred_oracle_hand_max_tokens,
            world_model_enabled=inferred_world_model_enabled,
            export_val_std=inferred_export_val_std,
        )
        missing, unexpected = model.load_state_dict(sd_raw, strict=False)
        bad_missing = [
            k
            for k in missing
            if not k.startswith(
                (
                    "belief_fc1.",
                    "belief_fc2.",
                    "oracle_fc1.",
                    "oracle_ln.",
                    "oracle_fc_mid.",
                    "oracle_fc2.",
                    "mulligan_t3_fc.",
                )
            )
            and k not in ("moe_expert_bias", "val_bin_centers")
        ]
        if bad_missing or unexpected:
            raise RuntimeError(f"V5/V8/V9/V11/V12 state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
        model.to(device)
        return model, ckpt.get("metadata", {})
    if fmt == MODEL_FORMAT_V4:
        model = AlphaZeroV4Net(
            hidden_dim=int(ckpt["hidden_dim"]),
            num_heads=int(ckpt.get("num_heads", 4)),
            global_dim=int(ckpt["global_dim"]),
            opp_slots=int(ckpt["opp_slots"]),
            opp_dim=int(ckpt["opp_dim"]),
            entity_dim=int(ckpt["entity_dim"]),
            action_dim=int(ckpt["action_dim"]),
            value_dropout=float(ckpt.get("value_dropout", 0.25)),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        return model, ckpt.get("metadata", {})
    if fmt == MODEL_FORMAT_V3:
        model = AlphaZeroV3Net(
            hidden_dim=int(ckpt["hidden_dim"]),
            num_heads=int(ckpt.get("num_heads", 4)),
            global_dim=int(ckpt["global_dim"]),
            opp_slots=int(ckpt["opp_slots"]),
            opp_dim=int(ckpt["opp_dim"]),
            action_dim=int(ckpt["action_dim"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        return model, ckpt.get("metadata", {})
    if fmt == MODEL_FORMAT:
        model = AlphaZeroPolicyValueNet(
            hidden_dim=int(ckpt["hidden_dim"]),
            state_dim=int(ckpt["state_dim"]),
            action_dim=int(ckpt["action_dim"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        return model, ckpt.get("metadata", {})
    raise ValueError(f"Unsupported checkpoint .pt format: {fmt!r}")


