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
)

MODEL_FORMAT = "alphazero_mlp_v1"
MODEL_FORMAT_V3 = "alphazero_v3_attn"
MODEL_FORMAT_V4 = "alphazero_v4_entity"
MODEL_FORMAT_V5 = "alphazero_v5_transformer"
MODEL_FORMAT_V5_ONNX = "alphazero_v5_onnx"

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


class _V5EncoderOnnxWrapper(nn.Module):
    """Exportable Graph 1 (`v5_encoder.onnx`): runs 1x per state and caches contextual entity embeddings (+ V8 belief probs)."""

    def __init__(self, net: "AlphaZeroV5TransformerNet", export_belief: bool = False) -> None:
        super().__init__()
        self.net = net
        self.export_belief = bool(export_belief)

    def forward(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        enc = self.net.encode_v5(global_state, opponents, seat_alive, entities, entity_mask)
        base = (
            enc["seats"],
            enc["table_ctx"],
            enc["ent_h"],
            enc["ent_mean"],
            enc["init_ar_ctx"],
            enc["seat_win_probs"],
            enc["values"],
        )
        if self.export_belief:
            return base + (enc["opp_belief_probs"],)
        return base


class _V5PointerOnnxWrapper(nn.Module):
    """Exportable Graph 2 (`v5_pointer.onnx`): lightweight AlphaStar autoregressive pointer step (<0.15ms)."""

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


class AlphaZeroV5TransformerNet(nn.Module):
    """V5/V7/V8 4-Layer Entity Transformer + AlphaStar Autoregressive Pointer + Exported Belief + Privileged Oracle Critic.

    - Encodes [1 self + 3 opp + up to 64 card entities] via L Pre-LN Multi-Head Self-Attention blocks
      so cards attend directly to other cards (synergy/combo awareness across hand, board, stack, gy, top-lib).
    - Decodes arbitrary single-step or multi-step combinatorial decisions (Priority, Combat, Multi-Target,
      Multi-Mode/Spree, Redirection, Scry/Surveil/Brainstorm, Pitch/Exile/Convoke, Mulligan) via a shared
      Bilinear + Fused Autoregressive Pointer Head returning `(logits, next_ar_ctx)`.
    - Exports `opp_belief_probs` (`[B, 3, belief_dim]`) from pure-public state in `*_encoder.onnx` to drive V8
      `Belief-IS-MCTS` & `Root GT-CFR` without reading any hidden opponent card.
    - Includes training-only Cardsformer 8-dim state-delta head and Suphx Privileged Oracle Critic head
      (NEVER exported to ONNX; zero inference hidden-info leakage).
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
        dropout: float = 0.05,
        value_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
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
        self.dropout_p = max(0.0, min(0.4, float(dropout)))
        self.value_dropout = max(0.0, min(0.6, float(value_dropout)))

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

        # L-layer Pre-LN Entity Transformer
        self.blocks = nn.ModuleList(
            [_V5TransformerBlock(hidden_dim, num_heads, self.ffn_dim, dropout=self.dropout_p) for _ in range(num_layers)]
        )
        self.final_ln = nn.LayerNorm(hidden_dim, eps=1e-5)

        # Initial autoregressive context projection: cat([self, table_ctx, ent_mean]) -> D
        self.ar_init_fc = nn.Linear(3 * hidden_dim, hidden_dim)
        self.ar_init_ln = nn.LayerNorm(hidden_dim, eps=1e-5)

        # 4-seat permutation-equivariant Winner Value Head + training-only Rank/Turns heads
        val_hidden = max(32, hidden_dim // 2)
        self.win_fc1 = nn.Linear(hidden_dim, val_hidden)
        self.win_fc2 = nn.Linear(val_hidden, 1)
        self.rank_fc = nn.Linear(hidden_dim, 4)
        self.turns_fc = nn.Linear(hidden_dim, 1)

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

        # Training-only Cardsformer Auxiliary Post-Action State-Delta Head (NOT exported to ONNX)
        self.delta_fc1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.delta_fc2 = nn.Linear(hidden_dim, aux_delta_dim)

        # Opponent Tactical Hand Belief Head (3-dim in V7, 6-dim in V8; sigmoid probs exported in ONNX for Belief-IS-MCTS)
        belief_hidden = max(32, hidden_dim // 2)
        self.belief_fc1 = nn.Linear(hidden_dim, belief_hidden)
        self.belief_fc2 = nn.Linear(belief_hidden, self.belief_dim)

        # Training-only V8 Suphx Privileged Oracle Critic (NEVER exported to ONNX; zero inference hidden-info leakage!)
        # Combines public per-seat embeddings with posterior true opponent tactical hand summaries -> 4-seat win logits
        oracle_in_dim = hidden_dim + opp_slots * self.belief_dim
        self.oracle_fc1 = nn.Linear(oracle_in_dim, val_hidden)
        self.oracle_fc2 = nn.Linear(val_hidden, 1)

    def encode_v5(
        self,
        global_state: torch.Tensor,
        opponents: torch.Tensor,
        seat_alive: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        value_trunk_grad_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Run the L-layer Entity Transformer once per state and produce value + belief + cached embeddings."""
        alive = seat_alive.float()  # [B, 4]
        e_mask = entity_mask.float()  # [B, E] (E >= 1)

        s0 = F.silu(self.self_ln(self.self_fc(global_state))) + self.token_type_emb[0]  # [B, D]
        ctx = self.opp_ctx_fc(s0).unsqueeze(1)  # [B, 1, D]
        opp_h = (F.silu(self.opp_ln(self.opp_fc(opponents) + ctx)) + self.token_type_emb[1:4].unsqueeze(0)) * alive[
            :, 1:
        ].unsqueeze(-1)
        ent_in = (F.silu(self.ent_ln(self.ent_fc(entities))) + self.token_type_emb[4]) * e_mask.unsqueeze(-1)

        tokens = torch.cat([s0.unsqueeze(1), opp_h, ent_in], dim=1)  # [B, 4+E, D]
        token_mask = torch.cat([alive, e_mask], dim=1)  # [B, 4+E]

        for blk in self.blocks:
            tokens = blk(tokens, token_mask)
        tokens = self.final_ln(tokens) * token_mask.unsqueeze(-1)

        seats = tokens[:, :4, :]
        ent_h = tokens[:, 4:, :]

        alive_opp_cnt = alive[:, 1:].sum(dim=1, keepdim=True).clamp(min=1.0)
        table_ctx = seats[:, 0] + seats[:, 1:].sum(dim=1) / alive_opp_cnt
        ent_cnt = e_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        ent_mean = (ent_h * e_mask.unsqueeze(-1)).sum(dim=1) / ent_cnt

        init_ar_ctx = F.silu(self.ar_init_ln(self.ar_init_fc(torch.cat([seats[:, 0], table_ctx, ent_mean], dim=-1))))

        # 4-seat Winner Value Head + training aux heads
        val_seats = _scale_grad(seats, value_trunk_grad_scale)
        val_seats = F.dropout(val_seats, p=self.value_dropout, training=self.training)
        vh = F.dropout(F.silu(self.win_fc1(val_seats)), p=self.value_dropout, training=self.training)
        seat_win_logits = self.win_fc2(vh).squeeze(-1) + (1.0 - alive) * (-1e9)
        seat_win_probs = torch.softmax(seat_win_logits, dim=-1)
        values = 2.0 * seat_win_probs[:, 0] - 1.0

        u0_val = val_seats[:, 0]
        rank_logits = self.rank_fc(u0_val)
        turns_pred = self.turns_fc(u0_val).squeeze(-1)
        opp_belief_logits = self.belief_fc2(F.silu(self.belief_fc1(val_seats[:, 1:4, :])))
        opp_belief_probs = torch.sigmoid(opp_belief_logits) * alive[:, 1:4].unsqueeze(-1)

        return {
            "seats": seats,
            "table_ctx": table_ctx,
            "ent_h": ent_h,
            "ent_mean": ent_mean,
            "init_ar_ctx": init_ar_ctx,
            "seat_win_logits": seat_win_logits,
            "seat_win_probs": seat_win_probs,
            "values": values,
            "rank_logits": rank_logits,
            "turns_pred": turns_pred,
            "opp_belief_logits": opp_belief_logits,
            "opp_belief_probs": opp_belief_probs,
        }

    def oracle_critic_forward(
        self,
        seats: torch.Tensor,
        seat_alive: torch.Tensor,
        true_opp_hand: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Training-only V8 Suphx Privileged Oracle Critic (NEVER exported to ONNX).

        Detaches the shared public trunk so privileged opponent-hand gradients NEVER leak back into
        the public Transformer encoder, while training a sharp low-variance teacher distribution
        `oracle_seat_probs` for asymmetric KL distillation + single-step TD-advantage AWR.
        """
        alive = seat_alive.float()  # [B, 4]
        bsz = seats.size(0)
        opp_alive = alive[:, 1:4].unsqueeze(-1)  # [B, 3, 1]
        priv = (true_opp_hand.float() * opp_alive).reshape(bsz, 1, self.opp_slots * self.belief_dim).expand(bsz, 4, -1)
        # Strictly detach public trunk so privileged hand info can only teach via the explicit KL distillation target
        s_det = F.dropout(seats.detach(), p=self.value_dropout, training=self.training)
        oh = F.dropout(F.silu(self.oracle_fc1(torch.cat([s_det, priv], dim=-1))), p=self.value_dropout, training=self.training)
        oracle_logits = self.oracle_fc2(oh).squeeze(-1) + (1.0 - alive) * (-1e9)
        oracle_probs = torch.softmax(oracle_logits, dim=-1)
        oracle_values = 2.0 * oracle_probs[:, 0] - 1.0
        return {
            "oracle_seat_logits": oracle_logits,
            "oracle_seat_probs": oracle_probs,
            "oracle_values": oracle_values,
        }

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
        """Training-only Cardsformer auxiliary head predicting 8-dim post-action state delta."""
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
    ) -> dict[str, torch.Tensor]:
        """Full V5 forward pass (single step or step with explicit ar_ctx) + Cardsformer aux delta."""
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
        )
        return out["logits"], out["values"]

    def warm_start_from_linear_baseline(self, baseline_path: Path | str, mlp_init_scale: float = 0.05) -> None:
        """Initialize skip weights from the 25-param baseline + V5 priors and shrink residual heads."""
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

    def export_onnx_v5(
        self,
        manifest_path: Path | str,
        metadata: dict[str, Any] | None = None,
        opset_version: int = 17,
        export_belief: bool | None = None,
    ) -> Path:
        """Export V5/V8 dual-graph ONNX bundle (`*_encoder.onnx`, `*_pointer.onnx`) + manifest JSON."""
        manifest_p = Path(manifest_path)
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        stem = manifest_p.stem
        enc_name = f"{stem}_encoder.onnx"
        ptr_name = f"{stem}_pointer.onnx"
        enc_path = manifest_p.parent / enc_name
        ptr_path = manifest_p.parent / ptr_name

        include_belief = (
            bool(export_belief)
            if export_belief is not None
            else (self.belief_dim >= V8_BELIEF_DIM or self.opp_dim >= V8_OPP_DIM)
        )

        was_training = self.training
        orig_device = next(self.parameters()).device
        self.eval()
        self.to("cpu")
        try:
            enc_wrapper = _V5EncoderOnnxWrapper(self, export_belief=include_belief).eval()
            ptr_wrapper = _V5PointerOnnxWrapper(self).eval()

            d_global = torch.zeros((1, self.global_dim), dtype=torch.float32)
            d_opp = torch.zeros((1, self.opp_slots, self.opp_dim), dtype=torch.float32)
            d_alive = torch.ones((1, 4), dtype=torch.float32)
            d_ent = torch.zeros((1, 4, self.entity_dim), dtype=torch.float32)
            d_emask = torch.ones((1, 4), dtype=torch.float32)

            enc_output_names = [
                "seats",
                "table_ctx",
                "ent_h",
                "ent_mean",
                "init_ar_ctx",
                "seat_win_probs",
                "values",
            ]
            enc_dynamic_axes: dict[str, dict[int, str]] = {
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

            with torch.no_grad():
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
                d_ar = torch.zeros((1, self.d_model), dtype=torch.float32)
                d_acts = torch.zeros((1, 5, self.action_dim), dtype=torch.float32)
                d_offs = torch.zeros((1, 5), dtype=torch.float32)
                d_ts = torch.tensor([[-1, -1, 0, 1, 2]], dtype=torch.long)
                d_te = torch.tensor([[-1, -1, 0, 1, 3]], dtype=torch.long)
                d_amask = torch.ones((1, 5), dtype=torch.float32)

                torch.onnx.export(
                    ptr_wrapper,
                    (d_seats, d_tctx, d_enth, d_entm, d_emask, d_ar, d_acts, d_offs, d_ts, d_te, d_amask),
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
            "hidden_dim": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "global_features": list(V5_GLOBAL_FEATURES[: self.global_dim]),
            "opp_features": list(V8_OPP_FEATURES[: self.opp_dim]),
            "entity_features": list(V5_ENTITY_FEATURES[: self.entity_dim]),
            "action_features": list(V5_ACTION_FEATURES[: self.action_dim]),
            "aux_delta_features": list(V5_AUX_DELTA_FEATURES[: self.aux_delta_dim]),
            "belief_features": list(V8_BELIEF_FEATURES[: self.belief_dim]),
        }
        if metadata:
            payload["metadata"] = metadata
        manifest_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return manifest_p

    def export_java_json(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        """Unified export entry point: for V5/V8, writes ONNX dual-graph + manifest JSON at `path`."""
        return self.export_onnx_v5(path, metadata=metadata)

    def warm_start_from_v7_checkpoint(self, path: Path | str) -> dict[str, Any]:
        """Smoothly inflate a V5/V7 checkpoint (opp_dim=20, belief_dim=3) into a V8 model (opp_dim=26, belief_dim=6).

        Copies all matching Transformer, Pointer, Value, Delta, and slots 0..19 of `opp_fc` + slots 0..2 of `belief_fc2`
        exactly, zero-initializing only the newly added V8 input/output slices so initial policy/value/belief behavior
        matches the V7 teacher identically before fine-tuning!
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
                elif k == "opp_fc.weight" and src_t.size(0) == dst_t.size(0) and src_t.size(1) <= dst_t.size(1):
                    dst_t.zero_()
                    dst_t[:, : src_t.size(1)].copy_(src_t)
                elif k == "belief_fc2.weight" and src_t.size(1) == dst_t.size(1) and src_t.size(0) <= dst_t.size(0):
                    dst_t.zero_()
                    dst_t[: src_t.size(0), :].copy_(src_t)
                elif k == "belief_fc2.bias" and src_t.size(0) <= dst_t.size(0):
                    dst_t.zero_()
                    dst_t[: src_t.size(0)].copy_(src_t)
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


def build_model(
    model_cfg: dict[str, Any],
) -> AlphaZeroPolicyValueNet | AlphaZeroV3Net | AlphaZeroV4Net | AlphaZeroV5TransformerNet:
    """Instantiate V8/V5 Transformer, V4 entity-attention, V3 relational attention, or legacy V1 MLP."""
    arch = str(model_cfg.get("arch", "v4")).lower()
    if arch in ("v8", "v8_transformer", "v5", "v5_transformer", MODEL_FORMAT_V5, MODEL_FORMAT_V5_ONNX):
        is_v8 = arch in ("v8", "v8_transformer")
        hidden_dim = int(model_cfg.get("hidden_dim", 256))
        return AlphaZeroV5TransformerNet(
            hidden_dim=hidden_dim,
            num_layers=int(model_cfg.get("num_layers", 4)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ffn_dim=int(model_cfg.get("ffn_dim", 2 * hidden_dim)),
            global_dim=int(model_cfg.get("global_dim", V5_GLOBAL_DIM)),
            opp_slots=int(model_cfg.get("opp_slots", OPP_SLOTS)),
            opp_dim=int(model_cfg.get("opp_dim", V8_OPP_DIM if is_v8 else V5_OPP_DIM)),
            entity_dim=int(model_cfg.get("entity_dim", V5_ENTITY_DIM)),
            action_dim=int(model_cfg.get("action_dim", V5_ACTION_DIM)),
            aux_delta_dim=int(model_cfg.get("aux_delta_dim", V5_AUX_DELTA_DIM)),
            belief_dim=int(model_cfg.get("belief_dim", V8_BELIEF_DIM if is_v8 else V7_BELIEF_DIM)),
            dropout=float(model_cfg.get("dropout", 0.05)),
            value_dropout=float(model_cfg.get("value_dropout", 0.25)),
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
    """Load V1, V3, V4, V5, V7, or V8 checkpoint from .pt bundle or exported .json file."""
    p = Path(path)
    if p.suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        fmt = obj.get("format")
        if fmt == MODEL_FORMAT_V5_ONNX:
            sibling_pt = p.with_suffix(".pt")
            if sibling_pt.is_file():
                return load_any_checkpoint(sibling_pt, device=device)
            raise FileNotFoundError(
                f"V5 ONNX manifest {p} is inference-only; training requires sibling PyTorch checkpoint {sibling_pt}."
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
        model = AlphaZeroV5TransformerNet(
            hidden_dim=int(ckpt["hidden_dim"]),
            num_layers=int(ckpt.get("num_layers", 4)),
            num_heads=int(ckpt.get("num_heads", 8)),
            ffn_dim=int(ckpt.get("ffn_dim", 2 * int(ckpt["hidden_dim"]))),
            global_dim=int(ckpt["global_dim"]),
            opp_slots=int(ckpt["opp_slots"]),
            opp_dim=int(ckpt["opp_dim"]),
            entity_dim=int(ckpt["entity_dim"]),
            action_dim=int(ckpt["action_dim"]),
            aux_delta_dim=int(ckpt.get("aux_delta_dim", V5_AUX_DELTA_DIM)),
            belief_dim=inferred_belief_dim,
            dropout=float(ckpt.get("dropout", 0.05)),
            value_dropout=float(ckpt.get("value_dropout", 0.25)),
        )
        missing, unexpected = model.load_state_dict(sd_raw, strict=False)
        bad_missing = [k for k in missing if not k.startswith(("belief_fc1.", "belief_fc2.", "oracle_fc1.", "oracle_fc2."))]
        if bad_missing or unexpected:
            raise RuntimeError(f"V5/V8 state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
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

