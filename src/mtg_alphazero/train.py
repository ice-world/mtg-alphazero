"""PyTorch GPU/CPU AlphaZero trainer supporting V1 MLP, V3 4-Seat Attention, V4+Text, and V5 Entity Transformer.

Features:
- Multi-task 4-seat winner CE + auxiliary rank/turns + Cardsformer 8-dim state-delta heads
- AlphaStar Multi-Step Autoregressive Pointer BPTT (teacher-forced GRU/gated-context unrolling)
- Decoupled Value/Aux optimizer group (lower LR + stronger weight decay) + train-only Value Dropout
- GPU VRAM auto-batching & safe Ampere+ BF16 AMP acceleration
- Per-game-seat & recency balanced weighting + game-level leak-free hold-out validation
- Hybrid Gumbel Distillation + Unsearched AWR/KL (covering priority, combat, and in-resolution choices)
"""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AlphaZeroPolicyValueNet, AlphaZeroV3Net, AlphaZeroV4Net, AlphaZeroV5TransformerNet
from .replay_buffer import (
    AlphaZeroReplayDataset,
    collate_replay_batch,
    split_train_val_by_game,
)

AnyAlphaZeroNet = AlphaZeroPolicyValueNet | AlphaZeroV3Net | AlphaZeroV4Net | AlphaZeroV5TransformerNet


def select_device(preferred: str = "auto") -> torch.device:
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def auto_tune_train_batch_size(dev: torch.device, requested: int, is_v5: bool = False) -> int:
    """Scale training batch size cleanly to available GPU VRAM (A100 -> 512, L4 -> 256, T4 -> 192)."""
    req = max(1, int(requested))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return req
    try:
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0**3)
    except Exception:
        return req
    if vram_gb >= 36.0:
        return max(req, 512 if is_v5 else 512)
    if vram_gb >= 20.0:
        return max(req, 256)
    if vram_gb >= 12.0:
        return max(req, 192 if is_v5 else 256)
    return req


def _resolve_amp_dtype(dev: torch.device, amp_cfg: Any = "auto") -> torch.dtype | None:
    """Use BF16 AMP on Ampere+ GPUs (safe for -1e9 masks); fall back to exact FP32 on T4/CPU."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if amp_cfg is False or str(amp_cfg).lower() in ("off", "none", "false", "fp32"):
        return None
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return None


def _pad_or_slice_last(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    cur = t.size(-1)
    if cur == target_dim:
        return t
    if cur > target_dim:
        return t[..., :target_dim]
    pad_shape = (*t.shape[:-1], target_dim - cur)
    return torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype, device=t.device)], dim=-1)


def _align_v5_inputs(
    model: AlphaZeroV5TransformerNet,
    state: torch.Tensor,
    opponents: torch.Tensor,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = state.size(0)
    dev = state.device
    s_out = _pad_or_slice_last(state, model.global_dim)
    o_out = _pad_or_slice_last(opponents, model.opp_dim)
    a_out = _pad_or_slice_last(actions, model.action_dim)
    if entities.size(1) == 0:
        e_out = torch.zeros((bsz, 1, model.entity_dim), dtype=state.dtype, device=dev)
        em_out = torch.zeros((bsz, 1), dtype=torch.bool, device=dev)
    else:
        e_out = _pad_or_slice_last(entities, model.entity_dim)
        em_out = entity_mask
    return s_out, o_out, e_out, em_out, a_out


def _align_belief_targets(
    opp_belief: torch.Tensor,
    opp_belief_mask: torch.Tensor | None,
    target_b_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align [B, 3, B_in] belief targets and valid-dim mask to model.belief_dim (3 or 6)."""
    bsz, n_opp, cur_d = opp_belief.shape
    dev = opp_belief.device
    if opp_belief_mask is None:
        base_mask = torch.ones((bsz, n_opp, cur_d), dtype=torch.bool, device=dev)
    else:
        base_mask = opp_belief_mask.to(dev)
    if cur_d == target_b_dim:
        return opp_belief, base_mask
    if cur_d > target_b_dim:
        return opp_belief[..., :target_b_dim], base_mask[..., :target_b_dim]
    pad_d = target_b_dim - cur_d
    b_out = torch.cat([opp_belief, torch.zeros((bsz, n_opp, pad_d), dtype=opp_belief.dtype, device=dev)], dim=-1)
    m_out = torch.cat([base_mask, torch.zeros((bsz, n_opp, pad_d), dtype=torch.bool, device=dev)], dim=-1)
    return b_out, m_out


@torch.no_grad()
def refresh_oracle_td_advantages(
    model: AlphaZeroV5TransformerNet,
    dataset: AlphaZeroReplayDataset,
    batch_size: int,
    dev: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> int:
    """Compute Suphx privileged single-step TD advantage A_t^oracle = V_oracle(s_{t+1}) - V_oracle(s_t) on train_ds.

    Zero RAM overhead (stores scalar advantage per sample) and zero train/val leakage (called on train_ds only).
    """
    n_samples = len(dataset)
    if n_samples < 2:
        return 0
    was_training = model.training
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=min(max(32, batch_size), n_samples),
        shuffle=False,
        collate_fn=collate_replay_batch,
    )
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else nullcontext()
    )
    v_oracle_all = torch.zeros(n_samples, dtype=torch.float32)
    has_belief_all = torch.zeros(n_samples, dtype=torch.bool)
    offset = 0
    for batch in loader:
        state = batch["state"].to(dev)
        bs = state.size(0)
        opponents = batch["opponents"].to(dev)
        seat_alive = batch["seat_alive"].to(dev)
        entities = batch["entities"].to(dev)
        entity_mask = batch["entity_mask"].to(dev)
        actions = batch["actions"].to(dev)
        raw_bel = batch.get("opp_belief")
        raw_has_bel = batch.get("has_opp_belief")
        if raw_bel is None or raw_has_bel is None:
            offset += bs
            continue
        opp_bel = raw_bel.to(dev)
        has_bel = raw_has_bel.to(dev)
        b_aligned, _ = _align_belief_targets(opp_bel, batch.get("opp_belief_mask"), model.belief_dim)
        with amp_ctx:
            s_v5, o_v5, e_v5, em_v5, _ = _align_v5_inputs(
                model, state, opponents, entities, entity_mask, actions
            )
            enc = model.encode_v5(s_v5, o_v5, seat_alive, e_v5, em_v5)
            oc = model.oracle_critic_forward(enc["seats"], seat_alive, b_aligned)
            v_oc = oc["oracle_values"].float().cpu()
        v_oracle_all[offset : offset + bs] = v_oc
        has_belief_all[offset : offset + bs] = has_bel.cpu()
        offset += bs

    # Group non-teacher samples by seat_key in chronological decision order
    groups: dict[str, list[int]] = {}
    for idx, s in enumerate(dataset.samples):
        if s.is_teacher or not s.seat_key:
            s.has_oracle_adv = False
            s.oracle_td_adv = 0.0
            continue
        groups.setdefault(s.seat_key, []).append(idx)

    updated = 0
    for idxs in groups.values():
        if len(idxs) < 2:
            for idx in idxs:
                dataset.samples[idx].has_oracle_adv = False
            continue
        idxs.sort(key=lambda ix: dataset.samples[ix].seat_step_idx)
        n_g = len(idxs)
        for pos, idx in enumerate(idxs):
            s = dataset.samples[idx]
            if not bool(has_belief_all[idx].item()):
                s.has_oracle_adv = False
                continue
            v_cur = float(v_oracle_all[idx].item())
            if pos + 1 < n_g and bool(has_belief_all[idxs[pos + 1]].item()):
                v_next = float(v_oracle_all[idxs[pos + 1]].item())
            elif pos + 1 == n_g:
                v_next = float(s.outcome_z)
            else:
                v_next = float(dataset.samples[idxs[pos + 1]].nn_v_old)
            s.oracle_td_adv = float(max(-1.0, min(1.0, v_next - v_cur)))
            s.has_oracle_adv = True
            updated += 1

    model.train(was_training)
    return updated


@torch.no_grad()
def _evaluate_validation(
    model: AnyAlphaZeroNet,
    val_ds: AlphaZeroReplayDataset,
    batch_size: int,
    dev: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate honest unsmoothed generalization metrics on held-out game_keys."""
    is_v5 = isinstance(model, AlphaZeroV5TransformerNet)
    is_v4 = isinstance(model, AlphaZeroV4Net)
    is_v3 = isinstance(model, AlphaZeroV3Net)
    was_training = model.training
    model.eval()

    loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        collate_fn=collate_replay_batch,
    )
    val_loss_sum = 0.0
    val_n = 0
    seat_hits = 0
    seat_n = 0
    win_v_sum = 0.0
    win_v_n = 0
    loss_v_sum = 0.0
    loss_v_n = 0
    pol_loss_sum = 0.0
    pol_hits = 0
    pol_n = 0
    bc_loss_sum = 0.0
    bc_hits = 0
    bc_n = 0
    delta_loss_sum = 0.0
    delta_n = 0
    belief_loss_sum = 0.0
    belief_n = 0
    belief_hits = 0
    belief_slots = 0

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else nullcontext()
    )

    for batch in loader:
        state = batch["state"].to(dev)
        opponents = batch["opponents"].to(dev)
        seat_alive = batch["seat_alive"].to(dev)
        entities = batch["entities"].to(dev)
        entity_mask = batch["entity_mask"].to(dev)
        actions = batch["actions"].to(dev)
        offsets = batch["offsets"].to(dev)
        target_seats = batch["target_seats"].to(dev)
        target_entities = batch["target_entities"].to(dev)
        group_ids = batch["group_ids"].to(dev)
        mask = batch["action_mask"].to(dev)
        mcts_pi = batch["mcts_pi"].to(dev)
        chosen = batch["chosen"].to(dev)
        pol_trainable = batch["policy_trainable"].to(dev)
        searched = batch["searched"].to(dev) & pol_trainable
        teacher = batch["is_teacher"].to(dev) & (~searched) & pol_trainable
        outcome_z = batch["outcome_z"].to(dev)
        winner_seat_rel = batch["winner_seat_rel"].to(dev)
        state_delta = batch["state_delta"].to(dev)
        has_state_delta = batch["has_state_delta"].to(dev)
        bs = state.size(0)
        raw_opp_belief = batch.get("opp_belief")
        raw_opp_belief_mask = batch.get("opp_belief_mask")
        raw_has_opp_belief = batch.get("has_opp_belief")
        model_b_dim = model.belief_dim if is_v5 else 3
        opp_belief = (
            raw_opp_belief.to(dev)
            if raw_opp_belief is not None
            else torch.zeros((bs, 3, model_b_dim), dtype=torch.float32, device=dev)
        )
        has_opp_belief = (
            raw_has_opp_belief.to(dev)
            if raw_has_opp_belief is not None
            else torch.zeros(bs, dtype=torch.bool, device=dev)
        )

        with amp_ctx:
            if is_v5:
                s_v5, o_v5, e_v5, em_v5, a_v5 = _align_v5_inputs(
                    model, state, opponents, entities, entity_mask, actions
                )
                out = model.forward_v5(
                    global_state=s_v5,
                    opponents=o_v5,
                    seat_alive=seat_alive,
                    actions=a_v5,
                    offsets=offsets,
                    entities=e_v5,
                    entity_mask=em_v5,
                    target_seats=target_seats,
                    target_entities=target_entities,
                    action_mask=mask,
                    group_ids=group_ids,
                    chosen_indices=chosen,
                )
                log_probs = out["log_probs"].float()
                values = out["values"].float()
                seat_win_logits = out["seat_win_logits"].float()
                seat_win_probs = out["seat_win_probs"].float()
                if has_state_delta.any() and "state_delta_pred" in out:
                    d_pred = out["state_delta_pred"].float()
                    delta_loss_sum += float(
                        F.smooth_l1_loss(d_pred[has_state_delta], state_delta[has_state_delta], reduction="none")
                        .mean(dim=-1)
                        .sum()
                        .item()
                    )
                    delta_n += int(has_state_delta.sum().item())
                if has_opp_belief.any() and "opp_belief_logits" in out:
                    b_logits = out["opp_belief_logits"][has_opp_belief].float()
                    b_tgt_all, b_mask_all = _align_belief_targets(opp_belief, raw_opp_belief_mask, model.belief_dim)
                    b_tgt = b_tgt_all[has_opp_belief]
                    b_dim_mask = b_mask_all[has_opp_belief].float()
                    opp_alive = (seat_alive[has_opp_belief, 1:4] > 0.5).unsqueeze(-1).float()
                    valid_mask = opp_alive * b_dim_mask
                    per_bce = F.binary_cross_entropy_with_logits(b_logits, b_tgt, reduction="none") * valid_mask
                    denom = valid_mask.sum(dim=(1, 2)).clamp_min(1.0)
                    per_sample_bce = per_bce.sum(dim=(1, 2)) / denom
                    belief_loss_sum += float(per_sample_bce.sum().item())
                    belief_n += int(has_opp_belief.sum().item())
                    alive_slots = valid_mask > 0.5
                    if alive_slots.any():
                        belief_hits += int(((b_logits[alive_slots] > 0.0) == (b_tgt[alive_slots] >= 0.5)).sum().item())
                        belief_slots += int(alive_slots.sum().item())
            elif is_v4:
                out = model.forward_v4(
                    global_state=state,
                    opponents=opponents,
                    seat_alive=seat_alive,
                    actions=actions,
                    offsets=offsets,
                    entities=entities,
                    entity_mask=entity_mask,
                    target_seats=target_seats,
                    target_entities=target_entities,
                    action_mask=mask,
                    group_ids=group_ids,
                )
                log_probs = out["log_probs"].float()
                values = out["values"].float()
                seat_win_logits = out["seat_win_logits"].float()
                seat_win_probs = out["seat_win_probs"].float()
            elif is_v3:
                out = model.forward_v3(
                    global_state=state,
                    opponents=opponents,
                    seat_alive=seat_alive,
                    actions=actions,
                    offsets=offsets,
                    target_seats=target_seats,
                    action_mask=mask,
                    group_ids=group_ids,
                )
                log_probs = out["log_probs"].float()
                values = out["values"].float()
                seat_win_logits = out["seat_win_logits"].float()
                seat_win_probs = out["seat_win_probs"].float()
            else:
                logits, values = model(state, actions, offsets, action_mask=mask)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                values = values.float()
                seat_win_logits = None
                seat_win_probs = None

        if seat_win_logits is not None and seat_win_probs is not None:
            has_wseat = (winner_seat_rel >= 0) & (winner_seat_rel < 4)
            if has_wseat.any():
                val_loss_sum += float(
                    F.cross_entropy(seat_win_logits[has_wseat], winner_seat_rel[has_wseat], reduction="sum").item()
                )
                pred_w = seat_win_logits[has_wseat].argmax(dim=-1)
                seat_hits += int((pred_w == winner_seat_rel[has_wseat]).sum().item())
                seat_n += int(has_wseat.sum().item())
            if (~has_wseat).any():
                win_01 = (outcome_z[~has_wseat] > 0).float()
                p_self = seat_win_probs[~has_wseat, 0].clamp(1e-6, 1.0 - 1e-6)
                val_loss_sum += float(F.binary_cross_entropy(p_self, win_01, reduction="sum").item())
        else:
            val_loss_sum += float(F.mse_loss(values, outcome_z, reduction="sum").item())

        val_n += bs
        w_mask = outcome_z > 0
        l_mask = outcome_z < 0
        if w_mask.any():
            win_v_sum += float(values[w_mask].sum().item())
            win_v_n += int(w_mask.sum().item())
        if l_mask.any():
            loss_v_sum += float(values[l_mask].sum().item())
            loss_v_n += int(l_mask.sum().item())

        if searched.any():
            safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
            pi_s = mcts_pi[searched]
            ce_s = -(pi_s * safe_lp[searched]).sum(dim=-1)
            pol_loss_sum += float(ce_s.sum().item())
            pol_hits += int((log_probs[searched].argmax(dim=-1) == pi_s.argmax(dim=-1)).sum().item())
            pol_n += int(searched.sum().item())

        if teacher.any():
            bc_nll = F.nll_loss(log_probs[teacher], chosen[teacher], reduction="sum")
            bc_loss_sum += float(bc_nll.item())
            bc_hits += int((log_probs[teacher].argmax(dim=-1) == chosen[teacher]).sum().item())
            bc_n += int(teacher.sum().item())

    if was_training:
        model.train()

    val_v_win = (win_v_sum / win_v_n) if win_v_n > 0 else 0.0
    val_v_loss = (loss_v_sum / loss_v_n) if loss_v_n > 0 else 0.0
    val_v_gap = (val_v_win - val_v_loss) if (win_v_n > 0 and loss_v_n > 0) else 0.0
    val_games = len({s.game_key for s in val_ds.samples if s.game_key})
    return {
        "val_games": val_games,
        "val_samples": val_n,
        "val_value_loss": round(val_loss_sum / max(1, val_n), 5),
        "val_seat_win_acc": round(seat_hits / seat_n, 4) if seat_n > 0 else 0.0,
        "val_mean_v_win": round(val_v_win, 4),
        "val_mean_v_loss": round(val_v_loss, 4),
        "val_v_gap": round(val_v_gap, 4),
        "val_policy_loss": round(pol_loss_sum / pol_n, 5) if pol_n > 0 else 0.0,
        "val_mcts_top1_acc": round(pol_hits / pol_n, 4) if pol_n > 0 else 0.0,
        "val_bc_loss": round(bc_loss_sum / bc_n, 5) if bc_n > 0 else 0.0,
        "val_teacher_top1_acc": round(bc_hits / bc_n, 4) if bc_n > 0 else 0.0,
        "val_delta_loss": round(delta_loss_sum / delta_n, 5) if delta_n > 0 else 0.0,
        "val_belief_loss": round(belief_loss_sum / belief_n, 5) if belief_n > 0 else 0.0,
        "val_belief_acc": round(belief_hits / belief_slots, 4) if belief_slots > 0 else 0.0,
    }


def _is_value_param_name(name: str) -> bool:
    return name.startswith(("win_fc", "val_fc", "rank_fc", "turns_fc", "belief_fc", "oracle_fc"))


def train_alphazero_step(
    model: AnyAlphaZeroNet,
    dataset: AlphaZeroReplayDataset,
    train_cfg: dict[str, Any],
    device: torch.device | str = "auto",
    seed: int = 20261203,
    nn_value_weight: float = 0.0,
) -> dict[str, Any]:
    """Train V1, V3, V4+Text, or V5 Entity Transformer network on replay buffer samples."""
    if len(dataset) == 0:
        raise ValueError("Replay buffer is empty; cannot train.")

    is_v5 = isinstance(model, AlphaZeroV5TransformerNet)
    is_v4 = isinstance(model, AlphaZeroV4Net)
    is_v3 = isinstance(model, AlphaZeroV3Net)
    is_entity_net = is_v4 or is_v5
    is_multi_seat = is_v3 or is_v4 or is_v5
    dev = select_device(str(device)) if isinstance(device, str) else device
    if dev.type == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    amp_dtype = _resolve_amp_dtype(dev, train_cfg.get("amp", "auto"))
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Hold out 15% of unique game_keys for leak-free value & policy generalization tracking
    val_frac = float(train_cfg.get("val_frac", 0.15))
    val_min_games = int(train_cfg.get("val_min_games", 8))
    train_ds, val_ds = split_train_val_by_game(dataset, val_frac=val_frac, min_games=val_min_games)

    model.to(dev)
    model.train()

    epochs = int(train_cfg.get("epochs", 2))
    req_batch_size = int(train_cfg.get("batch_size", 128))
    batch_size = (
        auto_tune_train_batch_size(dev, req_batch_size, is_v5=is_v5)
        if bool(train_cfg.get("auto_batch_size", False))
        else req_batch_size
    )
    lr = float(train_cfg.get("lr", 5e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-3))
    value_lr_scale = max(0.05, float(train_cfg.get("value_lr_scale", 1.0)))
    value_weight_decay = float(train_cfg.get("value_weight_decay", weight_decay))
    w_pol = float(train_cfg.get("policy_loss_weight", 1.0))
    w_val = float(train_cfg.get("value_loss_weight", 1.0))
    w_ent = float(train_cfg.get("entropy_weight", 0.01))
    w_aux_rank = float(train_cfg.get("aux_rank_weight", 0.15))
    w_aux_turns = float(train_cfg.get("aux_turns_weight", 0.10))
    w_aux_delta = float(train_cfg.get("aux_delta_weight", 0.15 if is_v5 else 0.0))
    w_ar_ptr = float(train_cfg.get("ar_pointer_weight", 0.50 if is_v5 else 0.0))
    awr_w = float(train_cfg.get("awr_weight", 0.0))
    awr_beta = max(0.05, float(train_cfg.get("awr_beta", 0.5)))
    awr_kl_w = float(train_cfg.get("awr_kl_weight", 0.0))
    val_lambda = float(train_cfg.get("value_target_lambda", 1.0))
    eff_nn_w = max(0.0, min(1.0, float(nn_value_weight)))
    eff_val_lambda = 1.0 - (1.0 - val_lambda) * eff_nn_w
    unsearched_w = float(train_cfg.get("unsearched_policy_weight", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    # Value anti-overfitting & Stage 0 teacher BC knobs
    smooth_base = max(0.0, float(train_cfg.get("value_label_smooth_base", 0.08)))
    smooth_early = max(0.0, float(train_cfg.get("value_label_smooth_early", 0.35)))
    smooth_tau = max(1.0, float(train_cfg.get("value_label_smooth_tau", 8.0)))
    state_noise_std = max(0.0, float(train_cfg.get("state_noise_std", 0.02)))
    entity_dropout = max(0.0, min(0.8, float(train_cfg.get("entity_dropout", 0.0))))
    value_trunk_grad_scale = float(train_cfg.get("value_trunk_grad_scale", 1.0))
    max_val_steps = int(train_cfg.get("max_value_steps_per_game", 0))
    awr_win_only = bool(train_cfg.get("awr_win_only", True))
    bc_weight = float(train_cfg.get("bc_weight", 1.0))
    bc_smooth = max(0.0, min(0.3, float(train_cfg.get("bc_label_smoothing", 0.05))))
    save_best_val = bool(train_cfg.get("save_best_val", False))
    val_patience = int(train_cfg.get("val_patience", 2))

    # V6 AlphaZero/KataGo training methodology knobs (all default 0.0 for 100% V1-V5 backward compatibility)
    policy_surprise_weight = max(0.0, float(train_cfg.get("policy_surprise_weight", 0.0)))
    td_value_weight = max(0.0, float(train_cfg.get("td_value_weight", 0.0)))
    seat_prior_calib_weight = max(0.0, float(train_cfg.get("seat_prior_calib_weight", 0.0)))
    awr_td_blend = max(0.0, min(1.0, float(train_cfg.get("awr_td_blend", 0.0))))
    awr_blunder_drop = float(train_cfg.get("awr_blunder_drop", -0.08))
    ema_decay = max(0.0, min(0.9999, float(train_cfg.get("ema_decay", 0.0))))

    # V7 Opponent Belief Aux Loss + Off-Policy Retrace(lambda) IS knobs (all default off for V1-V6 backward compat)
    w_aux_belief = max(0.0, float(train_cfg.get("aux_belief_weight", 0.0)))
    retrace_td = bool(train_cfg.get("retrace_td", False))
    retrace_clip = max(0.2, float(train_cfg.get("retrace_clip", 1.0)))

    # V8 Suphx Privileged Oracle Critic Distillation + Single-Step Privileged TD-Advantage AWR (default off for V1-V7 compat)
    oracle_critic_weight = max(0.0, float(train_cfg.get("oracle_critic_weight", 0.0)))
    oracle_distill_beta = max(0.0, min(0.8, float(train_cfg.get("oracle_distill_beta", 0.0))))
    oracle_td_awr_blend = max(0.0, min(1.0, float(train_cfg.get("oracle_td_awr_blend", 0.0))))

    ds_stats = dataset.stats()
    tr_stats = train_ds.stats()
    total_samples = len(train_ds)
    total_searched = int(tr_stats["searched"])
    total_teacher = int(tr_stats.get("teacher", 0))
    total_pol_trainable = int(tr_stats["policy_trainable"])
    total_unsearched_pol = max(0, total_pol_trainable - total_searched - total_teacher)
    searched_frac = total_searched / max(1, total_samples)
    teacher_frac = total_teacher / max(1, total_samples)
    unsearched_pol_frac = total_unsearched_pol / max(1, total_samples)

    # Pre-index samples by (game_key, seat) once for fast O(N) per-epoch sparse value subsampling
    seat_groups: list[list[int]] = []
    if max_val_steps > 0:
        by_seat: dict[str, list[int]] = {}
        for idx, s in enumerate(train_ds.samples):
            key = s.seat_key or s.game_key or f"idx:{idx}"
            by_seat.setdefault(key, []).append(idx)
        seat_groups = list(by_seat.values())

    gen = torch.Generator()
    gen.manual_seed(seed)
    ep_rng = random.Random(seed ^ 0x517CC1B7)
    base_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, total_samples),
        shuffle=True,
        collate_fn=collate_replay_batch,
        generator=gen,
    )

    # Decouple trunk/policy vs value/aux optimizer groups (slower LR + stronger weight decay on value head)
    trunk_decay, trunk_no_decay, val_decay, val_no_decay = [], [], [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_vp = _is_value_param_name(pname)
        if param.ndim >= 2:
            (val_decay if is_vp else trunk_decay).append(param)
        else:
            (val_no_decay if is_vp else trunk_no_decay).append(param)

    param_groups = []
    if trunk_decay:
        param_groups.append({"params": trunk_decay, "lr": lr, "weight_decay": weight_decay})
    if trunk_no_decay:
        param_groups.append({"params": trunk_no_decay, "lr": lr, "weight_decay": 0.0})
    if val_decay:
        param_groups.append({"params": val_decay, "lr": lr * value_lr_scale, "weight_decay": value_weight_decay})
    if val_no_decay:
        param_groups.append({"params": val_no_decay, "lr": lr * value_lr_scale, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.time()
    history: list[dict[str, float]] = []
    best_val_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] | None = None
    bad_val_epochs = 0

    # V6 Upgrade E: Polyak EMA shadow weights (floating-point params in FP32; non-float buffers copied directly)
    ema_shadow: dict[str, torch.Tensor] | None = None
    ema_steps = 0
    if ema_decay > 0.0:
        ema_shadow = {
            k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
            for k, v in model.state_dict().items()
        }

    for epoch in range(1, epochs + 1):
        # V8 Pillar 5: Refresh live Suphx privileged single-step TD advantages on train_ds ONLY (zero val leakage!)
        if is_v5 and oracle_critic_weight > 0.0 and oracle_td_awr_blend > 0.0:
            oracle_warm = bool(torch.count_nonzero(model.oracle_fc2.weight).item() > 0)
            if epoch >= 2 or epochs == 1 or oracle_warm:
                refresh_oracle_td_advantages(model, train_ds, batch_size=batch_size, dev=dev, amp_dtype=amp_dtype)

        # Per-epoch sparse value subsampling (breaks 80-step same-game correlation while preserving 100% of policy steps)
        if max_val_steps > 0:
            for s in train_ds.samples:
                s.value_active = False
            for idxs in seat_groups:
                picked = idxs if len(idxs) <= max_val_steps else ep_rng.sample(idxs, max_val_steps)
                for idx in picked:
                    train_ds.samples[idx].value_active = True
            active_samples = [s for s in train_ds.samples if s.value_active or s.policy_trainable]
            if not active_samples:
                active_samples = train_ds.samples
            ep_total = len(active_samples)
            searched_frac = total_searched / max(1, ep_total)
            teacher_frac = total_teacher / max(1, ep_total)
            unsearched_pol_frac = total_unsearched_pol / max(1, ep_total)
            loader = DataLoader(
                AlphaZeroReplayDataset(active_samples),
                batch_size=min(batch_size, ep_total),
                shuffle=True,
                collate_fn=collate_replay_batch,
                generator=gen,
            )
        else:
            for s in train_ds.samples:
                s.value_active = True
            searched_frac = total_searched / max(1, total_samples)
            teacher_frac = total_teacher / max(1, total_samples)
            unsearched_pol_frac = total_unsearched_pol / max(1, total_samples)
            loader = base_loader

        model.train()
        tot_loss = 0.0
        tot_pol_sum = 0.0
        tot_bc_sum = 0.0
        tot_awr_sum = 0.0
        tot_ar_sum = 0.0
        tot_val = 0.0
        tot_aux = 0.0
        tot_delta_sum = 0.0
        tot_ent_searched_sum = 0.0
        tot_ent_all_sum = 0.0
        tot_kl = 0.0
        tot_surprise_sum = 0.0
        surprise_n = 0
        tot_td_val_sum = 0.0
        td_val_n = 0
        tot_calib_sum = 0.0
        calib_steps = 0
        tot_belief_sum = 0.0
        belief_n = 0
        belief_hits = 0
        belief_slots = 0
        tot_oracle_sum = 0.0
        oracle_n = 0
        oracle_seat_hits = 0
        oracle_seat_n = 0
        oracle_adv_used_n = 0
        tot_retrace_sum = 0.0
        retrace_n = 0
        self_win_pred_sum = 0.0
        self_win_pred_n = 0
        searched_n = 0
        teacher_n = 0
        teacher_top1_hits = 0
        unsearched_n = 0
        ar_steps_n = 0
        ar_hits = 0
        delta_n = 0
        mcts_top1_hits = 0
        seat_win_hits = 0
        seat_win_n = 0
        val_active_n = 0
        sample_n = 0
        pass_prob_sum = 0.0
        delegate_prob_sum = 0.0
        avoidable_del_sum = 0.0
        avoidable_del_n = 0
        surf_n = [0, 0, 0, 0]
        surf_p0 = [0.0, 0.0, 0.0, 0.0]
        surf_p1 = [0.0, 0.0, 0.0, 0.0]
        win_v_sum = 0.0
        win_v_n = 0
        loss_v_sum = 0.0
        loss_v_n = 0

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if (amp_dtype is not None and dev.type == "cuda")
            else nullcontext()
        )

        for batch in loader:
            state = batch["state"].to(dev)
            bs = state.size(0)
            opponents = batch["opponents"].to(dev)
            seat_alive = batch["seat_alive"].to(dev)
            entities = batch["entities"].to(dev)
            entity_mask = batch["entity_mask"].to(dev)
            actions = batch["actions"].to(dev)
            offsets = batch["offsets"].to(dev)
            target_seats = batch["target_seats"].to(dev)
            target_entities = batch["target_entities"].to(dev)
            group_ids = batch["group_ids"].to(dev)
            mask = batch["action_mask"].to(dev)
            mcts_pi = batch["mcts_pi"].to(dev)
            prior_pi = batch["prior_pi"].to(dev)
            chosen = batch["chosen"].to(dev)
            pol_trainable = batch["policy_trainable"].to(dev)
            searched = batch["searched"].to(dev) & pol_trainable
            is_teacher = batch["is_teacher"].to(dev) & (~searched) & pol_trainable
            val_active = batch["value_active"].to(dev)
            outcome_z = batch["outcome_z"].to(dev)
            winner_seat_rel = batch["winner_seat_rel"].to(dev)
            elim_rank = batch["elim_rank"].to(dev)
            turns_rem_log = batch["turns_remaining_log"].to(dev)
            mcts_q = batch["mcts_q"].to(dev)
            nn_v_old = batch["nn_v_old"].to(dev)
            raw_td_next_v = batch.get("td_next_v")
            raw_has_td_next = batch.get("has_td_next")
            raw_td_step_adv = batch.get("td_step_adv")
            td_next_v = (
                raw_td_next_v.to(dev)
                if raw_td_next_v is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_td_next = (
                raw_has_td_next.to(dev)
                if raw_has_td_next is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            td_step_adv = (
                raw_td_step_adv.to(dev)
                if raw_td_step_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            raw_oracle_td_adv = batch.get("oracle_td_adv")
            raw_has_oracle_adv = batch.get("has_oracle_adv")
            oracle_td_adv = (
                raw_oracle_td_adv.to(dev)
                if raw_oracle_td_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_oracle_adv = (
                raw_has_oracle_adv.to(dev)
                if raw_has_oracle_adv is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            surface_id = batch["surface_id"].to(dev)
            turn = batch["turn"].to(dev)
            sample_w = batch["sample_weight"].to(dev).clamp_min(1e-4)
            state_delta = batch["state_delta"].to(dev)
            has_state_delta = batch["has_state_delta"].to(dev)
            raw_opp_belief = batch.get("opp_belief")
            raw_opp_belief_mask = batch.get("opp_belief_mask")
            raw_has_opp_belief = batch.get("has_opp_belief")
            model_b_dim = model.belief_dim if is_v5 else 3
            opp_belief = (
                raw_opp_belief.to(dev)
                if raw_opp_belief is not None
                else torch.zeros((bs, 3, model_b_dim), dtype=torch.float32, device=dev)
            )
            has_opp_belief = (
                raw_has_opp_belief.to(dev)
                if raw_has_opp_belief is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            ar_steps_batch = batch.get("ar_steps")

            aux_loss = torch.zeros((), device=dev)

            # Light continuous-state & entity jitter + non-target Entity Dropout (breaks game-fingerprint memorization)
            state_in = state
            opps_in = opponents
            ents_in = entities
            ent_mask_in = entity_mask
            if state_noise_std > 0.0:
                state_in = state + torch.randn_like(state) * state_noise_std
                if is_multi_seat:
                    opp_alive_mask = (seat_alive[:, 1:4] > 0.5).unsqueeze(-1).float()
                    opp_noise = torch.randn_like(opponents) * state_noise_std
                    opp_noise[:, :, 0] = 0.0
                    opps_in = opponents + opp_noise * opp_alive_mask
                if is_entity_net and entities.size(1) > 0:
                    ent_noise = torch.zeros_like(entities)
                    ent_noise[:, :, 9:12] = torch.randn_like(entities[:, :, 9:12]) * state_noise_std
                    text_start = 48 if is_v5 else 36
                    if entities.size(2) > text_start:
                        ent_noise[:, :, text_start:] = torch.randn_like(entities[:, :, text_start:]) * (
                            0.5 * state_noise_std
                        )
                    ents_in = entities + ent_noise * entity_mask.float().unsqueeze(-1)
            if is_entity_net and entity_dropout > 0.0 and entities.size(1) > 0:
                keep_ent = torch.rand(entity_mask.shape, device=dev) >= entity_dropout
                # Always protect entities directly referenced by any legal action in this menu
                valid_te = (target_entities >= 0) & (target_entities < entities.size(1)) & mask
                if valid_te.any():
                    protected = torch.zeros_like(entity_mask)
                    safe_te = torch.where(
                        valid_te,
                        target_entities.clamp(0, entities.size(1) - 1),
                        torch.zeros_like(target_entities),
                    )
                    protected.scatter_(1, safe_te, valid_te)
                    keep_ent = keep_ent | protected
                ent_mask_in = entity_mask & keep_ent

            em_v5_for_ar: torch.Tensor | None = None
            with amp_ctx:
                if is_v5:
                    s_v5, o_v5, e_v5, em_v5, a_v5 = _align_v5_inputs(
                        model, state_in, opps_in, ents_in, ent_mask_in, actions
                    )
                    em_v5_for_ar = em_v5
                    out = model.forward_v5(
                        global_state=s_v5,
                        opponents=o_v5,
                        seat_alive=seat_alive,
                        actions=a_v5,
                        offsets=offsets,
                        entities=e_v5,
                        entity_mask=em_v5,
                        target_seats=target_seats,
                        target_entities=target_entities,
                        action_mask=mask,
                        group_ids=group_ids,
                        chosen_indices=chosen,
                        value_trunk_grad_scale=value_trunk_grad_scale,
                    )
                elif is_v4:
                    out = model.forward_v4(
                        global_state=state_in,
                        opponents=opps_in,
                        seat_alive=seat_alive,
                        actions=actions,
                        offsets=offsets,
                        entities=ents_in,
                        entity_mask=ent_mask_in,
                        target_seats=target_seats,
                        target_entities=target_entities,
                        action_mask=mask,
                        group_ids=group_ids,
                        value_trunk_grad_scale=value_trunk_grad_scale,
                    )
                elif is_v3:
                    out = model.forward_v3(
                        global_state=state_in,
                        opponents=opps_in,
                        seat_alive=seat_alive,
                        actions=actions,
                        offsets=offsets,
                        target_seats=target_seats,
                        action_mask=mask,
                        group_ids=group_ids,
                    )
                else:
                    out = None

            if out is not None:
                logits = out["logits"].float()
                log_probs = out["log_probs"].float()
                values = out["values"].float()
                seat_win_logits = out["seat_win_logits"].float()
                seat_win_probs = out["seat_win_probs"].float()
                rank_logits = out["rank_logits"].float()
                turns_pred = out["turns_pred"].float()

                # Primary value loss on sparse active snapshots: time-smoothed & recency-balanced 4-seat winner CE
                has_wseat = val_active & (winner_seat_rel >= 0) & (winner_seat_rel < 4)
                no_wseat = val_active & (~has_wseat)
                per_val = torch.zeros(bs, device=dev)
                b_tgt_aligned: torch.Tensor | None = None
                b_mask_aligned: torch.Tensor | None = None
                if is_v5 and has_opp_belief.any():
                    b_tgt_aligned, b_mask_aligned = _align_belief_targets(
                        opp_belief, raw_opp_belief_mask, model.belief_dim
                    )
                if has_wseat.any():
                    alpha = (smooth_base + smooth_early * torch.exp(-turn[has_wseat] / smooth_tau)).clamp(0.0, 0.85)
                    alive_sub = seat_alive[has_wseat]
                    alive_unif = alive_sub / alive_sub.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    one_hot = F.one_hot(winner_seat_rel[has_wseat], num_classes=4).float()
                    soft_tgt = (1.0 - alpha.unsqueeze(-1)) * one_hot + alpha.unsqueeze(-1) * alive_unif
                    seat_lp = F.log_softmax(seat_win_logits[has_wseat], dim=-1)
                    safe_seat_lp = torch.where(alive_sub > 0.5, seat_lp, torch.zeros_like(seat_lp))
                    per_val[has_wseat] = -(soft_tgt * safe_seat_lp).sum(dim=-1)
                    with torch.no_grad():
                        pred_wseat = seat_win_logits[has_wseat].argmax(dim=-1)
                        seat_win_hits += int((pred_wseat == winner_seat_rel[has_wseat]).sum().item())
                        seat_win_n += int(has_wseat.sum().item())

                # V8 Pillar 5: Suphx Privileged Oracle Critic (detached trunk -> ZERO leakage) + Asymmetric KL Distillation
                if (
                    is_v5
                    and oracle_critic_weight > 0.0
                    and b_tgt_aligned is not None
                    and (has_wseat & has_opp_belief).any()
                ):
                    oc_mask = has_wseat & has_opp_belief
                    oc_out = model.oracle_critic_forward(
                        out["seats"][oc_mask],
                        seat_alive[oc_mask],
                        b_tgt_aligned[oc_mask],
                    )
                    oc_logits = oc_out["oracle_seat_logits"].float()
                    oc_probs = oc_out["oracle_seat_probs"].float()
                    oc_alive = seat_alive[oc_mask]
                    oc_alpha = (smooth_base + smooth_early * torch.exp(-turn[oc_mask] / smooth_tau)).clamp(0.0, 0.85)
                    oc_unif = oc_alive / oc_alive.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    oc_onehot = F.one_hot(winner_seat_rel[oc_mask], num_classes=4).float()
                    oc_soft_tgt = (1.0 - oc_alpha.unsqueeze(-1)) * oc_onehot + oc_alpha.unsqueeze(-1) * oc_unif
                    oc_lp = F.log_softmax(oc_logits, dim=-1)
                    safe_oc_lp = torch.where(oc_alive > 0.5, oc_lp, torch.zeros_like(oc_lp))
                    per_oc = -(oc_soft_tgt * safe_oc_lp).sum(dim=-1)
                    oc_sw = sample_w[oc_mask]
                    oracle_loss = (per_oc * oc_sw).sum() / oc_sw.sum().clamp_min(1e-6)
                    aux_loss = aux_loss + oracle_critic_weight * oracle_loss
                    with torch.no_grad():
                        tot_oracle_sum += float(per_oc.sum().item())
                        oracle_n += int(oc_mask.sum().item())
                        oracle_seat_hits += int((oc_logits.argmax(dim=-1) == winner_seat_rel[oc_mask]).sum().item())
                        oracle_seat_n += int(oc_mask.sum().item())

                    if oracle_distill_beta > 0.0:
                        p_oc_sg = oc_probs.detach()
                        pub_lp_oc = F.log_softmax(seat_win_logits[oc_mask], dim=-1)
                        safe_pub_lp_oc = torch.where(oc_alive > 0.5, pub_lp_oc, torch.zeros_like(pub_lp_oc))
                        safe_oc_ent = torch.where(
                            oc_alive > 0.5,
                            p_oc_sg * torch.log(p_oc_sg.clamp_min(1e-8)),
                            torch.zeros_like(p_oc_sg),
                        )
                        kl_oc_to_pub = (safe_oc_ent - p_oc_sg * safe_pub_lp_oc).sum(dim=-1).clamp_min(0.0)
                        per_val[oc_mask] = (
                            (1.0 - oracle_distill_beta) * per_val[oc_mask]
                            + oracle_distill_beta * kl_oc_to_pub
                        )

                if no_wseat.any():
                    win_01 = (outcome_z[no_wseat] > 0).float()
                    p_self = seat_win_probs[no_wseat, 0].clamp(1e-6, 1.0 - 1e-6)
                    per_val[no_wseat] = F.binary_cross_entropy(p_self, win_01, reduction="none")
                if val_active.any():
                    v_cnt = int(val_active.sum().item())
                    value_loss = (per_val[val_active] * sample_w[val_active]).sum() / sample_w[val_active].sum().clamp_min(1e-6)
                    val_active_n += v_cnt
                    tot_val += float(value_loss.item()) * v_cnt
                else:
                    value_loss = torch.zeros((), device=dev)

                if eff_val_lambda < 1.0:
                    s_va = searched & val_active
                    if s_va.any():
                        q_mse = F.mse_loss(values[s_va], mcts_q[s_va])
                        value_loss = eff_val_lambda * value_loss + (1.0 - eff_val_lambda) * q_mse
                    elif td_value_weight == 0.0 and (val_active & has_td_next).any():
                        td_va = val_active & has_td_next
                        td_mse_blend = F.mse_loss(values[td_va], td_next_v[td_va])
                        value_loss = eff_val_lambda * value_loss + (1.0 - eff_val_lambda) * td_mse_blend

                # V6 Upgrade C: Seat-Prior Calibration Regularizer & always track self_win_pred_mean for multi-seat
                if val_active.any():
                    with torch.no_grad():
                        self_win_pred_sum += float(seat_win_probs[val_active, 0].sum().item())
                        self_win_pred_n += int(val_active.sum().item())
                    if seat_prior_calib_weight > 0.0:
                        n_alive = seat_alive[val_active].sum(dim=-1).clamp_min(1.0)
                        target_p0 = (1.0 / n_alive).mean()
                        pred_p0_mean = seat_win_probs[val_active, 0].mean()
                        calib_loss = (pred_p0_mean - target_p0).pow(2)
                        aux_loss = aux_loss + seat_prior_calib_weight * calib_loss
                        with torch.no_grad():
                            tot_calib_sum += float(calib_loss.item())
                            calib_steps += 1

                if w_aux_rank > 0.0:
                    has_rank = val_active & (elim_rank >= 0) & (elim_rank < 4)
                    if has_rank.any():
                        per_rk = F.cross_entropy(
                            rank_logits[has_rank], elim_rank[has_rank], reduction="none", label_smoothing=min(0.12, smooth_base)
                        )
                        aux_loss = aux_loss + w_aux_rank * (
                            (per_rk * sample_w[has_rank]).sum() / sample_w[has_rank].sum().clamp_min(1e-6)
                        )
                if w_aux_turns > 0.0:
                    has_turns = val_active & (turns_rem_log >= 0.0)
                    if has_turns.any():
                        per_tr = F.smooth_l1_loss(turns_pred[has_turns], turns_rem_log[has_turns], reduction="none")
                        aux_loss = aux_loss + w_aux_turns * (
                            (per_tr * sample_w[has_turns]).sum() / sample_w[has_turns].sum().clamp_min(1e-6)
                        )
                # V5 Cardsformer Auxiliary Post-Action State-Delta Loss (training-only world-model supervision)
                if is_v5 and w_aux_delta > 0.0 and has_state_delta.any() and "state_delta_pred" in out:
                    d_pred = out["state_delta_pred"].float()
                    per_delta = F.smooth_l1_loss(
                        d_pred[has_state_delta], state_delta[has_state_delta], reduction="none"
                    ).mean(dim=-1)
                    delta_loss = (per_delta * sample_w[has_state_delta]).sum() / sample_w[has_state_delta].sum().clamp_min(1e-6)
                    aux_loss = aux_loss + w_aux_delta * delta_loss
                    with torch.no_grad():
                        dn = int(has_state_delta.sum().item())
                        tot_delta_sum += float(per_delta.sum().item())
                        delta_n += dn

                # V7/V8 Opponent Hand Belief Auxiliary Loss (BCE over alive opponent slots x valid belief dims)
                if (
                    is_v5
                    and w_aux_belief > 0.0
                    and has_opp_belief.any()
                    and b_tgt_aligned is not None
                    and b_mask_aligned is not None
                    and "opp_belief_logits" in out
                ):
                    b_logits = out["opp_belief_logits"][has_opp_belief].float()
                    b_tgt = b_tgt_aligned[has_opp_belief]
                    b_dim_mask = b_mask_aligned[has_opp_belief].float()
                    opp_alive = (seat_alive[has_opp_belief, 1:4] > 0.5).unsqueeze(-1).float()
                    valid_mask = opp_alive * b_dim_mask
                    per_bce = F.binary_cross_entropy_with_logits(b_logits, b_tgt, reduction="none") * valid_mask
                    denom = valid_mask.sum(dim=(1, 2)).clamp_min(1.0)
                    per_sample_bce = per_bce.sum(dim=(1, 2)) / denom
                    b_sw = sample_w[has_opp_belief]
                    belief_loss = (per_sample_bce * b_sw).sum() / b_sw.sum().clamp_min(1e-6)
                    aux_loss = aux_loss + w_aux_belief * belief_loss
                    with torch.no_grad():
                        tot_belief_sum += float(per_sample_bce.sum().item())
                        belief_n += int(has_opp_belief.sum().item())
                        alive_slots = valid_mask > 0.5
                        if alive_slots.any():
                            belief_hits += int(((b_logits[alive_slots] > 0.0) == (b_tgt[alive_slots] >= 0.5)).sum().item())
                            belief_slots += int(alive_slots.sum().item())
            else:
                logits, values = model(state_in, actions, offsets, action_mask=mask)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                values = values.float()
                if (
                    eff_val_lambda < 1.0
                    and td_value_weight == 0.0
                    and not (searched & val_active).any()
                    and (val_active & has_td_next).any()
                ):
                    y_val = torch.where(
                        has_td_next,
                        eff_val_lambda * outcome_z + (1.0 - eff_val_lambda) * td_next_v,
                        outcome_z,
                    )
                else:
                    y_val = torch.where(
                        searched,
                        eff_val_lambda * outcome_z + (1.0 - eff_val_lambda) * mcts_q,
                        outcome_z,
                    )
                if val_active.any():
                    v_cnt = int(val_active.sum().item())
                    per_val = F.mse_loss(values[val_active], y_val[val_active], reduction="none")
                    value_loss = (per_val * sample_w[val_active]).sum() / sample_w[val_active].sum().clamp_min(1e-6)
                    val_active_n += v_cnt
                    tot_val += float(value_loss.item()) * v_cnt
                else:
                    value_loss = torch.zeros((), device=dev)

            # V6 Upgrade B + V7 Off-Policy Retrace(lambda) Truncated IS: N-Step TD value bootstrap MSE supervision
            if td_value_weight > 0.0:
                td_mask = val_active & has_td_next
                if td_mask.any():
                    per_td = F.mse_loss(values[td_mask], td_next_v[td_mask], reduction="none")
                    td_w = sample_w[td_mask]
                    if retrace_td:
                        p_cur_ch = log_probs.detach().exp().gather(1, chosen.unsqueeze(1)).squeeze(1)[td_mask]
                        p_old_ch = prior_pi.gather(1, chosen.unsqueeze(1)).squeeze(1)[td_mask].clamp_min(1e-4)
                        rho = (p_cur_ch / p_old_ch).clamp(0.15, retrace_clip)
                        td_w = td_w * rho
                        with torch.no_grad():
                            tot_retrace_sum += float(rho.sum().item())
                            retrace_n += int(td_mask.sum().item())
                    td_loss = (per_td * td_w).sum() / td_w.sum().clamp_min(1e-6)
                    value_loss = value_loss + td_value_weight * td_loss
                    with torch.no_grad():
                        td_cnt = int(td_mask.sum().item())
                        tot_td_val_sum += float(td_loss.item()) * td_cnt
                        td_val_n += td_cnt

            probs = log_probs.exp() * mask.float()
            safe_log_p = torch.where(mask, log_probs, torch.zeros_like(log_probs))
            per_ent = -(probs * safe_log_p).sum(dim=-1)

            # 1. Searched MCTS policy distillation (unbiased per-sample weighting; V6 KataGo Policy Surprise Weighting)
            expected_searched = max(1.0, bs * searched_frac)
            if total_searched > 0 and searched.any():
                pi_s = mcts_pi[searched]
                per_ce_searched = -(pi_s * safe_log_p[searched]).sum(dim=-1)
                if policy_surprise_weight > 0.0:
                    with torch.no_grad():
                        kl_prior = (
                            pi_s
                            * (
                                torch.log(pi_s.clamp_min(1e-8))
                                - torch.log(prior_pi[searched].clamp_min(1e-8))
                            )
                        ).sum(dim=-1).clamp(0.0, 2.0)
                        raw_sw = 1.0 + policy_surprise_weight * kl_prior
                        norm_sw = raw_sw / raw_sw.mean().clamp_min(1e-6)
                        tot_surprise_sum += float(raw_sw.sum().item())
                        surprise_n += int(searched.sum().item())
                    ce_searched = (per_ce_searched * norm_sw).sum() / expected_searched
                else:
                    ce_searched = per_ce_searched.sum() / expected_searched
                ent_searched = per_ent[searched].sum() / expected_searched
                with torch.no_grad():
                    n_s = int(searched.sum().item())
                    pi_ent = -(pi_s * torch.log(pi_s.clamp_min(1e-8))).sum(dim=-1)
                    tot_pol_sum += float(per_ce_searched.sum().item())
                    tot_ent_searched_sum += float(per_ent[searched].sum().item())
                    tot_kl += float((per_ce_searched - pi_ent).sum().item())
                    pred_top = log_probs[searched].argmax(dim=-1)
                    targ_top = pi_s.argmax(dim=-1)
                    mcts_top1_hits += int((pred_top == targ_top).sum().item())
                    searched_n += n_s
            else:
                ce_searched = torch.zeros((), device=dev)
                ent_searched = torch.zeros((), device=dev)

            policy_loss = ce_searched
            ent_reg = ent_searched

            # 2. Stage 0 Teacher Smooth Behavioral Cloning (covers Priority, Combat, & all V4/V5 sub-choice hooks)
            if total_teacher > 0 and bc_weight > 0.0 and is_teacher.any():
                expected_teacher = max(1.0, bs * teacher_frac)
                mask_t = mask[is_teacher].float()
                n_valid_t = mask_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
                one_hot_t = F.one_hot(chosen[is_teacher], num_classes=log_probs.size(1)).float()
                smooth_tgt_t = ((1.0 - bc_smooth) * one_hot_t + (bc_smooth / n_valid_t)) * mask_t
                per_bc = -(smooth_tgt_t * safe_log_p[is_teacher]).sum(dim=-1)
                bc_loss = per_bc.sum() / expected_teacher
                policy_loss = policy_loss + bc_weight * bc_loss
                with torch.no_grad():
                    n_t = int(is_teacher.sum().item())
                    tot_bc_sum += float(per_bc.sum().item())
                    teacher_top1_hits += int((log_probs[is_teacher].argmax(dim=-1) == chosen[is_teacher]).sum().item())
                    teacher_n += n_t

            # 3. Online unsearched policy update (V6/V8 Two-Sided Privileged TD-Advantage AWR + Blunder Suppression + KL trust region)
            uns_mask = (~searched) & (~is_teacher) & pol_trainable
            if total_unsearched_pol > 0 and uns_mask.any():
                expected_uns = max(1.0, bs * unsearched_pol_frac)
                if awr_w > 0.0 or awr_kl_w > 0.0:
                    use_oc_adv = oracle_td_awr_blend > 0.0
                    eff_has_td_all = (has_oracle_adv & use_oc_adv) | (has_td_next & (awr_td_blend > 0.0))
                    eff_step_adv_all = torch.where(has_oracle_adv, oracle_td_adv, td_step_adv) if use_oc_adv else td_step_adv
                    eff_blend_all = torch.where(
                        has_oracle_adv & use_oc_adv,
                        torch.full_like(td_step_adv, oracle_td_awr_blend),
                        torch.full_like(td_step_adv, awr_td_blend),
                    )
                    if awr_win_only:
                        win_u = outcome_z[uns_mask] > 0
                        if win_u.any():
                            p_base_w = (0.5 * (nn_v_old[uns_mask][win_u] + 1.0)).clamp(0.05, 0.95)
                            adv_outcome = (1.0 - p_base_w).clamp_min(0.0)
                            if awr_td_blend > 0.0 or use_oc_adv:
                                has_td_w = eff_has_td_all[uns_mask][win_u]
                                raw_td_adv_w = eff_step_adv_all[uns_mask][win_u]
                                blend_w = eff_blend_all[uns_mask][win_u]
                                adv_blended = (
                                    (1.0 - blend_w) * adv_outcome
                                    + blend_w * raw_td_adv_w.clamp(-1.0, 1.0)
                                )
                                adv_w = torch.where(has_td_w, adv_blended, adv_outcome)
                                awr_weights = torch.exp(adv_w / awr_beta).clamp(0.15, 5.0)
                                blunder_w = has_td_w & (raw_td_adv_w < awr_blunder_drop)
                                if blunder_w.any():
                                    awr_weights = torch.where(blunder_w, awr_weights * 0.25, awr_weights)
                                if use_oc_adv:
                                    oracle_adv_used_n += int(has_oracle_adv[uns_mask][win_u].sum().item())
                            else:
                                adv_w = adv_outcome
                                awr_weights = torch.exp(adv_w / awr_beta).clamp(0.5, 5.0)
                            awr_weights = awr_weights / awr_weights.mean().clamp_min(1e-6)
                            per_nll_w = F.nll_loss(log_probs[uns_mask][win_u], chosen[uns_mask][win_u], reduction="none")
                            awr_nll = (awr_weights * per_nll_w).sum() / expected_uns
                            with torch.no_grad():
                                tot_awr_sum += float((awr_weights * per_nll_w).sum().item())
                                unsearched_n += int(win_u.sum().item())
                        else:
                            awr_nll = torch.zeros((), device=dev)
                    else:
                        win_01_u = (outcome_z[uns_mask] > 0).float()
                        p_base_u = (0.5 * (nn_v_old[uns_mask] + 1.0)).clamp(0.05, 0.95)
                        adv_outcome_u = win_01_u - p_base_u
                        if awr_td_blend > 0.0 or use_oc_adv:
                            has_td_u = eff_has_td_all[uns_mask]
                            raw_td_adv_u = eff_step_adv_all[uns_mask]
                            blend_u = eff_blend_all[uns_mask]
                            adv_blended_u = (
                                (1.0 - blend_u) * adv_outcome_u
                                + blend_u * raw_td_adv_u.clamp(-1.0, 1.0)
                            )
                            adv_u = torch.where(has_td_u, adv_blended_u, adv_outcome_u)
                            awr_weights = torch.exp(adv_u / awr_beta).clamp(0.1, 5.0)
                            blunder_u = has_td_u & (raw_td_adv_u < awr_blunder_drop)
                            if blunder_u.any():
                                awr_weights = torch.where(blunder_u, awr_weights * 0.25, awr_weights)
                            if use_oc_adv:
                                oracle_adv_used_n += int(has_oracle_adv[uns_mask].sum().item())
                        else:
                            adv_u = adv_outcome_u
                            awr_weights = torch.exp(adv_u / awr_beta).clamp(0.1, 5.0)
                        awr_weights = awr_weights / awr_weights.mean().clamp_min(1e-6)
                        per_nll_u = F.nll_loss(log_probs[uns_mask], chosen[uns_mask], reduction="none")
                        awr_nll = (awr_weights * per_nll_u).sum() / expected_uns
                        with torch.no_grad():
                            tot_awr_sum += float((awr_weights * per_nll_u).sum().item())
                            unsearched_n += int(uns_mask.sum().item())

                    p_old_u = prior_pi[uns_mask]
                    safe_log_old_u = torch.where(mask[uns_mask], torch.log(p_old_u.clamp_min(1e-8)), torch.zeros_like(p_old_u))
                    per_kl_u = (p_old_u * (safe_log_old_u - safe_log_p[uns_mask])).sum(dim=-1).clamp_min(0.0)
                    awr_kl = per_kl_u.sum() / expected_uns

                    uns_loss = awr_w * awr_nll + awr_kl_w * awr_kl
                    policy_loss = policy_loss + uns_loss
                elif unsearched_w > 0.0:
                    win_uns = uns_mask & (outcome_z > 0)
                    if win_uns.any():
                        ce_uns = F.nll_loss(log_probs[win_uns], chosen[win_uns], reduction="sum") / bs
                        ent_uns = per_ent[win_uns].sum() / bs
                        policy_loss = policy_loss + unsearched_w * ce_uns
                        ent_reg = ent_reg + unsearched_w * ent_uns

            # 4. V5 Multi-Step Autoregressive Pointer BPTT (teacher-forced unroll over steps 1..T)
            if (
                is_v5
                and out is not None
                and w_ar_ptr > 0.0
                and ar_steps_batch is not None
                and em_v5_for_ar is not None
            ):
                ar_losses: list[torch.Tensor] = []
                seats_all = out["seats"]
                tctx_all = out["table_ctx"]
                eh_all = out["ent_h"]
                em_all = out["ent_mean"]
                next_ar_all = out["next_ar_ctx"]
                for b_idx in range(bs):
                    steps_b = ar_steps_batch[b_idx]
                    if not steps_b:
                        continue
                    is_t_b = bool(is_teacher[b_idx].item())
                    can_train_ar = is_t_b or (
                        bool(pol_trainable[b_idx].item())
                        and (bool(searched[b_idx].item()) or float(outcome_z[b_idx].item()) > 0.0)
                    )
                    if not can_train_ar:
                        continue
                    ch0 = int(chosen[b_idx].item())
                    cur_ar = next_ar_all[b_idx : b_idx + 1, ch0, :]  # [1, D]
                    sb = seats_all[b_idx : b_idx + 1]
                    tb = tctx_all[b_idx : b_idx + 1]
                    ehb = eh_all[b_idx : b_idx + 1]
                    emb = em_all[b_idx : b_idx + 1]
                    emask_b = em_v5_for_ar[b_idx : b_idx + 1].float()
                    for st in steps_b:
                        a_st = _pad_or_slice_last(
                            torch.from_numpy(st["actions"]).unsqueeze(0).to(dev), model.action_dim
                        )
                        o_st = torch.from_numpy(st["offsets"]).unsqueeze(0).to(dev)
                        ts_st = torch.from_numpy(st["target_seats"]).unsqueeze(0).to(dev)
                        te_st = torch.from_numpy(st["target_entities"]).unsqueeze(0).to(dev)
                        m_st = torch.ones((1, a_st.size(1)), dtype=torch.float32, device=dev)
                        with amp_ctx:
                            st_logits, st_next_ar = model.pointer_step_v5(
                                seats=sb,
                                table_ctx=tb,
                                ent_h=ehb,
                                ent_mean=emb,
                                entity_mask=emask_b,
                                ar_ctx=cur_ar,
                                actions=a_st,
                                offsets=o_st,
                                target_seats=ts_st,
                                target_entities=te_st,
                                action_mask=m_st,
                            )
                        st_lp = F.log_softmax(st_logits.float(), dim=-1)
                        ch_s = int(st["chosen"])
                        if is_t_b and bc_smooth > 0.0 and st_lp.size(1) > 1:
                            oh = F.one_hot(
                                torch.tensor([ch_s], dtype=torch.long, device=dev), num_classes=st_lp.size(1)
                            ).float()
                            sm = (1.0 - bc_smooth) * oh + (bc_smooth / float(st_lp.size(1)))
                            step_loss = -(sm * st_lp).sum(dim=-1).squeeze(0)
                        else:
                            step_loss = -st_lp[0, ch_s]
                        ar_losses.append(step_loss)
                        cur_ar = st_next_ar[:, ch_s, :]
                        with torch.no_grad():
                            tot_ar_sum += float(step_loss.item())
                            ar_steps_n += 1
                            if int(st_lp.argmax(dim=-1).item()) == ch_s:
                                ar_hits += 1
                if ar_losses:
                    policy_loss = policy_loss + w_ar_ptr * torch.stack(ar_losses).mean()

            loss = w_pol * policy_loss + w_val * value_loss + aux_loss - w_ent * ent_reg

            if loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if ema_shadow is not None:
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_shadow[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)
                            else:
                                ema_shadow[k].copy_(v.detach())
                    ema_steps += 1

            sample_n += bs
            tot_loss += float(loss.item()) * bs
            tot_aux += float(aux_loss.item()) * bs
            tot_ent_all_sum += float(per_ent.detach().sum().item())

            with torch.no_grad():
                delegate_prob_sum += float(probs[:, 0].sum().item())
                if probs.size(1) > 1:
                    pass_prob_sum += float(probs[:, 1].sum().item())
                if actions.size(-1) > 39:
                    av_mask = actions[:, 0, 39] > 0.5
                    if av_mask.any():
                        avoidable_del_sum += float(probs[av_mask, 0].sum().item())
                        avoidable_del_n += int(av_mask.sum().item())
                bucket_sid = surface_id.clamp(0, 3)
                for sid in (0, 1, 2, 3):
                    sm = bucket_sid == sid
                    if sm.any():
                        surf_n[sid] += int(sm.sum().item())
                        surf_p0[sid] += float(probs[sm, 0].sum().item())
                        if probs.size(1) > 1:
                            surf_p1[sid] += float(probs[sm, 1].sum().item())
                w_mask = outcome_z > 0
                l_mask = outcome_z < 0
                if w_mask.any():
                    win_v_sum += float(values[w_mask].sum().item())
                    win_v_n += int(w_mask.sum().item())
                if l_mask.any():
                    loss_v_sum += float(values[l_mask].sum().item())
                    loss_v_n += int(l_mask.sum().item())

        scheduler.step()
        mean_v_win = (win_v_sum / win_v_n) if win_v_n > 0 else 0.0
        mean_v_loss = (loss_v_sum / loss_v_n) if loss_v_n > 0 else 0.0
        ep_metrics: dict[str, Any] = {
            "epoch": epoch,
            "loss": round(tot_loss / sample_n, 5),
            "policy_loss": round(tot_pol_sum / searched_n, 5) if searched_n > 0 else 0.0,
            "bc_loss": round(tot_bc_sum / teacher_n, 5) if teacher_n > 0 else 0.0,
            "teacher_top1_acc": round(teacher_top1_hits / teacher_n, 4) if teacher_n > 0 else 0.0,
            "awr_loss": round(tot_awr_sum / unsearched_n, 5) if unsearched_n > 0 else 0.0,
            "ar_loss": round(tot_ar_sum / ar_steps_n, 5) if ar_steps_n > 0 else 0.0,
            "ar_top1_acc": round(ar_hits / ar_steps_n, 4) if ar_steps_n > 0 else 0.0,
            "ar_steps": ar_steps_n,
            "value_loss": round(tot_val / max(1, val_active_n), 5) if val_active_n > 0 else 0.0,
            "td_val_loss": round(tot_td_val_sum / td_val_n, 5) if td_val_n > 0 else 0.0,
            "retrace_rho": round(tot_retrace_sum / retrace_n, 4) if retrace_n > 0 else 1.0,
            "aux_loss": round(tot_aux / sample_n, 5),
            "calib_loss": round(tot_calib_sum / calib_steps, 5) if calib_steps > 0 else 0.0,
            "self_win_pred_mean": round(self_win_pred_sum / self_win_pred_n, 4) if self_win_pred_n > 0 else 0.0,
            "delta_loss": round(tot_delta_sum / delta_n, 5) if delta_n > 0 else 0.0,
            "belief_loss": round(tot_belief_sum / belief_n, 5) if belief_n > 0 else 0.0,
            "belief_acc": round(belief_hits / belief_slots, 4) if belief_slots > 0 else 0.0,
            "oracle_loss": round(tot_oracle_sum / oracle_n, 5) if oracle_n > 0 else 0.0,
            "oracle_seat_acc": round(oracle_seat_hits / oracle_seat_n, 4) if oracle_seat_n > 0 else 0.0,
            "oracle_adv_used": oracle_adv_used_n,
            "entropy": round(tot_ent_searched_sum / searched_n, 5) if searched_n > 0 else 0.0,
            "entropy_all": round(tot_ent_all_sum / sample_n, 5),
            "mcts_kl": round(tot_kl / searched_n, 5) if searched_n > 0 else 0.0,
            "surprise_mult": round(tot_surprise_sum / surprise_n, 4) if surprise_n > 0 else 1.0,
            "mcts_top1_acc": round(mcts_top1_hits / searched_n, 4) if searched_n > 0 else 0.0,
            "seat_win_acc": round(seat_win_hits / seat_win_n, 4) if seat_win_n > 0 else 0.0,
            "delegate_prob": round(delegate_prob_sum / sample_n, 4),
            "avoidable_delegate": round(avoidable_del_sum / avoidable_del_n, 4) if avoidable_del_n > 0 else 0.0,
            "pass_prob": round(pass_prob_sum / sample_n, 4),
            "priority_delegate": round(surf_p0[0] / surf_n[0], 4) if surf_n[0] > 0 else 0.0,
            "priority_pass": round(surf_p1[0] / surf_n[0], 4) if surf_n[0] > 0 else 0.0,
            "attack_native": round(surf_p0[1] / surf_n[1], 4) if surf_n[1] > 0 else 0.0,
            "attack_empty": round(surf_p1[1] / surf_n[1], 4) if surf_n[1] > 0 else 0.0,
            "block_native": round(surf_p0[2] / surf_n[2], 4) if surf_n[2] > 0 else 0.0,
            "block_empty": round(surf_p1[2] / surf_n[2], 4) if surf_n[2] > 0 else 0.0,
            "choice_delegate": round(surf_p0[3] / surf_n[3], 4) if surf_n[3] > 0 else 0.0,
            "mean_v_win": round(mean_v_win, 4),
            "mean_v_loss": round(mean_v_loss, 4),
            "v_gap": round(mean_v_win - mean_v_loss, 4),
        }

        if save_best_val and val_ds is not None and len(val_ds) > 0:
            ep_val = _evaluate_validation(model, val_ds, batch_size=batch_size, dev=dev, amp_dtype=amp_dtype)
            ep_metrics.update(ep_val)
            score = ep_val["val_value_loss"] + (0.5 * ep_val["val_bc_loss"] if total_teacher > 0 else 0.0)
            if score < best_val_score - 1e-4:
                best_val_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = ep_val
                bad_val_epochs = 0
            else:
                bad_val_epochs += 1
            history.append(ep_metrics)
            if epochs > 1:
                print(
                    f"[train] epoch {epoch}/{epochs} | loss={ep_metrics['loss']:.4f} "
                    f"bc={ep_metrics['bc_loss']:.4f}(top1={ep_metrics['teacher_top1_acc']*100:.1f}%) "
                    f"val={ep_metrics['value_loss']:.4f} delta={ep_metrics['delta_loss']:.4f} "
                    f"| VAL loss={ep_val['val_value_loss']:.4f} seat_acc={ep_val['val_seat_win_acc']*100:.1f}% "
                    f"v_gap={ep_val['val_v_gap']:+.3f} bc_top1={ep_val.get('val_teacher_top1_acc', 0.0)*100:.1f}%",
                    flush=True,
                )
            if val_patience > 0 and bad_val_epochs >= val_patience:
                print(
                    f"[train] Early stopping at epoch {epoch}/{epochs} (best val score={best_val_score:.4f})",
                    flush=True,
                )
                break
        else:
            history.append(ep_metrics)
            if epochs > 1:
                print(
                    f"[train] epoch {epoch}/{epochs} | loss={ep_metrics['loss']:.4f} "
                    f"val={ep_metrics['value_loss']:.4f} seat_acc={ep_metrics['seat_win_acc']*100:.1f}%",
                    flush=True,
                )

    # Restore best validation weights if early-stopping/checkpointing tracked a superior epoch;
    # otherwise load V6 Polyak EMA shadow weights (when enabled) before final validation eval.
    ema_applied = False
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    elif ema_shadow is not None and ema_steps > 0:
        cur_sd = model.state_dict()
        model.load_state_dict(
            {
                k: ema_shadow[k].to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
                for k in cur_sd
            }
        )
        ema_applied = True

    model.eval()
    val_metrics: dict[str, Any] | None = best_val_metrics
    if val_metrics is None and val_ds is not None and len(val_ds) > 0:
        val_metrics = _evaluate_validation(model, val_ds, batch_size=batch_size, dev=dev, amp_dtype=amp_dtype)
        history[-1].update(val_metrics)
    elif val_metrics is not None:
        history[-1].update(val_metrics)

    # Restore value_active=True on all samples cleanly so caller's dataset isn't left partially masked
    for s in train_ds.samples:
        s.value_active = True

    elapsed = time.time() - t0
    final = history[-1]
    result = {
        "arch": model.model_format,
        "device": str(dev),
        "amp": str(amp_dtype) if amp_dtype is not None else "fp32",
        "batch_size": batch_size,
        "elapsed_sec": round(elapsed, 2),
        "eff_val_lambda": round(eff_val_lambda, 4),
        "ema_applied": ema_applied,
        "dataset": ds_stats,
        "validation": val_metrics,
        "final": final,
        "history": history,
    }
    bc_str = (
        f" bc={final['bc_loss']:.4f}(top1={final['teacher_top1_acc']*100:.1f}%)"
        if teacher_n > 0
        else ""
    )
    v5_str = (
        f" delta={final['delta_loss']:.4f}"
        + (f" ar={final['ar_loss']:.4f}(top1={final['ar_top1_acc']*100:.1f}%,n={final['ar_steps']})" if final["ar_steps"] > 0 else "")
        if is_v5
        else ""
    )
    v6_parts: list[str] = []
    if policy_surprise_weight > 0.0:
        v6_parts.append(f"surp={final['surprise_mult']:.2f}x")
    if td_value_weight > 0.0:
        td_s = f"td={final['td_val_loss']:.4f}"
        if retrace_td and retrace_n > 0:
            td_s += f"(rho={final['retrace_rho']:.2f})"
        v6_parts.append(td_s)
    if seat_prior_calib_weight > 0.0:
        v6_parts.append(f"cal={final['calib_loss']:.5f}(p0={final['self_win_pred_mean']:.3f})")
    if is_v5 and w_aux_belief > 0.0 and belief_n > 0:
        v6_parts.append(f"bel={final['belief_loss']:.4f}(acc={final['belief_acc']*100:.1f}%)")
    if is_v5 and oracle_critic_weight > 0.0 and oracle_n > 0:
        v6_parts.append(f"orc={final['oracle_loss']:.4f}(acc={final['oracle_seat_acc']*100:.1f}%)")
    if ema_applied:
        v6_parts.append(f"ema={ema_decay:.3f}")
    v6_str = (" " + " ".join(v6_parts)) if v6_parts else ""
    val_str = (
        f" | VAL(g={val_metrics['val_games']} seat_acc={val_metrics['val_seat_win_acc']*100:.1f}% "
        f"v_gap={val_metrics['val_v_gap']:+.3f} val_loss={val_metrics['val_value_loss']:.4f}"
        + (f" bc_top1={val_metrics['val_teacher_top1_acc']*100:.1f}%" if val_metrics.get("val_teacher_top1_acc", 0.0) > 0 else "")
        + ")"
        if val_metrics
        else ""
    )
    print(
        f"[train:{model.model_format}] device={dev}({result['amp']},bs={batch_size}) | {elapsed:.1f}s | loss={final['loss']:.4f} "
        f"(pol={final['policy_loss']:.4f},{bc_str} awr={final['awr_loss']:.4f}, val={final['value_loss']:.4f}, aux={final['aux_loss']:.4f}{v5_str}{v6_str}) | "
        f"mcts_top1={final['mcts_top1_acc']*100:.1f}% seat_acc={final['seat_win_acc']*100:.1f}% | "
        f"pri(del={final['priority_delegate']*100:.1f}%,pass={final['priority_pass']*100:.1f}%) "
        f"atk(nat={final['attack_native']*100:.1f}%) blk(nat={final['block_native']*100:.1f}%) "
        f"ch(del={final['choice_delegate']*100:.1f}%) | "
        f"v_win={final['mean_v_win']:+.3f} v_loss={final['mean_v_loss']:+.3f} (gap={final['v_gap']:+.3f}){val_str}",
        flush=True,
    )
    return result


def save_training_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
