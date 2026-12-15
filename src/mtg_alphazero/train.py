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
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AlphaZeroPolicyValueNet, AlphaZeroV3Net, AlphaZeroV4Net, AlphaZeroV5TransformerNet
from .replay_buffer import (
    SURFACE_TO_ID,
    AlphaZeroReplayDataset,
    collate_replay_batch,
    split_train_val_by_game,
)

AnyAlphaZeroNet = AlphaZeroPolicyValueNet | AlphaZeroV3Net | AlphaZeroV4Net | AlphaZeroV5TransformerNet


def select_device(preferred: str = "auto") -> torch.device:
    pref = str(preferred or "auto").strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" or pref.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {preferred!r} requested but CUDA is not available.")
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def auto_tune_train_batch_size(dev: torch.device, requested: int, is_v5: bool = False) -> int:
    """Scale training batch size cleanly to available GPU VRAM (A100/L4 >=20GB -> 512, T4 15GB -> 256)."""
    req = max(1, int(requested))
    if dev.type != "cuda" or not torch.cuda.is_available():
        return req
    try:
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0**3)
    except Exception:
        return req
    if vram_gb >= 20.0:
        return max(req, 512)
    if vram_gb >= 12.0:
        return max(req, 192 if is_v5 else 256)
    return req


def _resolve_amp_dtype(dev: torch.device, amp_cfg: Any = "auto") -> torch.dtype | None:
    """Use native hardware BF16 AMP on Ampere/Ada+ (sm_80+, e.g. L4/A100); avoid slow emulated BF16 on T4 (sm_75)."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    if amp_cfg is False or str(amp_cfg).lower() in ("off", "none", "false", "fp32"):
        return None
    try:
        major, _minor = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return None


def _resolve_dataloader_kwargs(
    dev: torch.device,
    dataset_len: int,
    dataloader_workers: int = 0,
    *,
    persistent: bool = False,
) -> dict[str, Any]:
    """Resolve DataLoader num_workers/pin_memory (enables multiprocessing + pinned host memory on CUDA)."""
    pin_mem = dev.type == "cuda"
    req_w = max(0, int(dataloader_workers))
    eff_w = req_w if (dev.type == "cuda" and int(dataset_len) >= 2048 and os.name != "nt") else 0
    kw: dict[str, Any] = {
        "num_workers": eff_w,
        "pin_memory": pin_mem,
    }
    if eff_w > 0:
        kw["prefetch_factor"] = 2
        if persistent:
            kw["persistent_workers"] = True
    return kw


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
    self_deck: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
    sd_out: torch.Tensor | None = None
    if model.deck_dim > 0:
        if self_deck is not None:
            sd_out = _pad_or_slice_last(self_deck, model.deck_dim)
        else:
            sd_out = torch.zeros((bsz, model.deck_dim), dtype=state.dtype, device=dev)
    return s_out, o_out, e_out, em_out, a_out, sd_out


def _align_history(
    model: Any,
    batch: dict[str, Any],
    bsz: int,
    dev: torch.device,
    dtype: torch.dtype,
    row_mask: torch.Tensor | None = None,
    non_blocking: bool = False,
) -> dict[str, torch.Tensor]:
    """Return optional V11 `history`/`history_mask` kwargs iff `getattr(model, 'history_dim', 0) > 0`."""
    h_dim = int(getattr(model, "history_dim", 0) or 0)
    if h_dim <= 0:
        return {}
    h_len = max(1, int(getattr(model, "history_len", 8) or 8))
    raw_h = batch.get("history")
    raw_hm = batch.get("history_mask")
    if raw_h is not None and raw_hm is not None:
        h_t = raw_h.to(dev, non_blocking=non_blocking)
        hm_t = raw_hm.to(dev, non_blocking=non_blocking).float()
        if row_mask is not None:
            h_t = h_t[row_mask]
            hm_t = hm_t[row_mask]
        if h_t.size(1) == 0:
            cur_b = h_t.size(0)
            h_t = torch.zeros((cur_b, 1, h_dim), dtype=dtype, device=dev)
            hm_t = torch.zeros((cur_b, 1), dtype=torch.float32, device=dev)
        else:
            if h_t.size(1) > h_len:
                h_t = h_t[:, :h_len, :]
                hm_t = hm_t[:, :h_len]
            h_t = _pad_or_slice_last(h_t.to(dtype=dtype), h_dim)
    else:
        cur_b = int(row_mask.sum().item()) if row_mask is not None else bsz
        h_t = torch.zeros((cur_b, 1, h_dim), dtype=dtype, device=dev)
        hm_t = torch.zeros((cur_b, 1), dtype=torch.float32, device=dev)
    return {"history": h_t, "history_mask": hm_t}


def _align_belief_targets(
    opp_belief: torch.Tensor,
    opp_belief_mask: torch.Tensor | None,
    target_b_dim: int,
    non_blocking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align [B, 3, B_in] belief targets and valid-dim mask to model.belief_dim (3, 6, or 10)."""
    bsz, n_opp, cur_d = opp_belief.shape
    dev = opp_belief.device
    if opp_belief_mask is None:
        base_mask = torch.ones((bsz, n_opp, cur_d), dtype=torch.bool, device=dev)
    else:
        base_mask = opp_belief_mask.to(dev, non_blocking=non_blocking)
    if cur_d == target_b_dim:
        return opp_belief, base_mask
    if cur_d > target_b_dim:
        return opp_belief[..., :target_b_dim], base_mask[..., :target_b_dim]
    pad_d = target_b_dim - cur_d
    b_out = torch.cat([opp_belief, torch.zeros((bsz, n_opp, pad_d), dtype=opp_belief.dtype, device=dev)], dim=-1)
    m_out = torch.cat([base_mask, torch.zeros((bsz, n_opp, pad_d), dtype=torch.bool, device=dev)], dim=-1)
    return b_out, m_out


def _select_oracle_hand_tokens(
    model: AlphaZeroV5TransformerNet,
    batch: dict[str, Any],
    dev: torch.device,
    non_blocking: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Select training-only V13 opponent hidden hand card tokens `[B, 3, T, D_tok]` and mask `[B, 3, T]`.

    Returns `(None, None)` when the model has `oracle_hand_token_dim == 0` or older replay batches lack token fields.
    """
    token_dim = int(getattr(model, "oracle_hand_token_dim", 0) or 0)
    if token_dim <= 0:
        return None, None
    raw_tok = batch.get("opp_hand_tokens")
    raw_mask = batch.get("opp_hand_mask")
    if raw_tok is None or raw_mask is None:
        return None, None
    tok = _pad_or_slice_last(raw_tok.to(dev, non_blocking=non_blocking).float(), token_dim)
    tmask = raw_mask.to(dev, non_blocking=non_blocking).float()
    raw_has = batch.get("has_opp_hand_tokens")
    if raw_has is not None:
        has_t = raw_has.to(dev, non_blocking=non_blocking).float().view(-1, 1, 1)
        tmask = tmask * has_t
    return tok, tmask


def _select_oracle_input(
    model: AlphaZeroV5TransformerNet,
    batch: dict[str, Any],
    dev: torch.device,
    non_blocking: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Select training-only Oracle Critic input: V9 52d `opp_oracle_priv` when `oracle_priv_dim > 0`, else V8 `opp_belief`."""
    if model.oracle_priv_dim > 0:
        raw_priv = batch.get("opp_oracle_priv")
        raw_has_priv = batch.get("has_opp_oracle_priv")
        if raw_priv is not None and raw_has_priv is not None:
            return (
                _pad_or_slice_last(raw_priv.to(dev, non_blocking=non_blocking), model.oracle_priv_dim),
                raw_has_priv.to(dev, non_blocking=non_blocking),
            )
        return None, None
    raw_bel = batch.get("opp_belief")
    raw_has_bel = batch.get("has_opp_belief")
    if raw_bel is None or raw_has_bel is None:
        return None, None
    b_aligned, _ = _align_belief_targets(
        raw_bel.to(dev, non_blocking=non_blocking),
        batch.get("opp_belief_mask"),
        model.belief_dim,
        non_blocking=non_blocking,
    )
    return b_aligned, raw_has_bel.to(dev, non_blocking=non_blocking)


def _compute_opp_deck_loss_per_sample(
    out: dict[str, torch.Tensor],
    opp_deck_target: torch.Tensor,
    seat_alive: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample V9 OppDeckBelief loss: 24d structural BCEWithLogits + 0.5 * 32d cosine loss."""
    opp_alive = (seat_alive[:, 1:4] > 0.5).float()  # [M, 3]
    denom_slots = opp_alive.sum(dim=-1).clamp_min(1.0)
    struct_dim = out["opp_deck_struct_logits"].size(-1)
    tgt_struct = opp_deck_target[:, :, :struct_dim].clamp(0.0, 1.0)
    struct_bce = F.binary_cross_entropy_with_logits(
        out["opp_deck_struct_logits"].float(), tgt_struct, reduction="none"
    ).mean(dim=-1)  # [M, 3]
    per_struct = (struct_bce * opp_alive).sum(dim=-1) / denom_slots

    pred_sem = out["opp_deck_sem"].float()  # [M, 3, 32] already L2-normalized
    sem_dim = pred_sem.size(-1)
    tgt_sem = opp_deck_target[:, :, struct_dim : struct_dim + sem_dim]
    tgt_norm = torch.sqrt((tgt_sem * tgt_sem).sum(dim=-1, keepdim=True) + 1e-12)
    has_sem = (opp_alive > 0.5) & (tgt_norm.squeeze(-1) > 1e-3)
    tgt_sem_unit = tgt_sem / tgt_norm
    cos_loss = (1.0 - (pred_sem * tgt_sem_unit).sum(dim=-1)).clamp(0.0, 2.0)
    sem_w = has_sem.float()
    per_sem = (cos_loss * sem_w).sum(dim=-1) / sem_w.sum(dim=-1).clamp_min(1.0)
    return per_struct + 0.5 * per_sem


def _compute_opp_hand_sem_loss_per_sample(
    pred_hand_sem: torch.Tensor,
    tgt_hand_sem: torch.Tensor,
    seat_alive: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample V9 OppHandSem cosine loss + boolean mask of samples with >=1 non-empty hidden hand."""
    opp_alive = seat_alive[:, 1:4] > 0.5
    tgt_norm = torch.sqrt((tgt_hand_sem * tgt_hand_sem).sum(dim=-1, keepdim=True) + 1e-12)
    valid_slot = opp_alive & (tgt_norm.squeeze(-1) > 1e-3)
    tgt_unit = tgt_hand_sem / tgt_norm
    cos_loss = (1.0 - (pred_hand_sem.float() * tgt_unit).sum(dim=-1)).clamp(0.0, 2.0)
    w = valid_slot.float()
    per_sample = (cos_loss * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)
    has_any = valid_slot.any(dim=-1)
    return per_sample, has_any


def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute approximate orthogonal polar factor U V^T via 5-step quintic Newton-Schulz iteration.

    Supports both 2D `[M, N]` and batched 3D `[E, M, N]` hidden weight matrices (e.g. stacked MoE experts).
    Always executes in FP32 with an eps Frobenius-norm guard for stability under AMP BF16/FP16.
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"Newton-Schulz expects 2D or 3D tensor, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    X = X / norm
    for _ in range(max(1, int(steps))):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X


class Muon(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer (Newton-Schulz orthogonalized Nesterov momentum for 2D/3D hidden weights).

    Param groups with `use_muon=True` receive Muon updates (5-step Newton-Schulz orthogonalization + Nesterov
    momentum + decoupled weight decay). Param groups with `use_muon=False` receive standard AdamW updates.
    When `use_muon` is omitted on a group, 2D/3D matrices with `min(M, N) >= 2` use Muon and all other
    parameters fall back to AdamW automatically.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 2e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        ns_eps: float = 1e-7,
        adamw_lr: float | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            ns_eps=float(ns_eps),
            adamw_lr=float(adamw_lr) if adamw_lr is not None else None,
            use_muon=None,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group_lr = float(group["lr"])
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            beta1, beta2 = group["betas"]
            adam_eps = float(group["eps"])
            ns_eps = float(group["ns_eps"])
            group_use_muon = group.get("use_muon")
            fallback_adam_lr = group.get("adamw_lr")

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")

                if group_use_muon is None:
                    use_muon = p.ndim in (2, 3) and min(p.shape[-2], p.shape[-1]) >= 2
                else:
                    use_muon = bool(group_use_muon) and (p.ndim in (2, 3))

                state = self.state[p]
                g_f = grad.float()

                if use_muon:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(g_f)
                        state["momentum_buffer"] = buf
                    buf.mul_(momentum).add_(g_f)
                    u_in = g_f.add(buf, alpha=momentum) if nesterov else buf
                    u = _zeropower_via_newtonschulz5(u_in, steps=ns_steps, eps=ns_eps)
                    scale = max(1.0, float(u.size(-2)) / float(max(1, u.size(-1)))) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - group_lr * wd)
                    p.add_(u.to(dtype=p.dtype), alpha=-group_lr * scale)
                else:
                    eff_lr = float(fallback_adam_lr) if (group_use_muon is None and fallback_adam_lr is not None) else group_lr
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g_f)
                        state["exp_avg_sq"] = torch.zeros_like(g_f)
                    state["step"] += 1
                    step_i = int(state["step"])
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_i
                    bc2 = 1.0 - beta2**step_i
                    if wd != 0.0:
                        p.mul_(1.0 - eff_lr * wd)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(adam_eps)
                    step_size = eff_lr / bc1
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


def _compute_hl_gauss_targets(
    targets: torch.Tensor,
    bin_centers: torch.Tensor,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Compute HL-Gauss categorical target distributions via `model.hl_gauss_targets` (with exact erf fallback)."""
    from . import model as _model_mod

    fn = getattr(_model_mod, "hl_gauss_targets", None)
    if callable(fn):
        return fn(targets, bin_centers, sigma_ratio=sigma_ratio)
    centers = bin_centers.to(device=targets.device, dtype=torch.float32)
    n_bins = int(centers.numel())
    if n_bins <= 1:
        return torch.ones((*targets.shape, 1), dtype=torch.float32, device=targets.device)
    v_min = float(centers[0].item())
    v_max = float(centers[-1].item())
    bin_width = (v_max - v_min) / float(n_bins - 1)
    sigma = max(1e-4, float(sigma_ratio) * bin_width)
    edges = torch.linspace(
        v_min - 0.5 * bin_width,
        v_max + 0.5 * bin_width,
        n_bins + 1,
        device=targets.device,
        dtype=torch.float32,
    )
    t_clamped = targets.float().clamp(v_min, v_max).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - t_clamped) / (sigma * math.sqrt(2.0))))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-12)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def compute_policy_kl(
    cur_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    action_mask: torch.Tensor,
    mode: str = "forward",
) -> torch.Tensor:
    """Compute per-sample KL divergence between current policy pi_theta and frozen reference pi_ref.

    - mode == "forward": D_KL(pi_ref || pi_theta) = sum_a pi_ref(a) * (log pi_ref(a) - log pi_theta(a))
      Mass-covering (V10 Prior-Directed Exploration, arXiv:2608.27757): preserves multi-step tactical
      alternatives in the prior while anchoring stability.
    - mode == "reverse": D_KL(pi_theta || pi_ref) = sum_a pi_theta(a) * (log pi_theta(a) - log pi_ref(a))
      Mode-seeking (legacy V9 default).
    - mode == "symmetric": 0.5 * D_KL(pi_ref || pi_theta) + 0.5 * D_KL(pi_theta || pi_ref)
      Balanced Magnetic Mirror Descent regularizer (V12).
    """
    m = action_mask.bool()
    cur_lp_f = cur_log_probs.float()
    ref_lp_f = ref_log_probs.detach().float()
    safe_cur_lp = torch.where(m, cur_lp_f, torch.zeros_like(cur_lp_f))
    if mode == "forward":
        p_ref = torch.where(m, ref_lp_f.exp(), torch.zeros_like(ref_lp_f))
        p_ref = p_ref / p_ref.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        safe_ref_lp = torch.where(m, torch.log(p_ref.clamp_min(1e-12)), torch.zeros_like(p_ref))
        return (p_ref * (safe_ref_lp - safe_cur_lp)).sum(dim=-1).clamp_min(0.0)
    if mode == "reverse":
        p_cur = torch.where(m, cur_lp_f.exp(), torch.zeros_like(cur_lp_f))
        p_cur = p_cur / p_cur.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        safe_ref_lp = torch.where(m, ref_lp_f.clamp_min(-30.0), torch.zeros_like(ref_lp_f))
        return (p_cur * (safe_cur_lp - safe_ref_lp)).sum(dim=-1).clamp_min(0.0)
    if mode == "symmetric":
        p_ref = torch.where(m, ref_lp_f.exp(), torch.zeros_like(ref_lp_f))
        p_ref = p_ref / p_ref.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        safe_ref_lp_fwd = torch.where(m, torch.log(p_ref.clamp_min(1e-12)), torch.zeros_like(p_ref))
        kl_fwd = (p_ref * (safe_ref_lp_fwd - safe_cur_lp)).sum(dim=-1).clamp_min(0.0)
        p_cur = torch.where(m, cur_lp_f.exp(), torch.zeros_like(cur_lp_f))
        p_cur = p_cur / p_cur.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        safe_ref_lp_rev = torch.where(m, ref_lp_f.clamp_min(-30.0), torch.zeros_like(ref_lp_f))
        kl_rev = (p_cur * (safe_cur_lp - safe_ref_lp_rev)).sum(dim=-1).clamp_min(0.0)
        return 0.5 * (kl_fwd + kl_rev)
    raise ValueError(f"Unsupported ref_kl_mode={mode!r}; expected 'forward', 'reverse', or 'symmetric'.")


@torch.no_grad()
def refresh_ema_td_targets(
    model: AnyAlphaZeroNet,
    ema_shadow: dict[str, torch.Tensor],
    dataset: AlphaZeroReplayDataset,
    orig_td_next_v: list[float],
    blend: float,
    batch_size: int,
    dev: torch.device,
    amp_dtype: torch.dtype | None = None,
    td_n_steps: int = 4,
    td_n_turns: int = 0,
    dataloader_workers: int = 0,
) -> int:
    """Blend replay TD value targets with Polyak EMA target-network predictions (V10 Upgrade 3)."""
    n_samples = len(dataset)
    b = max(0.0, min(1.0, float(blend)))
    if n_samples < 2 or b <= 0.0:
        return 0
    is_v5 = isinstance(model, AlphaZeroV5TransformerNet)
    is_v4 = isinstance(model, AlphaZeroV4Net)
    is_v3 = isinstance(model, AlphaZeroV3Net)
    was_training = model.training
    live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(
        {k: ema_shadow[k].to(device=live_sd[k].device, dtype=live_sd[k].dtype) for k in live_sd}
    )
    model.eval()
    dl_kw = _resolve_dataloader_kwargs(dev, n_samples, dataloader_workers, persistent=False)
    nb = bool(dl_kw["pin_memory"])
    loader = DataLoader(
        dataset,
        batch_size=min(max(64, batch_size), n_samples),
        shuffle=False,
        collate_fn=collate_replay_batch,
        **dl_kw,
    )
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else nullcontext()
    )
    v_ema_all = torch.zeros(n_samples, dtype=torch.float32)
    offset = 0
    try:
        for batch in loader:
            state = batch["state"].to(dev, non_blocking=nb)
            bs = state.size(0)
            opponents = batch["opponents"].to(dev, non_blocking=nb)
            seat_alive = batch["seat_alive"].to(dev, non_blocking=nb)
            entities = batch["entities"].to(dev, non_blocking=nb)
            entity_mask = batch["entity_mask"].to(dev, non_blocking=nb)
            raw_sd = batch.get("self_deck")
            self_deck = raw_sd.to(dev, non_blocking=nb) if raw_sd is not None else None
            actions = batch["actions"].to(dev, non_blocking=nb)
            offsets = batch["offsets"].to(dev, non_blocking=nb)
            target_seats = batch["target_seats"].to(dev, non_blocking=nb)
            target_entities = batch["target_entities"].to(dev, non_blocking=nb)
            group_ids = batch["group_ids"].to(dev, non_blocking=nb)
            mask = batch["action_mask"].to(dev, non_blocking=nb)
            with amp_ctx:
                if is_v5:
                    s_v5, o_v5, e_v5, em_v5, a_v5, sd_v5 = _align_v5_inputs(
                        model, state, opponents, entities, entity_mask, actions, self_deck
                    )
                    hist_kw = _align_history(model, batch, bs, dev, s_v5.dtype, non_blocking=nb)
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
                        self_deck=sd_v5,
                        **hist_kw,
                    )
                    v_ema = out["values"].float().cpu()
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
                    v_ema = out["values"].float().cpu()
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
                    v_ema = out["values"].float().cpu()
                else:
                    _, v_out = model(state, actions, offsets, action_mask=mask)
                    v_ema = v_out.float().cpu()
            v_ema_all[offset : offset + bs] = v_ema.clamp(-1.0, 1.0)
            offset += bs
    finally:
        model.load_state_dict(live_sd)
        model.train(was_training)

    groups: dict[str, list[int]] = {}
    for idx, s in enumerate(dataset.samples):
        if s.is_teacher or s.is_vine_mc or not s.seat_key or not s.has_td_next:
            continue
        groups.setdefault(s.seat_key, []).append(idx)

    updated = 0
    td_n = max(1, int(td_n_steps))
    td_turns = max(0, int(td_n_turns))
    for idxs in groups.values():
        idxs.sort(key=lambda ix: dataset.samples[ix].seat_step_idx)
        n_g = len(idxs)
        cycle_stride = max(2, int(dataset.samples[idxs[0]].num_players))
        ptr_td = 0
        for pos, idx in enumerate(idxs):
            s = dataset.samples[idx]
            if td_turns > 0:
                target_t = s.turn + td_turns * cycle_stride
                if ptr_td < pos + 1:
                    ptr_td = pos + 1
                while ptr_td < n_g and dataset.samples[idxs[ptr_td]].turn < target_t:
                    ptr_td += 1
                nxt_pos = ptr_td
            else:
                nxt_pos = pos + td_n
            v_next_ema = float(v_ema_all[idxs[nxt_pos]].item()) if nxt_pos < n_g else float(s.outcome_z)
            base_v = orig_td_next_v[idx]
            s.td_next_v = float(max(-1.0, min(1.0, (1.0 - b) * base_v + b * v_next_ema)))
            updated += 1
    return updated


@torch.no_grad()
def refresh_oracle_td_advantages(
    model: AlphaZeroV5TransformerNet,
    dataset: AlphaZeroReplayDataset,
    batch_size: int,
    dev: torch.device,
    amp_dtype: torch.dtype | None = None,
    turn_aligned_awr: bool = False,
    dataloader_workers: int = 0,
) -> int:
    """Compute Suphx privileged TD advantage A_t^oracle = V_oracle(s_next) - V_oracle(s_t) on train_ds.

    Zero RAM overhead (stores scalar advantage per sample) and zero train/val leakage (called on train_ds only).
    Supports both V8 1-step click advantages and V9 turn-aligned full-cycle advantages (`turn_aligned_awr=True`).
    """
    n_samples = len(dataset)
    if n_samples < 2:
        return 0
    was_training = model.training
    model.eval()
    dl_kw = _resolve_dataloader_kwargs(dev, n_samples, dataloader_workers, persistent=False)
    nb = bool(dl_kw["pin_memory"])
    loader = DataLoader(
        dataset,
        batch_size=min(max(32, batch_size), n_samples),
        shuffle=False,
        collate_fn=collate_replay_batch,
        **dl_kw,
    )
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else nullcontext()
    )
    v_oracle_all = torch.zeros(n_samples, dtype=torch.float32)
    has_oracle_all = torch.zeros(n_samples, dtype=torch.bool)
    offset = 0
    for batch in loader:
        state = batch["state"].to(dev, non_blocking=nb)
        bs = state.size(0)
        opponents = batch["opponents"].to(dev, non_blocking=nb)
        seat_alive = batch["seat_alive"].to(dev, non_blocking=nb)
        entities = batch["entities"].to(dev, non_blocking=nb)
        entity_mask = batch["entity_mask"].to(dev, non_blocking=nb)
        actions = batch["actions"].to(dev, non_blocking=nb)
        raw_sd = batch.get("self_deck")
        self_deck = raw_sd.to(dev, non_blocking=nb) if raw_sd is not None else None
        oracle_in, has_oracle = _select_oracle_input(model, batch, dev, non_blocking=nb)
        if oracle_in is None or has_oracle is None:
            offset += bs
            continue
        oc_hand_tok, oc_hand_mask = _select_oracle_hand_tokens(model, batch, dev, non_blocking=nb)
        oc_tok_kw = (
            {"opp_hand_tokens": oc_hand_tok, "opp_hand_mask": oc_hand_mask}
            if (oc_hand_tok is not None and oc_hand_mask is not None)
            else {}
        )
        with amp_ctx:
            s_v5, o_v5, e_v5, em_v5, _, sd_v5 = _align_v5_inputs(
                model, state, opponents, entities, entity_mask, actions, self_deck
            )
            hist_kw = _align_history(model, batch, bs, dev, s_v5.dtype, non_blocking=nb)
            enc = model.encode_v5(s_v5, o_v5, seat_alive, e_v5, em_v5, self_deck=sd_v5, **hist_kw)
            oc = model.oracle_critic_forward(enc["seats"], seat_alive, oracle_in, **oc_tok_kw)
            v_oc = oc["oracle_values"].float().cpu()
        v_oracle_all[offset : offset + bs] = v_oc
        has_oracle_all[offset : offset + bs] = has_oracle.cpu()
        offset += bs

    # Group non-teacher samples by seat_key in chronological decision order
    groups: dict[str, list[int]] = {}
    for idx, s in enumerate(dataset.samples):
        if s.is_teacher or s.is_vine_mc or not s.seat_key:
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
        cycle_stride = max(2, int(dataset.samples[idxs[0]].num_players))
        ptr_next = 0
        for pos, idx in enumerate(idxs):
            s = dataset.samples[idx]
            if not bool(has_oracle_all[idx].item()):
                s.has_oracle_adv = False
                continue
            v_cur = float(v_oracle_all[idx].item())
            if turn_aligned_awr:
                target_t = s.turn + cycle_stride
                if ptr_next < pos + 1:
                    ptr_next = pos + 1
                while ptr_next < n_g and dataset.samples[idxs[ptr_next]].turn < target_t:
                    ptr_next += 1
                nxt_pos = ptr_next
            else:
                nxt_pos = pos + 1
            if nxt_pos < n_g and bool(has_oracle_all[idxs[nxt_pos]].item()):
                v_next = float(v_oracle_all[idxs[nxt_pos]].item())
            elif nxt_pos >= n_g:
                v_next = float(s.outcome_z)
            else:
                v_next = float(dataset.samples[idxs[nxt_pos]].nn_v_old)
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
    dataloader_workers: int = 0,
) -> dict[str, Any]:
    """Evaluate honest unsmoothed generalization metrics on held-out game_keys (V1-V11 + Oracle Auto-Gain Gate)."""
    is_v5 = isinstance(model, AlphaZeroV5TransformerNet)
    is_v4 = isinstance(model, AlphaZeroV4Net)
    is_v3 = isinstance(model, AlphaZeroV3Net)
    was_training = model.training
    model.eval()

    dl_kw = _resolve_dataloader_kwargs(dev, len(val_ds), dataloader_workers, persistent=False)
    nb = bool(dl_kw["pin_memory"])
    loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, len(val_ds)),
        shuffle=False,
        collate_fn=collate_replay_batch,
        **dl_kw,
    )
    # Equal per-game weighting for value/oracle metrics so a single 1,000+ step stalled fast game
    # cannot outweigh 15+ normal games and hijack val_value_loss / val_seat_win_acc / val_gate!
    game_counts: dict[str, int] = {}
    for s in val_ds.samples:
        if s.is_vine_mc:
            continue
        gk = s.game_key or ""
        game_counts[gk] = game_counts.get(gk, 0) + 1
    sample_game_w = torch.tensor(
        [0.0 if s.is_vine_mc else (1.0 / max(1, game_counts.get(s.game_key or "", 1))) for s in val_ds.samples],
        dtype=torch.float32,
        device=dev,
    )
    sample_cursor = 0
    val_loss_sum = 0.0
    val_w_sum = 0.0
    val_n = 0
    seat_hits = 0.0
    seat_w_sum = 0.0
    win_v_sum = 0.0
    win_v_w = 0.0
    loss_v_sum = 0.0
    loss_v_w = 0.0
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
    opp_deck_loss_sum = 0.0
    opp_deck_n = 0
    opp_hand_sem_loss_sum = 0.0
    opp_hand_sem_n = 0
    mull_t3_loss_sum = 0.0
    mull_t3_hits = 0
    mull_t3_n = 0
    oracle_loss_sum = 0.0
    oracle_hits = 0.0
    oracle_w_sum = 0.0
    hl_gauss_loss_sum = 0.0
    hl_gauss_w_sum = 0.0
    brier_sum = 0.0
    brier_w_sum = 0.0
    val_std_sum = 0.0
    val_std_cnt = 0

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else nullcontext()
    )

    for batch in loader:
        state = batch["state"].to(dev, non_blocking=nb)
        opponents = batch["opponents"].to(dev, non_blocking=nb)
        seat_alive = batch["seat_alive"].to(dev, non_blocking=nb)
        entities = batch["entities"].to(dev, non_blocking=nb)
        entity_mask = batch["entity_mask"].to(dev, non_blocking=nb)
        raw_sd = batch.get("self_deck")
        self_deck = raw_sd.to(dev, non_blocking=nb) if raw_sd is not None else None
        actions = batch["actions"].to(dev, non_blocking=nb)
        offsets = batch["offsets"].to(dev, non_blocking=nb)
        target_seats = batch["target_seats"].to(dev, non_blocking=nb)
        target_entities = batch["target_entities"].to(dev, non_blocking=nb)
        group_ids = batch["group_ids"].to(dev, non_blocking=nb)
        mask = batch["action_mask"].to(dev, non_blocking=nb)
        mcts_pi = batch["mcts_pi"].to(dev, non_blocking=nb)
        chosen = batch["chosen"].to(dev, non_blocking=nb)
        pol_trainable = batch["policy_trainable"].to(dev, non_blocking=nb)
        raw_is_vine = batch.get("is_vine_mc")
        is_vine_mc = (
            raw_is_vine.to(dev, non_blocking=nb)
            if raw_is_vine is not None
            else torch.zeros(state.size(0), dtype=torch.bool, device=dev)
        )
        non_vine = ~is_vine_mc
        searched = batch["searched"].to(dev, non_blocking=nb) & pol_trainable & non_vine
        teacher = batch["is_teacher"].to(dev, non_blocking=nb) & (~searched) & pol_trainable & non_vine
        outcome_z = batch["outcome_z"].to(dev, non_blocking=nb)
        winner_seat_rel = batch["winner_seat_rel"].to(dev, non_blocking=nb)
        state_delta = batch["state_delta"].to(dev, non_blocking=nb)
        has_state_delta = batch["has_state_delta"].to(dev, non_blocking=nb) & non_vine
        bs = state.size(0)
        gw = sample_game_w[sample_cursor : sample_cursor + bs]
        sample_cursor += bs
        raw_opp_belief = batch.get("opp_belief")
        raw_opp_belief_mask = batch.get("opp_belief_mask")
        raw_has_opp_belief = batch.get("has_opp_belief")
        model_b_dim = model.belief_dim if is_v5 else 3
        opp_belief = (
            raw_opp_belief.to(dev, non_blocking=nb)
            if raw_opp_belief is not None
            else torch.zeros((bs, 3, model_b_dim), dtype=torch.float32, device=dev)
        )
        has_opp_belief = (
            raw_has_opp_belief.to(dev, non_blocking=nb) & non_vine
            if raw_has_opp_belief is not None
            else torch.zeros(bs, dtype=torch.bool, device=dev)
        )
        raw_odt = batch.get("opp_deck_target")
        raw_has_odt = batch.get("has_opp_deck_target")
        raw_ohs = batch.get("opp_hand_sem_target")
        raw_has_ohs = batch.get("has_opp_hand_sem_target")
        raw_mull_t3 = batch.get("mulligan_t3_ok")

        with amp_ctx:
            if is_v5:
                s_v5, o_v5, e_v5, em_v5, a_v5, sd_v5 = _align_v5_inputs(
                    model, state, opponents, entities, entity_mask, actions, self_deck
                )
                hist_kw = _align_history(model, batch, bs, dev, s_v5.dtype, non_blocking=nb)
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
                    self_deck=sd_v5,
                    **hist_kw,
                )
                log_probs = out["log_probs"].float()
                values = out["values"].float()
                seat_win_logits = out["seat_win_logits"].float()
                seat_win_probs = out["seat_win_probs"].float()
                val_bins_logits = out["val_bins_logits"].float() if "val_bins_logits" in out else None
                val_std_v = out.get("val_std")
                if val_std_v is not None:
                    vs_vf = val_std_v.float()
                    if vs_vf.ndim == 2 and vs_vf.size(1) == seat_alive.size(1):
                        alive_vm = seat_alive > 0.5
                        if alive_vm.any():
                            val_std_sum += float(vs_vf[alive_vm].sum().item())
                            val_std_cnt += int(alive_vm.sum().item())
                    elif vs_vf.numel() > 0:
                        val_std_sum += float(vs_vf.sum().item())
                        val_std_cnt += int(vs_vf.numel())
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
                if (
                    raw_odt is not None
                    and raw_has_odt is not None
                    and "opp_deck_struct_logits" in out
                    and "opp_deck_sem" in out
                ):
                    has_odt = raw_has_odt.to(dev) & non_vine
                    if has_odt.any():
                        odt_sub = {
                            "opp_deck_struct_logits": out["opp_deck_struct_logits"][has_odt],
                            "opp_deck_sem": out["opp_deck_sem"][has_odt],
                        }
                        per_od = _compute_opp_deck_loss_per_sample(
                            odt_sub, raw_odt.to(dev)[has_odt], seat_alive[has_odt]
                        )
                        opp_deck_loss_sum += float(per_od.sum().item())
                        opp_deck_n += int(has_odt.sum().item())
                if raw_ohs is not None and raw_has_ohs is not None and "opp_hand_sem" in out:
                    has_ohs = raw_has_ohs.to(dev) & non_vine
                    if has_ohs.any():
                        per_ohs, valid_ohs = _compute_opp_hand_sem_loss_per_sample(
                            out["opp_hand_sem"][has_ohs], raw_ohs.to(dev)[has_ohs], seat_alive[has_ohs]
                        )
                        if valid_ohs.any():
                            opp_hand_sem_loss_sum += float(per_ohs[valid_ohs].sum().item())
                            opp_hand_sem_n += int(valid_ohs.sum().item())
                if raw_mull_t3 is not None and "mulligan_t3_logit" in out:
                    mull_t3 = raw_mull_t3.to(dev)
                    has_mt3 = (mull_t3 >= 0.0) & non_vine
                    if has_mt3.any():
                        mt3_logits = out["mulligan_t3_logit"][has_mt3].float()
                        mt3_tgt = mull_t3[has_mt3].clamp(0.0, 1.0)
                        mull_t3_loss_sum += float(
                            F.binary_cross_entropy_with_logits(mt3_logits, mt3_tgt, reduction="sum").item()
                        )
                        mull_t3_hits += int(((mt3_logits > 0.0) == (mt3_tgt >= 0.5)).sum().item())
                        mull_t3_n += int(has_mt3.sum().item())
                # Honest held-out Oracle Critic evaluation (for V9 Auto-Gain Gate; V13 adds token-level hand cross-attn)
                has_wseat_val = non_vine & (winner_seat_rel >= 0) & (winner_seat_rel < 4)
                oc_in, has_oc = _select_oracle_input(model, batch, dev, non_blocking=nb)
                if oc_in is not None and has_oc is not None:
                    oc_mask = has_wseat_val & has_oc
                    if oc_mask.any():
                        oc_hand_tok, oc_hand_mask = _select_oracle_hand_tokens(model, batch, dev, non_blocking=nb)
                        oc_tok_kw = (
                            {
                                "opp_hand_tokens": oc_hand_tok[oc_mask],
                                "opp_hand_mask": oc_hand_mask[oc_mask],
                            }
                            if (oc_hand_tok is not None and oc_hand_mask is not None)
                            else {}
                        )
                        oc_out = model.oracle_critic_forward(
                            out["seats"][oc_mask], seat_alive[oc_mask], oc_in[oc_mask], **oc_tok_kw
                        )
                        oc_logits = oc_out["oracle_seat_logits"].float()
                        oc_ce = F.cross_entropy(oc_logits, winner_seat_rel[oc_mask], reduction="none")
                        gw_oc = gw[oc_mask]
                        oracle_loss_sum += float((oc_ce * gw_oc).sum().item())
                        oracle_hits += float(((oc_logits.argmax(dim=-1) == winner_seat_rel[oc_mask]).float() * gw_oc).sum().item())
                        oracle_w_sum += float(gw_oc.sum().item())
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
                val_bins_logits = None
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
                val_bins_logits = None
            else:
                logits, values = model(state, actions, offsets, action_mask=mask)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                values = values.float()
                seat_win_logits = None
                seat_win_probs = None
                val_bins_logits = None

        if non_vine.any():
            if seat_win_logits is not None and seat_win_probs is not None:
                has_wseat = non_vine & (winner_seat_rel >= 0) & (winner_seat_rel < 4)
                no_wseat = non_vine & (~has_wseat)
                if has_wseat.any():
                    ce_v = F.cross_entropy(seat_win_logits[has_wseat], winner_seat_rel[has_wseat], reduction="none")
                    gw_s = gw[has_wseat]
                    val_loss_sum += float((ce_v * gw_s).sum().item())
                    pred_w = seat_win_logits[has_wseat].argmax(dim=-1)
                    seat_hits += float(((pred_w == winner_seat_rel[has_wseat]).float() * gw_s).sum().item())
                    seat_w_sum += float(gw_s.sum().item())
                if no_wseat.any():
                    win_01 = (outcome_z[no_wseat] > 0).float()
                    p_self = seat_win_probs[no_wseat, 0].clamp(1e-6, 1.0 - 1e-6)
                    bce_v = F.binary_cross_entropy(p_self, win_01, reduction="none")
                    val_loss_sum += float((bce_v * gw[no_wseat]).sum().item())
            else:
                mse_v = F.mse_loss(values[non_vine], outcome_z[non_vine], reduction="none")
                val_loss_sum += float((mse_v * gw[non_vine]).sum().item())

            val_w_sum += float(gw[non_vine].sum().item())
            val_n += int(non_vine.sum().item())
            # Honest held-out Brier score on calibrated scalar value expectation
            p_pred_val = (0.5 * (values[non_vine] + 1.0)).clamp(0.0, 1.0)
            y_01_val = (outcome_z[non_vine] > 0).float()
            brier_v = (p_pred_val - y_01_val).pow(2)
            brier_sum += float((brier_v * gw[non_vine]).sum().item())
            brier_w_sum += float(gw[non_vine].sum().item())
            # Honest held-out HL-Gauss categorical cross-entropy when value_bins > 0
            if (
                val_bins_logits is not None
                and int(getattr(model, "value_bins", 0) or 0) > 0
                and hasattr(model, "val_bin_centers")
            ):
                bin_centers_v = model.val_bin_centers.to(device=dev, dtype=torch.float32)
                sig_r_v = float(getattr(model, "hl_gauss_sigma_ratio", 0.75))
                has_wseat_hl = non_vine & (winner_seat_rel >= 0) & (winner_seat_rel < 4)
                no_wseat_hl = non_vine & (~has_wseat_hl)
                if has_wseat_hl.any():
                    n_hw_v = int(has_wseat_hl.sum().item())
                    y_seats_v = torch.full((n_hw_v, 4), -1.0, dtype=torch.float32, device=dev)
                    y_seats_v.scatter_(1, winner_seat_rel[has_wseat_hl].unsqueeze(1), 1.0)
                    tgt_hl_v = _compute_hl_gauss_targets(y_seats_v, bin_centers_v, sigma_ratio=sig_r_v)
                    lp_hl_v = F.log_softmax(val_bins_logits[has_wseat_hl], dim=-1)
                    ce_seat_v = -(tgt_hl_v * lp_hl_v).sum(dim=-1)
                    alive_hw_v = (seat_alive[has_wseat_hl] > 0.5).float()
                    per_hl_v = (ce_seat_v * alive_hw_v).sum(dim=-1) / alive_hw_v.sum(dim=-1).clamp_min(1.0)
                    hl_gauss_loss_sum += float((per_hl_v * gw[has_wseat_hl]).sum().item())
                    hl_gauss_w_sum += float(gw[has_wseat_hl].sum().item())
                if no_wseat_hl.any():
                    tgt_hl0_v = _compute_hl_gauss_targets(
                        outcome_z[no_wseat_hl].clamp(-1.0, 1.0), bin_centers_v, sigma_ratio=sig_r_v
                    )
                    lp_hl0_v = F.log_softmax(val_bins_logits[no_wseat_hl, 0, :], dim=-1)
                    per_hl0_v = -(tgt_hl0_v * lp_hl0_v).sum(dim=-1)
                    hl_gauss_loss_sum += float((per_hl0_v * gw[no_wseat_hl]).sum().item())
                    hl_gauss_w_sum += float(gw[no_wseat_hl].sum().item())
            w_mask = non_vine & (outcome_z > 0)
            l_mask = non_vine & (outcome_z < 0)
            if w_mask.any():
                win_v_sum += float((values[w_mask] * gw[w_mask]).sum().item())
                win_v_w += float(gw[w_mask].sum().item())
            if l_mask.any():
                loss_v_sum += float((values[l_mask] * gw[l_mask]).sum().item())
                loss_v_w += float(gw[l_mask].sum().item())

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

    val_v_win = (win_v_sum / win_v_w) if win_v_w > 0.0 else 0.0
    val_v_loss = (loss_v_sum / loss_v_w) if loss_v_w > 0.0 else 0.0
    val_v_gap = (val_v_win - val_v_loss) if (win_v_w > 0.0 and loss_v_w > 0.0) else 0.0
    val_games = len({s.game_key for s in val_ds.samples if s.game_key})
    return {
        "val_games": val_games,
        "val_samples": val_n,
        "val_value_loss": round(val_loss_sum / max(1e-6, val_w_sum), 5),
        "val_hl_gauss_loss": round(hl_gauss_loss_sum / hl_gauss_w_sum, 5) if hl_gauss_w_sum > 0.0 else 0.0,
        "val_brier": round(brier_sum / brier_w_sum, 5) if brier_w_sum > 0.0 else 0.0,
        "val_val_std_mean": round(val_std_sum / val_std_cnt, 4) if val_std_cnt > 0 else 0.0,
        "val_seat_win_acc": round(seat_hits / seat_w_sum, 4) if seat_w_sum > 0.0 else 0.0,
        "val_oracle_loss": round(oracle_loss_sum / oracle_w_sum, 5) if oracle_w_sum > 0.0 else 0.0,
        "val_oracle_seat_acc": round(oracle_hits / oracle_w_sum, 4) if oracle_w_sum > 0.0 else 0.0,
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
        "val_opp_deck_loss": round(opp_deck_loss_sum / opp_deck_n, 5) if opp_deck_n > 0 else 0.0,
        "val_opp_hand_sem_loss": round(opp_hand_sem_loss_sum / opp_hand_sem_n, 5) if opp_hand_sem_n > 0 else 0.0,
        "val_mulligan_t3_loss": round(mull_t3_loss_sum / mull_t3_n, 5) if mull_t3_n > 0 else 0.0,
        "val_mulligan_t3_acc": round(mull_t3_hits / mull_t3_n, 4) if mull_t3_n > 0 else 0.0,
    }


def _is_value_param_name(name: str) -> bool:
    return name.startswith(
        (
            "win_fc",
            "val_fc",
            "val_bins_fc",
            "val_bins",
            "rank_fc",
            "turns_fc",
            "belief_fc",
            "oracle_fc",
            "oracle_hand_",
            "opp_deck_belief_fc",
            "opp_hand_sem_fc",
            "mulligan_t3_fc",
            "world_act_proj",
            "world_dyn_mlp",
            "world_",
        )
    )


def _is_muon_matrix_param(name: str, param: torch.Tensor) -> bool:
    """Return True iff `param` is a 2D/3D Transformer or MoE hidden weight matrix suitable for Muon NS5."""
    if param.ndim not in (2, 3):
        return False
    if min(param.shape[-2], param.shape[-1]) < 2:
        return False
    low = name.lower()
    if low.endswith((".bias", ".b1", ".b2")) or ".bias" in low:
        return False
    if "_ln." in low or "norm" in low or "emb" in low or "router" in low:
        return False
    if _is_value_param_name(name) or name.startswith(
        ("oracle_", "hand_sem_", "deck_belief_", "delta_fc", "pol_fc", "world_")
    ):
        return False
    return True


def build_optimizer(
    model: torch.nn.Module,
    train_cfg: dict[str, Any],
    *,
    lr: float,
    weight_decay: float,
    value_lr_scale: float,
    value_weight_decay: float,
    lr_scale: float = 1.0,
) -> tuple[torch.optim.Optimizer, str]:
    """Construct AdamW (V11 default) or hybrid Muon + AdamW optimizer (V12) with decoupled value/aux groups."""
    opt_name = str(train_cfg.get("optimizer", "adamw") or "adamw").strip().lower()
    if opt_name == "adamw":
        trunk_decay, trunk_no_decay, val_decay, val_no_decay = [], [], [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_vp = _is_value_param_name(pname) or pname.startswith("oracle_")
            if param.ndim >= 2:
                (val_decay if is_vp else trunk_decay).append(param)
            else:
                (val_no_decay if is_vp else trunk_no_decay).append(param)

        param_groups: list[dict[str, Any]] = []
        if trunk_decay:
            param_groups.append({"params": trunk_decay, "lr": lr, "weight_decay": weight_decay})
        if trunk_no_decay:
            param_groups.append({"params": trunk_no_decay, "lr": lr, "weight_decay": 0.0})
        if val_decay:
            param_groups.append({"params": val_decay, "lr": lr * value_lr_scale, "weight_decay": value_weight_decay})
        if val_no_decay:
            param_groups.append({"params": val_no_decay, "lr": lr * value_lr_scale, "weight_decay": 0.0})
        return torch.optim.AdamW(param_groups), "adamw"

    if opt_name == "muon":
        # Muon uses Newton-Schulz orthogonalized unit-spectral-norm steps; avoid linear batch-size
        # over-amplification by scaling at most gently with sqrt(lr_scale).
        muon_lr_scale = math.sqrt(max(1e-6, float(lr_scale)))
        raw_muon_lr = train_cfg.get("muon_lr")
        if raw_muon_lr is not None:
            muon_lr = float(raw_muon_lr) * muon_lr_scale
        else:
            base_lr = float(lr) / max(1e-6, float(lr_scale))
            muon_lr = max(base_lr * muon_lr_scale * 10.0, 2e-3)
        muon_momentum = float(train_cfg.get("muon_momentum", 0.95))
        muon_ns_steps = int(train_cfg.get("muon_ns_steps", 5))
        muon_wd = float(train_cfg.get("muon_weight_decay", weight_decay))
        muon_nesterov = bool(train_cfg.get("muon_nesterov", True))

        muon_params, trunk_decay, trunk_no_decay, val_decay, val_no_decay = [], [], [], [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if _is_muon_matrix_param(pname, param):
                muon_params.append(param)
                continue
            is_vp = _is_value_param_name(pname) or pname.startswith("oracle_")
            low = pname.lower()
            is_bias_like = (param.ndim < 2) or low.endswith((".bias", ".b1", ".b2")) or ".bias" in low
            if not is_bias_like:
                (val_decay if is_vp else trunk_decay).append(param)
            else:
                (val_no_decay if is_vp else trunk_no_decay).append(param)

        param_groups = []
        if muon_params:
            param_groups.append(
                {
                    "params": muon_params,
                    "use_muon": True,
                    "lr": muon_lr,
                    "weight_decay": muon_wd,
                    "momentum": muon_momentum,
                    "nesterov": muon_nesterov,
                    "ns_steps": muon_ns_steps,
                }
            )
        if trunk_decay:
            param_groups.append({"params": trunk_decay, "use_muon": False, "lr": lr, "weight_decay": weight_decay})
        if trunk_no_decay:
            param_groups.append({"params": trunk_no_decay, "use_muon": False, "lr": lr, "weight_decay": 0.0})
        if val_decay:
            param_groups.append(
                {
                    "params": val_decay,
                    "use_muon": False,
                    "lr": lr * value_lr_scale,
                    "weight_decay": value_weight_decay,
                }
            )
        if val_no_decay:
            param_groups.append({"params": val_no_decay, "use_muon": False, "lr": lr * value_lr_scale, "weight_decay": 0.0})
        return (
            Muon(
                param_groups,
                lr=muon_lr,
                momentum=muon_momentum,
                nesterov=muon_nesterov,
                ns_steps=muon_ns_steps,
                weight_decay=muon_wd,
            ),
            "muon",
        )

    raise ValueError(f"Unsupported optimizer={opt_name!r}; expected 'adamw' or 'muon'.")


def train_alphazero_step(
    model: AnyAlphaZeroNet,
    dataset: AlphaZeroReplayDataset,
    train_cfg: dict[str, Any],
    device: torch.device | str = "auto",
    seed: int = 20261203,
    nn_value_weight: float = 0.0,
    ref_model: AnyAlphaZeroNet | None = None,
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
    lr_scale = 1.0
    if bool(train_cfg.get("auto_scale_lr_with_batch_size", False)) and req_batch_size > 0 and batch_size != req_batch_size:
        lr_scale = float(batch_size) / float(req_batch_size)
        lr = lr * lr_scale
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

    # V8/V9 Suphx Privileged Oracle Critic Distillation + Privileged TD-Advantage AWR + Auto-Gain Gate
    oracle_critic_weight = max(0.0, float(train_cfg.get("oracle_critic_weight", 0.0)))
    oracle_distill_beta = max(0.0, min(0.8, float(train_cfg.get("oracle_distill_beta", 0.0))))
    oracle_td_awr_blend = max(0.0, min(1.0, float(train_cfg.get("oracle_td_awr_blend", 0.0))))
    oracle_min_gain = max(0.0, float(train_cfg.get("oracle_min_gain", 0.0)))
    turn_aligned_awr = bool(train_cfg.get("turn_aligned_awr", False))

    # V9 Dual-Layer Open-World Belief & Mulligan T3 Aux Weights (default 0.0 for 100% V1-V8 compat)
    w_opp_deck_belief = max(0.0, float(train_cfg.get("opp_deck_belief_weight", 0.0)))
    w_opp_hand_sem = max(0.0, float(train_cfg.get("opp_hand_sem_weight", 0.0)))
    w_mulligan_t3 = max(0.0, float(train_cfg.get("mulligan_t3_weight", 0.0)))
    awr_exclude_confounded = bool(train_cfg.get("awr_exclude_confounded_surfaces", False))
    anchor_sub_bc_w = max(0.0, float(train_cfg.get("anchor_subchoice_bc_weight", 0.0)))
    ref_kl_w = max(0.0, float(train_cfg.get("ref_kl_weight", 0.0)))
    ref_kl_mode = str(train_cfg.get("ref_kl_mode", "reverse")).strip().lower()
    if ref_kl_mode not in ("reverse", "forward", "symmetric"):
        raise ValueError(f"Unsupported ref_kl_mode={ref_kl_mode!r}; expected 'reverse', 'forward', or 'symmetric'.")
    ref_kl_apply_all = bool(train_cfg.get("ref_kl_apply_all", False))

    # V10 Searchless Truncated-IS / PPO-Clipped Policy Gradient & EMA TD Target knobs (off by default for V1-V9 compat)
    searchless_pg_w = max(0.0, float(train_cfg.get("searchless_pg_weight", 0.0)))
    searchless_ppo_clip = max(0.0, float(train_cfg.get("searchless_ppo_clip", 0.20)))
    searchless_ppo_clip_low = max(0.0, float(train_cfg.get("searchless_ppo_clip_low", searchless_ppo_clip)))
    searchless_ppo_clip_high = max(0.0, float(train_cfg.get("searchless_ppo_clip_high", searchless_ppo_clip)))
    use_ppo_clip = (searchless_ppo_clip_low > 0.0) or (searchless_ppo_clip_high > 0.0)
    searchless_is_min = max(0.01, float(train_cfg.get("searchless_is_min", 0.20)))
    searchless_is_max = max(searchless_is_min, float(train_cfg.get("searchless_is_max", 1.50)))
    searchless_adv_clip = max(0.1, float(train_cfg.get("searchless_adv_clip", 2.5)))
    searchless_td_blend = max(0.0, min(1.0, float(train_cfg.get("searchless_td_blend", 0.70))))
    searchless_exclude_confounded = bool(train_cfg.get("searchless_exclude_confounded", False))
    ema_target_td_blend = max(0.0, min(1.0, float(train_cfg.get("ema_target_td_blend", 0.0))))
    td_n_steps_cfg = int(train_cfg.get("td_n_steps", 4))
    td_n_turns_cfg = int(train_cfg.get("td_n_turns", 0))

    # V10.3 Pure-Algorithmic Emergence: Turn-Aligned GAE(lambda), Same-Seed GRPO Baseline, & Hybrid MCTS Policy Weight
    gae_lambda = max(0.0, min(1.0, float(train_cfg.get("gae_lambda", 0.0))))
    grpo_adv_w = max(0.0, min(1.0, float(train_cfg.get("grpo_adv_weight", 0.0))))
    mcts_policy_w = max(0.0, float(train_cfg.get("mcts_policy_weight", 1.0)))

    # V11 General-Purpose RL Upgrades: DAPO (Clip-Higher, Dynamic Sampling, Decision-Level Norm), MaxRL, VinePPO, MoE
    dapo_dynamic_sampling = bool(train_cfg.get("dapo_dynamic_sampling", False))
    dapo_decision_level_norm = bool(train_cfg.get("dapo_decision_level_norm", False))
    maxrl_enabled = bool(train_cfg.get("maxrl_enabled", False))
    maxrl_max_weight = max(1.0, float(train_cfg.get("maxrl_max_weight", 4.0)))
    vine_pg_weight = max(0.0, float(train_cfg.get("vine_pg_weight", 0.0)))
    moe_aux_loss_weight = max(0.0, float(train_cfg.get("moe_aux_loss_weight", 0.0)))

    # V12 Frontier Upgrades: HL-Gauss Categorical Critic & DeepSeek-V3 Aux-Loss-Free MoE Bias Controller
    model_value_bins = int(getattr(model, "value_bins", 0) or 0)
    hl_gauss_value_weight = max(
        0.0,
        float(train_cfg.get("hl_gauss_value_weight", 0.5 if model_value_bins > 0 else 0.0)),
    )
    hl_gauss_sigma_ratio = max(
        0.05,
        float(train_cfg.get("hl_gauss_sigma_ratio", getattr(model, "hl_gauss_sigma_ratio", 0.75))),
    )
    moe_aux_free_bias_lr = max(
        0.0,
        float(train_cfg.get("moe_aux_free_bias_lr", getattr(model, "moe_aux_free_bias_lr", 0.0))),
    )

    # V13 Frontier Upgrades: EfficientZero Latent Next-Turn World-Model Consistency Loss
    world_model_weight = max(0.0, float(train_cfg.get("world_model_weight", 0.0)))
    world_model_batch_frac = max(0.0, min(1.0, float(train_cfg.get("world_model_batch_frac", 0.25))))

    # V11.3 Fast GPU DataLoader & optional torch.compile knobs
    req_dl_workers = max(0, int(train_cfg.get("dataloader_workers", 0) or 0))
    use_torch_compile = bool(train_cfg.get("torch_compile", False))
    compiled_forward: Any = None
    torch_compiled = False
    if use_torch_compile and hasattr(torch, "compile"):
        try:
            if is_v5:
                compiled_forward = torch.compile(model.forward_v5, dynamic=True)
            elif is_v4:
                compiled_forward = torch.compile(model.forward_v4, dynamic=True)
            elif is_v3:
                compiled_forward = torch.compile(model.forward_v3, dynamic=True)
            else:
                compiled_forward = torch.compile(model, dynamic=True)
            torch_compiled = True
        except Exception as exc:
            print(f"[train] Warning: torch.compile(dynamic=True) failed (falling back to eager): {exc}", flush=True)

    active_ref_model: AnyAlphaZeroNet | None = None
    if ref_model is not None and ref_kl_w > 0.0:
        ref_model.to(dev)
        ref_model.eval()
        for rp in ref_model.parameters():
            rp.requires_grad_(False)
        active_ref_model = ref_model

    ds_stats = dataset.stats()
    tr_stats = train_ds.stats()
    total_samples = len(train_ds)
    total_vine_mc = sum(1 for s in train_ds.samples if s.is_vine_mc and s.policy_trainable)
    total_searched = sum(1 for s in train_ds.samples if s.searched and s.policy_trainable and not s.is_vine_mc)
    total_teacher = sum(1 for s in train_ds.samples if s.is_teacher and s.policy_trainable and not s.is_vine_mc)
    total_pol_trainable = int(tr_stats["policy_trainable"])
    total_online_pol = max(0, total_pol_trainable - total_teacher - total_vine_mc)
    total_unsearched_pol = max(0, total_pol_trainable - total_searched - total_teacher - total_vine_mc)
    total_anchor_sub = (
        sum(
            1
            for s in train_ds.samples
            if s.is_teacher and (not s.policy_trainable) and SURFACE_TO_ID.get(s.surface, 0) >= 3
        )
        if anchor_sub_bc_w > 0.0
        else 0
    )
    searched_frac = total_searched / max(1, total_samples)
    teacher_frac = total_teacher / max(1, total_samples)
    online_pol_frac = total_online_pol / max(1, total_samples)
    unsearched_pol_frac = total_unsearched_pol / max(1, total_samples)
    vine_frac = total_vine_mc / max(1, total_samples)
    anchor_sub_frac = total_anchor_sub / max(1, total_samples)

    # Pre-index non-vine samples by (game_key, seat) once for fast O(N) per-epoch sparse value subsampling
    seat_groups: list[list[int]] = []
    if max_val_steps > 0:
        by_seat: dict[str, list[int]] = {}
        for idx, s in enumerate(train_ds.samples):
            if s.is_vine_mc:
                continue
            key = s.seat_key or s.game_key or f"idx:{idx}"
            by_seat.setdefault(key, []).append(idx)
        seat_groups = list(by_seat.values())

    gen = torch.Generator()
    gen.manual_seed(seed)
    ep_rng = random.Random(seed ^ 0x517CC1B7)
    base_dl_kw = _resolve_dataloader_kwargs(
        dev,
        total_samples,
        req_dl_workers,
        persistent=(max_val_steps == 0 and epochs > 1),
    )
    nb = bool(base_dl_kw["pin_memory"])
    base_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, total_samples),
        shuffle=True,
        collate_fn=collate_replay_batch,
        generator=gen,
        **base_dl_kw,
    )

    # Decouple trunk/policy vs value/aux optimizer groups (AdamW or V12 hybrid Muon + AdamW)
    optimizer, opt_name = build_optimizer(
        model,
        train_cfg,
        lr=lr,
        weight_decay=weight_decay,
        value_lr_scale=value_lr_scale,
        value_weight_decay=value_weight_decay,
        lr_scale=lr_scale,
    )
    eff_muon_lr: float | None = None
    if opt_name == "muon":
        muon_group_lrs = [float(g["lr"]) for g in optimizer.param_groups if g.get("use_muon") is True]
        if muon_group_lrs:
            eff_muon_lr = muon_group_lrs[0]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.time()
    history: list[dict[str, Any]] = []
    best_val_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] | None = None
    bad_val_epochs = 0

    # V9 Oracle Auto-Gain Gate state (blocks Oracle distillation & TD-AWR unless held-out val gain >= oracle_min_gain)
    oracle_gate_open = oracle_min_gain <= 0.0
    oracle_val_gain = 0.0
    last_val_probe: dict[str, Any] | None = None

    # V6 Upgrade E: Polyak EMA shadow weights (floating-point params in FP32; non-float buffers copied directly)
    ema_shadow: dict[str, torch.Tensor] | None = None
    ema_steps = 0
    if ema_decay > 0.0:
        ema_shadow = {
            k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
            for k, v in model.state_dict().items()
        }
    orig_value_active: list[bool] = [bool(s.value_active) for s in train_ds.samples]
    orig_td_next_v: list[float] | None = (
        [float(s.td_next_v) for s in train_ds.samples]
        if (ema_shadow is not None and ema_target_td_blend > 0.0)
        else None
    )

    for epoch in range(1, epochs + 1):
        # V9 Oracle Auto-Gain Gate check on held-out val_ds (zero leakage!)
        if is_v5 and oracle_critic_weight > 0.0 and oracle_min_gain > 0.0:
            oracle_warm = bool(torch.count_nonzero(model.oracle_fc2.weight).item() > 0)
            if val_ds is not None and len(val_ds) > 0 and (epoch >= 2 or oracle_warm):
                probe = last_val_probe
                if probe is None:
                    probe = _evaluate_validation(
                        model,
                        val_ds,
                        batch_size=batch_size,
                        dev=dev,
                        amp_dtype=amp_dtype,
                        dataloader_workers=req_dl_workers,
                    )
                oc_acc = float(probe.get("val_oracle_seat_acc", 0.0))
                pub_acc = float(probe.get("val_seat_win_acc", 0.0))
                vg = int(probe.get("val_games", 0) or 0)
                oracle_val_gain = oc_acc - pub_acc
                oracle_gate_open = (vg >= 4) and (oc_acc > 0.0) and (oracle_val_gain >= oracle_min_gain)
            else:
                oracle_gate_open = False
                oracle_val_gain = 0.0
        else:
            oracle_gate_open = oracle_min_gain <= 0.0

        eff_oracle_distill_beta = oracle_distill_beta if oracle_gate_open else 0.0
        eff_oracle_td_awr_blend = oracle_td_awr_blend if oracle_gate_open else 0.0
        last_val_probe = None

        # V8/V9/V10 Pillar 5: Refresh live Suphx privileged TD advantages on train_ds ONLY when gate is open (zero val leakage!)
        has_any_without_gae = (gae_lambda <= 0.0) or any(
            (not s.is_teacher) and (not s.is_vine_mc) and s.policy_trainable and (not s.searched) and (not s.has_gae_adv)
            for s in train_ds.samples
        )
        need_oracle_td = (awr_w > 0.0 and eff_oracle_td_awr_blend > 0.0) or (
            oracle_gate_open and searchless_pg_w > 0.0 and searchless_td_blend > 0.0 and has_any_without_gae
        )
        if is_v5 and oracle_critic_weight > 0.0 and need_oracle_td:
            oracle_warm = bool(torch.count_nonzero(model.oracle_fc2.weight).item() > 0)
            if epoch >= 2 or epochs == 1 or oracle_warm:
                refresh_oracle_td_advantages(
                    model,
                    train_ds,
                    batch_size=batch_size,
                    dev=dev,
                    amp_dtype=amp_dtype,
                    turn_aligned_awr=turn_aligned_awr,
                    dataloader_workers=req_dl_workers,
                )

        # V10 Upgrade 3: Refresh EMA TD value targets on train_ds when enabled
        if ema_shadow is not None and orig_td_next_v is not None and ema_target_td_blend > 0.0:
            refresh_ema_td_targets(
                model=model,
                ema_shadow=ema_shadow,
                dataset=train_ds,
                orig_td_next_v=orig_td_next_v,
                blend=ema_target_td_blend,
                batch_size=batch_size,
                dev=dev,
                amp_dtype=amp_dtype,
                td_n_steps=td_n_steps_cfg,
                td_n_turns=td_n_turns_cfg,
                dataloader_workers=req_dl_workers,
            )

        # Per-epoch sparse value subsampling (breaks 80-step same-game correlation while preserving 100% of policy steps)
        if max_val_steps > 0:
            for s in train_ds.samples:
                s.value_active = False
            for idxs in seat_groups:
                picked = idxs if len(idxs) <= max_val_steps else ep_rng.sample(idxs, max_val_steps)
                for idx in picked:
                    train_ds.samples[idx].value_active = True
            active_samples = [
                s
                for s in train_ds.samples
                if s.value_active
                or s.policy_trainable
                or (
                    anchor_sub_bc_w > 0.0
                    and s.is_teacher
                    and (not s.policy_trainable)
                    and SURFACE_TO_ID.get(s.surface, 0) >= 3
                )
            ]
            if not active_samples:
                active_samples = train_ds.samples
            ep_total = len(active_samples)
            searched_frac = total_searched / max(1, ep_total)
            teacher_frac = total_teacher / max(1, ep_total)
            online_pol_frac = total_online_pol / max(1, ep_total)
            unsearched_pol_frac = total_unsearched_pol / max(1, ep_total)
            vine_frac = total_vine_mc / max(1, ep_total)
            anchor_sub_frac = total_anchor_sub / max(1, ep_total)
            ep_dl_kw = _resolve_dataloader_kwargs(dev, ep_total, req_dl_workers, persistent=False)
            loader = DataLoader(
                AlphaZeroReplayDataset(active_samples),
                batch_size=min(batch_size, ep_total),
                shuffle=True,
                collate_fn=collate_replay_batch,
                generator=gen,
                **ep_dl_kw,
            )
        else:
            for s in train_ds.samples:
                s.value_active = not s.is_vine_mc
            searched_frac = total_searched / max(1, total_samples)
            teacher_frac = total_teacher / max(1, total_samples)
            online_pol_frac = total_online_pol / max(1, total_samples)
            unsearched_pol_frac = total_unsearched_pol / max(1, total_samples)
            vine_frac = total_vine_mc / max(1, total_samples)
            anchor_sub_frac = total_anchor_sub / max(1, total_samples)
            loader = base_loader

        model.train()
        tot_loss = 0.0
        tot_pol_sum = 0.0
        tot_bc_sum = 0.0
        tot_anchor_sub_sum = 0.0
        tot_awr_sum = 0.0
        tot_ref_kl_sum = 0.0
        ref_kl_n = 0
        tot_searchless_pg_sum = 0.0
        tot_searchless_ratio_sum = 0.0
        tot_searchless_clip_sum = 0.0
        tot_searchless_adv_sum = 0.0
        searchless_pg_n = 0
        gae_n = 0
        grpo_n = 0
        grpo_nonzero_n = 0
        dapo_dropped_n = 0
        tot_maxrl_w_sum = 0.0
        maxrl_w_n = 0
        tot_vine_loss_sum = 0.0
        vine_n = 0
        vine_ce_n = 0
        tot_moe_aux_sum = 0.0
        moe_aux_n = 0
        tot_world_sum = 0.0
        world_n = 0
        tot_val_std_sum = 0.0
        val_std_n = 0
        moe_prob_sum: torch.Tensor | None = None
        moe_prob_cnt = 0
        moe_load_sum: torch.Tensor | None = None
        moe_load_cnt = 0
        tot_hl_gauss_sum = 0.0
        hl_gauss_n = 0
        tot_brier_sum = 0.0
        brier_n = 0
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
        tot_opp_deck_sum = 0.0
        opp_deck_n = 0
        tot_opp_hand_sem_sum = 0.0
        opp_hand_sem_n = 0
        tot_mull_t3_sum = 0.0
        mull_t3_hits = 0
        mull_t3_n = 0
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
        anchor_sub_n = 0
        anchor_sub_hits = 0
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
            state = batch["state"].to(dev, non_blocking=nb)
            bs = state.size(0)
            opponents = batch["opponents"].to(dev, non_blocking=nb)
            seat_alive = batch["seat_alive"].to(dev, non_blocking=nb)
            entities = batch["entities"].to(dev, non_blocking=nb)
            entity_mask = batch["entity_mask"].to(dev, non_blocking=nb)
            raw_sd = batch.get("self_deck")
            self_deck = raw_sd.to(dev, non_blocking=nb) if raw_sd is not None else None
            actions = batch["actions"].to(dev, non_blocking=nb)
            offsets = batch["offsets"].to(dev, non_blocking=nb)
            target_seats = batch["target_seats"].to(dev, non_blocking=nb)
            target_entities = batch["target_entities"].to(dev, non_blocking=nb)
            group_ids = batch["group_ids"].to(dev, non_blocking=nb)
            mask = batch["action_mask"].to(dev, non_blocking=nb)
            mcts_pi = batch["mcts_pi"].to(dev, non_blocking=nb)
            prior_pi = batch["prior_pi"].to(dev, non_blocking=nb)
            chosen = batch["chosen"].to(dev, non_blocking=nb)
            pol_trainable = batch["policy_trainable"].to(dev, non_blocking=nb)
            raw_vine_adv = batch.get("vine_adv")
            raw_is_vine_mc = batch.get("is_vine_mc")
            raw_has_vine_pi = batch.get("has_vine_pi")
            vine_adv = (
                raw_vine_adv.to(dev, non_blocking=nb)
                if raw_vine_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            is_vine_mc = (
                raw_is_vine_mc.to(dev, non_blocking=nb)
                if raw_is_vine_mc is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            has_vine_pi = (
                raw_has_vine_pi.to(dev, non_blocking=nb)
                if raw_has_vine_pi is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            raw_grpo_wr = batch.get("grpo_win_rate")
            raw_grpo_active = batch.get("grpo_group_active")
            grpo_win_rate = (
                raw_grpo_wr.to(dev, non_blocking=nb)
                if raw_grpo_wr is not None
                else torch.full((bs,), 0.5, dtype=torch.float32, device=dev)
            )
            grpo_group_active = (
                raw_grpo_active.to(dev, non_blocking=nb)
                if raw_grpo_active is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            searched = batch["searched"].to(dev, non_blocking=nb) & pol_trainable & (~is_vine_mc)
            raw_is_teacher = batch["is_teacher"].to(dev, non_blocking=nb)
            is_teacher = raw_is_teacher & (~searched) & pol_trainable & (~is_vine_mc)
            val_active = batch["value_active"].to(dev, non_blocking=nb) & (~is_vine_mc)
            outcome_z = batch["outcome_z"].to(dev, non_blocking=nb)
            winner_seat_rel = batch["winner_seat_rel"].to(dev, non_blocking=nb)
            elim_rank = batch["elim_rank"].to(dev, non_blocking=nb)
            turns_rem_log = batch["turns_remaining_log"].to(dev, non_blocking=nb)
            mcts_q = batch["mcts_q"].to(dev, non_blocking=nb)
            nn_v_old = batch["nn_v_old"].to(dev, non_blocking=nb)
            raw_td_next_v = batch.get("td_next_v")
            raw_has_td_next = batch.get("has_td_next")
            raw_td_step_adv = batch.get("td_step_adv")
            td_next_v = (
                raw_td_next_v.to(dev, non_blocking=nb)
                if raw_td_next_v is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_td_next = (
                raw_has_td_next.to(dev, non_blocking=nb)
                if raw_has_td_next is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            td_step_adv = (
                raw_td_step_adv.to(dev, non_blocking=nb)
                if raw_td_step_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            raw_oracle_td_adv = batch.get("oracle_td_adv")
            raw_has_oracle_adv = batch.get("has_oracle_adv")
            oracle_td_adv = (
                raw_oracle_td_adv.to(dev, non_blocking=nb)
                if raw_oracle_td_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_oracle_adv = (
                raw_has_oracle_adv.to(dev, non_blocking=nb)
                if raw_has_oracle_adv is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            raw_beh_logp = batch.get("behavior_logp")
            raw_has_beh_logp = batch.get("has_behavior_logp")
            raw_gae_adv = batch.get("gae_adv")
            raw_has_gae_adv = batch.get("has_gae_adv")
            gae_adv = (
                raw_gae_adv.to(dev, non_blocking=nb)
                if raw_gae_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_gae_adv = (
                raw_has_gae_adv.to(dev, non_blocking=nb)
                if raw_has_gae_adv is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            raw_grpo_adv = batch.get("grpo_adv")
            raw_has_grpo_adv = batch.get("has_grpo_adv")
            grpo_adv = (
                raw_grpo_adv.to(dev, non_blocking=nb)
                if raw_grpo_adv is not None
                else torch.zeros(bs, dtype=torch.float32, device=dev)
            )
            has_grpo_adv = (
                raw_has_grpo_adv.to(dev, non_blocking=nb)
                if raw_has_grpo_adv is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            surface_id = batch["surface_id"].to(dev, non_blocking=nb)
            turn = batch["turn"].to(dev, non_blocking=nb)
            sample_w = batch["sample_weight"].to(dev, non_blocking=nb).clamp_min(1e-4)
            state_delta = batch["state_delta"].to(dev, non_blocking=nb)
            has_state_delta = batch["has_state_delta"].to(dev, non_blocking=nb) & (~is_vine_mc)
            raw_opp_belief = batch.get("opp_belief")
            raw_opp_belief_mask = batch.get("opp_belief_mask")
            raw_has_opp_belief = batch.get("has_opp_belief")
            model_b_dim = model.belief_dim if is_v5 else 3
            opp_belief = (
                raw_opp_belief.to(dev, non_blocking=nb)
                if raw_opp_belief is not None
                else torch.zeros((bs, 3, model_b_dim), dtype=torch.float32, device=dev)
            )
            has_opp_belief = (
                raw_has_opp_belief.to(dev, non_blocking=nb) & (~is_vine_mc)
                if raw_has_opp_belief is not None
                else torch.zeros(bs, dtype=torch.bool, device=dev)
            )
            raw_odt = batch.get("opp_deck_target")
            raw_has_odt = batch.get("has_opp_deck_target")
            raw_ohs = batch.get("opp_hand_sem_target")
            raw_has_ohs = batch.get("has_opp_hand_sem_target")
            raw_mull_t3 = batch.get("mulligan_t3_ok")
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
                    text_end = 80 if is_v5 else entities.size(2)
                    if entities.size(2) > text_start:
                        te_hi = min(entities.size(2), text_end)
                        ent_noise[:, :, text_start:te_hi] = torch.randn_like(entities[:, :, text_start:te_hi]) * (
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
                    s_v5, o_v5, e_v5, em_v5, a_v5, sd_v5 = _align_v5_inputs(
                        model, state_in, opps_in, ents_in, ent_mask_in, actions, self_deck
                    )
                    hist_kw = _align_history(model, batch, bs, dev, s_v5.dtype, non_blocking=nb)
                    em_v5_for_ar = em_v5
                    fwd_v5 = compiled_forward if compiled_forward is not None else model.forward_v5
                    out = fwd_v5(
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
                        self_deck=sd_v5,
                        **hist_kw,
                    )
                elif is_v4:
                    fwd_v4 = compiled_forward if compiled_forward is not None else model.forward_v4
                    out = fwd_v4(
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
                    fwd_v3 = compiled_forward if compiled_forward is not None else model.forward_v3
                    out = fwd_v3(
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

                # V13 Distributional Value Std Telemetry
                val_std_t = out.get("val_std")
                if val_std_t is not None:
                    with torch.no_grad():
                        vs_f = val_std_t.detach().float()
                        if vs_f.ndim == 2 and vs_f.size(1) == seat_alive.size(1):
                            alive_vm = seat_alive > 0.5
                            if alive_vm.any():
                                tot_val_std_sum += float(vs_f[alive_vm].sum().item())
                                val_std_n += int(alive_vm.sum().item())
                        elif vs_f.numel() > 0:
                            tot_val_std_sum += float(vs_f.sum().item())
                            val_std_n += int(vs_f.numel())

                # V11 Sparse MoE Load-Balancing Auxiliary Loss & Expert Utilization Telemetry
                moe_aux_t = out.get("moe_aux_loss")
                if moe_aux_t is not None:
                    moe_aux_f = moe_aux_t.float().mean()
                    if moe_aux_loss_weight > 0.0:
                        aux_loss = aux_loss + moe_aux_loss_weight * moe_aux_f
                    with torch.no_grad():
                        tot_moe_aux_sum += float(moe_aux_f.detach().item()) * bs
                        moe_aux_n += bs
                moe_rp_t = out.get("moe_router_probs")
                if moe_rp_t is not None:
                    with torch.no_grad():
                        rp_f = moe_rp_t.detach().float()
                        if rp_f.ndim >= 2 and rp_f.size(-1) >= 2:
                            rp_flat = rp_f.reshape(-1, rp_f.size(-1))
                            rp_sum_cpu = rp_flat.sum(dim=0).cpu()
                            if moe_prob_sum is None:
                                moe_prob_sum = rp_sum_cpu
                            elif moe_prob_sum.numel() == rp_sum_cpu.numel():
                                moe_prob_sum = moe_prob_sum + rp_sum_cpu
                            moe_prob_cnt += int(rp_flat.size(0))
                moe_load_t = out.get("moe_expert_load")
                if moe_load_t is not None:
                    with torch.no_grad():
                        ml_cpu = moe_load_t.detach().float().reshape(-1).cpu()
                        if moe_load_sum is None:
                            moe_load_sum = ml_cpu
                        elif moe_load_sum.numel() == ml_cpu.numel():
                            moe_load_sum = moe_load_sum + ml_cpu
                        moe_load_cnt += 1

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

                # V8/V9/V13 Pillar 5: Suphx Token-Level Privileged Oracle Critic (detached trunk -> ZERO leakage) + Auto-Gated Distillation
                if is_v5 and oracle_critic_weight > 0.0:
                    oc_in, has_oc = _select_oracle_input(model, batch, dev, non_blocking=nb)
                    if oc_in is not None and has_oc is not None and (has_wseat & has_oc).any():
                        oc_mask = has_wseat & has_oc
                        oc_hand_tok, oc_hand_mask = _select_oracle_hand_tokens(model, batch, dev, non_blocking=nb)
                        oc_tok_kw = (
                            {
                                "opp_hand_tokens": oc_hand_tok[oc_mask],
                                "opp_hand_mask": oc_hand_mask[oc_mask],
                            }
                            if (oc_hand_tok is not None and oc_hand_mask is not None)
                            else {}
                        )
                        oc_out = model.oracle_critic_forward(
                            out["seats"][oc_mask],
                            seat_alive[oc_mask],
                            oc_in[oc_mask],
                            **oc_tok_kw,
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

                        if eff_oracle_distill_beta > 0.0:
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
                                (1.0 - eff_oracle_distill_beta) * per_val[oc_mask]
                                + eff_oracle_distill_beta * kl_oc_to_pub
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
                    with torch.no_grad():
                        p_pred_tr = (0.5 * (values[val_active] + 1.0)).clamp(0.0, 1.0)
                        y_01_tr = (outcome_z[val_active] > 0).float()
                        tot_brier_sum += float((p_pred_tr - y_01_tr).pow(2).sum().item())
                        brier_n += v_cnt
                else:
                    value_loss = torch.zeros((), device=dev)

                # V12 HL-Gauss Categorical Critic Loss against blended (z + Retrace-TD + MCTS Q) targets
                if (
                    is_v5
                    and model_value_bins > 0
                    and hl_gauss_value_weight > 0.0
                    and val_active.any()
                    and "val_bins_logits" in out
                    and hasattr(model, "val_bin_centers")
                ):
                    with torch.no_grad():
                        y_hl_s0 = outcome_z.clone()
                        if eff_val_lambda < 1.0:
                            s_blend = searched & val_active
                            if s_blend.any():
                                y_hl_s0 = torch.where(
                                    s_blend,
                                    eff_val_lambda * outcome_z + (1.0 - eff_val_lambda) * mcts_q,
                                    y_hl_s0,
                                )
                            elif td_value_weight == 0.0 and (val_active & has_td_next).any():
                                y_hl_s0 = torch.where(
                                    val_active & has_td_next,
                                    eff_val_lambda * outcome_z + (1.0 - eff_val_lambda) * td_next_v,
                                    y_hl_s0,
                                )
                        if td_value_weight > 0.0:
                            td_hl_mask = val_active & has_td_next
                            if td_hl_mask.any():
                                td_frac = td_value_weight / (1.0 + td_value_weight)
                                if retrace_td:
                                    p_cur_hl = log_probs.detach().exp().gather(1, chosen.unsqueeze(1)).squeeze(1)
                                    p_old_hl = prior_pi.gather(1, chosen.unsqueeze(1)).squeeze(1).clamp_min(1e-4)
                                    rho_hl = (p_cur_hl / p_old_hl).clamp(0.15, retrace_clip)
                                    w_td_hl = td_frac * (rho_hl / retrace_clip).clamp(0.0, 1.0)
                                else:
                                    w_td_hl = torch.full_like(y_hl_s0, td_frac)
                                y_hl_s0 = torch.where(
                                    td_hl_mask,
                                    (1.0 - w_td_hl) * y_hl_s0 + w_td_hl * td_next_v,
                                    y_hl_s0,
                                )
                        y_hl_s0 = y_hl_s0.clamp(-1.0, 1.0)

                    v_bins_logits = out["val_bins_logits"].float()
                    bin_centers = model.val_bin_centers.to(device=dev, dtype=torch.float32)
                    per_hl = torch.zeros(bs, device=dev)
                    if has_wseat.any():
                        hw_n = int(has_wseat.sum().item())
                        y_seats = torch.full((hw_n, 4), -1.0, dtype=torch.float32, device=dev)
                        y_seats.scatter_(1, winner_seat_rel[has_wseat].unsqueeze(1), 1.0)
                        y_seats[:, 0] = y_hl_s0[has_wseat]
                        # HL-Gauss already smooths targets via Gaussian bin kernel (sigma_ratio=0.75);
                        # avoid extra linear shrinkage toward neutral_v that starves the +-1.0 endpoint bins.
                        with torch.no_grad():
                            tgt_hl = _compute_hl_gauss_targets(
                                y_seats, bin_centers, sigma_ratio=hl_gauss_sigma_ratio
                            )
                        lp_hl = F.log_softmax(v_bins_logits[has_wseat], dim=-1)
                        ce_seat = -(tgt_hl * lp_hl).sum(dim=-1)
                        alive_hw = (seat_alive[has_wseat] > 0.5).float()
                        per_hl[has_wseat] = (ce_seat * alive_hw).sum(dim=-1) / alive_hw.sum(dim=-1).clamp_min(1.0)
                    if no_wseat.any():
                        with torch.no_grad():
                            tgt_hl0 = _compute_hl_gauss_targets(
                                y_hl_s0[no_wseat], bin_centers, sigma_ratio=hl_gauss_sigma_ratio
                            )
                        lp_hl0 = F.log_softmax(v_bins_logits[no_wseat, 0, :], dim=-1)
                        per_hl[no_wseat] = -(tgt_hl0 * lp_hl0).sum(dim=-1)
                    hl_loss = (per_hl[val_active] * sample_w[val_active]).sum() / sample_w[val_active].sum().clamp_min(1e-6)
                    value_loss = value_loss + hl_gauss_value_weight * hl_loss
                    with torch.no_grad():
                        hl_cnt = int(val_active.sum().item())
                        tot_hl_gauss_sum += float(hl_loss.item()) * hl_cnt
                        hl_gauss_n += hl_cnt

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
                # V5/V9 Cardsformer Auxiliary State-Delta Loss (next-click or V9 next-turn world-model supervision)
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

                # V7/V8/V9 Opponent Hand Belief Auxiliary Loss (BCE over alive opponent slots x valid belief dims)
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

                # V9 Open-World Opponent Deck Profile Loss (24d struct BCE + 32d cosine)
                if (
                    is_v5
                    and w_opp_deck_belief > 0.0
                    and raw_odt is not None
                    and raw_has_odt is not None
                    and "opp_deck_struct_logits" in out
                    and "opp_deck_sem" in out
                ):
                    has_odt = raw_has_odt.to(dev, non_blocking=nb) & (~is_vine_mc)
                    if has_odt.any():
                        odt_sub = {
                            "opp_deck_struct_logits": out["opp_deck_struct_logits"][has_odt],
                            "opp_deck_sem": out["opp_deck_sem"][has_odt],
                        }
                        per_od = _compute_opp_deck_loss_per_sample(
                            odt_sub, raw_odt.to(dev, non_blocking=nb)[has_odt], seat_alive[has_odt]
                        )
                        od_sw = sample_w[has_odt]
                        aux_loss = aux_loss + w_opp_deck_belief * ((per_od * od_sw).sum() / od_sw.sum().clamp_min(1e-6))
                        with torch.no_grad():
                            tot_opp_deck_sum += float(per_od.sum().item())
                            opp_deck_n += int(has_odt.sum().item())

                # V9 Open-World Opponent Hidden Hand Semantic Centroid Loss (32d cosine)
                if (
                    is_v5
                    and w_opp_hand_sem > 0.0
                    and raw_ohs is not None
                    and raw_has_ohs is not None
                    and "opp_hand_sem" in out
                ):
                    has_ohs = raw_has_ohs.to(dev, non_blocking=nb) & (~is_vine_mc)
                    if has_ohs.any():
                        per_ohs, valid_ohs = _compute_opp_hand_sem_loss_per_sample(
                            out["opp_hand_sem"][has_ohs], raw_ohs.to(dev, non_blocking=nb)[has_ohs], seat_alive[has_ohs]
                        )
                        if valid_ohs.any():
                            ohs_sw = sample_w[has_ohs][valid_ohs]
                            aux_loss = aux_loss + w_opp_hand_sem * (
                                (per_ohs[valid_ohs] * ohs_sw).sum() / ohs_sw.sum().clamp_min(1e-6)
                            )
                            with torch.no_grad():
                                tot_opp_hand_sem_sum += float(per_ohs[valid_ohs].sum().item())
                                opp_hand_sem_n += int(valid_ohs.sum().item())

                # V9 Dense Mulligan Turn-3 Mana Health Auxiliary Supervision
                if is_v5 and w_mulligan_t3 > 0.0 and raw_mull_t3 is not None and "mulligan_t3_logit" in out:
                    mull_t3 = raw_mull_t3.to(dev, non_blocking=nb)
                    has_mt3 = (mull_t3 >= 0.0) & (~is_vine_mc)
                    if has_mt3.any():
                        mt3_logits = out["mulligan_t3_logit"][has_mt3].float()
                        mt3_tgt = mull_t3[has_mt3].clamp(0.0, 1.0)
                        per_mt3 = F.binary_cross_entropy_with_logits(mt3_logits, mt3_tgt, reduction="none")
                        mt3_sw = sample_w[has_mt3]
                        aux_loss = aux_loss + w_mulligan_t3 * ((per_mt3 * mt3_sw).sum() / mt3_sw.sum().clamp_min(1e-6))
                        with torch.no_grad():
                            tot_mull_t3_sum += float(per_mt3.sum().item())
                            mull_t3_hits += int(((mt3_logits > 0.0) == (mt3_tgt >= 0.5)).sum().item())
                            mull_t3_n += int(has_mt3.sum().item())

                # V13 Priority 3: EfficientZero Latent Next-Turn World-Model Consistency Loss (BYOL stop-grad target)
                if (
                    is_v5
                    and world_model_weight > 0.0
                    and world_model_batch_frac > 0.0
                    and bool(getattr(model, "world_model_enabled", False))
                    and hasattr(model, "predict_next_latent")
                    and "table_ctx" in out
                ):
                    raw_next_idx = batch.get("next_turn_sample_idx")
                    if raw_next_idx is not None:
                        n_train_all = len(train_ds.samples)
                        next_idx_cpu = raw_next_idx.long().cpu()
                        non_vine_cpu = (~is_vine_mc).cpu()
                        wm_valid_cpu = non_vine_cpu & (next_idx_cpu >= 0) & (next_idx_cpu < n_train_all)
                        valid_positions = torch.nonzero(wm_valid_cpu, as_tuple=False).squeeze(-1)
                        if valid_positions.numel() > 0:
                            max_wm = max(1, int(math.ceil(bs * world_model_batch_frac)))
                            if valid_positions.numel() > max_wm:
                                perm = torch.randperm(valid_positions.numel())[:max_wm]
                                sel_pos_cpu = valid_positions[perm]
                            else:
                                sel_pos_cpu = valid_positions
                            sel_next_samples = [
                                train_ds.samples[int(next_idx_cpu[p].item())] for p in sel_pos_cpu.tolist()
                            ]
                            next_batch = collate_replay_batch(sel_next_samples)
                            sel_pos = sel_pos_cpu.to(dev, non_blocking=nb)
                            n_bs = len(sel_next_samples)

                            n_state = next_batch["state"].to(dev, non_blocking=nb)
                            n_opps = next_batch["opponents"].to(dev, non_blocking=nb)
                            n_alive = next_batch["seat_alive"].to(dev, non_blocking=nb)
                            n_ents = next_batch["entities"].to(dev, non_blocking=nb)
                            n_emask = next_batch["entity_mask"].to(dev, non_blocking=nb)
                            n_acts = next_batch["actions"].to(dev, non_blocking=nb)
                            raw_nsd = next_batch.get("self_deck")
                            n_sd = raw_nsd.to(dev, non_blocking=nb) if raw_nsd is not None else None

                            was_tr_wm = model.training
                            model.eval()
                            try:
                                with torch.no_grad():
                                    with amp_ctx:
                                        ns_v5, no_v5, ne_v5, nem_v5, _, nsd_v5 = _align_v5_inputs(
                                            model, n_state, n_opps, n_ents, n_emask, n_acts, n_sd
                                        )
                                        n_hist_kw = _align_history(
                                            model, next_batch, n_bs, dev, ns_v5.dtype, non_blocking=nb
                                        )
                                        target_enc = model.encode_v5(
                                            global_state=ns_v5,
                                            opponents=no_v5,
                                            seat_alive=n_alive,
                                            entities=ne_v5,
                                            entity_mask=nem_v5,
                                            self_deck=nsd_v5,
                                            **n_hist_kw,
                                        )
                                        z_next = F.normalize(
                                            target_enc["table_ctx"].float().detach(), dim=-1, eps=1e-6
                                        )
                            finally:
                                if was_tr_wm:
                                    model.train()

                            raw_chosen_af = batch.get("chosen_action_feat")
                            if raw_chosen_af is not None:
                                wm_act_feat = _pad_or_slice_last(
                                    raw_chosen_af[sel_pos_cpu].to(dev, non_blocking=nb).float(),
                                    model.action_dim,
                                )
                            else:
                                ch_sel = chosen[sel_pos].clamp(0, a_v5.size(1) - 1)
                                wm_act_feat = (
                                    a_v5[sel_pos]
                                    .gather(1, ch_sel.view(n_bs, 1, 1).expand(-1, 1, a_v5.size(-1)))
                                    .squeeze(1)
                                    .float()
                                )

                            with amp_ctx:
                                pred_z = model.predict_next_latent(out["table_ctx"][sel_pos], wm_act_feat)
                            pred_z_f = F.normalize(pred_z.float(), dim=-1, eps=1e-6)
                            per_wm = 1.0 - (pred_z_f * z_next).sum(dim=-1)
                            wm_sw = sample_w[sel_pos]
                            world_loss = (per_wm * wm_sw).sum() / wm_sw.sum().clamp_min(1e-6)
                            aux_loss = aux_loss + world_model_weight * world_loss
                            with torch.no_grad():
                                tot_world_sum += float(per_wm.sum().item())
                                world_n += n_bs
            else:
                fwd_v1 = compiled_forward if compiled_forward is not None else model
                logits, values = fwd_v1(state_in, actions, offsets, action_mask=mask)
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

            # V6 Upgrade B + V7 Off-Policy Retrace(lambda) Truncated IS + V9 Turn-Aligned N-Turn TD bootstrap MSE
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

            policy_loss = mcts_policy_w * ce_searched
            ent_reg = mcts_policy_w * ent_searched

            # 2. Stage 0 Teacher Smooth Behavioral Cloning (covers Priority, Combat, & all V4/V5/V9 sub-choice hooks)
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

            # 2b. Stage 1+ Anchor Sub-Decision Teacher BC (prevents shared-trunk co-drift on unsearched sub-surfaces
            #     mulligan/cost/target/choice/mode/order/scry/surveil while keeping priority/attack/block 100% MCTS-free)
            anchor_sub_mask = raw_is_teacher & (~pol_trainable) & (surface_id >= 3)
            if total_anchor_sub > 0 and anchor_sub_bc_w > 0.0 and anchor_sub_mask.any():
                expected_anchor_sub = max(1.0, bs * anchor_sub_frac)
                mask_as = mask[anchor_sub_mask].float()
                n_valid_as = mask_as.sum(dim=-1, keepdim=True).clamp_min(1.0)
                one_hot_as = F.one_hot(chosen[anchor_sub_mask], num_classes=log_probs.size(1)).float()
                smooth_tgt_as = ((1.0 - bc_smooth) * one_hot_as + (bc_smooth / n_valid_as)) * mask_as
                per_as = -(smooth_tgt_as * safe_log_p[anchor_sub_mask]).sum(dim=-1)
                as_loss = per_as.sum() / expected_anchor_sub
                policy_loss = policy_loss + anchor_sub_bc_w * as_loss
                with torch.no_grad():
                    n_as = int(anchor_sub_mask.sum().item())
                    tot_anchor_sub_sum += float(per_as.sum().item())
                    anchor_sub_hits += int(
                        (log_probs[anchor_sub_mask].argmax(dim=-1) == chosen[anchor_sub_mask]).sum().item()
                    )
                    anchor_sub_n += n_as

            # 3. Online unsearched policy update (V3-V9 AWR/KL + V10/V11 Searchless DAPO/MaxRL PPO-Clipped PG)
            uns_mask = (~searched) & (~is_teacher) & (~is_vine_mc) & pol_trainable
            if total_unsearched_pol > 0 and uns_mask.any():
                expected_uns = max(1.0, bs * unsearched_pol_frac)
                if awr_w > 0.0 or awr_kl_w > 0.0 or searchless_pg_w > 0.0:
                    awr_nll = torch.zeros((), device=dev)
                    if awr_w > 0.0:
                        uns_awr_mask = (
                            uns_mask & (surface_id != 1) & (surface_id != 2) & (surface_id != 11)
                            if awr_exclude_confounded
                            else uns_mask
                        )
                        if uns_awr_mask.any():
                            use_oc_adv = eff_oracle_td_awr_blend > 0.0
                            eff_has_td_all = (has_oracle_adv & use_oc_adv) | (has_td_next & (awr_td_blend > 0.0))
                            eff_step_adv_all = (
                                torch.where(has_oracle_adv, oracle_td_adv, td_step_adv) if use_oc_adv else td_step_adv
                            )
                            eff_blend_all = torch.where(
                                has_oracle_adv & use_oc_adv,
                                torch.full_like(td_step_adv, eff_oracle_td_awr_blend),
                                torch.full_like(td_step_adv, awr_td_blend),
                            )
                            if awr_win_only:
                                win_u = outcome_z[uns_awr_mask] > 0
                                if win_u.any():
                                    p_base_w = (0.5 * (nn_v_old[uns_awr_mask][win_u] + 1.0)).clamp(0.05, 0.95)
                                    adv_outcome = (1.0 - p_base_w).clamp_min(0.0)
                                    if awr_td_blend > 0.0 or use_oc_adv:
                                        has_td_w = eff_has_td_all[uns_awr_mask][win_u]
                                        raw_td_adv_w = eff_step_adv_all[uns_awr_mask][win_u]
                                        blend_w = eff_blend_all[uns_awr_mask][win_u]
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
                                            oracle_adv_used_n += int(has_oracle_adv[uns_awr_mask][win_u].sum().item())
                                    else:
                                        adv_w = adv_outcome
                                        awr_weights = torch.exp(adv_w / awr_beta).clamp(0.5, 5.0)
                                    awr_weights = awr_weights / awr_weights.mean().clamp_min(1e-6)
                                    per_nll_w = F.nll_loss(
                                        log_probs[uns_awr_mask][win_u], chosen[uns_awr_mask][win_u], reduction="none"
                                    )
                                    awr_nll = (awr_weights * per_nll_w).sum() / expected_uns
                                    with torch.no_grad():
                                        tot_awr_sum += float((awr_weights * per_nll_w).sum().item())
                                        unsearched_n += int(win_u.sum().item())
                            else:
                                win_01_u = (outcome_z[uns_awr_mask] > 0).float()
                                p_base_u = (0.5 * (nn_v_old[uns_awr_mask] + 1.0)).clamp(0.05, 0.95)
                                adv_outcome_u = win_01_u - p_base_u
                                if awr_td_blend > 0.0 or use_oc_adv:
                                    has_td_u = eff_has_td_all[uns_awr_mask]
                                    raw_td_adv_u = eff_step_adv_all[uns_awr_mask]
                                    blend_u = eff_blend_all[uns_awr_mask]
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
                                        oracle_adv_used_n += int(has_oracle_adv[uns_awr_mask].sum().item())
                                else:
                                    adv_u = adv_outcome_u
                                    awr_weights = torch.exp(adv_u / awr_beta).clamp(0.1, 5.0)
                                awr_weights = awr_weights / awr_weights.mean().clamp_min(1e-6)
                                per_nll_u = F.nll_loss(
                                    log_probs[uns_awr_mask], chosen[uns_awr_mask], reduction="none"
                                )
                                awr_nll = (awr_weights * per_nll_u).sum() / expected_uns
                                with torch.no_grad():
                                    tot_awr_sum += float((awr_weights * per_nll_u).sum().item())
                                    unsearched_n += int(uns_awr_mask.sum().item())

                    if awr_kl_w > 0.0:
                        p_old_u = prior_pi[uns_mask]
                        safe_log_old_u = torch.where(
                            mask[uns_mask], torch.log(p_old_u.clamp_min(1e-8)), torch.zeros_like(p_old_u)
                        )
                        per_kl_u = (p_old_u * (safe_log_old_u - safe_log_p[uns_mask])).sum(dim=-1).clamp_min(0.0)
                        awr_kl = per_kl_u.sum() / expected_uns
                    else:
                        awr_kl = torch.zeros((), device=dev)

                    searchless_pg_loss = torch.zeros((), device=dev)
                    if searchless_pg_w > 0.0:
                        pg_mask = (
                            uns_mask & (surface_id != 1) & (surface_id != 2) & (surface_id != 11)
                            if searchless_exclude_confounded
                            else uns_mask
                        )
                        if dapo_dynamic_sampling:
                            # DAPO Dynamic Sampling: drop zero-variance GRPO groups (0/K or K/K wins) from PG gradient
                            zero_var_grpo = has_grpo_adv & (~grpo_group_active)
                            if zero_var_grpo.any():
                                dapo_dropped_n += int((pg_mask & zero_var_grpo).sum().item())
                            pg_mask = pg_mask & (~zero_var_grpo)
                        if pg_mask.any():
                            with torch.no_grad():
                                adv_mc = (outcome_z[pg_mask] - nn_v_old[pg_mask]).clamp(-2.0, 2.0)
                                use_oc_pg = (
                                    has_oracle_adv[pg_mask]
                                    if oracle_gate_open
                                    else torch.zeros_like(has_oracle_adv[pg_mask])
                                )
                                use_pub_pg = (~use_oc_pg) & has_td_next[pg_mask]
                                has_td_pg = use_oc_pg | use_pub_pg
                                td_src = torch.where(
                                    use_oc_pg,
                                    oracle_td_adv[pg_mask].clamp(-2.0, 2.0),
                                    td_step_adv[pg_mask].clamp(-2.0, 2.0),
                                )
                                legacy_adv = torch.where(
                                    has_td_pg,
                                    (1.0 - searchless_td_blend) * adv_mc + searchless_td_blend * td_src,
                                    adv_mc,
                                )
                                if gae_lambda > 0.0:
                                    use_gae_pg = has_gae_adv[pg_mask]
                                    traj_adv = torch.where(
                                        use_gae_pg,
                                        gae_adv[pg_mask].clamp(-2.0, 2.0),
                                        legacy_adv,
                                    )
                                    if use_gae_pg.any():
                                        gae_n += int(use_gae_pg.sum().item())
                                    oc_fallback = use_oc_pg & (~use_gae_pg)
                                    if oc_fallback.any():
                                        oracle_adv_used_n += int(oc_fallback.sum().item())
                                else:
                                    traj_adv = legacy_adv
                                    if use_oc_pg.any():
                                        oracle_adv_used_n += int(use_oc_pg.sum().item())

                                if grpo_adv_w > 0.0:
                                    use_grpo_pg = has_grpo_adv[pg_mask]
                                    grpo_clamped = grpo_adv[pg_mask].clamp(-2.0, 2.0)
                                    raw_adv = torch.where(
                                        use_grpo_pg,
                                        grpo_adv_w * grpo_clamped + (1.0 - grpo_adv_w) * traj_adv,
                                        traj_adv,
                                    )
                                    if use_grpo_pg.any():
                                        grpo_n += int(use_grpo_pg.sum().item())
                                        grpo_nonzero_n += int((use_grpo_pg & (grpo_clamped.abs() > 1e-4)).sum().item())
                                else:
                                    raw_adv = traj_adv

                                pg_cnt = int(pg_mask.sum().item())
                                if pg_cnt >= 2:
                                    adv_std = raw_adv.std(unbiased=False)
                                    if float(adv_std.item()) > 1e-4:
                                        adv_pg = (raw_adv - raw_adv.mean()) / (adv_std + 1e-4)
                                    else:
                                        adv_pg = raw_adv
                                else:
                                    adv_pg = raw_adv
                                adv_pg = adv_pg.clamp(-searchless_adv_clip, searchless_adv_clip)

                            chosen_pg = chosen[pg_mask]
                            logp_cur = log_probs[pg_mask].gather(1, chosen_pg.unsqueeze(1)).squeeze(1)
                            prior_ch = prior_pi[pg_mask].gather(1, chosen_pg.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
                            fallback_blp = torch.log(prior_ch)
                            if raw_beh_logp is not None:
                                blp_t = raw_beh_logp.to(dev)[pg_mask]
                                if raw_has_beh_logp is not None:
                                    has_blp_t = raw_has_beh_logp.to(dev)[pg_mask]
                                    beh_logp = torch.where(has_blp_t | (blp_t < 0.0), blp_t, fallback_blp)
                                else:
                                    beh_logp = torch.where(blp_t < 0.0, blp_t, fallback_blp)
                            else:
                                beh_logp = fallback_blp
                            beh_logp = beh_logp.clamp(-20.0, 0.0)

                            log_ratio = (logp_cur - beh_logp).clamp(-10.0, 10.0)
                            if use_ppo_clip:
                                clip_lo = max(0.0, 1.0 - searchless_ppo_clip_low)
                                clip_hi = 1.0 + searchless_ppo_clip_high
                                ratio = torch.exp(log_ratio)
                                ratio_clipped = ratio.clamp(clip_lo, clip_hi)
                                surr1 = ratio * adv_pg
                                surr2 = ratio_clipped * adv_pg
                                min_surr = torch.minimum(surr1, surr2)
                                # Dual-clip guard prevents off-policy negative-advantage gradient spikes
                                dual_c = max(clip_hi, searchless_is_max)
                                obj = torch.where(
                                    adv_pg < 0.0,
                                    torch.maximum(min_surr, dual_c * adv_pg),
                                    min_surr,
                                )
                                per_pg = -obj
                                with torch.no_grad():
                                    ratio_log = ratio.detach()
                                    is_clipped = ((adv_pg > 0.0) & (ratio_log > clip_hi)) | (
                                        (adv_pg < 0.0) & ((ratio_log < clip_lo) | (ratio_log > dual_c))
                                    )
                            else:
                                ratio_raw = torch.exp(log_ratio.detach())
                                rho = ratio_raw.clamp(searchless_is_min, searchless_is_max)
                                safe_logp_pg = torch.where(adv_pg < 0.0, logp_cur.clamp_min(-6.0), logp_cur)
                                per_pg = -(rho * adv_pg * safe_logp_pg)
                                with torch.no_grad():
                                    ratio_log = rho
                                    is_clipped = (ratio_raw < searchless_is_min) | (ratio_raw > searchless_is_max)

                            # V11 MaxRL Inverse-Likelihood Weighting (CMU 2026 arXiv:2602.02710, 100% deck-agnostic)
                            if maxrl_enabled:
                                with torch.no_grad():
                                    active_grpo_pg = has_grpo_adv[pg_mask] & grpo_group_active[pg_mask]
                                    grpo_wr_pg = grpo_win_rate[pg_mask]
                                    maxrl_eligible = active_grpo_pg & (adv_pg > 0.0)
                                    raw_w = torch.where(
                                        maxrl_eligible,
                                        (0.5 / grpo_wr_pg.clamp(min=0.05)).clamp(min=0.5, max=maxrl_max_weight),
                                        torch.ones_like(adv_pg),
                                    )
                                    maxrl_w = raw_w / raw_w.mean().clamp(min=1e-6)
                                    if maxrl_eligible.any():
                                        tot_maxrl_w_sum += float(raw_w[maxrl_eligible].sum().item())
                                        maxrl_w_n += int(maxrl_eligible.sum().item())
                                per_pg = per_pg * maxrl_w

                            pg_denom = float(max(1, pg_cnt)) if dapo_decision_level_norm else expected_uns
                            searchless_pg_loss = per_pg.sum() / pg_denom
                            with torch.no_grad():
                                tot_searchless_pg_sum += float(per_pg.sum().item())
                                tot_searchless_ratio_sum += float(ratio_log.sum().item())
                                tot_searchless_clip_sum += float(is_clipped.float().sum().item())
                                tot_searchless_adv_sum += float(raw_adv.sum().item())
                                searchless_pg_n += pg_cnt

                    uns_loss = awr_w * awr_nll + awr_kl_w * awr_kl + searchless_pg_w * searchless_pg_loss
                    policy_loss = policy_loss + uns_loss
                    if searchless_pg_w > 0.0:
                        ent_denom = (
                            float(max(1, int(uns_mask.sum().item()))) if dapo_decision_level_norm else expected_uns
                        )
                        ent_reg = ent_reg + searchless_pg_w * (per_ent[uns_mask].sum() / ent_denom)
                elif unsearched_w > 0.0:
                    win_uns = uns_mask & (outcome_z > 0)
                    if win_uns.any():
                        ce_uns = F.nll_loss(log_probs[win_uns], chosen[win_uns], reduction="sum") / bs
                        ent_uns = per_ent[win_uns].sum() / bs
                        policy_loss = policy_loss + unsearched_w * ce_uns
                        ent_reg = ent_reg + unsearched_w * ent_uns

            # 3b. Frozen Reference Policy KL Anchor (V9 reverse mode-seeking or V10 forward mass-covering KL)
            if active_ref_model is not None and ref_kl_w > 0.0:
                ref_kl_mask = ((~is_teacher) & (~is_vine_mc) & pol_trainable) if ref_kl_apply_all else uns_mask
                if ref_kl_mask.any():
                    expected_ref_kl = max(
                        1.0,
                        bs * (online_pol_frac if ref_kl_apply_all else unsearched_pol_frac),
                    )
                    with torch.no_grad():
                        with amp_ctx:
                            if is_v5 and isinstance(active_ref_model, AlphaZeroV5TransformerNet):
                                rs_v5, ro_v5, re_v5, rem_v5, ra_v5, rsd_v5 = _align_v5_inputs(
                                    active_ref_model,
                                    state[ref_kl_mask],
                                    opponents[ref_kl_mask],
                                    entities[ref_kl_mask],
                                    entity_mask[ref_kl_mask],
                                    actions[ref_kl_mask],
                                    self_deck[ref_kl_mask] if self_deck is not None else None,
                                )
                                ref_hist_kw = _align_history(
                                    active_ref_model, batch, bs, dev, rs_v5.dtype, row_mask=ref_kl_mask
                                )
                                ref_out = active_ref_model.forward_v5(
                                    global_state=rs_v5,
                                    opponents=ro_v5,
                                    seat_alive=seat_alive[ref_kl_mask],
                                    actions=ra_v5,
                                    offsets=offsets[ref_kl_mask],
                                    entities=re_v5,
                                    entity_mask=rem_v5,
                                    target_seats=target_seats[ref_kl_mask],
                                    target_entities=target_entities[ref_kl_mask],
                                    action_mask=mask[ref_kl_mask],
                                    group_ids=group_ids[ref_kl_mask],
                                    self_deck=rsd_v5,
                                    **ref_hist_kw,
                                )
                                ref_lp_sub = ref_out["log_probs"].float()
                            elif is_v4 and isinstance(active_ref_model, AlphaZeroV4Net):
                                ref_out = active_ref_model.forward_v4(
                                    global_state=state[ref_kl_mask],
                                    opponents=opponents[ref_kl_mask],
                                    seat_alive=seat_alive[ref_kl_mask],
                                    actions=actions[ref_kl_mask],
                                    offsets=offsets[ref_kl_mask],
                                    entities=entities[ref_kl_mask],
                                    entity_mask=entity_mask[ref_kl_mask],
                                    target_seats=target_seats[ref_kl_mask],
                                    target_entities=target_entities[ref_kl_mask],
                                    action_mask=mask[ref_kl_mask],
                                    group_ids=group_ids[ref_kl_mask],
                                )
                                ref_lp_sub = ref_out["log_probs"].float()
                            elif is_v3 and isinstance(active_ref_model, AlphaZeroV3Net):
                                ref_out = active_ref_model.forward_v3(
                                    global_state=state[ref_kl_mask],
                                    opponents=opponents[ref_kl_mask],
                                    seat_alive=seat_alive[ref_kl_mask],
                                    actions=actions[ref_kl_mask],
                                    offsets=offsets[ref_kl_mask],
                                    target_seats=target_seats[ref_kl_mask],
                                    action_mask=mask[ref_kl_mask],
                                    group_ids=group_ids[ref_kl_mask],
                                )
                                ref_lp_sub = ref_out["log_probs"].float()
                            else:
                                ref_logits_sub, _ = active_ref_model(
                                    state[ref_kl_mask],
                                    actions[ref_kl_mask],
                                    offsets[ref_kl_mask],
                                    action_mask=mask[ref_kl_mask],
                                )
                                ref_lp_sub = F.log_softmax(ref_logits_sub.float(), dim=-1)
                    per_ref_kl = compute_policy_kl(
                        log_probs[ref_kl_mask],
                        ref_lp_sub,
                        mask[ref_kl_mask],
                        mode=ref_kl_mode,
                    )
                    ref_kl = per_ref_kl.sum() / expected_ref_kl
                    policy_loss = policy_loss + ref_kl_w * ref_kl
                    with torch.no_grad():
                        tot_ref_kl_sum += float(per_ref_kl.sum().item())
                        ref_kl_n += int(ref_kl_mask.sum().item())

            # 3c. V11/V11.2 VinePPO Counterfactual Distillation (V11.2 Boltzmann-CE + legacy V11.1 scalar-PG fallback)
            vine_mask = is_vine_mc & pol_trainable
            if vine_pg_weight > 0.0 and vine_mask.any():
                expected_vine = max(1.0, bs * max(vine_frac, 1e-4))
                vine_ce_mask = vine_mask & has_vine_pi
                vine_pg_mask = vine_mask & (~has_vine_pi)
                vine_ce_loss = torch.zeros((), device=dev)
                vine_pg_loss = torch.zeros((), device=dev)

                if vine_ce_mask.any():
                    pi_v = mcts_pi[vine_ce_mask]
                    per_vine_ce = -(pi_v * safe_log_p[vine_ce_mask]).sum(dim=-1)
                    with torch.no_grad():
                        raw_vine_sw = 0.5 + 0.5 * vine_adv[vine_ce_mask].clamp(0.0, 2.0)
                        vine_sw = raw_vine_sw / raw_vine_sw.mean().clamp_min(1e-6)
                    vine_ce_loss = (per_vine_ce * vine_sw).sum() / expected_vine
                    with torch.no_grad():
                        v_ce_cnt = int(vine_ce_mask.sum().item())
                        tot_vine_loss_sum += float(per_vine_ce.sum().item())
                        vine_n += v_ce_cnt
                        vine_ce_n += v_ce_cnt

                if vine_pg_mask.any():
                    adv_vine = vine_adv[vine_pg_mask].clamp(-2.0, 2.0)
                    chosen_v = chosen[vine_pg_mask]
                    logp_cur_v = log_probs[vine_pg_mask].gather(1, chosen_v.unsqueeze(1)).squeeze(1)
                    prior_ch_v = prior_pi[vine_pg_mask].gather(1, chosen_v.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
                    fallback_blp_v = torch.log(prior_ch_v)
                    if raw_beh_logp is not None:
                        blp_tv = raw_beh_logp.to(dev)[vine_pg_mask]
                        if raw_has_beh_logp is not None:
                            has_blp_tv = raw_has_beh_logp.to(dev)[vine_pg_mask]
                            beh_logp_v = torch.where(has_blp_tv | (blp_tv < 0.0), blp_tv, fallback_blp_v)
                        else:
                            beh_logp_v = torch.where(blp_tv < 0.0, blp_tv, fallback_blp_v)
                    else:
                        beh_logp_v = fallback_blp_v
                    beh_logp_v = beh_logp_v.clamp(-20.0, 0.0)
                    log_ratio_v = (logp_cur_v - beh_logp_v).clamp(-10.0, 10.0)
                    if use_ppo_clip:
                        clip_lo_v = max(0.0, 1.0 - searchless_ppo_clip_low)
                        clip_hi_v = 1.0 + searchless_ppo_clip_high
                        ratio_v = torch.exp(log_ratio_v)
                        ratio_v_clipped = ratio_v.clamp(clip_lo_v, clip_hi_v)
                        surr1_v = ratio_v * adv_vine
                        surr2_v = ratio_v_clipped * adv_vine
                        min_surr_v = torch.minimum(surr1_v, surr2_v)
                        dual_c_v = max(clip_hi_v, searchless_is_max)
                        obj_v = torch.where(
                            adv_vine < 0.0,
                            torch.maximum(min_surr_v, dual_c_v * adv_vine),
                            min_surr_v,
                        )
                        per_vine_pg = -obj_v
                    else:
                        ratio_v_raw = torch.exp(log_ratio_v.detach())
                        rho_v = ratio_v_raw.clamp(searchless_is_min, searchless_is_max)
                        safe_logp_v = torch.where(adv_vine < 0.0, logp_cur_v.clamp_min(-6.0), logp_cur_v)
                        per_vine_pg = -(rho_v * adv_vine * safe_logp_v)
                    vine_pg_loss = per_vine_pg.sum() / expected_vine
                    with torch.no_grad():
                        tot_vine_loss_sum += float(per_vine_pg.sum().item())
                        vine_n += int(vine_pg_mask.sum().item())

                vine_loss = vine_ce_loss + vine_pg_loss
                policy_loss = policy_loss + vine_pg_weight * vine_loss

            # 4. V5/V9 Multi-Step Autoregressive Pointer BPTT (sub-decisions from next_ar_ctx; V9 combat AR from init_ar_ctx!)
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
                init_ar_all = out["init_ar_ctx"]
                next_ar_all = out["next_ar_ctx"]
                for b_idx in range(bs):
                    steps_b = ar_steps_batch[b_idx]
                    if not steps_b or bool(is_vine_mc[b_idx].item()):
                        continue
                    is_t_b = bool(is_teacher[b_idx].item()) or (
                        anchor_sub_bc_w > 0.0 and bool(anchor_sub_mask[b_idx].item())
                    )
                    surf_b = int(surface_id[b_idx].item())
                    if surf_b in (1, 2):
                        # Combat AR self-distillation: NEVER filter unsearched combat by outcome_z > 0
                        # (block has +26pp no-block survivorship bias). Distill ONLY Teacher or MCTS argmax plans!
                        if is_t_b:
                            can_train_ar = True
                        elif bool(pol_trainable[b_idx].item()) and bool(searched[b_idx].item()):
                            mcts_best = int(mcts_pi[b_idx].argmax().item())
                            can_train_ar = int(chosen[b_idx].item()) == mcts_best
                        else:
                            can_train_ar = False
                    else:
                        can_train_ar = is_t_b or (
                            bool(pol_trainable[b_idx].item())
                            and (bool(searched[b_idx].item()) or float(outcome_z[b_idx].item()) > 0.0)
                        )
                    if not can_train_ar:
                        continue
                    if surf_b in (1, 2):
                        # V9 Combat AR self-distillation: per-creature rollout begins at init_ar_ctx (arCtx=null in Java)
                        cur_ar = init_ar_all[b_idx : b_idx + 1, :]
                    else:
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
                # V12 DeepSeek-V3 Aux-Loss-Free MoE Expert Bias Update (post-step, zero gradient interference)
                if (
                    out is not None
                    and moe_aux_free_bias_lr > 0.0
                    and out.get("moe_expert_load") is not None
                    and hasattr(model, "update_moe_expert_bias")
                ):
                    with torch.no_grad():
                        model.update_moe_expert_bias(out["moe_expert_load"].detach(), moe_aux_free_bias_lr)
                        bias_t = getattr(model, "moe_expert_bias", None)
                        if isinstance(bias_t, torch.Tensor) and bias_t.numel() > 0:
                            # Zero-center to eliminate collective drift into the +-0.5 clamp (invariant under top-k)
                            bias_t.sub_(bias_t.mean()).clamp_(-0.5, 0.5)
                if ema_shadow is not None:
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if not v.is_floating_point() or "moe_expert_bias" in k:
                                ema_shadow[k].copy_(v.detach().float() if v.is_floating_point() else v.detach())
                            else:
                                ema_shadow[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)
                    ema_steps += 1

            sample_n += bs
            tot_loss += float(loss.item()) * bs
            tot_aux += float(aux_loss.item()) * bs
            tot_ent_all_sum += float(per_ent.detach().sum().item())

            with torch.no_grad():
                # Combat native marker is action feature [16]; priority/choice delegate marker is [0]
                is_combat_surf = (surface_id == 1) | (surface_id == 2)
                is_arm0_native_bool = torch.where(
                    is_combat_surf,
                    actions[:, 0, 16] > 0.5,
                    actions[:, 0, 0] > 0.5,
                )
                is_arm0_native = is_arm0_native_bool.float()
                delegate_prob_sum += float((probs[:, 0] * is_arm0_native).sum().item())
                # In phase.rs priority menus, arm 0 is PassPriority (actions[:, 0, 1] > 0.5, actions[:, 0, 0] == 0.0);
                # in Forge priority menus, arm 0 is native delegate (actions[:, 0, 0] > 0.5) and arm 1 is PassPriority.
                is_arm0_pass_bool = (surface_id == 0) & (~is_arm0_native_bool) & (actions[:, 0, 1] > 0.5)
                if probs.size(1) > 1:
                    pass_prob_all = torch.where(is_arm0_pass_bool, probs[:, 0], probs[:, 1])
                    pass_prob_sum += float(pass_prob_all.sum().item())
                elif probs.size(1) == 1:
                    pass_prob_sum += float(
                        torch.where(is_arm0_pass_bool, probs[:, 0], torch.zeros_like(probs[:, 0])).sum().item()
                    )
                if actions.size(-1) > 39:
                    av_mask = (actions[:, 0, 39] > 0.5) & is_arm0_native_bool
                    if av_mask.any():
                        avoidable_del_sum += float(probs[av_mask, 0].sum().item())
                        avoidable_del_n += int(av_mask.sum().item())
                bucket_sid = surface_id.clamp(0, 3)
                for sid in (0, 1, 2, 3):
                    sm = bucket_sid == sid
                    if sm.any():
                        surf_n[sid] += int(sm.sum().item())
                        if sid in (1, 2):
                            nat_prob = (probs[sm, 0] * is_arm0_native[sm]).sum().item()
                            surf_p0[sid] += float(nat_prob)
                            # Empty combat plan is at index 0 when native disabled, index 1 when native enabled
                            emp_prob = torch.where(
                                actions[sm, 0, 17] > 0.5,
                                probs[sm, 0],
                                probs[sm, 1] if probs.size(1) > 1 else torch.zeros_like(probs[sm, 0]),
                            )
                            surf_p1[sid] += float(emp_prob.sum().item())
                        else:
                            surf_p0[sid] += float((probs[sm, 0] * is_arm0_native[sm]).sum().item())
                            if sid == 0:
                                pri_pass_p = torch.where(
                                    is_arm0_pass_bool[sm],
                                    probs[sm, 0],
                                    probs[sm, 1] if probs.size(1) > 1 else torch.zeros_like(probs[sm, 0]),
                                )
                                surf_p1[sid] += float(pri_pass_p.sum().item())
                            elif probs.size(1) > 1:
                                surf_p1[sid] += float(probs[sm, 1].sum().item())
                w_mask = (~is_vine_mc) & (outcome_z > 0)
                l_mask = (~is_vine_mc) & (outcome_z < 0)
                if w_mask.any():
                    win_v_sum += float(values[w_mask].sum().item())
                    win_v_n += int(w_mask.sum().item())
                if l_mask.any():
                    loss_v_sum += float(values[l_mask].sum().item())
                    loss_v_n += int(l_mask.sum().item())

        scheduler.step()
        mean_v_win = (win_v_sum / win_v_n) if win_v_n > 0 else 0.0
        mean_v_loss = (loss_v_sum / loss_v_n) if loss_v_n > 0 else 0.0
        moe_expert_ent = 0.0
        if moe_prob_sum is not None and moe_prob_cnt > 0 and moe_prob_sum.numel() >= 2:
            mean_p = (moe_prob_sum / float(moe_prob_cnt)).clamp_min(1e-8)
            mean_p = mean_p / mean_p.sum().clamp_min(1e-8)
            moe_expert_ent = float(-(mean_p * torch.log(mean_p)).sum().item()) / math.log(float(mean_p.numel()))
        moe_bias_max = 0.0
        moe_bias_mean = 0.0
        if hasattr(model, "moe_expert_bias") and isinstance(getattr(model, "moe_expert_bias"), torch.Tensor):
            moe_bias_max = float(model.moe_expert_bias.detach().abs().max().item())
            moe_bias_mean = float(model.moe_expert_bias.detach().mean().item())
        moe_load_std = 0.0
        if moe_load_sum is not None and moe_load_cnt > 0 and moe_load_sum.numel() >= 2:
            mean_load = moe_load_sum / float(moe_load_cnt)
            moe_load_std = float(mean_load.std(unbiased=False).item())
        ep_metrics: dict[str, Any] = {
            "epoch": epoch,
            "loss": round(tot_loss / sample_n, 5),
            "policy_loss": round(tot_pol_sum / searched_n, 5) if searched_n > 0 else 0.0,
            "bc_loss": round(tot_bc_sum / teacher_n, 5) if teacher_n > 0 else 0.0,
            "teacher_top1_acc": round(teacher_top1_hits / teacher_n, 4) if teacher_n > 0 else 0.0,
            "anchor_sub_bc_loss": round(tot_anchor_sub_sum / anchor_sub_n, 5) if anchor_sub_n > 0 else 0.0,
            "anchor_sub_top1_acc": round(anchor_sub_hits / anchor_sub_n, 4) if anchor_sub_n > 0 else 0.0,
            "anchor_sub_n": anchor_sub_n,
            "awr_loss": round(tot_awr_sum / unsearched_n, 5) if unsearched_n > 0 else 0.0,
            "ref_kl": round(tot_ref_kl_sum / ref_kl_n, 5) if ref_kl_n > 0 else 0.0,
            "ref_kl_mode": ref_kl_mode,
            "searchless_pg_loss": round(tot_searchless_pg_sum / searchless_pg_n, 5) if searchless_pg_n > 0 else 0.0,
            "searchless_pg_n": searchless_pg_n,
            "searchless_mean_ratio": round(tot_searchless_ratio_sum / searchless_pg_n, 4) if searchless_pg_n > 0 else 1.0,
            "searchless_clip_frac": round(tot_searchless_clip_sum / searchless_pg_n, 4) if searchless_pg_n > 0 else 0.0,
            "searchless_mean_adv": round(tot_searchless_adv_sum / searchless_pg_n, 4) if searchless_pg_n > 0 else 0.0,
            "gae_n": gae_n,
            "grpo_n": grpo_n,
            "grpo_active_frac": round(grpo_nonzero_n / grpo_n, 4) if grpo_n > 0 else 0.0,
            "dapo_dropped_n": dapo_dropped_n,
            "maxrl_mean_w": round(tot_maxrl_w_sum / maxrl_w_n, 4) if maxrl_w_n > 0 else 1.0,
            "vine_n": vine_n,
            "vine_ce_n": vine_ce_n,
            "vine_loss": round(tot_vine_loss_sum / vine_n, 5) if vine_n > 0 else 0.0,
            "moe_aux_loss": round(tot_moe_aux_sum / moe_aux_n, 5) if moe_aux_n > 0 else 0.0,
            "moe_expert_ent": round(moe_expert_ent, 4),
            "moe_bias_max": round(moe_bias_max, 4),
            "moe_bias_mean": round(moe_bias_mean, 6),
            "moe_load_std": round(moe_load_std, 4),
            "ar_loss": round(tot_ar_sum / ar_steps_n, 5) if ar_steps_n > 0 else 0.0,
            "ar_top1_acc": round(ar_hits / ar_steps_n, 4) if ar_steps_n > 0 else 0.0,
            "ar_steps": ar_steps_n,
            "value_loss": round(tot_val / max(1, val_active_n), 5) if val_active_n > 0 else 0.0,
            "hl_gauss_loss": round(tot_hl_gauss_sum / hl_gauss_n, 5) if hl_gauss_n > 0 else 0.0,
            "brier": round(tot_brier_sum / brier_n, 5) if brier_n > 0 else 0.0,
            "world_loss": round(tot_world_sum / world_n, 5) if world_n > 0 else 0.0,
            "world_n": world_n,
            "val_std_mean": round(tot_val_std_sum / val_std_n, 4) if val_std_n > 0 else 0.0,
            "td_val_loss": round(tot_td_val_sum / td_val_n, 5) if td_val_n > 0 else 0.0,
            "retrace_rho": round(tot_retrace_sum / retrace_n, 4) if retrace_n > 0 else 1.0,
            "aux_loss": round(tot_aux / sample_n, 5),
            "calib_loss": round(tot_calib_sum / calib_steps, 5) if calib_steps > 0 else 0.0,
            "self_win_pred_mean": round(self_win_pred_sum / self_win_pred_n, 4) if self_win_pred_n > 0 else 0.0,
            "delta_loss": round(tot_delta_sum / delta_n, 5) if delta_n > 0 else 0.0,
            "belief_loss": round(tot_belief_sum / belief_n, 5) if belief_n > 0 else 0.0,
            "belief_acc": round(belief_hits / belief_slots, 4) if belief_slots > 0 else 0.0,
            "opp_deck_loss": round(tot_opp_deck_sum / opp_deck_n, 5) if opp_deck_n > 0 else 0.0,
            "opp_hand_sem_loss": round(tot_opp_hand_sem_sum / opp_hand_sem_n, 5) if opp_hand_sem_n > 0 else 0.0,
            "mulligan_t3_loss": round(tot_mull_t3_sum / mull_t3_n, 5) if mull_t3_n > 0 else 0.0,
            "mulligan_t3_acc": round(mull_t3_hits / mull_t3_n, 4) if mull_t3_n > 0 else 0.0,
            "oracle_loss": round(tot_oracle_sum / oracle_n, 5) if oracle_n > 0 else 0.0,
            "oracle_seat_acc": round(oracle_seat_hits / oracle_seat_n, 4) if oracle_seat_n > 0 else 0.0,
            "oracle_gate_open": bool(oracle_gate_open),
            "oracle_val_gain": round(oracle_val_gain, 4),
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
            ep_val = _evaluate_validation(
                model,
                val_ds,
                batch_size=batch_size,
                dev=dev,
                amp_dtype=amp_dtype,
                dataloader_workers=req_dl_workers,
            )
            last_val_probe = ep_val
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
        val_metrics = _evaluate_validation(
            model,
            val_ds,
            batch_size=batch_size,
            dev=dev,
            amp_dtype=amp_dtype,
            dataloader_workers=req_dl_workers,
        )
        history[-1].update(val_metrics)
    elif val_metrics is not None:
        history[-1].update(val_metrics)
    if val_metrics is not None and is_v5 and oracle_critic_weight > 0.0 and oracle_min_gain > 0.0:
        oc_acc = float(val_metrics.get("val_oracle_seat_acc", 0.0))
        pub_acc = float(val_metrics.get("val_seat_win_acc", 0.0))
        vg = int(val_metrics.get("val_games", 0) or 0)
        final_gain = oc_acc - pub_acc
        history[-1]["oracle_val_gain"] = round(final_gain, 4)
        history[-1]["oracle_gate_open"] = bool((vg >= 4) and (oc_acc > 0.0) and (final_gain >= oracle_min_gain))

    # Restore original value_active and td_next_v on all samples cleanly so caller's dataset isn't mutated
    for idx_s, s in enumerate(train_ds.samples):
        s.value_active = orig_value_active[idx_s]
        if orig_td_next_v is not None:
            s.td_next_v = orig_td_next_v[idx_s]

    elapsed = time.time() - t0
    final = history[-1]
    result = {
        "arch": model.model_format,
        "optimizer": opt_name,
        "lr": round(float(lr), 8),
        "muon_lr": round(float(eff_muon_lr), 8) if eff_muon_lr is not None else None,
        "lr_scale": round(float(lr_scale), 4),
        "device": str(dev),
        "amp": str(amp_dtype) if amp_dtype is not None else "fp32",
        "batch_size": batch_size,
        "dataloader_workers": int(base_dl_kw["num_workers"]),
        "pin_memory": bool(base_dl_kw["pin_memory"]),
        "torch_compiled": bool(torch_compiled),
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
    if is_v5 and w_opp_deck_belief > 0.0 and opp_deck_n > 0:
        v6_parts.append(f"odeck={final['opp_deck_loss']:.4f}")
    if is_v5 and w_opp_hand_sem > 0.0 and opp_hand_sem_n > 0:
        v6_parts.append(f"ohsem={final['opp_hand_sem_loss']:.4f}")
    if is_v5 and oracle_critic_weight > 0.0 and oracle_n > 0:
        gate_s = "OPEN" if final.get("oracle_gate_open") else "SHUT"
        v6_parts.append(f"orc={final['oracle_loss']:.4f}(acc={final['oracle_seat_acc']*100:.1f}%,gate={gate_s})")
    if active_ref_model is not None and ref_kl_w > 0.0 and ref_kl_n > 0:
        v6_parts.append(f"rkl[{ref_kl_mode[:3]}]={final['ref_kl']:.4f}")
    if searchless_pg_w > 0.0 and searchless_pg_n > 0:
        spg_extra = ""
        if gae_lambda > 0.0 and final.get("gae_n", 0) > 0:
            spg_extra += f",gae={final['gae_n']}"
        if grpo_adv_w > 0.0 and final.get("grpo_n", 0) > 0:
            spg_extra += f",grpo={final['grpo_n']}(act={final['grpo_active_frac']*100:.1f}%)"
        if dapo_dynamic_sampling and final.get("dapo_dropped_n", 0) > 0:
            spg_extra += f",drop={final['dapo_dropped_n']}"
        if maxrl_enabled and maxrl_w_n > 0:
            spg_extra += f",mrl={final['maxrl_mean_w']:.2f}x"
        v6_parts.append(
            f"spg={final['searchless_pg_loss']:.4f}(n={final['searchless_pg_n']},"
            f"rho={final['searchless_mean_ratio']:.2f},clip={final['searchless_clip_frac']*100:.1f}%{spg_extra})"
        )
    if vine_pg_weight > 0.0 and final.get("vine_n", 0) > 0:
        ce_tag = f",ce={final['vine_ce_n']}" if final.get("vine_ce_n", 0) > 0 else ""
        v6_parts.append(f"vine={final['vine_loss']:.4f}(n={final['vine_n']}{ce_tag})")
    if hl_gauss_n > 0:
        v6_parts.append(f"hl={final['hl_gauss_loss']:.4f}")
    if brier_n > 0:
        v6_parts.append(f"brier={final['brier']:.4f}")
    if world_model_weight > 0.0 and world_n > 0:
        v6_parts.append(f"world={final['world_loss']:.4f}(n={final['world_n']})")
    if val_std_n > 0:
        v6_parts.append(f"vstd={final['val_std_mean']:.3f}")
    if moe_aux_n > 0 or moe_prob_cnt > 0:
        bias_s = f",bmax={final['moe_bias_max']:.3f}" if moe_aux_free_bias_lr > 0.0 else ""
        v6_parts.append(f"moe={final['moe_aux_loss']:.4f}(ent={final['moe_expert_ent']:.3f}{bias_s})")
    if ema_applied:
        v6_parts.append(f"ema={ema_decay:.3f}")
    v6_str = (" " + " ".join(v6_parts)) if v6_parts else ""
    val_str = (
        f" | VAL(g={val_metrics['val_games']} seat_acc={val_metrics['val_seat_win_acc']*100:.1f}% "
        f"v_gap={val_metrics['val_v_gap']:+.3f} val_loss={val_metrics['val_value_loss']:.4f}"
        + (f" hl={val_metrics['val_hl_gauss_loss']:.4f}" if val_metrics.get("val_hl_gauss_loss", 0.0) > 0 else "")
        + (f" brier={val_metrics['val_brier']:.4f}" if val_metrics.get("val_brier", 0.0) > 0 else "")
        + (f" orc_acc={val_metrics['val_oracle_seat_acc']*100:.1f}%" if val_metrics.get("val_oracle_seat_acc", 0.0) > 0 else "")
        + (f" bc_top1={val_metrics['val_teacher_top1_acc']*100:.1f}%" if val_metrics.get("val_teacher_top1_acc", 0.0) > 0 else "")
        + ")"
        if val_metrics
        else ""
    )
    lr_log = f"lr={lr:.4g},muon_lr={eff_muon_lr:.4g}" if eff_muon_lr is not None else f"lr={lr:.4g}"
    print(
        f"[train:{model.model_format}] opt={opt_name}({lr_log}) device={dev}({result['amp']},bs={batch_size}) | {elapsed:.1f}s | loss={final['loss']:.4f} "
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
