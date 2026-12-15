"""Comprehensive V12 Frontier QA, Parity, Warm-Start, Muon, HL-Gauss, Magnet & Plumbing Tests.

Covers:
1. V12 Frontier Transformer (`history_len=32`, `value_bins=21` HL-Gauss, `moe_token_level=True`,
   DeepSeek-V3 aux-loss-free expert bias update): forward/backward, zero NaNs, gradient isolation.
2. Exact `hl_gauss_targets` CDF properties (normalization, symmetry, monotonicity, clamping, sharpness).
3. PyTorch <-> ONNX Runtime numerical parity (`< 1e-4`, CPU & CUDA when available) across dynamic
   `(B, H, E)` shapes including `H=1` masked empty, `H=16`, `H=32`, `H=38` truncated, non-zero
   `moe_expert_bias`, `opp_belief_probs` + `opp_hand_sem` outputs, and `save_bundle` round-trip.
4. Extended V12 `replay_buffer` (`history_len=32` vs legacy `8`) parity across `.jsonl.gz` and
   AZR1 `.azbin.gz` plus dynamic `collate_replay_batch` padding/truncation.
5. `warm_start_model_weights` from synthetic V11 (`history_len=8, value_bins=0, moe_token_level=False`)
   AND real downloaded `iter_019.pt` from `pioneer-v11-general`.
6. Hybrid `Muon` optimizer (2D/3D Newton-Schulz orthogonality, exact param-group partitioning),
   HL-Gauss categorical critic loss + calibration (`hl_gauss_loss`, `brier`, `val_hl_gauss_loss`,
   `val_brier`), DeepSeek-V3 post-step bias update + EMA sync, and symmetric policy KL.
7. Magnetic Mirror Descent `ref_kl_source="magnet"`, V12 Rust CLI flag plumbing (`--belief-determinize`,
   `--belief-det-candidates`, `--belief-det-temp`, `--mcts-leaf-batch`, `--mcts-sha-jitter` strictly
   forbidden in `eval`), and `run_phase_v10_loop(..., init_checkpoint=...)` warm-start orchestration.
8. `configs/pioneer_v12_frontier.json` strict 0-overlap `train/dev/transfer` deck split isolation
   and full V12 hyperparameter verification.
"""

from __future__ import annotations

import gzip
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from mtg_alphazero import phase_runner
from mtg_alphazero import replay_buffer as replay_mod
from mtg_alphazero import train as train_mod
from mtg_alphazero.features import (
    OPP_SLOTS,
    V9_ACTION_DIM,
    V9_BELIEF_DIM,
    V9_DECK_BELIEF_DIM,
    V9_DECK_DIM,
    V9_ENTITY_DIM,
    V9_GLOBAL_DIM,
    V9_HAND_SEM_DIM,
    V9_OPP_DIM,
    V9_ORACLE_PRIV_DIM,
    V11_HISTORY_DIM,
    V11_HISTORY_LEN,
)
from mtg_alphazero.model import (
    V12_HISTORY_LEN,
    AlphaZeroV5TransformerNet,
    _V11MoETransformerBlock,
    build_model,
    hl_gauss_targets,
    load_any_checkpoint,
    warm_start_model_weights,
)
from mtg_alphazero.replay_buffer import (
    AlphaZeroReplayDataset,
    ReplaySample,
    collate_replay_batch,
    encode_azbin_frame,
    load_replay_window,
)
from mtg_alphazero.train import (
    Muon,
    _zeropower_via_newtonschulz5,
    build_optimizer,
    compute_policy_kl,
    train_alphazero_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ENC_OUT_KEYS = [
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


def _make_v12_batch(
    rng: np.random.Generator,
    bsz: int,
    h_len: int,
    n_ent: int,
    n_act: int = 7,
    masked_empty_hist: bool = False,
    masked_empty_ent: bool = False,
) -> dict[str, np.ndarray]:
    g = rng.normal(size=(bsz, V9_GLOBAL_DIM)).astype(np.float32)
    opp = rng.normal(size=(bsz, OPP_SLOTS, V9_OPP_DIM)).astype(np.float32)
    alive_rows = [[1.0, 1.0, 0.0, 0.0] if (b % 2 == 0) else [1.0, 1.0, 1.0, 1.0] for b in range(bsz)]
    alive = np.asarray(alive_rows, dtype=np.float32)
    for b in range(bsz):
        for j in range(OPP_SLOTS):
            if alive[b, j + 1] < 0.5:
                opp[b, j] = 0.0
    sd = rng.normal(size=(bsz, V9_DECK_DIM)).astype(np.float32)
    if masked_empty_ent:
        ent = np.zeros((bsz, n_ent, V9_ENTITY_DIM), dtype=np.float32)
        emask = np.zeros((bsz, n_ent), dtype=np.float32)
    else:
        ent = rng.normal(size=(bsz, n_ent, V9_ENTITY_DIM)).astype(np.float32)
        emask = np.ones((bsz, n_ent), dtype=np.float32)
    if masked_empty_hist:
        hist = np.zeros((bsz, h_len, V11_HISTORY_DIM), dtype=np.float32)
        hmask = np.zeros((bsz, h_len), dtype=np.float32)
    else:
        hist = rng.normal(size=(bsz, h_len, V11_HISTORY_DIM)).astype(np.float32)
        hmask = np.ones((bsz, h_len), dtype=np.float32)
        if bsz > 1 and h_len >= 4:
            hmask[1, h_len // 2 :] = 0.0
    acts = rng.normal(size=(bsz, n_act, V9_ACTION_DIM)).astype(np.float32)
    offs = rng.normal(scale=0.2, size=(bsz, n_act)).astype(np.float32)
    ts = rng.integers(-1, 4, size=(bsz, n_act), dtype=np.int64)
    te = (
        np.full((bsz, n_act), -1, dtype=np.int64)
        if masked_empty_ent
        else rng.integers(-1, n_ent, size=(bsz, n_act), dtype=np.int64)
    )
    amask = np.ones((bsz, n_act), dtype=np.float32)
    return {
        "global_state": g,
        "opponents": opp,
        "seat_alive": alive,
        "self_deck": sd,
        "entities": ent,
        "entity_mask": emask,
        "history": hist,
        "history_mask": hmask,
        "actions": acts,
        "offsets": offs,
        "target_seats": ts,
        "target_entities": te,
        "action_mask": amask,
    }


def _small_v12_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "arch": "v11_moe_transformer",
        "hidden_dim": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
        "global_dim": V9_GLOBAL_DIM,
        "opp_dim": V9_OPP_DIM,
        "entity_dim": V9_ENTITY_DIM,
        "deck_dim": V9_DECK_DIM,
        "action_dim": V9_ACTION_DIM,
        "belief_dim": V9_BELIEF_DIM,
        "hand_sem_dim": V9_HAND_SEM_DIM,
        "deck_belief_dim": V9_DECK_BELIEF_DIM,
        "oracle_priv_dim": V9_ORACLE_PRIV_DIM,
        "history_dim": V11_HISTORY_DIM,
        "history_len": V12_HISTORY_LEN,
        "value_bins": 21,
        "hl_gauss_sigma_ratio": 0.75,
        "moe_num_experts": 6,
        "moe_top_k": 2,
        "moe_shared_ffn": 64,
        "moe_expert_ffn": 48,
        "moe_token_level": True,
        "moe_aux_free_bias_lr": 0.005,
        "dropout": 0.0,
        "value_dropout": 0.0,
    }
    cfg.update(overrides)
    return cfg


def _make_replay_samples(n_games: int = 12, h_len: int = 24, seed: int = 1234) -> list[ReplaySample]:
    rng = np.random.default_rng(seed)
    samples: list[ReplaySample] = []
    for g_idx in range(n_games):
        won = g_idx % 2 == 0
        for step in range(2):
            n_act = 5
            n_ent = 6
            acts = rng.normal(size=(n_act, V9_ACTION_DIM)).astype(np.float32)
            acts[:, 0] = 0.0
            acts[0, 1] = 1.0
            mcts_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)
            mcts_pi[step % n_act] += 0.4
            mcts_pi = mcts_pi / mcts_pi.sum()
            prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)
            hist = rng.uniform(0.0, 1.0, size=(h_len, V11_HISTORY_DIM)).astype(np.float32)
            samples.append(
                ReplaySample(
                    state=rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32),
                    opponents=rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32),
                    seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
                    actions=acts.astype(np.float16),
                    offsets=np.zeros(n_act, dtype=np.float32),
                    target_seats=np.full(n_act, -1, dtype=np.int8),
                    mcts_pi=mcts_pi,
                    prior_pi=prior_pi,
                    chosen=int(step % n_act),
                    searched=(step == 0),
                    outcome_z=1.0 if won else -1.0,
                    winner_seat_rel=0 if won else 1,
                    elim_rank=0 if won else 1,
                    turns_remaining_log=0.7,
                    mcts_q=0.4 if won else -0.4,
                    nn_v_old=0.0,
                    surface="priority",
                    group_ids=np.arange(n_act, dtype=np.int64),
                    entities=rng.normal(size=(n_ent, V9_ENTITY_DIM)).astype(np.float16),
                    target_entities=np.full(n_act, -1, dtype=np.int64),
                    is_v5=True,
                    is_v9=True,
                    num_players=2,
                    game_key=f"v12_g{g_idx}",
                    seat_key=f"v12_g{g_idx}:s0",
                    history=hist,
                    self_deck=rng.normal(size=(V9_DECK_DIM,)).astype(np.float16),
                    opp_belief=rng.integers(0, 2, size=(OPP_SLOTS, V9_BELIEF_DIM)).astype(np.float32),
                    opp_hand_sem_target=rng.normal(size=(OPP_SLOTS, V9_HAND_SEM_DIM)).astype(np.float32),
                    opp_oracle_priv=rng.normal(size=(OPP_SLOTS, V9_ORACLE_PRIV_DIM)).astype(np.float32),
                )
            )
    return samples


def _pack_azr1_record(rec: dict[str, Any]) -> bytes:
    """Pack a single V12 AZR1 binary frame via `replay_buffer.encode_azbin_frame`."""
    return encode_azbin_frame(
        game_id=str(rec["game_id"]),
        grpo_group_id=str(rec.get("grpo_group_id", "")),
        surface=str(rec.get("surface", "priority")),
        seat=int(rec.get("seat", 0)),
        turn=int(rec.get("turn", 4)),
        chosen=int(rec.get("chosen", 0)),
        winner_seat_rel=int(rec.get("winner_seat_rel", 0)),
        elim_rank=int(rec.get("elim_rank", 0)),
        num_players=int(rec.get("num_players", 2)),
        outcome_z=float(rec.get("outcome_z", 1.0)),
        turns_remaining_log=float(rec.get("turns_remaining_log", 0.5)),
        mcts_q=float(rec.get("mcts_q", 0.2)),
        nn_v_old=float(rec.get("nn_v_old", 0.0)),
        searched=bool(rec.get("searched", False)),
        policy_trainable=bool(rec.get("policy_trainable", True)),
        is_teacher=bool(rec.get("is_teacher", False)),
        is_vine_mc=bool(rec.get("is_vine_mc", False)),
        state=np.asarray(rec["state"], dtype=np.float32),
        opponents=np.asarray(rec["opponents"], dtype=np.float32),
        seat_alive=np.asarray(rec["seat_alive"], dtype=np.float32),
        self_deck=np.asarray(rec["self_deck"], dtype=np.float32),
        entities=np.asarray(rec["entities"], dtype=np.float32),
        entity_mask=np.ones(len(rec["entities"]), dtype=np.float32),
        history=np.asarray(rec["history"], dtype=np.float32),
        actions=np.asarray(rec["actions"], dtype=np.float32),
        offsets=np.asarray(rec["offsets"], dtype=np.float32),
        target_seats=np.asarray(rec["target_seats"], dtype=np.int16),
        target_entities=np.asarray(rec["target_entities"], dtype=np.int16),
        group_ids=np.asarray(rec["group_ids"], dtype=np.int16),
        prior_pi=np.asarray(rec["prior_pi"], dtype=np.float32),
        mcts_pi=np.asarray(rec["mcts_pi"], dtype=np.float32) if rec.get("mcts_pi") is not None else None,
    )


def test_v12_model_forward_backward_hl_gauss_and_aux_free_moe() -> None:
    """Verify V12 token-level MoE, HL-Gauss value head, DeepSeek-V3 bias update, and gradient flow."""
    torch.manual_seed(20261213)
    model = build_model(_small_v12_cfg())
    assert isinstance(model, AlphaZeroV5TransformerNet)
    assert model.is_v9 and model.is_v11 and model.is_v12
    assert model.history_len == V12_HISTORY_LEN == 32
    assert model.value_bins == 21
    assert model.hl_gauss_sigma_ratio == pytest.approx(0.75)
    assert model.moe_token_level is True
    assert model.moe_aux_free_bias_lr == pytest.approx(0.005)
    assert model.val_bin_centers.shape == (21,)
    assert float(model.val_bin_centers[0]) == pytest.approx(-1.0)
    assert float(model.val_bin_centers[-1]) == pytest.approx(1.0)
    assert model.moe_expert_bias.shape == (6,)
    assert float(model.moe_expert_bias.abs().max()) == 0.0
    assert all(isinstance(blk, _V11MoETransformerBlock) for blk in model.blocks)

    # Also check arch="v12_frontier" sets V12 defaults automatically
    m_auto = build_model({"arch": "v12_frontier", "hidden_dim": 64, "num_layers": 1, "num_heads": 4})
    assert isinstance(m_auto, AlphaZeroV5TransformerNet)
    assert m_auto.history_len == 32 and m_auto.value_bins == 21 and m_auto.moe_token_level is True

    rng = np.random.default_rng(12001)
    b = _make_v12_batch(rng, bsz=4, h_len=32, n_ent=12, n_act=7)
    out = model.forward_v5(
        global_state=torch.from_numpy(b["global_state"]),
        opponents=torch.from_numpy(b["opponents"]),
        seat_alive=torch.from_numpy(b["seat_alive"]),
        actions=torch.from_numpy(b["actions"]),
        offsets=torch.from_numpy(b["offsets"]),
        entities=torch.from_numpy(b["entities"]),
        entity_mask=torch.from_numpy(b["entity_mask"]),
        target_seats=torch.from_numpy(b["target_seats"]),
        target_entities=torch.from_numpy(b["target_entities"]),
        action_mask=torch.from_numpy(b["action_mask"]),
        self_deck=torch.from_numpy(b["self_deck"]),
        history=torch.from_numpy(b["history"]),
        history_mask=torch.from_numpy(b["history_mask"]),
    )

    assert out["val_bins_logits"].shape == (4, 4, 21)
    assert out["hl_gauss_values"].shape == (4, 4)
    assert out["opp_belief_probs"].shape == (4, 3, V9_BELIEF_DIM)
    assert out["opp_hand_sem"].shape == (4, 3, V9_HAND_SEM_DIM)
    assert out["moe_expert_load"].shape == (6,)
    assert float(out["moe_expert_load"].sum()) == pytest.approx(1.0, abs=1e-5)

    # Dead seats (2, 3 on even 1v1 rows) must have exact zero HL-Gauss value
    assert float(out["hl_gauss_values"].detach()[0, 2:].abs().max()) == 0.0
    assert float(out["hl_gauss_values"].detach()[2, 2:].abs().max()) == 0.0

    # Values must blend 0.5 * win_values + 0.5 * hl_gauss_values[:, 0]
    expected_v = 0.5 * (2.0 * out["seat_win_probs"][:, 0] - 1.0) + 0.5 * out["hl_gauss_values"][:, 0]
    torch.testing.assert_close(out["values"], expected_v, atol=1e-6, rtol=1e-6)

    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all(), f"Non-finite forward output {k}"

    # Verify backward pass populates finite non-zero gradients across val_bins_fc, router, history, and ALL experts
    tgt_bins = hl_gauss_targets(torch.tensor([1.0, -1.0, 0.5, -0.5]), model.val_bin_centers, sigma_ratio=0.75)
    loss = (
        out["logits"].pow(2).mean()
        + out["values"].pow(2).mean()
        + -(tgt_bins * torch.log_softmax(out["val_bins_logits"][:, 0, :], dim=-1)).sum(dim=-1).mean()
        + out["opp_belief_probs"].pow(2).mean()
        + out["opp_hand_sem"].pow(2).mean()
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert model.val_bins_fc.weight.grad is not None and float(model.val_bins_fc.weight.grad.abs().sum()) > 0.0
    assert model.hist_pos_emb.grad is not None and float(model.hist_pos_emb.grad.abs().sum()) > 0.0
    assert model.moe_router_fc2.weight.grad is not None and float(model.moe_router_fc2.weight.grad.abs().sum()) > 0.0
    for idx, blk in enumerate(model.blocks):
        assert isinstance(blk, _V11MoETransformerBlock)
        assert blk.w1.grad is not None and torch.isfinite(blk.w1.grad).all()
        assert blk.w2.grad is not None and torch.isfinite(blk.w2.grad).all()
        assert float(blk.w1.grad.abs().sum()) > 0.0, f"Zero grad on block {idx} expert w1"
    for pname, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}"

    # Verify DeepSeek-V3 bias update direction & clamping, plus constant-shift invariance (unbiased gating weights!)
    model.eval()
    load_vec = torch.tensor([0.05, 0.40, 0.10, 0.30, 0.05, 0.10], dtype=torch.float32)
    updated = model.update_moe_expert_bias(load_vec, lr=0.02, clamp_val=0.5)
    assert updated is not None
    # target_load = 1/6 ~= 0.1667 -> experts 0,2,4,5 increase (+0.02); experts 1,3 decrease (-0.02)
    expected_bias = torch.tensor([0.02, -0.02, 0.02, -0.02, 0.02, 0.02])
    torch.testing.assert_close(model.moe_expert_bias, expected_bias, atol=1e-6, rtol=1e-6)
    for _ in range(40):
        model.update_moe_expert_bias(load_vec, lr=0.05, clamp_val=0.5)
    assert float(model.moe_expert_bias.max()) == pytest.approx(0.5)
    assert float(model.moe_expert_bias.min()) == pytest.approx(-0.5)

    # Constant shift to moe_expert_bias cannot change top-k indices OR unbiased gating weights -> bit-identical output!
    with torch.no_grad():
        model.moe_expert_bias.copy_(torch.tensor([0.1, -0.2, 0.05, -0.1, 0.0, 0.15]))
        enc_a = model.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
            history=torch.from_numpy(b["history"]),
            history_mask=torch.from_numpy(b["history_mask"]),
        )
        model.moe_expert_bias.add_(0.25)
        enc_b = model.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
            history=torch.from_numpy(b["history"]),
            history_mask=torch.from_numpy(b["history_mask"]),
        )
    torch.testing.assert_close(enc_a["seats"], enc_b["seats"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(enc_a["values"], enc_b["values"], atol=1e-6, rtol=1e-6)


def test_v12_hl_gauss_targets_exact_properties() -> None:
    """Verify HL-Gauss exact Gaussian CDF target properties."""
    centers = torch.linspace(-1.0, 1.0, 21)
    ys = torch.tensor([-2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], dtype=torch.float32)
    probs = hl_gauss_targets(ys, centers, sigma_ratio=0.75)
    assert probs.shape == (7, 21)
    assert probs.dtype == torch.float32
    assert torch.isfinite(probs).all()
    assert float(probs.min()) >= 0.0
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(7), atol=1e-6, rtol=1e-6)
    # Clamping beyond support matches endpoints exactly
    torch.testing.assert_close(probs[0], probs[1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(probs[5], probs[6], atol=1e-6, rtol=1e-6)
    # Symmetry at 0.0
    torch.testing.assert_close(probs[3], probs[3].flip(0), atol=1e-6, rtol=1e-6)
    exp_vals = probs @ centers
    assert abs(float(exp_vals[3])) < 1e-6
    # Strictly monotone across [-1, -0.5, 0, 0.5, 1]
    for i in range(1, 5):
        assert float(exp_vals[i]) < float(exp_vals[i + 1])
    # Smaller sigma_ratio concentrates more mass at center bin
    sharp = hl_gauss_targets(torch.tensor([0.0]), centers, sigma_ratio=0.4)[0, 10]
    wide = hl_gauss_targets(torch.tensor([0.0]), centers, sigma_ratio=1.2)[0, 10]
    assert float(sharp) > float(wide)


def test_v12_onnx_export_belief_outputs_and_parity_dynamic_shapes(tmp_path: Path) -> None:
    """Verify V12 ONNX export (with non-zero moe_expert_bias + belief outputs) matches PyTorch < 1e-4 across B/H/E."""
    torch.manual_seed(20261214)
    model = build_model(_small_v12_cfg(hidden_dim=96, num_layers=2, num_heads=4, moe_shared_ffn=96, moe_expert_ffn=64))
    assert isinstance(model, AlphaZeroV5TransformerNet)
    with torch.no_grad():
        model.moe_expert_bias.copy_(torch.tensor([0.18, -0.15, 0.09, -0.12, 0.04, -0.04]))
    model.eval()

    pt_path = tmp_path / "v12_model.pt"
    manifest_path = tmp_path / "v12_model.json"
    model.save_bundle(pt_path, manifest_path, metadata={"arch": "v12_frontier", "iteration": 3})

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["history_len"] == 32
    assert manifest["value_bins"] == 21
    assert manifest["hl_gauss_sigma_ratio"] == pytest.approx(0.75)
    assert manifest["moe_token_level"] is True
    assert manifest["moe_aux_free_bias_lr"] == pytest.approx(0.005)
    assert manifest["has_belief_outputs"] is True

    enc_onnx_path = tmp_path / manifest["encoder_onnx"]
    ptr_onnx_path = tmp_path / manifest["pointer_onnx"]
    assert enc_onnx_path.is_file() and ptr_onnx_path.is_file()

    # Zero hidden/oracle leak in ONNX graph
    om = onnx.load(str(enc_onnx_path))
    init_names = [i.name for i in om.graph.initializer]
    assert not any("oracle" in n.lower() or "priv" in n.lower() or "delta" in n.lower() for n in init_names)

    providers_list: list[list[Any]] = [["CPUExecutionProvider"]]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers_list.append([("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"])

    rng = np.random.default_rng(12002)
    test_cases = [
        (1, 1, True, 4, False),
        (1, 8, False, 10, False),
        (1, 20, False, 14, False),
        (1, 32, False, 24, False),
        (4, 1, True, 6, False),
        (4, 16, False, 12, False),
        (4, 32, False, 20, False),
        (2, 38, False, 1, True),  # H > 32 truncation + empty entities
    ]

    for prov in providers_list:
        enc_sess = ort.InferenceSession(str(enc_onnx_path), providers=prov)
        ptr_sess = ort.InferenceSession(str(ptr_onnx_path), providers=prov)
        assert [o.name for o in enc_sess.get_outputs()] == ENC_OUT_KEYS
        assert "opp_belief_probs" in [o.name for o in enc_sess.get_outputs()]
        assert "opp_hand_sem" in [o.name for o in enc_sess.get_outputs()]

        for bsz, h_len, empty_hist, n_ent, empty_ent in test_cases:
            batch = _make_v12_batch(
                rng, bsz=bsz, h_len=h_len, n_ent=n_ent, n_act=7, masked_empty_hist=empty_hist, masked_empty_ent=empty_ent
            )
            with torch.no_grad():
                pt_out = model.forward_v5(
                    global_state=torch.from_numpy(batch["global_state"]),
                    opponents=torch.from_numpy(batch["opponents"]),
                    seat_alive=torch.from_numpy(batch["seat_alive"]),
                    actions=torch.from_numpy(batch["actions"]),
                    offsets=torch.from_numpy(batch["offsets"]),
                    entities=torch.from_numpy(batch["entities"]),
                    entity_mask=torch.from_numpy(batch["entity_mask"]),
                    target_seats=torch.from_numpy(batch["target_seats"]),
                    target_entities=torch.from_numpy(batch["target_entities"]),
                    action_mask=torch.from_numpy(batch["action_mask"]),
                    self_deck=torch.from_numpy(batch["self_deck"]),
                    history=torch.from_numpy(batch["history"]),
                    history_mask=torch.from_numpy(batch["history_mask"]),
                )
            ort_enc = dict(
                zip(
                    ENC_OUT_KEYS,
                    enc_sess.run(
                        None,
                        {
                            "global_state": batch["global_state"],
                            "opponents": batch["opponents"],
                            "seat_alive": batch["seat_alive"],
                            "self_deck": batch["self_deck"],
                            "entities": batch["entities"],
                            "entity_mask": batch["entity_mask"],
                            "history": batch["history"],
                            "history_mask": batch["history_mask"],
                        },
                    ),
                )
            )
            for k in ENC_OUT_KEYS:
                diff = float(np.max(np.abs(pt_out[k].numpy() - ort_enc[k])))
                assert diff < 1e-4, f"{prov} parity failed on {k} for (B={bsz}, H={h_len}, E={n_ent}): {diff:.2e}"

            ort_logits, ort_next_ar = ptr_sess.run(
                None,
                {
                    "seats": ort_enc["seats"],
                    "table_ctx": ort_enc["table_ctx"],
                    "ent_h": ort_enc["ent_h"],
                    "ent_mean": ort_enc["ent_mean"],
                    "entity_mask": batch["entity_mask"],
                    "ar_ctx": ort_enc["init_ar_ctx"],
                    "actions": batch["actions"],
                    "offsets": batch["offsets"],
                    "target_seats": batch["target_seats"],
                    "target_entities": batch["target_entities"],
                    "action_mask": batch["action_mask"],
                },
            )
            assert float(np.max(np.abs(pt_out["logits"].numpy() - ort_logits))) < 1e-4
            assert float(np.max(np.abs(pt_out["next_ar_ctx"].numpy() - ort_next_ar))) < 1e-4

    # Verify save_bundle -> load_any_checkpoint round-trip (.pt and .json) preserves non-zero bias & V12 config
    for path in (pt_path, manifest_path):
        reloaded, meta = load_any_checkpoint(path, device="cpu")
        assert isinstance(reloaded, AlphaZeroV5TransformerNet)
        assert meta["iteration"] == 3
        assert reloaded.history_len == 32
        assert reloaded.value_bins == 21
        assert reloaded.moe_token_level is True
        torch.testing.assert_close(reloaded.moe_expert_bias, model.moe_expert_bias, atol=0.0, rtol=0.0)
        torch.testing.assert_close(reloaded.val_bin_centers, model.val_bin_centers, atol=0.0, rtol=0.0)


def test_v12_replay_buffer_history32_jsonl_and_azbin(tmp_path: Path) -> None:
    """Verify replay_buffer reads up to 32 history rows from both .jsonl.gz & .azbin.gz while keeping V11 default=8."""
    rng = np.random.default_rng(12003)
    records = []
    for idx, h_len in enumerate((20, 35)):
        n_act = 4
        n_ent = 3
        rec = {
            "game_id": f"g_{idx}",
            "seat": 0,
            "num_players": 2,
            "turn": 6,
            "surface": "priority",
            "state": rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32).tolist(),
            "opponents": rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32).tolist(),
            "seat_alive": [1.0, 1.0, 0.0, 0.0],
            "self_deck": rng.normal(size=(V9_DECK_DIM,)).astype(np.float32).tolist(),
            "entities": rng.normal(size=(n_ent, V9_ENTITY_DIM)).astype(np.float32).tolist(),
            "history": rng.uniform(0.0, 1.0, size=(h_len, V11_HISTORY_DIM)).astype(np.float32).tolist(),
            "actions": rng.normal(size=(n_act, V9_ACTION_DIM)).astype(np.float32).tolist(),
            "offsets": [0.0] * n_act,
            "target_seats": [-1] * n_act,
            "target_entities": [-1] * n_act,
            "group_ids": list(range(n_act)),
            "mcts_pi": [0.25] * n_act,
            "prior_pi": [0.25] * n_act,
            "chosen": 0,
            "searched": True,
            "policy_trainable": True,
            "outcome_z": 1.0,
            "winner_seat_rel": 0,
            "elim_rank": 0,
            "turns_remaining_log": 0.5,
            "mcts_q": 0.2,
            "nn_v_old": 0.0,
        }
        records.append(rec)

    summary_lines = [
        json.dumps({"game_id": f"g_{i}", "natural": True, "winner_seat": 0, "num_players": 2, "turns": 8})
        for i in range(2)
    ]

    dir_jsonl = tmp_path / "jsonl_sp"
    dir_azbin = tmp_path / "azbin_sp"
    dir_jsonl.mkdir()
    dir_azbin.mkdir()
    for d in (dir_jsonl, dir_azbin):
        (d / "games_summary.jsonl").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    with gzip.open(dir_jsonl / "trajectories.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    with gzip.open(dir_azbin / "trajectories.azbin.gz", "wb") as fh:
        for r in records:
            fh.write(_pack_azr1_record(r))

    ds_j32 = load_replay_window([dir_jsonl], history_len=32)
    ds_a32 = load_replay_window([dir_azbin], history_len=32)
    assert len(ds_j32) == len(ds_a32) == 2
    assert [s.history.shape for s in ds_j32.samples] == [(20, 16), (32, 16)]
    assert [s.history.shape for s in ds_a32.samples] == [(20, 16), (32, 16)]
    for sj, sa in zip(ds_j32.samples, ds_a32.samples):
        assert sj.history is not None and sa.history is not None
        np.testing.assert_allclose(sj.history, sa.history, atol=1e-6, rtol=1e-6)

    # Legacy default history_len=8 remains backward compatible
    ds_a8 = load_replay_window([dir_azbin])
    assert [s.history.shape for s in ds_a8.samples] == [(V11_HISTORY_LEN, 16), (V11_HISTORY_LEN, 16)]

    # Collate dynamic max (32) and explicit truncation (16)
    batch_dyn = collate_replay_batch(ds_a32.samples)
    assert tuple(batch_dyn["history"].shape) == (2, 32, 16)
    assert float(batch_dyn["history_mask"][0, :20].sum()) == 20.0
    assert float(batch_dyn["history_mask"][0, 20:].sum()) == 0.0
    assert float(batch_dyn["history_mask"][1].sum()) == 32.0

    batch_cap16 = collate_replay_batch(ds_a32.samples, history_len=16)
    assert tuple(batch_cap16["history"].shape) == (2, 16, 16)
    assert float(batch_cap16["history_mask"].sum()) == 32.0


def test_v12_warm_start_from_synthetic_v11_and_real_iter019(tmp_path: Path) -> None:
    """Verify shape-safe V11 -> V12 warm-start on both synthetic V11 checkpoint and real iter_019.pt."""
    torch.manual_seed(20261215)
    v11_model = build_model(
        _small_v12_cfg(
            history_len=8,
            value_bins=0,
            moe_token_level=False,
            moe_aux_free_bias_lr=0.0,
        )
    )
    assert isinstance(v11_model, AlphaZeroV5TransformerNet)
    v11_pt = tmp_path / "synth_v11.pt"
    v11_json = tmp_path / "synth_v11.json"
    v11_model.save_bundle(v11_pt, v11_json, metadata={"iteration": 19})

    v12_model = build_model(_small_v12_cfg())
    assert isinstance(v12_model, AlphaZeroV5TransformerNet)
    ws = warm_start_model_weights(v12_model, v11_pt)
    assert ws["n_loaded"] > 0
    assert ws["adapted"] == ["hist_pos_emb"]
    assert ws["unused_source"] == []
    expected_skipped = {
        "moe_router_fc1.weight",
        "moe_router_fc1.bias",
        "moe_router_fc2.weight",
        "moe_router_fc2.bias",
        "val_bins_fc.weight",
        "val_bins_fc.bias",
        "val_bin_centers",
    }
    assert expected_skipped.issubset(set(ws["skipped"]))

    # Verify exact bit-for-bit copy of shared trunk & MoE expert weights
    v11_sd = v11_model.state_dict()
    v12_sd = v12_model.state_dict()
    for k in ("self_fc.weight", "win_fc1.weight", "win_fc2.weight", "blocks.0.w1", "blocks.0.w2", "blocks.1.w1", "blocks.1.b2"):
        torch.testing.assert_close(v12_sd[k], v11_sd[k], atol=0.0, rtol=0.0)
    torch.testing.assert_close(v12_sd["hist_pos_emb"][:8], v11_sd["hist_pos_emb"], atol=0.0, rtol=0.0)
    assert float(v12_sd["hist_pos_emb"][8:].abs().max()) == 0.0
    assert float(v12_model.moe_expert_bias.abs().max()) == 0.0

    # Real downloaded V11 iter_019.pt warm-start test (if staged locally on server)
    candidate_paths = [
        Path("/tmp/v12_verify/iter_019.pt"),
        Path.home() / "work/v12_run/init_v11_iter019.pt",
        Path.home() / "work/v11_run/run_v10/checkpoints/iter_019.pt",
    ]
    real_ckpt = next((p for p in candidate_paths if p.is_file()), None)
    if real_ckpt is not None:
        v12_cfg = json.loads((REPO_ROOT / "configs/pioneer_v12_frontier.json").read_text(encoding="utf-8"))
        full_v12 = build_model(v12_cfg["model"])
        assert isinstance(full_v12, AlphaZeroV5TransformerNet)
        real_ws = warm_start_model_weights(full_v12, real_ckpt)
        assert real_ws["n_loaded"] == 174
        assert real_ws["adapted"] == ["hist_pos_emb"]
        assert real_ws["unused_source"] == []
        assert float(full_v12.hist_pos_emb.detach()[:8].abs().max()) > 0.0
        assert float(full_v12.hist_pos_emb.detach()[8:].abs().max()) == 0.0
        full_v12.eval()
        real_json = tmp_path / "real_v12.json"
        full_v12.export_onnx_v5(real_json)
        rng = np.random.default_rng(1919)
        batch = _make_v12_batch(rng, bsz=2, h_len=24, n_ent=10, n_act=5)
        with torch.no_grad():
            pt_out = full_v12.encode_v5(
                torch.from_numpy(batch["global_state"]),
                torch.from_numpy(batch["opponents"]),
                torch.from_numpy(batch["seat_alive"]),
                torch.from_numpy(batch["entities"]),
                torch.from_numpy(batch["entity_mask"]),
                self_deck=torch.from_numpy(batch["self_deck"]),
                history=torch.from_numpy(batch["history"]),
                history_mask=torch.from_numpy(batch["history_mask"]),
            )
        sess = ort.InferenceSession(str(tmp_path / "real_v12_encoder.onnx"), providers=["CPUExecutionProvider"])
        ort_outs = sess.run(
            None,
            {
                "global_state": batch["global_state"],
                "opponents": batch["opponents"],
                "seat_alive": batch["seat_alive"],
                "self_deck": batch["self_deck"],
                "entities": batch["entities"],
                "entity_mask": batch["entity_mask"],
                "history": batch["history"],
                "history_mask": batch["history_mask"],
            },
        )
        for k, ov in zip(ENC_OUT_KEYS, ort_outs):
            assert float(np.max(np.abs(pt_out[k].numpy() - ov))) < 1e-4


def test_v12_muon_optimizer_hl_gauss_loss_and_aux_free_moe_training() -> None:
    """Verify Muon NS5 orthogonality, param partitioning, HL-Gauss loss, bias controller, and symmetric KL."""
    # 1. Newton-Schulz 5-step quintic polar factor compresses singular values tightly near 1.0 (2D & 3D MoE)
    torch.manual_seed(12004)
    g2d = torch.randn(16, 32)
    o2d = _zeropower_via_newtonschulz5(g2d, steps=5)
    assert o2d.shape == (16, 32) and torch.isfinite(o2d).all()
    sv2d = torch.linalg.svdvals(o2d)
    assert float(sv2d.min()) > 0.60 and float(sv2d.max()) < 1.35
    assert float(sv2d.max() / sv2d.min()) < 1.8

    g3d = torch.randn(6, 24, 32)
    o3d = _zeropower_via_newtonschulz5(g3d, steps=5)
    assert o3d.shape == (6, 24, 32) and torch.isfinite(o3d).all()
    sv3d = torch.linalg.svdvals(o3d)
    assert float(sv3d.min()) > 0.60 and float(sv3d.max()) < 1.35
    assert float((sv3d.max(dim=-1).values / sv3d.min(dim=-1).values).max()) < 1.8

    # Zero-gradient stability via eps guard
    z_out = _zeropower_via_newtonschulz5(torch.zeros(8, 8), steps=5)
    assert torch.isfinite(z_out).all() and float(z_out.abs().max()) == 0.0

    # 2. Symmetric KL exactness
    cur_lp = torch.log_softmax(torch.tensor([[1.2, -0.3, 0.4, -1.0]]), dim=-1)
    ref_lp = torch.log_softmax(torch.tensor([[0.1, 0.5, -0.2, 0.2]]), dim=-1)
    amask = torch.tensor([[True, True, True, False]])
    kl_fwd = compute_policy_kl(cur_lp, ref_lp, amask, mode="forward")
    kl_rev = compute_policy_kl(cur_lp, ref_lp, amask, mode="reverse")
    kl_sym = compute_policy_kl(cur_lp, ref_lp, amask, mode="symmetric")
    torch.testing.assert_close(kl_sym, 0.5 * (kl_fwd + kl_rev), atol=1e-6, rtol=1e-6)

    # 3. Parameter-group partitioning in build_optimizer(optimizer="muon")
    model = build_model(_small_v12_cfg())
    assert isinstance(model, AlphaZeroV5TransformerNet)
    opt, opt_name = build_optimizer(
        model,
        {"optimizer": "muon", "muon_lr": 0.002, "muon_momentum": 0.95, "muon_ns_steps": 5},
        lr=2e-4,
        weight_decay=1e-3,
        value_lr_scale=0.25,
        value_weight_decay=0.04,
    )
    assert opt_name == "muon" and isinstance(opt, Muon)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") is True for p in g["params"]}
    adam_ids = {id(p) for g in opt.param_groups if g.get("use_muon") is False for p in g["params"]}
    assert not (muon_ids & adam_ids)
    # Transformer QKV / MoE w1,w2 go to Muon; LayerNorm, embeddings, router, b1/b2, val_bins_fc, oracle go to AdamW
    assert id(model.blocks[0].qkv.weight) in muon_ids
    assert id(model.blocks[0].w1) in muon_ids
    assert id(model.blocks[0].w2) in muon_ids
    assert id(model.blocks[0].b1) in adam_ids
    assert id(model.blocks[0].attn_ln.weight) in adam_ids
    assert id(model.hist_pos_emb) in adam_ids
    assert id(model.moe_router_fc1.weight) in adam_ids
    assert id(model.val_bins_fc.weight) in adam_ids
    assert id(model.win_fc2.weight) in adam_ids

    # 4. Full train_alphazero_step with Muon + HL-Gauss + DeepSeek-V3 bias update + symmetric ref KL + EMA
    ref_model = build_model(_small_v12_cfg())
    ref_model.load_state_dict(model.state_dict())
    ds = AlphaZeroReplayDataset(_make_replay_samples(n_games=12, h_len=24, seed=12005))
    val_bins_before = model.val_bins_fc.weight.detach().clone()

    rep = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "optimizer": "muon",
            "lr": 2e-4,
            "muon_lr": 1.5e-3,
            "muon_momentum": 0.95,
            "muon_ns_steps": 5,
            "epochs": 2,
            "batch_size": 8,
            "hl_gauss_value_weight": 0.5,
            "hl_gauss_sigma_ratio": 0.75,
            "moe_aux_free_bias_lr": 0.01,
            "moe_aux_loss_weight": 0.0,
            "ref_kl_mode": "symmetric",
            "ref_kl_weight": 0.04,
            "ema_decay": 0.99,
            "val_frac": 0.25,
            "val_min_games": 2,
        },
        device="cpu",
        seed=20261216,
        ref_model=ref_model,
    )
    assert rep["optimizer"] == "muon"
    assert np.isfinite(rep["final"]["loss"])
    assert rep["final"]["hl_gauss_loss"] > 0.0
    assert rep["final"]["brier"] > 0.0
    assert rep["final"]["moe_bias_max"] > 0.0
    assert rep["validation"]["val_hl_gauss_loss"] > 0.0
    assert rep["validation"]["val_brier"] > 0.0
    assert float((model.val_bins_fc.weight.detach() - val_bins_before).abs().max()) > 0.0
    for pname, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter {pname} after Muon training"


def test_v12_magnet_ref_kl_source_cli_plumbing_and_warm_start_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Magnet ref_kl_source, V12 CLI flag plumbing (SHA never in eval), and warm-start phase-loop."""
    # 1. Magnet periodic anchor resolution + fallback
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for it_k in (0, 1, 2, 4, 8):
        (ckpt_dir / f"iter_{it_k:03d}.pt").write_bytes(b"PT")
    tr_mag = {"ref_kl_source": "magnet", "magnet_update_iters": 4}
    for it_i in (1, 2, 3, 4):
        assert phase_runner.resolve_ref_model_path(it_i, ckpt_dir, {}, tr_mag) == ckpt_dir / "iter_000.pt"
    for it_i in (5, 6, 7, 8):
        assert phase_runner.resolve_ref_model_path(it_i, ckpt_dir, {}, tr_mag) == ckpt_dir / "iter_004.pt"
    for it_i in (9, 10, 11, 12):
        assert phase_runner.resolve_ref_model_path(it_i, ckpt_dir, {}, tr_mag) == ckpt_dir / "iter_008.pt"
    # Missing iter_004 -> falls back downward to iter_002
    (ckpt_dir / "iter_004.pt").unlink()
    assert phase_runner.resolve_ref_model_path(6, ckpt_dir, {}, tr_mag) == ckpt_dir / "iter_002.pt"

    # 2. Direct selfplay & eval command builders + strict SHA exclusion from eval
    cfg = json.loads((REPO_ROOT / "configs/pioneer_v12_frontier.json").read_text(encoding="utf-8"))
    train_d = list(cfg["decks"]["train"][:2])
    dev_d = list(cfg["decks"]["dev"][:2])

    sp_cmd = phase_runner.build_phase_selfplay_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/card-data.json"),
        decks_dir=Path("/tmp/decks"),
        decks=train_d,
        model_path=Path("/tmp/model.json"),
        out_dir=Path("/tmp/sp"),
        searchless_games=8,
        mcts_games=4,
        traj_format="azbin",
        ort_device="auto",
        ort_batch_size=32,
        belief_determinize=True,
        belief_det_candidates=4,
        belief_det_temp=0.5,
        mcts_sha_jitter=0.25,
        mcts_leaf_batch=4,
    )
    assert "--belief-determinize" in sp_cmd
    assert sp_cmd[sp_cmd.index("--belief-det-candidates") + 1] == "4"
    assert sp_cmd[sp_cmd.index("--belief-det-temp") + 1] == "0.5"
    assert sp_cmd[sp_cmd.index("--mcts-sha-jitter") + 1] == "0.25"
    assert sp_cmd[sp_cmd.index("--mcts-leaf-batch") + 1] == "4"

    ev_cmd = phase_runner.build_phase_eval_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/card-data.json"),
        decks_dir=Path("/tmp/decks"),
        eval_decks=dev_d,
        opp_decks=train_d,
        candidate=Path("/tmp/cand.json"),
        baseline="phase_ai",
        out_dir=Path("/tmp/ev"),
        ort_device="auto",
        ort_batch_size=32,
        belief_determinize=True,
        belief_det_candidates=4,
        belief_det_temp=0.5,
        mcts_leaf_batch=4,
    )
    assert "--belief-determinize" in ev_cmd
    assert ev_cmd[ev_cmd.index("--belief-det-candidates") + 1] == "4"
    assert ev_cmd[ev_cmd.index("--belief-det-temp") + 1] == "0.5"
    assert ev_cmd[ev_cmd.index("--mcts-leaf-batch") + 1] == "4"
    assert "--mcts-sha-jitter" not in ev_cmd

    # Explicit belief_det_temp=0.0 (Rust deterministic argmax mode) must NOT be dropped!
    ev_argmax_cmd = phase_runner.build_phase_eval_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/card-data.json"),
        decks_dir=Path("/tmp/decks"),
        eval_decks=dev_d,
        opp_decks=train_d,
        candidate=Path("/tmp/cand.json"),
        baseline="phase_ai",
        out_dir=Path("/tmp/ev_argmax"),
        belief_determinize=True,
        belief_det_candidates=4,
        belief_det_temp=0.0,
    )
    assert "--belief-det-temp" in ev_argmax_cmd
    assert ev_argmax_cmd[ev_argmax_cmd.index("--belief-det-temp") + 1] == "0.0"

    # 3. run_phase_selfplay & run_phase_eval auto-plumb from configs/pioneer_v12_frontier.json
    captured: list[tuple[str, list[str]]] = []

    def _fake_subproc(cmd: list[str], *, env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
        captured.append((label, list(cmd)))
        out_flag = "--out-dir" if "--out-dir" in cmd else "--out"
        out_dir = Path(cmd[cmd.index(out_flag) + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        if label == "phase-selfplay":
            (out_dir / "games_summary.jsonl").write_text(
                json.dumps({"game_id": "g0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8"
            )
            (out_dir / "done.json").write_text(json.dumps({"total_games": 4, "natural_games": 4}), encoding="utf-8")
        else:
            (out_dir / "arena_summary.json").write_text(
                json.dumps({"h2h_cand_win_rate": 0.6, "total_legs": 4, "natural_legs": 4}), encoding="utf-8"
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    fake_bin = tmp_path / "phase-az"
    fake_bin.write_bytes(b"ELF")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")
    fake_model = tmp_path / "m.json"
    fake_model.write_text(json.dumps({"encoder_onnx": "m_encoder.onnx", "pointer_onnx": "m_pointer.onnx"}), encoding="utf-8")
    (tmp_path / "m_encoder.onnx").write_bytes(b"ONNX")
    (tmp_path / "m_pointer.onnx").write_bytes(b"ONNX")

    monkeypatch.setattr(phase_runner, "_run_phase_subprocess", _fake_subproc)
    monkeypatch.setattr(phase_runner, "find_ort_dylib", lambda *_a, **_kw: None)

    phase_runner.run_phase_selfplay(
        decks=train_d,
        model_path=fake_model,
        out_dir=tmp_path / "sp_auto",
        searchless_games=4,
        mcts_games=2,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=REPO_ROOT / "decks/pioneer",
        cfg=cfg,
    )
    phase_runner.run_phase_eval(
        eval_decks=dev_d,
        opp_decks=train_d,
        candidate=fake_model,
        baseline="phase_ai",
        out_dir=tmp_path / "ev_auto",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=REPO_ROOT / "decks/pioneer",
        cfg=cfg,
        eval_split="dev",
    )
    assert len(captured) == 2
    sp_lbl, sp_auto_cmd = captured[0]
    ev_lbl, ev_auto_cmd = captured[1]
    assert sp_lbl == "phase-selfplay" and "--belief-determinize" in sp_auto_cmd and "--mcts-sha-jitter" in sp_auto_cmd
    assert sp_auto_cmd[sp_auto_cmd.index("--mcts-leaf-batch") + 1] == "4"
    assert ev_lbl == "phase-eval" and "--belief-determinize" in ev_auto_cmd and "--mcts-sha-jitter" not in ev_auto_cmd
    assert ev_auto_cmd[ev_auto_cmd.index("--mcts-leaf-batch") + 1] == "4"

    # 4. Warm-start orchestration in run_phase_v10_loop (skips Stage 0A, exports iter_000 V12, runs Dev MCTS + Searchless)
    small_v11 = build_model(_small_v12_cfg(history_len=8, value_bins=0, moe_token_level=False, moe_aux_free_bias_lr=0.0))
    init_v11_pt = tmp_path / "init_v11.pt"
    init_v11_json = tmp_path / "init_v11.json"
    small_v11.save_bundle(init_v11_pt, init_v11_json, metadata={"iteration": 19})

    loop_cfg = json.loads((REPO_ROOT / "configs/pioneer_v12_frontier.json").read_text(encoding="utf-8"))
    loop_cfg["model"] = _small_v12_cfg()
    loop_cfg["iterations"] = 0  # run warm-start + baseline Dev Arenas only
    loop_cfg_path = tmp_path / "v12_loop_cfg.json"
    loop_cfg_path.write_text(json.dumps(loop_cfg), encoding="utf-8")

    teacher_called = False

    def _fail_teacher(*_a: Any, **_kw: Any) -> dict[str, Any]:
        nonlocal teacher_called
        teacher_called = True
        raise AssertionError("Stage 0A teacher collection must be skipped when init_checkpoint is provided")

    eval_calls: list[dict[str, Any]] = []

    def _fake_eval(**kw: Any) -> dict[str, Any]:
        eval_calls.append(dict(kw))
        return {"h2h_cand_win_rate": 0.65, "natural_legs": 4, "total_legs": 4, "mcnemar_p": 0.5}

    monkeypatch.setattr(phase_runner, "run_phase_teacher", _fail_teacher)
    monkeypatch.setattr(phase_runner, "run_phase_eval", _fake_eval)

    run_dir = tmp_path / "v12_loop_run"
    st = phase_runner.run_phase_v10_loop(
        config_path=loop_cfg_path,
        run_dir=run_dir,
        init_checkpoint=init_v11_pt,
        iterations=0,
        device="cpu",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=REPO_ROOT / "decks/pioneer",
    )
    assert not teacher_called
    assert (run_dir / "checkpoints/iter_000.pt").is_file()
    assert (run_dir / "checkpoints/iter_000.json").is_file()
    assert (run_dir / "checkpoints/iter_000_encoder.onnx").is_file()
    assert (run_dir / "checkpoints/iter_000_pointer.onnx").is_file()
    man0 = json.loads((run_dir / "checkpoints/iter_000.json").read_text(encoding="utf-8"))
    assert man0["history_len"] == 32 and man0["value_bins"] == 21 and man0["moe_token_level"] is True
    assert "warm_start_report" in st and st["warm_start_report"]["adapted"] == ["hist_pos_emb"]
    # Ran BOTH 0-sim searchless and MCTS baseline Dev Arenas with V12 belief_determinize + leaf_batch=4
    assert len(eval_calls) == 2
    assert {c["mcts_sims"] for c in eval_calls} == {0, 160}
    for c in eval_calls:
        assert c["belief_determinize"] is True
        assert c["belief_det_candidates"] == 4
        assert c["mcts_leaf_batch"] == 4
        assert "mcts_sha_jitter" not in c


def test_v12_frontier_config_deck_split_isolation_and_schema() -> None:
    """Verify configs/pioneer_v12_frontier.json strict 0-overlap deck splits and all V12 frontier settings."""
    v12_path = REPO_ROOT / "configs/pioneer_v12_frontier.json"
    v11_path = REPO_ROOT / "configs/pioneer_v11_general.json"
    assert v12_path.is_file()
    cfg = json.loads(v12_path.read_text(encoding="utf-8"))
    cfg_v11 = json.loads(v11_path.read_text(encoding="utf-8"))

    # Strict deck split isolation & exact match with V11 Pioneer splits
    phase_runner.validate_deck_split_isolation(cfg)
    train_d = set(cfg["decks"]["train"])
    dev_d = set(cfg["decks"]["dev"])
    transfer_d = set(cfg["decks"]["transfer"])
    assert len(train_d) == 10 and len(dev_d) == 2 and len(transfer_d) == 4
    assert not (train_d & dev_d) and not (train_d & transfer_d) and not (dev_d & transfer_d)
    assert cfg["decks"] == cfg_v11["decks"]

    deck_dir = REPO_ROOT / cfg["game"]["deck_dir"]
    for name in (*cfg["decks"]["train"], *cfg["decks"]["dev"], *cfg["decks"]["transfer"]):
        assert (deck_dir / f"{name}.dck").is_file(), f"Missing Pioneer deck file: {name}.dck"

    # V12 Model keys
    m = cfg["model"]
    assert m["history_len"] == 32 and m["history_dim"] == 16
    assert m["value_bins"] == 21 and m["hl_gauss_sigma_ratio"] == pytest.approx(0.75)
    assert m["moe_token_level"] is True and m["moe_aux_free_bias_lr"] == pytest.approx(0.001)
    assert m["moe_num_experts"] == 6 and m["moe_top_k"] == 2

    # V12 Training keys
    tr = cfg["training"]
    assert tr["optimizer"] == "muon"
    assert tr["muon_lr"] == pytest.approx(0.0003)
    assert tr["muon_momentum"] == pytest.approx(0.95)
    assert tr["moe_aux_free_bias_lr"] == pytest.approx(0.001)
    assert tr["moe_aux_loss_weight"] == pytest.approx(0.0)
    assert tr["ref_kl_source"] == "magnet"
    assert tr["magnet_update_iters"] == 4
    assert tr["ref_kl_mode"] == "forward"
    assert tr["ref_kl_weight"] == pytest.approx(0.08)
    assert tr["hl_gauss_value_weight"] == pytest.approx(0.35)
    assert tr["oracle_min_gain"] == pytest.approx(0.004)

    # V12 Search/Engine/Arena keys (SHA jitter strictly train-only!)
    for sec_name in ("engine", "selfplay", "mcts"):
        sec = cfg[sec_name]
        assert sec["belief_determinize"] is True
        assert sec["belief_det_candidates"] == 4
        assert sec["belief_det_temp"] == pytest.approx(0.5)
        assert sec["mcts_sha_jitter"] == pytest.approx(0.25)
        assert sec["mcts_leaf_batch"] == 4
    for sec_name in ("eval_mcts", "arena"):
        sec = cfg[sec_name]
        assert sec["belief_determinize"] is True
        assert sec["belief_det_candidates"] == 4
        assert sec["belief_det_temp"] == pytest.approx(0.5)
        assert sec["mcts_leaf_batch"] == 4
        assert "mcts_sha_jitter" not in sec

    assert cfg["engine"]["traj_format"] == "azbin"
    assert cfg["engine"]["ort_device"] == "auto"
    assert cfg["engine"]["ort_batch_size"] == 32
    assert cfg["arena"]["eval_workers"] == 10
    assert cfg["arena"]["eval_vs_champion"] is True
    assert cfg["iterations"] == 36
    assert cfg["cluster"]["release_tag"] == "pioneer-v12-1-stable"

    # Full-size V12 model builds cleanly
    full_m = build_model(cfg["model"])
    assert isinstance(full_m, AlphaZeroV5TransformerNet)
    assert full_m.d_model == 320 and full_m.history_len == 32 and full_m.value_bins == 21 and full_m.moe_token_level
def test_v12_1_muon_lr_sqrt_scaling_and_val_bins_param_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Muon uses sqrt(lr_scale) under auto_batch_size and val_bins_fc gets value LR/WD scaling."""
    torch.manual_seed(12101)
    model = build_model(_small_v12_cfg())
    assert isinstance(model, AlphaZeroV5TransformerNet)
    assert model.val_bins_fc is not None

    # 1. Direct build_optimizer checks: Muon sqrt(lr_scale) & val_bins_fc LR/WD scaling
    lr_scale = 2.0
    base_lr = 1.2e-4
    scaled_lr = base_lr * lr_scale
    raw_muon_lr = 3e-4
    val_lr_scale = 0.25
    val_wd = 0.04
    opt, opt_name = build_optimizer(
        model,
        {"optimizer": "muon", "muon_lr": raw_muon_lr, "muon_momentum": 0.95, "muon_ns_steps": 5},
        lr=scaled_lr,
        weight_decay=1e-3,
        value_lr_scale=val_lr_scale,
        value_weight_decay=val_wd,
        lr_scale=lr_scale,
    )
    assert opt_name == "muon" and isinstance(opt, Muon)
    muon_groups = [g for g in opt.param_groups if g.get("use_muon") is True]
    assert len(muon_groups) == 1
    assert muon_groups[0]["lr"] == pytest.approx(raw_muon_lr * math.sqrt(lr_scale), rel=1e-6)
    assert muon_groups[0]["lr"] < raw_muon_lr * lr_scale  # strictly less than linear doubling!

    # Fallback when muon_lr omitted: also scales base_lr with sqrt(lr_scale), not linear lr_scale
    opt_fb, _ = build_optimizer(
        model,
        {"optimizer": "muon"},
        lr=4e-4,
        weight_decay=1e-3,
        value_lr_scale=val_lr_scale,
        value_weight_decay=val_wd,
        lr_scale=2.0,
    )
    fb_muon_lr = [g["lr"] for g in opt_fb.param_groups if g.get("use_muon") is True][0]
    assert fb_muon_lr == pytest.approx(max(2e-4 * math.sqrt(2.0) * 10.0, 2e-3), rel=1e-6)

    # Verify val_bins_fc.weight & bias receive value_lr_scale & value_weight_decay under BOTH Muon and AdamW
    for check_opt in (
        opt,
        build_optimizer(
            model,
            {"optimizer": "adamw"},
            lr=scaled_lr,
            weight_decay=1e-3,
            value_lr_scale=val_lr_scale,
            value_weight_decay=val_wd,
            lr_scale=lr_scale,
        )[0],
    ):
        w_grp = [g for g in check_opt.param_groups if any(p is model.val_bins_fc.weight for p in g["params"])]
        b_grp = [g for g in check_opt.param_groups if any(p is model.val_bins_fc.bias for p in g["params"])]
        assert len(w_grp) == 1 and len(b_grp) == 1
        assert w_grp[0].get("use_muon", False) is False
        assert b_grp[0].get("use_muon", False) is False
        assert w_grp[0]["lr"] == pytest.approx(scaled_lr * val_lr_scale, rel=1e-6)
        assert w_grp[0]["weight_decay"] == pytest.approx(val_wd, rel=1e-6)
        assert b_grp[0]["lr"] == pytest.approx(scaled_lr * val_lr_scale, rel=1e-6)
        assert b_grp[0]["weight_decay"] == pytest.approx(0.0, abs=1e-12)

    # 2. End-to-end train_alphazero_step under auto_batch_size + auto_scale_lr_with_batch_size
    monkeypatch.setattr(train_mod, "auto_tune_train_batch_size", lambda dev, req_bs, is_v5=False: req_bs * 2)
    ds = AlphaZeroReplayDataset(_make_replay_samples(n_games=12, h_len=16, seed=12102))
    rep = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={
            "optimizer": "muon",
            "lr": base_lr,
            "muon_lr": raw_muon_lr,
            "muon_momentum": 0.95,
            "muon_ns_steps": 5,
            "epochs": 1,
            "batch_size": 8,
            "auto_batch_size": True,
            "auto_scale_lr_with_batch_size": True,
            "value_lr_scale": val_lr_scale,
            "value_weight_decay": val_wd,
            "hl_gauss_value_weight": 0.35,
            "moe_aux_free_bias_lr": 0.001,
            "val_frac": 0.25,
            "val_min_games": 2,
        },
        device="cpu",
        seed=12103,
    )
    assert rep["batch_size"] == 16
    assert rep["lr_scale"] == pytest.approx(2.0)
    assert rep["lr"] == pytest.approx(scaled_lr, rel=1e-5)
    assert rep["muon_lr"] == pytest.approx(raw_muon_lr * math.sqrt(2.0), rel=1e-4)


def test_v12_1_moe_expert_bias_zero_centered_no_clamp_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero-centered aux-free MoE bias never drifts collectively into +-0.5 clamp on uniform/near-uniform load."""
    # Case A: Exact uniform load [1/E]*E over many steps -> bias stays strictly 0.0
    torch.manual_seed(12104)
    model_u = build_model(_small_v12_cfg(moe_aux_free_bias_lr=0.01))
    assert isinstance(model_u, AlphaZeroV5TransformerNet)
    orig_fwd_u = model_u.forward_v5

    def _uniform_load_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        out = orig_fwd_u(*args, **kwargs)
        out["moe_expert_load"] = torch.full_like(model_u.moe_expert_bias, 1.0 / float(model_u.moe_num_experts))
        return out

    monkeypatch.setattr(model_u, "forward_v5", _uniform_load_fwd)
    ds = AlphaZeroReplayDataset(_make_replay_samples(n_games=12, h_len=16, seed=12105))
    rep_u = train_alphazero_step(
        model=model_u,
        dataset=ds,
        train_cfg={
            "optimizer": "muon",
            "lr": 1e-4,
            "muon_lr": 3e-4,
            "epochs": 4,
            "batch_size": 4,
            "moe_aux_free_bias_lr": 0.01,
            "moe_aux_loss_weight": 0.0,
            "ema_decay": 0.99,
            "val_frac": 0.25,
            "val_min_games": 2,
        },
        device="cpu",
        seed=12106,
    )
    assert float(model_u.moe_expert_bias.abs().max().item()) == pytest.approx(0.0, abs=1e-7)
    assert abs(float(model_u.moe_expert_bias.mean().item())) < 1e-7
    assert abs(float(rep_u["final"]["moe_bias_mean"])) < 1e-6

    # Case B: Pre-drifted checkpoint (like iter_005.pt with mean=+0.1333) + skewed-sign near-uniform load
    # (5 experts slightly below 1/6, 1 slightly above -> sign() sums to +4 every step; without zero-centering
    # 5/6 experts would rapidly saturate +0.50!). Zero-centering immediately cancels mean drift & keeps EMA synced.
    torch.manual_seed(12107)
    model_d = build_model(_small_v12_cfg(moe_aux_free_bias_lr=0.005))
    assert isinstance(model_d, AlphaZeroV5TransformerNet)
    with torch.no_grad():
        model_d.moe_expert_bias.copy_(torch.tensor([0.05, 0.10, 0.15, 0.18, 0.20, 0.12], dtype=torch.float32))
    assert float(model_d.moe_expert_bias.mean().item()) > 0.13
    orig_fwd_d = model_d.forward_v5
    step_counter = {"n": 0}

    def _near_uniform_load_fwd(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        out = orig_fwd_d(*args, **kwargs)
        # Rotate which single expert is slightly above 1/6 so average load is uniform but every step has sign sum +4
        k = step_counter["n"] % model_d.moe_num_experts
        step_counter["n"] += 1
        load = torch.full_like(model_d.moe_expert_bias, (1.0 - 0.171) / float(model_d.moe_num_experts - 1))
        load[k] = 0.171
        out["moe_expert_load"] = load
        return out

    monkeypatch.setattr(model_d, "forward_v5", _near_uniform_load_fwd)
    rep_d = train_alphazero_step(
        model=model_d,
        dataset=ds,
        train_cfg={
            "optimizer": "muon",
            "lr": 1e-4,
            "muon_lr": 3e-4,
            "epochs": 6,
            "batch_size": 4,
            "moe_aux_free_bias_lr": 0.02,
            "moe_aux_loss_weight": 0.0,
            "ema_decay": 0.99,
            "val_frac": 0.25,
            "val_min_games": 2,
        },
        device="cpu",
        seed=12108,
    )
    assert step_counter["n"] >= 20
    assert abs(float(model_d.moe_expert_bias.mean().item())) < 1e-6
    assert abs(float(rep_d["final"]["moe_bias_mean"])) < 1e-5
    # Without zero-centering, +0.02 * (4/6) * 20 = +0.27 mean drift on top of +0.133 -> clamp 0.50!
    assert float(model_d.moe_expert_bias.abs().max().item()) < 0.20


def test_v12_1_dev_arena_vs_champion_eligible_from_iter_000(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warm-started champion_iter==0 runs dev_arena_vs_champion on the first eval iter (prev_champ_iter >= 0)."""
    torch.manual_seed(12109)
    seed_model = build_model(_small_v12_cfg(moe_aux_free_bias_lr=0.001))
    assert isinstance(seed_model, AlphaZeroV5TransformerNet)
    init_v12_pt = tmp_path / "init_v12_iter005.pt"
    init_v12_json = tmp_path / "init_v12_iter005.json"
    seed_model.save_bundle(init_v12_pt, init_v12_json, metadata={"iteration": 5})

    cfg = json.loads((REPO_ROOT / "configs/pioneer_v12_frontier.json").read_text(encoding="utf-8"))
    cfg["model"] = _small_v12_cfg(moe_aux_free_bias_lr=0.001)
    cfg["iterations"] = 1
    cfg["arena"]["eval_every"] = 1
    cfg["arena"]["eval_vs_champion"] = True
    cfg["arena"]["champion_pairs_per_deck"] = 4
    cfg["arena"]["eval_searchless_vs_phase_ai"] = False
    cfg["arena"]["eval_vs_phase_ai"] = True
    cfg["selfplay"]["searchless_games"] = 4
    cfg["selfplay"]["mcts_games"] = 2
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 4
    cfg_path = tmp_path / "v12_1_champ_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    fake_bin = tmp_path / "phase-az"
    fake_bin.write_bytes(b"ELF")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")

    def _fake_sp(**kw: Any) -> dict[str, Any]:
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "g0", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8"
        )
        return {"total_games": 6, "natural_games": 6, "searchless_games": 4, "mcts_games": 2, "mcts_sims": 16}

    def _fake_load_replay(*_a: Any, **_kw: Any) -> AlphaZeroReplayDataset:
        return AlphaZeroReplayDataset(_make_replay_samples(n_games=8, h_len=16, seed=12110))

    def _fake_train(model: AlphaZeroV5TransformerNet, *_a: Any, **_kw: Any) -> dict[str, Any]:
        with torch.no_grad():
            model.self_fc.bias.add_(1e-3)
        return {
            "arch": model.model_format,
            "optimizer": "muon",
            "lr": 1.2e-4,
            "muon_lr": 3e-4,
            "lr_scale": 1.0,
            "final": {"loss": 1.0, "policy_loss": 0.5, "value_loss": 0.5, "hl_gauss_loss": 1.2, "moe_bias_mean": 0.0},
            "validation": {"val_hl_gauss_loss": 1.2, "val_brier": 0.12},
        }

    eval_calls: list[dict[str, Any]] = []

    def _fake_eval(**kw: Any) -> dict[str, Any]:
        out_name = Path(kw["out_dir"]).name
        baseline = str(kw["baseline"])
        baseline_meta = None
        if baseline != "phase_ai":
            base_pt = Path(baseline).with_suffix(".pt")
            if base_pt.is_file():
                baseline_meta = torch.load(base_pt, map_location="cpu", weights_only=True).get("metadata")
        eval_calls.append(
            {
                "out_dir_name": out_name,
                "candidate": str(kw["candidate"]),
                "baseline": baseline,
                "baseline_meta": baseline_meta,
                "pairs_per_deck": kw["pairs_per_deck"],
            }
        )
        if out_name == "dev_arena_vs_champion":
            return {"h2h_cand_win_rate": 0.625, "natural_legs": 8, "total_legs": 8, "mcnemar_p": 0.5}
        if baseline == "phase_ai" and len(eval_calls) == 1:
            return {"h2h_cand_win_rate": 0.50, "natural_legs": 8, "total_legs": 8, "mcnemar_p": 1.0}
        return {"h2h_cand_win_rate": 0.60, "natural_legs": 8, "total_legs": 8, "mcnemar_p": 0.5}

    monkeypatch.setattr(phase_runner, "run_phase_selfplay", _fake_sp)
    monkeypatch.setattr(phase_runner, "run_phase_eval", _fake_eval)
    monkeypatch.setattr(replay_mod, "load_replay_window", _fake_load_replay)
    monkeypatch.setattr(train_mod, "train_alphazero_step", _fake_train)
    monkeypatch.setattr(train_mod, "save_training_report", lambda *_a, **_kw: None)
    monkeypatch.setattr(phase_runner, "_maybe_pack_studio_zip", lambda *_a, **_kw: None)
    monkeypatch.setattr(phase_runner, "_sync_phase_iter_to_release", lambda *_a, **_kw: [])

    run_dir = tmp_path / "v12_1_champ_run"
    st = phase_runner.run_phase_v10_loop(
        config_path=cfg_path,
        run_dir=run_dir,
        init_checkpoint=init_v12_pt,
        iterations=1,
        workers=4,
        device="cpu",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=REPO_ROOT / "decks/pioneer",
    )

    # Exact V12 -> V12 warm-start loads 100% of tensors cleanly
    assert st["warm_start_report"]["n_loaded"] == len(seed_model.state_dict())
    assert st["warm_start_report"]["adapted"] == []
    assert st["warm_start_report"]["skipped"] == []

    # On iter 1 (while prev_champ_iter == 0), dev_arena_vs_champion MUST run against iter_000 champion BEFORE promotion!
    champ_calls = [c for c in eval_calls if c["out_dir_name"] == "dev_arena_vs_champion"]
    assert len(champ_calls) == 1
    ch = champ_calls[0]
    assert Path(ch["candidate"]).resolve() == (run_dir / "checkpoints/iter_001.json").resolve()
    assert Path(ch["baseline"]).resolve() == (run_dir / "checkpoints/champion.json").resolve()
    assert ch["pairs_per_deck"] == 4
    assert ch["baseline_meta"] is not None and ch["baseline_meta"].get("stage") == "pretrain_v10"
    assert st["history"][0]["dev_arena_vs_champion"] is not None
    assert st["history"][0]["dev_arena_vs_champion"]["h2h_cand_win_rate"] == pytest.approx(0.625)
    assert st["history"][0]["promoted"] is True
    assert st["champion_iter"] == 1
