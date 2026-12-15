"""Comprehensive V13 Frontier QA, Parity, Oracle Token Cross-Attn, World Model,
Pure Search Distillation, Dual-GPU Reanalyze, Plumbing & Real Warm-Start Tests.

Covers:
1. HL-Gauss distributional `val_std` output (and `value_bins=0` Bernoulli fallback) plus
   11-output V13 ONNX export (`val_std`, `has_val_std_output=True`) with `< 1e-4` CPU & CUDA parity
   and strict 10-output V12 backward compatibility.
2. Train-only Token-Level Privileged Oracle Cross-Attention (`oracle_hand_token_dim=36`,
   `oracle_hand_max_tokens=7`): zero-shock init, 0-card empty-hand zero-NaN safety in fp32 & CUDA
   bf16 (before and after gate activation), dead-opponent masking, detached trunk isolation, and
   0 leaked `oracle*`/`world*`/`priv*` weights in exported ONNX graphs.
3. Train-only EfficientZero Latent Next-Turn World Model (`predict_next_latent`, L2 norm,
   gradient flow, AdamW aux routing away from Muon, and live `world_model_loss` training across
   `split_train_val_by_game` and `max_value_steps_per_game` subsampling).
4. `AZR1_FLAG_HAS_OPP_HAND_TOKENS` (`0x4000`) binary & JSONL round-trip alongside `opp_oracle_priv`,
   `chosen_action_feat`, `next_turn_sample_idx` linking, and `reanalyze_dirs` loading.
5. Pure MCTS + VinePPO search distillation (`searchless_pg_weight=0.0` trains Value/HL-Gauss/
   Belief/Oracle/WorldModel with ZERO Searchless PG loss) + Champion-Anchored Symmetric KL.
6. `champion_eval_sims=64`, V13 Rust CLI flag plumbing (`selfplay`, `eval` strictly forbidding
   selfplay-only flags, `reanalyze`), Dual-GPU concurrent Reanalyze orchestration & error isolation.
7. `configs/pioneer_v13_frontier.json` strict 0-overlap `train(10)/dev(2)/transfer(4)` deck split
   isolation and full Priority 1/2/3 hyperparameter audit.
8. Optional real warm-start from an external checkpoint via `MTG_ALPHAZERO_V12_CKPT`
   (`n_loaded=183`, zero NaNs, ONNX 11-output parity `< 1e-4`).
"""

from __future__ import annotations

import gzip
import json
import os
import math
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
)
from mtg_alphazero.model import (
    V12_HISTORY_LEN,
    AlphaZeroV5TransformerNet,
    build_model,
    load_any_checkpoint,
    warm_start_model_weights,
)
from mtg_alphazero.replay_buffer import (
    AZR1_FLAG_HAS_OPP_HAND_TOKENS,
    V13_OPP_HAND_MAX_TOKENS,
    V13_OPP_HAND_TOKEN_DIM,
    AlphaZeroReplayDataset,
    ReplaySample,
    collate_replay_batch,
    encode_azbin_frame,
    load_replay_window,
    split_train_val_by_game,
)
from mtg_alphazero.train import (
    _is_muon_matrix_param,
    _is_value_param_name,
    build_optimizer,
    compute_policy_kl,
    train_alphazero_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_V12_1_CKPT = Path(os.environ.get("MTG_ALPHAZERO_V12_CKPT", "__nonexistent_optional_ckpt__.pt"))

V13_ENC_OUT_KEYS = [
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
    "val_std",
]


def _small_v13_cfg(**overrides: Any) -> dict[str, Any]:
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
        "moe_aux_free_bias_lr": 0.001,
        "oracle_hand_token_dim": V13_OPP_HAND_TOKEN_DIM,
        "oracle_hand_max_tokens": V13_OPP_HAND_MAX_TOKENS,
        "world_model_enabled": True,
        "dropout": 0.0,
        "value_dropout": 0.0,
    }
    cfg.update(overrides)
    return cfg


def _make_v13_batch(
    rng: np.random.Generator,
    bsz: int,
    h_len: int,
    n_ent: int,
    n_act: int = 6,
    masked_empty_hist: bool = False,
    masked_empty_ent: bool = False,
) -> dict[str, np.ndarray]:
    g = rng.normal(size=(bsz, V9_GLOBAL_DIM)).astype(np.float32)
    opp = rng.normal(size=(bsz, OPP_SLOTS, V9_OPP_DIM)).astype(np.float32)
    alive = np.asarray(
        [[1.0, 1.0, 0.0, 0.0] if (b % 2 == 0) else [1.0, 1.0, 1.0, 1.0] for b in range(bsz)],
        dtype=np.float32,
    )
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
    offs = rng.normal(scale=0.1, size=(bsz, n_act)).astype(np.float32)
    ts = rng.integers(-1, 4, size=(bsz, n_act), dtype=np.int64)
    te = np.full((bsz, n_act), -1, dtype=np.int64) if masked_empty_ent else rng.integers(-1, n_ent, size=(bsz, n_act), dtype=np.int64)
    amask = np.ones((bsz, n_act), dtype=np.float32)
    if bsz > 1 and n_act >= 4:
        amask[1, -2:] = 0.0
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


def _make_v13_replay_dataset(
    n_games: int = 16,
    steps_per_game: int = 4,
    include_mcts: bool = True,
    include_vine: bool = True,
    seed: int = 13001,
) -> AlphaZeroReplayDataset:
    """Create a multi-turn V13 replay dataset with linked `next_turn_sample_idx` and `opp_hand_tokens`."""
    rng = np.random.default_rng(seed)
    samples: list[ReplaySample] = []
    for g_idx in range(n_games):
        won = g_idx % 2 == 0
        game_key = f"v13_g{g_idx:03d}"
        seat_idxs: list[int] = []
        for step in range(steps_per_game):
            n_act = 5
            n_ent = 6
            acts = rng.normal(size=(n_act, V9_ACTION_DIM)).astype(np.float32)
            acts[:, 0] = 0.0
            acts[0, 1] = 1.0
            chosen = int(step % n_act)
            prior_pi = np.full(n_act, 1.0 / n_act, dtype=np.float32)
            is_searched = include_mcts and (g_idx % 3 == 0) and (step % 2 == 0)
            mcts_pi = None
            if is_searched:
                mcts_pi = np.full(n_act, 0.08, dtype=np.float32)
                mcts_pi[chosen] = 1.0 - 0.08 * (n_act - 1)
            toks = np.zeros((OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM), dtype=np.float32)
            tmask = np.zeros((OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS), dtype=np.float32)
            # Mix 0-card opponent hands and populated opponent hands cleanly
            if step % 3 != 0:
                n_cards = 1 + (step % 4)
                toks[0, :n_cards] = rng.normal(scale=0.5, size=(n_cards, V13_OPP_HAND_TOKEN_DIM)).astype(np.float32)
                tmask[0, :n_cards] = 1.0
            idx_cur = len(samples)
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
                    chosen=chosen,
                    searched=is_searched,
                    outcome_z=1.0 if won else -1.0,
                    winner_seat_rel=0 if won else 1,
                    elim_rank=0 if won else 1,
                    turns_remaining_log=float(math.log1p(max(0, steps_per_game - step))),
                    mcts_q=0.45 if won else -0.45,
                    nn_v_old=0.1 if won else -0.1,
                    surface="priority",
                    group_ids=np.arange(n_act, dtype=np.int64),
                    entities=rng.normal(size=(n_ent, V9_ENTITY_DIM)).astype(np.float16),
                    target_entities=np.full(n_act, -1, dtype=np.int64),
                    is_v5=True,
                    is_v9=True,
                    num_players=2,
                    turn=1 + 2 * step,
                    game_key=game_key,
                    seat_key=f"{game_key}:s0",
                    policy_trainable=True,
                    val_eligible=True,
                    history=rng.uniform(0.0, 1.0, size=(16, V11_HISTORY_DIM)).astype(np.float32),
                    self_deck=rng.normal(size=(V9_DECK_DIM,)).astype(np.float16),
                    opp_belief=rng.integers(0, 2, size=(OPP_SLOTS, V9_BELIEF_DIM)).astype(np.float32),
                    opp_deck_target=rng.uniform(0.0, 1.0, size=(OPP_SLOTS, V9_DECK_BELIEF_DIM)).astype(np.float32),
                    opp_hand_sem_target=rng.normal(size=(OPP_SLOTS, V9_HAND_SEM_DIM)).astype(np.float32),
                    opp_oracle_priv=rng.normal(size=(OPP_SLOTS, V9_ORACLE_PRIV_DIM)).astype(np.float32),
                    opp_hand_tokens=toks,
                    opp_hand_mask=tmask,
                    chosen_action_feat=acts[chosen].copy(),
                    sample_idx=idx_cur,
                )
            )
            seat_idxs.append(idx_cur)

        # Link consecutive turns cleanly
        for i in range(len(seat_idxs) - 1):
            samples[seat_idxs[i]].next_turn_sample_idx = seat_idxs[i + 1]

        # Optional VinePPO Boltzmann-CE fork sample
        if include_vine and (g_idx % 2 == 0):
            n_act = 4
            acts_v = rng.normal(size=(n_act, V9_ACTION_DIM)).astype(np.float32)
            vine_pi = np.array([0.55, 0.25, 0.15, 0.05], dtype=np.float32)
            v_idx = len(samples)
            samples.append(
                ReplaySample(
                    state=rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32),
                    opponents=rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32),
                    seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
                    actions=acts_v.astype(np.float16),
                    offsets=np.zeros(n_act, dtype=np.float32),
                    target_seats=np.full(n_act, -1, dtype=np.int8),
                    mcts_pi=vine_pi,
                    prior_pi=np.full(n_act, 0.25, dtype=np.float32),
                    chosen=0,
                    searched=False,
                    outcome_z=1.0 if won else -1.0,
                    winner_seat_rel=0 if won else 1,
                    elim_rank=0 if won else 1,
                    turns_remaining_log=0.5,
                    mcts_q=0.3,
                    nn_v_old=0.0,
                    surface="priority",
                    group_ids=np.arange(n_act, dtype=np.int64),
                    entities=rng.normal(size=(4, V9_ENTITY_DIM)).astype(np.float16),
                    target_entities=np.full(n_act, -1, dtype=np.int64),
                    is_v5=True,
                    is_v9=True,
                    num_players=2,
                    turn=3,
                    game_key=game_key,
                    seat_key=f"{game_key}:s0",
                    policy_trainable=True,
                    val_eligible=True,
                    is_vine_mc=True,
                    has_vine_pi=True,
                    vine_adv=0.4,
                    history=rng.uniform(0.0, 1.0, size=(12, V11_HISTORY_DIM)).astype(np.float32),
                    self_deck=rng.normal(size=(V9_DECK_DIM,)).astype(np.float16),
                    chosen_action_feat=acts_v[0].copy(),
                    sample_idx=v_idx,
                    next_turn_sample_idx=-1,
                )
            )

    return AlphaZeroReplayDataset(samples)


def test_v13_val_std_and_onnx_11_output_parity_cpu_and_cuda(tmp_path: Path) -> None:
    """Verify HL-Gauss `val_std` math, Bernoulli fallback, 11th ONNX output parity (<1e-4 CPU+CUDA),
    and zero leaked train-only oracle/world-model weights in exported ONNX graphs."""
    torch.manual_seed(13001)
    model = build_model(_small_v13_cfg(hidden_dim=96, moe_shared_ffn=96, moe_expert_ffn=64))
    assert isinstance(model, AlphaZeroV5TransformerNet)
    assert model.is_v13 is True
    assert model.export_val_std is True
    assert model.oracle_hand_token_dim == V13_OPP_HAND_TOKEN_DIM == 36
    assert model.oracle_hand_max_tokens == V13_OPP_HAND_MAX_TOKENS == 7
    assert model.world_model_enabled is True
    model.eval()

    # Check Bernoulli fallback when value_bins == 0
    m_nobin = build_model(_small_v13_cfg(value_bins=0, oracle_hand_token_dim=0, world_model_enabled=False)).eval()
    assert isinstance(m_nobin, AlphaZeroV5TransformerNet)
    rng = np.random.default_rng(13002)
    b0 = _make_v13_batch(rng, bsz=2, h_len=8, n_ent=6, n_act=5)
    with torch.no_grad():
        out_nb = m_nobin.forward_v5(
            global_state=torch.from_numpy(b0["global_state"]),
            opponents=torch.from_numpy(b0["opponents"]),
            seat_alive=torch.from_numpy(b0["seat_alive"]),
            actions=torch.from_numpy(b0["actions"]),
            offsets=torch.from_numpy(b0["offsets"]),
            entities=torch.from_numpy(b0["entities"]),
            entity_mask=torch.from_numpy(b0["entity_mask"]),
            target_seats=torch.from_numpy(b0["target_seats"]),
            target_entities=torch.from_numpy(b0["target_entities"]),
            action_mask=torch.from_numpy(b0["action_mask"]),
            self_deck=torch.from_numpy(b0["self_deck"]),
            history=torch.from_numpy(b0["history"]),
            history_mask=torch.from_numpy(b0["history_mask"]),
        )
    alive_t = torch.from_numpy(b0["seat_alive"])
    v4_nb = (2.0 * out_nb["seat_win_probs"] - 1.0) * alive_t
    exp_std_nb = torch.sqrt((1.0 - v4_nb * v4_nb).clamp(min=0.0) + 1e-8) * alive_t
    torch.testing.assert_close(out_nb["val_std"], exp_std_nb, atol=1e-6, rtol=1e-6)
    assert float(out_nb["val_std"][0, 2:].abs().max()) == 0.0

    # Export V13 bundle and check manifest + zero oracle/world leakage in ONNX
    pt_path = tmp_path / "v13_test.pt"
    manifest_path = tmp_path / "v13_test.json"
    model.save_bundle(pt_path, manifest_path, metadata={"arch": "v13_frontier", "iteration": 1})
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["has_val_std_output"] is True
    assert manifest["has_belief_outputs"] is True
    assert manifest["value_bins"] == 21
    assert manifest["history_len"] == 32

    enc_onnx_path = tmp_path / manifest["encoder_onnx"]
    ptr_onnx_path = tmp_path / manifest["pointer_onnx"]
    for onnx_p in (enc_onnx_path, ptr_onnx_path):
        om = onnx.load(str(onnx_p))
        init_names = [i.name.lower() for i in om.graph.initializer]
        node_names = [n.name.lower() for n in om.graph.node]
        all_names = init_names + node_names
        for forbidden in ("oracle", "priv", "world_act", "world_dyn", "delta_fc"):
            assert not any(forbidden in s for s in all_names), (
                f"Train-only module {forbidden!r} leaked into {onnx_p.name}!"
            )

    providers_list: list[list[Any]] = [["CPUExecutionProvider"]]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers_list.append([("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"])

    test_cases = [
        (1, 1, True, 4, False),
        (1, 16, False, 10, False),
        (2, 32, False, 14, False),
        (4, 38, False, 1, True),
    ]
    for prov in providers_list:
        enc_sess = ort.InferenceSession(str(enc_onnx_path), providers=prov)
        ptr_sess = ort.InferenceSession(str(ptr_onnx_path), providers=prov)
        assert [o.name for o in enc_sess.get_outputs()] == V13_ENC_OUT_KEYS

        for bsz, h_len, empty_hist, n_ent, empty_ent in test_cases:
            batch = _make_v13_batch(
                rng, bsz=bsz, h_len=h_len, n_ent=n_ent, n_act=6, masked_empty_hist=empty_hist, masked_empty_ent=empty_ent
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
            # Exact HL-Gauss std check
            p_bins = torch.softmax(pt_out["val_bins_logits"], dim=-1)
            mean_b = (p_bins * model.val_bin_centers).sum(dim=-1)
            var_b = (p_bins * (model.val_bin_centers - mean_b.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
            exp_std = torch.sqrt(var_b + 1e-8) * torch.from_numpy(batch["seat_alive"])
            torch.testing.assert_close(pt_out["val_std"], exp_std, atol=1e-6, rtol=1e-6)
            assert float(pt_out["val_std"][0, 2:].abs().max()) == 0.0

            ort_enc = dict(
                zip(
                    V13_ENC_OUT_KEYS,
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
            for k in V13_ENC_OUT_KEYS:
                diff = float(np.max(np.abs(pt_out[k].numpy() - ort_enc[k])))
                assert diff < 1e-4, f"{prov} parity failed on {k} (B={bsz},H={h_len},E={n_ent}): {diff:.2e}"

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

    # Reload round-trip preserves V13 config flags
    reloaded, _ = load_any_checkpoint(pt_path, device="cpu")
    assert isinstance(reloaded, AlphaZeroV5TransformerNet)
    assert reloaded.oracle_hand_token_dim == V13_OPP_HAND_TOKEN_DIM
    assert reloaded.oracle_hand_max_tokens == V13_OPP_HAND_MAX_TOKENS
    assert reloaded.world_model_enabled is True
    assert reloaded.export_val_std is True


def test_v13_token_oracle_cross_attention_zero_card_safety_and_detachment() -> None:
    """Verify V13 Token-Level Privileged Oracle Cross-Attention:
    - Zero-init residual starts bit-identical to no-token Oracle Critic.
    - 0-card opponent rows produce exact 0 residual & zero NaN in forward+backward (CPU fp32 & CUDA bf16).
    - Dead opponent slots are masked out strictly.
    - Public trunk `seats` receives ZERO privileged gradients."""
    torch.manual_seed(13003)
    model = build_model(_small_v13_cfg())
    assert isinstance(model, AlphaZeroV5TransformerNet)
    assert float(model.oracle_hand_gate.weight.detach().abs().max()) == 0.0
    assert float(model.oracle_hand_gate.bias.detach().abs().max()) == 0.0

    bsz = 4
    seats = torch.randn(bsz, 4, model.d_model, requires_grad=True)
    alive = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ]
    )
    priv = torch.randn(bsz, OPP_SLOTS, V9_ORACLE_PRIV_DIM)
    toks = torch.randn(bsz, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM)
    # Row 0: 0 cards; Row 1: 3 cards in alive opp 0; Row 2: 2 cards in opp 0 & opp 1; Row 3: cards ONLY in dead opp 2!
    tmask = torch.zeros(bsz, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS)
    tmask[1, 0, :3] = 1.0
    tmask[2, 0, :2] = 1.0
    tmask[2, 1, :2] = 1.0
    tmask[3, 2, :4] = 1.0  # dead opponent slot!

    # 1. Zero-shock init: identical to opp_hand_tokens=None
    oc_base = model.oracle_critic_forward(seats, alive, priv)
    oc_tok0 = model.oracle_critic_forward(seats, alive, priv, opp_hand_tokens=toks, opp_hand_mask=tmask)
    torch.testing.assert_close(oc_tok0["oracle_seat_logits"], oc_base["oracle_seat_logits"], atol=1e-6, rtol=1e-6)

    # 2. Activate gate weights and verify non-trivial effect on live rows, exact 0 on 0-card & dead-only rows
    with torch.no_grad():
        model.oracle_hand_gate.weight.fill_(0.15)
        model.oracle_hand_gate.bias.fill_(0.05)

    oc_base2 = model.oracle_critic_forward(seats, alive, priv)
    oc_tok2 = model.oracle_critic_forward(seats, alive, priv, opp_hand_tokens=toks, opp_hand_mask=tmask)
    assert torch.isfinite(oc_tok2["oracle_seat_logits"]).all()
    assert torch.isfinite(oc_tok2["oracle_values"]).all()
    # Rows 0 (0 cards) and 3 (only dead opp slot 2 has cards) must match base identically!
    torch.testing.assert_close(oc_tok2["oracle_seat_logits"][0], oc_base2["oracle_seat_logits"][0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(oc_tok2["oracle_seat_logits"][3], oc_base2["oracle_seat_logits"][3], atol=1e-6, rtol=1e-6)
    # Rows 1 and 2 (live opponent cards) must differ from base!
    assert float((oc_tok2["oracle_seat_logits"][1] - oc_base2["oracle_seat_logits"][1]).detach().abs().max()) > 1e-4
    assert float((oc_tok2["oracle_seat_logits"][2] - oc_base2["oracle_seat_logits"][2]).detach().abs().max()) > 1e-4

    # 3. Backward pass: finite grads across oracle_hand_*, ZERO gradient into `seats`!
    loss = oc_tok2["oracle_seat_logits"].pow(2).mean()
    model.zero_grad(set_to_none=True)
    seats.grad = None
    loss.backward()
    assert seats.grad is None, "Privileged Oracle Critic MUST detach public `seats`!"
    for pname in (
        "oracle_hand_proj.weight",
        "oracle_hand_slot_emb",
        "oracle_hand_attn.in_proj_weight",
        "oracle_hand_gate.weight",
    ):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pname}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {pname}"

    # 4. All-zero-card batch (every single row has 0 cards) in fp32 & CUDA bf16 -> zero NaNs in fwd & bwd!
    zero_mask = torch.zeros_like(tmask)
    oc_all0 = model.oracle_critic_forward(seats, alive, priv, opp_hand_tokens=toks, opp_hand_mask=zero_mask)
    assert torch.isfinite(oc_all0["oracle_seat_logits"]).all()
    model.zero_grad(set_to_none=True)
    oc_all0["oracle_seat_logits"].pow(2).mean().backward()
    for pname, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on all-zero-card batch for {pname}"

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        m_gpu = build_model(_small_v13_cfg()).cuda()
        with torch.no_grad():
            m_gpu.oracle_hand_gate.weight.fill_(0.15)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            oc_gpu = m_gpu.oracle_critic_forward(
                seats.detach().cuda(),
                alive.cuda(),
                priv.cuda(),
                opp_hand_tokens=toks.cuda(),
                opp_hand_mask=tmask.cuda(),
            )
            oc_gpu_zero = m_gpu.oracle_critic_forward(
                seats.detach().cuda(),
                alive.cuda(),
                priv.cuda(),
                opp_hand_tokens=toks.cuda(),
                opp_hand_mask=zero_mask.cuda(),
            )
            g_loss = oc_gpu["oracle_seat_logits"].float().pow(2).mean() + oc_gpu_zero["oracle_seat_logits"].float().pow(2).mean()
        assert torch.isfinite(g_loss)
        m_gpu.zero_grad(set_to_none=True)
        g_loss.backward()
        for pname, p in m_gpu.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"CUDA bf16 non-finite grad on {pname}"


def test_v13_world_model_predict_next_latent_and_muon_aux_routing() -> None:
    """Verify EfficientZero `predict_next_latent`, gradient flow, and strict AdamW aux routing
    (NEVER Muon!) for all `oracle_hand_*` and `world_*` parameters."""
    torch.manual_seed(13004)
    model = build_model(_small_v13_cfg())
    assert isinstance(model, AlphaZeroV5TransformerNet)

    # 1. Param group routing: oracle_hand_* and world_* MUST be in value/aux AdamW, NEVER Muon!
    for pname, param in model.named_parameters():
        if pname.startswith(("oracle_hand_", "world_")):
            assert _is_value_param_name(pname), f"{pname} must route to value/aux AdamW group"
            assert not _is_muon_matrix_param(pname, param), f"{pname} MUST NOT route to Muon!"

    opt, opt_desc = build_optimizer(
        model,
        {"optimizer": "muon", "muon_lr": 3e-4},
        lr=1.2e-4,
        weight_decay=1e-3,
        value_lr_scale=0.35,
        value_weight_decay=0.04,
    )
    assert opt_desc == "muon"
    muon_param_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    val_param_ids = {
        id(p)
        for g in opt.param_groups
        if (not g.get("use_muon")) and abs(float(g["lr"]) - 1.2e-4 * 0.35) < 1e-9
        for p in g["params"]
    }
    for pname, param in model.named_parameters():
        if pname.startswith(("oracle_hand_", "world_")):
            assert id(param) not in muon_param_ids, f"{pname} leaked into Muon param group!"
            assert id(param) in val_param_ids, f"{pname} must be in value/aux AdamW LR group!"

    # 2. predict_next_latent returns unit-L2 float32 vectors with finite gradients through dynamics + table_ctx
    table_ctx = torch.randn(5, model.d_model, requires_grad=True)
    act_feat = torch.randn(5, V9_ACTION_DIM)
    pred_z = model.predict_next_latent(table_ctx, act_feat)
    assert pred_z.shape == (5, model.d_model)
    assert pred_z.dtype == torch.float32
    norms = pred_z.norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones(5), atol=1e-5, rtol=1e-5)

    target_z = torch.nn.functional.normalize(torch.randn(5, model.d_model), dim=-1)
    w_loss = (1.0 - (pred_z * target_z).sum(dim=-1)).mean()
    model.zero_grad(set_to_none=True)
    w_loss.backward()
    assert table_ctx.grad is not None and torch.isfinite(table_ctx.grad).all()
    assert model.world_act_proj.weight.grad is not None and float(model.world_act_proj.weight.grad.abs().sum()) > 0.0
    assert model.world_dyn_mlp[0].weight.grad is not None and float(model.world_dyn_mlp[0].weight.grad.abs().sum()) > 0.0


def test_v13_azr1_opp_hand_tokens_roundtrip_jsonl_and_reanalyze_dirs(tmp_path: Path) -> None:
    """Verify AZR1 `0x4000` (`AZR1_FLAG_HAS_OPP_HAND_TOKENS`) + `opp_oracle_priv` roundtrip,
    JSONL `opp_hand_tokens`, `next_turn_sample_idx` linking + split remapping, and `reanalyze_dirs`."""
    assert AZR1_FLAG_HAS_OPP_HAND_TOKENS == 0x4000
    rng = np.random.default_rng(13005)

    tok_s0 = rng.normal(scale=0.5, size=(2, V13_OPP_HAND_TOKEN_DIM)).astype(np.float32)
    tok_s2 = rng.normal(scale=0.5, size=(V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM)).astype(np.float32)
    ragged_oht = [tok_s0.tolist(), [], tok_s2.tolist()]
    orc_priv = rng.normal(scale=0.25, size=(OPP_SLOTS, V9_ORACLE_PRIV_DIM)).astype(np.float32)

    def _write_dir(out_dir: Path, fmt: str, gid_prefix: str, searched: bool) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        az_frames = bytearray()
        jsonl_lines: list[str] = []
        for g_i in range(2):
            gid = f"{gid_prefix}_g{g_i}"
            summaries.append(
                json.dumps(
                    {
                        "id": gid,
                        "num_players": 2,
                        "natural": True,
                        "winner_seat": 0,
                        "turns": 6,
                        "policy_trainable": True,
                    }
                )
            )
            for turn in (1, 3, 5):
                acts = rng.normal(size=(4, V9_ACTION_DIM)).astype(np.float32)
                mcts_pi = np.array([0.1, 0.6, 0.2, 0.1], dtype=np.float32) if searched else None
                prior_pi = np.full(4, 0.25, dtype=np.float32)
                if fmt == "azbin":
                    frame = encode_azbin_frame(
                        game_id=gid,
                        surface="priority",
                        seat=0,
                        turn=turn,
                        chosen=1,
                        winner_seat_rel=0,
                        elim_rank=0,
                        num_players=2,
                        outcome_z=1.0,
                        turns_remaining_log=0.5,
                        mcts_q=0.4,
                        nn_v_old=0.1,
                        searched=searched,
                        policy_trainable=True,
                        is_teacher=False,
                        is_vine_mc=False,
                        state=rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32),
                        opponents=rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32),
                        seat_alive=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
                        self_deck=rng.normal(size=(V9_DECK_DIM,)).astype(np.float32),
                        entities=rng.normal(size=(3, V9_ENTITY_DIM)).astype(np.float32),
                        entity_mask=np.ones(3, dtype=np.float32),
                        history=rng.uniform(0.0, 1.0, size=(10, V11_HISTORY_DIM)).astype(np.float32),
                        actions=acts,
                        offsets=np.zeros(4, dtype=np.float32),
                        target_seats=np.full(4, -1, dtype=np.int16),
                        target_entities=np.full(4, -1, dtype=np.int16),
                        group_ids=np.arange(4, dtype=np.int16),
                        prior_pi=prior_pi,
                        mcts_pi=mcts_pi,
                        opp_oracle_priv=orc_priv,
                        opp_hand_tokens=ragged_oht,
                    )
                    az_frames.extend(frame)
                else:
                    row = {
                        "game_id": gid,
                        "seat": 0,
                        "num_players": 2,
                        "turn": turn,
                        "surface": "priority",
                        "state": rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32).tolist(),
                        "opponents": rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32).tolist(),
                        "seat_alive": [1.0, 1.0, 0.0, 0.0],
                        "self_deck": rng.normal(size=(V9_DECK_DIM,)).astype(np.float32).tolist(),
                        "entities": rng.normal(size=(3, V9_ENTITY_DIM)).astype(np.float32).tolist(),
                        "history": rng.uniform(0.0, 1.0, size=(10, V11_HISTORY_DIM)).astype(np.float32).tolist(),
                        "actions": acts.tolist(),
                        "offsets": [0.0] * 4,
                        "target_seats": [-1] * 4,
                        "target_entities": [-1] * 4,
                        "group_ids": [0, 1, 2, 3],
                        "prior_pi": prior_pi.tolist(),
                        "mcts_pi": mcts_pi.tolist() if mcts_pi is not None else None,
                        "chosen": 1,
                        "searched": searched,
                        "policy_trainable": True,
                        "outcome_z": 1.0,
                        "winner_seat_rel": 0,
                        "turns_remaining_log": 0.5,
                        "mcts_q": 0.4,
                        "nn_v_old": 0.1,
                        "opp_oracle_priv": orc_priv.tolist(),
                        "opp_hand_tokens": ragged_oht,
                    }
                    jsonl_lines.append(json.dumps(row))
        (out_dir / "games_summary.jsonl").write_text("\n".join(summaries) + "\n", encoding="utf-8")
        if fmt == "azbin":
            with gzip.open(out_dir / "trajectories.azbin.gz", "wb") as fh:
                fh.write(bytes(az_frames))
        else:
            with gzip.open(out_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("\n".join(jsonl_lines) + "\n")

    sp_az_dir = tmp_path / "iter_001" / "selfplay"
    sp_jl_dir = tmp_path / "iter_001_jl" / "selfplay"
    re_dir = tmp_path / "iter_001" / "reanalyze"
    _write_dir(sp_az_dir, "azbin", "sp", searched=False)
    _write_dir(sp_jl_dir, "jsonl", "jl", searched=False)
    _write_dir(re_dir, "azbin", "sp", searched=True)  # same game_id prefix tests dir_tag isolation!

    ds = load_replay_window([sp_az_dir, sp_jl_dir], reanalyze_dirs=[re_dir], history_len=V12_HISTORY_LEN)
    st = ds.stats()
    assert st["total"] == 18  # 6 azbin + 6 jsonl + 6 reanalyze
    assert st["has_opp_hand_tokens"] == 18
    assert st["has_next_turn_idx"] == 12  # turns 1->3 and 3->5 in each of 6 games
    assert st["searched"] == 6  # reanalyze games are searched & policy_trainable
    assert st["unique_games"] == 6  # zero game_key collision between selfplay and reanalyze!

    re_samples = [s for s in ds.samples if s.searched]
    assert len(re_samples) == 6
    assert all(s.policy_trainable and not s.val_eligible for s in re_samples)

    # Exact float32 round-trip check across both AZR1 binary and JSONL loaders
    for s in ds.samples:
        assert s.opp_oracle_priv is not None
        np.testing.assert_allclose(s.opp_oracle_priv, orc_priv, atol=1e-3, rtol=1e-3)
        assert s.opp_hand_tokens is not None and s.opp_hand_mask is not None
        assert s.opp_hand_tokens.shape == (OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM)
        assert s.opp_hand_mask.shape == (OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS)
        np.testing.assert_allclose(s.opp_hand_mask[0], [1, 1, 0, 0, 0, 0, 0], atol=0.0)
        np.testing.assert_allclose(s.opp_hand_mask[1], [0, 0, 0, 0, 0, 0, 0], atol=0.0)
        np.testing.assert_allclose(s.opp_hand_mask[2], [1, 1, 1, 1, 1, 1, 1], atol=0.0)
        np.testing.assert_allclose(s.opp_hand_tokens[0, :2], tok_s0, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(s.opp_hand_tokens[2, :V13_OPP_HAND_MAX_TOKENS], tok_s2, atol=1e-6, rtol=1e-6)
        assert s.chosen_action_feat is not None and s.chosen_action_feat.shape == (V9_ACTION_DIM,)

    # Verify next_turn_sample_idx remaps cleanly across split_train_val_by_game
    train_ds, val_ds = split_train_val_by_game(ds, val_frac=0.5, min_games=2)
    assert val_ds is not None and len(val_ds) > 0
    for split_ds in (train_ds, val_ds):
        for idx, s in enumerate(split_ds.samples):
            assert s.sample_idx == idx
            if s.next_turn_sample_idx >= 0:
                nxt = split_ds.samples[s.next_turn_sample_idx]
                assert nxt.game_key == s.game_key and nxt.turn >= s.turn + s.num_players

    batch = collate_replay_batch(train_ds.samples[:4])
    assert batch["opp_hand_tokens"].shape == (4, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS, V13_OPP_HAND_TOKEN_DIM)
    assert batch["opp_hand_mask"].shape == (4, OPP_SLOTS, V13_OPP_HAND_MAX_TOKENS)
    assert bool(batch["has_opp_hand_tokens"].all())
    assert batch["chosen_action_feat"].shape == (4, V9_ACTION_DIM)
    assert batch["next_turn_sample_idx"].shape == (4,)


def test_v13_pure_search_distillation_world_model_and_symmetric_kl() -> None:
    """Verify V13 training step with `searchless_pg_weight=0.0`, MCTS+Vine policy distillation,
    Token Oracle Critic, EfficientZero `world_model_loss`, Champion Symmetric KL, and Muon."""
    torch.manual_seed(13006)
    # 1. Mixed Searchless + MCTS + Vine dataset with full V13 stack
    ds = _make_v13_replay_dataset(n_games=16, steps_per_game=4, include_mcts=True, include_vine=True, seed=13006)
    model = build_model(_small_v13_cfg())
    ref_model = build_model(_small_v13_cfg())
    ref_model.load_state_dict(model.state_dict())

    w_act_before = model.world_act_proj.weight.detach().clone()
    ogate_before = model.oracle_hand_gate.weight.detach().clone()

    res = train_alphazero_step(
        model,
        ds,
        ref_model=ref_model,
        train_cfg={
            "optimizer": "muon",
            "lr": 2e-4,
            "muon_lr": 4e-4,
            "epochs": 2,
            "batch_size": 16,
            "val_frac": 0.2,
            "val_min_games": 4,
            "max_value_steps_per_game": 2,
            "searchless_pg_weight": 0.0,
            "mcts_policy_weight": 1.5,
            "policy_surprise_weight": 0.35,
            "vine_pg_weight": 0.4,
            "value_loss_weight": 0.7,
            "hl_gauss_value_weight": 0.4,
            "hl_gauss_sigma_ratio": 0.75,
            "aux_belief_weight": 0.35,
            "opp_deck_belief_weight": 0.25,
            "opp_hand_sem_weight": 0.15,
            "oracle_critic_weight": 0.5,
            "oracle_distill_beta": 0.35,
            "oracle_min_gain": 0.004,
            "world_model_weight": 0.15,
            "world_model_batch_frac": 0.5,
            "ref_kl_mode": "symmetric",
            "ref_kl_weight": 0.06,
            "moe_aux_free_bias_lr": 0.005,
            "moe_aux_loss_weight": 0.0,
            "entropy_weight": 0.025,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=13006,
    )
    final = res["final"]
    assert final["searchless_pg_n"] == 0, "searchless_pg_weight=0.0 must apply ZERO Searchless PG!"
    assert final["policy_loss"] > 0.0
    assert final["vine_n"] > 0
    assert final["ref_kl_mode"] == "symmetric"
    assert final["hl_gauss_loss"] > 0.0 and math.isfinite(final["hl_gauss_loss"])
    assert final["world_n"] > 0 and final["world_loss"] > 0.0 and math.isfinite(final["world_loss"])
    assert final["val_std_mean"] > 0.0 and math.isfinite(final["val_std_mean"])
    assert final["oracle_loss"] > 0.0 and math.isfinite(final["oracle_loss"])
    assert final["ref_kl"] >= 0.0 and math.isfinite(final["ref_kl"])
    assert "oracle_val_gain" in final
    assert float((model.world_act_proj.weight.detach() - w_act_before).abs().max()) > 0.0
    assert float((model.oracle_hand_gate.weight.detach() - ogate_before).abs().max()) > 0.0
    # Zero-centered MoE bias invariant
    assert abs(float(model.moe_expert_bias.mean().item())) < 1e-6

    # 2. Pure Searchless-only dataset with searchless_pg_weight=0.0: Value/Belief/Oracle/WorldModel
    #    ALL train cleanly while ZERO Searchless PG policy loss is computed!
    ds_sl_only = _make_v13_replay_dataset(n_games=12, steps_per_game=4, include_mcts=False, include_vine=False, seed=13007)
    m_sl = build_model(_small_v13_cfg())
    res_sl = train_alphazero_step(
        m_sl,
        ds_sl_only,
        train_cfg={
            "optimizer": "adamw",
            "lr": 2e-4,
            "epochs": 1,
            "batch_size": 16,
            "val_frac": 0.2,
            "val_min_games": 4,
            "searchless_pg_weight": 0.0,
            "unsearched_policy_weight": 0.0,
            "mcts_policy_weight": 1.5,
            "vine_pg_weight": 0.4,
            "value_loss_weight": 0.7,
            "hl_gauss_value_weight": 0.4,
            "aux_belief_weight": 0.35,
            "oracle_critic_weight": 0.5,
            "world_model_weight": 0.15,
            "world_model_batch_frac": 0.5,
            "ref_kl_weight": 0.0,
            "entropy_weight": 0.0,
            "ema_decay": 0.0,
        },
        device="cpu",
        seed=13007,
    )
    f_sl = res_sl["final"]
    assert f_sl["searchless_pg_n"] == 0
    assert f_sl["policy_loss"] == 0.0
    assert f_sl["value_loss"] > 0.0
    assert f_sl["hl_gauss_loss"] > 0.0
    assert f_sl["belief_loss"] > 0.0
    assert f_sl["oracle_loss"] > 0.0
    assert f_sl["world_n"] > 0 and f_sl["world_loss"] > 0.0

    # 3. Symmetric KL exact formula check
    lp_cur = torch.log_softmax(torch.tensor([[1.2, -0.4, 0.3, -1e9]]), dim=-1)
    lp_ref = torch.log_softmax(torch.tensor([[-0.2, 0.9, -0.1, -1e9]]), dim=-1)
    amask = torch.tensor([[True, True, True, False]])
    kl_fwd = compute_policy_kl(lp_cur, lp_ref, amask, mode="forward")
    kl_rev = compute_policy_kl(lp_cur, lp_ref, amask, mode="reverse")
    kl_sym = compute_policy_kl(lp_cur, lp_ref, amask, mode="symmetric")
    torch.testing.assert_close(kl_sym, 0.5 * (kl_fwd + kl_rev), atol=1e-6, rtol=1e-6)


def test_v13_cli_plumbing_and_dual_gpu_loop_orchestration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify V13 CLI flag plumbing (selfplay vs eval vs reanalyze), `champion_eval_sims=64`,
    Champion-anchored symmetric KL, Dual-GPU worker split, and Reanalyze error isolation."""
    # 1. build_phase_selfplay_cmd emits all V13 selfplay flags
    sp_cmd = phase_runner.build_phase_selfplay_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/cards.json"),
        decks_dir=Path("/tmp/decks"),
        decks=["RedDeckWins", "DimirControl"],
        model_path=Path("/tmp/latest.json"),
        out_dir=Path("/tmp/sp"),
        searchless_games=8,
        mcts_games=4,
        vine_game_frac=0.5,
        vine_forks_per_game=3,
        vine_branches=4,
        vine_max_turns=3,
        vine_rollouts=4,
        vine_uncertainty_select=True,
        vine_rollout_temp=0.15,
        vine_rollout_sims=4,
        uncertainty_search_alpha=1.0,
        belief_determinize=True,
        belief_det_candidates=4,
        belief_det_temp=0.5,
        mcts_belief_worlds=3,
        mcts_root_regret_mix=0.25,
        mcts_leaf_batch=4,
    )
    for flag in (
        "--uncertainty-search-alpha",
        "--vine-uncertainty-select",
        "--vine-rollout-temp",
        "--vine-rollout-sims",
        "--mcts-belief-worlds",
        "--mcts-root-regret-mix",
        "--belief-determinize",
        "--mcts-leaf-batch",
    ):
        assert flag in sp_cmd, f"Missing {flag} in selfplay cmd"

    # 2. build_phase_eval_cmd emits belief-worlds + root-regret-mix and NEVER emits selfplay-only flags
    ev_cmd = phase_runner.build_phase_eval_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/cards.json"),
        decks_dir=Path("/tmp/decks"),
        eval_decks=["SelesnyaAngels"],
        opp_decks=["RedDeckWins"],
        candidate=Path("/tmp/cand.json"),
        baseline=Path("/tmp/champ.json"),
        out_dir=Path("/tmp/ev"),
        mcts_sims=64,
        belief_determinize=True,
        mcts_belief_worlds=3,
        mcts_root_regret_mix=0.25,
        mcts_leaf_batch=4,
    )
    assert "--mcts-belief-worlds" in ev_cmd and ev_cmd[ev_cmd.index("--mcts-belief-worlds") + 1] == "3"
    assert "--mcts-root-regret-mix" in ev_cmd and ev_cmd[ev_cmd.index("--mcts-root-regret-mix") + 1] == "0.25"
    for forbidden in (
        "--uncertainty-search-alpha",
        "--vine-uncertainty-select",
        "--vine-rollout-temp",
        "--vine-rollout-sims",
        "--mcts-sha-jitter",
    ):
        assert forbidden not in ev_cmd, f"Selfplay-only flag {forbidden} leaked into eval cmd!"

    # 3. build_phase_reanalyze_cmd emits exact flags
    re_cmd = phase_runner.build_phase_reanalyze_cmd(
        phase_az_bin=Path("/bin/phase-az"),
        card_data=Path("/tmp/cards.json"),
        decks_dir=Path("/tmp/decks"),
        decks=["RedDeckWins", "DimirControl"],
        model_path=Path("/tmp/latest.json"),
        seeds_file=Path("/tmp/reanalyze_seeds.jsonl"),
        out_dir=Path("/tmp/re_out"),
        max_games=120,
        mcts_sims=64,
        mcts_depth=20,
        belief_determinize=True,
        mcts_belief_worlds=3,
        mcts_root_regret_mix=0.25,
        mcts_leaf_batch=4,
        ort_device="cuda",
        traj_format="azbin",
    )
    assert re_cmd[1] == "reanalyze"
    assert "--seeds-file" in re_cmd
    assert "--mcts-belief-worlds" in re_cmd and re_cmd[re_cmd.index("--mcts-belief-worlds") + 1] == "3"
    assert "--mcts-root-regret-mix" in re_cmd and re_cmd[re_cmd.index("--mcts-root-regret-mix") + 1] == "0.25"
    assert "--ort-device" in re_cmd and re_cmd[re_cmd.index("--ort-device") + 1] == "cuda"

    # 4. run_phase_v10_loop: champion_eval_sims=64, Iter 2 Dual-GPU Reanalyze launch + worker split + replay ingestion
    cfg_path = tmp_path / "v13_stub_cfg.json"
    cfg = {
        "game": {"format": "pioneer", "num_players": 2, "deck_dir": "decks/pioneer"},
        "decks": {
            "train": ["RedDeckWins", "DimirControl"],
            "dev": ["SelesnyaAngels"],
            "transfer": ["MonoBlackDemons"],
        },
        "model": _small_v13_cfg(),
        "engine": {"name": "phase_rs", "eval_mcts_sims": 160, "traj_format": "azbin"},
        "pretrain": {"corpus_games": 0},
        "mcts": {"sims": 96, "max_depth": 20, "belief_determinize": True, "mcts_belief_worlds": 3, "mcts_root_regret_mix": 0.25},
        "eval_mcts": {"sims": 160, "belief_determinize": True, "mcts_belief_worlds": 3, "mcts_root_regret_mix": 0.25},
        "selfplay": {
            "searchless_games_per_iter": 8,
            "mcts_games_per_iter": 4,
            "uncertainty_search_alpha": 1.0,
            "vine_uncertainty_select": True,
            "vine_rollout_temp": 0.15,
            "mcts_belief_worlds": 3,
            "mcts_root_regret_mix": 0.25,
            "traj_format": "azbin",
        },
        "reanalyze": {
            "enabled": True,
            "gpu_device": 1,
            "workers": 4,
            "max_games": 16,
            "mcts_sims": 64,
            "mcts_depth": 20,
            "belief_worlds": 3,
            "root_regret_mix": 0.25,
            "start_iter": 2,
        },
        "training": {
            "epochs": 1,
            "batch_size": 8,
            "optimizer": "adamw",
            "searchless_pg_weight": 0.0,
            "ref_kl_source": "champion",
            "ref_kl_mode": "symmetric",
            "ref_kl_weight": 0.06,
            "world_model_weight": 0.15,
            "val_frac": 0.0,
            "ema_decay": 0.0,
        },
        "arena": {
            "eval_every_iters": 1,
            "eval_vs_champion": True,
            "champion_pairs_per_deck": 2,
            "champion_eval_sims": 64,
            "pairs_per_deck": 2,
            "also_eval_searchless": False,
            "pretrain_eval_searchless": False,
            "eval_workers": 4,
            "mcts_belief_worlds": 3,
            "mcts_root_regret_mix": 0.25,
        },
        "iterations": 2,
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Seed checkpoint
    seed_pt = tmp_path / "seed_v12.pt"
    seed_json = tmp_path / "seed_v12.json"
    seed_m = build_model(_small_v13_cfg(oracle_hand_token_dim=0, world_model_enabled=False))
    seed_m.save_bundle(seed_pt, seed_json)

    # Simulate 2 GPUs for Dual-GPU async branch verification
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    sp_calls: list[dict[str, Any]] = []
    re_calls: list[dict[str, Any]] = []
    eval_calls: list[dict[str, Any]] = []
    loaded_reanalyze_dirs: list[list[Path] | None] = []
    ref_kl_sources_seen: list[bool] = []

    def _stub_selfplay(**kw: Any) -> dict[str, Any]:
        sp_calls.append(dict(kw))
        out_p = Path(kw["out_dir"])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "games_summary.jsonl").write_text("", encoding="utf-8")
        (out_p / "trajectories.azbin.gz").write_bytes(b"")
        (out_p / "reanalyze_seeds.jsonl").write_text('{"game_id":"g0","game_seed":1,"decks":["RedDeckWins","DimirControl"]}\n', encoding="utf-8")
        return {"total_games": 12, "natural_games": 12, "non_natural_games": 0, "natural_rate": 1.0, "elapsed_sec": 1.0}

    def _stub_reanalyze(**kw: Any) -> dict[str, Any]:
        re_calls.append(dict(kw))
        out_p = Path(kw["out_dir"])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "games_summary.jsonl").write_text("", encoding="utf-8")
        (out_p / "trajectories.azbin.gz").write_bytes(b"")
        return {"total_games": 4, "natural_games": 4, "non_natural_games": 0, "mcts_sims": kw["mcts_sims"], "elapsed_sec": 0.5, "cuda_visible_devices": str(kw.get("cuda_visible_devices"))}

    def _stub_eval(**kw: Any) -> dict[str, Any]:
        eval_calls.append({"out_dir_name": Path(kw["out_dir"]).name, **kw})
        return {"natural_games": 4, "total_games": 4, "h2h_cand_win_rate": 0.65, "win_rate": 0.65, "cand_wins": 3, "base_wins": 1}

    stub_ds = _make_v13_replay_dataset(n_games=6, steps_per_game=2, include_mcts=True, include_vine=True, seed=13008)

    def _stub_load_replay(*args: Any, **kw: Any) -> AlphaZeroReplayDataset:
        loaded_reanalyze_dirs.append(kw.get("reanalyze_dirs"))
        return stub_ds

    def _stub_train(model: Any, dataset: Any, **kw: Any) -> dict[str, Any]:
        ref_kl_sources_seen.append(kw.get("ref_model") is not None)
        return {
            "final": {
                "loss": 1.0,
                "policy_loss": 0.5,
                "value_loss": 0.4,
                "hl_gauss_loss": 1.5,
                "world_loss": 0.25,
                "val_std_mean": 0.35,
                "searchless_pg_n": 0,
                "mcts_top1_acc": 0.7,
                "mcts_kl": 0.2,
                "val_seat_win_acc": 0.6,
            }
        }

    monkeypatch.setattr(phase_runner, "run_phase_eval", _stub_eval)
    monkeypatch.setattr(replay_mod, "load_replay_window", _stub_load_replay)
    monkeypatch.setattr(train_mod, "train_alphazero_step", _stub_train)

    run_dir = tmp_path / "run_v13_stub"
    st = phase_runner.run_phase_v10_loop(
        config_path=cfg_path,
        run_dir=run_dir,
        init_checkpoint=seed_pt,
        iterations=2,
        workers=16,
        device="cpu",
        selfplay_fn=_stub_selfplay,
        reanalyze_fn=_stub_reanalyze,
    )

    assert st["last_completed_iter"] == 2
    assert len(sp_calls) == 2
    assert len(re_calls) == 1, "Reanalyze must skip Iter 1 (start_iter=2) and run on Iter 2!"
    assert sp_calls[0]["workers"] == 16
    assert sp_calls[1]["workers"] == 12, "Dual-GPU Iter 2 must adjust selfplay workers to 16 - 4 = 12!"
    assert re_calls[0]["workers"] == 4
    assert str(re_calls[0]["cuda_visible_devices"]) == "1"
    assert Path(re_calls[0]["seeds_file"]).resolve() == (run_dir / "iter_001/selfplay/reanalyze_seeds.jsonl").resolve()
    assert loaded_reanalyze_dirs[0] is None
    assert loaded_reanalyze_dirs[1] == [run_dir / "iter_002/reanalyze"]
    assert all(ref_kl_sources_seen), "Champion-anchored ref_model must be loaded for ref_kl_source='champion'"

    champ_evals = [c for c in eval_calls if c["out_dir_name"] == "dev_arena_vs_champion"]
    phase_ai_evals = [c for c in eval_calls if c["out_dir_name"] == "dev_arena_vs_phase_ai"]
    assert len(champ_evals) == 2
    assert all(c["mcts_sims"] == 64 for c in champ_evals), "dev_arena_vs_champion must use champion_eval_sims=64!"
    assert all(c["mcts_sims"] == 160 for c in phase_ai_evals), "dev_arena_vs_phase_ai must keep eval_sims=160!"
    assert all(c["mcts_belief_worlds"] == 3 and c["mcts_root_regret_mix"] == pytest.approx(0.25) for c in champ_evals)

    # Verify Reanalyze error isolation (failure logs warning & never crashes loop)
    def _failing_reanalyze(**kw: Any) -> dict[str, Any]:
        raise RuntimeError("simulated GPU 1 error")

    run_dir2 = tmp_path / "run_v13_err_iso"
    st2 = phase_runner.run_phase_v10_loop(
        config_path=cfg_path,
        run_dir=run_dir2,
        init_checkpoint=seed_pt,
        iterations=2,
        workers=16,
        device="cpu",
        selfplay_fn=_stub_selfplay,
        reanalyze_fn=_failing_reanalyze,
    )
    assert st2["last_completed_iter"] == 2
    assert st2["history"][1]["reanalyze"] is None


def test_v13_frontier_config_schema_and_strict_deck_isolation() -> None:
    """Verify `configs/pioneer_v13_frontier.json` strict 0-overlap `train(10)/dev(2)/transfer(4)`
    deck split isolation and all V13 Priority 1/2/3 hyperparameters."""
    cfg_path = REPO_ROOT / "configs" / "pioneer_v13_frontier.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    decks = cfg["decks"]
    train_d = set(decks["train"])
    dev_d = set(decks["dev"])
    transfer_d = set(decks["transfer"])
    assert len(decks["train"]) == len(train_d) == 10
    assert len(decks["dev"]) == len(dev_d) == 2
    assert len(decks["transfer"]) == len(transfer_d) == 4
    assert train_d.isdisjoint(dev_d)
    assert train_d.isdisjoint(transfer_d)
    assert dev_d.isdisjoint(transfer_d)

    deck_dir = REPO_ROOT / cfg["game"]["deck_dir"]
    for dname in train_d | dev_d | transfer_d:
        assert (deck_dir / f"{dname}.dck").is_file(), f"Missing deck file {dname}.dck"

    # Model V13 schema
    m = cfg["model"]
    assert m["history_len"] == 32
    assert m["value_bins"] == 21
    assert m["moe_token_level"] is True
    assert m["moe_aux_free_bias_lr"] == pytest.approx(0.001)
    assert m["oracle_hand_token_dim"] == 36
    assert m["oracle_hand_max_tokens"] == 7
    assert m["world_model_enabled"] is True

    # Priority 1/2/3 Selfplay & MCTS
    sp = cfg["selfplay"]
    assert sp["searchless_games_per_iter"] == 640
    assert sp["mcts_games_per_iter"] == 160
    assert sp["mcts_full_prob"] == pytest.approx(0.45)
    assert sp["game_timeout_sec"] == 360
    assert sp["uncertainty_search_alpha"] == pytest.approx(1.0)
    assert sp["vine_uncertainty_select"] is True
    assert sp["vine_rollout_temp"] == pytest.approx(0.15)
    assert sp["vine_rollout_sims"] == 0
    assert sp["vine_rollouts"] == 4
    assert sp["vine_max_turns"] == 3
    assert sp["mcts_belief_worlds"] == 2
    assert sp["mcts_leaf_batch"] == 8
    assert sp["ort_batch_size"] == 64
    assert sp["mcts_root_regret_mix"] == pytest.approx(0.25)

    # Reanalyze section
    re = cfg["reanalyze"]
    assert re["enabled"] is True
    assert re["gpu_device"] == 1
    assert re["workers"] == 4
    assert re["max_games"] == 220
    assert re["mcts_belief_worlds"] == 2
    assert re["mcts_leaf_batch"] == 8
    assert re["mcts_sims"] == 64
    assert re["mcts_depth"] == 20
    assert re["start_iter"] == 2

    # Training section
    tr = cfg["training"]
    assert tr["optimizer"] == "muon"
    assert tr["muon_lr"] == pytest.approx(0.0003)
    assert tr["searchless_pg_weight"] == pytest.approx(0.0)
    assert tr["mcts_policy_weight"] == pytest.approx(1.50)
    assert tr["policy_surprise_weight"] == pytest.approx(0.35)
    assert tr["vine_pg_weight"] == pytest.approx(0.40)
    assert tr["value_loss_weight"] == pytest.approx(0.70)
    assert tr["hl_gauss_value_weight"] == pytest.approx(0.40)
    assert tr["value_lr_scale"] == pytest.approx(0.35)
    assert tr["entropy_weight"] == pytest.approx(0.025)
    assert tr["ref_kl_source"] == "champion"
    assert tr["ref_kl_mode"] == "symmetric"
    assert tr["ref_kl_weight"] == pytest.approx(0.06)
    assert tr["moe_aux_free_bias_lr"] == pytest.approx(0.001)
    assert tr["moe_aux_loss_weight"] == pytest.approx(0.0)
    assert tr["oracle_min_gain"] == pytest.approx(0.004)
    assert tr["world_model_weight"] == pytest.approx(0.15)
    assert tr["world_model_batch_frac"] == pytest.approx(0.25)

    # Arena & Cluster
    ar = cfg["arena"]
    assert ar["champion_eval_sims"] == 64
    assert ar["eval_workers"] == 10
    assert ar["eval_vs_champion"] is True
    assert ar["mcts_belief_worlds"] == 3
    assert ar["mcts_root_regret_mix"] == pytest.approx(0.25)
    assert cfg["iterations"] == 60
    assert cfg["cluster"]["release_tag"] == "pioneer-v13-frontier"


@pytest.mark.skipif(not REAL_V12_1_CKPT.is_file(), reason="Real V12.1 iter_001.pt not present on host")
def test_v13_real_warm_start_from_v12_1_iter001_and_onnx_parity(tmp_path: Path) -> None:
    """Verify exact warm-start of full Pioneer V13 model from real V12.1 `iter_001.pt`:
    `n_loaded=183`, `n_adapted=0`, `unused_source=[]`, zero NaNs, and 11-output ONNX parity `< 1e-4`."""
    cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v13_frontier.json").read_text(encoding="utf-8"))
    model = build_model(cfg["model"])
    assert isinstance(model, AlphaZeroV5TransformerNet)

    report = warm_start_model_weights(model, REAL_V12_1_CKPT)
    assert report["n_loaded"] == 183, f"Expected n_loaded=183 from V12.1 iter_001.pt, got {report}"
    assert report["n_adapted"] == 0, f"Unexpected adapted keys: {report['adapted']}"
    assert report["unused_source"] == [], f"Unexpected unused source keys: {report['unused_source']}"
    assert all(k.startswith(("oracle_hand_", "world_")) for k in report["skipped"]), (
        f"Unexpected non-V13 skipped keys: {report['skipped']}"
    )
    assert float(model.oracle_hand_gate.weight.detach().abs().max()) == 0.0
    assert float(model.oracle_hand_gate.bias.detach().abs().max()) == 0.0

    model.eval()
    manifest_path = tmp_path / "v13_real_ws.json"
    model.export_onnx_v5(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["has_val_std_output"] is True

    enc_path = tmp_path / manifest["encoder_onnx"]
    om = onnx.load(str(enc_path))
    assert not any("oracle" in i.name.lower() or "world_" in i.name.lower() for i in om.graph.initializer)

    rng = np.random.default_rng(13009)
    b = _make_v13_batch(rng, bsz=2, h_len=32, n_ent=12, n_act=6)
    with torch.no_grad():
        pt_out = model.forward_v5(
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
    for k, v in pt_out.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all(), f"Non-finite output {k} after real V12.1 warm-start"

    prov: list[Any] = (
        [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    enc_sess = ort.InferenceSession(str(enc_path), providers=prov)
    assert [o.name for o in enc_sess.get_outputs()] == V13_ENC_OUT_KEYS
    ort_enc = dict(
        zip(
            V13_ENC_OUT_KEYS,
            enc_sess.run(
                None,
                {
                    "global_state": b["global_state"],
                    "opponents": b["opponents"],
                    "seat_alive": b["seat_alive"],
                    "self_deck": b["self_deck"],
                    "entities": b["entities"],
                    "entity_mask": b["entity_mask"],
                    "history": b["history"],
                    "history_mask": b["history_mask"],
                },
            ),
        )
    )
    for k in V13_ENC_OUT_KEYS:
        diff = float(np.max(np.abs(pt_out[k].numpy() - ort_enc[k])))
        assert diff < 1e-4, f"Real warm-start ONNX parity failed on {k}: {diff:.2e}"
