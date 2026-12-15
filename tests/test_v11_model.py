"""Unit tests for V11 DeepSeek-MoE + Universal Public Action-History Transformer.

Covers:
1. V11 universal public action-history feature schema (8 x 16d, zero hidden info / zero card or deck IDs).
2. Exact PyTorch <-> ONNX Runtime numerical parity (< 1e-5) across dynamic (B, H, E) shapes,
   including (H=1 masked empty, E=4), (H=3, E=12), (H=8, E=24), B=1 and B=4, plus sparse MoE Gather verification.
3. save_bundle -> load_any_checkpoint round-trip (.pt and .json manifest) preserving exact weights & outputs.
4. MoE load-balancing auxiliary loss (finite, >= 0) and non-zero gradient flow into router + ALL experts
   (plus strict Oracle Critic gradient isolation).
5. 100% backward compatibility with V9/V10 (history_dim=0, moe_num_experts=0) unchanged 6-input ONNX
   and legacy checkpoint loading, plus MoE-only and History-only ablation modes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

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
    V11_HISTORY_FEATURES,
    V11_HISTORY_LEN,
)
from mtg_alphazero.model import (
    AlphaZeroV5TransformerNet,
    _V5TransformerBlock,
    _V11MoETransformerBlock,
    build_model,
    load_any_checkpoint,
)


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


def _make_v11_batch(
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
    alive_rows = []
    for b in range(bsz):
        if b % 2 == 0:
            alive_rows.append([1.0, 1.0, 0.0, 0.0])  # 1v1 Constructed / Pioneer
        else:
            alive_rows.append([1.0, 1.0, 1.0, 1.0])  # 4P EDH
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
        if bsz > 1 and h_len >= 3:
            # Mix partial history lengths across batch rows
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


def test_v11_history_feature_schema() -> None:
    expected = (
        "actor_is_self",
        "turns_ago_norm",
        "phase_norm",
        "is_own_turn",
        "is_play_land",
        "is_cast_spell",
        "is_activate_ability",
        "is_combat_action",
        "is_subchoice_or_discard",
        "spell_cmc_norm",
        "is_instant_speed",
        "is_creature_card",
        "is_noncreature_spell",
        "card_to_graveyard",
        "actor_open_mana_after_norm",
        "stack_depth_norm",
    )
    assert V11_HISTORY_LEN == 8
    assert V11_HISTORY_FEATURES == expected
    assert V11_HISTORY_DIM == 16
    assert len(set(V11_HISTORY_FEATURES)) == 16


def test_v11_moe_history_onnx_parity_and_sparse_routing(tmp_path: Path) -> None:
    """Verify V11 MoE + History PyTorch <-> ONNX Runtime exact parity (< 1e-5) across dynamic (B, H, E)."""
    torch.manual_seed(20261212)
    model = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 128,
            "num_layers": 2,
            "num_heads": 4,
            "moe_num_experts": 8,
            "moe_top_k": 2,
            "moe_shared_ffn": 128,
            "moe_expert_ffn": 96,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(model, AlphaZeroV5TransformerNet)
    assert model.is_v9 and model.is_v11
    assert model.history_dim == V11_HISTORY_DIM
    assert model.history_len == V11_HISTORY_LEN
    assert model.moe_num_experts == 8
    assert model.moe_top_k == 2
    assert model.moe_shared_ffn == 128
    assert model.moe_expert_ffn == 96
    assert all(isinstance(blk, _V11MoETransformerBlock) for blk in model.blocks)
    model.eval()

    manifest_path = tmp_path / "model_v11.json"
    model.export_onnx_v5(manifest_path, metadata={"arch": "v11_moe_transformer"})
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["history_dim"] == V11_HISTORY_DIM
    assert manifest["history_len"] == V11_HISTORY_LEN
    assert manifest["moe_num_experts"] == 8
    assert manifest["moe_top_k"] == 2
    assert manifest["moe_shared_ffn"] == 128
    assert manifest["moe_expert_ffn"] == 96
    assert manifest["history_features"] == list(V11_HISTORY_FEATURES)

    enc_onnx_path = tmp_path / manifest["encoder_onnx"]
    ptr_onnx_path = tmp_path / manifest["pointer_onnx"]
    assert enc_onnx_path.is_file() and ptr_onnx_path.is_file()

    # Inspect ONNX graph: dynamic TopK + Gather on expert weights (zero inactive-expert FLOPs) & zero leaks
    om = onnx.load(str(enc_onnx_path))
    op_types = {n.op_type for n in om.graph.node}
    assert "TopK" in op_types
    assert "Gather" in op_types
    assert "OneHot" not in op_types, "Training-only moe_aux_loss OneHot must not appear in ONNX"

    gather_sources = {n.input[0] for n in om.graph.node if n.op_type == "Gather"}
    for layer_idx in range(2):
        for pname in ("w1", "b1", "w2", "b2"):
            assert any(f"blocks.{layer_idx}.{pname}" in src for src in gather_sources), (
                f"Expected dynamic Gather on blocks.{layer_idx}.{pname}, got {gather_sources}"
            )
    matmul_inputs = [inp for n in om.graph.node if n.op_type == "MatMul" for inp in n.input]
    assert not any("w1" in x or "w2" in x for x in matmul_inputs), (
        "Full expert tensor w1/w2 must be dynamically gathered before MatMul"
    )
    init_names = [i.name for i in om.graph.initializer]
    assert not any("oracle" in n.lower() or "priv" in n.lower() or "delta" in n.lower() for n in init_names)

    enc_sess = ort.InferenceSession(str(enc_onnx_path), providers=["CPUExecutionProvider"])
    ptr_sess = ort.InferenceSession(str(ptr_onnx_path), providers=["CPUExecutionProvider"])

    in_names = [i.name for i in enc_sess.get_inputs()]
    out_names = [o.name for o in enc_sess.get_outputs()]
    assert in_names == [
        "global_state",
        "opponents",
        "seat_alive",
        "self_deck",
        "entities",
        "entity_mask",
        "history",
        "history_mask",
    ]
    assert out_names == ENC_OUT_KEYS
    assert "moe_aux_loss" not in out_names and "moe_router_probs" not in out_names

    rng = np.random.default_rng(11011)
    test_cases = [
        (1, 1, True, 4, False),
        (1, 3, False, 12, False),
        (1, 8, False, 24, False),
        (4, 1, True, 4, False),
        (4, 3, False, 12, False),
        (4, 8, False, 24, False),
        # Also verify H > history_len truncation and E=1 masked-empty entities
        (2, 10, False, 1, True),
    ]
    for bsz, h_len, empty_hist, n_ent, empty_ent in test_cases:
        batch = _make_v11_batch(
            rng,
            bsz=bsz,
            h_len=h_len,
            n_ent=n_ent,
            n_act=7,
            masked_empty_hist=empty_hist,
            masked_empty_ent=empty_ent,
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
        ort_enc_outs = enc_sess.run(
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
        ort_enc_map = dict(zip(ENC_OUT_KEYS, ort_enc_outs))
        for k in ENC_OUT_KEYS:
            pv = pt_out[k].numpy()
            ov = ort_enc_map[k]
            assert pv.shape == ov.shape, f"Shape mismatch on {k} for (B={bsz}, H={h_len}, E={n_ent})"
            max_abs = float(np.max(np.abs(pv - ov)))
            assert max_abs < 1e-5, (
                f"Encoder parity failed on {k} for (B={bsz}, H={h_len}, empty={empty_hist}, E={n_ent}): {max_abs:.2e}"
            )

        # Verify pointer graph end-to-end parity using ONNX encoder outputs
        ort_logits, ort_next_ar = ptr_sess.run(
            None,
            {
                "seats": ort_enc_map["seats"],
                "table_ctx": ort_enc_map["table_ctx"],
                "ent_h": ort_enc_map["ent_h"],
                "ent_mean": ort_enc_map["ent_mean"],
                "entity_mask": batch["entity_mask"],
                "ar_ctx": ort_enc_map["init_ar_ctx"],
                "actions": batch["actions"],
                "offsets": batch["offsets"],
                "target_seats": batch["target_seats"],
                "target_entities": batch["target_entities"],
                "action_mask": batch["action_mask"],
            },
        )
        assert float(np.max(np.abs(pt_out["logits"].numpy() - ort_logits))) < 1e-5
        assert float(np.max(np.abs(pt_out["next_ar_ctx"].numpy() - ort_next_ar))) < 1e-5

    # Verify empty-history invariance (None == H=1 masked == H=8 masked) and non-empty sensitivity
    b1 = _make_v11_batch(rng, bsz=1, h_len=4, n_ent=6, masked_empty_hist=False)
    with torch.no_grad():
        enc_none = model.encode_v5(
            torch.from_numpy(b1["global_state"]),
            torch.from_numpy(b1["opponents"]),
            torch.from_numpy(b1["seat_alive"]),
            torch.from_numpy(b1["entities"]),
            torch.from_numpy(b1["entity_mask"]),
            self_deck=torch.from_numpy(b1["self_deck"]),
            history=None,
            history_mask=None,
        )
        enc_h1_empty = model.encode_v5(
            torch.from_numpy(b1["global_state"]),
            torch.from_numpy(b1["opponents"]),
            torch.from_numpy(b1["seat_alive"]),
            torch.from_numpy(b1["entities"]),
            torch.from_numpy(b1["entity_mask"]),
            self_deck=torch.from_numpy(b1["self_deck"]),
            history=torch.randn(1, 1, V11_HISTORY_DIM),
            history_mask=torch.zeros(1, 1),
        )
        enc_h8_empty = model.encode_v5(
            torch.from_numpy(b1["global_state"]),
            torch.from_numpy(b1["opponents"]),
            torch.from_numpy(b1["seat_alive"]),
            torch.from_numpy(b1["entities"]),
            torch.from_numpy(b1["entity_mask"]),
            self_deck=torch.from_numpy(b1["self_deck"]),
            history=torch.randn(1, 8, V11_HISTORY_DIM),
            history_mask=torch.zeros(1, 8),
        )
        enc_active = model.encode_v5(
            torch.from_numpy(b1["global_state"]),
            torch.from_numpy(b1["opponents"]),
            torch.from_numpy(b1["seat_alive"]),
            torch.from_numpy(b1["entities"]),
            torch.from_numpy(b1["entity_mask"]),
            self_deck=torch.from_numpy(b1["self_deck"]),
            history=torch.from_numpy(b1["history"]),
            history_mask=torch.from_numpy(b1["history_mask"]),
        )
    for k in ENC_OUT_KEYS:
        torch.testing.assert_close(enc_none[k], enc_h1_empty[k], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(enc_none[k], enc_h8_empty[k], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(enc_none["seats"], enc_active["seats"], atol=1e-4), (
        "Active public history tokens should influence seat representations"
    )


def test_v11_save_bundle_and_reload_roundtrip(tmp_path: Path) -> None:
    """Verify save_bundle -> load_any_checkpoint (.pt & .json) preserves exact V11 weights and outputs."""
    torch.manual_seed(20261213)
    model = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "moe_num_experts": 6,
            "moe_top_k": 2,
            "moe_shared_ffn": 96,
            "moe_expert_ffn": 80,
            "history_dim": V11_HISTORY_DIM,
            "history_len": V11_HISTORY_LEN,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(model, AlphaZeroV5TransformerNet)
    model.eval()

    pt_path = tmp_path / "v11_ckpt.pt"
    json_path = tmp_path / "v11_ckpt.json"
    model.save_bundle(pt_path, json_path, metadata={"iteration": 5, "arch": "v11_moe_transformer"})

    reloaded_pt, meta_pt = load_any_checkpoint(pt_path)
    reloaded_js, meta_js = load_any_checkpoint(json_path)
    assert isinstance(reloaded_pt, AlphaZeroV5TransformerNet)
    assert isinstance(reloaded_js, AlphaZeroV5TransformerNet)
    assert meta_pt["iteration"] == 5 and meta_js["iteration"] == 5

    for loaded in (reloaded_pt, reloaded_js):
        loaded.eval()
        assert loaded.history_dim == model.history_dim == V11_HISTORY_DIM
        assert loaded.history_len == model.history_len == V11_HISTORY_LEN
        assert loaded.moe_num_experts == model.moe_num_experts == 6
        assert loaded.moe_top_k == model.moe_top_k == 2
        assert loaded.moe_shared_ffn == model.moe_shared_ffn == 96
        assert loaded.moe_expert_ffn == model.moe_expert_ffn == 80
        src_sd = model.state_dict()
        dst_sd = loaded.state_dict()
        assert set(src_sd.keys()) == set(dst_sd.keys())
        for k in src_sd:
            torch.testing.assert_close(dst_sd[k], src_sd[k], atol=0.0, rtol=0.0)

    rng = np.random.default_rng(1313)
    batch = _make_v11_batch(rng, bsz=3, h_len=5, n_ent=8, n_act=6)
    kwargs = {
        "global_state": torch.from_numpy(batch["global_state"]),
        "opponents": torch.from_numpy(batch["opponents"]),
        "seat_alive": torch.from_numpy(batch["seat_alive"]),
        "actions": torch.from_numpy(batch["actions"]),
        "offsets": torch.from_numpy(batch["offsets"]),
        "entities": torch.from_numpy(batch["entities"]),
        "entity_mask": torch.from_numpy(batch["entity_mask"]),
        "target_seats": torch.from_numpy(batch["target_seats"]),
        "target_entities": torch.from_numpy(batch["target_entities"]),
        "action_mask": torch.from_numpy(batch["action_mask"]),
        "self_deck": torch.from_numpy(batch["self_deck"]),
        "history": torch.from_numpy(batch["history"]),
        "history_mask": torch.from_numpy(batch["history_mask"]),
    }
    with torch.no_grad():
        out_orig = model.forward_v5(**kwargs)
        out_pt = reloaded_pt.forward_v5(**kwargs)
        out_js = reloaded_js.forward_v5(**kwargs)
    for k in ENC_OUT_KEYS + ["logits", "next_ar_ctx", "moe_aux_loss", "moe_router_probs"]:
        torch.testing.assert_close(out_pt[k], out_orig[k], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_js[k], out_orig[k], atol=1e-6, rtol=1e-6)


def test_v11_moe_aux_loss_and_gradients() -> None:
    """Verify moe_aux_loss is finite, >= 0, and backprops non-zero gradients to router and all experts."""
    torch.manual_seed(20261214)
    num_experts = 4
    top_k = 2
    model = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "moe_num_experts": num_experts,
            "moe_top_k": top_k,
            "moe_shared_ffn": 64,
            "moe_expert_ffn": 64,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(model, AlphaZeroV5TransformerNet)
    model.train()
    rng = np.random.default_rng(1414)

    # 1. Verify moe_aux_loss ALONE is finite, >= 0, and backprops non-zero gradients into moe_router_fc1/fc2
    #    (With B=1 and top_k=2 < num_experts=4, f_i is strictly imbalanced so aux loss > 0.)
    b1 = _make_v11_batch(rng, bsz=1, h_len=4, n_ent=6)
    model.zero_grad()
    enc1 = model.encode_v5(
        torch.from_numpy(b1["global_state"]),
        torch.from_numpy(b1["opponents"]),
        torch.from_numpy(b1["seat_alive"]),
        torch.from_numpy(b1["entities"]),
        torch.from_numpy(b1["entity_mask"]),
        self_deck=torch.from_numpy(b1["self_deck"]),
        history=torch.from_numpy(b1["history"]),
        history_mask=torch.from_numpy(b1["history_mask"]),
    )
    aux1 = enc1["moe_aux_loss"]
    rprobs1 = enc1["moe_router_probs"]
    assert aux1.ndim == 0 and torch.isfinite(aux1) and float(aux1.item()) >= 0.0
    assert float(aux1.item()) > 0.0, "Imbalanced B=1 routing must produce strictly positive moe_aux_loss"
    assert rprobs1.shape == (1, num_experts)
    torch.testing.assert_close(rprobs1.sum(dim=-1), torch.ones(1), atol=1e-6, rtol=1e-6)
    aux1.backward()
    for pname, p in [
        ("moe_router_fc1.weight", model.moe_router_fc1.weight),
        ("moe_router_fc1.bias", model.moe_router_fc1.bias),
        ("moe_router_fc2.weight", model.moe_router_fc2.weight),
        ("moe_router_fc2.bias", model.moe_router_fc2.bias),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad on {pname}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad from moe_aux_loss on {pname}"

    # 2. Verify combined task + moe_aux_loss over a diverse batch activates and trains router + ALL experts + history
    #    Use a high-variance batch so all 4 experts are chosen across the batch.
    b_div = _make_v11_batch(rng, bsz=32, h_len=6, n_ent=8)
    b_div["global_state"] *= 3.0
    b_div["self_deck"] *= 3.0
    model.zero_grad()
    out = model.forward_v5(
        global_state=torch.from_numpy(b_div["global_state"]),
        opponents=torch.from_numpy(b_div["opponents"]),
        seat_alive=torch.from_numpy(b_div["seat_alive"]),
        actions=torch.from_numpy(b_div["actions"]),
        offsets=torch.from_numpy(b_div["offsets"]),
        entities=torch.from_numpy(b_div["entities"]),
        entity_mask=torch.from_numpy(b_div["entity_mask"]),
        target_seats=torch.from_numpy(b_div["target_seats"]),
        target_entities=torch.from_numpy(b_div["target_entities"]),
        action_mask=torch.from_numpy(b_div["action_mask"]),
        self_deck=torch.from_numpy(b_div["self_deck"]),
        history=torch.from_numpy(b_div["history"]),
        history_mask=torch.from_numpy(b_div["history_mask"]),
    )
    aux_b = out["moe_aux_loss"]
    assert torch.isfinite(aux_b) and float(aux_b.item()) >= 0.0
    loss = out["logits"].pow(2).mean() + out["values"].pow(2).mean() + 0.05 * aux_b
    loss.backward()

    for pname, p in [
        ("moe_router_fc1.weight", model.moe_router_fc1.weight),
        ("moe_router_fc2.weight", model.moe_router_fc2.weight),
        ("hist_fc.weight", model.hist_fc.weight),
        ("hist_type_emb", model.hist_type_emb),
        ("hist_pos_emb", model.hist_pos_emb),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum().item()) > 0.0, f"Expected non-zero grad on {pname}"

    for l_idx, blk in enumerate(model.blocks):
        assert isinstance(blk, _V11MoETransformerBlock)
        assert blk.sh_fc1.weight.grad is not None and float(blk.sh_fc1.weight.grad.abs().sum().item()) > 0.0
        assert blk.sh_fc2.weight.grad is not None and float(blk.sh_fc2.weight.grad.abs().sum().item()) > 0.0
        for p_label, p_tensor in [("w1", blk.w1), ("b1", blk.b1), ("w2", blk.w2), ("b2", blk.b2)]:
            assert p_tensor.grad is not None and torch.isfinite(p_tensor.grad).all()
            for e in range(num_experts):
                e_grad_norm = float(p_tensor.grad[e].abs().sum().item())
                assert e_grad_norm > 0.0, f"Layer {l_idx} expert {e} {p_label} received zero gradient"

    # 3. Verify training-only Suphx Oracle Critic STILL never leaks privileged gradients into V11 public trunk
    model.zero_grad()
    enc_o = model.encode_v5(
        torch.from_numpy(b1["global_state"]),
        torch.from_numpy(b1["opponents"]),
        torch.from_numpy(b1["seat_alive"]),
        torch.from_numpy(b1["entities"]),
        torch.from_numpy(b1["entity_mask"]),
        self_deck=torch.from_numpy(b1["self_deck"]),
        history=torch.from_numpy(b1["history"]),
        history_mask=torch.from_numpy(b1["history_mask"]),
    )
    priv = torch.from_numpy(rng.normal(size=(1, OPP_SLOTS, V9_ORACLE_PRIV_DIM)).astype(np.float32))
    orc = model.oracle_critic_forward(enc_o["seats"], torch.from_numpy(b1["seat_alive"]), priv)
    orc["oracle_seat_logits"][:, 0].mean().backward()
    assert model.oracle_fc1.weight.grad is not None and torch.isfinite(model.oracle_fc1.weight.grad).all()
    assert model.blocks[0].w1.grad is None, "Oracle gradients must never leak into MoE experts"
    assert model.moe_router_fc1.weight.grad is None, "Oracle gradients must never leak into MoE router"
    assert model.hist_fc.weight.grad is None, "Oracle gradients must never leak into history encoder"


def test_v9_v10_backward_compatibility_unchanged_6_input_onnx(tmp_path: Path) -> None:
    """Verify V9/V10 (history_dim=0, moe_num_experts=0) exports unchanged 6-input ONNX and loads legacy checkpoints."""
    torch.manual_seed(20261215)
    m9 = build_model(
        {
            "arch": "v9_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(m9, AlphaZeroV5TransformerNet)
    assert m9.is_v9 and not m9.is_v11
    assert m9.history_dim == 0 and m9.moe_num_experts == 0
    assert all(isinstance(blk, _V5TransformerBlock) for blk in m9.blocks)
    assert not hasattr(m9, "hist_fc") and not hasattr(m9, "moe_router_fc1")
    m9.eval()

    v9_pt = tmp_path / "v9.pt"
    v9_manifest = tmp_path / "v9.json"
    m9.save_bundle(v9_pt, v9_manifest, metadata={"arch": "v9_transformer"})

    manifest = json.loads(v9_manifest.read_text(encoding="utf-8"))
    assert "history_features" not in manifest
    enc_sess = ort.InferenceSession(str(tmp_path / manifest["encoder_onnx"]), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in enc_sess.get_inputs()]
    out_names = [o.name for o in enc_sess.get_outputs()]
    assert in_names == ["global_state", "opponents", "seat_alive", "self_deck", "entities", "entity_mask"]
    assert out_names == ENC_OUT_KEYS

    rng = np.random.default_rng(1515)
    b = _make_v11_batch(rng, bsz=2, h_len=1, n_ent=6)
    with torch.no_grad():
        pt_enc = m9.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
        )
    assert "moe_aux_loss" not in pt_enc and "moe_router_probs" not in pt_enc
    ort_outs = enc_sess.run(
        None,
        {
            "global_state": b["global_state"],
            "opponents": b["opponents"],
            "seat_alive": b["seat_alive"],
            "self_deck": b["self_deck"],
            "entities": b["entities"],
            "entity_mask": b["entity_mask"],
        },
    )
    for k, ov in zip(ENC_OUT_KEYS, ort_outs):
        assert float(np.max(np.abs(pt_enc[k].numpy() - ov))) < 1e-5

    # Simulate a legacy V9/V10 .pt checkpoint written before V11 keys existed
    raw_ckpt = torch.load(v9_pt, map_location="cpu", weights_only=True)
    for k in ("history_dim", "history_len", "moe_num_experts", "moe_top_k", "moe_shared_ffn", "moe_expert_ffn"):
        raw_ckpt.pop(k, None)
    legacy_pt = tmp_path / "legacy_v9.pt"
    torch.save(raw_ckpt, legacy_pt)
    loaded_legacy, _ = load_any_checkpoint(legacy_pt)
    assert isinstance(loaded_legacy, AlphaZeroV5TransformerNet)
    assert loaded_legacy.is_v9 and not loaded_legacy.is_v11
    loaded_legacy.eval()
    with torch.no_grad():
        pt_leg = loaded_legacy.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
        )
    torch.testing.assert_close(pt_leg["values"], pt_enc["values"], atol=1e-6, rtol=1e-6)


def test_v11_ablation_modes_moe_only_and_history_only(tmp_path: Path) -> None:
    """Verify MoE-only (history_dim=0) and History-only (moe_num_experts=0) export and match ONNX < 1e-5."""
    rng = np.random.default_rng(1616)
    b = _make_v11_batch(rng, bsz=2, h_len=5, n_ent=7)

    # 1. MoE-only (no history -> 6-input V9 ONNX with MoE blocks)
    torch.manual_seed(1601)
    m_moe = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "history_dim": 0,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(m_moe, AlphaZeroV5TransformerNet)
    m_moe.eval()
    moe_json = tmp_path / "moe_only.json"
    m_moe.export_onnx_v5(moe_json)
    moe_sess = ort.InferenceSession(str(tmp_path / "moe_only_encoder.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in moe_sess.get_inputs()] == [
        "global_state", "opponents", "seat_alive", "self_deck", "entities", "entity_mask"
    ]
    with torch.no_grad():
        pt_moe = m_moe.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
        )
    ort_moe = moe_sess.run(
        None,
        {
            "global_state": b["global_state"],
            "opponents": b["opponents"],
            "seat_alive": b["seat_alive"],
            "self_deck": b["self_deck"],
            "entities": b["entities"],
            "entity_mask": b["entity_mask"],
        },
    )
    for k, ov in zip(ENC_OUT_KEYS, ort_moe):
        assert float(np.max(np.abs(pt_moe[k].numpy() - ov))) < 1e-5

    # 2. History-only (dense FFN -> 8-input V11 ONNX with _V5TransformerBlock)
    torch.manual_seed(1602)
    m_hist = build_model(
        {
            "arch": "v11_moe_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "history_dim": V11_HISTORY_DIM,
            "history_len": V11_HISTORY_LEN,
            "moe_num_experts": 0,
            "dropout": 0.0,
            "value_dropout": 0.0,
        }
    )
    assert isinstance(m_hist, AlphaZeroV5TransformerNet)
    assert all(isinstance(blk, _V5TransformerBlock) for blk in m_hist.blocks)
    m_hist.eval()
    hist_json = tmp_path / "hist_only.json"
    m_hist.export_onnx_v5(hist_json)
    hist_sess = ort.InferenceSession(str(tmp_path / "hist_only_encoder.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in hist_sess.get_inputs()] == [
        "global_state", "opponents", "seat_alive", "self_deck", "entities", "entity_mask", "history", "history_mask"
    ]
    with torch.no_grad():
        pt_hist = m_hist.encode_v5(
            torch.from_numpy(b["global_state"]),
            torch.from_numpy(b["opponents"]),
            torch.from_numpy(b["seat_alive"]),
            torch.from_numpy(b["entities"]),
            torch.from_numpy(b["entity_mask"]),
            self_deck=torch.from_numpy(b["self_deck"]),
            history=torch.from_numpy(b["history"]),
            history_mask=torch.from_numpy(b["history_mask"]),
        )
    ort_hist = hist_sess.run(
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
    )
    for k, ov in zip(ENC_OUT_KEYS, ort_hist):
        assert float(np.max(np.abs(pt_hist[k].numpy() - ov))) < 1e-5
