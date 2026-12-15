"""Verify exact numerical parity between PyTorch (V1, V3 & V4+Text) and Java AlphaZeroNet + OracleTextEncoder (< 1e-5)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from mtg_alphazero.features import (
    ACTION_DIM,
    ENTITY_DIM,
    GLOBAL_DIM,
    OPP_DIM,
    OPP_SLOTS,
    STATE_DIM,
    V1_ACTION_DIM,
    V3_ACTION_DIM,
    V5_ACTION_DIM,
    V5_AUX_DELTA_DIM,
    V5_ENTITY_DIM,
    V5_GLOBAL_DIM,
    V5_OPP_DIM,
    V8_BELIEF_DIM,
    V8_OPP_DIM,
    V9_ACTION_DIM,
    V9_BELIEF_DIM,
    V9_DECK_BELIEF_DIM,
    V9_DECK_DIM,
    V9_ENTITY_DIM,
    V9_GLOBAL_DIM,
    V9_HAND_SEM_DIM,
    V9_OPP_DIM,
    V9_ORACLE_PRIV_DIM,
)
from mtg_alphazero.forge_env import JAVA_DIR, REPO_ROOT, ensure_onnxruntime_jar
from mtg_alphazero.model import (
    AlphaZeroPolicyValueNet,
    AlphaZeroV3Net,
    AlphaZeroV4Net,
    AlphaZeroV5TransformerNet,
    build_model,
    load_any_checkpoint,
)
from mtg_alphazero.text_encoder import (
    DEFAULT_TEXT_ENCODER_PATH,
    DEFAULT_TEXT_ENCODER_V5_PATH,
    OracleTextEncoder,
    OracleTextEncoderV5,
    normalize_oracle_text,
    write_dense_oracle_table,
)


def test_warm_start_preserves_baseline_ordering(tmp_path: Path) -> None:
    baseline = REPO_ROOT / "checkpoints" / "baseline_25param_transfer20.json"
    assert baseline.is_file()
    raw_w = np.asarray(json.loads(baseline.read_text(encoding="utf-8"))["weights"], dtype=np.float32)

    # V1 MLP warm-start
    model_v1 = AlphaZeroPolicyValueNet(hidden_dim=64)
    model_v1.warm_start_from_linear_baseline(baseline, mlp_init_scale=0.0)
    rng = np.random.default_rng(123)
    state = torch.from_numpy(rng.normal(size=(1, STATE_DIM)).astype(np.float32))
    acts_v1 = np.zeros((1, 5, V1_ACTION_DIM), dtype=np.float32)
    acts_v1[0, :, :25] = rng.normal(size=(5, 25)).astype(np.float32)
    offsets = torch.tensor([[0.0, 0.0, -0.6931, -0.6931, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        logits, val = model_v1(state, torch.from_numpy(acts_v1), offsets)
    expected = acts_v1[0, :, :25] @ raw_w + offsets[0].numpy()
    np.testing.assert_allclose(logits[0].numpy(), expected, atol=1e-5)
    assert abs(float(val.item())) < 1e-6

    # V3 Relational Attention warm-start
    model_v3 = AlphaZeroV3Net(hidden_dim=64, num_heads=4)
    model_v3.warm_start_from_linear_baseline(baseline, mlp_init_scale=0.0)
    g_state = torch.from_numpy(rng.normal(size=(1, GLOBAL_DIM)).astype(np.float32))
    opps = torch.from_numpy(rng.normal(size=(1, OPP_SLOTS, OPP_DIM)).astype(np.float32))
    seat_alive = torch.ones((1, 4), dtype=torch.float32)
    acts_v3 = np.zeros((1, 5, V3_ACTION_DIM), dtype=np.float32)
    acts_v3[0, :, :25] = acts_v1[0, :, :25]
    tgt_seats = torch.tensor([[-1, -1, 1, 2, 0]], dtype=torch.long)
    with torch.no_grad():
        out = model_v3.forward_v3(g_state, opps, seat_alive, torch.from_numpy(acts_v3), offsets, tgt_seats)
    np.testing.assert_allclose(out["logits"][0].numpy(), expected, atol=1e-5)
    np.testing.assert_allclose(out["seat_win_probs"][0].numpy(), np.full(4, 0.25), atol=1e-5)
    assert abs(float(out["values"][0].item()) - (-0.5)) < 1e-5

    # V4+Text Entity Attention warm-start
    model_v4 = AlphaZeroV4Net(hidden_dim=64, num_heads=4)
    model_v4.eval()
    model_v4.warm_start_from_linear_baseline(baseline, mlp_init_scale=0.0)
    ents = torch.from_numpy(rng.normal(size=(1, 6, ENTITY_DIM)).astype(np.float32))
    ent_mask = torch.ones((1, 6), dtype=torch.bool)
    acts_v4 = np.zeros((1, 5, ACTION_DIM), dtype=np.float32)
    acts_v4[0, :, :25] = acts_v1[0, :, :25]
    tgt_ents = torch.tensor([[-1, -1, 0, 2, 5]], dtype=torch.long)
    with torch.no_grad():
        out4 = model_v4.forward_v4(
            g_state, opps, seat_alive, torch.from_numpy(acts_v4), offsets,
            entities=ents, entity_mask=ent_mask, target_seats=tgt_seats, target_entities=tgt_ents,
        )
    np.testing.assert_allclose(out4["logits"][0].numpy(), expected, atol=1e-5)
    np.testing.assert_allclose(out4["seat_win_probs"][0].numpy(), np.full(4, 0.25), atol=1e-5)
    assert abs(float(out4["values"][0].item()) - (-0.5)) < 1e-5


def test_save_and_reload_bundle(tmp_path: Path) -> None:
    torch.manual_seed(7)
    # V1 bundle
    m1 = AlphaZeroPolicyValueNet(hidden_dim=32)
    m1.save_bundle(tmp_path / "v1.pt", tmp_path / "v1.json", metadata={"iteration": 3})
    m1_pt, meta_pt = load_any_checkpoint(tmp_path / "v1.pt")
    m1_js, meta_js = load_any_checkpoint(tmp_path / "v1.json")
    assert meta_pt["iteration"] == 3 and meta_js["iteration"] == 3
    s = torch.randn(2, STATE_DIM)
    a1 = torch.randn(2, 4, V1_ACTION_DIM)
    o = torch.zeros(2, 4)
    with torch.no_grad():
        l0, v0 = m1(s, a1, o)
        l1, v1 = m1_pt(s, a1, o)
        l2, v2 = m1_js(s, a1, o)
    torch.testing.assert_close(l0, l1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v0, v1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(l0, l2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v0, v2, atol=1e-5, rtol=1e-5)

    # V3 bundle
    m3 = AlphaZeroV3Net(hidden_dim=32, num_heads=4)
    m3.save_bundle(tmp_path / "v3.pt", tmp_path / "v3.json", metadata={"iteration": 5})
    m3_pt, meta3_pt = load_any_checkpoint(tmp_path / "v3.pt")
    m3_js, meta3_js = load_any_checkpoint(tmp_path / "v3.json")
    assert meta3_pt["iteration"] == 5 and meta3_js["iteration"] == 5
    g = torch.randn(2, GLOBAL_DIM)
    opp = torch.randn(2, OPP_SLOTS, OPP_DIM)
    alive = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
    a3 = torch.randn(2, 4, V3_ACTION_DIM)
    ts = torch.tensor([[-1, -1, 1, 3], [-1, 0, 1, -1]])
    with torch.no_grad():
        ol0, ov0 = m3(g, opp, alive, a3, o, ts)
        ol1, ov1 = m3_pt(g, opp, alive, a3, o, ts)
        ol2, ov2 = m3_js(g, opp, alive, a3, o, ts)
    torch.testing.assert_close(ol0, ol1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ov0, ov1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ol0, ol2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ov0, ov2, atol=1e-5, rtol=1e-5)

    # V4+Text bundle
    m4 = AlphaZeroV4Net(hidden_dim=32, num_heads=4)
    m4.eval()
    m4.save_bundle(tmp_path / "v4.pt", tmp_path / "v4.json", metadata={"iteration": 8})
    m4_pt, meta4_pt = load_any_checkpoint(tmp_path / "v4.pt")
    m4_js, meta4_js = load_any_checkpoint(tmp_path / "v4.json")
    m4_pt.eval()
    m4_js.eval()
    assert meta4_pt["iteration"] == 8 and meta4_js["iteration"] == 8
    ents = torch.randn(2, 5, ENTITY_DIM)
    emask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    a4 = torch.randn(2, 4, ACTION_DIM)
    te = torch.tensor([[-1, -1, 0, 2], [-1, 4, 1, -1]])
    with torch.no_grad():
        l40, v40 = m4(g, opp, alive, a4, o, ents, emask, ts, te)
        l41, v41 = m4_pt(g, opp, alive, a4, o, ents, emask, ts, te)
        l42, v42 = m4_js(g, opp, alive, a4, o, ents, emask, ts, te)
    torch.testing.assert_close(l40, l41, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v40, v41, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(l40, l42, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v40, v42, atol=1e-5, rtol=1e-5)


def _compile_standalone_java(tmp_path: Path) -> tuple[list[str], list[str]] | None:
    if not shutil.which("java"):
        return None
    args_file = JAVA_DIR / "java.args"
    cls_file = JAVA_DIR / "classes" / "forge" / "ai" / "anvil" / "AlphaZeroNet.class"
    if args_file.is_file() and cls_file.is_file():
        return (
            ["java", f"@{args_file}", "forge.ai.anvil.AlphaZeroNet"],
            ["java", f"@{args_file}", "forge.ai.anvil.OracleTextEncoder"],
        )

    gson_jar = Path("/usr/share/java/gson.jar")
    if shutil.which("javac") and gson_jar.is_file():
        ort_jar = ensure_onnxruntime_jar()
        cp = f"{gson_jar}:{ort_jar}"
        stub = tmp_path / "EdhFeatures.java"
        stub.write_text(
            f"package forge.ai.anvil;\n"
            f"public final class EdhFeatures {{\n"
            f"    public static final int STATE_DIM = {STATE_DIM};\n"
            f"    public static final int GLOBAL_DIM = {GLOBAL_DIM};\n"
            f"    public static final int OPP_SLOTS = {OPP_SLOTS};\n"
            f"    public static final int OPP_DIM = {OPP_DIM};\n"
            f"    public static final int ENTITY_DIM = {ENTITY_DIM};\n"
            f"    public static final int ACTION_DIM = {ACTION_DIM};\n"
            f"    public static final class Observation {{\n"
            f"        public final double[] globalState;\n"
            f"        public final double[][] opponents;\n"
            f"        public final double[] seatAlive;\n"
            f"        public final double[][] entities;\n"
            f"        public final int[] entityCardIds;\n"
            f"        public final int maxOppPower;\n"
            f"        public final int maxOppLife;\n"
            f"        public Observation(double[] g, double[][] o, double[] sa, double[][] ents, int[] ids, int mp, int ml) {{\n"
            f"            this.globalState = g; this.opponents = o; this.seatAlive = sa;\n"
            f"            this.entities = ents; this.entityCardIds = ids;\n"
            f"            this.maxOppPower = mp; this.maxOppLife = ml;\n"
            f"        }}\n"
            f"    }}\n"
            f"}}\n",
            encoding="utf-8",
        )
        cls_dir = tmp_path / "java_cls"
        cls_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "javac",
                "--release",
                "17",
                "-cp",
                cp,
                "-d",
                str(cls_dir),
                str(stub),
                str(JAVA_DIR / "OracleTextEncoder.java"),
                str(JAVA_DIR / "OnnxV5Net.java"),
                str(JAVA_DIR / "AlphaZeroNet.java"),
            ],
            check=True,
        )
        return (
            ["java", "-cp", f"{cls_dir}:{cp}", "forge.ai.anvil.AlphaZeroNet"],
            ["java", "-cp", f"{cls_dir}:{cp}", "forge.ai.anvil.OracleTextEncoder"],
        )
    return None


def test_pytorch_java_forward_parity(tmp_path: Path) -> None:
    """Verify exact numerical parity (< 1e-5) for V1, V3, V4+Text (4P, 3P, 0-entity), and OracleTextEncoder."""
    cmds = _compile_standalone_java(tmp_path)
    if cmds is None:
        pytest.skip("Java overlay not compiled and system gson.jar unavailable; run `mtg-alphazero build` first.")
    java_cmd, text_cmd = cmds

    # 0. OracleTextEncoder Python <-> Java parity on real MTG cards
    assert DEFAULT_TEXT_ENCODER_PATH.is_file()
    py_enc = OracleTextEncoder.load(DEFAULT_TEXT_ENCODER_PATH)
    test_cards = [
        (
            "Godo, Bandit Warlord",
            "Legendary Creature Human Barbarian",
            "When Godo, Bandit Warlord enters, you may search your library for an Equipment card, put it onto the battlefield, then shuffle.\nWhenever Godo attacks for the first time each turn, untap it and all Samurai you control. After this phase, there is an additional combat phase.",
        ),
        (
            "Helm of the Host",
            "Legendary Artifact Equipment",
            "At the beginning of combat on your turn, create a token that's a copy of equipped creature, except the token isn't legendary if equipped creature is legendary. That token gains haste.\nEquip {5}",
        ),
        (
            "Sol Ring",
            "Artifact",
            "{T}: Add {C}{C}.",
        ),
    ]
    for name, types, oracle in test_cards:
        py_vec = py_enc.encode(name, types, oracle)
        proc_t = subprocess.run(
            [*text_cmd, str(DEFAULT_TEXT_ENCODER_PATH), name, types, oracle],
            capture_output=True,
            text=True,
            check=True,
        )
        j_vec = np.asarray(json.loads(proc_t.stdout.strip().splitlines()[-1]), dtype=np.float32)
        np.testing.assert_allclose(j_vec, py_vec, atol=1e-5)
        assert float(np.linalg.norm(j_vec)) > 0.99

    # 1. V1 MLP parity
    torch.manual_seed(20261203)
    m_v1 = AlphaZeroPolicyValueNet(hidden_dim=64)
    m_v1.eval()
    v1_json = tmp_path / "model_v1.json"
    m_v1.export_java_json(v1_json)

    rng = np.random.default_rng(42)
    state = rng.normal(size=(STATE_DIM,)).astype(np.float32)
    actions_v1 = rng.normal(size=(7, V1_ACTION_DIM)).astype(np.float32)
    offsets = np.array([0.0, 0.0, -1.0986, -1.0986, -1.0986, 0.0, -0.6931], dtype=np.float32)
    inp_v1 = tmp_path / "input_v1.json"
    inp_v1.write_text(
        json.dumps({"state": state.tolist(), "actions": actions_v1.tolist(), "offsets": offsets.tolist()}),
        encoding="utf-8",
    )
    with torch.no_grad():
        pt_logits, pt_val = m_v1(
            torch.from_numpy(state).unsqueeze(0),
            torch.from_numpy(actions_v1).unsqueeze(0),
            torch.from_numpy(offsets).unsqueeze(0),
        )
        pt_probs = torch.softmax(pt_logits, dim=-1)[0].numpy()
        pt_logits_np = pt_logits[0].numpy()
        pt_val_f = float(pt_val.item())
    proc = subprocess.run([*java_cmd, str(v1_json), str(inp_v1)], capture_output=True, text=True, check=True)
    j_v1 = json.loads(proc.stdout.strip().splitlines()[-1])
    assert abs(j_v1["value"] - pt_val_f) < 1e-5
    np.testing.assert_allclose(np.asarray(j_v1["logits"]), pt_logits_np, atol=1e-5)
    np.testing.assert_allclose(np.asarray(j_v1["probs"]), pt_probs, atol=1e-5)

    # 2. V3 4-Seat Relational Attention parity
    torch.manual_seed(20261204)
    m_v3 = AlphaZeroV3Net(hidden_dim=64, num_heads=4)
    m_v3.eval()
    v3_json = tmp_path / "model_v3.json"
    m_v3.export_java_json(v3_json)

    for tag, alive_list in [("4p", [1.0, 1.0, 1.0, 1.0]), ("3p", [1.0, 1.0, 0.0, 1.0])]:
        g_state = rng.normal(size=(GLOBAL_DIM,)).astype(np.float32)
        opps = rng.normal(size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
        seat_alive = np.asarray(alive_list, dtype=np.float32)
        for j in range(OPP_SLOTS):
            if seat_alive[j + 1] < 0.5:
                opps[j] = 0.0
        acts_v3 = rng.normal(size=(7, V3_ACTION_DIM)).astype(np.float32)
        tgt_seats = np.array([-1, -1, 1, 2, 0, 3, -1], dtype=np.int64)
        group_ids = np.array([0, 1, 2, 2, 2, 3, 4], dtype=np.int64)
        v3_offsets = np.zeros(7, dtype=np.float32)
        inp_v3 = tmp_path / f"input_v3_{tag}.json"
        inp_v3.write_text(
            json.dumps(
                {
                    "global_state": g_state.tolist(),
                    "opponents": opps.tolist(),
                    "seat_alive": seat_alive.tolist(),
                    "actions": acts_v3.tolist(),
                    "offsets": v3_offsets.tolist(),
                    "target_seats": tgt_seats.tolist(),
                    "group_ids": group_ids.tolist(),
                }
            ),
            encoding="utf-8",
        )
        with torch.no_grad():
            out = m_v3.forward_v3(
                torch.from_numpy(g_state).unsqueeze(0),
                torch.from_numpy(opps).unsqueeze(0),
                torch.from_numpy(seat_alive).unsqueeze(0),
                torch.from_numpy(acts_v3).unsqueeze(0),
                torch.from_numpy(v3_offsets).unsqueeze(0),
                torch.from_numpy(tgt_seats).unsqueeze(0),
                group_ids=torch.from_numpy(group_ids).unsqueeze(0),
            )
            pt_v = float(out["values"][0].item())
            pt_swp = out["seat_win_probs"][0].numpy()
            pt_l = out["logits"][0].numpy()
            pt_lp = out["log_probs"][0].numpy()
            pt_p = out["log_probs"].exp()[0].numpy()
        proc3 = subprocess.run([*java_cmd, str(v3_json), str(inp_v3)], capture_output=True, text=True, check=True)
        j_v3 = json.loads(proc3.stdout.strip().splitlines()[-1])
        assert abs(j_v3["value"] - pt_v) < 1e-5
        np.testing.assert_allclose(np.asarray(j_v3["seat_win_probs"]), pt_swp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v3["logits"]), pt_l, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v3["log_probs"]), pt_lp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v3["probs"]), pt_p, atol=1e-5)

    # 3. V4+Text Entity Cross-Attention parity (4P with 10 entities, 3P endgame with 5 entities, AND 0-entity empty board!)
    torch.manual_seed(20261205)
    m_v4 = AlphaZeroV4Net(hidden_dim=64, num_heads=4, value_dropout=0.25)
    m_v4.eval()
    v4_json = tmp_path / "model_v4.json"
    m_v4.export_java_json(v4_json)

    for tag, alive_list, n_ent in [
        ("4p_10ent", [1.0, 1.0, 1.0, 1.0], 10),
        ("3p_5ent", [1.0, 1.0, 0.0, 1.0], 5),
        ("4p_0ent", [1.0, 1.0, 1.0, 1.0], 0),
    ]:
        g_state = rng.normal(size=(GLOBAL_DIM,)).astype(np.float32)
        opps = rng.normal(size=(OPP_SLOTS, OPP_DIM)).astype(np.float32)
        seat_alive = np.asarray(alive_list, dtype=np.float32)
        for j in range(OPP_SLOTS):
            if seat_alive[j + 1] < 0.5:
                opps[j] = 0.0
        ents = rng.normal(size=(n_ent, ENTITY_DIM)).astype(np.float32)
        acts_v4 = rng.normal(size=(7, ACTION_DIM)).astype(np.float32)
        tgt_seats = np.array([-1, -1, 1, 2, 0, 3, -1], dtype=np.int64)
        tgt_ents = np.array([-1, -1, 0, min(3, n_ent - 1), -1, min(4, n_ent - 1), -1], dtype=np.int64) if n_ent > 0 else np.full(7, -1, dtype=np.int64)
        group_ids = np.array([0, 1, 2, 2, 2, 3, 4], dtype=np.int64)
        v4_offsets = np.zeros(7, dtype=np.float32)
        inp_v4 = tmp_path / f"input_v4_{tag}.json"
        inp_v4.write_text(
            json.dumps(
                {
                    "global_state": g_state.tolist(),
                    "opponents": opps.tolist(),
                    "seat_alive": seat_alive.tolist(),
                    "entities": ents.tolist(),
                    "actions": acts_v4.tolist(),
                    "offsets": v4_offsets.tolist(),
                    "target_seats": tgt_seats.tolist(),
                    "target_entities": tgt_ents.tolist(),
                    "group_ids": group_ids.tolist(),
                }
            ),
            encoding="utf-8",
        )
        with torch.no_grad():
            ent_t = torch.from_numpy(ents).unsqueeze(0)
            emask_t = torch.ones((1, n_ent), dtype=torch.bool)
            out4 = m_v4.forward_v4(
                torch.from_numpy(g_state).unsqueeze(0),
                torch.from_numpy(opps).unsqueeze(0),
                torch.from_numpy(seat_alive).unsqueeze(0),
                torch.from_numpy(acts_v4).unsqueeze(0),
                torch.from_numpy(v4_offsets).unsqueeze(0),
                entities=ent_t,
                entity_mask=emask_t,
                target_seats=torch.from_numpy(tgt_seats).unsqueeze(0),
                target_entities=torch.from_numpy(tgt_ents).unsqueeze(0),
                group_ids=torch.from_numpy(group_ids).unsqueeze(0),
            )
            pt_v = float(out4["values"][0].item())
            pt_swp = out4["seat_win_probs"][0].numpy()
            pt_l = out4["logits"][0].numpy()
            pt_lp = out4["log_probs"][0].numpy()
            pt_p = out4["log_probs"].exp()[0].numpy()
        proc4 = subprocess.run([*java_cmd, str(v4_json), str(inp_v4)], capture_output=True, text=True, check=True)
        j_v4 = json.loads(proc4.stdout.strip().splitlines()[-1])
        assert abs(j_v4["value"] - pt_v) < 1e-5, f"{tag} value mismatch: {j_v4['value']} vs {pt_v}"
        np.testing.assert_allclose(np.asarray(j_v4["seat_win_probs"]), pt_swp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v4["logits"]), pt_l, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v4["log_probs"]), pt_lp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v4["probs"]), pt_p, atol=1e-5)
        assert abs(float(np.sum(j_v4["probs"])) - 1.0) < 1e-6


def test_hierarchical_softmax_no_target_count_dilution() -> None:
    """Two-level hierarchical softmax eliminates target-count inflation/dilution and backprops cleanly with padding."""
    from mtg_alphazero.model import hierarchical_log_softmax

    logits = torch.tensor([[0.5, -0.2, 1.3, 0.7, -1.1]], dtype=torch.float32)
    singletons = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    lp_hier = hierarchical_log_softmax(logits, group_ids=singletons)
    lp_flat = torch.log_softmax(logits, dim=-1)
    torch.testing.assert_close(lp_hier, lp_flat, atol=1e-6, rtol=1e-6)

    base_logits = torch.tensor([[0.0, 0.0, 1.5]], dtype=torch.float32)
    base_groups = torch.tensor([[0, 1, 2]], dtype=torch.long)
    p_base = hierarchical_log_softmax(base_logits, group_ids=base_groups).exp()[0]

    many_logits = torch.tensor([[0.0, 0.0, 1.5, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0]], dtype=torch.float32)
    many_groups = torch.tensor([[0, 1, 2, 2, 2, 2, 2, 2, 2, 2]], dtype=torch.long)
    p_many = hierarchical_log_softmax(many_logits, group_ids=many_groups).exp()[0]
    assert abs(float(p_many.sum().item()) - 1.0) < 1e-6
    assert abs(float(p_many[2:].sum().item()) - float(p_base[2].item())) < 5e-3
    legacy_offsets = torch.tensor([[0.0, 0.0] + [-float(np.log(8))] * 8], dtype=torch.float32)
    p_legacy = torch.softmax(many_logits + legacy_offsets, dim=-1)[0]
    assert abs(float(p_legacy[2:].sum().item()) - float(p_base[2].item())) > 0.40

    dup_logits = torch.tensor([[0.0, 0.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]], dtype=torch.float32)
    dup_groups = torch.tensor([[0, 1, 2, 2, 2, 2, 2, 2]], dtype=torch.long)
    p_dup = hierarchical_log_softmax(dup_logits, group_ids=dup_groups).exp()[0]
    assert abs(float(p_dup[2:].sum().item()) - float(p_base[2].item())) < 1e-6

    raw = torch.randn(2, 6, requires_grad=True)
    mask = torch.tensor([[True, True, True, True, True, False], [True, True, True, False, False, False]])
    gids = torch.tensor([[0, 1, 2, 2, 3, -1], [0, 1, 1, -1, -1, -1]], dtype=torch.long)
    masked_logits = raw.masked_fill(~mask, -1e9)
    lp = hierarchical_log_softmax(masked_logits, group_ids=gids, action_mask=mask)
    probs = lp.exp() * mask.float()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6)
    loss = -(probs.detach() * torch.where(mask, lp, torch.zeros_like(lp))).sum()
    loss.backward()
    assert torch.isfinite(raw.grad).all()
    assert (raw.grad[~mask] == 0.0).all()


def test_v5_transformer_warm_start_bundle_and_cardsformer_aux(tmp_path: Path) -> None:
    """Verify V5 Transformer warm-start, .pt + ONNX bundle reload, and Cardsformer aux state-delta gradients."""
    baseline = REPO_ROOT / "checkpoints" / "baseline_25param_transfer20.json"
    assert baseline.is_file()
    raw_w = np.asarray(json.loads(baseline.read_text(encoding="utf-8"))["weights"], dtype=np.float32)

    torch.manual_seed(20261205)
    m5 = AlphaZeroV5TransformerNet(hidden_dim=128, num_layers=2, num_heads=4, dropout=0.0, value_dropout=0.25)
    m5.eval()
    m5.warm_start_from_linear_baseline(baseline, mlp_init_scale=0.0)

    rng = np.random.default_rng(99)
    g = torch.from_numpy(rng.normal(size=(2, V5_GLOBAL_DIM)).astype(np.float32))
    opps = torch.from_numpy(rng.normal(size=(2, OPP_SLOTS, V5_OPP_DIM)).astype(np.float32))
    alive = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    ents = torch.from_numpy(rng.normal(size=(2, 8, V5_ENTITY_DIM)).astype(np.float32))
    emask = torch.ones((2, 8), dtype=torch.float32)
    acts = np.zeros((2, 5, V5_ACTION_DIM), dtype=np.float32)
    acts[:, :, :25] = rng.normal(size=(2, 5, 25)).astype(np.float32)
    offs = torch.zeros((2, 5), dtype=torch.float32)
    ts = torch.tensor([[-1, -1, 1, 2, 0], [-1, 0, 1, 3, -1]], dtype=torch.long)
    te = torch.tensor([[-1, -1, 0, 3, 7], [-1, 2, 5, -1, 1]], dtype=torch.long)
    chosen = torch.tensor([2, 1], dtype=torch.long)

    with torch.no_grad():
        out = m5.forward_v5(g, opps, alive, torch.from_numpy(acts), offs, ents, emask, ts, te, chosen_indices=chosen)
    expected_0 = acts[0, :, :25] @ raw_w
    np.testing.assert_allclose(out["logits"][0].numpy(), expected_0, atol=1e-5)
    np.testing.assert_allclose(out["seat_win_probs"][0].numpy(), np.full(4, 0.25), atol=1e-5)
    assert out["state_delta_pred"].shape == (2, V5_AUX_DELTA_DIM)

    # Verify Cardsformer aux head + transformer backprop cleanly
    m5.train()
    m5.zero_grad()
    out_tr = m5.forward_v5(g, opps, alive, torch.from_numpy(acts), offs, ents, emask, ts, te, chosen_indices=chosen)
    target_delta = torch.randn(2, V5_AUX_DELTA_DIM)
    loss = out_tr["logits"].mean() + torch.nn.functional.smooth_l1_loss(out_tr["state_delta_pred"], target_delta)
    loss.backward()
    assert m5.delta_fc2.weight.grad is not None and torch.isfinite(m5.delta_fc2.weight.grad).all()
    assert m5.blocks[0].qkv.weight.grad is not None and torch.isfinite(m5.blocks[0].qkv.weight.grad).all()

    # Verify save_bundle (.pt + dual ONNX + manifest JSON) & reload
    m5.eval()
    pt_p = tmp_path / "v5.pt"
    manifest_p = tmp_path / "v5.json"
    m5.save_bundle(pt_p, manifest_p, metadata={"iteration": 1, "arch": "v5"})
    assert (tmp_path / "v5_encoder.onnx").is_file()
    assert (tmp_path / "v5_pointer.onnx").is_file()
    reloaded, meta = load_any_checkpoint(manifest_p)
    assert isinstance(reloaded, AlphaZeroV5TransformerNet)
    assert meta["iteration"] == 1
    reloaded.eval()
    with torch.no_grad():
        l0, v0 = m5(g, opps, alive, torch.from_numpy(acts), offs, ents, emask, ts, te)
        l1, v1 = reloaded(g, opps, alive, torch.from_numpy(acts), offs, ents, emask, ts, te)
    torch.testing.assert_close(l0, l1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(v0, v1, atol=1e-6, rtol=1e-6)


def test_v5_text_encoder_and_onnx_java_parity(tmp_path: Path) -> None:
    """Verify exact < 1e-5 Python <-> Java parity for V5 Hybrid Text Encoder & C++ ONNX Runtime Transformer."""
    cmds = _compile_standalone_java(tmp_path)
    if cmds is None:
        pytest.skip("Java overlay not compiled and system gson.jar unavailable; run `mtg-alphazero build` first.")
    java_cmd, text_cmd = cmds

    # 1. V5 Hybrid Text Encoder parity: SVD-32 + dense int8 binary table hit + Ridge-aligned SVD-32 fallback
    assert DEFAULT_TEXT_ENCODER_V5_PATH.is_file()
    cards = [
        (
            "Hinata, Dawn-Crowned",
            "Legendary Creature Spirit Kirin",
            "Flying, trample\nSpells you cast cost {1} less to cast for each target.\nSpells your opponents cast cost {1} more to cast for each target.",
        ),
        (
            "Kinnan, Bonder Prodigy",
            "Legendary Creature Human Druid",
            "Whenever you tap a nonland permanent for mana, add one mana of any type that permanent produced.\n{5}{G}{U}: Look at the top five cards of your library. You may put a non-Human creature card from among them onto the battlefield.",
        ),
        (
            "Force of Will",
            "Instant",
            "You may pay 1 life and exile a blue card from your hand rather than pay this spell's mana cost.\nCounter target spell.",
        ),
    ]
    rng = np.random.default_rng(20261205)
    dense_path = tmp_path / "dense32_test.bin"
    # Store first 2 cards in dense table; leave 3rd card ("Force of Will") out to exercise Ridge-aligned SVD-32 fallback!
    norm_known = [normalize_oracle_text(n, t, o).strip() for n, t, o in cards[:2]]
    fake_dense = rng.normal(size=(2, 32)).astype(np.float32)
    fake_ridge = rng.normal(scale=0.2, size=(32, 32)).astype(np.float32)
    write_dense_oracle_table(dense_path, norm_known, fake_dense, ridge_align=fake_ridge)

    py_v5_enc = OracleTextEncoderV5.load(DEFAULT_TEXT_ENCODER_V5_PATH, dense_path)
    for name, types, oracle in cards:
        py_vec = py_v5_enc.encode(name, types, oracle)
        proc_t = subprocess.run(
            [*text_cmd, "--v5", str(DEFAULT_TEXT_ENCODER_V5_PATH), str(dense_path), name, types, oracle],
            capture_output=True,
            text=True,
            check=True,
        )
        j_vec = np.asarray(json.loads(proc_t.stdout.strip().splitlines()[-1]), dtype=np.float32)
        np.testing.assert_allclose(j_vec, py_vec, atol=1e-5)
        assert j_vec.shape == (32,)
        assert float(np.linalg.norm(j_vec)) > 0.99

    # 2. V5 Big-Cup Transformer (d=256, L=4, H=8) PyTorch <-> Java C++ ONNX Runtime parity
    #    Covers 4P-24ent, 3P-6ent, 4P-0ent, AND 3-step autoregressive pointer chaining!
    torch.manual_seed(20261206)
    m_v5 = AlphaZeroV5TransformerNet(hidden_dim=256, num_layers=4, num_heads=8, dropout=0.0, value_dropout=0.25)
    m_v5.eval()
    v5_manifest = tmp_path / "model_v5.json"
    m_v5.export_onnx_v5(v5_manifest)

    for tag, alive_list, n_ent, n_act in [
        ("4p_24ent", [1.0, 1.0, 1.0, 1.0], 24, 11),
        ("3p_6ent", [1.0, 1.0, 0.0, 1.0], 6, 7),
        ("4p_0ent", [1.0, 1.0, 1.0, 1.0], 0, 5),
    ]:
        g_state = rng.normal(size=(V5_GLOBAL_DIM,)).astype(np.float32)
        opps = rng.normal(size=(OPP_SLOTS, V5_OPP_DIM)).astype(np.float32)
        seat_alive = np.asarray(alive_list, dtype=np.float32)
        for j in range(OPP_SLOTS):
            if seat_alive[j + 1] < 0.5:
                opps[j] = 0.0
        ents = rng.normal(size=(n_ent, V5_ENTITY_DIM)).astype(np.float32)
        acts = rng.normal(size=(n_act, V5_ACTION_DIM)).astype(np.float32)
        offs = rng.normal(scale=0.2, size=(n_act,)).astype(np.float32)
        tgt_seats = rng.integers(-1, 4, size=(n_act,), dtype=np.int64)
        tgt_ents = rng.integers(-1, n_ent, size=(n_act,), dtype=np.int64) if n_ent > 0 else np.full(n_act, -1, dtype=np.int64)
        group_ids = np.arange(n_act, dtype=np.int64)
        if n_act >= 5:
            group_ids[3] = 2
            group_ids[4] = 2

        # Build a 3-step autoregressive pointer chain (e.g., Crackle with Power / Mystic Confluence / Brainstorm)
        ar_steps_payload = []
        ar_steps_tensors = []
        for step_k, k_cands in enumerate([6, 5, 4]):
            s_acts = rng.normal(size=(k_cands, V5_ACTION_DIM)).astype(np.float32)
            s_offs = np.zeros((k_cands,), dtype=np.float32)
            s_ts = rng.integers(-1, 4, size=(k_cands,), dtype=np.int64)
            s_te = rng.integers(-1, n_ent, size=(k_cands,), dtype=np.int64) if n_ent > 0 else np.full(k_cands, -1, dtype=np.int64)
            pick = step_k % k_cands
            ar_steps_payload.append(
                {
                    "actions": s_acts.tolist(),
                    "offsets": s_offs.tolist(),
                    "target_seats": s_ts.tolist(),
                    "target_entities": s_te.tolist(),
                    "chosen": pick,
                }
            )
            ar_steps_tensors.append((s_acts, s_offs, s_ts, s_te, pick))

        inp_v5 = tmp_path / f"input_v5_{tag}.json"
        inp_v5.write_text(
            json.dumps(
                {
                    "global_state": g_state.tolist(),
                    "opponents": opps.tolist(),
                    "seat_alive": seat_alive.tolist(),
                    "entities": ents.tolist(),
                    "actions": acts.tolist(),
                    "offsets": offs.tolist(),
                    "target_seats": tgt_seats.tolist(),
                    "target_entities": tgt_ents.tolist(),
                    "group_ids": group_ids.tolist(),
                    "ar_steps": ar_steps_payload,
                }
            ),
            encoding="utf-8",
        )

        with torch.no_grad():
            if n_ent == 0:
                ent_t = torch.zeros((1, 1, V5_ENTITY_DIM), dtype=torch.float32)
                emask_t = torch.zeros((1, 1), dtype=torch.float32)
            else:
                ent_t = torch.from_numpy(ents).unsqueeze(0)
                emask_t = torch.ones((1, n_ent), dtype=torch.float32)
            out5 = m_v5.forward_v5(
                torch.from_numpy(g_state).unsqueeze(0),
                torch.from_numpy(opps).unsqueeze(0),
                torch.from_numpy(seat_alive).unsqueeze(0),
                torch.from_numpy(acts).unsqueeze(0),
                torch.from_numpy(offs).unsqueeze(0),
                entities=ent_t,
                entity_mask=emask_t,
                target_seats=torch.from_numpy(tgt_seats).unsqueeze(0),
                target_entities=torch.from_numpy(tgt_ents).unsqueeze(0),
                group_ids=torch.from_numpy(group_ids).unsqueeze(0),
            )
            pt_v = float(out5["values"][0].item())
            pt_swp = out5["seat_win_probs"][0].numpy()
            pt_l = out5["logits"][0].numpy()
            pt_lp = out5["log_probs"][0].numpy()

            cur_ar = out5["init_ar_ctx"]
            pt_ar_logits = []
            for s_acts, s_offs, s_ts, s_te, pick in ar_steps_tensors:
                sl, next_ar = m_v5.pointer_step_v5(
                    seats=out5["seats"],
                    table_ctx=out5["table_ctx"],
                    ent_h=out5["ent_h"],
                    ent_mean=out5["ent_mean"],
                    entity_mask=emask_t,
                    ar_ctx=cur_ar,
                    actions=torch.from_numpy(s_acts).unsqueeze(0),
                    offsets=torch.from_numpy(s_offs).unsqueeze(0),
                    target_seats=torch.from_numpy(s_ts).unsqueeze(0),
                    target_entities=torch.from_numpy(s_te).unsqueeze(0),
                    action_mask=torch.ones((1, len(s_acts)), dtype=torch.float32),
                )
                pt_ar_logits.append(sl[0].numpy())
                cur_ar = next_ar[:, pick, :]
            pt_final_ar = cur_ar[0].numpy()

        proc5 = subprocess.run([*java_cmd, str(v5_manifest), str(inp_v5)], capture_output=True, text=True, check=True)
        j_v5 = json.loads(proc5.stdout.strip().splitlines()[-1])
        assert abs(j_v5["value"] - pt_v) < 1e-5, f"{tag} value mismatch: {j_v5['value']} vs {pt_v}"
        np.testing.assert_allclose(np.asarray(j_v5["seat_win_probs"]), pt_swp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v5["logits"]), pt_l, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v5["log_probs"]), pt_lp, atol=1e-5)
        for s_idx, pt_sl in enumerate(pt_ar_logits):
            np.testing.assert_allclose(np.asarray(j_v5["ar_step_logits"][s_idx]), pt_sl, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v5["final_ar_ctx"]), pt_final_ar, atol=1e-5)


def test_v8_belief_onnx_java_parity_and_warm_start(tmp_path: Path) -> None:
    """Verify V8 (opp_dim=26, belief_dim=6) PyTorch <-> Java ONNX parity (< 1e-5), oracle ONNX exclusion, and V7->V8 warm-start."""
    import onnxruntime as ort

    cmds = _compile_standalone_java(tmp_path)
    if cmds is None:
        pytest.skip("Java overlay not compiled and system gson.jar unavailable; run `mtg-alphazero build` first.")
    java_cmd, _ = cmds

    # 1. Verify V7 -> V8 warm-start preserves exact logits, value, and V7 belief slots 0..2 when V8 extra cols are zero!
    torch.manual_seed(20261208)
    m_v7 = AlphaZeroV5TransformerNet(
        hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128,
        opp_dim=V5_OPP_DIM, belief_dim=3, dropout=0.0, value_dropout=0.0,
    )
    m_v7.eval()
    v7_pt = tmp_path / "v7_ckpt.pt"
    v7_json = tmp_path / "v7_ckpt.json"
    m_v7.save_bundle(v7_pt, v7_json, metadata={"iteration": 12})

    m_v8_ws = AlphaZeroV5TransformerNet(
        hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128,
        opp_dim=V8_OPP_DIM, belief_dim=V8_BELIEF_DIM, dropout=0.0, value_dropout=0.0,
    )
    ws_info = m_v8_ws.warm_start_from_v7_checkpoint(v7_pt)
    assert ws_info["iteration"] == 12
    m_v8_ws.eval()

    rng = np.random.default_rng(8080)
    g = torch.from_numpy(rng.normal(size=(2, V5_GLOBAL_DIM)).astype(np.float32))
    opps_v7 = torch.from_numpy(rng.normal(size=(2, OPP_SLOTS, V5_OPP_DIM)).astype(np.float32))
    opps_v8_pad = torch.zeros((2, OPP_SLOTS, V8_OPP_DIM), dtype=torch.float32)
    opps_v8_pad[:, :, :V5_OPP_DIM] = opps_v7
    alive = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    ents = torch.from_numpy(rng.normal(size=(2, 6, V5_ENTITY_DIM)).astype(np.float32))
    emask = torch.ones((2, 6), dtype=torch.float32)
    acts = torch.from_numpy(rng.normal(size=(2, 5, V5_ACTION_DIM)).astype(np.float32))
    offs = torch.zeros((2, 5), dtype=torch.float32)
    ts = torch.tensor([[-1, -1, 1, 2, 0], [-1, 0, 1, 3, -1]], dtype=torch.long)
    te = torch.tensor([[-1, -1, 0, 3, 5], [-1, 2, 4, -1, 1]], dtype=torch.long)

    with torch.no_grad():
        o7 = m_v7.forward_v5(g, opps_v7, alive, acts, offs, ents, emask, ts, te)
        o8 = m_v8_ws.forward_v5(g, opps_v8_pad, alive, acts, offs, ents, emask, ts, te)
    torch.testing.assert_close(o8["logits"], o7["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o8["values"], o7["values"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o8["seat_win_probs"], o7["seat_win_probs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o8["opp_belief_logits"][:, :, :3], o7["opp_belief_logits"], atol=1e-5, rtol=1e-5)

    # 2. Export full V8 Big-Cup Transformer (opp_dim=26, belief_dim=6) and verify ONNX outputs + Java parity < 1e-5
    torch.manual_seed(20261209)
    m_v8 = AlphaZeroV5TransformerNet(
        hidden_dim=128, num_layers=2, num_heads=4, ffn_dim=256,
        opp_dim=V8_OPP_DIM, belief_dim=V8_BELIEF_DIM, dropout=0.0, value_dropout=0.2,
    )
    m_v8.eval()
    v8_manifest = tmp_path / "model_v8.json"
    m_v8.export_onnx_v5(v8_manifest)
    manifest_obj = json.loads(v8_manifest.read_text(encoding="utf-8"))
    assert manifest_obj["opp_dim"] == V8_OPP_DIM
    assert manifest_obj["belief_dim"] == V8_BELIEF_DIM

    # Verify ONNX encoder exports 8 outputs including opp_belief_probs and STRICTLY excludes oracle_critic / true_opp_hand
    enc_sess = ort.InferenceSession(str(tmp_path / manifest_obj["encoder_onnx"]), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in enc_sess.get_inputs()]
    out_names = [o.name for o in enc_sess.get_outputs()]
    assert "true_opp_hand" not in in_names and "oracle" not in " ".join(in_names + out_names).lower()
    assert len(out_names) == 8 and out_names[-1] == "opp_belief_probs"

    for tag, alive_list, n_ent, n_act in [
        ("v8_4p_16ent", [1.0, 1.0, 1.0, 1.0], 16, 9),
        ("v8_3p_4ent", [1.0, 1.0, 0.0, 1.0], 4, 6),
        ("v8_4p_0ent", [1.0, 1.0, 1.0, 1.0], 0, 4),
    ]:
        g_s = rng.normal(size=(V5_GLOBAL_DIM,)).astype(np.float32)
        opps_s = rng.normal(size=(OPP_SLOTS, V8_OPP_DIM)).astype(np.float32)
        seat_a = np.asarray(alive_list, dtype=np.float32)
        for j in range(OPP_SLOTS):
            if seat_a[j + 1] < 0.5:
                opps_s[j] = 0.0
        ents_s = rng.normal(size=(n_ent, V5_ENTITY_DIM)).astype(np.float32)
        acts_s = rng.normal(size=(n_act, V5_ACTION_DIM)).astype(np.float32)
        offs_s = rng.normal(scale=0.2, size=(n_act,)).astype(np.float32)
        ts_s = rng.integers(-1, 4, size=(n_act,), dtype=np.int64)
        te_s = rng.integers(-1, n_ent, size=(n_act,), dtype=np.int64) if n_ent > 0 else np.full(n_act, -1, dtype=np.int64)
        gids_s = np.arange(n_act, dtype=np.int64)

        inp_v8 = tmp_path / f"input_{tag}.json"
        inp_v8.write_text(
            json.dumps(
                {
                    "global_state": g_s.tolist(),
                    "opponents": opps_s.tolist(),
                    "seat_alive": seat_a.tolist(),
                    "entities": ents_s.tolist(),
                    "actions": acts_s.tolist(),
                    "offsets": offs_s.tolist(),
                    "target_seats": ts_s.tolist(),
                    "target_entities": te_s.tolist(),
                    "group_ids": gids_s.tolist(),
                }
            ),
            encoding="utf-8",
        )
        with torch.no_grad():
            ent_t = torch.zeros((1, 1, V5_ENTITY_DIM)) if n_ent == 0 else torch.from_numpy(ents_s).unsqueeze(0)
            emask_t = torch.zeros((1, 1)) if n_ent == 0 else torch.ones((1, n_ent))
            pt_out = m_v8.forward_v5(
                torch.from_numpy(g_s).unsqueeze(0),
                torch.from_numpy(opps_s).unsqueeze(0),
                torch.from_numpy(seat_a).unsqueeze(0),
                torch.from_numpy(acts_s).unsqueeze(0),
                torch.from_numpy(offs_s).unsqueeze(0),
                entities=ent_t,
                entity_mask=emask_t,
                target_seats=torch.from_numpy(ts_s).unsqueeze(0),
                target_entities=torch.from_numpy(te_s).unsqueeze(0),
                group_ids=torch.from_numpy(gids_s).unsqueeze(0),
            )
            pt_v = float(pt_out["values"][0].item())
            pt_swp = pt_out["seat_win_probs"][0].numpy()
            pt_bel = pt_out["opp_belief_probs"][0].numpy()
            pt_l = pt_out["logits"][0].numpy()
            pt_lp = pt_out["log_probs"][0].numpy()

        proc8 = subprocess.run([*java_cmd, str(v8_manifest), str(inp_v8)], capture_output=True, text=True, check=True)
        j_v8 = json.loads(proc8.stdout.strip().splitlines()[-1])
        assert abs(j_v8["value"] - pt_v) < 1e-5
        np.testing.assert_allclose(np.asarray(j_v8["seat_win_probs"]), pt_swp, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v8["opp_belief_probs"]), pt_bel, atol=1e-5)
        # Dead opponent seat belief probabilities must be strictly zeroed
        for j in range(OPP_SLOTS):
            if seat_a[j + 1] < 0.5:
                np.testing.assert_allclose(np.asarray(j_v8["opp_belief_probs"])[j], 0.0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(j_v8["logits"]), pt_l, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v8["log_probs"]), pt_lp, atol=1e-5)


def test_v9_onnx_java_parity_and_oracle_exclusion(tmp_path: Path) -> None:
    """Verify V9 PyTorch <-> Java C++ ONNX parity (< 1e-5) for 1v1 Pioneer & 4P EDH, AR chaining, and strict Oracle exclusion."""
    import onnxruntime as ort

    cmds = _compile_standalone_java(tmp_path)
    if cmds is None:
        pytest.skip("Java overlay not compiled and system gson.jar unavailable; run `mtg-alphazero build` first.")
    java_cmd, _ = cmds

    torch.manual_seed(20261210)
    m_v9 = build_model(
        {
            "arch": "v9",
            "hidden_dim": 128,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 256,
            "dropout": 0.0,
            "value_dropout": 0.2,
        }
    )
    assert isinstance(m_v9, AlphaZeroV5TransformerNet)
    assert m_v9.is_v9
    assert m_v9.global_dim == V9_GLOBAL_DIM
    assert m_v9.opp_dim == V9_OPP_DIM
    assert m_v9.entity_dim == V9_ENTITY_DIM
    assert m_v9.deck_dim == V9_DECK_DIM
    assert m_v9.action_dim == V9_ACTION_DIM
    assert m_v9.belief_dim == V9_BELIEF_DIM
    assert m_v9.hand_sem_dim == V9_HAND_SEM_DIM
    assert m_v9.deck_belief_dim == V9_DECK_BELIEF_DIM
    assert m_v9.oracle_priv_dim == V9_ORACLE_PRIV_DIM
    assert m_v9.belief_conditioning is True

    # Verify save_bundle + reload preserves exact V9 architecture & weights
    v9_pt = tmp_path / "model_v9.pt"
    v9_manifest = tmp_path / "model_v9.json"
    m_v9.eval()
    m_v9.save_bundle(v9_pt, v9_manifest, metadata={"arch": "v9", "iteration": 1})
    reloaded, meta = load_any_checkpoint(v9_manifest)
    assert isinstance(reloaded, AlphaZeroV5TransformerNet) and reloaded.is_v9
    assert meta["arch"] == "v9"

    # Verify ONNX encoder has 6 inputs (adding self_deck) and 10 outputs, and STRICTLY excludes oracle / privileged weights
    manifest_obj = json.loads(v9_manifest.read_text(encoding="utf-8"))
    assert manifest_obj["deck_dim"] == V9_DECK_DIM
    assert manifest_obj["deck_belief_dim"] == V9_DECK_BELIEF_DIM
    assert manifest_obj["hand_sem_dim"] == V9_HAND_SEM_DIM
    enc_sess = ort.InferenceSession(str(tmp_path / manifest_obj["encoder_onnx"]), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in enc_sess.get_inputs()]
    out_names = [o.name for o in enc_sess.get_outputs()]
    assert in_names == ["global_state", "opponents", "seat_alive", "self_deck", "entities", "entity_mask"]
    assert out_names == [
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
    assert "oracle" not in " ".join(in_names + out_names).lower()
    assert "priv" not in " ".join(in_names + out_names).lower()

    # Verify 52d Entity-Level Oracle Critic backprops ONLY into oracle_fc* and NEVER into public Transformer trunk!
    m_v9.train()
    m_v9.zero_grad()
    rng = np.random.default_rng(9090)
    g_tr = torch.from_numpy(rng.normal(size=(2, V9_GLOBAL_DIM)).astype(np.float32))
    o_tr = torch.from_numpy(rng.normal(size=(2, OPP_SLOTS, V9_OPP_DIM)).astype(np.float32))
    a_tr = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    sd_tr = torch.from_numpy(rng.normal(size=(2, V9_DECK_DIM)).astype(np.float32))
    e_tr = torch.from_numpy(rng.normal(size=(2, 6, V9_ENTITY_DIM)).astype(np.float32))
    em_tr = torch.ones((2, 6), dtype=torch.float32)
    enc_tr = m_v9.encode_v5(g_tr, o_tr, a_tr, e_tr, em_tr, self_deck=sd_tr)
    priv_tr = torch.from_numpy(rng.normal(size=(2, OPP_SLOTS, V9_ORACLE_PRIV_DIM)).astype(np.float32))
    orc = m_v9.oracle_critic_forward(enc_tr["seats"], a_tr, priv_tr)
    orc["oracle_seat_logits"][:, 0].mean().backward()
    assert m_v9.oracle_fc1.weight.grad is not None and torch.isfinite(m_v9.oracle_fc1.weight.grad).all()
    assert m_v9.oracle_fc2.weight.grad is not None and torch.isfinite(m_v9.oracle_fc2.weight.grad).all()
    assert m_v9.blocks[0].qkv.weight.grad is None, "Oracle gradients must NEVER leak into public Transformer!"
    m_v9.zero_grad()
    m_v9.eval()

    # Verify PyTorch <-> Java C++ ONNX Runtime exact numerical parity (< 1e-5) for 1v1 Pioneer, 4P EDH, and 0-entity!
    for tag, alive_list, n_ent, n_act in [
        ("v9_1v1_14ent", [1.0, 1.0, 0.0, 0.0], 14, 9),
        ("v9_4p_18ent", [1.0, 1.0, 1.0, 1.0], 18, 10),
        ("v9_1v1_0ent", [1.0, 1.0, 0.0, 0.0], 0, 5),
    ]:
        g_s = rng.normal(size=(V9_GLOBAL_DIM,)).astype(np.float32)
        opps_s = rng.normal(size=(OPP_SLOTS, V9_OPP_DIM)).astype(np.float32)
        seat_a = np.asarray(alive_list, dtype=np.float32)
        for j in range(OPP_SLOTS):
            if seat_a[j + 1] < 0.5:
                opps_s[j] = 0.0
        sd_s = rng.normal(size=(V9_DECK_DIM,)).astype(np.float32)
        ents_s = rng.normal(size=(n_ent, V9_ENTITY_DIM)).astype(np.float32)
        acts_s = rng.normal(size=(n_act, V9_ACTION_DIM)).astype(np.float32)
        offs_s = rng.normal(scale=0.2, size=(n_act,)).astype(np.float32)
        ts_s = rng.integers(-1, 4, size=(n_act,), dtype=np.int64)
        te_s = rng.integers(-1, n_ent, size=(n_act,), dtype=np.int64) if n_ent > 0 else np.full(n_act, -1, dtype=np.int64)
        gids_s = np.arange(n_act, dtype=np.int64)

        ar_steps_payload = []
        ar_steps_tensors = []
        for step_k, k_cands in enumerate([5, 4, 3]):
            s_acts = rng.normal(size=(k_cands, V9_ACTION_DIM)).astype(np.float32)
            s_offs = np.zeros((k_cands,), dtype=np.float32)
            s_ts = rng.integers(-1, 4, size=(k_cands,), dtype=np.int64)
            s_te = rng.integers(-1, n_ent, size=(k_cands,), dtype=np.int64) if n_ent > 0 else np.full(k_cands, -1, dtype=np.int64)
            pick = step_k % k_cands
            ar_steps_payload.append(
                {
                    "actions": s_acts.tolist(),
                    "offsets": s_offs.tolist(),
                    "target_seats": s_ts.tolist(),
                    "target_entities": s_te.tolist(),
                    "chosen": pick,
                }
            )
            ar_steps_tensors.append((s_acts, s_offs, s_ts, s_te, pick))

        inp_v9 = tmp_path / f"input_{tag}.json"
        inp_v9.write_text(
            json.dumps(
                {
                    "global_state": g_s.tolist(),
                    "opponents": opps_s.tolist(),
                    "seat_alive": seat_a.tolist(),
                    "self_deck": sd_s.tolist(),
                    "entities": ents_s.tolist(),
                    "actions": acts_s.tolist(),
                    "offsets": offs_s.tolist(),
                    "target_seats": ts_s.tolist(),
                    "target_entities": te_s.tolist(),
                    "group_ids": gids_s.tolist(),
                    "ar_steps": ar_steps_payload,
                }
            ),
            encoding="utf-8",
        )
        with torch.no_grad():
            ent_t = torch.zeros((1, 1, V9_ENTITY_DIM)) if n_ent == 0 else torch.from_numpy(ents_s).unsqueeze(0)
            emask_t = torch.zeros((1, 1)) if n_ent == 0 else torch.ones((1, n_ent))
            pt_out = m_v9.forward_v5(
                torch.from_numpy(g_s).unsqueeze(0),
                torch.from_numpy(opps_s).unsqueeze(0),
                torch.from_numpy(seat_a).unsqueeze(0),
                torch.from_numpy(acts_s).unsqueeze(0),
                torch.from_numpy(offs_s).unsqueeze(0),
                entities=ent_t,
                entity_mask=emask_t,
                target_seats=torch.from_numpy(ts_s).unsqueeze(0),
                target_entities=torch.from_numpy(te_s).unsqueeze(0),
                group_ids=torch.from_numpy(gids_s).unsqueeze(0),
                self_deck=torch.from_numpy(sd_s).unsqueeze(0),
            )
            cur_ar = pt_out["init_ar_ctx"]
            pt_ar_logits = []
            for s_acts, s_offs, s_ts, s_te, pick in ar_steps_tensors:
                sl, next_ar = m_v9.pointer_step_v5(
                    seats=pt_out["seats"],
                    table_ctx=pt_out["table_ctx"],
                    ent_h=pt_out["ent_h"],
                    ent_mean=pt_out["ent_mean"],
                    entity_mask=emask_t,
                    ar_ctx=cur_ar,
                    actions=torch.from_numpy(s_acts).unsqueeze(0),
                    offsets=torch.from_numpy(s_offs).unsqueeze(0),
                    target_seats=torch.from_numpy(s_ts).unsqueeze(0),
                    target_entities=torch.from_numpy(s_te).unsqueeze(0),
                    action_mask=torch.ones((1, len(s_acts)), dtype=torch.float32),
                )
                pt_ar_logits.append(sl[0].numpy())
                cur_ar = next_ar[:, pick, :]
            pt_final_ar = cur_ar[0].numpy()

        proc9 = subprocess.run([*java_cmd, str(v9_manifest), str(inp_v9)], capture_output=True, text=True, check=True)
        j_v9 = json.loads(proc9.stdout.strip().splitlines()[-1])
        assert abs(j_v9["value"] - float(pt_out["values"][0].item())) < 1e-5
        np.testing.assert_allclose(np.asarray(j_v9["seat_win_probs"]), pt_out["seat_win_probs"][0].numpy(), atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v9["opp_belief_probs"]), pt_out["opp_belief_probs"][0].numpy(), atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v9["opp_deck_belief"]), pt_out["opp_deck_belief"][0].numpy(), atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v9["opp_hand_sem"]), pt_out["opp_hand_sem"][0].numpy(), atol=1e-5)
        for j in range(OPP_SLOTS):
            if seat_a[j + 1] < 0.5:
                np.testing.assert_allclose(np.asarray(j_v9["opp_belief_probs"])[j], 0.0, atol=1e-7)
                np.testing.assert_allclose(np.asarray(j_v9["opp_deck_belief"])[j], 0.0, atol=1e-7)
                np.testing.assert_allclose(np.asarray(j_v9["opp_hand_sem"])[j], 0.0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(j_v9["logits"]), pt_out["logits"][0].numpy(), atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v9["log_probs"]), pt_out["log_probs"][0].numpy(), atol=1e-5)
        for s_idx, pt_sl in enumerate(pt_ar_logits):
            np.testing.assert_allclose(np.asarray(j_v9["ar_step_logits"][s_idx]), pt_sl, atol=1e-5)
        np.testing.assert_allclose(np.asarray(j_v9["final_ar_ctx"]), pt_final_ar, atol=1e-5)



