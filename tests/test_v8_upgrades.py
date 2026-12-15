"""Comprehensive unit & integration tests for V8 Frontier upgrades:
1. configs/v8.json strict deck/commander split isolation + two-stage curriculum subsetting.
2. Zero hidden-information leakage static audit across EdhFeatures, BeliefDeterminizer, AlphaZeroDriver, AlphaZeroMcts, and ONNX exports.
3. Compiled Java unit tests for AlphaZeroMcts.computeRootSigmaValues & BeliefDeterminizer.sampleProxyCardNames.
4. Mixed V7 (3-dim belief, 20-dim opp) + V8 (6-dim belief, 26-dim opp) replay collation & opp_belief_mask + Suphx trunk-detachment proof.
5. End-to-end Suphx Privileged Oracle Critic + Asymmetric KL Distillation + Single-Step Privileged TD-Advantage AWR training step.
6. V8 MCTS JVM properties (all 13 flags), decoupled eval_mcts.nn_value_weight_cap, and automatic V7->V8 warm-start.
7. Pillar 6 Cloud Resilience (10h proactive runtime rotation, anchor shard packing, per-iter rolling replay naming).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import subprocess
import tarfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from mtg_alphazero.cli import (
    _active_train_decks,
    _eval_mcts_cfg,
    _init_or_load_checkpoints,
    _is_v5_cfg,
    _is_v8_cfg,
    _next_gumbel_c_scale,
    _nn_value_weight_for_iter,
)
from mtg_alphazero.cluster import GoldenClusterOrchestrator
from mtg_alphazero.features import (
    OPP_SLOTS,
    V5_ACTION_DIM,
    V5_ENTITY_DIM,
    V5_GLOBAL_DIM,
    V5_OPP_DIM,
    V7_BELIEF_DIM,
    V8_BELIEF_DIM,
    V8_OPP_DIM,
)
from mtg_alphazero.forge_env import JAVA_DIR
from mtg_alphazero.model import AlphaZeroV5TransformerNet, build_model, load_any_checkpoint
from mtg_alphazero.replay_buffer import collate_replay_batch, load_replay_window
from mtg_alphazero.selfplay import mcts_jvm_props
from mtg_alphazero.train import refresh_oracle_td_advantages, train_alphazero_step


REPO_ROOT = Path(__file__).resolve().parents[1]
_COUNT_PREFIX_RE = re.compile(r"^\d+x?\s+", re.IGNORECASE)


def _parse_dck_commanders(dck_path: Path) -> set[str]:
    commanders: set[str] = set()
    in_commander = False
    for raw_line in dck_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_commander = line.lower() == "[commander]"
            continue
        if in_commander:
            card_name = _COUNT_PREFIX_RE.sub("", line).split("|", 1)[0].strip().lower()
            if card_name:
                commanders.add(card_name)
    return commanders


def _mask_java_comments_and_literals(src: str) -> str:
    out = list(src)
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    if src[i] != "\n":
                        out[i] = " "
                    if src[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch == "'":
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    if src[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == "'":
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
        else:
            i += 1
    return "".join(out)


def _extract_java_method_bodies(masked_src: str, method_name: str) -> list[str]:
    header_re = re.compile(
        rf"^[ \t]*(?:(?:public|private|protected|static|final|synchronized)\s+)+"
        rf"[\w\.\[\]]+(?:\s*<[^\n;{{}}]+>)?(?:\[\])*\s+"
        rf"{re.escape(method_name)}\s*\([^;{{}}]*\)\s*"
        rf"(?:throws\s+[\w,\s\.]+)?\{{",
        re.MULTILINE,
    )
    bodies: list[str] = []
    n = len(masked_src)
    for m in header_re.finditer(masked_src):
        open_idx = m.end() - 1
        depth = 0
        end_idx = -1
        for i in range(open_idx, n):
            if masked_src[i] == "{":
                depth += 1
            elif masked_src[i] == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        assert end_idx > open_idx
        bodies.append(masked_src[open_idx:end_idx])
    return bodies


def _make_traj_row(
    *,
    game_id: str,
    seat: int,
    decision: int,
    turn: int,
    nn_v: float,
    searched: bool,
    opp_dim: int = V8_OPP_DIM,
    opp_belief: list[int] | None = None,
    teacher: bool = False,
) -> dict[str, Any]:
    n_act = 4
    row: dict[str, Any] = {
        "game_id": game_id,
        "seat": seat,
        "decision": decision,
        "turn": turn,
        "surface": "priority",
        "state": [0.1] * V5_GLOBAL_DIM,
        "opponents": [[0.2 + 0.01 * j for j in range(opp_dim)] for _ in range(OPP_SLOTS)],
        "seat_alive": [1.0, 1.0, 1.0, 1.0],
        "entities": [[0.25] * V5_ENTITY_DIM for _ in range(4)],
        "actions": [[0.3] * V5_ACTION_DIM for _ in range(n_act)],
        "offsets": [0.0] * n_act,
        "target_seats": [-1, -1, 1, 2],
        "target_entities": [-1, -1, 0, 1],
        "group_ids": [0, 1, 2, 3],
        "mcts_pi": [0.05, 0.05, 0.85, 0.05] if searched else None,
        "prior_pi": [0.25, 0.25, 0.25, 0.25],
        "mcts_q": nn_v,
        "nn_v": nn_v,
        "chosen": 2,
        "searched": searched,
        "teacher": teacher,
    }
    if opp_belief is not None:
        row["opp_belief"] = opp_belief
    return row


def test_v8_config_deck_split_isolation_and_curriculum() -> None:
    """Verify configs/v8.json preserves 0 deck/commander overlap across train/dev/transfer and valid two-stage curriculum."""
    cfg_path = REPO_ROOT / "configs" / "v8.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert _is_v8_cfg(cfg) is True
    assert _is_v5_cfg(cfg) is True

    decks_cfg = cfg["decks"]
    train = set(decks_cfg["train"])
    curr = set(decks_cfg["train_curriculum"])
    dev = set(decks_cfg["dev"])
    transfer = set(decks_cfg["transfer"])

    assert len(train) == len(decks_cfg["train"]) == 42
    assert len(curr) == len(decks_cfg["train_curriculum"]) == 20
    assert curr.issubset(train), f"Curriculum decks outside train: {sorted(curr - train)}"
    assert dev == {"ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"}
    assert transfer == {"AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"}
    assert len(train & dev) == 0
    assert len(train & transfer) == 0
    assert len(dev & transfer) == 0

    # Strict 0 commander overlap across train/dev/transfer
    decks_dir = REPO_ROOT / "decks"
    split_cmdrs: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for split_name, names in (("train", train), ("dev", dev), ("transfer", transfer)):
        for dn in sorted(names):
            dck = decks_dir / f"{dn}.dck"
            assert dck.is_file(), f"Missing {dck}"
            cmdrs = _parse_dck_commanders(dck)
            assert cmdrs, f"No commander found in {dck}"
            split_cmdrs[split_name] |= cmdrs
    assert len(split_cmdrs["train"] & split_cmdrs["dev"]) == 0
    assert len(split_cmdrs["train"] & split_cmdrs["transfer"]) == 0
    assert len(split_cmdrs["dev"] & split_cmdrs["transfer"]) == 0

    # Two-stage curriculum deck switching
    stage1_decks, stage1_brackets = _active_train_decks(cfg, iteration=1)
    stage1_end_decks, _ = _active_train_decks(cfg, iteration=8)
    stage2_decks, stage2_brackets = _active_train_decks(cfg, iteration=9)
    assert set(stage1_decks) == curr
    assert set(stage1_end_decks) == curr
    assert stage1_brackets is not None and all(len(v) >= 4 for v in stage1_brackets.values())
    assert set(stage2_decks) == train
    assert stage2_brackets == decks_cfg["train_brackets"]

    # V8 Frontier hyperparameter sanity checks
    mcfg = cfg["model"]
    assert mcfg["arch"] == "v8_transformer"
    assert mcfg["opp_dim"] == V8_OPP_DIM == 26
    assert mcfg["belief_dim"] == V8_BELIEF_DIM == 6
    assert mcfg["ffn_dim"] == 512  # lossless V7 warm-start compatibility

    mcts = cfg["mcts"]
    eval_mcts = _eval_mcts_cfg(cfg)
    assert mcts["gumbel_min_max_norm"] is True
    assert 0.15 <= mcts["gumbel_c_scale"] <= 0.35
    assert mcts["trivial_max_prior"] == pytest.approx(0.90)
    assert mcts["playout_cap_min_entropy"] >= 0.50
    assert mcts["quota_full_cap_only"] is True
    assert mcts["full_cap_opp_lookahead_prob"] >= 0.25
    assert mcts["belief_determinize"] is True
    assert mcts["gt_cfr_eta"] > 0.0
    assert eval_mcts["nn_value_weight_cap"] < mcts["nn_value_weight_max"]

    sp = cfg["selfplay"]
    assert sp["fast_games_per_iter"] == 0
    assert sp["games_per_iter"] >= 100

    tr = cfg["training"]
    assert tr["aux_belief_weight"] > 0.0
    assert tr["oracle_critic_weight"] > 0.0
    assert tr["oracle_distill_beta"] > 0.0
    assert tr["oracle_td_awr_blend"] > 0.0

    cl = cfg["cluster"]
    assert cl["backup_per_iter_replay"] is True
    assert cl["backup_anchor_shards"] is True
    assert cl["proactive_rotate_hours"] == pytest.approx(10.0)


def test_v8_zero_hidden_info_leakage_static_audit(tmp_path: Path) -> None:
    """Enforce zero hidden-information leakage across Java inference, BeliefDeterminizer, and ONNX exports."""
    # 1. BeliefDeterminizer.java must NEVER read hidden opponent card attributes & must enforce simulation copy
    bd_src = (REPO_ROOT / "java" / "BeliefDeterminizer.java").read_text(encoding="utf-8")
    bd_masked = _mask_java_comments_and_literals(bd_src)
    det_bodies = _extract_java_method_bodies(bd_masked, "determinize")
    hid_bodies = _extract_java_method_bodies(bd_masked, "hiddenSlots")
    assert len(det_bodies) == 1 and len(hid_bodies) == 1
    det_body = det_bodies[0]
    assert "isSimulationCopy()" in det_body, "BeliefDeterminizer.determinize must assert simGame.isSimulationCopy()"
    assert "canBeShownTo(" in hid_bodies[0], "hiddenSlots must check Forge public visibility via canBeShownTo(viewer)"
    forbidden_card_reads = (
        ".getName(",
        ".getManaCost(",
        ".getCMC(",
        ".getOracleText(",
        ".isInstant(",
        ".isSorcery(",
        ".isLand(",
        ".isCreature(",
        ".getSpellAbilities(",
    )
    for bad in forbidden_card_reads:
        assert bad not in det_body, f"Hidden-card inspection `{bad}` forbidden inside BeliefDeterminizer.determinize!"
        assert bad not in hid_bodies[0], f"Hidden-card inspection `{bad}` forbidden inside BeliefDeterminizer.hiddenSlots!"

    # 2. EdhFeatures.java public history tracker and encoders must never read opponents' hidden hands or libraries
    ef_src = (REPO_ROOT / "java" / "EdhFeatures.java").read_text(encoding="utf-8")
    ef_masked = _mask_java_comments_and_literals(ef_src)
    for pub_method in ("observePublicGameState", "encodeV5State", "encodeState", "encodeForSeat"):
        bodies = _extract_java_method_bodies(ef_masked, pub_method)
        for body in bodies:
            assert "encodeOppBeliefTargets" not in body
            assert "ZoneType.Library" not in body or "size()" in body
            # No reading opp.getCardsIn(ZoneType.Hand) card contents in observePublicGameState
            if pub_method == "observePublicGameState":
                assert "ZoneType.Hand" not in body, "observePublicGameState must never access Hand zone!"
                assert "ZoneType.Library" not in body, "observePublicGameState must never access Library zone!"

    # 3. AlphaZeroDriver.java must ONLY call encodeOppBeliefTargets inside recordTrajectoryWithAr
    drv_src = (REPO_ROOT / "java" / "AlphaZeroDriver.java").read_text(encoding="utf-8")
    drv_masked = _mask_java_comments_and_literals(drv_src)
    rec_bodies = _extract_java_method_bodies(drv_masked, "recordTrajectoryWithAr")
    assert len(rec_bodies) == 1
    assert drv_masked.count("encodeOppBeliefTargets") == rec_bodies[0].count("encodeOppBeliefTargets") >= 1

    # 4. ONNX exports must NEVER contain training-only oracle_fc weights or outputs
    v8_model = AlphaZeroV5TransformerNet(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        opp_dim=V8_OPP_DIM,
        belief_dim=V8_BELIEF_DIM,
    )
    manifest_p = tmp_path / "v8_audit.json"
    v8_model.export_onnx_v5(manifest_p)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    enc_onnx = onnx.load(str(tmp_path / manifest["encoder_onnx"]))
    ptr_onnx = onnx.load(str(tmp_path / manifest["pointer_onnx"]))
    enc_outputs = [o.name for o in enc_onnx.graph.output]
    assert len(enc_outputs) == 8 and enc_outputs[-1] == "opp_belief_probs"
    for graph_name, model_proto in (("encoder", enc_onnx), ("pointer", ptr_onnx)):
        all_names = (
            [t.name for t in model_proto.graph.initializer]
            + [o.name for o in model_proto.graph.output]
            + [i.name for i in model_proto.graph.input]
        )
        for nm in all_names:
            assert "oracle" not in nm.lower(), f"Privileged oracle tensor `{nm}` leaked into {graph_name}.onnx!"


def test_v8_java_root_minmax_sigma_and_belief_determinizer(tmp_path: Path) -> None:
    """Compile and run a live Java harness verifying Root Min-Max sigma(Q) and BeliefDeterminizer.sampleProxyCardNames."""
    classes_dir = JAVA_DIR / "classes"
    args_file = JAVA_DIR / "java.args"
    if not (classes_dir / "forge" / "ai" / "anvil" / "BeliefDeterminizer.class").is_file() or not args_file.is_file():
        pytest.skip("Java overlay classes not compiled in this worktree")
    args_lines = [ln.strip() for ln in args_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_cp = ""
    for i, ln in enumerate(args_lines):
        if ln in ("-cp", "-classpath") and i + 1 < len(args_lines):
            base_cp = args_lines[i + 1].strip('"')
            break
    assert base_cp, f"Could not extract classpath from {args_file}"
    full_cp = f"{base_cp}:{tmp_path}"

    java_src = tmp_path / "V8JavaUnitHarness.java"
    java_src.write_text(
        """
import forge.ai.anvil.AlphaZeroMcts;
import forge.ai.anvil.BeliefDeterminizer;
import java.util.*;

public class V8JavaUnitHarness {
    public static void main(String[] args) {
        // 1. Root Min-Max sigma(Q): noise tie (dQ=0.01) stays gentle (<0.70 logits)
        double[] tieQ = {0.10, 0.11};
        boolean[] mask2 = {true, true};
        double[] tieSig = AlphaZeroMcts.computeRootSigmaValues(tieQ, mask2, 8.0, true, 0.08, 16.0, 0.22);
        double tieDiff = tieSig[1] - tieSig[0];
        if (tieDiff <= 0.0 || tieDiff >= 0.70) {
            throw new AssertionError("Expected gentle tie sigma diff in (0, 0.70), got " + tieDiff);
        }

        // 2. Root Min-Max sigma(Q): real tactical find (dQ=0.06) produces strong pull (~3.96 logits)
        double[] tactQ = {0.00, 0.06};
        double[] tactSig = AlphaZeroMcts.computeRootSigmaValues(tactQ, mask2, 8.0, true, 0.08, 16.0, 0.22);
        double tactDiff = tactSig[1] - tactSig[0];
        if (tactDiff < 3.50 || tactDiff > 4.50) {
            throw new AssertionError("Expected strong tactical sigma diff in [3.5, 4.5], got " + tactDiff);
        }

        // 3. Legacy mode exact formula parity
        double[] legSig = AlphaZeroMcts.computeRootSigmaValues(tactQ, mask2, 8.0, false, 0.08, 16.0, 0.35);
        double expected0 = (16.0 + 8.0) * 0.35 * 0.5;
        double expected1 = (16.0 + 8.0) * 0.35 * (1.06 * 0.5);
        if (Math.abs(legSig[0] - expected0) > 1e-9 || Math.abs(legSig[1] - expected1) > 1e-9) {
            throw new AssertionError("Legacy sigma mismatch");
        }

        // 4. BeliefDeterminizer exact hand size & strict color-identity compliance (Mono-Red = bit 3)
        int monoRed = 1 << 3;
        Set<String> nonRedForbidden = Set.of("Counterspell", "Negate", "Island", "Plains", "Swamp", "Forest", "Wrath of God", "Swords to Plowshares");
        Random rnd = new Random(20261209L);
        for (int h : new int[]{0, 1, 4, 7}) {
            List<String> hand = BeliefDeterminizer.sampleProxyCardNames(monoRed, h, new double[]{0.95, 0.95, 0.95, 0.95, 0.95, 0.1}, rnd);
            if (hand.size() != h) {
                throw new AssertionError("Hand size mismatch: expected " + h + ", got " + hand.size());
            }
            for (String nm : hand) {
                if (nonRedForbidden.contains(nm)) {
                    throw new AssertionError("Color-identity violation for Mono-Red: " + nm);
                }
            }
        }

        // 5. Belief responsiveness: Mono-Blue high counter belief vs zero counter belief
        int monoBlue = 1 << 1;
        Set<String> blueCounters = Set.of("Counterspell", "Negate", "Arcane Denial", "Swan Song", "Pact of Negation");
        int highHits = 0, zeroHits = 0;
        for (int trial = 0; trial < 200; trial++) {
            List<String> hi = BeliefDeterminizer.sampleProxyCardNames(monoBlue, 5, new double[]{0.98, 0.0, 0.0, 0.0, 0.0, 0.0}, rnd);
            for (String nm : hi) if (blueCounters.contains(nm)) { highHits++; break; }
            List<String> lo = BeliefDeterminizer.sampleProxyCardNames(monoBlue, 5, new double[]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, rnd);
            for (String nm : lo) if (blueCounters.contains(nm)) { zeroHits++; break; }
        }
        if (highHits < 175 || zeroHits != 0) {
            throw new AssertionError("Belief counter responsiveness failed: highHits=" + highHits + ", zeroHits=" + zeroHits);
        }

        // 6. Open-mana color & CMC aware sampling: 1 Blue open -> Swan Song (1U) dominates over uncastable Counterspell (UU)
        int[] oneBlueOpen = new int[]{0, 1, 0, 0, 0, 1};
        int swanHits = 0;
        for (int trial = 0; trial < 200; trial++) {
            List<String> h1u = BeliefDeterminizer.sampleProxyCardNames(monoBlue, oneBlueOpen, 4, new double[]{0.99, 0.0, 0.0, 0.0, 0.0, 0.0}, rnd);
            if (h1u.contains("Swan Song")) swanHits++;
        }
        if (swanHits < 150) {
            throw new AssertionError("Expected 1-Blue open mana to strongly prefer Swan Song, got swanHits=" + swanHits);
        }
        // 1 White open -> Swords to Plowshares / Path to Exile (1W) dominates
        int monoWhite = 1 << 0;
        int[] oneWhiteOpen = new int[]{1, 0, 0, 0, 0, 1};
        int white1cmcHits = 0;
        for (int trial = 0; trial < 200; trial++) {
            List<String> h1w = BeliefDeterminizer.sampleProxyCardNames(monoWhite, oneWhiteOpen, 4, new double[]{0.0, 0.0, 0.99, 0.0, 0.0, 0.0}, rnd);
            if (h1w.contains("Swords to Plowshares") || h1w.contains("Path to Exile")) white1cmcHits++;
        }
        if (white1cmcHits < 150) {
            throw new AssertionError("Expected 1-White open mana to strongly prefer 1-CMC White removal, got " + white1cmcHits);
        }
        System.out.println("JAVA_V8_HARNESS_OK tieDiff=" + tieDiff + " tactDiff=" + tactDiff + " highHits=" + highHits + " swanHits=" + swanHits);
    }
}
""",
        encoding="utf-8",
    )
    subprocess.run(["javac", "-cp", full_cp, str(java_src)], check=True, capture_output=True, text=True)
    res = subprocess.run(["java", "-cp", full_cp, "V8JavaUnitHarness"], check=True, capture_output=True, text=True)
    assert "JAVA_V8_HARNESS_OK" in res.stdout


def test_v8_mixed_belief_replay_collation_and_oracle_trunk_isolation(tmp_path: Path) -> None:
    """Verify mixed 3-dim legacy + 6-dim V8 replay collation, opp_belief_mask, and zero trunk grad from oracle_critic."""
    sp_dir = tmp_path / "mixed_sp"
    sp_dir.mkdir(parents=True)
    games = [
        {"i": 0, "id": "g_v7", "win": True, "winner_seat": 0, "policy_trainable": True, "seat": 0, "turns": 8, "elim_order": [1, 2, 3]},
        {"i": 1, "id": "g_v8", "win": False, "winner_seat": 2, "policy_trainable": True, "seat": 0, "turns": 9, "elim_order": [0, 1, 3]},
    ]
    (sp_dir / "games_summary.jsonl").write_text("\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8")
    rows = [
        _make_traj_row(game_id="g_v7", seat=0, decision=0, turn=2, nn_v=0.1, searched=True, opp_dim=V5_OPP_DIM, opp_belief=[1, 0, 1, 0, 1, 0, 1, 1, 0]),
        _make_traj_row(game_id="g_v8", seat=0, decision=0, turn=3, nn_v=-0.1, searched=False, opp_dim=V8_OPP_DIM, opp_belief=[1, 0, 1, 1, 0, 1] * 3),
        _make_traj_row(game_id="g_v8", seat=0, decision=1, turn=4, nn_v=-0.2, searched=True, opp_dim=V8_OPP_DIM, opp_belief=[0, 1, 0, 1, 1, 0] * 3),
    ]
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ds = load_replay_window([sp_dir], recency_decay=1.0)
    assert len(ds) == 3
    batch = collate_replay_batch([ds[i] for i in range(len(ds))])
    assert batch["opponents"].shape == (3, OPP_SLOTS, V8_OPP_DIM)
    assert batch["opp_belief"].shape == (3, OPP_SLOTS, V8_BELIEF_DIM)
    assert batch["opp_belief_mask"].shape == (3, OPP_SLOTS, V8_BELIEF_DIM)
    # Row 0 came from 3-dim legacy V7: slots 0..2 masked in, slots 3..5 masked out, padded opp cols 20..25 are zero
    assert torch.all(batch["opp_belief_mask"][0, :, :3] == 1.0)
    assert torch.all(batch["opp_belief_mask"][0, :, 3:] == 0.0)
    assert torch.all(batch["opponents"][0, :, V5_OPP_DIM:] == 0.0)
    # Rows 1..2 came from 6-dim V8: all 6 belief channels active
    assert torch.all(batch["opp_belief_mask"][1:, :, :] == 1.0)
    assert [s.seat_step_idx for s in ds.samples] == [0, 0, 1]

    # Prove oracle_critic_forward strictly detaches public trunk (ZERO grad on trunk, non-zero grad on oracle_fc)
    model = AlphaZeroV5TransformerNet(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        opp_dim=V8_OPP_DIM,
        belief_dim=V8_BELIEF_DIM,
    )
    model.zero_grad(set_to_none=True)
    enc = model.encode_v5(
        batch["state"],
        batch["opponents"],
        batch["seat_alive"],
        batch["entities"],
        batch["entity_mask"],
    )
    oc = model.oracle_critic_forward(enc["seats"], batch["seat_alive"], batch["opp_belief"])
    oc["oracle_seat_logits"].sum().backward()
    for name, p in model.named_parameters():
        if name.startswith(("oracle_fc1.", "oracle_fc2.")):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0, f"Expected grad on {name}"
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, f"Privileged grad leaked into public param {name}!"


def test_v8_suphx_oracle_critic_distill_and_td_awr_training_step(tmp_path: Path) -> None:
    """Run an end-to-end V8 train_alphazero_step verifying Suphx oracle critic, KL distillation, 6-dim belief, and privileged TD-AWR."""
    sp_dir = tmp_path / "v8_sp"
    sp_dir.mkdir(parents=True)
    games: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20261209)
    for g_idx in range(16):
        gid = f"v8_g{g_idx:02d}"
        w_seat = g_idx % 4
        games.append(
            {
                "i": g_idx,
                "id": gid,
                "win": w_seat == 0,
                "winner_seat": w_seat,
                "policy_trainable": True,
                "seat": 0,
                "turns": 10,
                "elim_order": [s for s in range(4) if s != w_seat],
            }
        )
        # Mix 6-dim V8 games (first 12) and 3-dim legacy anchor games (last 4)
        is_v8_row = g_idx < 12
        for dec in range(6):
            b_vec = [int(x) for x in rng.integers(0, 2, size=(18 if is_v8_row else 9))]
            rows.append(
                _make_traj_row(
                    game_id=gid,
                    seat=0,
                    decision=dec,
                    turn=2 + dec,
                    nn_v=float(0.3 if w_seat == 0 else -0.2),
                    searched=(dec % 3 == 0),  # 2 searched + 4 unsearched steps per game
                    opp_dim=(V8_OPP_DIM if is_v8_row else V5_OPP_DIM),
                    opp_belief=b_vec,
                )
            )
    (sp_dir / "games_summary.jsonl").write_text("\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8")
    with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ds = load_replay_window([sp_dir], recency_decay=1.0)
    model = AlphaZeroV5TransformerNet(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        opp_dim=V8_OPP_DIM,
        belief_dim=V8_BELIEF_DIM,
    )
    oracle_w_before = model.oracle_fc2.weight.detach().clone()
    train_cfg = {
        "epochs": 2,
        "batch_size": 16,
        "lr": 1e-3,
        "val_frac": 0.25,
        "val_min_games": 4,
        "value_loss_weight": 0.5,
        "aux_belief_weight": 0.35,
        "oracle_critic_weight": 0.50,
        "oracle_distill_beta": 0.35,
        "oracle_td_awr_blend": 0.75,
        "awr_weight": 0.30,
        "awr_kl_weight": 0.10,
        "awr_win_only": False,
        "td_value_weight": 0.30,
        "retrace_td": True,
        "policy_surprise_weight": 0.60,
        "amp": "off",
    }
    report = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg=train_cfg,
        device="cpu",
        seed=42,
        nn_value_weight=0.20,
    )
    fin = report["final"]
    assert fin["oracle_loss"] > 0.0
    assert fin["belief_loss"] > 0.0
    assert fin["oracle_adv_used"] > 0, "Expected single-step privileged oracle TD advantages to activate on unsearched steps!"
    assert not torch.allclose(oracle_w_before, model.oracle_fc2.weight.detach()), "Oracle critic weights must train!"

    # Also verify refresh_oracle_td_advantages populates finite non-zero advantages on consecutive steps
    n_ref = refresh_oracle_td_advantages(model, ds, batch_size=32, dev=torch.device("cpu"))
    assert n_ref > 0


def test_v8_mcts_jvm_props_eval_cap_and_warm_start(tmp_path: Path) -> None:
    """Verify all 16 V8 JVM props, closed-loop c_scale, decoupled eval_mcts.nn_value_weight_cap, and automatic V7->V8 warm-start."""
    cfg = json.loads((REPO_ROOT / "configs" / "v8.json").read_text(encoding="utf-8"))
    props = mcts_jvm_props(cfg["mcts"], nn_value_weight=0.30, is_eval=False)
    for flag in (
        "-Daz.mcts.gumbelMinMaxNorm=true",
        "-Daz.mcts.gumbelSigmaMinSpan=0.0800",
        "-Daz.mcts.trivialMaxPrior=0.9000",
        "-Daz.mcts.playoutCapMinEntropy=0.6500",
        "-Daz.mcts.quotaFullCapOnly=true",
        "-Daz.mcts.fullCapOppLookaheadProb=0.3000",
        "-Daz.mcts.beliefDeterminize=true",
        "-Daz.mcts.gtCfrEta=0.4500",
        "-Daz.mcts.uncertaintyAdaptiveVal=true",
        "-Daz.mcts.nnValueWeightCap=0.3500",
        "-Daz.mcts.adaptiveSims=true",
        "-Daz.mcts.adaptiveMaxSims=48",
        "-Daz.mcts.leafBatchSize=4",
        "-Daz.mcts.crackbackLookahead=true",
        "-Daz.mcts.multiOppStackResponse=true",
        "-Daz.mcts.antiKingmakingWeight=0.0800",
        "-Daz.mulligan.learned=false",
    ):
        assert flag in props, f"Missing V8 JVM prop {flag} in {props}"

    # Closed-loop mcts_kl adaptive gumbel_c_scale controller (low KL bumps up, high KL steps down, idempotent per iter)
    st_low = {"gumbel_c_scale": 0.22, "history": [{"train_final": {"mcts_kl": 0.04}}]}
    assert _next_gumbel_c_scale(cfg["mcts"], st_low, iteration=2) == pytest.approx(0.25)
    st_hi = {"gumbel_c_scale": 0.22, "history": [{"train_final": {"mcts_kl": 0.48}}]}
    assert _next_gumbel_c_scale(cfg["mcts"], st_hi, iteration=2) == pytest.approx(0.19)
    st_idem = {"gumbel_c_scale": 0.28, "gumbel_c_scale_iter": 3, "history": [{"train_final": {"mcts_kl": 0.04}}]}
    assert _next_gumbel_c_scale(cfg["mcts"], st_idem, iteration=3) == pytest.approx(0.28)

    # Decoupled eval_mcts.nn_value_weight_cap clamps eval weight at 0.30 even at iter 20 with strong val stats
    eval_mcts = _eval_mcts_cfg(cfg)
    assert cfg["mcts"]["learned_mulligan"] is False
    assert eval_mcts["learned_mulligan"] is False
    strong_state = {
        "history": [
            {"train_final": {"val_games": 40, "val_v_gap": 0.60, "val_seat_win_acc": 0.60, "val_value_loss": 0.95}}
        ]
    }
    train_w = _nn_value_weight_for_iter(cfg["mcts"], iteration=20, state=strong_state)
    eval_w = _nn_value_weight_for_iter(eval_mcts, iteration=20, state=strong_state)
    assert train_w == pytest.approx(0.35, abs=1e-4)
    assert eval_w == pytest.approx(0.30, abs=1e-4)
    eval_props = mcts_jvm_props(eval_mcts, nn_value_weight=eval_w, is_eval=True)
    assert "-Daz.mcts.playoutCapMinEntropy=0.5500" in eval_props
    assert "-Daz.mcts.gumbelSigmaMinSpan=0.1400" in eval_props
    assert "-Daz.mulligan.learned=false" in eval_props

    # Automatic V7 -> V8 warm-start via _init_or_load_checkpoints
    v7_model = AlphaZeroV5TransformerNet(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        opp_dim=V5_OPP_DIM,
        belief_dim=V7_BELIEF_DIM,
    )
    v7_pt = tmp_path / "v7_champ.pt"
    v7_json = tmp_path / "v7_champ.json"
    v7_model.save_bundle(v7_pt, v7_json, metadata={"iteration": 20})

    v8_cfg = {
        "model": {
            "arch": "v8_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "opp_dim": V8_OPP_DIM,
            "belief_dim": V8_BELIEF_DIM,
        }
    }
    run_dir = tmp_path / "v8_run"
    champ_pt, champ_json, _, _ = _init_or_load_checkpoints(run_dir, v8_cfg, init_checkpoint=v7_pt)
    loaded_v8, _ = load_any_checkpoint(champ_pt, device="cpu")
    assert isinstance(loaded_v8, AlphaZeroV5TransformerNet)
    assert loaded_v8.opp_dim == V8_OPP_DIM
    assert loaded_v8.belief_dim == V8_BELIEF_DIM
    sess = ort.InferenceSession(str(champ_json.with_name(f"{champ_json.stem}_encoder.onnx")), providers=["CPUExecutionProvider"])
    assert len(sess.get_outputs()) == 8 and sess.get_outputs()[-1].name == "opp_belief_probs"


def test_v8_cluster_pillar6_resilience(tmp_path: Path) -> None:
    """Verify Pillar 6 proactive 10h rotation, anchor shard packing, and V7->V8 cluster init."""
    v7_model = AlphaZeroV5TransformerNet(
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        opp_dim=V5_OPP_DIM,
        belief_dim=V7_BELIEF_DIM,
    )
    v7_pt = tmp_path / "init_v7.pt"
    v7_json = tmp_path / "init_v7.json"
    v7_model.save_bundle(v7_pt, v7_json, metadata={"iteration": 20})

    cfg_p = tmp_path / "v8_test_cfg.json"
    cfg_p.write_text(
        json.dumps(
            {
                "model": {
                    "arch": "v8_transformer",
                    "hidden_dim": 64,
                    "num_layers": 2,
                    "num_heads": 4,
                    "ffn_dim": 128,
                    "opp_dim": V8_OPP_DIM,
                    "belief_dim": V8_BELIEF_DIM,
                },
                "cluster": {
                    "release_tag": "v8-latest",
                    "backup_per_iter_replay": True,
                    "backup_anchor_shards": True,
                    "replay_tail_iters": 6,
                    "proactive_rotate_hours": 10.0,
                },
            }
        ),
        encoding="utf-8",
    )

    anchor_dir = tmp_path / "anchor_corpus"
    for c in range(3):
        ch = anchor_dir / f"chunk_{c:03d}"
        ch.mkdir(parents=True)
        (ch / "done.json").write_text("{}", encoding="utf-8")
        (ch / "games_summary.jsonl").write_text('{"i":0}\n', encoding="utf-8")
        with gzip.open(ch / "trajectories.jsonl.gz", "wt", encoding="utf-8") as gf:
            gf.write('{"x":' + str(c) + '}\n')

    orch = GoldenClusterOrchestrator(
        config_path=cfg_p,
        run_dir=tmp_path / "cluster_run",
        init_checkpoint=v7_pt,
        anchor_corpus_dir=anchor_dir,
        release_tag="v8-latest",
        client=object(),  # type: ignore[arg-type]
    )
    # 1. Cluster init automatically warm-started V7 -> V8
    loaded, _ = load_any_checkpoint(orch.champ_pt, device="cpu")
    assert isinstance(loaded, AlphaZeroV5TransformerNet)
    assert loaded.opp_dim == V8_OPP_DIM and loaded.belief_dim == V8_BELIEF_DIM

    # 2. Proactive 10h rotation check
    assert orch.should_proactive_rotate(now_ts=orch._boot_ts + 9.5 * 3600.0) is False
    assert orch.should_proactive_rotate(now_ts=orch._boot_ts + 10.01 * 3600.0) is True

    # 3. Anchor shard packing respects max_shard_bytes and packs all chunks cleanly
    shards = orch._pack_anchor_shards(max_shard_bytes=1024 * 1024)
    assert len(shards) == 1 and shards[0].name == "anchor_shard_01.tar.gz"
    with tarfile.open(shards[0], "r:gz") as tf:
        names = set(tf.getnames())
    assert "chunk_000/done.json" in names and "chunk_002/trajectories.jsonl.gz" in names


def test_v8_cross_stage_value_brake_does_not_throttle_healthy_stage3() -> None:
    """Verify Stage-1 curriculum low val_loss (~0.89) never falsely throttles healthy Stage-3 value heads (<= good_loss)."""
    cfg = json.loads((REPO_ROOT / "configs" / "v8.json").read_text(encoding="utf-8"))
    eval_mcts = _eval_mcts_cfg(cfg)

    # Exact V8.2 Stage 1 -> Stage 3 trajectory (Iter 1-3 easy 20-deck loss ~0.897, Iter 12-17 42-deck loss ~1.04-1.057)
    hist_stage3_healthy = [
        {"iter": 1, "train_final": {"val_games": 40, "val_v_gap": 0.76, "val_seat_win_acc": 0.67, "val_value_loss": 0.8516}},
        {"iter": 3, "train_final": {"val_games": 60, "val_v_gap": 0.75, "val_seat_win_acc": 0.66, "val_value_loss": 0.8970}},
        {"iter": 12, "train_final": {"val_games": 136, "val_v_gap": 0.49, "val_seat_win_acc": 0.53, "val_value_loss": 1.0412}},
        {"iter": 13, "train_final": {"val_games": 154, "val_v_gap": 0.49, "val_seat_win_acc": 0.53, "val_value_loss": 1.0390}},
        {"iter": 14, "train_final": {"val_games": 170, "val_v_gap": 0.51, "val_seat_win_acc": 0.53, "val_value_loss": 1.0345}},
        {"iter": 15, "train_final": {"val_games": 107, "val_v_gap": 0.54, "val_seat_win_acc": 0.53, "val_value_loss": 1.0468}},
        {"iter": 16, "train_final": {"val_games": 126, "val_v_gap": 0.51, "val_seat_win_acc": 0.53, "val_value_loss": 1.0482}},
        {"iter": 17, "train_final": {"val_games": 144, "val_v_gap": 0.4947, "val_seat_win_acc": 0.5265, "val_value_loss": 1.0566}},
    ]
    st_healthy = {"history": hist_stage3_healthy, "pretrain_val": {"val_games": 38, "val_value_loss": 1.0511}}
    assert _nn_value_weight_for_iter(cfg["mcts"], iteration=18, state=st_healthy) == pytest.approx(0.35, abs=1e-4)
    assert _nn_value_weight_for_iter(eval_mcts, iteration=18, state=st_healthy) == pytest.approx(0.30, abs=1e-4)

    # Mildly above good_loss (1.09) compares against recent Stage-3 window (~1.0345), NOT ancient Stage-1 0.8516!
    hist_mild = hist_stage3_healthy + [
        {"iter": 18, "train_final": {"val_games": 130, "val_v_gap": 0.45, "val_seat_win_acc": 0.51, "val_value_loss": 1.090}},
    ]
    w_mild = _nn_value_weight_for_iter(cfg["mcts"], iteration=19, state={"history": hist_mild})
    assert w_mild > 0.25

    # Genuine severe regression within recent Stage-3 window (1.0345 -> 1.21) STILL slams the brake cleanly to 0.0!
    hist_regressed = hist_stage3_healthy + [
        {"iter": 18, "train_final": {"val_games": 130, "val_v_gap": 0.35, "val_seat_win_acc": 0.44, "val_value_loss": 1.210}},
    ]
    assert _nn_value_weight_for_iter(cfg["mcts"], iteration=19, state={"history": hist_regressed}) == 0.0

