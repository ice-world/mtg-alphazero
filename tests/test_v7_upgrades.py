"""Unit tests for V7 upgrades: frontier config & deck split isolation, zero hidden-information
leakage static audit for opponent belief targets, training-only opponent belief head +
Retrace(lambda) TD + legacy checkpoint compatibility, PFSP opponent/deck sampling & stats,
and KataGo Playout Cap Randomization JVM properties.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from mtg_alphazero.features import (
    OPP_SLOTS,
    V5_ACTION_DIM,
    V5_ENTITY_DIM,
    V5_GLOBAL_DIM,
    V5_OPP_DIM,
)
from mtg_alphazero.model import AlphaZeroV5TransformerNet, load_any_checkpoint
from mtg_alphazero.replay_buffer import collate_replay_batch, load_replay_window
from mtg_alphazero.selfplay import (
    make_selfplay_schedule,
    mcts_jvm_props,
    pfsp_sample_checkpoint,
    update_pfsp_stats,
)
from mtg_alphazero.train import train_alphazero_step


REPO_ROOT = Path(__file__).resolve().parents[1]
_COUNT_PREFIX_RE = re.compile(r"^\d+x?\s+", re.IGNORECASE)


def _parse_dck_commanders(dck_path: Path) -> set[str]:
    """Parse normalized commander card names from the [Commander] section of a Forge .dck file."""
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
    """Replace Java comments and string/char literal interiors with spaces while preserving character offsets."""
    out = list(src)
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif ch == "/" and nxt == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch == '"' and nxt == '"' and i + 2 < n and src[i + 2] == '"':
            i += 3
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    if src[i] != "\n":
                        out[i] = " "
                    if src[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == '"' and i + 2 < n and src[i + 1] == '"' and src[i + 2] == '"':
                    i += 3
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
        elif ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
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


def _extract_java_method_bodies(masked_src: str, method_name: str) -> list[tuple[int, int, str]]:
    """Return `(body_start, body_end, body_text)` tuples for all Java method definitions named `method_name`."""
    header_re = re.compile(
        rf"^[ \t]*(?:(?:public|private|protected|static|final|synchronized)\s+)+"
        rf"[\w\.\[\]]+(?:\s*<[^\n;{{}}]+>)?(?:\[\])*\s+"
        rf"{re.escape(method_name)}\s*\([^;{{}}]*\)\s*"
        rf"(?:throws\s+[\w,\s\.]+)?\{{",
        re.MULTILINE,
    )
    bodies: list[tuple[int, int, str]] = []
    n = len(masked_src)
    for m in header_re.finditer(masked_src):
        open_idx = m.end() - 1
        depth = 0
        end_idx = -1
        for i in range(open_idx, n):
            ch = masked_src[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        assert end_idx > open_idx, f"Unbalanced braces while parsing Java method {method_name}"
        bodies.append((open_idx, end_idx, masked_src[open_idx:end_idx]))
    return bodies


def _make_v7_traj_row(
    *,
    game_id: str,
    seat: int,
    decision: int,
    turn: int,
    nn_v: float,
    searched: bool,
    opp_belief: list[int] | None = None,
    teacher: bool = False,
    surface: str = "priority",
) -> dict[str, Any]:
    n_act = 4
    row: dict[str, Any] = {
        "game_id": game_id,
        "seat": seat,
        "decision": decision,
        "turn": turn,
        "surface": surface,
        "state": [0.1] * V5_GLOBAL_DIM,
        "opponents": [[0.2] * V5_OPP_DIM for _ in range(OPP_SLOTS)],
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


def test_v7_config_deck_split_isolation_and_frontier_hyperparams() -> None:
    """Verify configs/v7.json preserves strict deck/commander split isolation and enables all V7 frontier knobs."""
    cfg_path = REPO_ROOT / "configs" / "v7.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    decks_cfg = cfg["decks"]
    train_list = decks_cfg["train"]
    dev_list = decks_cfg["dev"]
    transfer_list = decks_cfg["transfer"]

    train = set(train_list)
    dev = set(dev_list)
    transfer = set(transfer_list)

    assert len(train) == len(train_list) and len(train) >= 4
    assert len(dev) == len(dev_list)
    assert len(transfer) == len(transfer_list)

    assert dev == {"ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"}
    assert transfer == {"AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"}
    assert len(train & dev) == 0
    assert len(train & transfer) == 0
    assert len(dev & transfer) == 0

    train_brackets = decks_cfg.get("train_brackets") or {}
    if train_brackets:
        for b_name, b_decks in train_brackets.items():
            b_set = set(b_decks)
            assert len(b_set) > 0, f"Empty bracket {b_name}"
            assert b_set.issubset(train), f"Bracket {b_name} contains decks outside train: {sorted(b_set - train)}"

    decks_dir = REPO_ROOT / "decks"
    split_commanders: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for split_name, deck_names in (("train", train), ("dev", dev), ("transfer", transfer)):
        for deck_name in sorted(deck_names):
            dck_path = decks_dir / f"{deck_name}.dck"
            assert dck_path.is_file(), f"Missing deck file for {split_name} split: {dck_path}"
            cmdrs = _parse_dck_commanders(dck_path)
            assert len(cmdrs) >= 1, f"No [Commander] entries parsed from {dck_path}"
            split_commanders[split_name] |= cmdrs

    assert len(split_commanders["train"] & split_commanders["dev"]) == 0
    assert len(split_commanders["train"] & split_commanders["transfer"]) == 0
    assert len(split_commanders["dev"] & split_commanders["transfer"]) == 0

    mcts_cfg = cfg["mcts"]
    assert mcts_cfg["sims"] >= 32
    assert 0.0 < mcts_cfg["playout_cap_full_prob"] < 1.0
    assert mcts_cfg["playout_cap_fast_sims"] >= 4

    eval_mcts_cfg = cfg["eval_mcts"]
    assert eval_mcts_cfg["playout_cap_full_prob"] == 1.0

    league_cfg = cfg["selfplay"]["league"]
    assert league_cfg["pfsp_enabled"] is True
    assert league_cfg["pfsp_power"] >= 1.0
    assert league_cfg["pfsp_deck_weight"] > 0.0

    tr_cfg = cfg["training"]
    assert tr_cfg["retrace_td"] is True
    assert tr_cfg["value_window_iters"] >= 12
    assert tr_cfg["aux_belief_weight"] > 0.0

    pre_cfg = cfg["pretrain"]
    assert pre_cfg["aux_belief_weight"] > 0.0

    cluster_cfg = cfg["cluster"]
    assert cluster_cfg["release_tag"] == "v7-latest"


def test_v7_zero_hidden_info_leakage_static_audit() -> None:
    """Statically verify encodeOppBeliefTargets is training-logging-only and never leaks into inference encoders."""
    edh_src = (REPO_ROOT / "java" / "EdhFeatures.java").read_text(encoding="utf-8")
    driver_src = (REPO_ROOT / "java" / "AlphaZeroDriver.java").read_text(encoding="utf-8")

    edh_masked = _mask_java_comments_and_literals(edh_src)
    driver_masked = _mask_java_comments_and_literals(driver_src)

    # 1. encodeOppBeliefTargets must be defined in EdhFeatures.java
    belief_defs = _extract_java_method_bodies(edh_masked, "encodeOppBeliefTargets")
    assert len(belief_defs) >= 1, "encodeOppBeliefTargets must be defined in java/EdhFeatures.java"

    # 2. encodeOppBeliefTargets must be called in AlphaZeroDriver.java ONLY inside recordTrajectoryWithAr
    record_bodies = _extract_java_method_bodies(driver_masked, "recordTrajectoryWithAr")
    assert len(record_bodies) >= 1, "recordTrajectoryWithAr not found in java/AlphaZeroDriver.java"

    driver_calls = list(re.finditer(r"\bencodeOppBeliefTargets\s*\(", driver_masked))
    assert len(driver_calls) >= 1, "Expected at least one call to encodeOppBeliefTargets in AlphaZeroDriver.java"
    for call in driver_calls:
        inside_record = any(start <= call.start() < end for start, end, _ in record_bodies)
        assert inside_record, (
            f"Hidden info leakage: encodeOppBeliefTargets called outside recordTrajectoryWithAr at offset {call.start()}"
        )

    # 3. None of encodeObservation, encodeObservationV5, or fillPriorityFeatures may call encodeOppBeliefTargets
    for method_name in ("encodeObservation", "encodeObservationV5", "fillPriorityFeatures"):
        bodies = _extract_java_method_bodies(edh_masked, method_name)
        assert len(bodies) >= 1, f"Expected method {method_name} in java/EdhFeatures.java"
        for _, _, body in bodies:
            assert not re.search(r"\bencodeOppBeliefTargets\b", body), (
                f"Hidden info leakage: {method_name} references encodeOppBeliefTargets"
            )


def test_v7_opponent_belief_head_retrace_and_legacy_ckpt_compat(tmp_path: Path) -> None:
    """Verify V7 opponent belief head, ONNX exclusion, legacy ckpt loading, replay collation, and Retrace TD step."""
    torch.manual_seed(70)
    model = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    model.eval()

    bsz, n_ent, n_act = 2, 4, 5
    g_state = torch.randn(bsz, V5_GLOBAL_DIM)
    opps = torch.randn(bsz, OPP_SLOTS, V5_OPP_DIM)
    alive = torch.ones(bsz, 4)
    ents = torch.randn(bsz, n_ent, V5_ENTITY_DIM)
    emask = torch.ones(bsz, n_ent)
    acts = torch.randn(bsz, n_act, V5_ACTION_DIM)
    offs = torch.zeros(bsz, n_act)
    ts = torch.full((bsz, n_act), -1, dtype=torch.long)
    te = torch.full((bsz, n_act), -1, dtype=torch.long)

    with torch.no_grad():
        out = model.forward_v5(
            global_state=g_state,
            opponents=opps,
            seat_alive=alive,
            actions=acts,
            offsets=offs,
            entities=ents,
            entity_mask=emask,
            target_seats=ts,
            target_entities=te,
        )
    assert "opp_belief_logits" in out
    assert out["opp_belief_logits"].shape == (bsz, 3, 3)
    assert torch.isfinite(out["opp_belief_logits"]).all()

    # ONNX export must exclude training-only opp_belief_logits (only the 7 inference outputs)
    manifest_path = model.export_onnx_v5(tmp_path / "v7_test.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    enc_onnx_path = manifest_path.parent / manifest["encoder_onnx"]
    assert enc_onnx_path.is_file()
    sess = ort.InferenceSession(str(enc_onnx_path), providers=["CPUExecutionProvider"])
    enc_output_names = [o.name for o in sess.get_outputs()]
    assert "opp_belief_logits" not in enc_output_names
    assert len(enc_output_names) == 7
    assert enc_output_names == [
        "seats",
        "table_ctx",
        "ent_h",
        "ent_mean",
        "init_ar_ctx",
        "seat_win_probs",
        "values",
    ]

    # Backward-compatible loading: strip belief_fc1.* and belief_fc2.* from a saved .pt bundle
    full_pt = tmp_path / "v7_full.pt"
    full_json = tmp_path / "v7_full.json"
    model.save_bundle(full_pt, full_json, metadata={"iteration": 3})
    ckpt = torch.load(full_pt, map_location="cpu", weights_only=True)
    orig_sd = ckpt["state_dict"]
    stripped_sd = {
        k: v for k, v in orig_sd.items() if not k.startswith(("belief_fc1.", "belief_fc2."))
    }
    assert len(stripped_sd) < len(orig_sd), "Expected belief_fc1.* and belief_fc2.* parameters in V7 state_dict"
    ckpt["state_dict"] = stripped_sd
    legacy_pt = tmp_path / "v6_legacy.pt"
    torch.save(ckpt, legacy_pt)

    reloaded, meta = load_any_checkpoint(legacy_pt, device="cpu")
    assert isinstance(reloaded, AlphaZeroV5TransformerNet)
    assert meta.get("iteration") == 3
    reloaded.eval()
    with torch.no_grad():
        rel_out = reloaded.forward_v5(
            global_state=g_state,
            opponents=opps,
            seat_alive=alive,
            actions=acts,
            offsets=offs,
            entities=ents,
            entity_mask=emask,
            target_seats=ts,
            target_entities=te,
        )
    assert rel_out["opp_belief_logits"].shape == (bsz, 3, 3)
    assert torch.isfinite(rel_out["opp_belief_logits"]).all()

    # Synthetic V7 JSONL replay window loading + collation + Retrace(lambda) & belief training step
    sp_dir = tmp_path / "iter_001" / "selfplay"
    sp_dir.mkdir(parents=True)

    games = [
        {
            "id": f"v7g{g_idx}",
            "seat": 0,
            "win": 1 if g_idx == 0 else 0,
            "winner_seat": g_idx % 4,
            "turns": 12,
            "ending": "won",
            "policy_trainable": True,
        }
        for g_idx in range(4)
    ]
    (sp_dir / "games_summary.jsonl").write_text(
        "".join(json.dumps(g) + "\n" for g in games),
        encoding="utf-8",
    )

    belief_vec = [1, 0, 1, 0, 1, 0, 0, 0, 1]
    traj_rows: list[dict[str, Any]] = []
    for g_idx in range(4):
        nn_vals = [-0.2, -0.05, 0.1, 0.25, 0.4, 0.6] if g_idx == 0 else [0.1, 0.0, -0.15, -0.3, -0.45, -0.6]
        for step_idx, v in enumerate(nn_vals):
            # Include opp_belief on almost all rows, omitting on 2 rows to verify has_opp_belief masking
            include_belief = not (g_idx == 3 and step_idx >= 4)
            traj_rows.append(
                _make_v7_traj_row(
                    game_id=f"v7g{g_idx}",
                    seat=0,
                    decision=step_idx,
                    turn=step_idx + 2,
                    nn_v=v,
                    searched=(step_idx % 2 == 0),
                    opp_belief=belief_vec if include_belief else None,
                    teacher=False,
                )
            )
    (sp_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in traj_rows),
        encoding="utf-8",
    )

    ds = load_replay_window([sp_dir], td_n_steps=4)
    assert len(ds) == 24
    ds_stats = ds.stats()
    assert ds_stats["has_opp_belief"] == 22

    batch = collate_replay_batch(ds.samples)
    assert "opp_belief" in batch
    assert "has_opp_belief" in batch
    assert batch["opp_belief"].shape == (24, 3, 3)
    assert batch["has_opp_belief"].shape == (24,)
    assert batch["has_opp_belief"].dtype == torch.bool
    assert int(batch["has_opp_belief"].sum().item()) == 22
    np.testing.assert_allclose(
        batch["opp_belief"][0].numpy(),
        np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        atol=1e-6,
    )

    torch.manual_seed(71)
    train_model = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    report = train_alphazero_step(
        model=train_model,
        dataset=ds,
        train_cfg={
            "aux_belief_weight": 0.15,
            "td_value_weight": 0.25,
            "retrace_td": True,
            "retrace_clip": 1.0,
            "policy_surprise_weight": 1.5,
            "seat_prior_calib_weight": 0.05,
            "ema_decay": 0.95,
            "epochs": 2,
            "batch_size": 8,
            "lr": 1e-3,
            "val_frac": 0.0,
        },
        device="cpu",
        seed=71,
    )
    final = report["final"]
    assert math.isfinite(final["loss"])
    assert all(torch.isfinite(p).all() for p in train_model.parameters())
    assert math.isfinite(final["belief_loss"]) and final["belief_loss"] >= 0.0
    assert 0.0 <= final["belief_acc"] <= 1.0
    assert 0.15 <= final["retrace_rho"] <= 1.0


def test_v7_pfsp_sampling_stats_and_deck_schedule(tmp_path: Path) -> None:
    """Verify PFSP checkpoint sampling, exact rolling PFSP stat updates, and PFSP deck-weighted scheduling."""
    ckpt1 = tmp_path / "iter_001.json"
    ckpt2 = tmp_path / "iter_002.json"
    ckpt1.write_text("{}", encoding="utf-8")
    ckpt2.write_text("{}", encoding="utf-8")

    hist_strs = [str(ckpt1), str(ckpt2)]
    pfsp_ckpt_stats = {
        "iter_001": {"wins": 1, "games": 10},
        "iter_002": {"wins": 9, "games": 10},
    }
    rng = random.Random(202607)
    picks = [
        Path(
            pfsp_sample_checkpoint(
                hist_strs,
                pfsp_ckpt_stats,
                rng,
                power=2.0,
                exploiter_prob=0.15,
            )
        ).stem
        for _ in range(400)
    ]
    counts = Counter(picks)
    assert counts["iter_001"] > 3 * counts["iter_002"], (
        f"Expected tough opponent iter_001 to be sampled >3x more than iter_002, got {dict(counts)}"
    )

    # Exact PFSP stats accounting across MCTS wins, losses, duplicate opponent specs, and non-MCTS/non-natural filters
    ckpt_stats: dict[str, dict[str, int]] = {}
    deck_stats: dict[str, dict[str, int]] = {}
    synthetic_outcomes: list[dict[str, Any]] = [
        {
            "id": "g0000",
            "seat": 0,
            "recorded_seats": [0, 2],
            "pod": ["D0", "D1", "D2", "D3"],
            "seat_specs": [f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt1}", f"mcts|{tmp_path / 'latest.json'}", "forge"],
            "win": 1,
            "winner_seat": 0,
            "policy_trainable": True,
        },
        {
            "id": "g0001",
            "seat": 0,
            "recorded_seats": [0, 2],
            "pod": ["D0", "D1", "D2", "D3"],
            "seat_specs": [f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt1}", f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt2}"],
            "win": 0,
            "winner_seat": 1,
            "policy_trainable": True,
        },
        {
            "id": "g0002",
            "seat": 0,
            "recorded_seats": [0, 2],
            "pod": ["D0", "D1", "D2", "D3"],
            "seat_specs": [f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt2}", f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt2}"],
            "win": 0,
            "winner_seat": 2,
            "policy_trainable": True,
        },
        # Fast value game (policy_trainable=False) must be ignored
        {
            "id": "f0000",
            "seat": 0,
            "recorded_seats": [0, 1, 2, 3],
            "pod": ["D0", "D1", "D2", "D3"],
            "seat_specs": [f"policy_rec|{tmp_path / 'latest.json'}", f"policy_rec|{ckpt1}", f"policy_rec|{tmp_path / 'latest.json'}", f"policy_rec|{ckpt2}"],
            "win": 1,
            "winner_seat": 0,
            "policy_trainable": False,
        },
        # Non-natural timeout game (win=None) must be ignored
        {
            "id": "g0003",
            "seat": 0,
            "recorded_seats": [0, 2],
            "pod": ["D0", "D1", "D2", "D3"],
            "seat_specs": [f"mcts|{tmp_path / 'latest.json'}", f"policy|{ckpt1}", f"mcts|{tmp_path / 'latest.json'}", "forge"],
            "win": None,
            "winner_seat": None,
            "policy_trainable": True,
        },
    ]
    update_pfsp_stats(synthetic_outcomes, ckpt_stats, deck_stats)
    assert ckpt_stats == {
        "iter_001": {"wins": 1, "games": 2},
        "iter_002": {"wins": 1, "games": 2},
    }
    assert deck_stats == {
        "D0": {"wins": 1, "games": 3},
        "D2": {"wins": 1, "games": 3},
    }

    # PFSP deck-weighted selfplay schedule prioritizes weak deck D0 while preserving 4 distinct decks per pod
    schedule = make_selfplay_schedule(
        decks=["D0", "D1", "D2", "D3"],
        num_games=40,
        seed=7,
        pfsp_deck_stats={
            "D0": {"wins": 0, "games": 20},
            "D1": {"wins": 15, "games": 20},
            "D2": {"wins": 15, "games": 20},
            "D3": {"wins": 15, "games": 20},
        },
        pfsp_deck_weight=0.5,
    )
    assert len(schedule) == 40
    focal_counts = Counter(j["deck"] for j in schedule)
    assert focal_counts["D0"] > focal_counts["D1"], (
        f"Expected weak deck D0 to be scheduled strictly more than D1, got {dict(focal_counts)}"
    )
    for job in schedule:
        pod = job["pod"]
        assert len(pod) == 4
        assert len(set(pod)) == 4
        assert pod[job["seat"]] == job["deck"]


def test_v7_playout_cap_jvm_props() -> None:
    """Verify KataGo Playout Cap Randomization JVM props for train self-play and strict 1.0 override during eval."""
    train_props = mcts_jvm_props(
        {"sims": 40, "playout_cap_full_prob": 0.30, "playout_cap_fast_sims": 6},
        nn_value_weight=0.35,
        is_eval=False,
    )
    assert "-Daz.mcts.sims=40" in train_props
    assert "-Daz.mcts.playoutCapFullProb=0.3000" in train_props
    assert "-Daz.mcts.playoutCapFastSims=6" in train_props

    eval_props = mcts_jvm_props(
        {"sims": 40, "playout_cap_full_prob": 0.30, "playout_cap_fast_sims": 6},
        nn_value_weight=0.35,
        is_eval=True,
    )
    assert "-Daz.mcts.sims=40" in eval_props
    assert "-Daz.mcts.playoutCapFullProb=1.0000" in eval_props
    assert "-Daz.mcts.playoutCapFastSims=6" in eval_props
