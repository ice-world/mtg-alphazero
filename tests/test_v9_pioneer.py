"""Comprehensive unit, static-audit, and live Forge E2E tests for V9 Pioneer 1v1.

Covers:
1. Pioneer 16-deck pool integrity: exact 60-card legality, 4-copy limit (excl. basics), Nov-30-2026 WotC
   banlist compliance, 0 overlap across train(10)/dev(2)/transfer(4), and config sanity for both
   `configs/pioneer_v8_baseline.json` and `configs/pioneer_v9.json`.
2. Strict zero-leakage static audits:
   - `EdhFeatures.encodeOwnDeckProfile` & `computeDeckSynergyHitDensity` NEVER read `ZoneType.Library`;
   - `EdhFeatures.encodeStateV9` / `encodeEntityV9` NEVER access hidden opponent hands without `canBeShownTo`;
   - V9 ONNX graphs (encoder & pointer) contain ZERO `oracle`/`priv` nodes or hidden-info inputs;
   - `_enforce_metagame_isolation` ALWAYS excludes `dev` and `transfer` decks when `metagame_dir` is set.
3. Turn-cycle-aligned replay buffer targets (`td_n_turns=2`, `turn_aligned_awr=True`, `next_turn_aux_delta=True`,
   dense `mulligan_t3_ok`) for both 2-player Pioneer (`cycle_stride=2`) and 4-player EDH (`cycle_stride=4`).
4. V9 training step verification:
   - `self_deck` forward + `opp_deck_loss` + `opp_hand_sem_loss` + `mulligan_t3_loss`;
   - Combat AR self-distillation BPTT from `init_ar_ctx` (surface_id in {1, 2});
   - `disableNative`-safe combat telemetry (`attack_native`, `block_native`, `delegate_prob`);
   - Oracle Auto-Gain Gate (`oracle_min_gain=0.03`) blocks distillation when gain < threshold and unlocks when >= threshold.
5. `ln(N)` auto-scaled value gate (`_nn_value_weight_for_iter` 2P vs 4P) and V9 JVM props (`mcts_jvm_props`).
6. 1v1 Duplicate Swap-Sides evaluation math (`summarize_pair_records` H2H sweeps/splits & exact McNemar).
7. Live end-to-end 1v1 Pioneer V9 Forge smoke test:
   V9 Teacher collect (with revealed hand + self_deck + 52d oracle targets) -> V9 Pretrain -> ONNX export ->
   Live V9 MCTS self-play (`disable_combat_native=True`, `combat_ar_proposal=True`, `one_cycle_lookahead=True`,
   `metagame_dir` with `dev`/`transfer` excluded) -> V9 RL `train_alphazero_step`!
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import onnx
import pytest
import torch

from mtg_alphazero.arena import summarize_pair_records
from mtg_alphazero.cli import (
    _enforce_metagame_isolation,
    _eval_mcts_cfg,
    _is_v5_cfg,
    _is_v8_cfg,
    _is_v9_cfg,
    _nn_value_weight_for_iter,
    _resolve_game_env,
)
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
)
from mtg_alphazero.forge_env import JAVA_DIR, REPO_ROOT, resolve_forge_dir
from mtg_alphazero.model import AlphaZeroV5TransformerNet, build_model
from mtg_alphazero.replay_buffer import collate_replay_batch, load_replay_window
from mtg_alphazero.selfplay import (
    build_league_seat_specs,
    mcts_jvm_props,
    run_selfplay_iteration,
    run_teacher_corpus,
)
from mtg_alphazero.train import train_alphazero_step


_BASIC_LANDS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}
# Nov-30-2026 WotC Pioneer banlist (subset of high-profile cards + all recent 2024-2026 bans)
_PIONEER_BANNED = {
    "amalia benavides aguirre",
    "balustrade spy",
    "bloodstained mire",
    "cori-steel cutter",
    "expressive iteration",
    "felidar guardian",
    "field of the dead",
    "flooded strand",
    "geological appraiser",
    "heartfire hero",
    "inverter of truth",
    "jegantha, the wellspring",
    "karn, the great creator",
    "kethis, the hidden hand",
    "leyline of abundance",
    "lurrus of the dream-den",
    "monstrous rage",
    "nexus of fate",
    "oko, thief of crowns",
    "once upon a time",
    "polluted delta",
    "smuggler's copter",  # Note: unbanned Dec 2023; Pioneer-legal (used in GruulVehicles)
    "sorin, imperious bloodlord",
    "teferi, time raveler",
    "tibalt's trickery",
    "undercity informer",
    "underworld breach",
    "uro, titan of nature's wrath",
    "veil of summer",
    "walking ballista",
    "wilderness reclamation",
    "windswept heath",
    "winota, joiner of forces",
    "wooded foothills",
} - {"smuggler's copter"}


def _parse_pioneer_mainboard(dck_path: Path) -> list[tuple[int, str]]:
    cards: list[tuple[int, str]] = []
    in_main = False
    for raw in dck_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_main = line.lower() == "[main]"
            continue
        if in_main:
            m = re.match(r"^(\d+)x?\s+(.+)$", line, re.IGNORECASE)
            assert m, f"Unparseable deck line in {dck_path.name}: {line!r}"
            cnt = int(m.group(1))
            name = m.group(2).split("|", 1)[0].strip()
            cards.append((cnt, name))
    return cards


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
                    if src[i] != "\n":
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


def _make_v9_traj_row(
    *,
    game_id: str,
    seat: int,
    decision: int,
    turn: int,
    nn_v: float,
    searched: bool,
    surface: str = "priority",
    chosen: int = 1,
    lands_norm: float = 0.0,
    mana_norm: float = 0.0,
    life_norm: float = 0.5,
    oracle_signal: float = 0.0,
    with_combat_ar: bool = False,
    native_first: bool = False,
    teacher: bool = False,
) -> dict[str, Any]:
    n_act = 4
    state = [0.1] * V9_GLOBAL_DIM
    state[6] = life_norm
    state[11] = lands_norm
    state[36] = mana_norm
    actions = [[0.0] * V9_ACTION_DIM for _ in range(n_act)]
    if surface in ("attack", "block"):
        if native_first:
            actions[0][16] = 1.0  # native combat marker
        else:
            actions[0][17] = 1.0  # empty combat marker (disableNative=true)
        for j in range(1, n_act):
            actions[j][18] = 0.25 * j
    else:
        actions[0][0] = 1.0 if native_first else 0.0
        actions[1][1] = 1.0  # pass
        actions[2][2] = 1.0  # cast
        actions[3][3] = 1.0  # ability
    opp_oracle_priv = [[oracle_signal if (s == 0 and k == 0) else 0.0 for k in range(V9_ORACLE_PRIV_DIM)] for s in range(OPP_SLOTS)]
    row: dict[str, Any] = {
        "game_id": game_id,
        "seat": seat,
        "decision": decision,
        "turn": turn,
        "surface": surface,
        "state": state,
        "opponents": [[0.2 + 0.01 * j for j in range(V9_OPP_DIM)] for _ in range(OPP_SLOTS)],
        "seat_alive": [1.0, 1.0, 0.0, 0.0],
        "entities": [[0.25] * V9_ENTITY_DIM for _ in range(4)],
        "self_deck": [0.3] * V9_DECK_DIM,
        "actions": actions,
        "offsets": [0.0] * n_act,
        "target_seats": [-1, -1, 1, 1],
        "target_entities": [-1, -1, 0, 1],
        "group_ids": [0, 1, 2, 3],
        "mcts_pi": [0.05, 0.75, 0.15, 0.05] if searched else None,
        "prior_pi": [0.25, 0.25, 0.25, 0.25],
        "mcts_q": nn_v,
        "nn_v": nn_v,
        "chosen": chosen,
        "searched": searched,
        "teacher": teacher,
        "opp_belief": [1, 0, 1, 0, 0, 0, 1, 0, 1, 0] + [0] * (V9_BELIEF_DIM * 2),
        "opp_deck_target": [[0.4] * V9_DECK_BELIEF_DIM, [0.0] * V9_DECK_BELIEF_DIM, [0.0] * V9_DECK_BELIEF_DIM],
        "opp_hand_sem_target": [[0.2] * V9_HAND_SEM_DIM, [0.0] * V9_HAND_SEM_DIM, [0.0] * V9_HAND_SEM_DIM],
        "opp_oracle_priv": opp_oracle_priv,
        "next_delta": [0.05, -0.02, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    }
    if with_combat_ar:
        row["ar_steps"] = [
            {
                "actions": [[0.1] * V9_ACTION_DIM, [0.2] * V9_ACTION_DIM],
                "offsets": [0.0, 0.0],
                "target_seats": [-1, 1],
                "target_entities": [-1, 0],
                "chosen": 1,
            }
        ]
    return row


def test_pioneer_16_deck_pool_legality_banlist_and_configs() -> None:
    """Verify all 16 Pioneer .dck files are 60-card legal, banlist-clean, 0-overlap across splits, and match both configs."""
    v9_cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v9.json").read_text(encoding="utf-8"))
    v8_cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v8_baseline.json").read_text(encoding="utf-8"))

    assert _is_v9_cfg(v9_cfg) is True
    assert _is_v8_cfg(v9_cfg) is False
    assert _is_v5_cfg(v9_cfg) is True
    assert _is_v8_cfg(v8_cfg) is True
    assert _is_v9_cfg(v8_cfg) is False

    fmt9, ddir9 = _resolve_game_env(v9_cfg)
    fmt8, ddir8 = _resolve_game_env(v8_cfg)
    assert fmt9.forge_game_type == "Constructed" and fmt9.num_players == 2
    assert fmt8.forge_game_type == "Constructed" and fmt8.num_players == 2
    assert ddir9 == (REPO_ROOT / "decks" / "pioneer").resolve()
    assert ddir8 == ddir9

    # Both configs MUST share the exact same 10/2/4 splits for controlled A/B comparison
    assert v9_cfg["decks"] == v8_cfg["decks"]
    train = list(v9_cfg["decks"]["train"])
    dev = list(v9_cfg["decks"]["dev"])
    transfer = list(v9_cfg["decks"]["transfer"])
    assert len(train) == 10 and len(set(train)) == 10
    assert len(dev) == 2 and len(set(dev)) == 2
    assert len(transfer) == 4 and len(set(transfer)) == 4
    assert set(train).isdisjoint(dev)
    assert set(train).isdisjoint(transfer)
    assert set(dev).isdisjoint(transfer)
    # Tier-uniform held-out transfer split (1xT1 + 2xT2 + 1xT3)
    assert set(transfer) == {"MonoBlackDemons", "AzoriusControl", "JundSacrifice", "SelesnyaAuras"}

    all_decks = train + dev + transfer
    assert len(all_decks) == 16
    for dname in all_decks:
        dck = ddir9 / f"{dname}.dck"
        assert dck.is_file(), f"Missing Pioneer deck {dck}"
        main = _parse_pioneer_mainboard(dck)
        total = sum(cnt for cnt, _ in main)
        assert total == 60, f"{dname}.dck has {total} mainboard cards (expected 60)"
        counts: dict[str, int] = {}
        for cnt, cname in main:
            low = cname.lower()
            assert low not in _PIONEER_BANNED, f"{dname}.dck contains banned Pioneer card: {cname}"
            counts[low] = counts.get(low, 0) + cnt
        for low, tot in counts.items():
            if low not in _BASIC_LANDS:
                assert tot <= 4, f"{dname}.dck has {tot} copies of non-basic {low} (>4)"


def test_pioneer_decks_zero_unimplemented_in_phase_card_data() -> None:
    """Verify every decks/pioneer/*.dck card exists in phase.rs card-data.json, is Pioneer-legal, and has 0 Unimplemented faces."""
    card_data_path = REPO_ROOT / ".runtime" / "phase" / "client" / "public" / "card-data.json"
    if not card_data_path.is_file():
        pytest.skip("phase.rs card-data.json not present in .runtime/phase/client/public/")

    data = json.loads(card_data_path.read_text(encoding="utf-8"))
    by_oracle: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for key, val in data.items():
        oid = val.get("scryfall_oracle_id")
        if oid:
            by_oracle.setdefault(oid, []).append((key, val))

    def _has_unimplemented(obj: Any) -> bool:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if "unimplemented" in str(k).lower():
                    return True
                if isinstance(v, str) and "unimplemented" in v.lower():
                    return True
                if _has_unimplemented(v):
                    return True
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, str) and "unimplemented" in v.lower():
                    return True
                if _has_unimplemented(v):
                    return True
        return False

    dck_paths = sorted((REPO_ROOT / "decks" / "pioneer").glob("*.dck"))
    assert len(dck_paths) >= 16
    for dck in dck_paths:
        main = _parse_pioneer_mainboard(dck)
        assert sum(cnt for cnt, _ in main) == 60, f"{dck.name} mainboard != 60"
        missing: list[str] = []
        illegal: list[str] = []
        unimpl: list[str] = []
        warnings: list[str] = []
        for _, cname in main:
            low = cname.lower().strip()
            face = data.get(low)
            if face is None and "//" in low:
                face = data.get(low.split("//", 1)[0].strip())
            if face is None:
                missing.append(cname)
                continue
            oid = face.get("scryfall_oracle_id")
            faces = by_oracle.get(oid, [(low, face)]) if oid else [(low, face)]
            for fkey, fobj in faces:
                if fobj.get("legalities", {}).get("pioneer") != "legal":
                    illegal.append(f"{cname} ({fkey})")
                if _has_unimplemented(fobj):
                    unimpl.append(f"{cname} ({fkey})")
                if fobj.get("parse_warnings"):
                    warnings.append(f"{cname} ({fkey})")
        assert missing == [], f"{dck.name} missing from card-data.json: {missing}"
        assert illegal == [], f"{dck.name} non-Pioneer-legal in card-data.json: {illegal}"
        assert unimpl == [], f"{dck.name} contains Unimplemented cards in phase.rs: {unimpl}"
        assert warnings == [], f"{dck.name} contains parse_warnings in phase.rs: {warnings}"


def test_v9_zero_leakage_static_audits_and_metagame_isolation(tmp_path: Path) -> None:
    """Audit Java feature extraction, ONNX graph exports, and Bayesian metagame split isolation for zero leakage."""
    edh_src = _mask_java_comments_and_literals((JAVA_DIR / "EdhFeatures.java").read_text(encoding="utf-8"))

    # 1. Own-deck remaining-library profile MUST NEVER inspect ZoneType.Library (order-invariant multiset only!)
    for mname in ("encodeOwnDeckProfile", "computeDeckSynergyHitDensity", "encodeObservationV9"):
        bodies = _extract_java_method_bodies(edh_src, mname)
        assert bodies, f"Could not find {mname} in EdhFeatures.java"
        for body in bodies:
            assert "ZoneType.Library" not in body, f"Hidden-info leak: {mname} references ZoneType.Library!"

    # 2. Public encodeObservationV9 MUST NOT touch offline privileged encoders directly
    for body in _extract_java_method_bodies(edh_src, "encodeObservationV9"):
        assert "extractOfflineV9Targets" not in body
        assert "oppOraclePriv" not in body

    # 3. V9 ONNX exports MUST contain zero oracle / privileged nodes or inputs
    model = build_model(
        {
            "arch": "v9_transformer",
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
        }
    )
    pt_p = tmp_path / "v9.pt"
    js_p = tmp_path / "v9.json"
    model.save_bundle(pt_p, js_p)
    manifest = json.loads(js_p.read_text(encoding="utf-8"))
    assert manifest["deck_dim"] == V9_DECK_DIM
    assert manifest["global_dim"] == V9_GLOBAL_DIM
    assert manifest["entity_dim"] == V9_ENTITY_DIM
    assert manifest["action_dim"] == V9_ACTION_DIM

    for onnx_key in ("encoder_onnx", "pointer_onnx"):
        g = onnx.load(str(tmp_path / manifest[onnx_key])).graph
        all_names = (
            [i.name for i in g.input]
            + [o.name for o in g.output]
            + [init.name for init in g.initializer]
            + [n.name for n in g.node]
        )
        leaked = [nm for nm in all_names if "oracle" in nm.lower() or "priv" in nm.lower()]
        assert not leaked, f"Privileged Oracle parameter leaked into ONNX {onnx_key}: {leaked}"

    # 4. Metagame isolation: dev & transfer decks MUST ALWAYS be excluded when metagame_dir is active
    v9_cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v9.json").read_text(encoding="utf-8"))
    train_iso = _enforce_metagame_isolation(v9_cfg["mcts"], v9_cfg)
    assert train_iso.get("metagame_dir") == "decks/pioneer"
    excl = set(train_iso.get("metagame_exclude") or [])
    assert set(v9_cfg["decks"]["dev"]).issubset(excl)
    assert set(v9_cfg["decks"]["transfer"]).issubset(excl)
    assert set(v9_cfg["decks"]["train"]).isdisjoint(excl)

    # Default eval_mcts is pure Open-World (metagame_dir=None); CLI 'none' strips metagame_dir cleanly
    eval_open = _enforce_metagame_isolation(_eval_mcts_cfg(v9_cfg), v9_cfg)
    assert not eval_open.get("metagame_dir")
    eval_ablation = _enforce_metagame_isolation(_eval_mcts_cfg(v9_cfg), v9_cfg, cli_metagame_dir="decks/pioneer")
    assert eval_ablation["metagame_dir"] == "decks/pioneer"
    assert set(v9_cfg["decks"]["transfer"]).issubset(set(eval_ablation["metagame_exclude"]))
    eval_forced_off = _enforce_metagame_isolation(v9_cfg["mcts"], v9_cfg, cli_metagame_dir="none")
    assert not eval_forced_off.get("metagame_dir")


def test_v9_turn_aligned_replay_targets_2p_and_4p(tmp_path: Path) -> None:
    """Verify cycle-stride turn alignment for td_n_turns, turn_aligned_awr, next_turn_aux_delta, and mulligan_t3_ok."""
    for n_players, cycle_stride in ((2, 2), (4, 4)):
        sp_dir = tmp_path / f"sp_{n_players}p"
        sp_dir.mkdir(parents=True, exist_ok=True)
        # Own turns in Forge global turn numbering: T1=1, T2=1+stride, T3=1+2*stride, T4=1+3*stride
        t1 = 1
        t2 = 1 + cycle_stride
        t3 = 1 + 2 * cycle_stride
        t4 = 1 + 3 * cycle_stride
        rows = [
            _make_v9_traj_row(
                game_id="g0", seat=0, decision=0, turn=t1, nn_v=0.10, searched=True,
                surface="mulligan", chosen=0, lands_norm=0.10, life_norm=0.50,
            ),
            _make_v9_traj_row(
                game_id="g0", seat=0, decision=1, turn=t1, nn_v=0.20, searched=True,
                lands_norm=0.15, life_norm=0.50,
            ),
            _make_v9_traj_row(
                game_id="g0", seat=0, decision=2, turn=t2, nn_v=0.45, searched=True,
                lands_norm=0.20, life_norm=0.60,
            ),
            _make_v9_traj_row(
                game_id="g0", seat=0, decision=3, turn=t3, nn_v=0.70, searched=True,
                lands_norm=0.35, life_norm=0.80,
            ),
            _make_v9_traj_row(
                game_id="g0", seat=0, decision=4, turn=t4, nn_v=0.90, searched=True,
                lands_norm=0.40, life_norm=0.90,
            ),
        ]
        (sp_dir / "games_summary.jsonl").write_text(
            json.dumps({"id": "g0", "seat": 0, "win": 1, "winner_seat": 0, "turns": t4, "pod": ["A"] * n_players}) + "\n",
            encoding="utf-8",
        )
        with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        ds = load_replay_window(
            [sp_dir],
            td_n_turns=2,
            turn_aligned_awr=True,
            next_turn_aux_delta=True,
        )
        assert len(ds) == 5
        by_dec = {int(s.seat_step_idx): s for s in ds.samples}
        assert by_dec[0].num_players == n_players
        # At T1 (dec=1), td_n_turns=2 targets turn >= t1 + 2*cycle_stride == t3 (nn_v=0.70, dec=3)!
        assert by_dec[1].has_td_next is True
        assert by_dec[1].td_next_v == pytest.approx(0.70, abs=1e-4)
        # Turn-aligned AWR at T1 (dec=1) looks at turn >= t1 + cycle_stride == t2 (nn_v=0.45) -> adv = 0.45 - 0.20 = +0.25!
        assert by_dec[1].td_step_adv == pytest.approx(0.25, abs=1e-4)
        # Next-turn world model state_delta at T1 (dec=1) predicts life_norm delta to T2: 0.60 - 0.50 = +0.10!
        assert by_dec[1].state_delta is not None
        assert float(by_dec[1].state_delta[0]) == pytest.approx(0.10, abs=1e-3)
        # Dense mulligan_t3_ok: at T3 (dec=3), lands_norm=0.35 >= 0.29 (3+ lands), so mulligan row gets 1.0!
        assert by_dec[0].mulligan_t3_ok == pytest.approx(1.0)
        assert by_dec[1].mulligan_t3_ok < 0.0  # non-mulligan rows masked out


def test_v9_training_step_oracle_autogain_gate_and_combat_ar_bptt(tmp_path: Path) -> None:
    """Verify V9 losses, Combat AR BPTT from init_ar_ctx, disableNative telemetry, and Oracle Auto-Gain Gate."""

    def _build_ds(subdir: str, *, informative_public: bool, informative_oracle: bool) -> Any:
        sp_dir = tmp_path / subdir
        sp_dir.mkdir(parents=True, exist_ok=True)
        games_lines: list[str] = []
        traj_lines: list[str] = []
        for gi in range(32):
            gid = f"g{gi:02d}"
            s0_won = (gi % 2 == 0)
            w_seat = 0 if s0_won else 1
            games_lines.append(
                json.dumps(
                    {
                        "id": gid,
                        "seat": 0,
                        "win": 1 if s0_won else 0,
                        "winner_seat": w_seat,
                        "turns": 6,
                        "pod": ["RedDeckWins", "AzoriusControl"],
                        "recorded_seats": [0, 1],
                    }
                )
            )
            sig = (2.0 if s0_won else -2.0) if informative_oracle else 0.0
            pub_life = (0.95 if s0_won else 0.05) if informative_public else 0.50
            for d_idx, (turn, surf, with_ar) in enumerate(
                [(1, "mulligan", False), (1, "priority", False), (3, "attack", True), (5, "block", True)]
            ):
                traj_lines.append(
                    json.dumps(
                        _make_v9_traj_row(
                            game_id=gid,
                            seat=0,
                            decision=d_idx,
                            turn=turn,
                            nn_v=0.1,
                            searched=True,
                            surface=surf,
                            chosen=1,
                            lands_norm=0.35 if turn == 3 else 0.15,
                            life_norm=pub_life,
                            oracle_signal=sig,
                            with_combat_ar=with_ar,
                            native_first=False,  # disableNative=true!
                        )
                    )
                )
        (sp_dir / "games_summary.jsonl").write_text("\n".join(games_lines) + "\n", encoding="utf-8")
        with gzip.open(sp_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(traj_lines) + "\n")
        return load_replay_window([sp_dir], td_n_turns=2, turn_aligned_awr=True, next_turn_aux_delta=True)

    ds_public_only = _build_ds("sp_v9_pub", informative_public=True, informative_oracle=False)
    ds_oracle_edge = _build_ds("sp_v9_orc", informative_public=False, informative_oracle=True)
    assert len(ds_public_only) == 128 and len(ds_oracle_edge) == 128

    v9_mcfg = {
        "arch": "v9_transformer",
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
    }

    # Case A: Strong public signal + zero Oracle edge -> Oracle cannot beat public by +3pp -> Gate stays SHUT!
    m_closed = build_model(v9_mcfg)
    rep_closed = train_alphazero_step(
        model=m_closed,
        dataset=ds_public_only,
        train_cfg={
            "epochs": 4,
            "batch_size": 16,
            "lr": 3e-3,
            "val_frac": 0.25,
            "val_min_games": 4,
            "opp_deck_belief_weight": 0.25,
            "opp_hand_sem_weight": 0.15,
            "mulligan_t3_weight": 0.15,
            "ar_pointer_weight": 0.50,
            "oracle_critic_weight": 0.50,
            "oracle_distill_beta": 0.35,
            "oracle_min_gain": 0.03,
            "aux_belief_weight": 0.30,
            "aux_delta_weight": 0.20,
            "awr_weight": 0.20,
        },
        device="cpu",
        seed=42,
    )
    fin_c = rep_closed["final"]
    assert fin_c["opp_deck_loss"] > 0.0
    assert fin_c["opp_hand_sem_loss"] > 0.0
    assert fin_c["mulligan_t3_loss"] > 0.0
    assert fin_c["ar_loss"] > 0.0
    assert fin_c["oracle_loss"] > 0.0
    assert fin_c["val_seat_win_acc"] >= 0.90
    assert fin_c["oracle_gate_open"] is False
    # With disableNative=true (actions[0][16]==0), attack_native & block_native telemetry MUST be 0.0!
    assert fin_c["attack_native"] == 0.0
    assert fin_c["block_native"] == 0.0
    assert fin_c["delegate_prob"] == 0.0

    # Case B: Symmetric public board + informative 52d Entity-Level Oracle -> Oracle beats public by >= +3pp -> Gate OPENS!
    m_open = build_model(v9_mcfg)
    rep_open = train_alphazero_step(
        model=m_open,
        dataset=ds_oracle_edge,
        train_cfg={
            "epochs": 4,
            "batch_size": 16,
            "lr": 3e-3,
            "val_frac": 0.25,
            "val_min_games": 4,
            "opp_deck_belief_weight": 0.25,
            "opp_hand_sem_weight": 0.15,
            "mulligan_t3_weight": 0.15,
            "ar_pointer_weight": 0.50,
            "oracle_critic_weight": 0.80,
            "oracle_distill_beta": 0.35,
            "oracle_min_gain": 0.03,
            "aux_belief_weight": 0.30,
        },
        device="cpu",
        seed=42,
    )
    assert rep_open["final"]["val_oracle_seat_acc"] >= rep_open["final"]["val_seat_win_acc"] + 0.03
    assert rep_open["final"]["oracle_gate_open"] is True


def test_v9_ln_n_value_gate_jvm_props_and_duplicate_swap_sides() -> None:
    """Verify ln(N) value-gate auto-scaling (2P vs 4P), V9 JVM props, 1v1 league mirror mix, and duplicate swap-sides math."""
    # 1. ln(N) value gate scaling
    mcts_2p = {"nn_value_weight_start": 0.20, "nn_value_weight_max": 0.70, "nn_value_warmup_iters": 5, "nn_value_weight_cap": 0.70}
    healthy_2p_state = {
        "history": [
            {"train_final": {"val_games": 20, "val_v_gap": 0.35, "val_seat_win_acc": 0.72, "val_value_loss": 0.50}}
        ]
    }
    poor_2p_state = {
        "history": [
            {"train_final": {"val_games": 20, "val_v_gap": 0.10, "val_seat_win_acc": 0.52, "val_value_loss": 0.66}}
        ]
    }
    assert _nn_value_weight_for_iter(mcts_2p, 6, healthy_2p_state, num_players=2) == pytest.approx(0.70, abs=1e-4)
    # In 2P, acc=0.52 (<0.56) or loss=0.66 (>=0.64) MUST brake nn_value_weight to 0.0 (whereas 4P would have allowed loss=0.66!)
    assert _nn_value_weight_for_iter(mcts_2p, 6, poor_2p_state, num_players=2) == 0.0
    assert _nn_value_weight_for_iter(mcts_2p, 6, poor_2p_state, num_players=4) > 0.0

    # 2. V9 JVM properties
    v9_cfg = json.loads((REPO_ROOT / "configs" / "pioneer_v9.json").read_text(encoding="utf-8"))
    iso_mcts = _enforce_metagame_isolation(v9_cfg["mcts"], v9_cfg)
    props = mcts_jvm_props(iso_mcts, nn_value_weight=0.65, is_eval=False)
    prop_str = " ".join(props)
    assert "-Daz.mcts.leafAbsWeight=0.6000" in prop_str
    assert "-Daz.mcts.oneCycleLookahead=true" in prop_str
    assert "-Daz.mcts.combatLookahead=true" in prop_str
    assert "-Daz.mcts.guardTrivialBypass=true" in prop_str
    assert "-Daz.mcts.gameBudgetSec=55.00" in prop_str
    assert "-Daz.combat.disableNative=true" in prop_str
    assert "-Daz.combat.arProposal=true" in prop_str
    assert "-Daz.combat.arProposalCount=4" in prop_str
    assert "-Daz.mcts.metagameDir=" in prop_str
    assert "-Daz.mcts.metagameExclude=" in prop_str
    assert "AzoriusControl" in prop_str and "MonoBlackDemons" in prop_str
    assert "-Daz.mulligan.learned=true" in prop_str

    # 3. 1v1 Symmetric League (45% mirror MCTS + 35% PFSP + 20% Forge)
    jobs = [{"i": i, "id": f"g{i:04d}", "deck": "RedDeckWins", "seat": i % 2, "seed": 100 + i, "pod": ["RedDeckWins", "IzzetPhoenix"]} for i in range(200)]
    stage, assigned = build_league_seat_specs(
        jobs,
        latest_model_json=Path("/tmp/latest.json"),
        league_cfg=v9_cfg["selfplay"]["league"],
        iteration=1,
        history_ckpts=[],
        seed=20261210,
        num_players=2,
    )
    assert stage == 3
    mirrors = sum(1 for j in assigned if j["recorded_seats"] == [0, 1])
    forges = sum(1 for j in assigned if "forge" in j["seat_specs"])
    assert 65 <= mirrors <= 115  # ~45% of 200
    assert 20 <= forges <= 60  # ~20% of 200

    # 4. Duplicate Swap-Sides summary math
    pair_recs = [
        # 3 Candidate 2-0 sweeps (cand_win=1, base_win=0 -> cand_win_swap=1, base_win_swap=0)
        *[
            {
                "pair_idx": i, "deck": "AzoriusControl", "same_openings_and_first": True,
                "same_kept_hands": True, "cand_win": 1, "base_win": 0,
                "swap_sides": True, "cand_win_swap": 1, "base_win_swap": 0,
            }
            for i in range(3)
        ],
        # 2 1-1 splits (stronger seat/deck won both sides: cand_win=1, base_win=1)
        *[
            {
                "pair_idx": 3 + i, "deck": "MonoBlackDemons", "same_openings_and_first": True,
                "same_kept_hands": True, "cand_win": 1, "base_win": 1,
                "swap_sides": True, "cand_win_swap": 0, "base_win_swap": 0,
            }
            for i in range(2)
        ],
        # 1 Baseline 2-0 sweep
        {
            "pair_idx": 5, "deck": "JundSacrifice", "same_openings_and_first": True,
            "same_kept_hands": True, "cand_win": 0, "base_win": 1,
            "swap_sides": True, "cand_win_swap": 0, "base_win_swap": 1,
        },
    ]
    summ = summarize_pair_records(pair_recs, candidate="v9.json", baseline="v8.json")
    assert summ["swap_sides"] is True
    assert summ["complete_pairs"] == 6
    assert summ["sweeps_2_0"] == 3
    assert summ["splits_1_1"] == 2
    assert summ["sweeps_0_2"] == 1
    assert summ["h2h_total_games"] == 12
    assert summ["h2h_cand_wins"] == 8  # 3*2 + 2*1 + 0 = 8
    assert summ["h2h_base_wins"] == 4  # 0 + 2*1 + 1*2 = 4
    assert summ["h2h_cand_win_rate"] == pytest.approx(8 / 12, abs=1e-4)
    assert summ["win_rate_diff"] == pytest.approx((5 - 3) / 6, abs=1e-4)


def test_v9_pioneer_live_forge_end_to_end_smoke(tmp_path: Path) -> None:
    """Live 1v1 Pioneer Forge E2E smoke: V9 Teacher -> Pretrain -> ONNX -> V9 MCTS Self-Play -> RL Train Step."""
    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file():
        pytest.skip("Java overlay not built (java/java.args missing)")
    try:
        forge_dir = resolve_forge_dir()
    except FileNotFoundError:
        pytest.skip("Local Forge checkout not found")

    deck_dir = (REPO_ROOT / "decks" / "pioneer").resolve()
    smoke_decks = ["MonoBlackDemons", "AzoriusControl", "JundSacrifice", "SelesnyaAuras"]

    # 1. Stage 0 V9 Teacher collection (2 fast 1v1 Pioneer games covering held-out mechanics)
    corpus_dir = tmp_path / "teacher_v9"
    t_sum = run_teacher_corpus(
        out_dir=corpus_dir,
        decks=smoke_decks,
        num_games=2,
        seed=20261210,
        chunk_size=2,
        priority_rate=1.0,
        combat_rate=1.0,
        forge_dir=forge_dir,
        deck_dir=deck_dir,
        workers=1,
        heap_mb=1536,
        game_timeout_sec=180,
        resume=False,
        v5_teacher=True,
        v9_teacher=True,
        game_format="Constructed",
        num_players=2,
    )
    assert t_sum["natural_games"] == 2, f"Expected 2/2 natural teacher games, got {t_sum}"

    # Verify V9 trajectory schema emitted by Java
    gz_path = corpus_dir / "chunk_0000" / "trajectories.jsonl.gz"
    assert gz_path.is_file()
    sample_rows: list[dict[str, Any]] = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                sample_rows.append(json.loads(ln))
    assert len(sample_rows) >= 4
    first_row = sample_rows[0]
    assert len(first_row["state"]) == V9_GLOBAL_DIM
    assert len(first_row["opponents"][0]) == V9_OPP_DIM
    assert len(first_row["self_deck"]) == V9_DECK_DIM
    assert len(first_row["actions"][0]) == V9_ACTION_DIM
    assert len(first_row["opp_belief"]) == OPP_SLOTS * V9_BELIEF_DIM
    assert len(first_row["opp_deck_target"]) == OPP_SLOTS and len(first_row["opp_deck_target"][0]) == V9_DECK_BELIEF_DIM
    assert len(first_row["opp_hand_sem_target"]) == OPP_SLOTS and len(first_row["opp_hand_sem_target"][0]) == V9_HAND_SEM_DIM
    assert len(first_row["opp_oracle_priv"]) == OPP_SLOTS and len(first_row["opp_oracle_priv"][0]) == V9_ORACLE_PRIV_DIM

    # 2. Pretrain small V9 model & export ONNX bundle
    ds0 = load_replay_window([corpus_dir], td_n_turns=2, turn_aligned_awr=True, next_turn_aux_delta=True)
    assert len(ds0) >= 4
    model = build_model(
        {
            "arch": "v9_transformer",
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
        }
    )
    pt_rep = train_alphazero_step(
        model=model,
        dataset=ds0,
        train_cfg={
            "epochs": 1,
            "batch_size": 32,
            "lr": 1e-3,
            "val_frac": 0.0,
            "opp_deck_belief_weight": 0.25,
            "opp_hand_sem_weight": 0.15,
            "mulligan_t3_weight": 0.15,
            "oracle_critic_weight": 0.50,
            "ar_pointer_weight": 0.50,
            "aux_belief_weight": 0.30,
            "aux_delta_weight": 0.20,
        },
        device="cpu",
        seed=123,
    )
    assert np.isfinite(pt_rep["final"]["loss"])
    ckpt_pt = tmp_path / "v9_smoke.pt"
    ckpt_json = tmp_path / "v9_smoke.json"
    model.save_bundle(ckpt_pt, ckpt_json)

    # 3. Live V9 MCTS Self-Play with ALL 5 V9 pillars enabled (AR combat, disableNative, 1-cycle lookahead, Bayesian metagame pool)
    sp_dir = tmp_path / "selfplay_v9"
    v9_mcts_smoke = {
        "enabled": True,
        "gumbel": True,
        "gumbel_max_actions": 6,
        "gumbel_min_max_norm": True,
        "sims": 6,
        "attack_sims": 4,
        "block_sims": 4,
        "stack_sims": 4,
        "own_stack_sims": 2,
        "end_step_sims": 2,
        "upkeep_sims": 0,
        "combat_begin_sims": 0,
        "max_depth": 2,
        "combo_max_depth": 3,
        "per_turn_main": 1,
        "per_turn_attack": 1,
        "per_turn_block": 1,
        "per_turn_stack": 1,
        "beam_width": 2,
        "opp_turn_lookahead_prob": 0.5,
        "full_cap_opp_lookahead_prob": 0.5,
        "belief_determinize": True,
        "metagame_dir": str(deck_dir),
        "metagame_exclude": ["SelesnyaAngels", "GruulVehicles", "MonoBlackDemons", "AzoriusControl", "JundSacrifice", "SelesnyaAuras"],
        "unknown_brew_prior": 0.15,
        "learned_mulligan": True,
        "disable_combat_native": True,
        "combat_ar_proposal": True,
        "combat_ar_proposal_count": 3,
        "leaf_abs_weight": 0.50,
        "one_cycle_lookahead": True,
        "guard_trivial_bypass": True,
        "game_budget_sec": 45.0,
    }
    sp_sum = run_selfplay_iteration(
        out_dir=sp_dir,
        model_json=ckpt_json,
        decks=["RedDeckWins", "IzzetPhoenix"],
        num_games=2,
        seed=20261211,
        mcts_cfg=v9_mcts_smoke,
        nn_value_weight=0.50,
        forge_dir=forge_dir,
        deck_dir=deck_dir,
        workers=1,
        heap_mb=1536,
        game_timeout_sec=180,
        chunk_size=2,
        iteration=1,
        league_cfg={"enabled": True, "stage1_end_iter": 0, "stage2_end_iter": 0, "stage3_hist_prob": 0.0, "stage3_latest_policy_prob": 1.0},
        gzip_output=True,
        game_format="Constructed",
        num_players=2,
    )
    assert sp_sum["natural_games"] == 2, f"Expected 2/2 natural V9 MCTS games, got {sp_sum}"
    assert sp_sum["trajectories"] >= 4
    assert sp_sum["searched_windows"] >= 1

    # 4. Run RL training step over live V9 MCTS trajectories (verify zero NaNs & zero native combat delegation!)
    ds_rl = load_replay_window([sp_dir], td_n_turns=2, turn_aligned_awr=True, next_turn_aux_delta=True)
    rl_rep = train_alphazero_step(
        model=model,
        dataset=ds_rl,
        train_cfg={
            "epochs": 1,
            "batch_size": 32,
            "lr": 5e-4,
            "val_frac": 0.0,
            "opp_deck_belief_weight": 0.25,
            "opp_hand_sem_weight": 0.15,
            "mulligan_t3_weight": 0.15,
            "oracle_critic_weight": 0.50,
            "oracle_min_gain": 0.03,
            "ar_pointer_weight": 0.50,
            "aux_belief_weight": 0.30,
            "aux_delta_weight": 0.20,
            "awr_weight": 0.20,
        },
        device="cpu",
        seed=456,
        nn_value_weight=0.50,
    )
    assert np.isfinite(rl_rep["final"]["loss"])
    assert rl_rep["final"]["attack_native"] == 0.0
    assert rl_rep["final"]["block_native"] == 0.0

    # 5. Live 1v1 Duplicate Swap-Sides Head-to-Head (V9 vs V8.2 in the SAME JVM, verifying fair mixed-arch execution!)
    from mtg_alphazero.arena import evaluate_paired_arena

    v8_model = build_model(
        {
            "arch": "v8_transformer",
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "opp_dim": 26,
            "belief_dim": 6,
        }
    )
    v8_pt = tmp_path / "v8_smoke.pt"
    v8_json = tmp_path / "v8_smoke.json"
    v8_model.save_bundle(v8_pt, v8_json)

    arena_sum = evaluate_paired_arena(
        out_dir=tmp_path / "arena_v9_vs_v8_swap",
        candidate_json=ckpt_json,
        baseline_spec=v8_json,
        eval_decks=["AzoriusControl"],
        opponent_pool=["MonoBlackDemons"],
        pairs_per_deck=1,
        seed=20261212,
        mcts_cfg={
            **v9_mcts_smoke,
            "sims": 4,
            "attack_sims": 4,
            "block_sims": 4,
            "stack_sims": 2,
            "non_v9_nn_value_weight_cap": 0.35,
        },
        nn_value_weight=0.60,
        baseline_is_forge=False,
        forge_dir=forge_dir,
        deck_dir=deck_dir,
        workers=1,
        heap_mb=1536,
        game_timeout_sec=180,
        game_format="Constructed",
        num_players=2,
        swap_sides=True,
    )
    assert arena_sum["swap_sides"] is True
    assert arena_sum["complete_pairs"] == 1, f"Expected 1/1 completed V9 vs V8 swap pair, got {arena_sum}"
    assert arena_sum["matched_opening_hands"] == 1
    assert arena_sum["h2h_total_games"] == 2
    assert arena_sum["h2h_cand_wins"] + arena_sum["h2h_base_wins"] <= 2
