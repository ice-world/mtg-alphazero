"""Tests for multi-format MTG support (2-4 players, Constructed / Commander / Brawl / etc.)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mtg_alphazero.formats import FORMAT_PRESETS, list_supported_formats, resolve_format_spec
from mtg_alphazero.replay_buffer import load_replay_window
from mtg_alphazero.selfplay import build_fast_value_jobs, build_league_seat_specs, make_selfplay_schedule


def test_format_presets_and_overrides() -> None:
    cmd = resolve_format_spec({})
    assert cmd.forge_game_type == "Commander"
    assert cmd.num_players == 4
    assert cmd.starting_life == 40
    assert cmd.has_commander is True
    assert cmd.uses_commander_damage is True

    std = resolve_format_spec({"game": {"format": "standard"}})
    assert std.forge_game_type == "Constructed"
    assert std.num_players == 2
    assert std.starting_life == 20
    assert std.has_commander is False
    assert std.uses_commander_damage is False

    brawl = resolve_format_spec({"game": {"format": "brawl"}})
    assert brawl.forge_game_type == "Brawl"
    assert brawl.num_players == 2
    assert brawl.starting_life == 25
    assert brawl.has_commander is True
    assert brawl.uses_commander_damage is False

    override = resolve_format_spec({"game": {"format": "commander"}}, format_override="modern", players_override=2)
    assert override.forge_game_type == "Constructed"
    assert override.num_players == 2

    with pytest.raises(ValueError):
        resolve_format_spec({}, players_override=5)

    presets = list_supported_formats()
    names = {p.name for p in presets}
    assert {"commander", "constructed", "standard", "modern", "pauper", "brawl", "oathbreaker"}.issubset(names)
    assert "edh" in FORMAT_PRESETS


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_selfplay_schedule_league_and_fast_jobs_for_2_to_4_players(tmp_path: Path, num_players: int) -> None:
    decks = ["DeckA", "DeckB", "DeckC", "DeckD"]
    jobs = make_selfplay_schedule(decks, num_games=8, seed=1234, num_players=num_players)
    assert len(jobs) == 8
    for j in jobs:
        assert len(j["pod"]) == num_players
        assert j["pod"][j["seat"]] == j["deck"]
        assert 0 <= j["seat"] < num_players

    latest = tmp_path / "latest.json"
    hist = tmp_path / "iter_001.json"
    latest.write_text("{}", encoding="utf-8")
    hist.write_text("{}", encoding="utf-8")

    for it, expected_stage in [(1, 1), (6, 2), (14, 3)]:
        stage, updated = build_league_seat_specs(
            jobs,
            latest_model_json=latest,
            league_cfg={"enabled": True, "stage1_end_iter": 4, "stage2_end_iter": 12},
            iteration=it,
            history_ckpts=[hist],
            seed=42,
            num_players=num_players,
        )
        assert stage == expected_stage
        for u in updated:
            assert all(0 <= s < num_players for s in u["recorded_seats"])
            if stage >= 2:
                assert len(u["seat_specs"]) == num_players

    fast = build_fast_value_jobs(
        decks=decks,
        num_fast_games=6,
        latest_model_json=latest,
        history_ckpts=[hist],
        seed=99,
        num_players=num_players,
    )
    assert len(fast) == 6
    for f in fast:
        assert len(f["pod"]) == num_players
        assert len(f["seat_specs"]) == num_players
        assert f["policy_trainable"] is False
        assert all(0 <= s < num_players for s in f["recorded_seats"])


def test_replay_buffer_relative_winner_seat_for_2p_and_3p(tmp_path: Path) -> None:
    sp = tmp_path / "sp_2p"
    sp.mkdir()
    # 2-player game where seat 0 wins, and we record decisions from BOTH seat 0 and seat 1
    games = [
        {"id": "g0", "seat": 0, "win": 1, "winner_seat": 0, "turns": 6, "pod": ["MonoRedBurn", "AzoriusControl"], "policy_trainable": True},
        {"id": "g1", "seat": 2, "win": 0, "winner_seat": 1, "turns": 8, "pod": ["A", "B", "C"], "policy_trainable": True},
    ]
    (sp / "games_summary.jsonl").write_text("\n".join(json.dumps(g) for g in games) + "\n", encoding="utf-8")

    def _row(gid: str, seat: int, alive: list[float]) -> dict:
        return {
            "game_id": gid,
            "seat": seat,
            "turn": 3,
            "surface": "priority",
            "state": [0.0] * 28,
            "opponents": [[0.0] * 16 for _ in range(3)],
            "seat_alive": alive,
            "actions": [[0.0] * 44, [0.1] * 44],
            "offsets": [0.0, 0.0],
            "chosen": 0,
            "mcts_pi": [0.8, 0.2],
            "searched": True,
        }

    rows = [
        _row("g0", 0, [1.0, 1.0, 0.0, 0.0]),  # winner is seat 0 -> rel 0
        _row("g0", 1, [1.0, 1.0, 0.0, 0.0]),  # winner is seat 0 from seat 1 in 2P -> (0-1)%2 = 1!
        _row("g1", 2, [1.0, 1.0, 1.0, 0.0]),  # winner is seat 1 from seat 2 in 3P -> (1-2)%3 = 2!
    ]
    (sp / "trajectories.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = load_replay_window([sp])
    assert len(ds) == 3
    by_key = {(s.game_key.split(":")[-1], s.seat_key.split(":s")[-1]): s for s in ds.samples}
    assert by_key[("g0", "0")].winner_seat_rel == 0
    assert by_key[("g0", "0")].outcome_z == 1.0
    assert by_key[("g0", "1")].winner_seat_rel == 1
    assert by_key[("g0", "1")].outcome_z == -1.0
    assert by_key[("g1", "2")].winner_seat_rel == 2
    assert by_key[("g1", "2")].outcome_z == -1.0


def test_starter_configs_and_constructed_decks_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    for cfg_name in ("commander_4p.json", "constructed_1v1.json", "smoke_1v1.json"):
        cfg = json.loads((root / "configs" / cfg_name).read_text(encoding="utf-8"))
        fmt = resolve_format_spec(cfg)
        ddir = root / cfg["decks"].get("deck_dir", "decks")
        for split in ("train", "dev", "transfer"):
            for d in cfg["decks"][split]:
                assert (ddir / f"{d}.dck").is_file(), f"Missing deck {d}.dck in {ddir} for {cfg_name}"
        assert 2 <= fmt.num_players <= 4


def test_v8_java_multiformat_player_count_safety() -> None:
    """Guard against hardcoded 4-player loops in V8 Java public-state & BeliefDeterminizer paths."""
    root = Path(__file__).resolve().parents[1]
    edh_feat = (root / "java" / "EdhFeatures.java").read_text(encoding="utf-8")
    bd_src = (root / "java" / "BeliefDeterminizer.java").read_text(encoding="utf-8")
    mcts_src = (root / "java" / "AlphaZeroMcts.java").read_text(encoding="utf-8")
    assert "for (int v = 0; v < reg.size(); v++)" in edh_feat
    assert "reg.size() != 4" not in edh_feat
    assert "regs.size() != 4" not in edh_feat
    assert "regOrig.size() == 4" not in bd_src
    assert "getRegisteredPlayers().size() != 4" not in mcts_src

