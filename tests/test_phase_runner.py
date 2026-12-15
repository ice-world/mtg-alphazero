"""Unit tests for V10 phase.rs environment setup, subprocess runner, CLI parsing, and deck-split isolation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from mtg_alphazero import cli, phase_env, phase_runner


SAMPLE_PIONEER_CFG: dict[str, Any] = {
    "seed": 20261211,
    "iterations": 3,
    "game": {
        "format": "pioneer",
        "num_players": 2,
        "deck_dir": "decks/pioneer",
    },
    "decks": {
        "train": ["RedDeckWins", "IzzetPhoenix", "RakdosDemons", "DimirControl"],
        "dev": ["SelesnyaAngels", "GruulVehicles"],
        "transfer": ["MonoBlackDemons", "AzoriusControl"],
    },
    "pretrain": {
        "corpus_games": 1600,
        "difficulty": "very_hard",
        "epochs": 4,
    },
    "mcts": {
        "sims": 128,
        "nn_value_weight": 0.85,
    },
    "eval_mcts": {
        "sims": 128,
        "nn_value_weight": 0.85,
    },
    "selfplay": {
        "searchless_games_per_iter": 256,
        "mcts_games_per_iter": 64,
        "temp_min": 0.15,
        "temp_max": 1.0,
        "phase_ai_prob": 0.15,
    },
    "arena": {
        "pairs_per_deck": 10,
        "eval_every_iters": 2,
        "swap_sides": True,
    },
}


def test_patch_phase_workspace_for_stable_idempotent(tmp_path: Path) -> None:
    real_cargo = phase_env.default_phase_dir() / "Cargo.toml"
    if real_cargo.is_file():
        orig = real_cargo.read_text(encoding="utf-8")
    else:
        orig = (
            'cargo-features = ["codegen-backend"]\n\n'
            "[workspace]\n"
            'resolver = "2"\n'
            'members = ["crates/*"]\n\n'
            "[profile.wasm-dev]\n"
            'inherits = "dev"\n'
            "opt-level = 2\n"
            'codegen-backend = "llvm"\n\n'
            "[profile.tool]\n"
            'inherits = "dev"\n'
            "opt-level = 1\n"
            'codegen-backend = "llvm"\n'
        )

    ws = tmp_path / "phase_inline"
    ws.mkdir()
    cargo_p = ws / "Cargo.toml"
    cargo_p.write_text(orig, encoding="utf-8")

    phase_env.patch_phase_workspace_for_stable(ws, crate_rel_path="../../rust/phase_az")
    once = cargo_p.read_text(encoding="utf-8")

    assert 'cargo-features = ["codegen-backend"]' not in once
    assert "codegen-backend" not in once
    assert '"../../rust/phase_az"' in once
    assert once.count('"../../rust/phase_az"') == 1

    # Second call must be strictly byte-for-byte idempotent
    phase_env.patch_phase_workspace_for_stable(ws, crate_rel_path="../../rust/phase_az")
    twice = cargo_p.read_text(encoding="utf-8")
    assert twice == once

    # Also verify multi-line `members = [...]` formatting + idempotency
    ws_ml = tmp_path / "phase_multiline"
    ws_ml.mkdir()
    ml_cargo = ws_ml / "Cargo.toml"
    ml_cargo.write_text(
        'cargo-features = ["codegen-backend"]\n\n'
        "[workspace]\n"
        "members = [\n"
        '  "crates/*",\n'
        "]\n\n"
        "[profile.tool]\n"
        'codegen-backend = "llvm"\n',
        encoding="utf-8",
    )
    phase_env.patch_phase_workspace_for_stable(ws_ml, crate_rel_path="../../rust/phase_az")
    ml_once = ml_cargo.read_text(encoding="utf-8")
    assert "codegen-backend" not in ml_once
    assert '"../../rust/phase_az"' in ml_once
    assert ml_once.count('"../../rust/phase_az"') == 1

    phase_env.patch_phase_workspace_for_stable(ws_ml, crate_rel_path="../../rust/phase_az")
    assert ml_cargo.read_text(encoding="utf-8") == ml_once


def test_find_ort_dylib(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ORT_DYLIB_PATH", raising=False)
    found = phase_env.find_ort_dylib()
    assert found is not None, "Expected installed libonnxruntime.so to be discovered"
    assert found.is_file()
    assert "libonnxruntime" in found.name or found.name.lower() == "onnxruntime.dll"
    assert "providers" not in found.name

    fake_ort = tmp_path / "libonnxruntime.so"
    fake_ort.write_bytes(b"ELF")
    monkeypatch.setenv("ORT_DYLIB_PATH", str(fake_ort))
    assert phase_env.find_ort_dylib() == fake_ort.resolve()


def test_phase_modules_zero_torch_and_numpy() -> None:
    import sys
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None; "
        "import mtg_alphazero.cli, mtg_alphazero.phase_env, mtg_alphazero.phase_runner, mtg_alphazero.web_studio; "
        "ort = mtg_alphazero.phase_env.find_ort_dylib(); "
        "assert ort is not None and ort.is_file(); "
        "print('ZERO_TORCH_PHASE_OK', ort.name)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Zero-torch phase import failed:\n{res.stderr}"
    assert "ZERO_TORCH_PHASE_OK" in res.stdout


def test_phase_cli_parsing_all_subcommands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "pioneer_v10.json"
    cfg_path.write_text(json.dumps(SAMPLE_PIONEER_CFG), encoding="utf-8")
    calls: dict[str, dict[str, Any]] = {}

    def _fake_setup(**kw: Any) -> Path:
        calls["phase-setup"] = kw
        return tmp_path / "phase-az"

    def _fake_bench(**kw: Any) -> dict[str, Any]:
        calls["phase-bench"] = kw
        return {"games": kw["games"], "elapsed_sec": 1.0, "games_per_sec": 50.0, "stdout": ""}

    def _fake_teacher(**kw: Any) -> dict[str, Any]:
        calls["phase-teacher"] = kw
        return {"total_games": kw["num_games"], "natural_games": kw["num_games"]}

    def _fake_selfplay(**kw: Any) -> dict[str, Any]:
        calls["phase-selfplay"] = kw
        return {"total_games": kw["searchless_games"] + kw["mcts_games"], "natural_games": 10}

    def _fake_eval(**kw: Any) -> dict[str, Any]:
        calls["phase-eval"] = kw
        return {"h2h_cand_win_rate": 0.65, "natural_games": 20, "total_games": 20}

    def _fake_loop(**kw: Any) -> dict[str, Any]:
        calls["phase-loop"] = kw
        return {"stage": "completed"}

    monkeypatch.setattr(phase_env, "setup_phase", _fake_setup)
    monkeypatch.setattr(phase_runner, "run_phase_bench", _fake_bench)
    monkeypatch.setattr(phase_runner, "run_phase_teacher", _fake_teacher)
    monkeypatch.setattr(phase_runner, "run_phase_selfplay", _fake_selfplay)
    monkeypatch.setattr(phase_runner, "run_phase_eval", _fake_eval)
    monkeypatch.setattr(phase_runner, "run_phase_v10_loop", _fake_loop)

    cli.main(["phase-setup", "--phase-dir", str(tmp_path / "p"), "--skip-build", "--force-card-data"])
    assert calls["phase-setup"]["skip_build"] is True
    assert calls["phase-setup"]["force_card_data"] is True

    cli.main(["phase-bench", "--config", str(cfg_path), "--games", "40", "--workers", "4"])
    assert calls["phase-bench"]["games"] == 40
    assert calls["phase-bench"]["workers"] == "4"

    cli.main(
        [
            "phase-teacher",
            "--config",
            str(cfg_path),
            "--out-dir",
            str(tmp_path / "teacher"),
            "--num-games",
            "200",
            "--difficulty",
            "very_hard",
            "--resume",
        ]
    )
    assert calls["phase-teacher"]["num_games"] == 200
    assert calls["phase-teacher"]["decks"] == SAMPLE_PIONEER_CFG["decks"]["train"]
    assert calls["phase-teacher"]["resume"] is True

    cli.main(
        [
            "phase-selfplay",
            "--config",
            str(cfg_path),
            "--model",
            str(tmp_path / "latest.json"),
            "--out-dir",
            str(tmp_path / "sp"),
            "--searchless-games",
            "128",
            "--mcts-games",
            "32",
            "--mcts-sims",
            "128",
            "--opp-models",
            f"{tmp_path / 'iter_000.json'},{tmp_path / 'iter_001.json'}",
            "--phase-ai-prob",
            "0.2",
            "--nn-value-weight",
            "0.85",
        ]
    )
    assert calls["phase-selfplay"]["searchless_games"] == 128
    assert calls["phase-selfplay"]["mcts_games"] == 32
    assert len(calls["phase-selfplay"]["opp_models"]) == 2
    assert calls["phase-selfplay"]["phase_ai_prob"] == pytest.approx(0.2)

    cli.main(
        [
            "phase-eval",
            "--config",
            str(cfg_path),
            "--candidate",
            str(tmp_path / "cand.json"),
            "--baseline",
            "phase_ai",
            "--deck-split",
            "dev",
            "--out-dir",
            str(tmp_path / "ev"),
            "--pairs-per-deck",
            "10",
            "--mcts-sims",
            "128",
        ]
    )
    assert calls["phase-eval"]["eval_decks"] == SAMPLE_PIONEER_CFG["decks"]["dev"]
    assert calls["phase-eval"]["opp_decks"] == SAMPLE_PIONEER_CFG["decks"]["train"]
    assert calls["phase-eval"]["swap_sides"] is True
    assert calls["phase-eval"]["eval_split"] == "dev"

    cli.main(
        [
            "phase-loop",
            "--config",
            str(cfg_path),
            "--run-dir",
            str(tmp_path / "run_v10"),
            "--iterations",
            "5",
            "--budget-cu",
            "12.0",
            "--eval-transfer",
            "--resume",
        ]
    )
    assert calls["phase-loop"]["iterations"] == 5
    assert calls["phase-loop"]["budget_cu"] == pytest.approx(12.0)
    assert calls["phase-loop"]["eval_transfer_at_end"] is True
    assert calls["phase-loop"]["resume"] is True


def test_phase_selfplay_and_eval_cmd_construction_and_split_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_card_data = tmp_path / "card-data.json"
    fake_card_data.write_text("{}", encoding="utf-8")
    fake_decks_dir = tmp_path / "decks"
    fake_decks_dir.mkdir()
    fake_model = tmp_path / "latest.json"
    fake_model.write_text("{}", encoding="utf-8")
    fake_opp = tmp_path / "iter_000.json"
    fake_opp.write_text("{}", encoding="utf-8")
    fake_oracle = tmp_path / "oracle_text_dense32_int8.bin"
    fake_oracle.write_bytes(b"ORAC")
    fake_ort = tmp_path / "libonnxruntime.so"
    fake_ort.write_bytes(b"ELF")

    recorded_cmds: list[list[str]] = []

    def _mock_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        recorded_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='{"natural_games": 10, "total_games": 10}\n', stderr="")

    monkeypatch.setattr(phase_runner.subprocess, "run", _mock_run)

    # 1. Valid selfplay command construction
    sp_out = tmp_path / "sp_out"
    phase_runner.run_phase_selfplay(
        decks=SAMPLE_PIONEER_CFG["decks"]["train"],
        model_path=fake_model,
        out_dir=sp_out,
        searchless_games=256,
        mcts_games=64,
        mcts_sims=128,
        temp_min=0.15,
        temp_max=1.0,
        seed=42,
        workers=8,
        opp_models=[fake_opp],
        phase_ai_prob=0.15,
        nn_value_weight=0.85,
        phase_az_bin=fake_bin,
        card_data=fake_card_data,
        decks_dir=fake_decks_dir,
        oracle_table=fake_oracle,
        ort_dylib=fake_ort,
        cfg=SAMPLE_PIONEER_CFG,
    )
    sp_cmd = recorded_cmds[-1]
    assert sp_cmd[0] == str(fake_bin.resolve())
    assert sp_cmd[1] == "selfplay"
    assert "--searchless-games" in sp_cmd and sp_cmd[sp_cmd.index("--searchless-games") + 1] == "256"
    assert "--mcts-games" in sp_cmd and sp_cmd[sp_cmd.index("--mcts-games") + 1] == "64"
    assert "--mcts-sims" in sp_cmd and sp_cmd[sp_cmd.index("--mcts-sims") + 1] == "128"
    assert "--opp-models" in sp_cmd and sp_cmd[sp_cmd.index("--opp-models") + 1] == str(fake_opp.resolve())
    assert "--phase-ai-prob" in sp_cmd and sp_cmd[sp_cmd.index("--phase-ai-prob") + 1] == "0.15"
    assert "--nn-value-weight" in sp_cmd and sp_cmd[sp_cmd.index("--nn-value-weight") + 1] == "0.85"
    assert "--oracle-table" in sp_cmd and sp_cmd[sp_cmd.index("--oracle-table") + 1] == str(fake_oracle.resolve())
    assert "--ort-dylib" in sp_cmd and sp_cmd[sp_cmd.index("--ort-dylib") + 1] == str(fake_ort.resolve())

    # 2. Valid dev eval command construction
    ev_out = tmp_path / "ev_out"
    phase_runner.run_phase_eval(
        eval_decks=SAMPLE_PIONEER_CFG["decks"]["dev"],
        opp_decks=SAMPLE_PIONEER_CFG["decks"]["train"],
        candidate=fake_model,
        baseline="phase_ai",
        out_dir=ev_out,
        pairs_per_deck=10,
        mcts_sims=128,
        swap_sides=True,
        seed=99,
        workers=8,
        nn_value_weight=0.85,
        phase_az_bin=fake_bin,
        card_data=fake_card_data,
        decks_dir=fake_decks_dir,
        oracle_table=fake_oracle,
        ort_dylib=fake_ort,
        cfg=SAMPLE_PIONEER_CFG,
        eval_split="dev",
    )
    ev_cmd = recorded_cmds[-1]
    assert ev_cmd[1] == "eval"
    assert "--swap-sides" in ev_cmd
    assert ev_cmd[ev_cmd.index("--eval-decks") + 1] == "SelesnyaAngels,GruulVehicles"
    assert ev_cmd[ev_cmd.index("--opp-decks") + 1] == "RedDeckWins,IzzetPhoenix,RakdosDemons,DimirControl"
    assert ev_cmd[ev_cmd.index("--baseline") + 1] == "phase_ai"
    assert ev_cmd[ev_cmd.index("--ort-dylib") + 1] == str(fake_ort.resolve())

    # 3. Strict deck split isolation enforcement: dev/transfer MUST NEVER leak into train selfplay or teacher
    with pytest.raises(ValueError, match="Deck split isolation violation"):
        phase_runner.run_phase_selfplay(
            decks=["RedDeckWins", "SelesnyaAngels"],
            model_path=fake_model,
            out_dir=tmp_path / "bad_sp_dev",
            phase_az_bin=fake_bin,
            card_data=fake_card_data,
            decks_dir=fake_decks_dir,
            cfg=SAMPLE_PIONEER_CFG,
        )

    with pytest.raises(ValueError, match="Deck split isolation violation"):
        phase_runner.run_phase_teacher(
            decks=["RedDeckWins", "AzoriusControl"],
            out_dir=tmp_path / "bad_teacher_transfer",
            phase_az_bin=fake_bin,
            card_data=fake_card_data,
            decks_dir=fake_decks_dir,
            cfg=SAMPLE_PIONEER_CFG,
        )

    # 4. Eval isolation: dev + transfer mixed OR held-out deck leaked into opp_decks MUST FAIL
    with pytest.raises(ValueError, match="Deck split isolation violation"):
        phase_runner.run_phase_eval(
            eval_decks=["SelesnyaAngels", "AzoriusControl"],
            opp_decks=SAMPLE_PIONEER_CFG["decks"]["train"],
            candidate=fake_model,
            out_dir=tmp_path / "bad_ev_mix",
            phase_az_bin=fake_bin,
            card_data=fake_card_data,
            decks_dir=fake_decks_dir,
            cfg=SAMPLE_PIONEER_CFG,
            eval_split="dev",
        )

    with pytest.raises(ValueError, match="Deck split isolation violation"):
        phase_runner.run_phase_eval(
            eval_decks=SAMPLE_PIONEER_CFG["decks"]["dev"],
            opp_decks=["RedDeckWins", "MonoBlackDemons"],
            candidate=fake_model,
            out_dir=tmp_path / "bad_ev_opp",
            phase_az_bin=fake_bin,
            card_data=fake_card_data,
            decks_dir=fake_decks_dir,
            cfg=SAMPLE_PIONEER_CFG,
            eval_split="dev",
        )


def test_summarize_phase_games_eval_and_anti_collapse(tmp_path: Path) -> None:
    gs = tmp_path / "games_summary.jsonl"
    gs.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "game_id": "g0",
                        "natural": True,
                        "winner_seat": 0,
                        "status": "natural",
                        "turns": 8,
                        "decisions": 40,
                        "searched_decisions": 12,
                        "decks": ["RedDeckWins", "DimirControl"],
                        "seat_policies": ["latest", "iter_000.json"],
                    }
                ),
                json.dumps(
                    {
                        "game_id": "g1",
                        "natural": False,
                        "winner_seat": -1,
                        "status": "turn_limit",
                        "turns": 50,
                        "decisions": 120,
                        "searched_decisions": 20,
                        "decks": ["IzzetPhoenix", "RakdosDemons"],
                        "seat_policies": ["latest", "phase_ai"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stats = phase_runner.summarize_phase_games(gs)
    assert stats["total_games"] == 2
    assert stats["natural_games"] == 1
    assert stats["non_natural_games"] == 1
    assert stats["natural_rate"] == pytest.approx(0.5)
    assert stats["status_counts"] == {"natural": 1, "turn_limit": 1}

    ckpt_stats: dict[str, dict[str, int]] = {}
    deck_stats: dict[str, dict[str, int]] = {}
    phase_runner.update_phase_pfsp_stats(gs, ckpt_stats, deck_stats)
    assert ckpt_stats["iter_000"] == {"wins": 1, "games": 1}
    assert deck_stats["RedDeckWins"] == {"wins": 1, "games": 1}

    # Verify native phase-az colon-prefixed seat_policies (`searchless:`, `mcts(128):`, `pfsp:`, `phase_ai:`)
    gs_colon = tmp_path / "games_summary_colon.jsonl"
    gs_colon.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "game_id": "c0",
                        "natural": True,
                        "winner_seat": 1,
                        "status": "natural",
                        "turns": 7,
                        "decisions": 30,
                        "searched_decisions": 0,
                        "decks": ["DimirControl", "RedDeckWins"],
                        "seat_policies": ["pfsp:iter_001", "searchless:latest"],
                    }
                ),
                json.dumps(
                    {
                        "game_id": "c1",
                        "natural": True,
                        "winner_seat": 0,
                        "status": "natural",
                        "turns": 9,
                        "decisions": 45,
                        "searched_decisions": 20,
                        "decks": ["IzzetPhoenix", "RakdosDemons"],
                        "seat_policies": ["mcts(128):latest", "phase_ai:Medium"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ckpt_stats2: dict[str, dict[str, int]] = {}
    deck_stats2: dict[str, dict[str, int]] = {}
    phase_runner.update_phase_pfsp_stats(gs_colon, ckpt_stats2, deck_stats2)
    assert ckpt_stats2["iter_001"] == {"wins": 1, "games": 1}
    assert ckpt_stats2["phase_ai:Medium"] == {"wins": 1, "games": 1}
    assert deck_stats2["RedDeckWins"] == {"wins": 1, "games": 1}
    assert deck_stats2["IzzetPhoenix"] == {"wins": 1, "games": 1}

    tel = phase_runner.extract_anti_collapse_telemetry(
        {
            "pass_prob": 0.82,
            "entropy_all": 0.10,
            "ref_kl": 0.04,
            "searchless_pg_loss": -0.02,
            "mcts_top1_acc": 0.25,
            "val_seat_win_acc": 0.62,
        },
        stats,
    )
    warns = phase_runner.check_anti_collapse_warnings(tel)
    assert len(warns) == 4


def test_phase_play_cli_parsing_and_setup_with_serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg_path = tmp_path / "pioneer_v10.json"
    cfg_path.write_text(json.dumps(SAMPLE_PIONEER_CFG), encoding="utf-8")
    calls: dict[str, dict[str, Any]] = {}

    def _fake_setup(**kw: Any) -> Path:
        calls["phase-setup"] = kw
        return tmp_path / "phase-az"

    def _fake_play(**kw: Any) -> dict[str, Any]:
        calls["phase-play"] = kw
        return {"returncode": 0}

    monkeypatch.setattr(phase_env, "setup_phase", _fake_setup)
    monkeypatch.setattr(phase_runner, "run_phase_play", _fake_play)

    cli.main(["phase-setup", "--phase-dir", str(tmp_path / "p"), "--with-serve", "--build-ui", "--skip-build"])
    assert calls["phase-setup"]["with_serve"] is True
    assert calls["phase-setup"]["build_ui"] is True
    assert calls["phase-setup"]["skip_build"] is True

    cli.main(
        [
            "phase-play",
            "--config",
            str(cfg_path),
            "--mode",
            "ai-vs-ai",
            "--deck-a",
            "RedDeckWins",
            "--deck-b",
            "IzzetPhoenix",
            "--model-a",
            str(tmp_path / "latest.json"),
            "--model-b",
            str(tmp_path / "champion.json"),
            "--sync-release",
            "v0.4.0",
            "--mcts-sims",
            "160",
            "--mcts-depth",
            "14",
            "--step-delay-ms",
            "450",
            "--open-hands",
            "--host",
            "127.0.0.1",
            "--port",
            "9400",
            "--client-dist",
            str(tmp_path / "dist"),
            "--auto-build-ui",
            "--no-browser",
            "--seed",
            "777",
        ]
    )
    pkw = calls["phase-play"]
    assert pkw["mode"] == "ai-vs-ai"
    assert pkw["deck_a"] == "RedDeckWins"
    assert pkw["deck_b"] == "IzzetPhoenix"
    assert pkw["model_a"] == str(tmp_path / "latest.json")
    assert pkw["model_b"] == str(tmp_path / "champion.json")
    assert pkw["sync_release"] == "v0.4.0"
    assert pkw["mcts_sims"] == 160
    assert pkw["mcts_depth"] == 14
    assert pkw["step_delay_ms"] == 450
    assert pkw["open_hands"] is True
    assert pkw["host"] == "127.0.0.1"
    assert pkw["port"] == 9400
    assert pkw["client_dist"] == tmp_path / "dist"
    assert pkw["auto_build_ui"] is True
    assert pkw["no_browser"] is True
    assert pkw["seed"] == 777

    # Default --open-hands omitted passes None so run_phase_play defaults True for ai-vs-ai and False for human-vs-ai
    cli.main(["phase-play", "--config", str(cfg_path), "--mode", "human-vs-ai", "--no-browser"])
    assert calls["phase-play"]["mode"] == "human-vs-ai"
    assert calls["phase-play"]["open_hands"] is None
    assert calls["phase-play"]["mcts_sims"] == 128
    assert calls["phase-play"]["step_delay_ms"] == 700
    assert calls["phase-play"]["port"] == 9374


def test_build_phase_serve_cmd_and_run_phase_play(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")
    fake_decks = tmp_path / "decks"
    fake_decks.mkdir()
    fake_dist = tmp_path / "phase" / "client" / "dist"
    fake_dist.mkdir(parents=True)
    (fake_dist / "index.html").write_text("<html></html>", encoding="utf-8")

    # Stage an ONNX bundle inside fake models_dir to verify auto-discovery
    models_root = tmp_path / "phase_models" / "v0.4.0"
    models_root.mkdir(parents=True)
    (models_root / "latest_encoder.onnx").write_bytes(b"ENC")
    (models_root / "latest_pointer.onnx").write_bytes(b"PTR")
    latest_manifest = models_root / "latest.json"
    latest_manifest.write_text(
        json.dumps(
            {
                "format": "alphazero_v5_onnx",
                "encoder_onnx": "latest_encoder.onnx",
                "pointer_onnx": "latest_pointer.onnx",
                "metadata": {"iteration": 3},
            }
        ),
        encoding="utf-8",
    )

    cmd = phase_runner.build_phase_serve_cmd(
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        host="127.0.0.1",
        port=9374,
        shell_html=phase_runner.PHASE_AZ_SHELL_HTML,
        client_dist=fake_dist,
        models_dir=tmp_path / "phase_models",
        mode="ai-vs-ai",
        deck_a="RedDeckWins",
        deck_b="IzzetPhoenix",
        model_a=latest_manifest,
        model_b=latest_manifest,
        mcts_sims=128,
        mcts_depth=12,
        step_delay_ms=700,
        open_hands=True,
        seed=42,
    )
    assert cmd[:2] == [str(fake_bin), "serve"]
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "9374"
    assert cmd[cmd.index("--mode") + 1] == "ai-vs-ai"
    assert cmd[cmd.index("--mcts-sims") + 1] == "128"
    assert cmd[cmd.index("--mcts-depth") + 1] == "12"
    assert cmd[cmd.index("--step-delay-ms") + 1] == "700"
    assert "--open-hands" in cmd
    assert cmd[cmd.index("--shell-html") + 1] == str(phase_runner.PHASE_AZ_SHELL_HTML)
    assert cmd[cmd.index("--client-dist") + 1] == str(fake_dist)
    assert cmd[cmd.index("--deck-a") + 1] == "RedDeckWins"
    assert cmd[cmd.index("--deck-b") + 1] == "IzzetPhoenix"
    assert cmd[cmd.index("--model-a") + 1] == str(latest_manifest)
    assert cmd[cmd.index("--model-b") + 1] == str(latest_manifest)
    assert cmd[cmd.index("--seed") + 1] == "42"

    with pytest.raises(ValueError, match="Unsupported phase-play mode"):
        phase_runner.build_phase_serve_cmd(
            phase_az_bin=fake_bin,
            card_data=fake_cd,
            decks_dir=fake_decks,
            mode="invalid-mode",
        )

    recorded: list[list[str]] = []

    def _mock_run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        recorded.append(list(argv))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(phase_runner.subprocess, "run", _mock_run)

    # AI-vs-AI: defaults open_hands=True and auto-discovers latest.json for both seats
    res = phase_runner.run_phase_play(
        mode="ai-vs-ai",
        models_dir=tmp_path / "phase_models",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        client_dist=fake_dist,
        oracle_table="none",
        ort_dylib="none",
        no_browser=True,
    )
    out_txt = capsys.readouterr().out
    assert "http://127.0.0.1:9374/az" in out_txt
    assert "http://127.0.0.1:9374/" in out_txt
    assert res["open_hands"] is True
    assert res["model_a"] == str(latest_manifest.resolve())
    assert res["model_b"] == str(latest_manifest.resolve())
    assert "--open-hands" in recorded[-1]
    assert "--client-dist" in recorded[-1]

    # Human-vs-AI: defaults open_hands=False and auto-discovers latest.json for seat1
    res_h = phase_runner.run_phase_play(
        mode="human-vs-ai",
        models_dir=tmp_path / "phase_models",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        client_dist=fake_dist,
        oracle_table="none",
        ort_dylib="none",
        no_browser=True,
    )
    assert res_h["open_hands"] is False
    assert res_h["model_a"] is None
    assert res_h["model_b"] == str(latest_manifest.resolve())
    assert "--open-hands" not in recorded[-1]


def test_sync_phase_release_weights_public_no_token_and_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import io

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    manifest_latest = json.dumps(
        {
            "format": "alphazero_v5_onnx",
            "encoder_onnx": "latest_encoder.onnx",
            "pointer_onnx": "latest_pointer.onnx",
            "metadata": {"iteration": 3},
        }
    ).encode("utf-8")
    manifest_champ = json.dumps(
        {
            "format": "alphazero_v5_onnx",
            "encoder_onnx": "champion_encoder.onnx",
            "pointer_onnx": "champion_pointer.onnx",
            "metadata": {"iteration": 2},
        }
    ).encode("utf-8")
    payloads: dict[str, bytes] = {
        "latest.json": manifest_latest,
        "latest_encoder.onnx": b"ONNX_ENC_LATEST",
        "latest_pointer.onnx": b"ONNX_PTR_LATEST",
        "champion.json": manifest_champ,
        "champion_encoder.onnx": b"ONNX_ENC_CHAMP",
        "champion_pointer.onnx": b"ONNX_PTR_CHAMP",
    }
    dl_calls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        assert "/repos/ice-world/mtg-alphazero/releases/tags/v0.4.0" in url
        assert "Authorization" not in getattr(req, "headers", {})
        rel = {
            "tag_name": "v0.4.0",
            "assets": [
                {
                    "id": 100 + idx,
                    "name": name,
                    "updated_at": "2026-12-11T16:19:33Z",
                    "size": len(data),
                    "browser_download_url": f"https://github.com/ice-world/mtg-alphazero/releases/download/v0.4.0/{name}",
                }
                for idx, (name, data) in enumerate(payloads.items())
            ],
        }
        return _FakeResp(json.dumps(rel).encode("utf-8"))

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 120.0) -> _FakeResp:
            url = req.full_url if hasattr(req, "full_url") else str(req)
            fname = url.rsplit("/", 1)[-1]
            dl_calls.append(fname)
            return _FakeResp(payloads[fname])

    monkeypatch.setattr(phase_runner.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(phase_runner.urllib.request, "build_opener", lambda *a, **kw: _FakeOpener())

    out_dir = tmp_path / "phase_models" / "v0.4.0"
    res1 = phase_runner.sync_phase_release_weights("ice-world/mtg-alphazero", "v0.4.0", out_dir)
    assert res1["ok"] is True
    assert Path(res1["latest_model"]).is_file()
    assert Path(res1["champion_model"]).is_file()
    assert set(dl_calls) == set(payloads.keys())
    assert len(res1["downloaded"]) == 6
    assert res1["skipped"] == []

    # Second call skips all 6 unchanged files with zero downloads
    dl_calls.clear()
    res2 = phase_runner.sync_phase_release_weights("ice-world/mtg-alphazero", "v0.4.0", out_dir)
    assert dl_calls == []
    assert len(res2["skipped"]) == 6
    assert res2["downloaded"] == []


def test_phase_env_serve_and_client_build_helpers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pdir = tmp_path / "phase"
    assert phase_env.default_phase_client_dist(pdir) == pdir / "client" / "dist"

    # 1. setup_phase(..., with_serve=True) adds `--features serve` to cargo build
    pdir.mkdir(parents=True)
    (pdir / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
    cd = phase_env.default_card_data_path(pdir)
    cd.parent.mkdir(parents=True, exist_ok=True)
    cd.write_bytes(b"x" * 1_100_000)

    cargo_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        cargo_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(phase_env, "_find_cargo", lambda: "/usr/bin/cargo")
    monkeypatch.setattr(phase_env.subprocess, "run", _fake_subproc_run)
    orig_resolve = phase_env.resolve_phase_az_bin
    monkeypatch.setattr(phase_env, "resolve_phase_az_bin", lambda *a, **kw: tmp_path / "phase-az")
    phase_env.setup_phase(pdir, with_serve=True)
    assert any("--features" in c and "serve" in c and "--release" in c for c in cargo_cmds)
    monkeypatch.setattr(phase_env, "resolve_phase_az_bin", orig_resolve)

    # 2. resolve_phase_az_bin(require_serve=True) rejects non-serve binary with actionable message
    fake_bin = tmp_path / "fake-phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("PHASE_AZ_BIN", str(fake_bin))
    monkeypatch.setattr(phase_env, "_binary_supports_serve", lambda p: False)
    with pytest.raises(RuntimeError, match="phase-setup --with-serve"):
        phase_env.resolve_phase_az_bin(pdir, require_serve=True)

    monkeypatch.setattr(phase_env, "_binary_supports_serve", lambda p: True)
    assert phase_env.resolve_phase_az_bin(pdir, require_serve=True) == fake_bin.resolve()

    # 3. _ensure_wasm_js_stubs generates ESM stubs from .d.ts without clobbering real files
    client_dir = pdir / "client"
    wasm_dir = client_dir / "src" / "wasm"
    wasm_dir.mkdir(parents=True, exist_ok=True)
    (wasm_dir / "engine_wasm.d.ts").write_text(
        "export function ping(): string;\nexport class StateCodecHandle {}\nexport default function init(): Promise<void>;\n",
        encoding="utf-8",
    )
    (wasm_dir / "draft_wasm.d.ts").write_text(
        "export function auto_pick(): any;\nexport default function init(): Promise<void>;\n",
        encoding="utf-8",
    )
    phase_env._ensure_wasm_js_stubs(client_dir)
    eng_js = (wasm_dir / "engine_wasm.js").read_text(encoding="utf-8")
    assert "export function ping()" in eng_js
    assert "export class StateCodecHandle" in eng_js
    assert "export default async function init()" in eng_js

    # Real non-stub JS file is preserved untouched
    (wasm_dir / "engine_wasm.js").write_text("// real wasm-bindgen output\nexport function ping() { return 'ok'; }\n", encoding="utf-8")
    phase_env._ensure_wasm_js_stubs(client_dir)
    assert "// real wasm-bindgen output" in (wasm_dir / "engine_wasm.js").read_text(encoding="utf-8")

    # 4. build_phase_client fast-path skips build when client/dist/index.html already exists
    dist_dir = client_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    assert phase_env.build_phase_client(pdir, force=False) == dist_dir.resolve()


def test_phase_az_shell_html_contract_and_js_syntax() -> None:
    import re

    shell_path = phase_runner.PHASE_AZ_SHELL_HTML
    assert shell_path.is_file(), f"Missing companion shell HTML: {shell_path}"
    html = shell_path.read_text(encoding="utf-8")

    # Zero external CDN dependencies
    assert "http://" not in html and "https://" not in html

    # Key layout, controls, API endpoints, and Brain X-Ray telemetry elements
    required_tokens = [
        'id="phaseFrame"',
        'id="toggleSidebarBtn"',
        'data-mode="human-vs-ai"',
        'data-mode="ai-vs-ai"',
        'id="seat0Deck"',
        'id="seat1Deck"',
        'id="seat0Kind"',
        'id="seat1Kind"',
        'id="seat0Model"',
        'id="seat1Model"',
        "v10_mcts",
        "v10_searchless",
        "phase_ai:very_hard",
        "phase_ai:hard",
        "phase_ai:medium",
        "phase_ai:easy",
        'id="mctsSims"',
        'id="mctsDepth"',
        'id="stepDelay"',
        'id="openHands"',
        'id="startMatchBtn"',
        'id="swapRematchBtn"',
        'id="pauseResumeBtn"',
        'id="stepBtn"',
        'id="winSparkline"',
        'id="topActionsBody"',
        'id="recentMovesList"',
        "/az/api/info",
        "/az/api/match",
        "/az/api/control",
        "/az/api/telemetry",
        "/az/api/events",
        "swap_rematch",
    ]
    for tok in required_tokens:
        assert tok in html, f"Expected token {tok!r} in phase_az_shell.html"

    # Verify inline JS parses cleanly with Node.js
    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert len(scripts) == 1
    res = subprocess.run(["node", "--check", "-"], input=scripts[0], text=True, capture_output=True, check=False)
    assert res.returncode == 0, f"node --check failed on phase_az_shell.html:\n{res.stderr}"


def test_v10_1_config_loads_and_deck_split_isolation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg_v10 = json.loads((repo_root / "configs" / "pioneer_v10_phase.json").read_text(encoding="utf-8"))
    cfg = json.loads((repo_root / "configs" / "pioneer_v10_1_phase.json").read_text(encoding="utf-8"))

    # Exact deck split parity + strict 0 overlap across train/dev/transfer
    assert cfg["decks"] == cfg_v10["decks"]
    train = set(cfg["decks"]["train"])
    dev = set(cfg["decks"]["dev"])
    transfer = set(cfg["decks"]["transfer"])
    assert len(train) == 10 and len(dev) == 2 and len(transfer) == 4
    assert not (train & dev)
    assert not (train & transfer)
    assert not (dev & transfer)
    phase_runner.validate_deck_split_isolation(cfg, train_decks=cfg["decks"]["train"])
    phase_runner.validate_deck_split_isolation(
        cfg, eval_decks=cfg["decks"]["dev"], opp_decks=cfg["decks"]["train"], eval_split="dev"
    )
    phase_runner.validate_deck_split_isolation(
        cfg, eval_decks=cfg["decks"]["transfer"], opp_decks=cfg["decks"]["train"], eval_split="transfer"
    )

    # Exact V9/V10 Transformer model dims preserved
    m = cfg["model"]
    assert m["arch"] == "v9_transformer"
    assert (m["global_dim"], m["opp_dim"], m["entity_dim"], m["deck_dim"], m["action_dim"]) == (52, 30, 82, 56, 62)

    # Key V10.1 Unshackled Searchless-Dominant Hybrid RL parameters
    assert cfg["pretrain"]["corpus_games"] == 1200
    assert cfg["pretrain"]["epochs"] == 8
    assert cfg["pretrain"]["eval_dev_pairs"] == 10
    assert cfg["pretrain"]["game_timeout_sec"] == 300
    assert cfg["selfplay"]["searchless_games_per_iter"] == 960
    assert cfg["selfplay"]["mcts_games_per_iter"] == 64
    assert cfg["selfplay"]["temp_min"] == pytest.approx(0.20)
    assert cfg["selfplay"]["temp_max"] == pytest.approx(1.05)
    assert cfg["selfplay"]["phase_ai_prob"] == pytest.approx(0.15)
    assert cfg["selfplay"]["game_timeout_sec"] == 300
    assert cfg["mcts"]["sims"] == 128
    assert cfg["mcts"]["gumbel_c_visit"] == pytest.approx(24.0)
    assert cfg["mcts"]["gumbel_c_scale"] == pytest.approx(0.25)
    assert cfg["mcts"]["nn_value_weight_start"] == pytest.approx(0.85)
    assert cfg["mcts"]["nn_value_weight_max"] == pytest.approx(0.98)
    assert cfg["eval_mcts"]["sims"] == 160
    assert cfg["eval_mcts"]["gumbel_c_visit"] == pytest.approx(24.0)
    assert cfg["eval_mcts"]["gumbel_c_scale"] == pytest.approx(0.25)
    assert cfg["eval_mcts"]["nn_value_weight_cap"] == pytest.approx(0.98)
    tr = cfg["training"]
    assert tr["epochs"] == 2
    assert tr["lr"] == pytest.approx(0.00012)
    assert tr["ref_kl_mode"] == "forward"
    assert tr["ref_kl_source"] == "rolling_lag"
    assert tr["ref_kl_lag"] == 2
    assert tr["ref_kl_weight"] == pytest.approx(0.08)
    assert tr["searchless_pg_weight"] == pytest.approx(0.85)
    assert tr["searchless_td_blend"] == pytest.approx(0.75)
    assert tr["entropy_weight"] == pytest.approx(0.004)
    assert tr["anchor_max_games"] == 120
    assert tr["anchor_weight"] == pytest.approx(0.35)
    assert tr["anchor_stop_after_iter"] == 2
    assert tr["anchor_decay_factor"] == pytest.approx(0.5)
    assert tr["replay_window_iters"] == 4
    assert tr["value_window_iters"] == 8
    assert tr["val_frac"] == pytest.approx(0.12)
    assert cfg["arena"]["eval_every_iters"] == 4
    assert cfg["arena"]["pairs_per_deck"] == 15
    assert cfg["arena"]["swap_sides"] is True
    assert cfg["arena"]["game_timeout_sec"] == 300
    assert cfg["iterations"] == 40
    assert cfg["cluster"]["release_tag"] == "pioneer-v10-1-phase"
    assert cfg["colab"]["budget_cu"] == pytest.approx(100.0)


def test_resolve_iter_anchor_games_decay_and_backward_compat() -> None:
    tr_v10_1 = {
        "anchor_max_games": 120,
        "anchor_stop_after_iter": 2,
        "anchor_decay_factor": 0.5,
    }
    assert phase_runner.resolve_iter_anchor_games(1, tr_v10_1) == 120
    assert phase_runner.resolve_iter_anchor_games(2, tr_v10_1) == 60
    assert phase_runner.resolve_iter_anchor_games(3, tr_v10_1) == 0
    assert phase_runner.resolve_iter_anchor_games(10, tr_v10_1) == 0

    # Backward compatibility: default anchor_stop_after_iter=0 never stops or decays
    tr_legacy = {"anchor_max_games": 120}
    assert phase_runner.resolve_iter_anchor_games(1, tr_legacy) == 120
    assert phase_runner.resolve_iter_anchor_games(5, tr_legacy) == 120
    assert phase_runner.resolve_iter_anchor_games(40, tr_legacy) == 120

    # Zero base disables anchor completely
    assert phase_runner.resolve_iter_anchor_games(1, {"anchor_max_games": 0, "anchor_stop_after_iter": 2}) == 0


def test_resolve_ref_model_path_all_modes(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    for name in ("iter_000.pt", "iter_001.pt", "iter_002.pt", "iter_004.pt", "champion.pt"):
        (ckpt_dir / name).write_bytes(b"PT")
    state: dict[str, Any] = {"champion_iter": 4}

    # 1. Default / explicit "iter_000"
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {}) == ckpt_dir / "iter_000.pt"
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {"ref_kl_source": "iter_000"}) == ckpt_dir / "iter_000.pt"

    # 2. "rolling_lag" with lag=2
    cfg_lag = {"ref_kl_source": "rolling_lag", "ref_kl_lag": 2}
    assert phase_runner.resolve_ref_model_path(1, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_000.pt"
    assert phase_runner.resolve_ref_model_path(2, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_000.pt"
    assert phase_runner.resolve_ref_model_path(3, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_001.pt"
    assert phase_runner.resolve_ref_model_path(4, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_002.pt"
    # iter_003.pt is missing -> falls back downward to iter_002.pt
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_002.pt"
    # iter_004.pt exists -> exact hit for iter 6
    assert phase_runner.resolve_ref_model_path(6, ckpt_dir, state, cfg_lag) == ckpt_dir / "iter_004.pt"

    # 3. "champion" (uses champion.pt, falls back to iter_000.pt if champion.pt absent)
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {"ref_kl_source": "champion"}) == ckpt_dir / "champion.pt"
    (ckpt_dir / "champion.pt").unlink()
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {"ref_kl_source": "champion"}) == ckpt_dir / "iter_000.pt"

    # 4. "none"
    assert phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {"ref_kl_source": "none"}) is None

    # 5. Unknown source raises ValueError
    with pytest.raises(ValueError, match="Unsupported ref_kl_source"):
        phase_runner.resolve_ref_model_path(5, ckpt_dir, state, {"ref_kl_source": "invalid_mode"})


def test_build_and_run_phase_cmds_emit_gumbel_c_visit_and_c_scale(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")
    fake_decks = tmp_path / "decks"
    fake_decks.mkdir()
    fake_model = tmp_path / "latest.json"
    fake_model.write_text("{}", encoding="utf-8")

    sp_cmd = phase_runner.build_phase_selfplay_cmd(
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        decks=["RedDeckWins", "DimirControl"],
        model_path=fake_model,
        out_dir=tmp_path / "sp",
        searchless_games=960,
        mcts_games=64,
        mcts_sims=128,
        mcts_c_visit=24.0,
        mcts_c_scale=0.25,
    )
    assert sp_cmd[sp_cmd.index("--mcts-c-visit") + 1] == "24.0"
    assert sp_cmd[sp_cmd.index("--mcts-c-scale") + 1] == "0.25"

    ev_cmd = phase_runner.build_phase_eval_cmd(
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        eval_decks=["SelesnyaAngels"],
        opp_decks=["RedDeckWins"],
        candidate=fake_model,
        baseline="phase_ai",
        out_dir=tmp_path / "ev",
        mcts_sims=160,
        mcts_c_visit=24.0,
        mcts_c_scale=0.25,
    )
    assert ev_cmd[ev_cmd.index("--mcts-c-visit") + 1] == "24.0"
    assert ev_cmd[ev_cmd.index("--mcts-c-scale") + 1] == "0.25"

    # Verify run_phase_selfplay and run_phase_eval auto-read gumbel_c_visit/gumbel_c_scale from cfg
    cfg_with_gumbel = {
        **SAMPLE_PIONEER_CFG,
        "mcts": {**SAMPLE_PIONEER_CFG["mcts"], "gumbel_c_visit": 24.0, "gumbel_c_scale": 0.25},
        "eval_mcts": {**SAMPLE_PIONEER_CFG["eval_mcts"], "gumbel_c_visit": 28.0, "gumbel_c_scale": 0.3},
    }
    recorded: list[list[str]] = []

    def _mock_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        recorded.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='{"natural_games": 4, "total_games": 4}\n', stderr="")

    monkeypatch.setattr(phase_runner.subprocess, "run", _mock_run)
    phase_runner.run_phase_selfplay(
        decks=cfg_with_gumbel["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_cfg",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg_with_gumbel,
    )
    assert recorded[-1][recorded[-1].index("--mcts-c-visit") + 1] == "24.0"
    assert recorded[-1][recorded[-1].index("--mcts-c-scale") + 1] == "0.25"

    phase_runner.run_phase_eval(
        eval_decks=cfg_with_gumbel["decks"]["dev"],
        opp_decks=cfg_with_gumbel["decks"]["train"],
        candidate=fake_model,
        out_dir=tmp_path / "ev_cfg",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg_with_gumbel,
        eval_split="dev",
    )
    assert recorded[-1][recorded[-1].index("--mcts-c-visit") + 1] == "28.0"
    assert recorded[-1][recorded[-1].index("--mcts-c-scale") + 1] == "0.3"


def test_sync_phase_iter_to_release_and_error_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import mtg_alphazero.cluster as cluster_mod

    run_p = tmp_path / "run_v10_1"
    ckpt_dir = run_p / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for rel in (
        "loop_state.json",
        "latest_iter_completed.json",
        "checkpoints/iter_003.pt",
        "checkpoints/iter_003.json",
        "checkpoints/iter_003_encoder.onnx",
        "checkpoints/iter_003_pointer.onnx",
        "checkpoints/latest.pt",
        "checkpoints/latest.json",
        "checkpoints/champion.pt",
        "checkpoints/champion.json",
        "checkpoints/champion_v5_onnx.zip",
    ):
        (run_p / rel).write_bytes(b"DATA")

    monkeypatch.setenv("PHASE_SYNC_RELEASE_TAG", "pioneer-v10-1-phase")
    monkeypatch.setenv("GITHUB_TOKEN", "dummy-tok")
    captured: list[dict[str, Any]] = []

    def _fake_sync(**kw: Any) -> list[str]:
        captured.append(kw)
        return [f.name for f in kw["files"]]

    monkeypatch.setattr(cluster_mod, "sync_files_to_github_release", _fake_sync)
    uploaded = phase_runner._sync_phase_iter_to_release(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=3,
        github_repo="ice-world/mtg-alphazero",
        release_tag=None,
    )
    assert len(captured) == 1
    assert captured[0]["tag"] == "pioneer-v10-1-phase"
    assert captured[0]["repo"] == "ice-world/mtg-alphazero"
    assert set(uploaded) >= {
        "loop_state.json",
        "iter_003.pt",
        "iter_003.json",
        "latest.json",
        "champion.json",
        "champion_v5_onnx.zip",
    }

    # Network failure must be caught and never crash training
    def _boom(**kw: Any) -> list[str]:
        raise RuntimeError("simulated network outage")

    monkeypatch.setattr(cluster_mod, "sync_files_to_github_release", _boom)
    res = phase_runner._sync_phase_iter_to_release(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=3,
        github_repo="ice-world/mtg-alphazero",
        release_tag=None,
    )
    assert res == []


def test_v10_2_searchless_config_and_3node_shard_merge(tmp_path: Path) -> None:
    import gzip

    from mtg_alphazero import phase_cluster

    repo_root = Path(__file__).resolve().parents[1]
    cfg_v10_1 = json.loads((repo_root / "configs" / "pioneer_v10_1_phase.json").read_text(encoding="utf-8"))
    cfg = json.loads((repo_root / "configs" / "pioneer_v10_2_searchless.json").read_text(encoding="utf-8"))

    # Strict 0-overlap split & identical architecture dims for seamless Iter 7 -> Iter 8 resume
    assert cfg["decks"] == cfg_v10_1["decks"]
    assert cfg["model"] == cfg_v10_1["model"]
    phase_runner.validate_deck_split_isolation(cfg, train_decks=cfg["decks"]["train"])
    assert cfg["selfplay"]["searchless_games_per_iter"] == 1800
    assert cfg["selfplay"]["mcts_games_per_iter"] == 0
    assert cfg["arena"]["also_eval_searchless"] is True
    assert cfg["cluster"]["remote_cpu_workers"] == 2

    # Even sharding across 3, 2, and 1 nodes
    assert phase_cluster.split_game_counts(1800, 3) == [600, 600, 600]
    assert phase_cluster.split_game_counts(1800, 2) == [900, 900]
    assert phase_cluster.split_game_counts(0, 3) == [0, 0, 0]
    assert phase_cluster.split_game_counts(10, 3) == [4, 3, 3]

    # Collision-free merging of 3 shards that all emit identical raw game_ids ("s000000", "s000001")
    shard_dirs: list[Path] = []
    for i in range(3):
        sdir = tmp_path / f"shard_{i}"
        sdir.mkdir(parents=True)
        with gzip.open(sdir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as tf:
            for g in range(2):
                tf.write(json.dumps({"game_id": f"s{g:06d}", "seat": 0, "searched": False}) + "\n")
                tf.write(json.dumps({"game_id": f"s{g:06d}", "seat": 1, "searched": False}) + "\n")
        with (sdir / "games_summary.jsonl").open("w", encoding="utf-8") as gf:
            for g in range(2):
                gf.write(
                    json.dumps(
                        {
                            "game_id": f"s{g:06d}",
                            "winner_seat": g % 2,
                            "natural": True,
                            "num_players": 2,
                            "decks": ["RedDeckWins", "IzzetPhoenix"],
                        }
                    )
                    + "\n"
                )
        (sdir / "done.json").write_text(
            json.dumps(
                {
                    "total_games": 2,
                    "natural_games": 2,
                    "searchless_games": 2,
                    "searchless_natural": 2,
                    "mcts_games": 0,
                    "mcts_natural": 0,
                    "total_decisions": 100,
                    "total_records": 4,
                    "searchless_decisions": 100,
                    "searchless_records": 4,
                    "searched_decisions": 0,
                    "searched_records": 0,
                    "league_wins": 1 + (i % 2),
                    "league_games": 2,
                    "vs_phase_ai_wins": 1,
                    "vs_phase_ai_games": 2,
                    "pass_prob": 0.60 + 0.01 * i,
                    "mean_entropy": 0.55,
                    "status_counts": {"natural": 2},
                    "elapsed_sec": 10.0 + i,
                }
            ),
            encoding="utf-8",
        )
        shard_dirs.append(sdir)

    out_dir = tmp_path / "merged"
    summary = phase_cluster.merge_selfplay_shards(shard_dirs, out_dir, elapsed_sec=15.0, mcts_sims=0)
    assert summary["mode"] == "searchless"
    assert summary["total_games"] == 6
    assert summary["natural_games"] == 6
    assert summary["searchless_games"] == 6
    assert summary["mcts_games"] == 0
    assert summary["total_decisions"] == 300
    assert summary["league_games"] == 6
    assert summary["vs_phase_ai_wins"] == 3
    assert summary["vs_phase_ai_games"] == 6
    assert summary["vs_phase_ai_win_rate"] == pytest.approx(0.5)
    assert summary["num_shards"] == 3

    # Verify ZERO game_id collisions between trajectories and games_summary across all 3 shards
    traj_gids: set[str] = set()
    with gzip.open(out_dir / "trajectories.jsonl.gz", "rt", encoding="utf-8") as tf:
        for line in tf:
            traj_gids.add(json.loads(line)["game_id"])
    sum_gids: set[str] = set()
    with (out_dir / "games_summary.jsonl").open("r", encoding="utf-8") as gf:
        for line in gf:
            sum_gids.add(json.loads(line)["game_id"])
    expected_gids = {f"sh{i}_s{g:06d}" for i in range(3) for g in range(2)}
    assert traj_gids == expected_gids
    assert sum_gids == expected_gids

    # Anti-collapse warnings must NOT false-alarm when mcts_top1_acc == 0.0 (pure searchless)
    warnings = phase_runner.check_anti_collapse_warnings(
        {
            "pass_prob": 0.28,
            "delegate_prob": 0.0,
            "entropy_all": 0.56,
            "mcts_top1_acc": 0.0,
            "natural_games": 1795,
            "total_games": 1800,
        }
    )
    assert warnings == []


def test_complete_onnx_bundle_guard_and_subprocess_stderr_logging(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import os
    import sys

    # Complete ONNX bundle
    ok_json = tmp_path / "iter_007.json"
    ok_json.write_text(
        json.dumps({"encoder_onnx": "iter_007_encoder.onnx", "pointer_onnx": "iter_007_pointer.onnx"}),
        encoding="utf-8",
    )
    (tmp_path / "iter_007_encoder.onnx").write_bytes(b"ENC")
    (tmp_path / "iter_007_pointer.onnx").write_bytes(b"PTR")
    assert phase_runner._is_complete_onnx_bundle(ok_json) is True

    # Missing encoder sidecar must be rejected before launching phase-az
    (tmp_path / "iter_007_encoder.onnx").unlink()
    assert phase_runner._is_complete_onnx_bundle(ok_json) is False

    # Subprocess helper must surface stderr before raising CalledProcessError
    with pytest.raises(subprocess.CalledProcessError):
        phase_runner._run_phase_subprocess(
            [sys.executable, "-c", "import sys; sys.stderr.write('BOOM_ONNX_MISSING\\n'); sys.exit(1)"],
            env=dict(os.environ),
            label="phase-selfplay",
        )
    captured = capsys.readouterr().out
    assert "BOOM_ONNX_MISSING" in captured


def test_v10_3_adaptive_deck_weights(tmp_path: Path) -> None:
    decks = ["DeckWeak", "DeckMidA", "DeckMidB", "DeckStrong"]

    # 1. No prior summaries -> exact uniform [1.0, 1.0, 1.0, 1.0]
    assert phase_runner.compute_adaptive_deck_weights(decks, []) == [1.0, 1.0, 1.0, 1.0]
    assert phase_runner.compute_adaptive_deck_weights([], []) == []

    # 2. Two recent iterations of games_summary.jsonl:
    #    - DeckWeak: 4 wins / 40 games (10% WR)
    #    - DeckMidA: 20 wins / 40 games (50% WR)
    #    - DeckMidB: 20 wins / 40 games (50% WR)
    #    - DeckStrong: 36 wins / 40 games (90% WR)
    #    - Plus timeout rows (must be ignored) & phase_ai opponent rows (only latest seat counted!)
    gs1 = tmp_path / "iter_015_games_summary.jsonl"
    gs2 = tmp_path / "iter_016_games_summary.jsonl"
    rows1: list[dict[str, Any]] = []
    rows2: list[dict[str, Any]] = []
    # 40 games of DeckWeak vs DeckStrong: DeckWeak wins 4, DeckStrong wins 36
    for i in range(40):
        row = {
            "game_id": f"ws_{i}",
            "natural": True,
            "winner_seat": 0 if i < 4 else 1,
            "decks": ["DeckWeak", "DeckStrong"],
            "seat_policies": ["searchless:latest", "searchless:latest"],
        }
        (rows1 if i < 20 else rows2).append(row)
    # 40 games of DeckMidA vs DeckMidB: 20 wins each
    for i in range(40):
        row = {
            "game_id": f"mm_{i}",
            "natural": True,
            "winner_seat": 0 if i < 20 else 1,
            "decks": ["DeckMidA", "DeckMidB"],
            "seat_policies": ["searchless:latest", "searchless:latest"],
        }
        (rows1 if i < 20 else rows2).append(row)
    # Non-natural timeout games MUST be ignored
    rows1.append(
        {
            "game_id": "timeout_0",
            "natural": False,
            "winner_seat": -1,
            "decks": ["DeckWeak", "DeckStrong"],
        }
    )
    # Game vs phase_ai: only seat 0 (latest) should be counted, NOT seat 1 (phase_ai)
    rows2.append(
        {
            "game_id": "vs_ai",
            "natural": True,
            "winner_seat": 1,
            "decks": ["DeckMidA", "DeckWeak"],
            "seat_policies": ["searchless:latest", "phase_ai:very_hard"],
        }
    )
    gs1.write_text("".join(json.dumps(r) + "\n" for r in rows1), encoding="utf-8")
    gs2.write_text("".join(json.dumps(r) + "\n" for r in rows2), encoding="utf-8")

    weights = phase_runner.compute_adaptive_deck_weights(
        decks, [gs1, gs2], beta=1.2, min_w=0.55, max_w=2.0, prior_games=20.0
    )
    assert len(weights) == 4
    # Normalized to mean 1.0
    assert sum(weights) / len(weights) == pytest.approx(1.0, abs=1e-5)
    # Low-WR DeckWeak gets highest weight, high-WR DeckStrong gets lowest weight!
    assert weights[0] > weights[1] > weights[3]
    assert weights[0] > weights[2] > weights[3]
    assert weights[0] > 1.20
    assert weights[3] < 0.80
    # DeckWeak (4/40) smoothed WR = (4 + 10) / 60 = 0.2333 -> raw w = 1 + 1.2*(0.5 - 0.2333) = 1.32
    # DeckStrong (36/40) smoothed WR = (36 + 10) / 60 = 0.7667 -> raw w = 1 + 1.2*(0.5 - 0.7667) = 0.68
    assert weights[0] / weights[3] == pytest.approx(1.32 / 0.68, rel=1e-3)

    # Verify extreme beta clamps cleanly at [min_w, max_w] before normalization
    clamped = phase_runner.compute_adaptive_deck_weights(
        ["DeckWeak", "DeckStrong"], [gs1, gs2], beta=10.0, min_w=0.55, max_w=2.0, prior_games=0.0
    )
    assert sum(clamped) / 2.0 == pytest.approx(1.0, abs=1e-5)
    assert clamped[0] / clamped[1] == pytest.approx(2.0 / 0.55, rel=1e-4)


def test_v10_3_emergence_config_flags_and_cluster_grpo_sharding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import gzip

    from mtg_alphazero import phase_cluster

    # 1. Verify configs/pioneer_v10_3_emergence.json deck isolation, model parity, & Route-B hyperparams
    repo_root = Path(__file__).resolve().parents[1]
    cfg_v10_2 = json.loads((repo_root / "configs" / "pioneer_v10_2_searchless.json").read_text(encoding="utf-8"))
    cfg = json.loads((repo_root / "configs" / "pioneer_v10_3_emergence.json").read_text(encoding="utf-8"))

    assert cfg["decks"] == cfg_v10_2["decks"]
    assert cfg["model"] == cfg_v10_2["model"]
    phase_runner.validate_deck_split_isolation(cfg, train_decks=cfg["decks"]["train"])
    phase_runner.validate_deck_split_isolation(
        cfg, eval_decks=cfg["decks"]["dev"], opp_decks=cfg["decks"]["train"], eval_split="dev"
    )
    phase_runner.validate_deck_split_isolation(
        cfg, eval_decks=cfg["decks"]["transfer"], opp_decks=cfg["decks"]["train"], eval_split="transfer"
    )

    assert cfg["engine"]["searchless_games_per_iter"] == 1800
    assert cfg["engine"]["mcts_games_per_iter"] == 120
    assert cfg["engine"]["mcts_sims"] == 48
    assert cfg["engine"]["game_timeout_sec"] == 180
    assert cfg["engine"]["eval_mcts_sims"] == 160
    assert cfg["engine"]["grpo_group_size"] == 4
    assert cfg["engine"]["mirror_prob"] == pytest.approx(0.35)
    assert cfg["engine"]["adaptive_deck_weights"] is True
    assert cfg["engine"]["adaptive_deck_beta"] == pytest.approx(1.2)
    assert cfg["engine"]["subsurface_eps"] == pytest.approx(0.15)
    assert cfg["selfplay"]["searchless_games_per_iter"] == 1800
    assert cfg["selfplay"]["mcts_games_per_iter"] == 120
    assert cfg["selfplay"]["game_timeout_sec"] == 180
    assert cfg["selfplay"]["grpo_group_size"] == 4
    assert cfg["selfplay"]["mirror_prob"] == pytest.approx(0.35)
    assert cfg["selfplay"]["adaptive_deck_weights"] is True
    assert cfg["selfplay"]["adaptive_deck_beta"] == pytest.approx(1.2)
    assert cfg["selfplay"]["subsurface_eps"] == pytest.approx(0.15)
    assert cfg["mcts"]["enabled"] is True
    assert cfg["mcts"]["sims"] == 48
    assert cfg["mcts"]["time_budget_ms"] == 1200
    assert cfg["mcts"]["max_depth"] == 12
    assert cfg["mcts"]["gumbel_min_max_norm"] is True
    assert cfg["mcts"]["gumbel_sigma_min_span"] == pytest.approx(0.18)
    assert cfg["eval_mcts"]["sims"] == 160
    assert cfg["eval_mcts"]["max_depth"] == 12
    assert cfg["eval_mcts"]["gumbel_min_max_norm"] is True
    assert cfg["eval_mcts"]["gumbel_sigma_min_span"] == pytest.approx(0.18)
    tr = cfg["training"]
    assert tr["replay_window_iters"] == 2
    assert tr["value_window_iters"] == 5
    assert tr["gae_lambda"] == pytest.approx(0.92)
    assert tr["grpo_adv_weight"] == pytest.approx(0.50)
    assert tr["searchless_td_blend"] == pytest.approx(0.25)
    assert tr["mcts_policy_weight"] == pytest.approx(0.70)
    assert tr["policy_loss_weight"] == pytest.approx(1.0)
    assert tr["searchless_pg_weight"] == pytest.approx(1.0)
    assert tr["ref_kl_mode"] == "forward"
    assert tr["ref_kl_source"] == "rolling_lag"
    assert tr["ref_kl_lag"] == 2
    assert tr["ref_kl_weight"] == pytest.approx(0.03)
    assert tr["ref_kl_apply_all"] is False
    assert tr["entropy_weight"] == pytest.approx(0.006)
    assert cfg["iterations"] == 48

    # 2. GRPO-aligned shard splitting + even & heterogeneous vCPU-weighted sharding
    assert phase_cluster.split_game_counts(1800, 3, group_size=4) == [600, 600, 600]
    assert phase_cluster.split_game_counts(100, 3, group_size=4) == [36, 32, 32]
    assert phase_cluster.split_game_counts(10, 3, group_size=4) == [4, 4, 4]
    assert phase_cluster.split_game_counts(0, 3, group_size=4) == [0, 0, 0]
    assert phase_cluster.split_game_counts(120, 3) == [40, 40, 40]
    w_sl = phase_cluster.split_game_counts(1800, 3, group_size=4, weights=[12, 8, 8])
    w_mc = phase_cluster.split_game_counts(120, 3, weights=[12, 8, 8])
    assert w_sl == [772, 516, 512] and sum(w_sl) == 1800 and all(p % 4 == 0 for p in w_sl)
    assert w_mc == [52, 34, 34] and sum(w_mc) == 120
    for tot in (12, 20, 100, 1800):
        parts = phase_cluster.split_game_counts(tot, 3, group_size=4)
        assert all(p % 4 == 0 for p in parts)
        assert sum(parts) == tot

    # Verify _rewrite_game_id_line prefixes non-empty grpo_group_id while preserving null/empty
    ln_grpo = json.dumps({"game_id": "s000001", "grpo_group_id": "s42_g00001"}) + "\n"
    ln_null = json.dumps({"game_id": "s000002", "grpo_group_id": None}) + "\n"
    ln_empty = json.dumps({"game_id": "s000003", "grpo_group_id": ""}) + "\n"
    rew_grpo = json.loads(phase_cluster._rewrite_game_id_line(ln_grpo, "sh1_"))
    rew_null = json.loads(phase_cluster._rewrite_game_id_line(ln_null, "sh1_"))
    rew_empty = json.loads(phase_cluster._rewrite_game_id_line(ln_empty, "sh1_"))
    assert rew_grpo["game_id"] == "sh1_s000001" and rew_grpo["grpo_group_id"] == "sh1_s42_g00001"
    assert rew_null["game_id"] == "sh1_s000002" and rew_null["grpo_group_id"] is None
    assert rew_empty["game_id"] == "sh1_s000003" and rew_empty["grpo_group_id"] == ""

    # 3. Verify V10.3 CLI flag propagation in phase_runner.run_phase_selfplay & run_phase_eval
    fake_bin = tmp_path / "phase-az"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_cd = tmp_path / "card-data.json"
    fake_cd.write_text("{}", encoding="utf-8")
    fake_decks = tmp_path / "decks"
    fake_decks.mkdir()
    fake_model = tmp_path / "latest.json"
    fake_model.write_text(
        json.dumps({"encoder_onnx": "latest_encoder.onnx", "pointer_onnx": "latest_pointer.onnx"}),
        encoding="utf-8",
    )
    (tmp_path / "latest_encoder.onnx").write_bytes(b"ENC")
    (tmp_path / "latest_pointer.onnx").write_bytes(b"PTR")

    recorded_cmds: list[list[str]] = []

    def _mock_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        recorded_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='{"natural_games": 4, "total_games": 4}\n', stderr="")

    monkeypatch.setattr(phase_runner.subprocess, "run", _mock_run)

    # 3a. Selfplay with gumbel_min_max_norm=True (must OMIT --no-mcts-min-max-norm) + all V10.3 flags
    sample_weights = [1.2, 0.8] + [1.0] * (len(cfg["decks"]["train"]) - 2)
    phase_runner.run_phase_selfplay(
        decks=cfg["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_v10_3",
        searchless_games=1800,
        mcts_games=120,
        mcts_sims=64,
        deck_weights=sample_weights,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg,
    )
    sp_cmd = recorded_cmds[-1]
    assert sp_cmd[sp_cmd.index("--grpo-group-size") + 1] == "4"
    assert sp_cmd[sp_cmd.index("--mirror-prob") + 1] == "0.35"
    assert sp_cmd[sp_cmd.index("--subsurface-eps") + 1] == "0.15"
    assert sp_cmd[sp_cmd.index("--mcts-sigma-min-span") + 1] == "0.18"
    assert "--deck-weights" in sp_cmd
    assert sp_cmd[sp_cmd.index("--deck-weights") + 1].startswith("1.2,0.8,1,")
    assert "--no-mcts-min-max-norm" not in sp_cmd

    # 3b. Selfplay & Eval with gumbel_min_max_norm=False (must EMIT --no-mcts-min-max-norm)
    phase_runner.run_phase_selfplay(
        decks=cfg["decks"]["train"],
        model_path=fake_model,
        out_dir=tmp_path / "sp_nomm",
        gumbel_min_max_norm=False,
        gumbel_sigma_min_span=0.22,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg,
    )
    assert "--no-mcts-min-max-norm" in recorded_cmds[-1]
    assert recorded_cmds[-1][recorded_cmds[-1].index("--mcts-sigma-min-span") + 1] == "0.22"

    phase_runner.run_phase_eval(
        eval_decks=cfg["decks"]["dev"],
        opp_decks=cfg["decks"]["train"],
        candidate=fake_model,
        out_dir=tmp_path / "ev_v10_3_on",
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg,
        eval_split="dev",
    )
    assert "--no-mcts-min-max-norm" not in recorded_cmds[-1]
    assert recorded_cmds[-1][recorded_cmds[-1].index("--mcts-sigma-min-span") + 1] == "0.18"

    phase_runner.run_phase_eval(
        eval_decks=cfg["decks"]["dev"],
        opp_decks=cfg["decks"]["train"],
        candidate=fake_model,
        out_dir=tmp_path / "ev_v10_3_off",
        gumbel_min_max_norm=False,
        gumbel_sigma_min_span=0.25,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table="none",
        ort_dylib="none",
        cfg=cfg,
        eval_split="dev",
    )
    assert "--no-mcts-min-max-norm" in recorded_cmds[-1]
    assert recorded_cmds[-1][recorded_cmds[-1].index("--mcts-sigma-min-span") + 1] == "0.25"

    # 4. Verify V10.3 flag & GRPO-aligned sharding propagation through PhaseColabWorkerPool.run_sharded_selfplay
    remote_shell_cmds: list[str] = []
    local_shard_calls: list[dict[str, Any]] = []

    class _FakeMcpClient:
        def ensure_remote_dir(self, rt_name: str, path: str) -> None:
            pass

        def upload_file(self, rt_name: str, src: Path, dst: str) -> None:
            pass

        def start_background_shell(self, rt_name: str, shell_cmd: str, **kw: Any) -> int:
            remote_shell_cmds.append(shell_cmd)
            return 1234

        def poll_background_shell(self, rt_name: str, **kw: Any) -> dict[str, Any]:
            return {"alive": False, "rc": 0, "tail": ""}

        def download_file(self, rt_name: str, rpath: str, lpath: Path) -> None:
            lpath.parent.mkdir(parents=True, exist_ok=True)
            if lpath.name == "trajectories.jsonl.gz":
                with gzip.open(lpath, "wt", encoding="utf-8") as tf:
                    tf.write(json.dumps({"game_id": "s000000", "grpo_group_id": "s77_g00000"}) + "\n")
            elif lpath.name == "games_summary.jsonl":
                lpath.write_text(json.dumps({"game_id": "s000000", "natural": True, "winner_seat": 0}) + "\n", encoding="utf-8")
            elif lpath.name == "done.json":
                lpath.write_text(
                    json.dumps({"total_games": 32, "natural_games": 32, "searchless_games": 32, "mcts_games": 40}),
                    encoding="utf-8",
                )

        def run_quick(self, rt_name: str, code: str, **kw: Any) -> dict[str, Any]:
            return {"stdout": ""}

    monkeypatch.setattr(phase_cluster, "ColabMcpClient", lambda *a, **kw: _FakeMcpClient())
    pool = phase_cluster.PhaseColabWorkerPool(
        self_runtime="master-0",
        repo_dir=tmp_path,
        phase_az_bin=fake_bin,
        card_data=fake_cd,
        decks_dir=fake_decks,
        oracle_table=None,
        remote_workers=2,
    )
    pool.client = _FakeMcpClient()  # type: ignore[assignment]
    monkeypatch.setattr(pool, "ensure_workers", lambda: ["worker-1", "worker-2"])

    def _fake_local_sp(**kw: Any) -> dict[str, Any]:
        local_shard_calls.append(kw)
        od = Path(kw["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        with gzip.open(od / "trajectories.jsonl.gz", "wt", encoding="utf-8") as tf:
            tf.write(json.dumps({"game_id": "s000000", "grpo_group_id": "s77_g00000"}) + "\n")
        (od / "games_summary.jsonl").write_text(
            json.dumps({"game_id": "s000000", "natural": True, "winner_seat": 0}) + "\n",
            encoding="utf-8",
        )
        (od / "done.json").write_text(
            json.dumps({"total_games": 36, "natural_games": 36, "searchless_games": 36, "mcts_games": 40}),
            encoding="utf-8",
        )
        return {"total_games": 36, "natural_games": 36}

    monkeypatch.setattr(phase_cluster, "run_phase_selfplay", _fake_local_sp)
    monkeypatch.setattr(phase_cluster.time, "sleep", lambda _s: None)

    merged_out = tmp_path / "cluster_v10_3"
    # 100 searchless games across 3 nodes with grpo_group_size=4 MUST split into [36, 32, 32] (all multiples of 4!),
    # and 120 mcts games MUST split evenly into [40, 40, 40]!
    summary = phase_cluster.run_phase_selfplay_distributed(
        pool,
        decks=cfg["decks"]["train"],
        model_path=fake_model,
        out_dir=merged_out,
        searchless_games=100,
        mcts_games=120,
        mcts_sims=48,
        workers="auto",
        deck_weights=sample_weights,
        cfg=cfg,
    )
    assert summary["num_shards"] == 3
    assert len(local_shard_calls) == 1
    assert local_shard_calls[0]["searchless_games"] == 36
    assert local_shard_calls[0]["mcts_games"] == 40
    assert local_shard_calls[0]["grpo_group_size"] == 4
    assert local_shard_calls[0]["mirror_prob"] == pytest.approx(0.35)
    assert local_shard_calls[0]["subsurface_eps"] == pytest.approx(0.15)
    assert local_shard_calls[0]["deck_weights"] == sample_weights
    assert local_shard_calls[0]["gumbel_min_max_norm"] is True
    assert local_shard_calls[0]["gumbel_sigma_min_span"] == pytest.approx(0.18)

    assert len(remote_shell_cmds) == 2
    for rcmd in remote_shell_cmds:
        assert "--searchless-games 32" in rcmd
        assert "--mcts-games 40" in rcmd
        assert "--mcts-sims 48" in rcmd
        assert "--grpo-group-size 4" in rcmd
        assert "--mirror-prob 0.35" in rcmd
        assert "--subsurface-eps 0.15" in rcmd
        assert "--mcts-sigma-min-span 0.18" in rcmd
        assert "--deck-weights 1.2,0.8,1," in rcmd
        assert "--no-mcts-min-max-norm" not in rcmd

    # Merged trajectories must have shard-prefixed grpo_group_ids with zero cross-shard collision!
    merged_grpos: set[str] = set()
    with gzip.open(merged_out / "trajectories.jsonl.gz", "rt", encoding="utf-8") as tf:
        for line in tf:
            merged_grpos.add(json.loads(line)["grpo_group_id"])
    assert merged_grpos == {"sh0_s77_g00000", "sh1_s77_g00000", "sh2_s77_g00000"}


def test_fetch_card_data_copins_snapshot_and_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error
    from mtg_alphazero import phase_env

    big_payload = b"{" + b"x" * 1_050_000 + b"}"
    meta_payload = json.dumps({"data_filename": "card-data-1111222233334444.json"}).encode("utf-8")

    # Case 1: default pinned commit downloads PHASE_CARD_DATA_FILENAME directly (never fetches drifting meta)
    seen_urls: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        if url.endswith("card-data-meta.json"):
            return _FakeResp(meta_payload)
        return _FakeResp(big_payload)

    monkeypatch.delenv("PHASE_RS_COMMIT", raising=False)
    monkeypatch.delenv("PHASE_CARD_DATA_URL", raising=False)
    monkeypatch.delenv("PHASE_CARD_DATA_FILENAME", raising=False)
    monkeypatch.setattr(phase_env.urllib.request, "urlopen", _fake_urlopen)

    out1 = phase_env.fetch_card_data(tmp_path / "p1", force=True)
    assert out1.is_file()
    assert seen_urls == [f"{phase_env.PHASE_DATA_BASE_URL}/{phase_env.PHASE_CARD_DATA_FILENAME}"]

    # Case 2: HTTP 404 on pinned snapshot falls back cleanly to card-data-meta.json
    seen_urls.clear()

    def _fake_urlopen_404(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        if url.endswith(phase_env.PHASE_CARD_DATA_FILENAME):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if url.endswith("card-data-meta.json"):
            return _FakeResp(meta_payload)
        return _FakeResp(big_payload)

    monkeypatch.setattr(phase_env.urllib.request, "urlopen", _fake_urlopen_404)
    out2 = phase_env.fetch_card_data(tmp_path / "p2", force=True)
    assert out2.is_file()
    assert seen_urls == [
        f"{phase_env.PHASE_DATA_BASE_URL}/{phase_env.PHASE_CARD_DATA_FILENAME}",
        phase_env.CARD_DATA_META_URL,
        f"{phase_env.PHASE_DATA_BASE_URL}/card-data-1111222233334444.json",
    ]

    # Case 3: PHASE_RS_COMMIT="" (unpinned HEAD) resolves card-data-meta.json directly
    seen_urls.clear()
    monkeypatch.setenv("PHASE_RS_COMMIT", "")
    monkeypatch.setattr(phase_env.urllib.request, "urlopen", _fake_urlopen)
    out3 = phase_env.fetch_card_data(tmp_path / "p3", force=True)
    assert out3.is_file()
    assert seen_urls == [
        phase_env.CARD_DATA_META_URL,
        f"{phase_env.PHASE_DATA_BASE_URL}/card-data-1111222233334444.json",
    ]


def test_async_release_sync_manager_nonblocking_snapshot_and_coalescing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import threading
    import time
    import mtg_alphazero.cluster as cluster_mod

    run_p = tmp_path / "run_async_sync"
    ckpt_dir = run_p / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for it in (1, 2, 3):
        (ckpt_dir / f"iter_{it:03d}.pt").write_bytes(f"ITER_{it}".encode())
        (ckpt_dir / f"iter_{it:03d}.json").write_text(f'{{"iter": {it}}}', encoding="utf-8")
    (run_p / "loop_state.json").write_text('{"last_completed_iter": 1}', encoding="utf-8")
    (ckpt_dir / "latest.pt").write_bytes(b"LATEST_V1")
    (ckpt_dir / "champion.pt").write_bytes(b"CHAMP_V0")

    monkeypatch.setenv("GITHUB_TOKEN", "dummy-tok")
    started_iter1 = threading.Event()
    release_iter1 = threading.Event()
    uploads: list[dict[str, Any]] = []

    def _fake_sync(**kw: Any) -> list[str]:
        files = list(kw["files"])
        snap = {f.name: f.read_bytes() for f in files}
        uploads.append(snap)
        if len(uploads) == 1:
            started_iter1.set()
            assert release_iter1.wait(timeout=5.0)
        return [f.name for f in files]

    monkeypatch.setattr(cluster_mod, "sync_files_to_github_release", _fake_sync)
    mgr = phase_runner._AsyncReleaseSyncManager()

    t0 = time.monotonic()
    ok1 = mgr.submit(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=1,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v13-frontier",
        cur_champion_iter=0,
        promoted=False,
    )
    dt = time.monotonic() - t0
    assert ok1 is True
    assert dt < 1.0  # Non-blocking return!
    assert started_iter1.wait(timeout=3.0)

    # Mutate live files while iter 1 is still uploading to prove snapshot isolation
    (run_p / "loop_state.json").write_text('{"last_completed_iter": 2}', encoding="utf-8")
    (ckpt_dir / "latest.pt").write_bytes(b"LATEST_V2")

    # Queue iter 2 while iter 1 is blocked, then supersede it with iter 3 (bounded queue=1)
    assert mgr.submit(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=2,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v13-frontier",
        cur_champion_iter=0,
        promoted=False,
    )
    (run_p / "loop_state.json").write_text('{"last_completed_iter": 3}', encoding="utf-8")
    (ckpt_dir / "latest.pt").write_bytes(b"LATEST_V3")
    assert mgr.submit(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=3,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v13-frontier",
        cur_champion_iter=0,
        promoted=False,
    )

    # Unblock iter 1 and wait for background worker to drain
    release_iter1.set()
    assert mgr.wait_idle(timeout_sec=5.0)

    # Only iter 1 and iter 3 uploaded (iter 2 superseded cleanly), with isolated snapshots
    assert mgr.completed_iters == [1, 3]
    assert mgr.dropped_iters == [2]
    assert len(uploads) == 2
    assert uploads[0]["loop_state.json"] == b'{"last_completed_iter": 1}'
    assert uploads[0]["latest.pt"] == b"LATEST_V1"
    assert "champion.pt" in uploads[0]  # First sync includes champion
    assert uploads[1]["loop_state.json"] == b'{"last_completed_iter": 3}'
    assert uploads[1]["latest.pt"] == b"LATEST_V3"

    # Submit iter 4 with unchanged champion -> must skip redundant champion.pt upload
    (ckpt_dir / "iter_004.pt").write_bytes(b"ITER_4")
    assert mgr.submit(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=4,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v13-frontier",
        cur_champion_iter=0,
        promoted=False,
    )
    assert mgr.wait_idle(timeout_sec=5.0)
    assert "champion.pt" not in uploads[2]

    # Submit iter 5 with promoted new champion -> must re-include champion.pt
    (ckpt_dir / "iter_005.pt").write_bytes(b"ITER_5")
    (ckpt_dir / "champion.pt").write_bytes(b"CHAMP_V5")
    assert mgr.submit(
        run_p=run_p,
        ckpt_dir=ckpt_dir,
        it=5,
        github_repo="ice-world/mtg-alphazero",
        release_tag="pioneer-v13-frontier",
        cur_champion_iter=5,
        promoted=True,
    )
    assert mgr.wait_idle(timeout_sec=5.0)
    assert uploads[3]["champion.pt"] == b"CHAMP_V5"

    mgr.close(wait_timeout_sec=2.0)
    # Zero leaked staging directories
    staged_root = run_p / "_staged_release_sync"
    assert not staged_root.exists() or not list(staged_root.iterdir())
