"""End-to-end Forge 4-player Commander AlphaZero-MCTS smoke test (real game -> GPU train -> reload)."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from mtg_alphazero.forge_env import JAVA_DIR, REPO_ROOT, resolve_forge_dir
from mtg_alphazero.model import AlphaZeroV3Net
from mtg_alphazero.replay_buffer import load_replay_window
from mtg_alphazero.selfplay import run_selfplay_iteration
from mtg_alphazero.train import train_alphazero_step


def test_real_forge_alphazero_smoke(tmp_path: Path) -> None:
    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file() or not shutil.which("java"):
        pytest.skip("Java overlay not compiled; run `mtg-alphazero build` first.")
    try:
        forge_dir = resolve_forge_dir()
    except FileNotFoundError:
        pytest.skip("Forge checkout not available locally.")

    model = AlphaZeroV3Net(hidden_dim=64, num_heads=4)
    model.warm_start_from_linear_baseline(REPO_ROOT / "checkpoints" / "baseline_25param_transfer20.json")
    m0_pt = tmp_path / "m0.pt"
    m0_json = tmp_path / "m0.json"
    model.save_bundle(m0_pt, m0_json, metadata={"iteration": 0})

    sp_dir = tmp_path / "iter_001" / "selfplay"
    summary = run_selfplay_iteration(
        out_dir=sp_dir,
        model_json=m0_json,
        decks=["GodoHelm", "DraconicDestruction", "TokenTriumph", "GraveDanger"],
        num_games=2,
        seed=20261203,
        mcts_cfg={
            "enabled": True,
            "sims": 6,
            "attack_sims": 6,
            "max_depth": 3,
            "per_turn_main": 2,
            "per_turn_attack": 2,
            "c_puct": 1.6,
            "dirichlet_alpha": 0.3,
            "dirichlet_eps": 0.25,
            "temperature_train": 1.0,
            "temperature_eval": 0.0,
        },
        nn_value_weight=0.1,
        forge_dir=forge_dir,
        workers=2,
        heap_mb=1800,
        game_timeout_sec=180,
        integrity_audit=True,
    )
    assert summary["natural_games"] == 2, summary
    assert summary["trajectories"] > 0, summary
    assert summary["searched_windows"] > 0, summary

    ds = load_replay_window([sp_dir])
    assert len(ds) > 0
    assert ds.stats()["searched"] > 0

    report = train_alphazero_step(
        model=model,
        dataset=ds,
        train_cfg={"epochs": 3, "batch_size": 32, "lr": 5e-4, "entropy_weight": 0.01},
        device="auto",
        seed=20261203,
    )
    assert report["final"]["loss"] < 10.0

    m1_pt = tmp_path / "m1.pt"
    m1_json = tmp_path / "m1.json"
    model.save_bundle(m1_pt, m1_json, metadata={"iteration": 1})
    assert m1_json.stat().st_size > 1000


def test_real_forge_v5_end_to_end_smoke(tmp_path: Path) -> None:
    """Full V5 Smoke Gate: V5 Teacher -> V5 Pretrain (Cardsformer+AR) -> ONNX -> V5 MCTS -> Online Train."""
    from mtg_alphazero.model import AlphaZeroV5TransformerNet
    from mtg_alphazero.selfplay import run_teacher_corpus
    from mtg_alphazero.weights_loader import pack_v5_onnx_zip

    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file() or not shutil.which("java"):
        pytest.skip("Java overlay not compiled; run `mtg-alphazero build` first.")
    try:
        forge_dir = resolve_forge_dir()
    except FileNotFoundError:
        pytest.skip("Forge checkout not available locally.")

    # 1. Stage 0 V5 Teacher corpus on 4 brand-new Bracket 4-5 V5 mechanism decks
    b45_decks = ["KykarXModal", "BirgiStormCombo", "EmryFreeCounter", "TalionStaxReanimate"]
    corpus_dir = tmp_path / "v5_teacher"
    t_sum = run_teacher_corpus(
        out_dir=corpus_dir,
        decks=b45_decks,
        num_games=1,
        seed=20261205,
        chunk_size=1,
        priority_rate=0.50,
        combat_rate=0.80,
        forge_dir=forge_dir,
        workers=1,
        heap_mb=2000,
        game_timeout_sec=240,
        resume=False,
        v5_teacher=True,
    )
    assert t_sum["natural_games"] >= 1, t_sum

    ds_pt = load_replay_window([corpus_dir], recency_decay=1.0)
    pt_stats = ds_pt.stats()
    assert pt_stats["total"] > 0 and pt_stats["has_state_delta"] > 0, pt_stats

    # 2. Stage 0 V5 Transformer Pretrain (Cardsformer delta + AR pointer) + ONNX export + Studio .zip
    model = AlphaZeroV5TransformerNet(hidden_dim=64, num_layers=2, num_heads=4, ffn_dim=128)
    model.warm_start_from_linear_baseline(REPO_ROOT / "checkpoints" / "baseline_25param_transfer20.json")
    pt_rep = train_alphazero_step(
        model=model,
        dataset=ds_pt,
        train_cfg={
            "epochs": 2,
            "batch_size": 32,
            "lr": 1e-3,
            "aux_delta_weight": 0.15,
            "ar_pointer_weight": 0.50,
            "bc_weight": 1.0,
            "awr_weight": 0.0,
            "awr_kl_weight": 0.0,
            "entropy_weight": 0.0,
            "val_frac": 0.0,
        },
        device="auto",
        seed=20261205,
    )
    assert pt_rep["final"]["loss"] < 15.0

    m0_pt = tmp_path / "v5_m0.pt"
    m0_json = tmp_path / "v5_m0.json"
    model.save_bundle(m0_pt, m0_json, metadata={"iteration": 0})
    z0 = pack_v5_onnx_zip(m0_json)
    assert z0.is_file()

    # 3. Online V5 MCTS Self-Play (integrity=true, lookahead, combo depth 6, learned mulligan)
    v5_b23_decks = ["NadaarDungeon", "ElshaMiracleRooms", "VannifarPodBattle", "RoccoConvokePod"]
    sp_dir = tmp_path / "v5_iter_001" / "selfplay"
    sp_sum = run_selfplay_iteration(
        out_dir=sp_dir,
        model_json=m0_json,
        decks=v5_b23_decks,
        num_games=1,
        seed=20261207,
        mcts_cfg={
            "enabled": True,
            "gumbel": True,
            "sims": 6,
            "attack_sims": 4,
            "block_sims": 4,
            "stack_sims": 4,
            "own_stack_sims": 4,
            "end_step_sims": 4,
            "max_depth": 3,
            "combo_max_depth": 6,
            "beam_width": 3,
            "opp_turn_lookahead_prob": 0.25,
            "learned_mulligan": True,
            "per_turn_main": 2,
            "per_turn_attack": 2,
            "temperature_train": 1.0,
            "temperature_eval": 0.0,
        },
        nn_value_weight=0.10,
        forge_dir=forge_dir,
        workers=1,
        heap_mb=2000,
        game_timeout_sec=240,
        integrity_audit=True,
    )
    assert sp_sum["natural_games"] == 1, sp_sum
    assert sp_sum["trajectories"] > 0 and sp_sum["searched_windows"] > 0, sp_sum

    # 4. Online V5 train step + reload ONNX bundle
    ds_on = load_replay_window([sp_dir], anchor_value_dirs=[corpus_dir], anchor_max_games=2)
    assert len(ds_on) > 0 and ds_on.stats()["searched"] > 0
    on_rep = train_alphazero_step(
        model=model,
        dataset=ds_on,
        train_cfg={"epochs": 2, "batch_size": 32, "lr": 5e-4, "aux_delta_weight": 0.15, "val_frac": 0.0},
        device="auto",
        seed=20261207,
    )
    assert on_rep["final"]["loss"] < 15.0
    m1_pt = tmp_path / "v5_m1.pt"
    m1_json = tmp_path / "v5_m1.json"
    model.save_bundle(m1_pt, m1_json, metadata={"iteration": 1})
    assert (tmp_path / "v5_m1_encoder.onnx").is_file()
    assert (tmp_path / "v5_m1_pointer.onnx").is_file()

