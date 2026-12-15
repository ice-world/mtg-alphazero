# `mtg-alphazero`

> **Open-source AlphaZero + Multi-World Belief-IS Gumbel MCTS + MoE Entity Transformer framework for Magic: The Gathering — supporting high-throughput Pioneer on native Rust [`phase.rs`](https://github.com/phase-rs/phase) and 2–4 player Commander / Constructed on [Forge](https://github.com/Card-Forge/forge).**

[![Release: v0.4.0 (Pioneer V13 Frontier)](https://img.shields.io/badge/Release-v0.4.0%20(Pioneer%20V13%20Frontier)-brightgreen.svg)](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.4.0)
[![Release: v0.3.0 (Commander V8.2)](https://img.shields.io/badge/Commander-v0.3.0%20(V8.2%20Frontier)-blue.svg)](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.3.0)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Rust + Java 17+](https://img.shields.io/badge/engines-Rust%20phase.rs%20%7C%20Java%20Forge-orange.svg)](rust/phase_az/)

`mtg-alphazero` trains **general-purpose Magic: The Gathering agents** with **zero card-ID hardcoding, zero deck-specific rules, zero hand-crafted reward shaping, and zero hidden-information leakage**. The repository ships two production backends sharing a single PyTorch/ONNX architecture:

1. **Native Rust `phase.rs` Bridge (`rust/phase_az/`) — Pioneer V13 Frontier (`v0.4.0`)**: CUDA-batched ONNX Runtime inference (`~2,000 games/hr`), Dual-GPU Async MuZero Reanalyze, Multi-World Regret Belief-IS Gumbel MCTS, Uncertainty-Triggered VinePPO, AZR1 compressed binary trajectories, and an interactive browser play server (`mtg-alphazero phase-play`).
2. **Java Forge Overlay (`java/`) — 4-Player Commander & Any-Format (`v0.3.0`)**: Runs on the full 34,000+ card Forge JVM engine across 4-player Commander/EDH, Brawl, Oathbreaker, and 1v1 Constructed with an integrated Local Web Studio (`mtg-alphazero studio`).

---

## Pretrained Public Models & Open Datasets

### 1. `v0.4.0` — Pioneer V13 Frontier (60-Iteration Self-Play + Held-Out Transfer Verified)

Published on [**GitHub Release `v0.4.0`**](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.4.0):

| Asset | Contents | Format |
|---|---|---|
| `champion.json`, `champion_encoder.onnx`, `champion_pointer.onnx` | V13 Champion (`iter_036`) ready for auto-download by `mtg-alphazero phase-play` | ONNX Runtime (CUDA / CPU) |
| `champion_v5_onnx.zip` | Single-file portable ONNX bundle of V13 Champion (`iter_036`) | ZIP (ONNX) |
| `champion.pt` | Full PyTorch `iter_036` checkpoint (incl. Suphx Oracle Critic & World Model for fine-tuning / RL) | PyTorch `.pt` |
| `latest.json`, `latest_encoder.onnx`, `latest_pointer.onnx`, `latest.pt` | Final `iter_060` checkpoint (ONNX + PyTorch) | ONNX + PyTorch |
| `oracle_text_dense32_int8.bin` | 32-dim INT8 dense Oracle-text lookup table (`BAAI/bge-small-en-v1.5`, place in `checkpoints/`) | Binary (`MTGD32V1`) |
| `v13_pioneer_eval_and_telemetry_data.tar.gz` | Complete structured V13 dataset: Held-Out `transfer` (`arena_summary.json` + `pairs.jsonl`), all 15 Dev Arenas (`I04–I60`), 60-iter `loop_state.json`, and per-iter `done.json` stats | JSON / JSONL archive |
| `v13_pioneer_trajectories_iter060.tar.gz` | Open research trajectory sample from `iter_060` (`800` self-play + `220` Reanalyze games in AZR1 binary format + `games_summary.jsonl`) | AZR1 `.azbin.gz` archive |
| `SHA256SUMS.txt` | Cryptographic checksums for all release artifacts | SHA-256 |

#### Play Pioneer Against V13 Frontier in Browser (Auto-Downloads `v0.4.0` Weights)
```bash
git clone https://github.com/ice-world/mtg-alphazero.git
cd mtg-alphazero
pip install -e ".[onnx,dev]"

# 1. Build native Rust `phase-az` with browser play server (clones & pins phase.rs once)
mtg-alphazero phase-setup --serve

# 2. Download the dense Oracle-text table once
mkdir -p checkpoints
curl -L -o checkpoints/oracle_text_dense32_int8.bin \
  https://github.com/ice-world/mtg-alphazero/releases/download/v0.4.0/oracle_text_dense32_int8.bin

# 3. Launch live browser Human-vs-AI / AI-vs-AI server (auto-downloads v0.4.0 champion + latest ONNX)
mtg-alphazero phase-play --mcts-sims 128 --port 9374
# Open http://127.0.0.1:9374/az
```

---

## V13 Frontier Pioneer Benchmarks (`v0.4.0`, Zero Leakage)

All evaluations use **strict Swap-Sides paired deals** (identical opening hands and shuffles played from both sides against `PhaseAI (VeryHard)`) under strict disjoint deck splits (`10 train` / `2 dev` / `4 transfer`, **0 deck overlap**). Full report: [`docs/v13-pioneer-frontier-report.md`](docs/v13-pioneer-frontier-report.md) | Machine-readable JSON: [`docs/benchmarks/`](docs/benchmarks/).

### 1. Held-Out `transfer` Zero-Shot Generalization (4 Completely Unseen Decks, 160-sim vs `PhaseAI VeryHard`)

Evaluated once after training completed on 4 decks **never used in training, hyperparameter tuning, or checkpoint selection** (`champion = iter_036`, `64` paired deals / `128` legs, `125/128 = 97.7%` natural completion):

| Unseen `transfer` Deck (Archetype) | Complete / Planned Pairs | Natural Legs | H2H Win Rate | Wilson 95% CI | Cand vs Base (Same Deck) | `[2-0 / 1-1 / 0-2]` | Exact McNemar `p` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`MonoBlackDemons`** (Midrange) | 16 / 16 | 32 / 32 | **23/32 (71.9%)** | `[54.6%, 84.4%]` | **15/16 (93.8%)** vs 8/16 (50.0%) | **`[7 / 9 / 0]`** | **0.0156** |
| **`SelesnyaAuras`** (Aggro / Auras) | 16 / 16 | 32 / 32 | **23/32 (71.9%)** | `[54.6%, 84.4%]` | **13/16 (81.2%)** vs 6/16 (37.5%) | **`[7 / 9 / 0]`** | **0.0156** |
| **`JundSacrifice`** (Sacrifice Combo) | 14 / 16 | 30 / 32 | **18/28 (64.3%)** | `[45.8%, 79.3%]` | **7/14 (50.0%)** vs 3/14 (21.4%) | **`[5 / 8 / 1]`** | 0.2188 |
| **`AzoriusControl`** (Pure Reactive Control) | 15 / 16 | 31 / 32 | 13/30 (43.3%) | `[27.4%, 60.8%]` | 1/15 (6.7%) vs 3/15 (20.0%) | `[1 / 11 / 3]` | 0.6250 |
| **All 4 Unseen `transfer` Decks** | **61 / 64** | **125 / 128** | **77/122 (63.1%)** | **`[54.3%, 71.2%]`** | **36/61 (59.0%) vs 20/61 (32.8%)** (`+26.2pp`, Boot95 `[+13.1, +39.3]pp`) | **`[20 / 37 / 4]`** | **`0.0015`** |

### 2. Full 60-Iteration Dev Arena Trajectory (`GruulVehicles` + `SelesnyaAngels`, 15 Arenas `I04 → I60`)

| Metric (Pooled Across All 15 Dev Arenas vs `PhaseAI VeryHard`) | Total H2H | Sweeps `[2-0 / 1-1 / 0-2]` | Peak Checkpoint | Significance |
|---|:---:|:---:|:---:|:---:|
| **`160-sim` Multi-World Belief-IS Gumbel MCTS** | **608 / 888 (68.5%)** | **`[175 / 258 / 11]`** (15.9:1 ratio) | `iter_036`: **45/60 (75.0%)** `p=0.0003` | **15 / 15 arenas individually `p <= 0.0225`** |
| **`0-sim` Searchless Neural Policy (Pure Network)** | **481 / 876 (54.9%)** (`I36–I60`: **58.9%**) | **`[93 / 295 / 50]`** | `iter_036`: **42/60 (70.0%)** `[12/18/0]`, `p=0.0005` | Broke V11's `<=50%` searchless ceiling |

- **Key V13 Algorithmic Highlights** (`configs/pioneer_v13_frontier.json`):
  - **Pure MCTS + Reanalyze + VinePPO Policy Distillation** (`searchless_pg_weight = 0.0`, eliminating off-policy Anti-Pass collapse completely across 60 iterations).
  - **Champion-Anchored Symmetric KL Regularization** (`ref_kl_source = "champion"`), **Muon + AdamW** optimizer with **Polyak EMA (`0.995`)**, **DeepSeek-style Auxiliary-Loss-Free MoE** (`6` experts / top-2 + shared FFN, `moe_ent ~ 0.992`).
  - **Dual-GPU Concurrent Reanalyze** (GPU 0 Hybrid Self-Play `800 games/iter` || GPU 1 MuZero Reanalyze `220 games/iter`, `100%` natural completion achieved on 3 of the final 4 iterations).
  - **Zero-Hardcoding Combo Emergence**: `IzzetPhoenix` graveyard-to-battlefield returns rose from `10.2%` (V11) to **`35.6%` (`47.6%` MCTS)**, return-to-hardcast improved from `1:7.62` to **`1:1.33`**, and non-mirror win rate jumps from `23.7%` (0 returns) to **`50.7%–68.8%`** (1+ returns).
  - **25 Verified Pioneer Metagame Decks** bundled in [`decks/pioneer/`](decks/pioneer/) (10 train + 2 dev + 4 transfer + 9 newly added live-verified MTGGoldfish Pioneer archetypes).

---

### 2. `v0.3.0` — 4-Player Commander V8.2 Frontier (Forge JVM)

Ready-to-run **V8.2 Frontier (`iter_020`)** 4-player Commander weights remain published on [**GitHub Release `v0.3.0`**](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.3.0) (`champion_v8_onnx.zip`, `champion.pt`, `oracle_text_dense32_int8.bin`, `SHA256SUMS.txt`):

```bash
# Install & build the Forge Java overlay once, then launch Local Web Studio
mtg-alphazero setup
mtg-alphazero studio
```

| Held-Out Commander Split (Blind Paired vs Forge Default) | Complete / Planned | V8.2 Frontier (Wilson 95% CI) | Forge Default (Wilson 95% CI) | Paired Delta (Boot 95% CI) |
|---|:---:|:---:|:---:|:---:|
| **`transfer` (4 unseen WotC precons)** | 27 / 32 | **10/27 (37.0%)** `[21.5%, 55.8%]` | 7/27 (25.9%) `[13.2%, 44.7%]` | **+11.1pp** `[-7.4, +29.6]pp` |
| **Zero-Shot OOD (`Brenard_Moxfield`)** | 12 / 12 | **3/12 (25.0%)** `[8.9%, 53.2%]` | 0/12 (0.0%) `[0.0%, 24.3%]` | **+25.0pp** `[0.0, +50.0]pp` |
| **Combined All Unseen (5 decks)** | **39 / 44** | **13/39 (33.3%)** `[20.6%, 49.0%]` | **7/39 (17.9%)** `[9.0%, 32.7%]` | **+15.4pp `[+2.6, +30.8]pp`** |

---

## Reproducing V13 Pioneer Training & Evaluation

### 1. Evaluate `v0.4.0` Champion on Held-Out `transfer` Decks
```bash
mkdir -p weights/v13
for f in champion.json champion_encoder.onnx champion_pointer.onnx; do
  curl -L -o "weights/v13/$f" \
    "https://github.com/ice-world/mtg-alphazero/releases/download/v0.4.0/$f"
done

mtg-alphazero phase-eval \
  --config configs/pioneer_v13_frontier.json \
  --candidate weights/v13/champion.json \
  --baseline phase_ai \
  --deck-split transfer \
  --pairs-per-deck 16 \
  --mcts-sims 160 \
  --out-dir runs/eval_v13_transfer
```

### 2. Run / Resume Pioneer V13 AlphaZero Loop (Single or Dual GPU)
```bash
# Optional: warm-start directly from published v0.4.0 champion.pt
curl -L -o weights/v13/champion.pt \
  https://github.com/ice-world/mtg-alphazero/releases/download/v0.4.0/champion.pt

mtg-alphazero phase-loop \
  --config configs/pioneer_v13_frontier.json \
  --run-dir runs/pioneer_v13 \
  --init-checkpoint weights/v13/champion.pt \
  --workers 16 --device cuda:0 --eval-transfer --resume
```

---

## Multi-Format Support (Forge JVM Backend)

Run `mtg-alphazero formats` to inspect all built-in Forge presets (`commander`, `constructed`, `standard`, `modern`, `pioneer`, `legacy`, `vintage`, `pauper`, `duel_commander`, `brawl`, `oathbreaker`, `tiny_leaders`):

```bash
# Quick 1v1 Constructed smoke test on Forge
mtg-alphazero collect-teacher --config configs/smoke_1v1.json --out-dir runs/smoke_1v1/corpus --resume
mtg-alphazero pretrain --config configs/smoke_1v1.json --corpus-dir runs/smoke_1v1/corpus --out-dir runs/smoke_1v1/pretrain
mtg-alphazero loop --config configs/smoke_1v1.json --run-dir runs/smoke_1v1/az --init-checkpoint runs/smoke_1v1/pretrain/pretrain_v5.pt --resume
```

---

## Repository Structure

```text
mtg-alphazero/
├── configs/                # Pioneer V13 Frontier, V8.2 Commander & multi-format presets
├── decks/                  # 25 verified Pioneer decks (decks/pioneer/) + 50 Commander & 60-card decks
├── rust/phase_az/          # Native Rust phase.rs bridge: Gumbel IS-MCTS, Reanalyze, CUDA ONNX & play server
├── java/                   # Forge JVM AlphaZero driver, BeliefDeterminizer, Gumbel MCTS & ONNX overlay
├── patches/                # Pinned upstream Forge, Anvil, and phase.rs rule patches
├── src/mtg_alphazero/      # PyTorch V11/V13 MoE Transformer, Muon trainer, ReplayBuffer, Arena, CLI & Studio
├── docs/                   # V13 Pioneer report, architecture notes & machine-readable benchmark JSONs
├── tests/                  # PyTorch↔Java/Rust parity, V8–V13 RL/model tests, leakage audits & Studio tests
├── scripts/                # Cross-platform Web Studio launcher
├── LICENSE                 # GNU General Public License v3.0 (GPL-3.0)
└── NOTICE                  # Upstream attributions (Forge, phase.rs, BGE) & WotC Fan Content Policy
```

---

## Testing & Verification

```bash
# Full fast Python unit suite (multi-format, V8–V13 model/RL/training, ONNX parity, Web Studio)
pytest -q tests/test_multiformat.py tests/test_training_step.py tests/test_web_studio.py \
  tests/test_model_parity.py tests/test_v11_model.py tests/test_v12_frontier.py tests/test_v13_frontier.py

# Native Rust phase_az unit tests (requires `mtg-alphazero phase-setup`)
cargo test --manifest-path rust/phase_az/Cargo.toml
```

---

## 中文简介

`mtg-alphazero` 是一个面向**万智牌通用强化学习**的开源 **AlphaZero + Multi-World Belief-IS Gumbel MCTS + MoE Entity Transformer** 框架，坚持**零卡名特判、零套牌特判、零人工奖励塑形、零隐藏信息泄漏**，现已发布两大里程碑公开模型与数据集：

- **`v0.4.0` — Pioneer V13 Frontier（原生 Rust `phase.rs` 引擎，60 轮自博弈完整收官）**：
  - **零污染 Held-Out `transfer` 终评（4 套全程未见卡组，160-sim vs `PhaseAI VeryHard`）**：**`77/122 (63.1%)`**，Wilson 95% CI `[54.3%, 71.2%]`，`[2-0: 20, 1-1: 37, 0-2: 4]`，精确 McNemar **`p = 0.0015`**；其中 `MonoBlackDemons` (`71.9%`)、`SelesnyaAuras` (`71.9%`) 双双零被横扫，`JundSacrifice` 达 `64.3%`。
  - **全程 15 轮 Dev Arena（`I04–I60`）**：`160-sim` 连续 **15/15 轮统计显著击败 PhaseAI**（合计 **`608/888 = 68.5%`**，`[175/258/11]`）；`0-sim` 纯神经网络直出彻底打破旧版 50% 天花板（后半程均胜 **`58.9%`**，卫冕冠军 `iter_036` 单轮高达 **`70.0%` 零被横扫**）。
  - **完整模型与数据集公开**：[`v0.4.0` Release](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.4.0) 提供卫冕冠军 `iter_036` 与收官 `iter_060` 的 ONNX/PyTorch 权重、Oracle 稠密文本表、全部 15 轮 Dev + `transfer` 评测数据以及 `iter_060` 自博弈/Reanalyze 二进制轨迹样本；运行 `mtg-alphazero phase-play` 即可自动拉取模型并在浏览器直接与 V13 对弈。
- **`v0.3.0` — 4 人指挥官 V8.2 Frontier（Forge JVM 引擎）**：在 5 套未见指挥官套牌上达成 **`33.3% vs 17.9% (+15.4pp)`**，运行 `mtg-alphazero studio` 可一键试玩并导入 Moxfield / Archidekt 牌表。

---

## License & Disclaimer

- Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full attributions to `Card-Forge/forge`, `Tyrathalis/forge`, `Tyrathalis/anvil`, `phase-rs/phase`, and `BAAI/bge-small-en-v1.5`.
- *mtg-alphazero is unofficial Fan Content permitted under the Wizards of the Coast Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.*
