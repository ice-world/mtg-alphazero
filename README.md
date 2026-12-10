# `mtg-alphazero`

> **Open-source AlphaZero + Open-Loop Belief-IS Gumbel MCTS + Entity Transformer framework for Magic: The Gathering across any format — powered by the full Forge rules engine.**

[![Release: v0.3.0 (V8.2 Frontier)](https://img.shields.io/badge/Release-v0.3.0%20(V8.2%20Frontier)-brightgreen.svg)](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.3.0)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Java 17+](https://img.shields.io/badge/java-17%2B-orange.svg)](java/)

`mtg-alphazero` trains general-purpose Magic: The Gathering agents on top of the complete **34,000+ card Forge rules engine** without hardcoding card IDs or format-specific neural heads. The same architecture trains cleanly on **1v1 Constructed (Standard, Modern, Pioneer, Legacy, Vintage, Pauper)**, **4-player Commander / EDH**, **Duel Commander**, **Brawl**, **Oathbreaker**, and **Tiny Leaders**.

---

## Pretrained Public Weights (`v0.3.0` — V8.2 Frontier Commander)

Ready-to-run **V8.2 Frontier (`iter_020`)** 4-player Commander weights are published on the [**`v0.3.0` GitHub Release**](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.3.0):

| Asset | Purpose | Format |
|---|---|---|
| `champion_v8_onnx.zip` | Ready-to-run JVM inference bundle (`champion.json`, `champion_encoder.onnx`, `champion_pointer.onnx`) | ONNX Runtime (CPU/JVM) |
| `oracle_text_dense32_int8.bin` | 32-dim INT8 dense Oracle-text lookup table for all 34,000+ Forge cards (place in `checkpoints/`) | Binary (`MTGD32V1`) |
| `champion.pt` | Full PyTorch checkpoint (includes Suphx Oracle Critic weights for fine-tuning / resuming RL) | PyTorch `.pt` |
| `SHA256SUMS.txt` | Cryptographic checksums for all release artifacts | SHA-256 |

### Download & Run in 60 Seconds
```bash
# 1. Install & build the Forge Java overlay once
git clone https://github.com/ice-world/mtg-alphazero.git
cd mtg-alphazero
pip install -e ".[onnx,dev]"
mtg-alphazero setup

# 2. Download public V8.2 weights + dense Oracle text table (or let `mtg-alphazero studio` auto-sync!)
mkdir -p checkpoints weights/v8.2
curl -L -o checkpoints/oracle_text_dense32_int8.bin \
  https://github.com/ice-world/mtg-alphazero/releases/download/v0.3.0/oracle_text_dense32_int8.bin
curl -L -o weights/v8.2/champion_v8_onnx.zip \
  https://github.com/ice-world/mtg-alphazero/releases/download/v0.3.0/champion_v8_onnx.zip
unzip -o weights/v8.2/champion_v8_onnx.zip -d weights/v8.2/

# 3. Launch Local Web Studio (auto-syncs v0.3.0 weights & imports Moxfield/Archidekt decks)
mtg-alphazero studio

# 4. Or run paired blind evaluation on held-out Commander decks vs Forge Default
mtg-alphazero eval --config configs/v8.json \
  --candidate weights/v8.2/champion.json --baseline forge \
  --deck-split transfer --pairs-per-deck 8 --nn-value-weight 0.30 \
  --out-dir runs/eval_v8_transfer
```

---

## V8.2 Frontier Benchmarks (Strictly Paired Blind Evaluation vs Forge Default)

Evaluated with **identical opening hands and deck shuffles** (`nn_value_weight = 0.30`, zero training/tuning overlap with any eval deck or commander):

| Held-Out Split | Planned / Complete Pairs | Matched Hands (Open / Kept) | V8.2 Frontier Win Rate (Wilson 95% CI) | Forge Default Win Rate (Wilson 95% CI) | Paired Delta (Stratified Boot 95% CI) | Discordant (V8.2 / Forge) | Exact McNemar `p` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`transfer` (4 unseen WotC precons)** | 32 / 27 (84.4%) | 30/32 / 30/32 | **10/27 (37.0%)** `[21.5%, 55.8%]` | 7/27 (25.9%) `[13.2%, 44.7%]` | **+11.1pp** `[-7.4, +29.6]pp` | 5 vs 2 | 0.4531 |
| **Zero-Shot OOD (`Brenard_Moxfield`)** | 12 / 12 (100%) | 12/12 / 12/12 | **3/12 (25.0%)** `[8.9%, 53.2%]` | 0/12 (0.0%) `[0.0%, 24.3%]` | **+25.0pp** `[0.0, +50.0]pp` | 3 vs 0 | 0.2500 |
| **Combined All Unseen (5 decks)** | **44 / 39 (88.6%)** | **42/44 / 42/44** | **13/39 (33.3%)** `[20.6%, 49.0%]` | **7/39 (17.9%)** `[9.0%, 32.7%]` | **+15.4pp** **`[+2.6, +30.8]pp`** | **8 vs 2** | **0.1094** |

- Per-deck `transfer` breakdown: `VampiricBloodlust` **85.7% vs 57.1%** (+28.6pp, 6/7 vs 4/7), `MercilessRage` **33.3% vs 16.7%** (+16.7pp, 2/6 vs 1/6), `FacelessMenace` **12.5% vs 0.0%** (+12.5pp, 1/8 vs 0/8), `AdaptiveEnchantment` 16.7% vs 33.3% (-16.7pp, 1/6 vs 2/6).
- Final `iter_020` held-out validation metrics: `val_belief_acc = 85.23%` (6-dim opponent hand belief), `ar_top1_acc = 82.19%`, `val_seat_win_acc = 51.33%` (`val_v_gap = +0.4534`, `val_value_loss = 1.0552`), `mcts_kl = 0.2795`, `entropy = 1.0414`.
- All 30+ `train`, 4 `dev`, and 4 `transfer` Commander decks have verified **0 deck and 0 commander overlap** (`tests/test_v8_upgrades.py`).

---

## Highlights (What's New in `v0.3.0` / V8.2 Frontier)

- **Any Format, 2–4 Players**: Native dynamic starting-life normalization (`20 / 25 / 30 / 40`), format-aware commander rules, multi-format `BeliefDeterminizer` & public history tracking, and `seat_alive`-masked 4-seat value heads that seamlessly collapse to exact 1v1 binary win prediction in 2-player games.
- **Entity Transformer + Autoregressive Pointer + 6-Dim Belief Head (V8.2)**:
  - Encodes strictly player-visible game state with zero hidden-information leakage (44-dim global + `3×26` public opponent state & turn-behavior clues + `64×80` visible entities with 24 core features, 24 AST ability channels, and 32-dim hybrid Oracle text embeddings).
  - Unified autoregressive pointer covers priority spells, multi-target spells, modal/Spree choices, and combat attackers/blockers.
  - **6-Dim Opponent Hand Belief Head** predicts `[counterspell, board_wipe, instant_removal, combat_trick_or_flash, combo_or_wincon, flood_or_screw]` purely from public information.
  - **Suphx-Style Privileged Oracle Critic (Training-Only)**: Uses exact hidden hands strictly inside PyTorch offline training to denoise `Retrace(λ)` TD + AWR advantage targets and distill into the public value head — completely stripped from ONNX inference (`tests/test_v8_upgrades.py` static leakage audit).
- **Open-Loop Belief-IS Gumbel MCTS**:
  - **BeliefDeterminizer (`java/BeliefDeterminizer.java`)**: Determinizes hidden opponent hands inside simulation copies using the NN's public belief probabilities, color identity, and open mana (never inspecting real hidden cards).
  - **Root Min-Max `sigma(Q)` Scaling + Closed-Loop `gumbel_c_scale` Controller**: Prevents late-stage MCTS bootstrap stagnation while preserving exact policy improvement signal.
  - **Crackback Combat & Multi-Opponent Stack Lookahead**: Evaluates opponent crackback combat and multi-seat instant responses directly inside the Forge JVM via **C++ ONNX Runtime** (`java/OnnxV5Net.java`) with verified `< 1e-5` PyTorch ↔ Java numerical parity.
  - **Playout Cap Randomization + PFSP League + Cross-Stage Value Gate**: Entropy-gated fast/full MCTS caps, AlphaStar-style Prioritized Fictitious Self-Play, and sliding-window value-gate protection.
- **Low-RAM Streaming Replay Buffer (~5× Memory Reduction)**:
  - Streams `.jsonl` / `.jsonl.gz` trajectories into compact `float16/int16` slots (~9 KB/sample), enabling 6–10 iteration sliding windows to train comfortably on a single 12 GB RAM / T4 GPU.
- **Interactive Web Studio & Replay Inspector**:
  - Local tabletop UI (`mtg-alphazero studio`) for live AI vs Forge / AI vs AI streaming, auto-syncing `v0.3.0` weights + dense Oracle embeddings from GitHub Releases, Moxfield / Archidekt / MTGGoldfish / `.dck` custom deck import, MCTS PV inspection, and standalone HTML replay export.

---

## Supported Formats

Run `mtg-alphazero formats` to inspect all built-in presets:

| Format Preset | Forge `GameType` | Players | Starting Life | Commander Zone | Example Config |
|---|---|:---:|:---:|:---:|---|
| `constructed` / `standard` / `modern` / `pioneer` / `legacy` / `vintage` / `pauper` | `Constructed` | 2 | 20 | No | [`configs/constructed_1v1.json`](configs/constructed_1v1.json) |
| `commander` / `edh` | `Commander` | 4 | 40 | Yes (21 cmd dmg) | [`configs/commander_4p.json`](configs/commander_4p.json) / [`configs/v8.json`](configs/v8.json) |
| `duel_commander` | `Commander` | 2 | 40 | Yes | `--format duel_commander --players 2` |
| `commander_3p` | `Commander` | 3 | 40 | Yes | `--format commander_3p --players 3` |
| `brawl` / `brawl_4p` | `Brawl` | 2 / 4 | 25 / 30 | Yes | `--format brawl` |
| `oathbreaker` | `Oathbreaker` | 4 | 20 | Yes | `--format oathbreaker` |
| `tiny_leaders` | `TinyLeaders` | 2 | 25 | Yes | `--format tiny_leaders` |
| `constructed_4p` | `Constructed` | 4 | 20 | No | `--format constructed_4p` |

---

## Training From Scratch or Fine-Tuning

### 1. Requirements
- **Python 3.10+** (PyTorch 2.2+, NumPy 1.26+)
- **Java 17+** & **Maven 3.8+** (for building the Forge rules engine once)

### 2. Train on 1v1 Constructed (Standard / Modern / Legacy / Pauper)
Four classic 60-card starter decks (`MonoRedBurn`, `MonoGreenStompy`, `AzoriusControl`, `GolgariMidrange`) are bundled in [`decks/constructed/`](decks/constructed/):

```bash
# Quick 1-minute smoke verification (teacher -> pretrain -> AlphaZero loop)
mtg-alphazero collect-teacher --config configs/smoke_1v1.json --out-dir runs/smoke_1v1/corpus --resume
mtg-alphazero pretrain --config configs/smoke_1v1.json --corpus-dir runs/smoke_1v1/corpus --out-dir runs/smoke_1v1/pretrain
mtg-alphazero loop --config configs/smoke_1v1.json --run-dir runs/smoke_1v1/az --init-checkpoint runs/smoke_1v1/pretrain/pretrain_v5.pt --resume

# Full 1v1 Constructed training
mtg-alphazero loop --config configs/constructed_1v1.json --run-dir runs/constructed_1v1 --resume
```

### 3. Train on 4-Player Commander (EDH — V8.2 Frontier)
50 Commander `.dck` decks with strict `train` / `dev` / `transfer` split isolation are included in [`decks/`](decks/):

```bash
# Stage 0: collect resumable Forge teacher corpus (.jsonl.gz) with V8 6-dim belief + 26-dim opp clues
mtg-alphazero collect-teacher --config configs/v8.json --out-dir runs/edh_v8/corpus --resume

# Stage 0: offline pretraining (BC + Value + Belief + Oracle Critic + AR Pointer) + Dev Arena gate
mtg-alphazero pretrain --config configs/v8.json --corpus-dir runs/edh_v8/corpus --out-dir runs/edh_v8/pretrain --eval-dev-vs-forge

# Stage 1-3: V8.2 Belief-IS-MCTS + PFSP League self-play -> GPU training -> Dev Arena
mtg-alphazero loop --config configs/v8.json --run-dir runs/edh_v8/loop \
  --init-checkpoint runs/edh_v8/pretrain/pretrain_v8.pt \
  --anchor-corpus runs/edh_v8/corpus --resume
```

Or fine-tune directly from our published `champion.pt` (`v0.3.0` Release) with `--init-checkpoint weights/v8.2/champion.pt`!

You can also train on Google Colab using [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb).

---

## Training Your Own Decks & Custom Formats

1. Export any decklist as Forge `.dck` (or paste a Moxfield / Archidekt / MTGGoldfish decklist in Web Studio).
2. Put your `.dck` files in a folder (e.g. `decks/my_modern_meta/`).
3. Copy [`configs/constructed_1v1.json`](configs/constructed_1v1.json) (or [`configs/v8.json`](configs/v8.json)) and edit `"game"` + `"decks"`:
   ```json
   "game": { "format": "modern", "num_players": 2 },
   "decks": {
     "deck_dir": "decks/my_modern_meta",
     "train": ["DeckA", "DeckB", "DeckC", "DeckD"],
     "dev": ["DeckA", "DeckB"],
     "transfer": ["DeckC", "DeckD"]
   }
   ```
4. Override any format on the fly from the CLI with `--format`, `--players`, and `--deck-dir`:
   ```bash
   mtg-alphazero selfplay --config configs/constructed_1v1.json --format brawl --players 2 --deck-dir decks/my_brawl --run-dir runs/brawl --iter 1
   ```

---

## Repository Structure

```text
mtg-alphazero/
├── configs/                # Multi-format & V8.2 Frontier presets (v8, commander_4p, constructed_1v1, smoke_1v1)
├── decks/                  # 50 Commander .dck decks + decks/constructed/ 60-card starters
├── checkpoints/            # Lightweight Oracle-text SVD vocab dictionaries (large weights on GitHub Releases)
├── java/                   # Forge JVM AlphaZero driver, BeliefDeterminizer, Gumbel MCTS, ONNX Runtime & features
├── patches/                # Pinned upstream Forge & Anvil patches
├── notebooks/              # Google Colab training notebook
├── scripts/                # Cross-platform Web Studio launcher
├── src/mtg_alphazero/      # PyTorch V8.2 Transformer, Suphx Oracle Critic, streaming ReplayBuffer, Arena, CLI & Studio
├── tests/                  # PyTorch↔Java parity, V8.2 upgrades, leakage audit, multi-format & Web Studio tests
├── docs/                   # Architecture and design notes
├── LICENSE                 # GNU General Public License v3.0 (GPL-3.0)
└── NOTICE                  # Upstream attributions & WotC Fan Content Policy
```

---

## Testing & Verification

```bash
# Full fast unit suite (multi-format, V8.2 upgrades & leakage audit, streaming replay buffer, training step, Web Studio, ONNX parity)
pytest -q tests/test_multiformat.py tests/test_training_step.py tests/test_web_studio.py tests/test_model_parity.py tests/test_v8_upgrades.py

# End-to-end live Forge smoke tests (requires `mtg-alphazero setup` / `build`)
pytest -q tests/test_forge_smoke.py
```

---

## 中文简介

`mtg-alphazero` 是一个基于完整 **Forge 万智牌规则引擎（34,000+ 张牌）** 的开源 **AlphaZero + Open-Loop Belief-IS Gumbel MCTS + Entity Transformer** 训练框架，支持**任意万智牌赛制（2–4 人）**，现已发布 **`v0.3.0`（V8.2 Frontier）** 开源代码与 **4 人指挥官预训练公开权重**：

- **V8.2 Frontier 核心升级**：新增 6 维对手手牌信念头 + 公共信息 `BeliefDeterminizer` 隐信息决定化、训练期特权 `Suphx Oracle Critic`（推理期零泄漏）、根节点 Min-Max `sigma(Q)` 自适应 Gumbel 缩放、反打战斗（Crackback）与多对手堆叠前瞻、PFSP 对手池与防错杀跨阶段价值门控。
- **严格同手牌盲测表现（vs Forge Default）**：在 5 套从未参与训练与调参的未见套牌（4 套官方 `transfer` 预组 + 零样本 Moxfield 自组 `Brenard_Moxfield`）上达成 **33.3% vs 17.9%（+15.4pp，分层配对 Bootstrap 95% CI `[+2.6, +30.8]pp` 严格大于 0）**。
- **开箱即用**：下载 [`v0.3.0` Release](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.3.0) 中的 `champion_v8_onnx.zip` 与 `oracle_text_dense32_int8.bin`（或直接运行 `mtg-alphazero studio` 自动同步），即可在本地桌面 Web Studio 中导入 Moxfield / Archidekt 牌表实时对弈与复盘。

---

## License & Disclaimer

- Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full attributions to `Card-Forge/forge`, `Tyrathalis/forge`, and `Tyrathalis/anvil`.
- *mtg-alphazero is unofficial Fan Content permitted under the Wizards of the Coast Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.*
