# `mtg-alphazero`

> **Open-source AlphaZero + Open-Loop Gumbel MCTS + Entity Transformer framework for Magic: The Gathering across any format — powered by the full Forge rules engine.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Java 17+](https://img.shields.io/badge/java-17%2B-orange.svg)](java/)

`mtg-alphazero` trains general-purpose Magic: The Gathering agents on top of the complete **34,000+ card Forge rules engine** without hardcoding card IDs or format-specific neural heads. The same architecture trains cleanly on **1v1 Constructed (Standard, Modern, Pioneer, Legacy, Vintage, Pauper)**, **4-player Commander / EDH**, **Duel Commander**, **Brawl**, **Oathbreaker**, and **Tiny Leaders**.

---

## Highlights

- **Any Format, 2–4 Players**: Native dynamic starting-life normalization (`20 / 25 / 30 / 40`), format-aware commander rules, and `seat_alive`-masked 4-seat value heads that seamlessly collapse to exact 1v1 binary win prediction in 2-player games.
- **Entity Transformer + Autoregressive Pointer (V5)**:
  - Encodes player-visible game state strictly without hidden-information leakage (44-dim global + `3×20` opponents + `64×80` visible entities with 24 core features, 24 AST ability channels, and 32-dim hybrid Oracle text embeddings).
  - Unified autoregressive pointer covers priority spells, multi-target spells, modal/Spree choices, combat attackers/blockers, and mulligans.
  - Cardsformer-style 8-dim post-action state-delta auxiliary head + 4-seat winner & elimination-rank heads with time-dependent label smoothing.
- **Open-Loop Information-Set Gumbel MCTS**:
  - Cross-combat, stack-response, and end-step lookahead search directly inside the Forge JVM via **C++ ONNX Runtime** (`java/OnnxV5Net.java`) with verified `< 1e-5` PyTorch ↔ Java numerical parity.
- **Low-RAM Streaming Replay Buffer (~5× Memory Reduction)**:
  - Streams `.jsonl` / `.jsonl.gz` self-play trajectories into compact `float16/int16` slots (~9 KB/sample), enabling 10-iteration sliding windows (~500k samples) to train comfortably on a single 12 GB RAM / T4 GPU.
- **Interactive Web Studio & Replay Inspector**:
  - Local tabletop UI (`mtg-alphazero studio`) for live AI vs Forge / AI vs AI streaming, Moxfield / Archidekt / MTGGoldfish / `.dck` custom deck import (with automatic Forge MDFC/Split resolution), MCTS principal-variation inspection, and standalone HTML replay export.
- **Scientifically Honest Paired Arena**:
  - Strictly paired opening deals with identical shuffles/hands, reporting natural vs total completion rates, Wilson 95% CIs, stratified paired-bootstrap 95% CIs, and exact McNemar p-values.

---

## Supported Formats

Run `mtg-alphazero formats` to inspect all built-in presets:

| Format Preset | Forge `GameType` | Players | Starting Life | Commander Zone | Example Config |
|---|---|:---:|:---:|:---:|---|
| `constructed` / `standard` / `modern` / `pioneer` / `legacy` / `vintage` / `pauper` | `Constructed` | 2 | 20 | No | [`configs/constructed_1v1.json`](configs/constructed_1v1.json) |
| `commander` / `edh` | `Commander` | 4 | 40 | Yes (21 cmd dmg) | [`configs/commander_4p.json`](configs/commander_4p.json) |
| `duel_commander` | `Commander` | 2 | 40 | Yes | `--format duel_commander --players 2` |
| `commander_3p` | `Commander` | 3 | 40 | Yes | `--format commander_3p --players 3` |
| `brawl` / `brawl_4p` | `Brawl` | 2 / 4 | 25 / 30 | Yes | `--format brawl` |
| `oathbreaker` | `Oathbreaker` | 4 | 20 | Yes | `--format oathbreaker` |
| `tiny_leaders` | `TinyLeaders` | 2 | 25 | Yes | `--format tiny_leaders` |
| `constructed_4p` | `Constructed` | 4 | 20 | No | `--format constructed_4p` |

---

## Quickstart (5 Minutes)

### 1. Requirements
- **Python 3.10+** (PyTorch 2.2+, NumPy 1.26+)
- **Java 17+** & **Maven 3.8+** (for building the Forge rules engine once)

### 2. Install & Build Forge Overlay
```bash
git clone https://github.com/ice-world/mtg-alphazero.git
cd mtg-alphazero
pip install -e ".[onnx,dev]"

# Clone pinned Forge, apply patch, build Maven artifacts & compile Java overlay
mtg-alphazero setup

# Check detected CPU, RAM, GPU, and recommended JVM concurrency
mtg-alphazero hw
```

### 3. Train on 1v1 Constructed (Standard / Modern / Legacy / Pauper)
Four classic 60-card starter decks (`MonoRedBurn`, `MonoGreenStompy`, `AzoriusControl`, `GolgariMidrange`) are bundled in [`decks/constructed/`](decks/constructed/):

```bash
# Quick 1-minute smoke verification (teacher -> pretrain -> AlphaZero loop)
mtg-alphazero collect-teacher --config configs/smoke_1v1.json --out-dir runs/smoke_1v1/corpus --resume
mtg-alphazero pretrain --config configs/smoke_1v1.json --corpus-dir runs/smoke_1v1/corpus --out-dir runs/smoke_1v1/pretrain
mtg-alphazero loop --config configs/smoke_1v1.json --run-dir runs/smoke_1v1/az --init-checkpoint runs/smoke_1v1/pretrain/pretrain_v5.pt --resume

# Full 1v1 Constructed training
mtg-alphazero loop --config configs/constructed_1v1.json --run-dir runs/constructed_1v1 --resume
```

### 4. Train on 4-Player Commander (EDH)
50 Commander `.dck` decks with strict `train` / `dev` / `transfer` split isolation are included in [`decks/`](decks/):

```bash
# Stage 0: collect resumable Forge teacher corpus (.jsonl.gz)
mtg-alphazero collect-teacher --config configs/commander_4p.json --out-dir runs/edh_v5/corpus --resume

# Stage 0: offline pretraining + optional Dev Arena gate vs Forge Default
mtg-alphazero pretrain --config configs/commander_4p.json --corpus-dir runs/edh_v5/corpus --out-dir runs/edh_v5/pretrain --eval-dev-vs-forge

# Stage 1-3: AlphaZero League self-play + GPU training + Dev Arena promotion
mtg-alphazero loop --config configs/commander_4p.json --run-dir runs/edh_v5/loop \
  --init-checkpoint runs/edh_v5/pretrain/pretrain_v5.pt \
  --anchor-corpus runs/edh_v5/corpus --resume
```

### 5. Paired Arena Evaluation & Live Web Studio
```bash
# Strictly paired evaluation against Forge Default on held-out decks
mtg-alphazero eval --config configs/constructed_1v1.json \
  --candidate runs/constructed_1v1/checkpoints/champion.json \
  --baseline forge --deck-split transfer --pairs-per-deck 12 \
  --out-dir runs/constructed_1v1/eval_transfer

# Launch local Web Studio (live AI tabletop, custom deck import, MCTS inspection)
mtg-alphazero studio
```

You can also train on Google Colab using [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb).

---

## Training Your Own Decks & Custom Formats

1. Export any decklist as Forge `.dck` (or paste a Moxfield / Archidekt / MTGGoldfish decklist in Web Studio).
2. Put your `.dck` files in a folder (e.g. `decks/my_modern_meta/`).
3. Copy [`configs/constructed_1v1.json`](configs/constructed_1v1.json) and edit `"game"` + `"decks"`:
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
├── configs/                # Multi-format presets (commander_4p, constructed_1v1, smoke_1v1)
├── decks/                  # 50 Commander .dck decks + decks/constructed/ 60-card starters
├── checkpoints/            # Lightweight Oracle-text SVD vocab dictionaries (no large weights)
├── java/                   # Forge JVM AlphaZero driver, Gumbel MCTS, ONNX Runtime & features
├── patches/                # Pinned upstream Forge & Anvil patches
├── notebooks/              # Google Colab training notebook
├── scripts/                # Cross-platform Web Studio launcher
├── src/mtg_alphazero/      # PyTorch V5 Transformer, streaming ReplayBuffer, Arena, CLI & Studio
├── tests/                  # PyTorch↔Java parity, training, multi-format & Web Studio tests
├── docs/                   # Architecture and design notes
├── LICENSE                 # GNU General Public License v3.0 (GPL-3.0)
└── NOTICE                  # Upstream attributions & WotC Fan Content Policy
```

---

## Testing & Verification

```bash
# Fast unit suite (multi-format, streaming replay buffer, training step, Web Studio, model parity)
pytest -q tests/test_multiformat.py tests/test_training_step.py tests/test_web_studio.py tests/test_model_parity.py

# End-to-end live Forge smoke tests (requires `mtg-alphazero setup` / `build`)
pytest -q tests/test_forge_smoke.py
```

---

## 中文简介

`mtg-alphazero` 是一个基于完整 **Forge 万智牌规则引擎（34,000+ 张牌）** 的开源 **AlphaZero + Open-Loop Gumbel MCTS + Entity Transformer** 训练框架，支持**任意万智牌赛制（2–4 人）**：

- **通用多赛制**：内置 `Standard / Modern / Pioneer / Legacy / Vintage / Pauper (1v1 60 张构筑)`、`Commander / EDH (4 人)`、`Duel Commander`、`Brawl`、`Oathbreaker`、`Tiny Leaders`，通过 `--format` / `--players` / `--deck-dir` 一键切换，无需修改网络结构。
- **低内存可复现**：流式紧凑 ReplayBuffer（约 5× 内存压缩）+ Java 侧 C++ ONNX Runtime 推理，普通消费级显卡或 Colab T4 即可训练。
- **内置本地 Web Studio**：运行 `mtg-alphazero studio`（或双击 `start_studio.bat` / `.command` / `.sh`）即可导入 Moxfield / Archidekt 自定义牌表，实时观看 AI 思考过程、胜率曲线与 MCTS 分支。

---

## License & Disclaimer

- Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full attributions to `Card-Forge/forge`, `Tyrathalis/forge`, and `Tyrathalis/anvil`.
- *mtg-alphazero is unofficial Fan Content permitted under the Wizards of the Coast Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.*
