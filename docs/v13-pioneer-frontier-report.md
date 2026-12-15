# Pioneer V13 Frontier (`v0.4.0`) — Full Training, Forensics & Zero-Shot Transfer Report

This document reports the complete 60-iteration training run and held-out generalization evaluation for **`v0.4.0` (Pioneer V13 Frontier)** in `ice-world/mtg-alphazero`, trained with **zero card-ID hardcoding, zero deck-specific logic, zero hand-crafted reward shaping, and zero hidden-information leakage**.

Machine-readable benchmark artifacts are committed in [`docs/benchmarks/v13_transfer_arena_summary.json`](benchmarks/v13_transfer_arena_summary.json) and [`docs/benchmarks/v13_dev_arenas_summary.json`](benchmarks/v13_dev_arenas_summary.json), and full checkpoints + evaluation/trajectory archives are published on [GitHub Release `v0.4.0`](https://github.com/ice-world/mtg-alphazero/releases/tag/v0.4.0).

---

## 1. Experimental Setup & Scientific Guardrails

- **Engine**: Native Rust [`phase.rs`](https://github.com/phase-rs/phase) via `rust/phase_az/` (`CUDA` dynamic-batched ONNX Runtime inference + AZR1 compressed binary trajectories).
- **Config**: [`configs/pioneer_v13_frontier.json`](../configs/pioneer_v13_frontier.json) (`60` RL iterations, dual-GPU concurrent Self-Play + MuZero Reanalyze).
- **Architecture (`v11_moe_transformer`)**:
  - 5-layer Pre-LN Entity Transformer (`hidden_dim=320`, `num_heads=8`, DeepSeek-style auxiliary-loss-free MoE `6` experts / top-2 + shared FFN), 32-step public action history, `BAAI/bge-small-en-v1.5` 32-dim INT8 dense Oracle text table.
  - Multi-head training: HL-Gauss distributional value + Brier calibration, training-only Privileged Token Oracle Critic (stripped from ONNX inference), 10-dim Opponent Hand Belief, Opponent Deck Belief, Latent World Model, and Autoregressive Multi-Target Pointer.
- **Optimization & Anti-Collapse**:
  - Pure MCTS + Reanalyze + VinePPO policy distillation (`searchless_pg_weight = 0.0`, eliminating off-policy Anti-Pass collapse).
  - Champion-Anchored symmetric KL (`ref_kl_source = "champion"`, `ref_kl_weight = 0.06`), `Muon + AdamW` optimizer, and Polyak EMA (`decay = 0.995`).
  - Dual-GPU pipeline: GPU 0 `640` Searchless + `160` 96-sim Multi-World Belief-IS Gumbel MCTS + Uncertainty-Triggered VinePPO || GPU 1 `220` 64-sim Reanalyze games (`~28 min/iter` on 2× RTX 3090 Ti).
- **Strict Zero-Overlap Deck Split (0-Leakage)**:
  - **`train` (10 decks)**: `RedDeckWins`, `IzzetPhoenix`, `RakdosDemons`, `AbzanGreasefang`, `MonoGreenDevotion`, `BorosConvoke`, `DimirControl`, `GolgariMidrange`, `MonoWhiteHumans`, `AzoriusSpirits`.
  - **`dev` (2 decks, periodic Arena gating every 4 iters)**: `SelesnyaAngels`, `GruulVehicles`.
  - **`transfer` (4 decks, NEVER touched during training, tuning, or checkpoint selection)**: `MonoBlackDemons`, `AzoriusControl`, `JundSacrifice`, `SelesnyaAuras`.

---

## 2. Held-Out `transfer` Zero-Shot Generalization (4 Completely Unseen Decks)

Evaluated **once** after Iteration 60 completed using the locked Dev champion **`champion.json` (`iter_036`)** vs **`PhaseAI (VeryHard)`** (`160-sim` Multi-World Belief-IS Gumbel MCTS, `belief_worlds=3`, `64` Swap-Sides paired deals / `128` legs, `elapsed = 2137.9s`).

### Overall Statistics
- **Complete / Planned Pairs**: **`61 / 64 (95.3%)`** (`matched_opening_hands = 64/64`, `matched_kept_hands = 17/64`)
- **Natural / Total Legs**: **`125 / 128 (97.7%)`** (only 3 timeouts: 2 `JundSacrifice`, 1 `AzoriusControl`; 0 crashes, 0 action-cap hits)
- **Head-to-Head Win Rate**: **`77 / 122 (63.1%)`**, Wilson 95% CI **`[54.3%, 71.2%]`**
- **Paired Sweeps `[2-0 / 1-1 / 0-2]`**: **`[20 / 37 / 4]`** (5.0 : 1 sweep ratio)
- **Same-Deck Win Rate (Cand vs Base)**: **`36/61 (59.0%)` vs `20/61 (32.8%)`**, Delta **`+26.2pp`**, Paired Bootstrap 95% CI **`[+13.1, +39.3]pp`**
- **Exact McNemar `p`-value**: **`p = 0.0015`**

### Per-Deck Breakdown

| Unseen Deck (Archetype) | Complete / Planned | Natural Legs | H2H Win Rate | Wilson 95% CI | Cand vs Base (Same Deck) | `[2-0 / 1-1 / 0-2]` | McNemar `p` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`MonoBlackDemons`** (Midrange) | 16/16 | 32/32 | **23/32 (71.9%)** | `[54.6%, 84.4%]` | **15/16 (93.8%)** vs 8/16 (50.0%) | **`[7 / 9 / 0]`** | **0.0156** |
| **`SelesnyaAuras`** (Aggro / Auras) | 16/16 | 32/32 | **23/32 (71.9%)** | `[54.6%, 84.4%]` | **13/16 (81.2%)** vs 6/16 (37.5%) | **`[7 / 9 / 0]`** | **0.0156** |
| **`JundSacrifice`** (Sacrifice Combo) | 14/16 | 30/32 | **18/28 (64.3%)** | `[45.8%, 79.3%]` | **7/14 (50.0%)** vs 3/14 (21.4%) | **`[5 / 8 / 1]`** | 0.2188 |
| **`AzoriusControl`** (Reactive Control) | 15/16 | 31/32 | 13/30 (43.3%) | `[27.4%, 60.8%]` | 1/15 (6.7%) vs 3/15 (20.0%) | `[1 / 11 / 3]` | 0.6250 |
| **Non-Control 3 Decks Combined** | **46/48** | **94/96** | **64/92 (69.6%)** | `[59.5%, 78.0%]` | **35/46 (76.1%)** vs 17/46 (37.0%) | **`[19 / 26 / 1]`** | **< 0.0001** |

---

## 3. Complete 15-Arena Dev Trajectory (`I04 → I60`)

Unseen Dev decks: `GruulVehicles` + `SelesnyaAngels` (`30` paired deals / `60` legs per arena vs `PhaseAI VeryHard`; `20` paired deals / `40` legs at `64-sim` vs reigning champion).

| Iter | `0-sim` Searchless H2H | `0-sim` `[2-0/1-1/0-2]` | `160-sim` vs PhaseAI H2H | `160-sim` `[2-0/1-1/0-2]` | `160-sim` McNemar `p` | `64-sim` vs Champion | Gating |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| I04 | 26/58 (44.8%) | `[1/24/4]` | **40/58 (69.0%)** | **`[11/18/0]`** | **0.0010** | 19/40 (47.5%) | Promoted |
| I08 | 27/56 (48.2%) | `[4/19/5]` | **45/60 (75.0%)** | `[16/13/1]` | **0.0003** | 19/40 (47.5%) | Promoted |
| I12 | 27/60 (45.0%) | `[3/21/6]` | **37/58 (63.8%)** | `[9/19/1]` | **0.0215** | 22/40 (55.0%) | Kept |
| I16 | **38/60 (63.3%)** | `[10/18/2]` | **38/58 (65.5%)** | `[11/16/2]` | **0.0225** | 21/40 (52.5%) | Kept |
| I20 | **39/60 (65.0%)** | `[10/19/1]` | **45/60 (75.0%)** | **`[15/15/0]`** | **0.0001** | 18/40 (45.0%) | Promoted |
| I24 | 29/60 (48.3%) | `[4/21/5]` | **40/60 (66.7%)** | **`[10/20/0]`** | **0.0020** | 26/40 (65.0%) | Kept |
| I28 | 30/60 (50.0%) | `[5/20/5]` | **41/60 (68.3%)** | **`[11/19/0]`** | **0.0010** | 20/40 (50.0%) | Kept |
| I32 | 27/58 (46.6%) | `[4/19/6]` | **37/58 (63.8%)** | `[9/19/1]` | **0.0215** | 20/38 (52.6%) | Kept |
| **I36** | **42/60 (70.0%)** | **`[12/18/0]`** (`p=0.0005`) | **45/60 (75.0%)** | `[16/13/1]` | **0.0003** | 16/40 (40.0%) | **Final Champion** |
| I40 | 29/54 (53.7%) | `[5/19/3]` | **41/60 (68.3%)** | `[12/17/1]` | **0.0034** | 17/38 (44.7%) | Kept `iter_036` |
| I44 | **37/60 (61.7%)** | `[10/17/3]` | **43/60 (71.7%)** | **`[13/17/0]`** | **0.0002** | 21/40 (52.5%) | Kept `iter_036` |
| I48 | 27/58 (46.6%) | `[3/21/5]` | **38/58 (65.5%)** | **`[9/20/0]`** | **0.0039** | 13/38 (34.2%) | Kept `iter_036` |
| I52 | **34/54 (63.0%)** | `[10/14/3]` | **39/60 (65.0%)** | `[11/17/2]` | **0.0225** | 23/40 (57.5%) | Kept `iter_036` |
| I56 | **36/60 (60.0%)** | `[7/22/1]` | **40/58 (69.0%)** | **`[11/18/0]`** | **0.0010** | 21/40 (52.5%) | Kept `iter_036` |
| I60 | **33/58 (56.9%)** | `[5/23/1]` | **39/60 (65.0%)** | `[11/17/2]` | **0.0225** | 20/40 (50.0%) | Kept `iter_036` |
| **Total** | **481/876 (54.9%)** | **`[93 / 295 / 50]`** | **608/888 (68.5%)** | **`[175 / 258 / 11]`** | **15/15 `p<=0.0225`** | — | — |

Peak training validation metrics across the 60-iteration run:
- `val_seat_win_acc`: **`83.07%`** (`iter_050`), `val_loss = 0.3848`, `val_brier = 0.1187`, `v_gap = +0.940`, `oracle_acc = 83.5%`
- `mcts_top1_acc`: **`71.11%`** (`iter_053`), `belief_acc`: **`89.6%`**, `moe_ent`: **`0.991–0.994`** (healthy expert balance across all 60 iterations)

---

## 4. Honest Deep Forensics: Combo (`IzzetPhoenix`) & Reactive Control (`DimirControl`)

Audited directly from full AZR1 binary trajectories across `Iter 50 → Iter 58` (`1,144` Phoenix seats, `1,305` DimirControl seats, plus Reanalyze searched trajectories):

### `IzzetPhoenix` (Graveyard Spell-Velocity Combo)
- **Major breakthroughs vs V11**:
  - Accurate `GY → BF` return rate: **`10.2% → 35.6%`** (**`47.6%`** in MCTS self-play, **`43.6%`** in `I58` Reanalyze).
  - Return-to-hardcast ratio: **`1 : 7.62 → 1 : 1.33`** (`1 : 1.08` in `I57` and `I58-RE`).
  - Proactive Phoenix discard rate: **`52.1%`** (`choice` vs `27.3%` random) and **`47.3%`** (`tax` vs `27.8%` random; Reanalyze `62.5% / 66.7%`), eliminating V11's `1.9%` discard avoidance.
  - Own-main empty-stack non-draw instant rate held cleanly at **`9.6%–10.9%`** (vs V11's `54.2%` collapse).
  - Non-mirror win rate conditioned on returns: **0 returns `23.7%` (97/409)** → **1 return `50.7%` (34/67)** → **≥2 returns `60.3%` (35/58)** (`I56–58`: **`68.8%`**); vs `PhaseAI` **`56.8%`** (`I58`: **`76.9%`**).
- **Honest remaining gaps**:
  - Overall strict non-mirror self-play WR plateaued at **`31.1%` (166/534)** (`MCTS 37.8%` vs `SL 29.2%`), pulled down by BO1 fast aggro matchups (`RedDeckWins 5.6%`, `BorosConvoke 8.6%`) and slightly slow first-return tempo (`mean 1st gT = 12.9`, `gT <= 6` golden returns `3.5%`).

### `DimirControl` (Pure Reactive Control)
- **Major breakthroughs vs V11**:
  - Strict non-mirror WR climbed from `9%–17%` (V11) to **`23.4%` (144/616)** overall, and **`32.0%` (`I56–58`: `38.2%`, `I58`: `45.5%`)** under MCTS.
  - Late-game dominance emerged cleanly: `gT 21–30: 46.1%`, **`gT > 30: 63.6%`** (`I56–58`: **`70.8%`**).
  - Searched Reanalyze (`I56–58`, `n=148`) displays textbook control discipline: **self-counter `1.1%` (2/189)**, **counter opponent spell `92.3%` (searched)**, **own-main hold-up pass `63.2%`**, and **≥2-creature board wipes `36.9%`**.
- **Honest remaining gaps (directly explaining `AzoriusControl` 43.3% on `transfer`)**:
  - Searchless (`0-sim`) policy still lags searched MCTS (`21.1%` vs `38.2%` recent MCTS), retaining **`38.1%`** empty-board wipes (`0` opp creatures), **`70.8%`** land-drop rate, **`55.3%`** own-main hold-up pass, and **`5.6%`** residual self-counter rate.
  - Code-level diagnosis for future V14 work: Reanalyze's fixed first-come `max_searches_per_game = 16` cap exhausts its budget in early turns of 120-step control games, low-entropy "confident blunders" bypass uncertainty-triggered search, and locking `ref_kl_source = "champion"` for 24 straight iterations constrained late-stage policy departure from `iter_036`.

---

## 5. Additional Open-Source Engineering Milestones Included in `v0.4.0`

- **25 Verified Pioneer Metagame Decks (`decks/pioneer/`)**: Added 9 live-verified MTGGoldfish Pioneer archetypes (`TemurLessons`, `BantScapeshift`, `DimirAggro`, `GrixisCreativity`, `BorosBurn`, `GruulProwess`, `SelesnyaCompany`, `FiveColorLegends`, `IzzetEnsoul`) audited for 0 unimplemented cards and 0 timeouts under live CUDA evaluation.
- **Rules & Stability Fixes**:
  - `patches/phase_deadly_cover_up_resolution_target.patch`: fixes resolution-timed Collect Evidence graveyard exile so `Deadly Cover-Up` casts cleanly on empty graveyards.
  - Dual-layer combinatorial choice cap (`rust/phase_az/src/combat_candidates.rs` cap `64` on non-priority choices + `src/mtg_alphazero/replay_buffer.py` cap `128`) preventing VRAM blowups on `SearchChoice` power-set menus.
  - Deterministic PyTorch CUDA cache release between training and Rust `phase-az` workers (30 straight iterations with zero VRAM leakage) and non-blocking async GitHub Release uploads.
