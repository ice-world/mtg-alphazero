# AlphaZero V3 + Gumbel Cross-Combat MCTS Design (`mtg-alphazero`)

## 1. Why This Architecture?
Earlier experiments in `D:\code\MTG\edh-combat-mcts` demonstrated two key facts:
1. **Cross-combat MCTS works** on complex multi-phase interactions (e.g. Godo + Helm of the Host extra combat loops: 5/16 wins vs 2/16 without cross-combat search, +18.75 pp).
2. **25-parameter SPSA perturbation plateaued** because each game only yielded 1 scalar reward bit across 25 weights and a flat linear model could not distinguish lands, seat threats, or multi-player politics.

`mtg-alphazero` V3 implements a full **4-Player Commander AlphaZero** system on top of the Forge Java rules engine with zero IPC overhead and strict `< 1e-5` PyTorch ↔ Java numerical parity.

---

## 2. Algorithm Components (V3)

### A. Visible Relational State & Action Encoding (`EdhFeatures.java` ↔ `features.py`)
Strictly player-visible state only (no hidden opponent hand contents or library order):
- **Global Self State $s_{\text{self}} \in \mathbb{R}^{28}$**:
  - `0..23`: Turn, phase flags, stack size, own life, opponent min/max life, alive opponents, hand size, lands (total/untapped/played), own vs aggregate opponent creatures & power/toughness, commander board/zone flags, graveyard size (100% backward compatible with V1).
  - `24..27`: `own_commander_casts`, `own_max_cmd_dmg_taken`, `own_nonland_mana_sources`, `own_card_advantage_vs_avg`.
- **Per-Opponent Relational Slots $O \in \mathbb{R}^{3 \times 16}$ + Alive Mask $m \in \{0,1\}^4$**:
  - Relative seats `1, 2, 3` (`(opp_seat - self_seat) % 4`) with 16 visible features per opponent: `alive`, `turn_distance`, `is_active`, `life`, `cmd_dmg_from_me`, `cmd_dmg_to_me`, `hand_size`, `lands_total`, `lands_untapped`, `power_total`, `max_creature_power`, `creature_count`, `flyer_evasion_power`, `commander_on_board`, `nonland_permanents`, `graveyard_size`. Eliminated seats are zeroed and masked in attention and value heads (`4P → 3P → 1v1`).
- **Action Vector $a_i \in \mathbb{R}^{40}$ + Target Seat $t_i \in \{-1, 0, 1, 2, 3\}$ + Ability Group $g_i$**:
  - `0..24`: Core priority & combat features (compatible with legacy 25-param warm-start).
  - `25..31`: Land quality (`enters_tapped`, `color_count`, `fixes_missing_color`, `matches_hand_pips`), spell type (`instant_or_sorcery`, `ramp_or_mana`), and `surface_is_combat`.
  - `32..39`: V3 tactical features (`is_activated_ability`, `has_sacrifice_cost`, `sac_is_token_or_blocking`, `is_mass_effect`, `is_counterspell`, `land_conditional_tapped`, `targets_threat_leader`, `avoidable_delegate`).

### B. V3 4-Seat Relational Attention Network (`AlphaZeroV3Net` ↔ `AlphaZeroNet.java`)
- **Seat Encoder + 1-Layer Pre-LN 4-Seat Multi-Head Self-Attention + FFN**: Encodes `self` + 3 shared-weight `opponent` tokens into contextualized seat embeddings $u_0, u_1, u_2, u_3 \in \mathbb{R}^{64}$ with dead-seat attention masking (strictly equivariant to opponent slot permutations).
- **Target-Seat Binding + Menu Mean-Pool Set-Context Policy Head**:
  - Each action $i$ binds its target seat embedding $u_{\text{tgt}(i)}$ (or masked table context $u_{\text{ctx}}$ if untargeted) and contrasts its action embedding $h_{a,i}$ against the legal menu mean $h_{a,i} - \bar{h}_a$:
    $$\ell_i = w_{\text{skip}}^\top a_i + \text{offset}_i + \text{MLP}\big([u_0;\, u_{\text{tgt}(i)};\, h_{a,i};\, h_{a,i} - \bar{h}_a]\big)$$
  - Supports exact warm-start from `checkpoints/baseline_25param_transfer20.json` via `skip_w[0..24]`.
- **Two-Level Hierarchical Policy (`hierarchical_log_softmax`)**:
  - Groups multi-target / multi-sacrifice variants of the same spell or activated ability under shared `group_ids`:
    $$w_{j|g} = \text{softmax}_{k \in g}(\ell_k), \quad s_{\text{grp}}(g) = \sum_{j \in g} w_{j|g} \ell_j, \quad \log P(i) = \log \text{softmax}_g(s_{\text{grp}}(g(i))) + \log \text{softmax}_{j \in g(i)}(\ell_j)$$
  - Eliminates target-count inflation and legacy `-log(N)` dilution while reducing identically to flat `log_softmax` for singleton groups.
- **Multi-Task 4-Seat Value Head + Auxiliary Heads**:
  - Predicts 4-seat win distribution $p_{\text{win}} \in \Delta^3$ (masked to alive seats) via a shared per-seat head; derives scalar MCTS value $v = 2 p_{\text{win}}(0) - 1 \in [-1, +1]$.
  - Training-only auxiliary heads predict elimination rank (4-class) and $\log(1 + \text{turns\_remaining})$ (Smooth L1) to sharpen representation learning without adding Java inference cost.

### C. Gumbel AlphaZero Cross-Combat & Block Mini-MCTS (`AlphaZeroMcts.java`)
- **Action Coverage**: Main-phase lands, spells, equips, non-mana activated abilities, single-permanent sacrifice cost choices (via hooked `AiCostDecision.visit(CostSacrifice)`), stack counterspell targeting, attack plans, and block plans.
- **Gumbel Sequential Halving + Completed Q-values**: Uses Gumbel-Top-k (`gumbel_max_actions = 8`) + Sequential Halving at 8–16 simulations to guarantee monotonic policy improvement even under tight Commander simulation budgets, outputting completed-Q target policy $\pi_{\text{MCTS}} = \text{softmax}(\log P_\theta + \sigma(\text{completedQ}))$.
- **Cross-Combat & Block Rollouts**:
  - `MAIN1`: up to 2 pre-combat priority steps → Attack → Combat Resolution (supporting extra combats like Godo + Helm).
  - `MAIN2`: up to `max_depth` sequential main-phase steps.
  - `BLOCK`: short-horizon combat-only Block Mini-MCTS (`COMBAT_DECLARE_BLOCKERS → COMBAT_END` via `PhaseHandler.searchDeclareBlockers()`).
- **Blended Leaf Evaluation**: $v_{\text{leaf}} = w_{\text{nn}} v_\theta(s_{\text{leaf}}) + (1 - w_{\text{nn}}) \tanh((\text{static}_{\text{leaf}} - \text{static}_{\text{init}})/400)$ with terminal states returning exact $\pm 1.0$.

### D. Hybrid MCTS + AWR+KL Training Objective (`train.py`)
Over a sliding replay window of natural game endings (joined per `(game_id, seat)`):
- **Searched windows**: Hierarchical Cross-Entropy to $\pi_{\text{MCTS}}$ + entropy regularization (applied strictly to searched states so unsearched states never erode `skip_w`).
- **Unsearched windows**: Advantage-Weighted Regression (AWR) weighted by $\exp(\text{clip}((z - v_{\text{old}})/\beta))$ + KL anchor to collection-time prior $p_{\text{prior}}$, giving credit assignment on instants/counterspells/off-turn blocks without policy collapse.
- **Value & Aux losses**: 4-seat winner Cross-Entropy (`winner_seat_rel`) + optional MCTS Q MSE blend + auxiliary rank CE (`0.15`) + turns-remaining Smooth L1 (`0.10`).

### E. Multi-Seat League Self-Play, De-Delegation & Paired Arena (`selfplay.py`, `cli.py`, `arena.py`)
- **Staged Multi-Seat League**:
  - Stage 1 (iters 1–4): `1× mcts(latest)` vs `3× Forge` (bootstrap).
  - Stage 2 (iters 5–12): `2× mcts(latest)` + `1× policy(past_ckpt)` + `1× Forge` (2× trajectory throughput + peer diversity).
  - Stage 3 (iters 13+): `2× mcts(latest)` + `2× sampled{40% policy(past), 30% policy(latest), 30% Forge}`.
- **Adaptive De-Delegation Curriculum**: Gently penalizes `Delegate` (`index 0`) during self-play root exploration only when `avoidable_delegate == 1.0`, `mcts_top1_acc >= 0.60`, and `avoidable_delegate > 0.25` (with automatic back-off and strictly `0.0` at Arena eval).
- **Strict Paired-Seed Arena**: Evaluates 1-seat `candidate` vs `champion` (and `Forge Default`) on `dev` decks (`continuous` or `champion` gating) with exact 4-seat opening/kept hand matching, Wilson 95% CIs, deck-stratified paired bootstrap 95% CIs, and exact McNemar p-values. `transfer` decks remain strictly held out.
