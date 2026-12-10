# Historical Baseline Summary (from `D:\code\MTG`, Nov–Dec 2026)

This document preserves the verified reference benchmarks collected before migrating to the AlphaZero + MCTS architecture in `mtg-alphazero`.

| Experiment | Method | Games / Eval Pool | Result | Key Takeaway |
|---|---|---|---|---|
| `edh-driver` (2026-12-01) | 25-param linear REINFORCE (no MCTS) | 720 train; 96 pairs on 4 dev decks vs Forge Default | 17/96 vs 20/96 (-3.1 pp, conservative 95% CI [-30.8, +24.6]) | Clean end-to-end 4-player Commander driver with exact hand/seed pairing |
| `edh-mcts` (2026-12-01) | Main-phase-only MCTS on frozen 25-param weights | 24 pairs (16 Godo, 4 Draconic, 4 Token) | 4/24 vs 5/24 (-4.17 pp) | Main-phase-only lookahead missed extra-combat combo value |
| `edh-combat-mcts/paired-01` (2026-12-01) | **Cross-combat MCTS** (main + up to 2 combats) | 16 three-arm groups on GodoHelm | **5/16** vs 2/16 (off) & 2/16 (main-only), **+18.75 pp** | Cross-combat search unlocked extra-combat combo sequences |
| `edh-combat-mcts/multideck-long-01` (2026-12-02) | 12-batch SPSA (288 games) + cross-combat MCTS | 74 complete pairs on 4 dev decks | 11/74 vs 15/74 (p=0.454) | Decision review identified land color/tapped blindness + delegation drift |
| `edh-combat-mcts/transfer-20261202-01` (2026-12-02) | 6-batch SPSA (144 games) | 48 pairs on 4 unseen decks (Arahbo/Saheeli/Ghired/Meren) | 7/48 vs 3/48 (+8.3 pp, p=0.289) | Positive signal within wide CI |
| `edh-combat-mcts/transfer-balanced-01` & `familiar-eval-01` (2026-12-02) | 20-batch SPSA (960 games) | 96 pairs on 4 unseen decks + 96 pairs on 6 train decks | Unseen: 17/96 vs 18/96 (-1.0 pp, p=1.000); Train: 17/96 vs 19/96 (-2.1 pp, p=0.815) | SPSA on 25 flat linear weights plateaued → motivated AlphaZero policy distillation + neural state-action representation |
| **`v8.2-frontier` (`v0.3.0`, 2026-12-10)** | **V8.2 Entity Transformer + Belief-IS Gumbel MCTS + Suphx Oracle Critic (20 iters)** | 44 paired blind games on 5 unseen decks (4 `transfer` precons + zero-shot `Brenard_Moxfield`) vs Forge Default (`nn_val_w=0.30`) | **Combined unseen: 13/39 (33.3%) vs 7/39 (17.9%), +15.4 pp** (stratified paired-bootstrap 95% CI `[+2.6, +30.8]pp`, discordant 8 vs 2, McNemar `p=0.1094`); `transfer`: 10/27 vs 7/27 (+11.1 pp); `Brenard_Moxfield`: 3/12 vs 0/12 (+25.0 pp) | 6-dim opponent belief (`85.2%` val acc) + BeliefDeterminizer + Suphx Oracle Critic + root min-max `sigma(Q)` + cross-stage value brake fix delivered statistically positive generalization on completely unseen decks |

Frozen 25-parameter reference weights from `edh-driver` and `transfer-balanced-01` are preserved in `checkpoints/` for warm-start and fair A/B comparison. Pretrained V8.2 Frontier weights (`champion_v8_onnx.zip`, `oracle_text_dense32_int8.bin`, `champion.pt`) are published on GitHub Release `v0.3.0`.
