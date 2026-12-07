# Contributing to `mtg-alphazero`

Thank you for your interest in contributing! `mtg-alphazero` is an open-source research and engineering platform for training AlphaZero-style agents across **any Magic: The Gathering format** (1v1 Constructed, 4-player Commander/EDH, Brawl, Oathbreaker, Tiny Leaders, and custom formats).

## Core Engineering Invariants

To preserve scientific validity and runtime parity across all pull requests, please follow these rules:

1. **PyTorch ↔ Java / ONNX Numerical Parity**:
   - Any model architecture change in `src/mtg_alphazero/model.py` must remain numerically aligned with `java/AlphaZeroNet.java` and `java/OnnxV5Net.java` (`max abs diff < 1e-5` in `pytest tests/test_model_parity.py`).
   - Any feature index change in `java/EdhFeatures.java` must match `src/mtg_alphazero/features.py`.
2. **Strict Hidden-Information Discipline**:
   - Feature encoders (`EdhFeatures.java`) must **only** inspect player-visible state (own hand, public battlefield/stack/graveyard/exile/command zones, life totals, public commander identity). Never read opponents' hidden hands or unknown library order.
3. **Strict Deck Split Isolation**:
   - Evaluation splits (`dev` and `transfer`) must have zero overlap with `train` decks when publishing benchmarks.
4. **Honest Evaluation Reporting**:
   - Never silently drop timeout/clock/errored games. Always report `complete_pairs / planned_pairs`, matched opening & kept hands, Wilson / stratified bootstrap 95% confidence intervals, and exact McNemar p-values.
5. **Keep Git Clean**:
   - Do not commit `.runtime/`, `runs/`, `java/classes/`, `java/generated/`, `*.pt`, `*.onnx`, `*.jsonl`, or `*.jsonl.gz` files.

## Adding a New Format or Deck Pool

1. Place `.dck` decklists under `decks/<your_format>/` (or import directly from Moxfield / Archidekt / MTGGoldfish via `mtg-alphazero studio`).
2. Add a config under `configs/<your_format>.json` with:
   ```json
   "game": {
     "format": "modern",
     "num_players": 2,
     "starting_life": 20,
     "has_commander": false,
     "uses_commander_damage": false
   },
   "decks": {
     "deck_dir": "decks/constructed",
     "train": ["DeckA", "DeckB", "DeckC", "DeckD"],
     "dev": ["DeckA", "DeckC"],
     "transfer": ["DeckB", "DeckD"]
   }
   ```
3. Run the unit test suite before opening a PR:
   ```bash
   pip install -e ".[dev,onnx]"
   pytest -q
   ```

## License

By contributing, you agree that your contributions will be licensed under the **GNU General Public License v3.0 (GPL-3.0-or-later)** as described in [`LICENSE`](LICENSE).
