"""Multi-format Magic: The Gathering rules registry for Forge + AlphaZero.

Maps human-friendly format names (e.g., ``commander``, ``standard``, ``modern``,
``pioneer``, ``legacy``, ``vintage``, ``pauper``, ``brawl``, ``duel_commander``,
``oathbreaker``, ``tiny_leaders``) onto Forge ``GameType`` values and player counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FormatSpec:
    """Normalized format parameters consumed by self-play, Arena, and replay buffers."""

    name: str
    forge_game_type: str
    num_players: int
    starting_life: int
    has_commander: bool
    uses_commander_damage: bool
    min_deck_size: int
    description: str = ""


FORMAT_PRESETS: dict[str, FormatSpec] = {
    "commander": FormatSpec(
        name="commander",
        forge_game_type="Commander",
        num_players=4,
        starting_life=40,
        has_commander=True,
        uses_commander_damage=True,
        min_deck_size=100,
        description="4-player Commander / EDH (40 life, 21 commander damage)",
    ),
    "edh": FormatSpec(
        name="commander",
        forge_game_type="Commander",
        num_players=4,
        starting_life=40,
        has_commander=True,
        uses_commander_damage=True,
        min_deck_size=100,
        description="Alias for 4-player Commander (EDH)",
    ),
    "commander_3p": FormatSpec(
        name="commander_3p",
        forge_game_type="Commander",
        num_players=3,
        starting_life=40,
        has_commander=True,
        uses_commander_damage=True,
        min_deck_size=100,
        description="3-player Commander / EDH pod",
    ),
    "duel_commander": FormatSpec(
        name="duel_commander",
        forge_game_type="Commander",
        num_players=2,
        starting_life=40,
        has_commander=True,
        uses_commander_damage=True,
        min_deck_size=100,
        description="1v1 Commander (Forge Commander rules)",
    ),
    "constructed": FormatSpec(
        name="constructed",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 60-card Constructed (Standard / Modern / Pioneer / Legacy / Vintage / Pauper)",
    ),
    "standard": FormatSpec(
        name="standard",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Standard (60-card Constructed, 20 life)",
    ),
    "modern": FormatSpec(
        name="modern",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Modern (60-card Constructed, 20 life)",
    ),
    "pioneer": FormatSpec(
        name="pioneer",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Pioneer (60-card Constructed, 20 life)",
    ),
    "legacy": FormatSpec(
        name="legacy",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Legacy (60-card Constructed, 20 life)",
    ),
    "vintage": FormatSpec(
        name="vintage",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Vintage (60-card Constructed, 20 life)",
    ),
    "pauper": FormatSpec(
        name="pauper",
        forge_game_type="Constructed",
        num_players=2,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Pauper (60-card commons-only Constructed, 20 life)",
    ),
    "constructed_4p": FormatSpec(
        name="constructed_4p",
        forge_game_type="Constructed",
        num_players=4,
        starting_life=20,
        has_commander=False,
        uses_commander_damage=False,
        min_deck_size=60,
        description="4-player free-for-all 60-card Constructed",
    ),
    "brawl": FormatSpec(
        name="brawl",
        forge_game_type="Brawl",
        num_players=2,
        starting_life=25,
        has_commander=True,
        uses_commander_damage=False,
        min_deck_size=60,
        description="1v1 Brawl (60-card singleton + commander, 25 life)",
    ),
    "brawl_4p": FormatSpec(
        name="brawl_4p",
        forge_game_type="Brawl",
        num_players=4,
        starting_life=30,
        has_commander=True,
        uses_commander_damage=False,
        min_deck_size=60,
        description="4-player Brawl (60-card singleton + commander, 30 life)",
    ),
    "oathbreaker": FormatSpec(
        name="oathbreaker",
        forge_game_type="Oathbreaker",
        num_players=4,
        starting_life=20,
        has_commander=True,
        uses_commander_damage=False,
        min_deck_size=60,
        description="4-player Oathbreaker (Planeswalker + Signature Spell, 20 life)",
    ),
    "tiny_leaders": FormatSpec(
        name="tiny_leaders",
        forge_game_type="TinyLeaders",
        num_players=2,
        starting_life=25,
        has_commander=True,
        uses_commander_damage=False,
        min_deck_size=50,
        description="1v1 Tiny Leaders (50-card CMC<=3 commander, 25 life)",
    ),
}


def resolve_format_spec(
    cfg: dict[str, Any] | None = None,
    *,
    format_override: str | None = None,
    players_override: int | None = None,
) -> FormatSpec:
    """Resolve the active ``FormatSpec`` from config ``game`` section + CLI overrides."""
    game_cfg = (cfg or {}).get("game") or {}
    raw_fmt = str(format_override or game_cfg.get("format") or "commander").strip()
    key = raw_fmt.lower().replace("-", "_").replace(" ", "_")

    if key in FORMAT_PRESETS:
        base = FORMAT_PRESETS[key]
    else:
        # Allow direct Forge GameType names (e.g., "Constructed", "Commander", "Brawl")
        is_cmd = key in {"commander", "brawl", "oathbreaker", "tinyleaders", "tiny_leaders"}
        forge_gt = {
            "constructed": "Constructed",
            "commander": "Commander",
            "brawl": "Brawl",
            "oathbreaker": "Oathbreaker",
            "tinyleaders": "TinyLeaders",
            "tiny_leaders": "TinyLeaders",
        }.get(key, raw_fmt)
        base = FormatSpec(
            name=key,
            forge_game_type=forge_gt,
            num_players=4 if forge_gt in {"Commander", "Oathbreaker"} else 2,
            starting_life=40 if forge_gt == "Commander" else 20,
            has_commander=is_cmd,
            uses_commander_damage=(forge_gt == "Commander"),
            min_deck_size=100 if forge_gt == "Commander" else 60,
            description=f"Custom Forge format ({forge_gt})",
        )

    num_players = players_override if players_override is not None else game_cfg.get("num_players")
    if num_players is not None:
        n = int(num_players)
        if n < 2 or n > 4:
            raise ValueError(f"num_players must be in [2, 4], got {n}")
    else:
        n = base.num_players

    forge_gt = str(game_cfg.get("forge_game_type") or base.forge_game_type)
    start_life = int(game_cfg.get("starting_life") or base.starting_life)
    return FormatSpec(
        name=base.name,
        forge_game_type=forge_gt,
        num_players=n,
        starting_life=start_life,
        has_commander=bool(game_cfg.get("has_commander", base.has_commander)),
        uses_commander_damage=bool(game_cfg.get("uses_commander_damage", base.uses_commander_damage)),
        min_deck_size=int(game_cfg.get("min_deck_size", base.min_deck_size)),
        description=base.description,
    )


def list_supported_formats() -> list[FormatSpec]:
    """Return canonical built-in format presets (excluding aliases)."""
    seen: set[str] = set()
    out: list[FormatSpec] = []
    for k, spec in FORMAT_PRESETS.items():
        if spec.name in seen:
            continue
        seen.add(spec.name)
        out.append(spec)
    return out
