"""Commander deck catalog, universal decklist parser (Moxfield/MTGO/Arena/Archidekt/.dck), and Forge staging."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from .forge_env import (
    JAVA_DIR,
    REPO_ROOT,
    forge_java_base_cmd,
    forge_worker_env,
    resolve_forge_dir,
    resolve_forge_worker_cwd,
)

DEFAULT_CUSTOM_DECKS_DIR = REPO_ROOT / ".runtime" / "studio_decks"

BASIC_AND_UNLIMITED_CARDS = {
    "plains", "island", "swamp", "mountain", "forest", "wastes",
    "snow-covered plains", "snow-covered island", "snow-covered swamp",
    "snow-covered mountain", "snow-covered forest",
    "relentless rats", "shadowborn apostle", "rat colony",
    "persistent petitioners", "dragon's approach", "slime against humanity",
    "hare apparent", "tempest hawk", "nazgul", "nazgûl", "seven dwarves",
}

_SET_CODE_TAIL_RE = re.compile(r"\s+\([A-Za-z0-9]{2,6}\)(?:\s+[A-Za-z0-9★\-]+)?(?:\s+\*[A-Za-z]+\*)*\s*$")
_BRACKET_TAG_RE = re.compile(r"\s*\[[^\]]*\]\s*$")
_CARET_TAG_RE = re.compile(r"\s*\^[^^]*\^\s*")
_FOIL_MARK_RE = re.compile(r"\s+\*(?:F|E|A|CMDR)\*\s*$", re.IGNORECASE)
_QTY_LINE_RE = re.compile(r"^(?:SB:\s*)?(\d+)\s*[xX]?\s+(.+?)\s*$")
_FORGE_MULTIFACE_CACHE: dict[tuple[str, str], str] = {}


def _forge_card_slug(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    s = s.replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _find_forge_cardsfolder(forge_dir: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if forge_dir is not None:
        candidates.append(Path(forge_dir))
    else:
        try:
            candidates.append(resolve_forge_dir())
        except Exception:
            candidates.append(REPO_ROOT / ".runtime" / "forge")
    for base in candidates:
        for sub in ("forge-gui/res/cardsfolder", "res/cardsfolder"):
            cf = base / sub
            if cf.is_dir():
                return cf
    return None


def resolve_forge_multiface_name(card_name: str, *, forge_dir: Path | None = None) -> str:
    """Resolve Moxfield/Archidekt `Front // Back` names to Forge's exact DB name.

    In Forge (`CardRules.getName()`), ONLY `AlternateMode:Split` cards (classic Split, Fuse,
    Aftermath, and Duskmourn Rooms) are registered as `Front // Back`. All other multi-face
    cards (Modal DFCs like `Sink into Stupor // Soporific Springs`, Transform DoubleFaced,
    Adventure, Flip, Omen, Meld, Prepare, Specialize) are registered by their front face ONLY.
    """
    s = str(card_name or "").strip()
    if " // " not in s:
        return s
    cf = _find_forge_cardsfolder(forge_dir)
    if cf is None:
        return s
    cache_key = (str(cf), s.lower())
    cached = _FORGE_MULTIFACE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    front, back = (part.strip() for part in s.split(" // ", 1))
    front_slug = _forge_card_slug(front)
    if not front_slug:
        return s
    letter_dir = cf / front_slug[0]
    full_slug = _forge_card_slug(f"{front} {back}")

    match_file: Path | None = None
    for cand in (letter_dir / f"{full_slug}.txt", letter_dir / f"{front_slug}.txt"):
        if cand.is_file():
            match_file = cand
            break
    if match_file is None and letter_dir.is_dir():
        for cand in sorted(letter_dir.glob(f"{front_slug}_*.txt")):
            match_file = cand
            break

    resolved = s
    if match_file is not None:
        try:
            txt = match_file.read_text(encoding="utf-8", errors="ignore")
            m_mode = re.search(r"^AlternateMode:(\S+)", txt, re.M)
            if m_mode and m_mode.group(1).strip().lower() != "split":
                m_name = re.search(r"^Name:(.+)$", txt, re.M)
                resolved = m_name.group(1).strip() if m_name else front
        except Exception:
            pass

    _FORGE_MULTIFACE_CACHE[cache_key] = resolved
    return resolved


def sanitize_deck_id(name: str) -> str:
    """Convert any user/Moxfield deck title into a Forge-safe ASCII filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip()).strip("_-")
    if not cleaned:
        cleaned = "CustomDeck"
    return cleaned[:48]


def _normalize_card_name(raw: str, *, forge_dir: Path | None = None) -> str:
    s = str(raw or "").strip()
    # Remove Moxfield/Archidekt inline tags like ^Commander^ or [Ramp] or (CMR) 337 *F*
    s = _CARET_TAG_RE.sub(" ", s).strip()
    while True:
        prev = s
        s = _FOIL_MARK_RE.sub("", s).strip()
        s = _SET_CODE_TAIL_RE.sub("", s).strip()
        s = _BRACKET_TAG_RE.sub("", s).strip()
        if s == prev:
            break
    # Strip trailing collector number if user pasted "Card (SET) 123a" partially
    s = re.sub(r"\s+#.*$", "", s).strip()
    # Normalize single-slash split cards "Wear / Tear" -> "Wear // Tear"
    s = re.sub(r"\s+/\s+", " // ", s)
    s = re.sub(r"\s+", " ", s)
    if " // " in s:
        s = resolve_forge_multiface_name(s, forge_dir=forge_dir)
    return s


def _is_constructed_format(game_format: str | None) -> bool:
    return str(game_format or "").strip().lower() in ("pioneer", "constructed", "standard", "modern", "1v1")


def parse_decklist_text(
    text: str,
    *,
    name: str | None = None,
    commander_override: list[str] | None = None,
    game_format: str = "Commander",
) -> dict[str, Any]:
    """Parse Moxfield, MTGO, Arena, MTGGoldfish, Archidekt, or Forge `.dck` text.

    Supports both:
    - Commander (default): `[metadata]`, `[Commander]`, `[Main]`, singleton + 100-card checks.
    - Constructed / Pioneer (`game_format="Constructed"` or `"pioneer"`): `[metadata]`, `[Main]`,
      optional `[Sideboard]`, 60+ card + max-4-copy checks.
    """
    is_constructed = _is_constructed_format(game_format)
    raw_lines = str(text or "").splitlines()
    detected_name = (name or "").strip()
    section = "main"
    commanders: list[tuple[int, str]] = []
    main: list[tuple[int, str]] = []
    sideboard: list[tuple[int, str]] = []

    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        # Metadata & section headers
        if low.startswith("[metadata]"):
            section = "metadata"
            continue
        if low.startswith("[commander]") or low in ("commander", "commander:", "commanders", "commanders:", "// commander", "//commander"):
            section = "commander"
            continue
        if low.startswith("[main]") or low in ("deck", "deck:", "main", "main:", "mainboard", "mainboard:", "// deck", "// mainboard"):
            section = "main"
            continue
        if low.startswith("[sideboard]") or low in ("sideboard", "sideboard:", "// sideboard"):
            section = "sideboard"
            continue
        if low.startswith("[maybeboard]") or low in ("maybeboard", "maybeboard:", "considering", "considering:", "// maybeboard"):
            section = "ignore"
            continue
        if section == "metadata":
            if low.startswith("name=") and not detected_name:
                detected_name = s.split("=", 1)[1].strip()
            continue
        if section == "ignore":
            continue
        if s.startswith("//") or s.startswith("#"):
            continue

        is_cmd_inline = bool(re.search(r"(\*cmdr\*|\[commander\]|\^commander\^|#\s*commander)", s, re.IGNORECASE))
        is_sb_prefix = bool(re.match(r"^SB:\s*", s, re.IGNORECASE))

        m = _QTY_LINE_RE.match(s)
        if not m:
            continue
        qty = int(m.group(1))
        card = _normalize_card_name(m.group(2))
        if not card or qty <= 0:
            continue

        if not is_constructed and (is_cmd_inline or section == "commander"):
            commanders.append((qty, card))
        elif is_sb_prefix or section == "sideboard":
            sideboard.append((qty, card))
        else:
            main.append((qty, card))

    # Moxfield MTGO export heuristic (Commander ONLY): a 1-2 card SIDEBOARD is the Commander!
    if not is_constructed and not commanders and sideboard and sum(q for q, _ in sideboard) <= 2:
        commanders = list(sideboard)
        sideboard = []

    # Merge duplicate entries cleanly while preserving order
    def _merge(entries: list[tuple[int, str]]) -> list[tuple[int, str]]:
        order: list[str] = []
        counts: dict[str, int] = {}
        canon: dict[str, str] = {}
        for q, c in entries:
            k = c.lower()
            if k not in counts:
                order.append(k)
                canon[k] = c
                counts[k] = 0
            counts[k] += q
        return [(counts[k], canon[k]) for k in order]

    commanders = _merge(commanders)
    main = _merge(main)
    sideboard = _merge(sideboard)

    # Apply explicit commander override if provided (Commander only)
    if not is_constructed and commander_override:
        ov_lower = {c.strip().lower() for c in commander_override if c.strip()}
        all_cards = _merge(commanders + main)
        new_cmd: list[tuple[int, str]] = []
        new_main: list[tuple[int, str]] = []
        for q, c in all_cards:
            if c.lower() in ov_lower:
                new_cmd.append((1, c))
                if q > 1:
                    new_main.append((q - 1, c))
            else:
                new_main.append((q, c))
        if new_cmd:
            commanders = new_cmd
            main = new_main

    warnings: list[str] = []
    cmd_count = sum(q for q, _ in commanders)
    main_count = sum(q for q, _ in main)
    sb_count = sum(q for q, _ in sideboard)
    total = main_count if is_constructed else (cmd_count + main_count)

    if is_constructed:
        if main_count < 60:
            warnings.append(f"主牌张数为 {main_count} 张（先驱 1v1 构筑要求主牌至少 60 张）。")
        combined_counts: dict[str, tuple[int, str]] = {}
        for q, c in main + sideboard:
            k = c.lower()
            prev_q = combined_counts[k][0] if k in combined_counts else 0
            combined_counts[k] = (prev_q + q, c)
        over4 = [
            f"{c} (×{q})"
            for k, (q, c) in combined_counts.items()
            if q > 4 and k not in BASIC_AND_UNLIMITED_CARDS
        ]
        if over4:
            warnings.append("检测到非基本地超过 4 张上限：" + ", ".join(over4[:6]))
        if not detected_name:
            detected_name = "CustomPioneer"
        deck_id = sanitize_deck_id(detected_name)
        dck_lines = [
            "[metadata]",
            f"Name={deck_id}",
            "[Main]",
            *[f"{q} {c}" for q, c in main],
        ]
        if sideboard:
            dck_lines += ["[Sideboard]", *[f"{q} {c}" for q, c in sideboard]]
        dck_text = "\n".join(dck_lines) + "\n"
        valid_struct = main_count >= 1
    else:
        if not commanders:
            warnings.append("未检测到明确标记的指挥官（Commander）。请在下方指定指挥官或在清单中使用 [Commander] 区块。")
        if cmd_count > 2:
            warnings.append(f"指挥官数量为 {cmd_count} 张（标准 EDH 应为 1 张，拍档为 2 张）。")
        if total != 100:
            warnings.append(f"套牌总张数为 {total} 张（标准指挥官应为 100 张：1 指挥官 + 99 主牌）。")
        combined_counts = {}
        for q, c in commanders + main:
            k = c.lower()
            prev_q = combined_counts[k][0] if k in combined_counts else 0
            combined_counts[k] = (prev_q + q, c)
        dups = [
            f"{c} (×{q})"
            for k, (q, c) in combined_counts.items()
            if q > 1 and k not in BASIC_AND_UNLIMITED_CARDS
        ]
        if dups:
            warnings.append("检测到非基本地重复张数：" + ", ".join(dups[:6]))
        if not detected_name:
            detected_name = commanders[0][1].split(",")[0].strip() if commanders else "CustomCommander"
        deck_id = sanitize_deck_id(detected_name)
        dck_lines = [
            "[metadata]",
            f"Name={deck_id}",
            "[Commander]",
            *[f"{q} {c}" for q, c in commanders],
            "[Main]",
            *[f"{q} {c}" for q, c in main],
        ]
        dck_text = "\n".join(dck_lines) + "\n"
        valid_struct = cmd_count >= 1 and main_count >= 1

    return {
        "id": deck_id,
        "display_name": detected_name,
        "format": "Constructed" if is_constructed else "Commander",
        "commanders": [c for _, c in commanders],
        "commander_count": cmd_count,
        "main_count": main_count,
        "sideboard_count": sb_count,
        "total_count": total,
        "warnings": warnings,
        "valid_structure": valid_struct,
        "dck_text": dck_text,
        "cards_preview": [c for _, c in (commanders + main)[:120]],
    }


def fetch_deck_from_url(url: str, *, timeout_sec: float = 10.0) -> dict[str, Any]:
    """Fetch a Commander deck from an Archidekt or Moxfield public URL (never bypasses Cloudflare)."""
    raw_url = str(url or "").strip()
    if not raw_url:
        raise ValueError("URL 不能为空。")

    # 1. Archidekt public JSON API
    m_arch = re.search(r"archidekt\.com/decks/(\d+)", raw_url, re.IGNORECASE)
    if m_arch:
        deck_num = m_arch.group(1)
        api_url = f"https://archidekt.com/api/decks/{deck_num}/"
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "mtg-alphazero-studio/1.0", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "needs_paste": True, "source": "archidekt", "error": f"Archidekt 拉取失败: {exc}"}

        title = str(obj.get("name") or f"Archidekt_{deck_num}")
        cmd_lines: list[str] = []
        main_lines: list[str] = []
        for entry in obj.get("cards") or []:
            qty = int(entry.get("quantity", 1))
            card_obj = entry.get("card") or {}
            oracle = card_obj.get("oracleCard") or {}
            cname = str(oracle.get("name") or card_obj.get("name") or "").strip()
            if not cname:
                continue
            cats = [str(x).lower() for x in (entry.get("categories") or [])]
            if any(c in ("maybeboard", "sideboard") for c in cats):
                continue
            if "commander" in cats:
                cmd_lines.append(f"{qty} {cname}")
            else:
                main_lines.append(f"{qty} {cname}")
        raw_txt = "[Commander]\n" + "\n".join(cmd_lines) + "\n[Main]\n" + "\n".join(main_lines) + "\n"
        parsed = parse_decklist_text(raw_txt, name=title)
        return {"ok": True, "source": "archidekt", "raw_text": raw_txt, "parsed": parsed}

    # 2. Moxfield public API (graceful attempt; never bypasses Cloudflare if 403)
    m_mox = re.search(r"moxfield\.com/decks/([A-Za-z0-9_\-]+)", raw_url, re.IGNORECASE)
    if m_mox:
        mox_id = m_mox.group(1)
        last_err = ""
        for api_ver in ("v3", "v2"):
            api_url = f"https://api2.moxfield.com/{api_ver}/decks/all/{urllib.parse.quote(mox_id)}"
            req = urllib.request.Request(
                api_url,
                headers={"User-Agent": "mtg-alphazero-studio/1.0", "Accept": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                title = str(obj.get("name") or f"Moxfield_{mox_id}")
                boards = obj.get("boards") or {}
                cmd_cards = (boards.get("commanders") or {}).get("cards") or obj.get("commanders") or {}
                main_cards = (boards.get("mainboard") or {}).get("cards") or obj.get("mainboard") or {}
                cmd_lines = [
                    f"{int(v.get('quantity', 1))} {(v.get('card') or {}).get('name', k)}"
                    for k, v in cmd_cards.items()
                    if isinstance(v, dict)
                ]
                main_lines = [
                    f"{int(v.get('quantity', 1))} {(v.get('card') or {}).get('name', k)}"
                    for k, v in main_cards.items()
                    if isinstance(v, dict)
                ]
                raw_txt = "[Commander]\n" + "\n".join(cmd_lines) + "\n[Main]\n" + "\n".join(main_lines) + "\n"
                parsed = parse_decklist_text(raw_txt, name=title)
                return {"ok": True, "source": "moxfield", "raw_text": raw_txt, "parsed": parsed}
            except urllib.error.HTTPError as e:
                if e.code == 403:
                    return {
                        "ok": False,
                        "needs_paste": True,
                        "source": "moxfield",
                        "error": (
                            "Moxfield API 当前启用了 Cloudflare 访问限制（HTTP 403），无法由服务端直接抓取。"
                            "请在浏览器打开该 Moxfield 套牌页面，点击「Export → Copy for MTGO（或 Text）」，"
                            "然后直接粘贴到下方套牌文本框即可 1 秒自动识别指挥官与 99 张主牌！"
                        ),
                    }
                last_err = f"HTTP {e.code}"
            except Exception as exc:
                last_err = str(exc)
        return {
            "ok": False,
            "needs_paste": True,
            "source": "moxfield",
            "error": f"Moxfield 拉取未成功（{last_err}），请直接在 Moxfield 点击 Export 复制牌表并粘贴到下方文本框。",
        }

    return {
        "ok": False,
        "needs_paste": True,
        "source": "unknown",
        "error": "目前支持 Archidekt / Moxfield 套牌链接，或直接将任意 MTGO/Moxfield/Arena/Forge 牌表文本粘贴到下方导入。",
    }


def _resolve_format_dirs(
    game_format: str = "Commander",
    *,
    builtin_dir: Path | None = None,
    custom_dir: Path | None = None,
    config_path: Path | None = None,
) -> tuple[Path, Path, Path, bool]:
    is_constructed = _is_constructed_format(game_format)
    b_dir = (builtin_dir or (REPO_ROOT / ("decks/pioneer" if is_constructed else "decks"))).resolve()
    base_c = (custom_dir or DEFAULT_CUSTOM_DECKS_DIR).resolve()
    c_dir = (base_c / "pioneer").resolve() if is_constructed else base_c
    cfg_file = (config_path or (REPO_ROOT / "configs" / ("pioneer_v9.json" if is_constructed else "default.json"))).resolve()
    return b_dir, c_dir, cfg_file, is_constructed


_PIONEER_TIER_MAP: dict[str, str] = {
    "RakdosDemons": "T1",
    "IzzetPhoenix": "T1",
    "MonoBlackDemons": "T1",
    "RedDeckWins": "T1",
    "MonoGreenDevotion": "T2",
    "GruulVehicles": "T2",
    "SelesnyaAngels": "T2",
    "AzoriusControl": "T2",
    "JundSacrifice": "T2",
    "GolgariMidrange": "T2",
    "AbzanGreasefang": "T2",
    "BorosConvoke": "T2",
    "DimirControl": "T3",
    "AzoriusSpirits": "T3",
    "MonoWhiteHumans": "T3",
    "SelesnyaAuras": "T3",
}


def _inspect_dck_file(
    dck_path: Path,
    split_label: str,
    is_custom: bool,
    *,
    game_format: str = "Commander",
) -> dict[str, Any]:
    is_constructed = _is_constructed_format(game_format)
    parsed = parse_decklist_text(
        dck_path.read_text(encoding="utf-8", errors="replace"),
        name=dck_path.stem,
        game_format=game_format,
    )
    out = {
        "id": dck_path.stem,
        "display_name": parsed["display_name"],
        "format": "Constructed" if is_constructed else "Commander",
        "split": split_label,
        "is_custom": is_custom,
        "commanders": parsed["commanders"],
        "total_count": parsed["total_count"],
        "sideboard_count": parsed.get("sideboard_count", 0),
        "warnings": parsed["warnings"],
        "path": str(dck_path.resolve()),
    }
    if is_constructed and dck_path.stem in _PIONEER_TIER_MAP:
        out["tier"] = _PIONEER_TIER_MAP[dck_path.stem]
    return out


def list_all_decks(
    *,
    builtin_dir: Path | None = None,
    custom_dir: Path | None = None,
    config_path: Path | None = None,
    game_format: str = "Commander",
) -> list[dict[str, Any]]:
    """List built-in decks (tagged train/dev/transfer) plus user-imported custom decks for Commander or Pioneer."""
    b_dir, c_dir, cfg_file, is_constructed = _resolve_format_dirs(
        game_format,
        builtin_dir=builtin_dir,
        custom_dir=custom_dir,
        config_path=config_path,
    )

    split_by_name: dict[str, str] = {}
    if cfg_file.is_file():
        try:
            decks_cfg = json.loads(cfg_file.read_text(encoding="utf-8")).get("decks") or {}
            for sp in ("dev", "train", "transfer"):
                for dn in decks_cfg.get(sp) or []:
                    split_by_name[str(dn)] = sp
        except Exception:
            pass

    out: list[dict[str, Any]] = []
    if c_dir.is_dir():
        for p in sorted(c_dir.glob("*.dck")):
            out.append(_inspect_dck_file(p, "custom", True, game_format=game_format))

    if b_dir.is_dir():
        for p in sorted(b_dir.glob("*.dck")):
            sp = split_by_name.get(p.stem, "pioneer" if is_constructed else "precon")
            out.append(_inspect_dck_file(p, sp, False, game_format=game_format))

    order = {"custom": 0, "dev": 1, "train": 2, "transfer": 3, "pioneer": 4, "precon": 4}
    out.sort(key=lambda d: (order.get(d["split"], 9), d["id"].lower()))
    return out


def save_custom_deck(
    text: str,
    *,
    name: str | None = None,
    commander_override: list[str] | None = None,
    custom_dir: Path | None = None,
    game_format: str = "Commander",
) -> dict[str, Any]:
    """Parse & persist a user-imported deck as a Forge `.dck` inside `.runtime/studio_decks`."""
    b_dir, c_dir, _, is_constructed = _resolve_format_dirs(game_format, custom_dir=custom_dir)
    parsed = parse_decklist_text(
        text,
        name=name,
        commander_override=commander_override,
        game_format=game_format,
    )
    if not parsed["valid_structure"]:
        if is_constructed:
            raise ValueError("先驱 1v1 套牌必须至少包含 1 张主牌。" + (" ".join(parsed["warnings"])))
        raise ValueError("套牌必须至少包含 1 张指挥官和 1 张主牌。" + (" ".join(parsed["warnings"])))
    c_dir.mkdir(parents=True, exist_ok=True)
    # Prevent colliding with a built-in deck filename
    orig_id = parsed["id"]
    deck_id = orig_id
    if (b_dir / f"{deck_id}.dck").is_file():
        deck_id = f"Custom_{deck_id}"
        parsed["id"] = deck_id
        parsed["dck_text"] = parsed["dck_text"].replace(f"Name={orig_id}", f"Name={deck_id}", 1)
    out_path = c_dir / f"{deck_id}.dck"
    out_path.write_text(parsed["dck_text"], encoding="utf-8")
    meta = _inspect_dck_file(out_path, "custom", True, game_format=game_format)
    meta["warnings"] = parsed["warnings"]
    return meta


def delete_custom_deck(
    deck_id: str,
    *,
    custom_dir: Path | None = None,
    game_format: str = "Commander",
) -> bool:
    """Delete a user-imported custom `.dck` deck (never touches built-in repo decks)."""
    safe = sanitize_deck_id(deck_id)
    _, c_dir, _, _ = _resolve_format_dirs(game_format, custom_dir=custom_dir)
    target = (c_dir / f"{safe}.dck").resolve()
    if target.parent != c_dir or not target.is_file():
        return False
    target.unlink()
    return True


def _sanitize_staged_dck_text(text: str, *, forge_dir: Path | None = None) -> str:
    """Normalize any MDFC/DFC `Front // Back` lines in a `.dck` file so Forge loads every card cleanly."""
    if " // " not in text:
        return text
    out_lines: list[str] = []
    for ln in text.splitlines():
        if " // " in ln:
            m = _QTY_LINE_RE.match(ln.strip())
            if m:
                qty_s, raw_card = m.group(1), m.group(2)
                fixed = resolve_forge_multiface_name(raw_card, forge_dir=forge_dir)
                out_lines.append(f"{qty_s} {fixed}")
                continue
        out_lines.append(ln)
    return "\n".join(out_lines) + ("\n" if text.endswith("\n") else "")


def stage_pod_decks(
    pod_deck_ids: list[str],
    stage_dir: Path,
    *,
    builtin_dir: Path | None = None,
    custom_dir: Path | None = None,
    forge_dir: Path | None = None,
    game_format: str = "Commander",
) -> Path:
    """Copy the pod `.dck` files into a unified staging dir for Forge's `-Danvil.deckdir`."""
    b_dir, c_dir, _, _ = _resolve_format_dirs(game_format, builtin_dir=builtin_dir, custom_dir=custom_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for did in pod_deck_ids:
        safe = sanitize_deck_id(did)
        src = c_dir / f"{safe}.dck"
        if not src.is_file():
            src = b_dir / f"{did}.dck"
        if not src.is_file():
            raise FileNotFoundError(f"Deck not found: {did}")
        dst = stage_dir / f"{src.stem}.dck"
        raw = src.read_text(encoding="utf-8", errors="replace")
        fixed = _sanitize_staged_dck_text(raw, forge_dir=forge_dir)
        dst.write_text(fixed, encoding="utf-8")
    return stage_dir


def validate_deck_with_forge(
    deck_id: str,
    forge_dir: Path,
    *,
    builtin_dir: Path | None = None,
    custom_dir: Path | None = None,
    timeout_sec: int = 45,
    game_format: str = "Commander",
) -> dict[str, Any]:
    """Run Forge `-Daz.preflight` on one deck to verify all card names resolve cleanly in Forge."""
    args_file = JAVA_DIR / "java.args"
    if not args_file.is_file():
        return {"ok": False, "error": "Java overlay 未编译（缺少 java/java.args），请先运行 `mtg-alphazero build`。"}
    _, c_dir, _, is_constructed = _resolve_format_dirs(game_format, builtin_dir=builtin_dir, custom_dir=custom_dir)
    tmp_stage = c_dir / "_preflight"
    if tmp_stage.exists():
        shutil.rmtree(tmp_stage, ignore_errors=True)
    stage_pod_decks(
        [deck_id],
        tmp_stage,
        builtin_dir=builtin_dir,
        custom_dir=custom_dir,
        forge_dir=forge_dir,
        game_format=game_format,
    )
    safe = sanitize_deck_id(deck_id)
    stem = safe if (c_dir / f"{safe}.dck").is_file() else deck_id
    cmd = forge_java_base_cmd(args_file, tmp_stage, heap_mb=1024, active_cpus=1)
    n_seats = 2 if is_constructed else 4
    forge_fmt = "Constructed" if is_constructed else "Commander"
    cmd += [
        f"-Daz.preflight={stem}",
        "forge.view.Main",
        "anvil",
        "-d",
        *[f"{stem}.dck" for _ in range(n_seats)],
        "-f",
        forge_fmt,
        "-range",
        "0",
        "1",
        "-s",
        "1",
    ]
    try:
        res = subprocess.run(
            cmd,
            cwd=resolve_forge_worker_cwd(forge_dir),
            env=forge_worker_env(forge_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        cards = [ln for ln in res.stdout.splitlines() if ln.startswith("AZ_CARD\t")]
        ok = res.returncode == 0 and len(cards) > 0
        return {
            "ok": ok,
            "loaded_entries": len(cards),
            "stderr_tail": "\n".join((res.stderr or "").splitlines()[-10:]),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        shutil.rmtree(tmp_stage, ignore_errors=True)
