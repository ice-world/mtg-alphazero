"""Interactive MTG Arena-style visual tabletop replay recorder and HTML human-evaluation inspector."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import random
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .forge_env import REPO_ROOT, resolve_forge_dir
from .selfplay import detect_hardware, mcts_jvm_props, run_worker_chunk

DEFAULT_SCRYFALL_CACHE_DIR = REPO_ROOT / ".runtime" / "scryfall_cache"


def _compress_art_bytes(raw: bytes, *, max_width: int = 240, quality: int = 74) -> tuple[bytes, str]:
    """Resize/compress Scryfall art_crop into compact WebP (or JPEG fallback) for fast inline HTML embedding."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_width, int(round(max_width * 0.78))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            try:
                rgb.save(buf, format="WEBP", quality=quality, method=6)
                return buf.getvalue(), "image/webp"
            except Exception:
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=quality, optimize=True)
                return buf.getvalue(), "image/jpeg"
    except Exception:
        return raw, "image/jpeg"


def fetch_scryfall_art_data_uri(
    card_name: str,
    cache_dir: Path | None = None,
    *,
    max_width: int = 240,
    quality: int = 74,
    timeout_sec: float = 8.0,
    rate_limit_sec: float = 0.09,
) -> str | None:
    """Fetch & disk-cache a card's official Scryfall `art_crop` as an inline base64 data URI."""
    clean = str(card_name or "").strip()
    if not clean:
        return None
    # Strip Forge token/disambiguation suffixes if needed while keeping exact official names intact
    cdir = (cache_dir or DEFAULT_SCRYFALL_CACHE_DIR).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{clean.lower()}|{max_width}|{quality}".encode("utf-8")).hexdigest()[:16]
    webp_path = cdir / f"{key}.webp"
    jpg_path = cdir / f"{key}.jpg"
    miss_path = cdir / f"{key}.miss"

    if webp_path.is_file():
        b64 = base64.b64encode(webp_path.read_bytes()).decode("ascii")
        return f"data:image/webp;base64,{b64}"
    if jpg_path.is_file():
        b64 = base64.b64encode(jpg_path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    if miss_path.is_file():
        return None

    url = f"https://api.scryfall.com/cards/named?exact={urllib.parse.quote(clean)}&format=image&version=art_crop"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "mtg-alphazero-replay/1.0", "Accept": "image/*,*/*;q=0.8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
        if rate_limit_sec > 0:
            time.sleep(rate_limit_sec)
        if not raw or len(raw) < 256:
            return None
        comp, mime = _compress_art_bytes(raw, max_width=max_width, quality=quality)
        out_path = webp_path if mime == "image/webp" else jpg_path
        out_path.write_bytes(comp)
        b64 = base64.b64encode(comp).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except urllib.error.HTTPError as e:
        if e.code == 404:
            try:
                miss_path.write_text("404", encoding="utf-8")
            except OSError:
                pass
        return None
    except Exception:
        return None


def enrich_replay_with_scryfall_art(
    replay_data: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    max_width: int = 240,
    quality: int = 74,
    max_cards: int = 200,
) -> dict[str, Any]:
    """Embed compact Scryfall `art_crop` data URIs into every game's `card_db` (mutates & returns replay_data)."""
    cdir = (cache_dir or DEFAULT_SCRYFALL_CACHE_DIR).resolve()
    names: list[str] = []
    seen: set[str] = set()

    def _add(nm: Any) -> None:
        s = str(nm or "").strip()
        if s and s not in seen and len(names) < max_cards:
            seen.add(s)
            names.append(s)

    for g in replay_data.get("games") or []:
        cdb = g.setdefault("card_db", {})
        for k in cdb.keys():
            _add(k)
        for st in g.get("steps") or []:
            for x in st.get("stack") or []:
                _add(x.get("card"))
            for opt in st.get("options") or []:
                _add(opt.get("source_card"))
            for seat in st.get("seats") or []:
                for lst_key in ("creatures", "others", "commanders", "hand"):
                    for item in seat.get(lst_key) or []:
                        if isinstance(item, dict):
                            _add(item.get("name"))

    art_map: dict[str, str] = {}
    for nm in names:
        uri = fetch_scryfall_art_data_uri(nm, cache_dir=cdir, max_width=max_width, quality=quality)
        if uri:
            art_map[nm] = uri

    for g in replay_data.get("games") or []:
        cdb = g.setdefault("card_db", {})
        for nm, uri in art_map.items():
            entry = cdb.setdefault(nm, {})
            if isinstance(entry, dict) and not entry.get("art_data_uri"):
                entry["art_data_uri"] = uri

    if names:
        print(
            f"[replay] Embedded Scryfall art_crop for {len(art_map)}/{len(names)} unique card(s) (cache={cdir})",
            flush=True,
        )
    return replay_data


def load_replay_data(
    replay_jsonl: Path,
    games_summary_jsonl: Path | None = None,
    model_label: str | None = None,
) -> dict[str, Any]:
    """Parse Java `-Daz.replayLog` JSONL (+ optional games_summary.jsonl) into a structured replay bundle."""
    if not replay_jsonl.is_file():
        raise FileNotFoundError(f"Replay JSONL not found: {replay_jsonl}")

    outcomes_by_id: dict[str, dict[str, Any]] = {}
    if games_summary_jsonl and games_summary_jsonl.is_file():
        for ln in games_summary_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if "id" in row:
                    outcomes_by_id[str(row["id"])] = row

    games_map: dict[str, dict[str, Any]] = {}
    game_order: list[str] = []

    for ln in replay_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        gid = str(ev.get("game_id", "g0000"))
        if gid not in games_map:
            game_order.append(gid)
            games_map[gid] = {
                "game_id": gid,
                "seed": ev.get("seed", 0),
                "subject_seat": int(ev.get("subject_seat", 0)),
                "mode": ev.get("mode", "eval"),
                "model": model_label or "",
                "pod": list(ev.get("pod") or []),
                "kept_hand": [],
                "card_db": {},
                "outcome": outcomes_by_id.get(gid, {}),
                "summary": {},
                "steps": [],
            }
        g = games_map[gid]
        ev_type = ev.get("type")
        if ev_type == "game_start":
            g["seed"] = ev.get("seed", g["seed"])
            g["subject_seat"] = int(ev.get("subject_seat", g["subject_seat"]))
            g["mode"] = ev.get("mode", g["mode"])
            if ev.get("pod"):
                g["pod"] = list(ev["pod"])
        elif ev_type == "decision":
            g["steps"].append(ev)
        elif ev_type == "game_end":
            g["kept_hand"] = list(ev.get("kept_hand") or [])
            if isinstance(ev.get("card_db"), dict):
                g["card_db"].update(ev["card_db"])
            g["summary"] = {
                "decisions": ev.get("decisions", len(g["steps"])),
                "accepted": ev.get("accepted", 0),
                "delegated": ev.get("delegated", 0),
                "passed": ev.get("passed", 0),
                "subChoices": ev.get("subChoices", 0),
                "mcts": ev.get("mcts", {}),
            }

    games = []
    for gid in game_order:
        g = games_map[gid]
        steps = g["steps"]
        if not g["pod"] and steps:
            g["pod"] = [s.get("deck", f"Seat {i}") for i, s in enumerate(steps[0].get("seats", []))]
        out = g.get("outcome") or {}
        g["winner_seat"] = out.get("winner_seat")
        g["ai_won"] = bool(out.get("win") == 1) if out.get("win") is not None else None
        g["turns"] = out.get("turns") or (max((int(s.get("turn", 0)) for s in steps), default=0))
        g["ending"] = out.get("ending") or ("won" if g["winner_seat"] is not None else "unknown")
        games.append(g)

    return {
        "schema": "mtg_edh_replay_v1",
        "is_demo": False,
        "games": games,
    }


def run_replay_games(
    out_dir: Path,
    candidate_json: Path,
    eval_decks: list[str],
    opponent_pool: list[str],
    mcts_cfg: dict[str, Any],
    *,
    deck: str | None = None,
    num_games: int = 1,
    seed: int = 20261205,
    nn_value_weight: float = 0.15,
    use_mcts: bool = True,
    forge_dir: Path | None = None,
    deck_dir: Path | None = None,
    heap_mb: int | str = "auto",
    game_timeout_sec: int = 480,
    embed_art: bool = True,
    art_cache_dir: Path | None = None,
    game_format: str = "Commander",
    num_players: int = 4,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run 1+ MTG games with `-Daz.replayLog` enabled and render an interactive HTML replay."""
    n_players = int(num_players)
    if n_players < 2 or n_players > 4:
        raise ValueError(f"num_players must be in [2, 4], got {n_players}")
    forge = resolve_forge_dir(forge_dir)
    d_dir = (deck_dir or (REPO_ROOT / "decks")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware(workers=1, heap_mb=heap_mb)

    rng = random.Random(seed)
    chosen_decks = [deck] if deck else list(eval_decks)
    jobs: list[dict[str, Any]] = []
    need_opps = n_players - 1
    for i in range(max(1, int(num_games))):
        subj_deck = chosen_decks[i % len(chosen_decks)]
        opps_avail = [d for d in opponent_pool if d != subj_deck]
        if len(opps_avail) < need_opps:
            opps_avail = [d for d in (opponent_pool + eval_decks) if d != subj_deck]
        if len(opps_avail) >= need_opps:
            opps = rng.sample(opps_avail, need_opps)
        elif opponent_pool:
            opps = [rng.choice(opponent_pool) for _ in range(need_opps)]
        else:
            opps = [subj_deck] * need_opps
        seat = i % n_players
        pod = list(opps)
        pod.insert(seat, subj_deck)
        jobs.append(
            {
                "i": i,
                "id": f"r{i:04d}",
                "seed": seed + i * 1009,
                "seat": seat,
                "deck": subj_deck,
                "pod": pod,
            }
        )

    eff_mcts = {**mcts_cfg, "enabled": bool(use_mcts)}
    props = mcts_jvm_props(eff_mcts, nn_value_weight=nn_value_weight, is_eval=True, avoidable_delegate_penalty=0.0)
    replay_jsonl = out_dir / "replay.jsonl"
    outcomes = run_worker_chunk(
        worker_dir=out_dir,
        jobs=jobs,
        mode="eval" if use_mcts else "policy_greedy",
        model_path=str(candidate_json.resolve()),
        mcts_props=props,
        forge_dir=forge,
        deck_dir=d_dir,
        heap_mb=int(hw["heap_mb"]),
        active_cpus=max(1, min(2, int(hw["cpu_count"]))),
        timeout_sec=game_timeout_sec,
        record_trajectories=False,
        integrity_audit=False,
        gzip_trajectories=False,
        replay_log=replay_jsonl,
        game_format=game_format,
    )
    games_summary = out_dir / "games_summary.jsonl"
    games_summary.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in outcomes),
        encoding="utf-8",
    )

    bundle = load_replay_data(
        replay_jsonl=replay_jsonl,
        games_summary_jsonl=games_summary,
        model_label=candidate_json.name,
    )
    if embed_art:
        enrich_replay_with_scryfall_art(bundle, cache_dir=art_cache_dir)
    out_html = out_dir / "replay.html"
    render_replay_html(bundle, out_html, for_artifact=False)
    print(
        f"[replay] Rendered {len(bundle['games'])} game(s) -> {out_html} "
        f"({sum(len(g['steps']) for g in bundle['games'])} decisions)",
        flush=True,
    )
    return replay_jsonl, out_html, bundle


def render_replay_html(
    replay_data: dict[str, Any],
    out_html: Path | None = None,
    *,
    for_artifact: bool = False,
    embed_art: bool = False,
    art_cache_dir: Path | None = None,
) -> str:
    """Render a 100% self-contained MTG Arena-style interactive HTML tabletop replay & human evaluation tool."""
    if embed_art:
        enrich_replay_with_scryfall_art(replay_data, cache_dir=art_cache_dir)
    safe_json = json.dumps(replay_data, ensure_ascii=False).replace("</", "<\\/")
    html = _build_html_document(safe_json, for_artifact=for_artifact)
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(html, encoding="utf-8")
    return html


def _build_html_document(embedded_json: str, *, for_artifact: bool) -> str:
    use_scryfall = "false" if for_artifact else "true"
    tailwind_tag = (
        '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>\n'
        if for_artifact
        else ""
    )
    fallback_vars = (
        ""
        if for_artifact
        else """  :root {
    --background: #0c1017; --card: #151b24; --content: #1c2430;
    --foreground: #e6edf3; --muted-foreground: #8b949e; --border: #2e3744; --card-border: #2e3744;
    --primary: #58a6ff; --primary-foreground: #0c1017;
    --success: #3fb950; --warning: #e3b341; --error: #f85149; --accent: #b37feb;
    --chart-1: #58a6ff; --chart-2: #3fb950; --chart-3: #e3b341; --chart-4: #f778ba;
  }
  :root.light {
    --background: #f3f5f8; --card: #ffffff; --content: #eef2f6;
    --foreground: #1f2328; --muted-foreground: #5f6872; --border: #cfd7e0; --card-border: #cfd7e0;
    --primary: #0969da; --primary-foreground: #ffffff;
    --success: #1a7f37; --warning: #9a6700; --error: #cf222e; --accent: #8250df;
    --chart-1: #0969da; --chart-2: #1a7f37; --chart-3: #b07d00; --chart-4: #bf3989;
  }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 14px; background: var(--background); color: var(--foreground); line-height: 1.4; }
"""
    )
    body_cls = 'class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0"' if for_artifact else ""
    theme_btn_html = "" if for_artifact else '<button id="themeBtn" class="tb-btn">🌓 明暗</button>'

    tpl = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MTG Commander AI — 实景牌桌复盘与人工评估台</title>
  __TAILWIND_TAG__<style>
__FALLBACK_VARS__  * { box-sizing: border-box; }
  .tb-btn { border: 1px solid var(--border); background: var(--card); color: var(--foreground); border-radius: 8px; padding: 5px 10px; font-size: 12px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; transition: border-color .15s, background .15s, transform .1s; white-space: nowrap; }
  .tb-btn:hover { border-color: var(--primary); }
  .tb-btn-pri { border: 1px solid var(--primary); background: var(--primary); color: var(--primary-foreground); font-weight: 600; }
  .tb-btn-on { border-color: var(--primary); background: color-mix(in srgb, var(--primary) 18%, var(--card)); font-weight: 700; }
  .bar-track { background: color-mix(in srgb, var(--foreground) 12%, transparent); }

  /* Real MTG Arena Playmat */
  .playmat {
    position: relative;
    border-radius: 14px;
    border: 1.5px solid var(--border);
    background: radial-gradient(ellipse at 50% 42%, color-mix(in srgb, var(--primary) 8%, var(--card)) 0%, var(--background) 80%);
    padding: 11px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    overflow: hidden;
  }
  .arrow-layer { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 25; overflow: visible; }
  .opp-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; position: relative; z-index: 2; }
  .seat-zone {
    background: color-mix(in srgb, var(--card) 93%, transparent);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    transition: box-shadow .18s, border-color .18s;
  }
  .seat-zone.is-turn { border-color: var(--warning); box-shadow: 0 0 0 1.5px var(--warning); }
  .seat-zone.is-ai { border-color: var(--primary); box-shadow: 0 0 0 1.5px var(--primary); }
  .seat-zone.is-target { box-shadow: 0 0 0 2.5px var(--error), 0 0 18px color-mix(in srgb, var(--error) 42%, transparent) !important; }
  .seat-zone.is-preview-target { box-shadow: 0 0 0 2.5px var(--warning), 0 0 18px color-mix(in srgb, var(--warning) 48%, transparent) !important; }
  .seat-zone.is-dead { opacity: 0.42; filter: grayscale(0.55); }

  /* MTG Arena Art-First Battlefield Tile (Compact, Scryfall art fills frame!) */
  .bf-tile {
    position: relative;
    width: 108px;
    height: 116px;
    border-radius: 10px;
    border: 2.5px solid var(--c-frame, var(--border));
    background: var(--c-art, var(--card));
    overflow: visible;
    cursor: pointer;
    user-select: none;
    flex-shrink: 0;
    transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
    box-shadow: 0 4px 10px rgba(0,0,0,0.34);
  }
  .bf-tile-inner {
    position: relative;
    width: 100%;
    height: 100%;
    border-radius: 7.5px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .bf-tile-inner img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center 22%; z-index: 2; }
  .bf-tile-inner svg { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }
  .bf-tile-top {
    position: relative;
    z-index: 3;
    padding: 3px 5px 5px;
    background: linear-gradient(180deg, rgba(0,0,0,0.82) 0%, rgba(0,0,0,0.45) 75%, transparent 100%);
    color: #ffffff;
    font-size: 12px;
    font-weight: 700;
    line-height: 1.15;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    text-shadow: 0 1px 3px rgba(0,0,0,0.9);
  }
  .bf-tile-bot {
    position: relative;
    z-index: 3;
    padding: 4px 5px 4px;
    background: linear-gradient(0deg, rgba(0,0,0,0.86) 0%, rgba(0,0,0,0.42) 72%, transparent 100%);
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 3px;
  }
  .bf-tile-kws { display: flex; flex-wrap: wrap; gap: 2px; font-size: 12px; color: #ffffff; text-shadow: 0 1px 2px rgba(0,0,0,0.95); }
  .bf-pt {
    padding: 1px 6px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 800;
    font-family: monospace;
    background: rgba(10,14,22,0.92);
    color: #ffffff;
    border: 1.5px solid var(--c-frame, #cbd5e1);
    flex-shrink: 0;
  }
  .bf-pt.is-buffed { border-color: #22c55e; color: #86efac; }
  .bf-tile:hover { transform: translateY(-5px) scale(1.05); z-index: 18; box-shadow: 0 10px 22px rgba(0,0,0,0.48); }
  .bf-tile.is-tapped { transform: rotate(9deg); opacity: 0.80; }
  .bf-tile.is-tapped:hover { transform: rotate(3deg) translateY(-4px) scale(1.05); opacity: 1; }
  .bf-tile.is-new { box-shadow: 0 0 0 2px #f59e0b, 0 0 14px rgba(245,158,11,0.5); }
  .bf-tile.is-chosen-card { transform: translateY(-7px) scale(1.04); z-index: 16; border-color: var(--success) !important; box-shadow: 0 0 0 2.5px var(--success), 0 8px 20px color-mix(in srgb, var(--success) 45%, transparent); }
  .bf-tile.is-target-card { border-color: var(--error) !important; box-shadow: 0 0 0 2.5px var(--error), 0 0 16px color-mix(in srgb, var(--error) 55%, transparent); z-index: 16; }
  .bf-tile.is-preview-card { border-color: var(--warning) !important; box-shadow: 0 0 0 2.5px var(--warning), 0 0 18px color-mix(in srgb, var(--warning) 60%, transparent); z-index: 18; transform: translateY(-6px); }
  .bf-tile.is-attacker-card { border-color: var(--error) !important; transform: translateY(-6px); }
  .bf-tile.is-blocker-card { border-color: var(--primary) !important; transform: translateY(-6px); }

  /* Classic Full-Frame MTG Hand & Showcase Cards */
  .mtg-card {
    position: relative;
    width: 130px;
    min-height: 174px;
    border-radius: 10px;
    border: 2.5px solid var(--c-frame, var(--border));
    background: color-mix(in srgb, var(--c-frame, var(--border)) 8%, var(--card));
    padding: 5px 6px 6px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    cursor: pointer;
    user-select: none;
    transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
    box-shadow: 0 4px 10px rgba(0,0,0,0.32);
    flex-shrink: 0;
  }
  .mtg-card:hover { transform: translateY(-8px) scale(1.04); z-index: 18; box-shadow: 0 12px 24px rgba(0,0,0,0.46); }
  .mtg-card.is-playable { box-shadow: 0 0 0 2px var(--primary), 0 0 14px color-mix(in srgb, var(--primary) 48%, transparent); }
  .mtg-card.is-chosen-card { transform: translateY(-14px) scale(1.05); z-index: 16; border-color: var(--success) !important; box-shadow: 0 0 0 2.5px var(--success), 0 12px 24px color-mix(in srgb, var(--success) 45%, transparent); }
  .mtg-card.is-preview-card { border-color: var(--warning) !important; box-shadow: 0 0 0 2.5px var(--warning), 0 0 18px color-mix(in srgb, var(--warning) 60%, transparent); z-index: 18; transform: translateY(-10px); }
  .mtg-title-bar { display: flex; align-items: center; justify-content: space-between; gap: 3px; font-size: 12px; font-weight: 700; line-height: 1.15; }
  .mtg-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
  .mtg-art {
    position: relative;
    height: 82px;
    border-radius: 5px;
    border: 1px solid color-mix(in srgb, var(--c-frame, var(--border)) 75%, transparent);
    background: var(--c-art, color-mix(in srgb, var(--foreground) 8%, var(--card)));
    overflow: hidden;
  }
  .mtg-art img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center 22%; z-index: 2; }
  .mtg-art svg { width: 100%; height: 100%; display: block; z-index: 1; }
  .mtg-type-row { font-size: 12px; color: var(--muted-foreground); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .mtg-footer { margin-top: auto; display: flex; align-items: flex-end; justify-content: space-between; gap: 4px; padding-top: 2px; }
  .mtg-pt-badge { padding: 1px 6px; border-radius: 5px; font-size: 12px; font-weight: 800; font-family: monospace; background: var(--background); border: 1.5px solid var(--c-frame, var(--border)); color: var(--foreground); margin-left: auto; }

  .mtg-badge-top {
    position: absolute;
    top: -10px;
    left: 50%;
    transform: translateX(-50%);
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
    z-index: 10;
    box-shadow: 0 2px 6px rgba(0,0,0,0.42);
  }
  .mana-pip { display: inline-flex; align-items: center; justify-content: center; min-width: 16px; height: 16px; padding: 0 3px; border-radius: 999px; font-size: 12px; font-weight: 800; line-height: 1; border: 1px solid rgba(0,0,0,0.35); flex-shrink: 0; }

  .phase-rail { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 4px; align-items: center; justify-content: center; }
  .phase-step { font-size: 12px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted-foreground); white-space: nowrap; }
  .phase-step.active { background: #d97706; color: #ffffff; border-color: #d97706; font-weight: 700; }

  .bf-tray { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 8px; padding: 12px 3px 5px; align-items: flex-end; }
  .hand-tray { display: flex; flex-wrap: nowrap; overflow-x: auto; gap: 9px; padding: 20px 8px 6px; align-items: flex-end; justify-content: safe center; min-height: 200px; border-top: 1px dashed var(--border); }

  .opt-row { border: 1px solid var(--border); border-radius: 9px; padding: 7px 10px; display: flex; flex-direction: column; gap: 4px; cursor: pointer; transition: border-color .15s, background .15s; }
  .opt-row:hover { border-color: var(--warning); background: color-mix(in srgb, var(--warning) 10%, var(--card)); }
  .opt-row.opt-chosen { border-color: var(--success) !important; background: color-mix(in srgb, var(--success) 13%, var(--card)) !important; }

  .dock-tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
  .dock-tab { flex: 1; border: 1px solid var(--border); background: var(--background); color: var(--muted-foreground); border-radius: 8px; padding: 5px 8px; font-size: 12px; font-weight: 600; cursor: pointer; text-align: center; transition: all .15s; }
  .dock-tab.active { border-color: var(--primary); background: var(--primary); color: var(--primary-foreground); }

  .delta-pill { display: inline-flex; align-items: center; gap: 4px; padding: 1px 7px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--background); }
  .stat-card { border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; background: var(--background); display: flex; flex-direction: column; gap: 2px; }
</style>
</head>
<body __BODY_CLS__>
<div style="max-width:1580px;margin:0 auto;padding:11px 14px 28px;display:flex;flex-direction:column;gap:9px;">
  <!-- Top Command & Playback Bar -->
  <div style="background:var(--card);border:1px solid var(--border);border-radius:11px;padding:9px 13px;display:flex;flex-direction:column;gap:7px;">
    <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:7px;min-width:0;">
        <span style="font-size:16px;font-weight:800;">⚔️ MTG 指挥官实景牌桌观察器</span>
        <span id="demoBadge" style="display:none;font-size:12px;padding:2px 9px;border-radius:999px;background:#d97706;color:#ffffff;font-weight:700;">示例对局 · Scryfall 原画</span>
        <span id="resultBadge" style="font-size:12px;padding:2px 9px;border-radius:999px;font-weight:700;"></span>
      </div>
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        <select id="gameSelect" style="display:none;background:var(--card);color:var(--foreground);border:1px solid var(--border);border-radius:8px;padding:5px 8px;font-size:12px;"></select>
        <button id="cinemaBtn" class="tb-btn" title="切换宽屏牌桌视图">🎥 宽屏牌桌</button>
        <label class="tb-btn">
          📂 导入 replay.jsonl
          <input id="fileInput" type="file" accept=".jsonl,.json,.txt" style="display:none;" />
        </label>
        <button id="exportBtn" class="tb-btn tb-btn-pri">📋 导出评审报告</button>
        __THEME_BTN__
      </div>
    </div>

    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
      <button id="btnFirst" class="tb-btn" title="第一步">⏮</button>
      <button id="btnPrev" class="tb-btn" title="上一步 (←)">◀ 上一步</button>
      <button id="btnPlay" class="tb-btn tb-btn-pri" title="自动演播 (Space)">▶ 演播</button>
      <select id="speedSelect" class="tb-btn" title="演播速度" style="padding:4px 6px;">
        <option value="3200">0.6x 慢速</option>
        <option value="2200" selected>1.0x 标准</option>
        <option value="1200">2.0x 快速</option>
      </select>
      <button id="btnNext" class="tb-btn" title="下一步 (→)">下一步 ▶</button>
      <button id="btnNextKey" class="tb-btn" title="跳到下一个关键决策 (N)">⚡ 下一关键步</button>
      <button id="btnLast" class="tb-btn" title="最后一步">⏭</button>
      <input id="stepSlider" type="range" min="0" max="0" value="0" style="flex:1;min-width:120px;accent-color:var(--primary);" />
      <span id="stepCounter" style="font-size:12px;font-family:monospace;font-variant-numeric:tabular-nums;white-space:nowrap;"></span>
    </div>

    <!-- Filters + Turning Points Strip -->
    <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:7px;">
      <div id="filterBar" style="display:flex;flex-wrap:nowrap;overflow-x:auto;gap:5px;padding-bottom:1px;"></div>
      <div id="turningPointsBar" style="display:flex;flex-wrap:nowrap;overflow-x:auto;gap:5px;align-items:center;"></div>
    </div>
  </div>

  <!-- Main Responsive Split: Left = Real Arena Playmat, Right = Always-On Brain + Tabbed Inspector -->
  <div id="mainGrid" style="display:grid;grid-template-columns:1fr;gap:11px;">
    <!-- LEFT: MTG ARENA 4-PLAYER PLAYMAT -->
    <div class="playmat" id="playmat">
      <svg class="arrow-layer" id="arrowSvg"></svg>

      <!-- Plain-Chinese Play-by-Play Commentary + Step-to-Step Delta Strip -->
      <div style="position:relative;z-index:2;background:color-mix(in srgb, var(--card) 96%, transparent);border:1px solid var(--border);border-left:4px solid var(--primary);border-radius:9px;padding:8px 12px;display:flex;flex-direction:column;gap:5px;">
        <div id="commentaryBox" style="font-size:13px;line-height:1.5;"></div>
        <div id="deltaStrip" style="display:none;flex-wrap:wrap;align-items:center;gap:5px;padding-top:4px;border-top:1px dashed var(--border);"></div>
      </div>

      <!-- TOP: 3 Opponents Facing You -->
      <div class="opp-row" id="oppRow"></div>

      <!-- Optional Graveyard Drawer (Opened by clicking any seat's 🪦 pill) -->
      <div id="graveyardDrawer" style="display:none;position:relative;z-index:5;background:var(--card);border:1.5px solid var(--accent);border-radius:10px;padding:8px 10px;flex-direction:column;gap:6px;"></div>

      <!-- CENTER: Phase Rail + Stack / Tutor Cards / Combat Clash -->
      <div style="position:relative;z-index:2;background:color-mix(in srgb, var(--card) 88%, transparent);border:1px dashed var(--border);border-radius:10px;padding:7px 10px;display:flex;flex-direction:column;gap:7px;">
        <div class="phase-rail" id="phaseRail"></div>
        <div id="centerArena" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;min-height:28px;"></div>
      </div>

      <!-- BOTTOM: AI Battlefield + Fanned Classic MTG Hand -->
      <div id="aiSeatZone" style="position:relative;z-index:2;"></div>
    </div>

    <!-- RIGHT DOCK: Always-Visible Decision Microscope & 1-Key Rating + 3-Tab Inspector -->
    <div id="rightDock" style="display:flex;flex-direction:column;gap:9px;min-width:0;">
      <!-- Decision Microscope + Quick 1-Key Verdict -->
      <div style="background:var(--card);border:1px solid var(--border);border-radius:11px;padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span id="surfaceBadge" style="font-size:12px;padding:2px 8px;border-radius:6px;font-weight:700;"></span>
            <span id="searchBadge" style="font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--border);"></span>
          </div>
          <span id="brainQuick" style="font-size:12px;font-family:monospace;color:var(--muted-foreground);"></span>
        </div>
        <div id="overruleBanner" style="display:none;font-size:12px;padding:6px 10px;border-radius:8px;border:1px solid var(--accent);background:color-mix(in srgb, var(--accent) 14%, var(--card));"></div>
        <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;color:var(--muted-foreground);">
          <span>悬停候选动作可在牌桌预览指向箭头</span>
          <span><span style="color:var(--chart-1);font-weight:700;">■ Prior</span> · <span style="color:var(--success);font-weight:700;">■ MCTS</span></span>
        </div>
        <div id="optionsList" style="display:flex;flex-direction:column;gap:5px;"></div>

        <!-- Always-Visible 1-Key Scoring Bar -->
        <div style="padding-top:6px;border-top:1px dashed var(--border);display:flex;flex-direction:column;gap:5px;">
          <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;">
            <span style="font-weight:700;">🧑‍⚖️ 快捷打分 <span style="font-weight:400;color:var(--muted-foreground);">(键盘 1 / 2 / 3)</span></span>
            <div id="reviewTally" style="display:flex;gap:8px;font-variant-numeric:tabular-nums;"></div>
          </div>
          <div id="verdictBtns" style="display:flex;gap:6px;">
            <button data-v="good" class="tb-btn" style="flex:1;justify-content:center;">👍 好棋 [1]</button>
            <button data-v="ok" class="tb-btn" style="flex:1;justify-content:center;">🤔 商榷 [2]</button>
            <button data-v="blunder" class="tb-btn" style="flex:1;justify-content:center;">❌ 失误 [3]</button>
          </div>
        </div>
      </div>

      <!-- Ergonomic 3-Tab Inspector (Card Zoom / Win Curve & Audit / Detailed Notes) -->
      <div style="background:var(--card);border:1px solid var(--border);border-radius:11px;padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
        <div class="dock-tabs">
          <button class="dock-tab active" data-tab="zoom">🃏 卡牌详情</button>
          <button class="dock-tab" data-tab="stats">📈 胜率与体检</button>
          <button class="dock-tab" data-tab="notes">📝 详细评语</button>
        </div>

        <!-- Tab 1: Card Zoom / Oracle Inspector -->
        <div id="tab-zoom" style="display:flex;flex-direction:column;gap:7px;">
          <div id="cardZoomBox" style="border-radius:9px;border:2px solid var(--border);background:var(--background);padding:9px 11px;display:flex;flex-direction:column;gap:7px;">
            <div style="font-size:12px;color:var(--muted-foreground);">🔍 悬停或点击桌面任意卡牌，在此查看 Scryfall 原画与官方规则（Oracle Text）</div>
          </div>
        </div>

        <!-- Tab 2: 4-Seat Win Curve + Whole-Game AI Capability Audit -->
        <div id="tab-stats" style="display:none;flex-direction:column;gap:9px;">
          <div style="display:flex;flex-direction:column;gap:5px;">
            <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:5px;font-size:12px;">
              <span style="font-weight:700;">📈 全场 4 席 NN 预测胜率走势（点击跳转）</span>
              <div id="chartLegend" style="display:flex;flex-wrap:wrap;gap:7px;"></div>
            </div>
            <svg id="timelineSvg" viewBox="0 0 600 120" style="width:100%;height:120px;display:block;cursor:pointer;"></svg>
          </div>
          <div id="auditSummary" style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;"></div>
        </div>

        <!-- Tab 3: Detailed Tags, Notes & Reviewed-Steps Jump List -->
        <div id="tab-notes" style="display:none;flex-direction:column;gap:8px;">
          <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;">
            <span style="font-weight:700;">选择能力标签</span>
            <span id="savedHint" style="color:var(--muted-foreground);">已自动本地暂存</span>
          </div>
          <div id="tagBtns" style="display:flex;flex-wrap:wrap;gap:5px;"></div>
          <textarea id="noteInput" rows="3" placeholder="记录这步的战术点评（例如：解掉拉斯莉挡住下回合造兵 / 留费防扫场很聪明）..." style="width:100%;background:var(--background);color:var(--foreground);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font-size:12px;resize:vertical;"></textarea>
          <div id="reviewedList" style="display:flex;flex-direction:column;gap:4px;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Export Modal -->
<div id="exportModal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,0.62);z-index:60;align-items:center;justify-content:center;padding:16px;">
  <div style="background:var(--card);border:1px solid var(--border);border-radius:12px;max-width:720px;width:100%;padding:14px 16px;display:flex;flex-direction:column;gap:10px;max-height:85vh;">
    <div style="display:flex;align-items:center;justify-content:space-between;">
      <span style="font-size:15px;font-weight:700;">📋 人工能力评估报告（Markdown）</span>
      <button id="closeModal" class="tb-btn">关闭</button>
    </div>
    <textarea id="exportText" rows="14" readonly style="width:100%;background:var(--background);color:var(--foreground);border:1px solid var(--border);border-radius:8px;padding:10px;font-family:monospace;font-size:12px;"></textarea>
    <div style="display:flex;justify-content:flex-end;gap:8px;">
      <button id="copyExport" class="tb-btn tb-btn-pri">复制 Markdown</button>
      <button id="downloadExport" class="tb-btn">下载 .md 文件</button>
    </div>
  </div>
</div>

<script>
window.REPLAY_DATA = __EMBEDDED_JSON__;

(function() {
  const USE_SCRYFALL = __USE_SCRYFALL__;
  const SEAT_COLORS = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)'];
  const REVIEW_TAGS = ['大局观/威胁评估', '出牌时机', '目标选择', '导师/弃牌选择', '攻防计算', '留费/Pass判断', '委托回退'];
  const FILTERS = [
    { id: 'all', label: '全部' },
    { id: 'active', label: '🎯 主动' },
    { id: 'overrule', label: '⚡ MCTS改判' },
    { id: 'combat', label: '⚔️ 战斗' },
    { id: 'choice', label: '📚 子决策' },
    { id: 'delegate', label: '🤖 委托' },
    { id: 'reviewed', label: '📝 已评' },
  ];
  const PHASES = [
    { id: 'UPKEEP', label: '维持/抓牌', match: ['UNTAP', 'UPKEEP', 'DRAW'] },
    { id: 'MAIN1', label: '主阶段 1', match: ['MAIN1'] },
    { id: 'COMBAT', label: '战斗阶段', match: ['COMBAT_BEGIN', 'COMBAT_DECLARE_ATTACKERS', 'COMBAT_DECLARE_BLOCKERS', 'COMBAT_FIRST_STRIKE_DAMAGE', 'COMBAT_DAMAGE', 'COMBAT_END'] },
    { id: 'MAIN2', label: '主阶段 2', match: ['MAIN2'] },
    { id: 'END', label: '结束阶段', match: ['END_OF_TURN', 'CLEANUP'] },
  ];
  const KW_ZH = {
    'Flying': '🪽飞', 'Trample': '🦶践踏', 'Deathtouch': '☠️死触', 'Lifelink': '💖系命',
    'Vigilance': '🛡️警戒', 'First Strike': '⚡先攻', 'Double Strike': '⚔️连击',
    'Haste': '💨敏捷', 'Menace': '👁️威慑', 'Indestructible': '✨不灭', 'Hexproof': '🔒辟邪', 'Reach': '🏹延势'
  };

  let data = window.REPLAY_DATA;
  let gameIdx = 0;
  let filterId = 'all';
  let filteredIndices = [];
  let cursor = 0;
  let playTimer = null;
  let hoverOptIdx = null;
  let pinnedCard = null;
  let activeTab = 'zoom';
  let cinemaMode = false;
  let openGySeat = null;
  const reviews = {};

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  const escSel = (v) => (typeof CSS !== 'undefined' && CSS.escape) ? CSS.escape(String(v)) : String(v).replace(/["\\]/g, '\\$&');

  function storageKey(g) { return 'mtg_edh_reviews_v2_' + (g.game_id || 'default'); }
  function loadSavedReviews(g) {
    try {
      const raw = window.localStorage && localStorage.getItem(storageKey(g));
      if (!raw) return;
      const obj = JSON.parse(raw);
      if (obj && typeof obj === 'object') Object.assign(reviews, obj);
    } catch (_) {}
  }
  function persistReviews(g) {
    try {
      if (!window.localStorage) return;
      const prefix = `${g.game_id}:`;
      const out = {};
      for (const [k, v] of Object.entries(reviews)) {
        if (k.startsWith(prefix)) out[k] = v;
      }
      localStorage.setItem(storageKey(g), JSON.stringify(out));
    } catch (_) {}
  }

  function syncLayout() {
    const g = $('mainGrid');
    const rd = $('rightDock');
    if (cinemaMode) {
      g.style.gridTemplateColumns = '1fr';
      if (rd) rd.style.maxWidth = '960px';
    } else if (window.innerWidth >= 1080) {
      g.style.gridTemplateColumns = 'minmax(0, 1.58fr) minmax(355px, 0.92fr)';
      g.style.alignItems = 'start';
      if (rd) rd.style.maxWidth = '';
    } else {
      g.style.gridTemplateColumns = '1fr';
      if (rd) rd.style.maxWidth = '';
    }
    requestAnimationFrame(drawArrows);
  }
  window.addEventListener('resize', syncLayout);

  const themeBtn = $('themeBtn');
  if (themeBtn) themeBtn.onclick = () => document.documentElement.classList.toggle('light');

  $('cinemaBtn').onclick = () => {
    cinemaMode = !cinemaMode;
    $('cinemaBtn').classList.toggle('tb-btn-on', cinemaMode);
    $('cinemaBtn').textContent = cinemaMode ? '📐 恢复分栏' : '🎥 宽屏牌桌';
    syncLayout();
  };

  function switchTab(tabId) {
    activeTab = tabId;
    document.querySelectorAll('.dock-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
    ['zoom', 'stats', 'notes'].forEach(t => {
      const el = $('tab-' + t);
      if (el) el.style.display = t === tabId ? 'flex' : 'none';
    });
    if (tabId === 'stats') renderTimelineAndAudit();
  }
  document.querySelectorAll('.dock-tab').forEach(btn => {
    btn.onclick = () => switchTab(btn.dataset.tab);
  });

  function curGame() { return (data.games && data.games[gameIdx]) || { steps: [], pod: [], card_db: {} }; }
  function cardInfo(name) { return (curGame().card_db && curGame().card_db[name]) || {}; }
  function revKey(g, st) { return `${g.game_id}:${st.step}`; }
  function isNonPass(s) { return s.surface !== 'priority' || s.chosen !== 1; }
  function isDelegated(s) { return s.chosen === 0; }

  function formatActionZh(label) {
    let s = String(label || '');
    if (s === 'Pass Priority') return '让过优先权 (Pass)';
    if (s.startsWith('Pass Priority (')) return '让过优先权 ' + s.slice('Pass Priority '.length);
    if (s === 'Delegate (Forge AI)') return '🤖 委托给 Forge AI';
    if (s === 'No Attackers') return '不进攻 (全员留防)';
    if (s.startsWith('No Blockers')) return s.replace('No Blockers', '不阻挡');
    s = s.replace(/^Cast\s+/, '⚡ 施放 ');
    s = s.replace(/^Play\s+/, '🏔️ 下地 ');
    s = s.replace(/^Equip\s+/, '🔧 佩带 ');
    s = s.replace(/^Activate\s+/, '⚙️ 启动 ');
    s = s.replace(/^Attack:\s*/, '⚔️ 进攻：');
    s = s.replace(/^Block:\s*/, '🛡️ 阻挡：');
    s = s.replace(/\s+blocks\s+/, ' 阻挡 ');
    return s;
  }

  function colorTheme(colorsStr, kind) {
    const c = String(colorsStr || '').toUpperCase();
    if (kind === 'Land' || c === 'L') return { frame: '#a68b5b', art: 'linear-gradient(135deg, #5c4b32 0%, #3a3122 100%)' };
    if (c.length >= 2) return { frame: '#d4af37', art: 'linear-gradient(135deg, #7c5c19 0%, #4b3612 100%)' };
    if (c === 'W') return { frame: '#e8dfc5', art: 'linear-gradient(135deg, #b7a982 0%, #6f654b 100%)' };
    if (c === 'U') return { frame: '#3b82f6', art: 'linear-gradient(135deg, #1d4ed8 0%, #102a5c 100%)' };
    if (c === 'B') return { frame: '#8b5cf6', art: 'linear-gradient(135deg, #3b2358 0%, #1a1126 100%)' };
    if (c === 'R') return { frame: '#ef4444', art: 'linear-gradient(135deg, #991b1b 0%, #4c1111 100%)' };
    if (c === 'G') return { frame: '#22c55e', art: 'linear-gradient(135deg, #166534 0%, #0d3b20 100%)' };
    return { frame: '#94a3b8', art: 'linear-gradient(135deg, #475569 0%, #1e293b 100%)' };
  }

  function cardArtSvg(name, kind, colors, isCommander) {
    const n = String(name || '').toLowerCase();
    const c = String(colors || '').toUpperCase();
    const accent = kind === 'Land' || c === 'L' ? '#e7c98f' : c.length >= 2 ? '#fde68a' : c === 'W' ? '#fef3c7' : c === 'U' ? '#93c5fd' : c === 'B' ? '#d8b4fe' : c === 'R' ? '#fca5a5' : c === 'G' ? '#86efac' : '#e2e8f0';
    let motif = '';
    if (isCommander) {
      motif = `<path d="M26 42 L34 18 L48 31 L60 12 L72 31 L86 18 L94 42 Z" fill="${accent}" fill-opacity="0.88" /><rect x="26" y="43" width="68" height="6" rx="2" fill="${accent}" />`;
    } else if (kind === 'Artifact' || n.includes('sword') || n.includes('ring') || n.includes('boots') || n.includes('blade')) {
      motif = `<circle cx="60" cy="28" r="15" fill="none" stroke="${accent}" stroke-width="4" /><path d="M38 46 L82 10" stroke="#fff" stroke-width="3" stroke-linecap="round" />`;
    } else if (kind === 'Instant' || kind === 'Sorcery') {
      motif = `<path d="M67 5 L42 30 L57 30 L49 52 L80 24 L63 24 Z" fill="${accent}" />`;
    } else if (kind === 'Land') {
      motif = `<path d="M8 52 L38 16 L60 40 L82 20 L112 52 Z" fill="${accent}" fill-opacity="0.65" />`;
    } else {
      motif = `<path d="M60 10 L78 17 V30 C78 40 69 47 60 50 C51 47 42 40 42 30 V17 Z" fill="${accent}" fill-opacity="0.35" stroke="${accent}" stroke-width="2" />`;
    }
    return `<svg viewBox="0 0 120 56" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><circle cx="60" cy="18" r="46" fill="#ffffff" fill-opacity="0.11" />${motif}</svg>`;
  }

  function renderManaPips(manaStr) {
    if (!manaStr) return '';
    const tokens = String(manaStr).match(/\{[^}]+\}|[0-9]+|[WUBRGCX]/gi) || [];
    const styles = { W: 'background:#f8f4e3;color:#222;', U: 'background:#2563eb;color:#fff;', B: 'background:#27272a;color:#f4f4f5;', R: 'background:#dc2626;color:#fff;', G: 'background:#16a34a;color:#fff;' };
    return tokens.slice(0, 5).map(tok => {
      const clean = tok.replace(/[{}]/g, '').toUpperCase();
      return `<span class="mana-pip" style="${styles[clean] || 'background:#9ca3af;color:#111;'}">${esc(clean)}</span>`;
    }).join('');
  }

  function cardArtImgHtml(name, info, styleAttr) {
    const embedded = info && info.art_data_uri;
    const src = embedded ? embedded : (USE_SCRYFALL ? `https://api.scryfall.com/cards/named?exact=${encodeURIComponent(name)}&format=image&version=art_crop` : '');
    if (!src) return '';
    return `<img src="${src}"${embedded ? '' : ' loading="lazy"'} alt="${esc(name)}"${styleAttr ? ` style="${styleAttr}"` : ''} onerror="this.remove()" />`;
  }

  function inferKind(opts, info) {
    if (opts.kind) return opts.kind;
    const tl = (info && info.type_line) || '';
    if (tl.includes('Creature')) return 'Creature';
    if (tl.includes('Instant')) return 'Instant';
    if (tl.includes('Sorcery')) return 'Sorcery';
    if (tl.includes('Artifact')) return 'Artifact';
    if (tl.includes('Enchantment')) return 'Enchantment';
    if (tl.includes('Planeswalker')) return 'PW';
    if (tl.includes('Land')) return 'Land';
    return 'Card';
  }

  /* MTG Arena Art-First Battlefield Tile */
  function renderBattlefieldTile(opts) {
    const info = cardInfo(opts.name);
    const kind = inferKind(opts, info);
    const colors = opts.colors || info.colors || (kind === 'Land' ? 'L' : 'C');
    const theme = colorTheme(colors, kind);
    const cls = ['bf-tile'];
    if (opts.tapped) cls.push('is-tapped');
    if (opts.isNew) cls.push('is-new');
    if (opts.chosen) cls.push('is-chosen-card');
    if (opts.targeted) cls.push('is-target-card');
    if (opts.attacking) cls.push('is-attacker-card');
    if (opts.blocking) cls.push('is-blocker-card');

    const ptStr = opts.pt || (opts.power !== undefined ? `${opts.power}/${opts.toughness}${opts.damage > 0 ? `(-${opts.damage})` : ''}` : (opts.loyalty !== undefined ? `L${opts.loyalty}` : ''));
    const kws = [];
    if (opts.commander) kws.push('👑');
    if (opts.sick) kws.push('💤');
    if (opts.tapped) kws.push('⤵');
    for (const k of (opts.keywords || []).slice(0, 2)) kws.push(KW_ZH[k] || k);
    const topBadge = opts.topBadge
      ? `<div class="mtg-badge-top" style="background:${opts.topBadgeBg || '#15803d'};color:${opts.topBadgeFg || '#ffffff'};">${opts.topBadge}</div>`
      : (opts.isNew ? '<div class="mtg-badge-top" style="background:#d97706;color:#ffffff;">✨ 新进场</div>' : '');

    return `
      <div class="${cls.join(' ')}" data-cardname="${esc(opts.name)}" data-seat="${opts.seat ?? ''}" data-zone="bf" style="--c-frame:${theme.frame};--c-art:${theme.art};">
        ${topBadge}
        <div class="bf-tile-inner">
          ${cardArtImgHtml(opts.name, info, '')}
          ${cardArtSvg(opts.name, kind, colors, !!opts.commander)}
          <div class="bf-tile-top" title="${esc(opts.name)}">${esc(opts.name)}</div>
          <div class="bf-tile-bot">
            <div class="bf-tile-kws">${kws.map(x => `<span>${esc(x)}</span>`).join('')}</div>
            ${ptStr ? `<div class="bf-pt ${opts.ptBuffed ? 'is-buffed' : ''}">${opts.ptBuffed ? '↑' : ''}${esc(ptStr)}</div>` : `<span style="font-size:12px;color:#e2e8f0;font-weight:700;">${kind === 'Artifact' ? '⚙️' : kind === 'Enchantment' ? '🔮' : kind === 'PW' ? '✨' : ''}</span>`}
          </div>
        </div>
      </div>
    `;
  }

  /* Classic Full-Frame MTG Hand / Showcase Card */
  function renderHandCard(opts) {
    const info = cardInfo(opts.name);
    const kind = inferKind(opts, info);
    const colors = opts.colors || info.colors || (kind === 'Land' ? 'L' : 'C');
    const mana = opts.mana !== undefined ? opts.mana : (info.mana || '');
    const theme = colorTheme(colors, kind);
    const cls = ['mtg-card'];
    if (opts.playable) cls.push('is-playable');
    if (opts.chosen) cls.push('is-chosen-card');
    const ptStr = opts.pt || info.pt || '';
    const topBadge = opts.topBadge
      ? `<div class="mtg-badge-top" style="background:${opts.topBadgeBg || '#15803d'};color:${opts.topBadgeFg || '#ffffff'};">${opts.topBadge}</div>`
      : '';
    return `
      <div class="${cls.join(' ')}" data-cardname="${esc(opts.name)}" data-seat="${opts.seat ?? ''}" data-zone="${opts.zone || 'hand'}" style="--c-frame:${theme.frame};--c-art:${theme.art};">
        ${topBadge}
        <div class="mtg-title-bar"><span class="mtg-name" title="${esc(opts.name)}">${esc(opts.name)}</span></div>
        <div style="display:flex;align-items:center;justify-content:flex-end;gap:2px;min-height:16px;">${renderManaPips(mana)}</div>
        <div class="mtg-art">${cardArtImgHtml(opts.name, info, '')}${cardArtSvg(opts.name, kind, colors, (info.type_line || '').includes('Legendary'))}</div>
        <div class="mtg-type-row">${esc(kind || 'Card')}</div>
        <div class="mtg-footer">${ptStr ? `<div class="mtg-pt-badge">${esc(ptStr)}</div>` : ''}</div>
      </div>
    `;
  }

  function showCardZoom(cardName, focusTab) {
    if (!cardName) return;
    pinnedCard = cardName;
    if (focusTab && activeTab !== 'zoom') switchTab('zoom');
    const info = cardInfo(cardName);
    const kind = inferKind({}, info);
    const theme = colorTheme(info.colors || 'C', kind);
    const box = $('cardZoomBox');
    box.style.borderColor = theme.frame;
    box.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
        <strong style="font-size:14px;">${esc(cardName)}</strong>
        <div style="display:flex;gap:3px;">${renderManaPips(info.mana || '')}</div>
      </div>
      <div style="position:relative;height:172px;border-radius:7px;overflow:hidden;border:1.5px solid ${theme.frame};background:${theme.art};">
        ${cardArtImgHtml(cardName, info, 'position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center 20%;z-index:2;')}
        ${cardArtSvg(cardName, kind, info.colors || 'C', (info.type_line || '').includes('Legendary'))}
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;color:var(--muted-foreground);border-bottom:1px solid var(--border);padding-bottom:4px;">
        <span>${esc(info.type_line || 'MTG Card')}</span>
        ${info.pt ? `<strong style="color:var(--foreground);font-family:monospace;">⚔️ ${esc(info.pt)}</strong>` : (info.loyalty !== undefined ? `<strong style="color:var(--accent);">✨ Loyalty ${info.loyalty}</strong>` : '')}
      </div>
      <div style="font-size:12px;white-space:pre-line;line-height:1.55;">${esc(info.oracle || '（真实对局由 Forge 自动附带完整官方 Oracle 文本）')}</div>
      <div style="font-size:12px;color:var(--muted-foreground);text-align:right;">🖼️ Scryfall 官方卡图</div>
    `;
  }

  /* Automatic Step-to-Step Board Diff */
  function computeBoardDiff(prevSt, curSt) {
    const out = { lifeDelta: {}, newCards: {}, buffedPts: {}, events: [] };
    if (!prevSt || !curSt) return out;
    const prevBySeat = {};
    for (const s of (prevSt.seats || [])) prevBySeat[s.seat] = s;
    for (const cur of (curSt.seats || [])) {
      const prev = prevBySeat[cur.seat];
      if (!prev) continue;
      const dl = (cur.life ?? 0) - (prev.life ?? 0);
      if (dl !== 0) {
        out.lifeDelta[cur.seat] = dl;
        out.events.push({ text: `❤️ S${cur.seat} 生命 ${prev.life}→${cur.life} (${dl > 0 ? '+' + dl : dl})`, col: dl < 0 ? 'var(--error)' : 'var(--success)' });
      }
      const prevMap = {};
      for (const c of (prev.creatures || [])) prevMap[c.name] = { p: c.power, t: c.toughness };
      for (const o of (prev.others || [])) prevMap[o.name] = { o: true };

      const curNames = new Set();
      out.newCards[cur.seat] = new Set();
      out.buffedPts[cur.seat] = new Set();
      for (const c of (cur.creatures || [])) {
        curNames.add(c.name);
        if (!prevMap[c.name]) {
          out.newCards[cur.seat].add(c.name);
          out.events.push({ text: `✨ S${cur.seat} 进场 ${c.name} (${c.power}/${c.toughness})`, col: 'var(--warning)' });
        } else if (prevMap[c.name].p !== undefined && (c.power > prevMap[c.name].p || c.toughness > prevMap[c.name].t)) {
          out.buffedPts[cur.seat].add(c.name);
          out.events.push({ text: `💪 ${c.name} ${prevMap[c.name].p}/${prevMap[c.name].t}→${c.power}/${c.toughness}`, col: 'var(--success)' });
        }
      }
      for (const o of (cur.others || [])) {
        curNames.add(o.name);
        if (!prevMap[o.name]) {
          out.newCards[cur.seat].add(o.name);
          out.events.push({ text: `✨ S${cur.seat} 进场 ${o.name}`, col: 'var(--warning)' });
        }
      }
      for (const oldName of Object.keys(prevMap)) {
        if (!curNames.has(oldName)) {
          out.events.push({ text: `↩️ S${cur.seat} ${oldName} 离场`, col: 'var(--muted-foreground)' });
        }
      }
    }
    return out;
  }

  function buildChineseCommentary(st) {
    if (st.narrative) return st.narrative;
    const opts = st.options || [];
    const chosenOpt = opts.find(o => o.idx === st.chosen) || { label: '?' };
    const priorOpt = opts.find(o => o.idx === st.prior_best);
    const wp = ((st.nn_seat_win_probs || [0.25,0.25,0.25,0.25])[st.actor_seat] * 100).toFixed(1);
    const pPct = ((chosenOpt.prior || 0) * 100).toFixed(0);
    const mPct = (st.searched && chosenOpt.mcts !== undefined) ? ((chosenOpt.mcts || 0) * 100).toFixed(0) : null;
    if (st.mcts_overruled && priorOpt) {
      return `<strong>⚡ MCTS 关键改判（Turn ${st.turn}）</strong>：神经网络直觉原本偏向 <code>${esc(formatActionZh(priorOpt.label))}</code>（${((priorOpt.prior||0)*100).toFixed(0)}%），经 <strong>Gumbel MCTS 搜索推演后改选</strong> <strong style="color:var(--success);">${esc(formatActionZh(chosenOpt.label))}</strong>（搜索后验 ${mPct}%），当前预测胜率 <strong>${wp}%</strong>。`;
    }
    return `<strong>Turn ${st.turn} · ${esc(st.prompt)}</strong>：AI 执行 <strong style="color:var(--success);">${esc(formatActionZh(chosenOpt.label))}</strong>（${mPct !== null ? `Prior ${pPct}% → MCTS ${mPct}%` : `Prior ${pPct}%`}），预测胜率 <strong>${wp}%</strong>。`;
  }

  function computeFiltered() {
    const g = curGame(), steps = g.steps || [];
    filteredIndices = [];
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      const ok =
        filterId === 'all' ? true :
        filterId === 'active' ? isNonPass(s) :
        filterId === 'overrule' ? !!s.mcts_overruled :
        filterId === 'combat' ? (s.surface === 'attack' || s.surface === 'block') :
        filterId === 'choice' ? s.surface === 'choice' :
        filterId === 'delegate' ? isDelegated(s) :
        filterId === 'reviewed' ? !!(reviews[revKey(g, s)] && (reviews[revKey(g, s)].verdict || reviews[revKey(g, s)].note)) : true;
      if (ok) filteredIndices.push(i);
    }
    if (cursor >= filteredIndices.length) cursor = Math.max(0, filteredIndices.length - 1);
  }

  function renderTurningPoints() {
    const g = curGame(), steps = g.steps || [], sub = g.subject_seat ?? 0;
    const pts = [];
    for (let i = 0; i < steps.length; i++) {
      const st = steps[i];
      const wp = (st.nn_seat_win_probs || [])[sub] ?? 0.25;
      const prevWp = i > 0 ? ((steps[i - 1].nn_seat_win_probs || [])[sub] ?? 0.25) : wp;
      const swing = (wp - prevWp) * 100;
      if (st.mcts_overruled) pts.push({ i, label: `⚡ T${st.turn} 改判`, col: 'var(--accent)' });
      else if (isDelegated(st)) pts.push({ i, label: `🤖 T${st.turn} 委托`, col: 'var(--error)' });
      else if (Math.abs(swing) >= 12) pts.push({ i, label: `${swing > 0 ? '📈' : '📉'} T${st.turn} ${swing > 0 ? '+' : ''}${swing.toFixed(0)}%`, col: swing > 0 ? 'var(--success)' : 'var(--error)' });
    }
    const bar = $('turningPointsBar');
    if (!pts.length) { bar.innerHTML = ''; return; }
    bar.innerHTML = `<span style="font-size:12px;color:var(--muted-foreground);white-space:nowrap;">关键点：</span>` + pts.slice(0, 7).map(p =>
      `<button data-jump="${p.i}" style="border:1px solid ${p.col};background:color-mix(in srgb, ${p.col} 12%, var(--card));color:var(--foreground);border-radius:999px;padding:2px 8px;font-size:12px;cursor:pointer;white-space:nowrap;font-weight:600;">${p.label}</button>`
    ).join('');
    bar.querySelectorAll('button').forEach(btn => {
      btn.onclick = () => {
        const idx = Number(btn.dataset.jump);
        if (filterId !== 'all') { filterId = 'all'; computeFiltered(); }
        cursor = Math.max(0, Math.min(filteredIndices.length - 1, idx));
        hoverOptIdx = null;
        renderAll();
      };
    });
  }

  function renderGraveyardDrawer(st) {
    const drawer = $('graveyardDrawer');
    if (openGySeat === null) { drawer.style.display = 'none'; return; }
    const seat = (st.seats || []).find(s => s.seat === openGySeat);
    if (!seat) { drawer.style.display = 'none'; return; }
    const gy = seat.graveyard || [];
    drawer.style.display = 'flex';
    drawer.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;">
        <strong>🪦 S${seat.seat} · ${esc(seat.deck)} 坟墓场（共 ${seat.graveyard_count} 张${gy.length ? `，显示最近 ${gy.length} 张` : ''}）</strong>
        <button id="closeGyBtn" class="tb-btn" style="padding:2px 8px;">关闭</button>
      </div>
      <div style="display:flex;flex-wrap:nowrap;overflow-x:auto;gap:8px;padding:6px 2px;">
        ${gy.length ? gy.map(nm => renderBattlefieldTile({ name: nm, seat: seat.seat })).join('') : '<span style="font-size:12px;color:var(--muted-foreground);">（坟墓场暂无记录牌面）</span>'}
      </div>
    `;
    $('closeGyBtn').onclick = () => { openGySeat = null; drawer.style.display = 'none'; requestAnimationFrame(drawArrows); };
    bindCardInteractions();
  }

  function renderSeatCard(seat, st, activeOpt, playableNames, diff) {
    const s = seat.seat, isAi = !!seat.is_ai, isTurn = s === st.active_seat, alive = seat.alive !== false;
    const wp = (((st.nn_seat_win_probs || [0.25,0.25,0.25,0.25])[s] ?? 0) * 100).toFixed(1);
    const arrows = (activeOpt && activeOpt.arrows) || [];
    const targetedSeatDirect = arrows.some(a => a.to_seat === s && !a.to_card);
    const targetCardNames = new Set(arrows.filter(a => a.to_seat === s && a.to_card).map(a => a.to_card));
    const attackCardNames = new Set(arrows.filter(a => a.from_seat === s && a.kind === 'attack' && a.from_card).map(a => a.from_card));
    const blockCardNames = new Set(arrows.filter(a => a.from_seat === s && a.kind === 'block' && a.from_card).map(a => a.from_card));
    const chosenSrc = (activeOpt && activeOpt.source_card) || null;
    const newSet = (diff && diff.newCards[s]) || new Set();
    const buffSet = (diff && diff.buffedPts[s]) || new Set();
    const lDelta = diff ? diff.lifeDelta[s] : 0;

    const zoneCls = ['seat-zone'];
    if (isAi) zoneCls.push('is-ai');
    if (isTurn) zoneCls.push('is-turn');
    if (targetedSeatDirect) zoneCls.push('is-target');
    if (!alive) zoneCls.push('is-dead');

    const cmdsHtml = (seat.commanders || []).map(c =>
      `<span class="tb-btn" style="padding:1px 7px;font-size:12px;" data-cardname="${esc(c.name)}">👑 ${esc(c.name)} <span style="color:var(--muted-foreground);">[${c.zone === 'Battlefield' ? '在场' : c.zone === 'Command' ? '统帅区' : esc(c.zone)}]</span></span>`
    ).join('');

    const landTiles = Array.from({ length: Math.min(10, seat.lands_total || 0) }, (_, idx) => {
      const untapped = idx < (seat.lands_untapped || 0);
      return `<span title="${untapped ? '未横置地' : '已横置地'}" style="display:inline-block;width:9px;height:12px;border-radius:2px;border:1px solid ${untapped ? '#16a34a' : 'var(--border)'};background:${untapped ? 'color-mix(in srgb, #16a34a 65%, var(--card))' : 'transparent'};transform:${untapped ? 'none' : 'rotate(22deg)'};opacity:${untapped ? 1 : 0.45};"></span>`;
    }).join('');

    const creaturesHtml = (seat.creatures || []).map(c => renderBattlefieldTile({
      name: c.name, colors: c.colors, kind: 'Creature', seat: s,
      power: c.power, toughness: c.toughness, damage: c.damage, tapped: c.tapped, sick: c.sick,
      commander: c.commander, keywords: c.keywords,
      isNew: newSet.has(c.name), ptBuffed: buffSet.has(c.name),
      targeted: targetCardNames.has(c.name), attacking: attackCardNames.has(c.name), blocking: blockCardNames.has(c.name),
      topBadge: targetCardNames.has(c.name) ? '🎯 目标' : attackCardNames.has(c.name) ? '⚔️ 进攻' : blockCardNames.has(c.name) ? '🛡️ 阻挡' : '',
      topBadgeBg: targetCardNames.has(c.name) || attackCardNames.has(c.name) ? '#dc2626' : '#2563eb',
    })).join('');

    const othersHtml = (seat.others || []).map(o => renderBattlefieldTile({
      name: o.name, colors: o.colors, kind: o.kind, seat: s,
      tapped: o.tapped, loyalty: o.loyalty, commander: o.commander,
      isNew: newSet.has(o.name), targeted: targetCardNames.has(o.name),
      chosen: isAi && chosenSrc === o.name && st.surface === 'priority',
      topBadge: isAi && chosenSrc === o.name && st.surface === 'priority' ? '✓ 激活' : '',
      topBadgeBg: '#15803d',
    })).join('');

    const handHtml = isAi ? `
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;font-size:12px;color:var(--muted-foreground);margin-top:2px;">
        <span>🃏 <strong>AI 手牌</strong>（蓝光 = 可施放 · 绿抬 = 本步执行 · 点击看大图规则）</span>
        <span>可用法术力地 <strong>${seat.lands_untapped}/${seat.lands_total}</strong></span>
      </div>
      <div class="hand-tray">
        ${(seat.hand || []).length ? (seat.hand || []).map(hc => {
          const isCh = chosenSrc === hc.name && st.surface === 'priority';
          const isPl = playableNames.has(hc.name);
          return renderHandCard({
            name: hc.name, colors: hc.colors, mana: hc.mana, kind: hc.kind, seat: s, zone: 'hand',
            playable: isPl && !isCh, chosen: isCh,
            topBadge: isCh ? '✓ AI 打出' : (isPl ? '可施放' : ''),
            topBadgeBg: isCh ? '#15803d' : '#2563eb',
          });
        }).join('') : '<span style="font-size:12px;color:var(--muted-foreground);">手牌为空</span>'}
      </div>` : '';

    return `
      <div class="${zoneCls.join(' ')}" data-seat-box="${s}">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
          <div style="display:flex;align-items:center;gap:6px;min-width:0;flex-wrap:wrap;">
            <span style="width:10px;height:10px;border-radius:999px;background:${SEAT_COLORS[s]};flex-shrink:0;"></span>
            <strong style="font-size:13px;">S${s} · ${esc(seat.deck)}</strong>
            ${isAi ? '<span style="font-size:12px;padding:1px 7px;border-radius:999px;background:var(--primary);color:var(--primary-foreground);font-weight:700;">AI</span>' : ''}
            ${isTurn ? '<span style="font-size:12px;padding:1px 7px;border-radius:999px;background:#d97706;color:#ffffff;font-weight:700;">当前回合</span>' : ''}
            ${!alive ? '<span style="font-size:12px;color:var(--error);font-weight:700;">💀 出局</span>' : ''}
          </div>
          <div style="display:flex;align-items:center;gap:6px;font-variant-numeric:tabular-nums;">
            <span style="font-size:12px;padding:1px 7px;border-radius:999px;border:1px solid var(--border);font-family:monospace;font-weight:700;">${wp}%</span>
            <span style="font-size:15px;font-weight:800;color:${seat.life <= 12 ? 'var(--error)' : 'var(--foreground)'};">❤️ ${seat.life}</span>
            ${lDelta ? `<span style="font-size:12px;padding:0 5px;border-radius:999px;font-weight:800;background:${lDelta < 0 ? '#dc2626' : '#15803d'};color:#ffffff;">${lDelta > 0 ? '+' + lDelta : lDelta}</span>` : ''}
            ${(seat.cmd_dmg_taken || 0) > 0 ? `<span style="font-size:12px;color:var(--warning);font-weight:700;">⚔️${seat.cmd_dmg_taken}/21</span>` : ''}
          </div>
        </div>

        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:5px;font-size:12px;color:var(--muted-foreground);">
          <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
            <span>🏔️ ${seat.lands_untapped}/${seat.lands_total}</span>
            <span style="display:inline-flex;gap:2.5px;align-items:center;">${landTiles}</span>
            <span>· 🃏${seat.hand_count} · 📚${seat.library_count}</span>
            <button class="tb-btn" data-gy-seat="${s}" style="padding:1px 6px;font-size:12px;">🪦 ${seat.graveyard_count}</button>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:4px;">${cmdsHtml}</div>
        </div>

        <div class="bf-tray" style="min-height:${creaturesHtml || othersHtml ? '130px' : '28px'};">
          ${creaturesHtml}${othersHtml}${!creaturesHtml && !othersHtml ? '<span style="font-size:12px;color:var(--muted-foreground);">（战场暂无非地永久物）</span>' : ''}
        </div>
        ${handHtml}
      </div>
    `;
  }

  function syncPreviewHighlights(arrows, previewing) {
    const mat = $('playmat');
    if (!mat) return;
    mat.querySelectorAll('.is-preview-card').forEach(el => el.classList.remove('is-preview-card'));
    mat.querySelectorAll('.is-preview-target').forEach(el => el.classList.remove('is-preview-target'));
    if (!previewing || !arrows || !arrows.length) return;
    arrows.forEach(a => {
      if (a.from_card) {
        const sEl = mat.querySelector(`[data-seat="${a.from_seat}"][data-cardname="${escSel(a.from_card)}"]`);
        if (sEl) sEl.classList.add('is-preview-card');
      }
      if (a.to_card) {
        const tEl = mat.querySelector(`[data-seat="${a.to_seat}"][data-cardname="${escSel(a.to_card)}"]`);
        if (tEl) tEl.classList.add('is-preview-card');
      } else if (a.to_seat !== undefined && a.to_seat >= 0) {
        const box = mat.querySelector(`[data-seat-box="${a.to_seat}"]`);
        if (box) box.classList.add('is-preview-target');
      }
    });
  }

  function drawArrows() {
    const svg = $('arrowSvg'), mat = $('playmat');
    if (!svg || !mat || !filteredIndices.length) { if (svg) svg.innerHTML = ''; return; }
    const st = curGame().steps[filteredIndices[cursor]];
    if (!st) { svg.innerHTML = ''; return; }
    const opts = st.options || [];
    const previewing = hoverOptIdx !== null;
    const activeOpt = opts.find(o => o.idx === (previewing ? hoverOptIdx : st.chosen));
    const arrows = (activeOpt && activeOpt.arrows) || [];
    syncPreviewHighlights(arrows, previewing);
    if (!arrows.length) { svg.innerHTML = ''; return; }

    const mr = mat.getBoundingClientRect();
    svg.setAttribute('viewBox', `0 0 ${mr.width} ${mr.height}`);
    function findAnchor(seat, cardName, preferHand) {
      if (cardName) {
        const cn = escSel(cardName);
        const sel = preferHand ? `[data-seat="${seat}"][data-zone="hand"][data-cardname="${cn}"], [data-seat="${seat}"][data-cardname="${cn}"]` : `[data-seat="${seat}"][data-zone="bf"][data-cardname="${cn}"], [data-seat="${seat}"][data-cardname="${cn}"]`;
        const el = mat.querySelector(sel);
        if (el) { const r = el.getBoundingClientRect(); return { x: r.left - mr.left + r.width / 2, y: r.top - mr.top + r.height / 2 }; }
      }
      const box = mat.querySelector(`[data-seat-box="${seat}"]`);
      if (box) { const r = box.getBoundingClientRect(); return { x: r.left - mr.left + r.width / 2, y: r.top - mr.top + r.height * 0.36 }; }
      return null;
    }

    const colorMap = { attack: '#ef4444', block: '#2563eb', spell: '#9333ea', equip: '#d97706' };
    const verbMap = { attack: '⚔️ 进攻', block: '🛡️ 阻挡', spell: '⚡ 施放', equip: '🔧 佩带' };
    let defs = '<defs>';
    for (const [k, col] of Object.entries(colorMap)) {
      const c = previewing ? '#f59e0b' : col;
      defs += `<marker id="ah-${k}" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto"><path d="M0,0 L8,3.5 L0,7 Z" fill="${c}" /></marker>`;
    }
    defs += '</defs>';

    let paths = '';
    arrows.forEach((a, idx) => {
      const p1 = findAnchor(a.from_seat, a.from_card, a.kind === 'spell');
      const p2 = findAnchor(a.to_seat, a.to_card, false);
      if (!p1 || !p2) return;
      const mx = (p1.x + p2.x) / 2, my = (p1.y + p2.y) / 2 - 48 - (idx % 3) * 20;
      const col = previewing ? '#f59e0b' : (colorMap[a.kind] || '#9333ea');
      const dash = previewing ? 'stroke-dasharray="8 5"' : '';
      const d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
      paths += `<path d="${d}" fill="none" stroke="rgba(0,0,0,0.48)" stroke-width="6.5" stroke-linecap="round" ${dash} />`;
      paths += `<path d="${d}" fill="none" stroke="${col}" stroke-width="3.4" stroke-linecap="round" ${dash} marker-end="url(#ah-${a.kind || 'spell'})" opacity="0.96" />`;
      paths += `<circle cx="${p1.x.toFixed(1)}" cy="${p1.y.toFixed(1)}" r="5.5" fill="${col}" stroke="#ffffff" stroke-width="1.8" />`;
      const bx = 0.25 * p1.x + 0.5 * mx + 0.25 * p2.x, by = 0.25 * p1.y + 0.5 * my + 0.25 * p2.y;
      const label = previewing ? `👀 预览 · ${verbMap[a.kind] || '动作'}` : (a.label || verbMap[a.kind] || '动作');
      const pillW = Math.max(72, label.length * 10 + 16);
      paths += `<rect x="${(bx - pillW / 2).toFixed(1)}" y="${(by - 12).toFixed(1)}" width="${pillW}" height="22" rx="11" fill="${col}" stroke="#ffffff" stroke-width="1.4" />`;
      paths += `<text x="${bx.toFixed(1)}" y="${(by + 3).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="700">${esc(label)}</text>`;
    });
    svg.innerHTML = defs + paths;
  }

  function bindCardInteractions() {
    document.querySelectorAll('[data-cardname]').forEach(el => {
      el.onclick = (e) => { e.stopPropagation(); showCardZoom(el.dataset.cardname, true); };
      el.onmouseenter = () => showCardZoom(el.dataset.cardname, false);
    });
    document.querySelectorAll('[data-gy-seat]').forEach(btn => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const s = Number(btn.dataset.gySeat);
        openGySeat = (openGySeat === s) ? null : s;
        renderGraveyardDrawer(curGame().steps[filteredIndices[cursor]]);
        requestAnimationFrame(drawArrows);
      };
    });
    document.querySelectorAll('.bf-tray, .hand-tray').forEach(tr => { tr.onscroll = () => requestAnimationFrame(drawArrows); });
  }

  function renderFilters() {
    const g = curGame(), steps = g.steps || [];
    const counts = {
      all: steps.length, active: steps.filter(isNonPass).length,
      overrule: steps.filter(s => s.mcts_overruled).length,
      combat: steps.filter(s => s.surface === 'attack' || s.surface === 'block').length,
      choice: steps.filter(s => s.surface === 'choice').length,
      delegate: steps.filter(isDelegated).length,
      reviewed: steps.filter(s => { const r = reviews[revKey(g, s)]; return r && (r.verdict || r.note); }).length,
    };
    $('filterBar').innerHTML = FILTERS.map(f => {
      const active = f.id === filterId;
      return `<button data-f="${f.id}" style="border:1px solid ${active ? 'var(--primary)' : 'var(--border)'};background:${active ? 'var(--primary)' : 'var(--card)'};color:${active ? 'var(--primary-foreground)' : 'var(--foreground)'};border-radius:999px;padding:3px 9px;font-size:12px;cursor:pointer;white-space:nowrap;font-weight:${active ? '600' : '400'};">${f.label} (${counts[f.id]})</button>`;
    }).join('');
    $('filterBar').querySelectorAll('button').forEach(btn => {
      btn.onclick = () => {
        const oldReal = filteredIndices[cursor] ?? 0;
        filterId = btn.dataset.f;
        computeFiltered();
        const nearest = filteredIndices.findIndex(idx => idx >= oldReal);
        cursor = nearest >= 0 ? nearest : Math.max(0, filteredIndices.length - 1);
        hoverOptIdx = null;
        renderAll();
      };
    });
  }

  function renderTimelineAndAudit() {
    const g = curGame(), steps = g.steps || [], svg = $('timelineSvg');
    const W = 600, H = 120, PL = 34, PR = 10, PT = 12, PB = 20, plotW = W - PL - PR, plotH = H - PT - PB;
    $('chartLegend').innerHTML = (g.pod || ['S0','S1','S2','S3']).map((d, s) => `<span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:9px;height:3px;background:${SEAT_COLORS[s]};display:inline-block;"></span>S${s}${s === g.subject_seat ? '(AI)' : ''}</span>`).join('');

    let cGood = 0, cOk = 0, cBlunder = 0;
    for (const s of steps) { const r = reviews[revKey(g, s)]; if (!r) continue; if (r.verdict === 'good') cGood++; else if (r.verdict === 'ok') cOk++; else if (r.verdict === 'blunder') cBlunder++; }
    $('reviewTally').innerHTML = `<span style="color:var(--success);font-weight:700;">👍${cGood}</span><span style="color:var(--warning);font-weight:700;">🤔${cOk}</span><span style="color:var(--error);font-weight:700;">❌${cBlunder}</span>`;

    // Whole-game AI capability health checkup
    const n = Math.max(1, steps.length);
    const nSearched = steps.filter(s => s.searched).length;
    const nOverruled = steps.filter(s => s.mcts_overruled).length;
    const nDel = steps.filter(isDelegated).length;
    const nPass = steps.filter(s => s.surface === 'priority' && s.chosen === 1).length;
    const nPri = steps.filter(s => s.surface === 'priority').length;
    const nAtk = steps.filter(s => s.surface === 'attack').length;
    const nBlk = steps.filter(s => s.surface === 'block').length;
    const nCh = steps.filter(s => s.surface === 'choice').length;
    $('auditSummary').innerHTML = `
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">总决策 / MCTS 搜索</span><strong style="font-size:13px;">${steps.length} 步 · ${nSearched} 次搜索</strong></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">⚡ MCTS 推翻直觉</span><strong style="font-size:13px;color:var(--accent);">${nOverruled} 次 (${(nSearched ? (nOverruled / nSearched * 100) : 0).toFixed(0)}%)</strong></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">🤖 委托回退率 / Pass率</span><strong style="font-size:13px;color:${nDel / n > 0.15 ? 'var(--error)' : 'var(--success)'};">${(nDel / n * 100).toFixed(1)}% · Pass ${(nPri ? (nPass / nPri * 100) : 0).toFixed(0)}%</strong></div>
      <div class="stat-card"><span style="font-size:12px;color:var(--muted-foreground);">决策面分布</span><strong style="font-size:12px;">出牌 ${nPri} · 攻 ${nAtk} · 挡 ${nBlk} · 子 ${nCh}</strong></div>
    `;

    if (!steps.length) { svg.innerHTML = ''; return; }
    const xAt = (i) => steps.length === 1 ? PL + plotW / 2 : PL + (i / (steps.length - 1)) * plotW;
    const yAt = (p) => PT + (1 - Math.max(0, Math.min(1, p))) * plotH;
    let out = '';
    for (const lv of [0.25, 0.5, 0.75]) {
      const y = yAt(lv);
      out += `<line x1="${PL}" y1="${y}" x2="${W - PR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3" stroke-width="1" />`;
      out += `<text x="${PL - 4}" y="${y + 4}" text-anchor="end" fill="var(--muted-foreground)" font-size="12">${Math.round(lv * 100)}%</text>`;
    }
    for (let s = 0; s < 4; s++) {
      const pts = steps.map((st, i) => `${xAt(i).toFixed(1)},${yAt((st.nn_seat_win_probs || [])[s] ?? 0.25).toFixed(1)}`).join(' ');
      out += `<polyline fill="none" stroke="${SEAT_COLORS[s]}" stroke-width="${s === g.subject_seat ? 2.6 : 1.4}" stroke-opacity="${s === g.subject_seat ? 1 : 0.6}" points="${pts}" />`;
    }
    steps.forEach((st, i) => {
      const x = xAt(i), y = yAt((st.nn_seat_win_probs || [])[g.subject_seat] ?? 0.25);
      if (st.mcts_overruled) out += `<polygon points="${x},${y - 5.5} ${x + 5},${y} ${x},${y + 5.5} ${x - 5},${y}" fill="var(--accent)" />`;
      const r = reviews[revKey(g, st)];
      if (r && r.verdict) {
        const rc = r.verdict === 'good' ? '#16a34a' : r.verdict === 'ok' ? '#d97706' : '#dc2626';
        out += `<circle cx="${x}" cy="${PT + 4}" r="4" fill="${rc}" />`;
      }
    });
    const curReal = filteredIndices[cursor];
    if (curReal !== undefined) {
      const cx = xAt(curReal);
      out += `<line x1="${cx}" y1="${PT - 3}" x2="${cx}" y2="${H - PB + 3}" stroke="var(--foreground)" stroke-width="1.5" stroke-dasharray="3 2" />`;
      out += `<text x="${Math.min(W - 26, Math.max(PL + 8, cx))}" y="${H - 4}" text-anchor="middle" fill="var(--foreground)" font-size="12" font-weight="700">T${steps[curReal].turn}</text>`;
    }
    svg.innerHTML = out;
    svg.onclick = (ev) => {
      const r = svg.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (((ev.clientX - r.left) / r.width) * W - PL) / plotW));
      if (filterId !== 'all') { filterId = 'all'; computeFiltered(); }
      cursor = Math.max(0, Math.min(filteredIndices.length - 1, Math.round(frac * (steps.length - 1))));
      hoverOptIdx = null;
      renderAll();
    };
  }

  function renderReviewedList() {
    const g = curGame(), steps = g.steps || [];
    const items = [];
    for (let i = 0; i < steps.length; i++) {
      const r = reviews[revKey(g, steps[i])];
      if (!r || (!r.verdict && !r.note)) continue;
      const ic = r.verdict === 'good' ? '👍' : r.verdict === 'ok' ? '🤔' : r.verdict === 'blunder' ? '❌' : '📝';
      items.push(`<button data-rev-jump="${i}" class="tb-btn" style="justify-content:space-between;width:100%;"><span>${ic} Step #${steps[i].step} (T${steps[i].turn})</span><span style="color:var(--muted-foreground);overflow:hidden;text-overflow:ellipsis;max-width:170px;">${esc(r.note || (r.tags || []).join('·') || steps[i].prompt)}</span></button>`);
    }
    $('reviewedList').innerHTML = items.length ? `<div style="font-size:12px;color:var(--muted-foreground);margin-top:2px;">已点评列表（点击跳转）：</div>` + items.join('') : '';
    $('reviewedList').querySelectorAll('button').forEach(b => {
      b.onclick = () => {
        if (filterId !== 'all') { filterId = 'all'; computeFiltered(); }
        cursor = Number(b.dataset.revJump);
        hoverOptIdx = null;
        renderAll();
      };
    });
  }

  function renderStep() {
    const g = curGame(), steps = g.steps || [];
    $('demoBadge').style.display = data.is_demo ? 'inline-block' : 'none';
    const resBadge = $('resultBadge');
    if (g.ai_won === true) { resBadge.textContent = `🏆 AI 获胜 (Turn ${g.turns})`; resBadge.style.background = '#15803d'; resBadge.style.color = '#ffffff'; }
    else if (g.ai_won === false) { resBadge.textContent = `💀 AI 落败 · 胜者 S${g.winner_seat ?? '?'} (Turn ${g.turns})`; resBadge.style.background = '#dc2626'; resBadge.style.color = '#ffffff'; }
    else { resBadge.textContent = '对局结束'; resBadge.style.background = 'var(--border)'; resBadge.style.color = 'var(--foreground)'; }

    const sel = $('gameSelect');
    if ((data.games || []).length > 1) {
      sel.style.display = 'inline-block';
      sel.innerHTML = data.games.map((gm, idx) => `<option value="${idx}">${esc(gm.game_id)} · ${esc((gm.pod||[])[gm.subject_seat]||'')} (${gm.steps.length}步)</option>`).join('');
      sel.value = String(gameIdx);
    } else sel.style.display = 'none';

    $('stepSlider').max = String(Math.max(0, filteredIndices.length - 1));
    $('stepSlider').value = String(cursor);

    if (!filteredIndices.length) {
      $('stepCounter').textContent = '0 / 0';
      $('commentaryBox').innerHTML = '<span style="color:var(--muted-foreground);">当前筛选条件下无决策步</span>';
      $('deltaStrip').style.display = 'none';
      $('oppRow').innerHTML = ''; $('aiSeatZone').innerHTML = ''; $('optionsList').innerHTML = '';
      drawArrows(); return;
    }

    const realIdx = filteredIndices[cursor];
    const st = steps[realIdx];
    const prevSt = realIdx > 0 ? steps[realIdx - 1] : null;
    const diff = computeBoardDiff(prevSt, st);

    $('stepCounter').textContent = `第 ${cursor + 1}/${filteredIndices.length} 步 · Turn ${st.turn}`;
    const opts = st.options || [];
    const activeOpt = opts.find(o => o.idx === (hoverOptIdx !== null ? hoverOptIdx : st.chosen));
    const playableNames = new Set(opts.filter(o => o.idx >= 2 && o.source_card).map(o => o.source_card));

    $('commentaryBox').innerHTML = buildChineseCommentary(st);
    const dStrip = $('deltaStrip');
    if (diff.events.length) {
      dStrip.style.display = 'flex';
      dStrip.innerHTML = `<span style="font-size:12px;color:var(--muted-foreground);font-weight:700;">Δ 局面变化：</span>`
        + diff.events.slice(0, 6).map(e => `<span class="delta-pill" style="border-color:${e.col};">${esc(e.text)}</span>`).join('');
    } else dStrip.style.display = 'none';

    $('phaseRail').innerHTML = PHASES.map(ph => `<span class="phase-step ${ph.match.includes(st.phase) || (ph.id === 'COMBAT' && (st.surface === 'attack' || st.surface === 'block')) ? 'active' : ''}">${ph.label}</span>`).join('<span style="color:var(--muted-foreground);font-size:12px;">›</span>');

    let centerHtml = '';
    if ((st.stack || []).length) {
      centerHtml += `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;"><span style="font-size:12px;font-weight:700;color:var(--accent);">📚 堆叠结算中</span>`
        + st.stack.map(x => renderBattlefieldTile({ name: x.card, colors: x.colors, kind: 'Instant', topBadge: `S${x.controller_seat} 施放`, topBadgeBg: '#7e22ce' })).join('') + '</div>';
    }
    if (st.surface === 'choice') {
      const cardOpts = opts.filter(o => o.idx > 0 && o.source_card);
      if (cardOpts.length) {
        centerHtml += `<div style="display:flex;flex-direction:column;align-items:center;gap:6px;width:100%;">
          <div style="font-size:12px;font-weight:700;color:var(--warning);">🔍 ${esc(st.prompt)} — 候选牌面展示</div>
          <div style="display:flex;flex-wrap:nowrap;overflow-x:auto;gap:10px;padding:16px 4px 4px;max-width:100%;">
            ${cardOpts.map(co => renderHandCard({ name: co.source_card, zone: 'choice', chosen: co.idx === st.chosen, topBadge: `${co.idx === st.chosen ? '✓ AI 选中 ' : ''}${((co.prior || 0) * 100).toFixed(0)}%`, topBadgeBg: co.idx === st.chosen ? '#15803d' : '#475569' })).join('')}
          </div>
        </div>`;
      }
    }
    if ((st.combat || []).length) {
      centerHtml += `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;"><strong style="color:var(--error);">⚔️ 交战中：</strong>`
        + st.combat.map(c => `<span style="padding:3px 9px;border-radius:999px;border:1px solid var(--error);background:color-mix(in srgb, var(--error) 12%, var(--card));">S${c.controller_seat} <strong>${esc(c.attacker)} ${esc(c.pt || '')}</strong> → ${esc(c.defender)}</span>`).join('') + '</div>';
    }
    if (!centerHtml) {
      centerHtml = `<span style="font-size:12px;color:var(--muted-foreground);">桌面公共区 · ${st.surface === 'attack' ? '⚔️ 正在规划进攻路线（悬停右侧方案可实时对比箭头）' : st.surface === 'block' ? '🛡️ 正在规划阻挡方案' : '点击任意卡牌看官方规则，悬停右侧候选动作预览箭头'}</span>`;
    }
    $('centerArena').innerHTML = centerHtml;

    const seats = st.seats || [];
    const aiSeatObj = seats.find(x => x.seat === st.actor_seat) || seats.find(x => x.is_ai) || seats[0];
    $('oppRow').innerHTML = seats.filter(x => x !== aiSeatObj).map(s => renderSeatCard(s, st, activeOpt, playableNames, diff)).join('');
    $('aiSeatZone').innerHTML = aiSeatObj ? renderSeatCard(aiSeatObj, st, activeOpt, playableNames, diff) : '';
    renderGraveyardDrawer(st);

    const surfMeta = { priority: ['#2563eb', 'Priority 出牌'], attack: ['#dc2626', 'Attack 进攻'], block: ['#d97706', 'Block 阻挡'], choice: ['#7e22ce', 'Choice 子决策'] };
    const [sc, sl] = surfMeta[st.surface] || ['#475569', st.surface];
    const sb = $('surfaceBadge'); sb.textContent = sl; sb.style.background = sc; sb.style.color = '#ffffff';
    const sBadge = $('searchBadge');
    sBadge.textContent = st.searched ? '🔍 Gumbel MCTS' : '⚡ 纯 NN 直觉';
    sBadge.style.borderColor = st.searched ? 'var(--success)' : 'var(--border)';
    sBadge.style.color = st.searched ? 'var(--success)' : 'var(--muted-foreground)';
    $('brainQuick').textContent = `V=${(st.nn_v ?? 0) >= 0 ? '+' : ''}${(st.nn_v ?? 0).toFixed(2)}` + (st.searched ? ` · Q=${(st.mcts_q ?? 0) >= 0 ? '+' : ''}${(st.mcts_q ?? 0).toFixed(2)}` : '');

    const ov = $('overruleBanner');
    if (st.mcts_overruled) {
      const pOpt = opts.find(o => o.idx === st.prior_best), cOpt = opts.find(o => o.idx === st.chosen);
      ov.style.display = 'block';
      ov.innerHTML = `<strong>⚡ MCTS 推翻直觉</strong>：${esc(formatActionZh(pOpt ? pOpt.label : '?'))} → <strong style="color:var(--success);">${esc(formatActionZh(cOpt ? cOpt.label : '?'))}</strong>`;
    } else ov.style.display = 'none';

    const optsSorted = [...opts].sort((a, b) => {
      const sa = st.searched && a.mcts !== undefined ? a.mcts : a.prior;
      const sbv = st.searched && b.mcts !== undefined ? b.mcts : b.prior;
      return sbv !== sa ? sbv - sa : ((b.idx === st.chosen ? 1 : 0) - (a.idx === st.chosen ? 1 : 0));
    });

    $('optionsList').innerHTML = optsSorted.map(o => {
      const isChosen = o.idx === st.chosen, isPriorBest = o.idx === st.prior_best;
      const pPct = Math.max(0, Math.min(100, (o.prior || 0) * 100));
      const hasMcts = st.searched && o.mcts !== undefined;
      const mPct = hasMcts ? Math.max(0, Math.min(100, (o.mcts || 0) * 100)) : 0;
      const delta = hasMcts ? (mPct - pPct) : 0;
      const deltaChip = (hasMcts && Math.abs(delta) >= 5)
        ? `<span style="font-size:12px;font-family:monospace;font-weight:700;color:${delta > 0 ? 'var(--success)' : 'var(--error)'};">${delta > 0 ? '+' : ''}${delta.toFixed(0)}%${delta > 0 ? '⬆' : '⬇'}</span>`
        : '';
      return `
        <div class="opt-row ${isChosen ? 'opt-chosen' : ''}" data-opt-idx="${o.idx}">
          <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:6px;font-size:12px;">
            <span style="font-weight:${isChosen ? '700' : '500'};word-break:break-word;">${esc(formatActionZh(o.label))}</span>
            <div style="display:flex;gap:4px;align-items:center;flex-shrink:0;">
              ${deltaChip}
              ${isChosen ? '<span style="font-size:12px;padding:1px 7px;border-radius:999px;background:#15803d;color:#ffffff;font-weight:700;">✓ 执行</span>' : ''}
              ${isPriorBest && !isChosen ? '<span style="font-size:12px;padding:1px 7px;border-radius:999px;border:1px solid var(--primary);color:var(--primary);">直觉</span>' : ''}
            </div>
          </div>
          <div style="display:flex;flex-direction:column;gap:3px;font-size:12px;font-family:monospace;">
            <div style="display:flex;align-items:center;gap:6px;">
              <span style="width:42px;color:var(--muted-foreground);">Prior</span>
              <div class="bar-track" style="flex:1;height:6px;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${pPct.toFixed(1)}%;background:var(--chart-1);border-radius:999px;"></div></div>
              <span style="width:42px;text-align:right;">${pPct.toFixed(1)}%</span>
            </div>
            ${hasMcts ? `<div style="display:flex;align-items:center;gap:6px;">
              <span style="width:42px;color:var(--success);">MCTS</span>
              <div class="bar-track" style="flex:1;height:6px;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${mPct.toFixed(1)}%;background:var(--success);border-radius:999px;"></div></div>
              <span style="width:42px;text-align:right;font-weight:700;">${mPct.toFixed(1)}%</span>
            </div>` : ''}
          </div>
        </div>
      `;
    }).join('');

    $('optionsList').querySelectorAll('.opt-row').forEach(row => {
      row.onmouseenter = () => {
        hoverOptIdx = Number(row.dataset.optIdx);
        const o = opts.find(x => x.idx === hoverOptIdx);
        const focusCard = (o && o.arrows && o.arrows[0] && o.arrows[0].to_card) || (o && o.source_card);
        if (focusCard) showCardZoom(focusCard, false);
        drawArrows();
      };
      row.onmouseleave = () => { hoverOptIdx = null; drawArrows(); };
    });

    const initCard = (activeOpt && activeOpt.source_card) || (activeOpt && activeOpt.arrows && activeOpt.arrows[0] && (activeOpt.arrows[0].from_card || activeOpt.arrows[0].to_card));
    if (initCard) showCardZoom(initCard, false);
    else if (pinnedCard) showCardZoom(pinnedCard, false);

    // Human Review Scorecard (Auto-persisted in localStorage)
    const k = revKey(g, st), curRev = reviews[k] || { verdict: '', tags: [], note: '' };
    $('verdictBtns').querySelectorAll('button').forEach(btn => {
      const v = btn.dataset.v, active = curRev.verdict === v;
      const col = v === 'good' ? '#15803d' : v === 'ok' ? '#d97706' : '#dc2626';
      btn.style.borderColor = active ? col : 'var(--border)';
      btn.style.background = active ? col : 'var(--card)';
      btn.style.color = active ? '#ffffff' : 'var(--foreground)';
      btn.style.fontWeight = active ? '700' : '400';
      btn.onclick = () => setVerdict(v);
    });
    $('tagBtns').innerHTML = REVIEW_TAGS.map(t => `<button data-t="${esc(t)}" style="border:1px solid ${(curRev.tags||[]).includes(t) ? 'var(--primary)' : 'var(--border)'};background:${(curRev.tags||[]).includes(t) ? 'color-mix(in srgb, var(--primary) 18%, var(--card))' : 'var(--card)'};color:var(--foreground);border-radius:999px;padding:2px 8px;font-size:12px;cursor:pointer;">${esc(t)}</button>`).join('');
    $('tagBtns').querySelectorAll('button').forEach(btn => {
      btn.onclick = () => {
        if (!reviews[k]) reviews[k] = { verdict: '', tags: [], note: '' };
        const t = btn.dataset.t, i = reviews[k].tags.indexOf(t);
        if (i >= 0) reviews[k].tags.splice(i, 1); else reviews[k].tags.push(t);
        persistReviews(g);
        renderStep();
      };
    });
    const noteEl = $('noteInput');
    noteEl.value = curRev.note || '';
    noteEl.oninput = () => {
      if (!reviews[k]) reviews[k] = { verdict: '', tags: [], note: '' };
      reviews[k].note = noteEl.value;
      persistReviews(g);
      $('savedHint').textContent = '已自动保存 ✓';
      renderReviewedList();
    };
    renderReviewedList();

    bindCardInteractions();
    requestAnimationFrame(drawArrows);
  }

  function setVerdict(v) {
    if (!filteredIndices.length) return;
    const g = curGame(), st = g.steps[filteredIndices[cursor]], k = revKey(g, st);
    if (!reviews[k]) reviews[k] = { verdict: '', tags: [], note: '' };
    reviews[k].verdict = reviews[k].verdict === v ? '' : v;
    persistReviews(g);
    renderAll();
  }

  function renderAll() {
    renderFilters();
    renderTurningPoints();
    renderTimelineAndAudit();
    renderStep();
  }

  function stepBy(delta) {
    if (!filteredIndices.length) return;
    cursor = Math.max(0, Math.min(filteredIndices.length - 1, cursor + delta));
    hoverOptIdx = null;
    renderTimelineAndAudit();
    renderStep();
  }

  function jumpNextKeyStep() {
    const g = curGame(), steps = g.steps || [];
    const curReal = filteredIndices[cursor] ?? -1;
    for (let i = curReal + 1; i < steps.length; i++) {
      const s = steps[i];
      if (s.mcts_overruled || isDelegated(s) || s.surface !== 'priority' || s.chosen !== 1) {
        if (filterId !== 'all') { filterId = 'all'; computeFiltered(); }
        cursor = i;
        hoverOptIdx = null;
        renderAll();
        return;
      }
    }
  }

  function togglePlay() {
    if (playTimer) {
      clearInterval(playTimer); playTimer = null; $('btnPlay').textContent = '▶ 演播';
    } else {
      $('btnPlay').textContent = '⏸ 暂停';
      const ms = Number($('speedSelect').value) || 2200;
      playTimer = setInterval(() => {
        if (cursor >= filteredIndices.length - 1) togglePlay();
        else stepBy(1);
      }, ms);
    }
  }

  $('speedSelect').onchange = () => { if (playTimer) { togglePlay(); togglePlay(); } };
  $('btnFirst').onclick = () => { cursor = 0; hoverOptIdx = null; renderTimelineAndAudit(); renderStep(); };
  $('btnLast').onclick = () => { cursor = Math.max(0, filteredIndices.length - 1); hoverOptIdx = null; renderTimelineAndAudit(); renderStep(); };
  $('btnPrev').onclick = () => stepBy(-1);
  $('btnNext').onclick = () => stepBy(1);
  $('btnNextKey').onclick = jumpNextKeyStep;
  $('btnPlay').onclick = togglePlay;
  $('stepSlider').oninput = (e) => { cursor = Number(e.target.value); hoverOptIdx = null; renderTimelineAndAudit(); renderStep(); };
  $('gameSelect').onchange = (e) => { gameIdx = Number(e.target.value); cursor = 0; hoverOptIdx = null; openGySeat = null; loadSavedReviews(curGame()); computeFiltered(); renderAll(); };

  document.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); stepBy(1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stepBy(-1); }
    else if (e.key === ' ') { e.preventDefault(); togglePlay(); }
    else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); jumpNextKeyStep(); }
    else if (e.key === '1') { e.preventDefault(); setVerdict('good'); }
    else if (e.key === '2') { e.preventDefault(); setVerdict('ok'); }
    else if (e.key === '3') { e.preventDefault(); setVerdict('blunder'); }
  });

  $('fileInput').onchange = async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const text = await file.text();
    try {
      if (text.trim().startsWith('{') && text.includes('"schema"')) {
        data = JSON.parse(text);
      } else {
        const gamesMap = {}, order = [];
        for (const line of text.split(/\r?\n/)) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          const gid = String(ev.game_id || 'g0000');
          if (!gamesMap[gid]) {
            order.push(gid);
            gamesMap[gid] = { game_id: gid, seed: ev.seed || 0, subject_seat: ev.subject_seat ?? 0, model: file.name, pod: ev.pod || [], card_db: {}, steps: [], turns: 0, ending: 'loaded' };
          }
          const g = gamesMap[gid];
          if (ev.type === 'game_start') { g.seed = ev.seed ?? g.seed; g.subject_seat = ev.subject_seat ?? g.subject_seat; if (ev.pod) g.pod = ev.pod; }
          else if (ev.type === 'decision') { g.steps.push(ev); g.turns = Math.max(g.turns, ev.turn || 0); }
          else if (ev.type === 'game_end' && ev.card_db) { Object.assign(g.card_db, ev.card_db); }
        }
        data = { schema: 'mtg_edh_replay_v1', is_demo: false, games: order.map(k => gamesMap[k]) };
      }
      gameIdx = 0; filterId = 'all'; cursor = 0; hoverOptIdx = null; openGySeat = null;
      loadSavedReviews(curGame());
      computeFiltered();
      renderAll();
    } catch (err) { alert('无法解析 replay.jsonl: ' + err.message); }
  };

  function buildReviewMarkdown() {
    const g = curGame();
    const lines = [
      `# MTG Commander AI 人工能力评估报告`,
      `- **对局**: \`${g.game_id}\` | **模型**: \`${g.model || 'AlphaZero V4.2'}\` | **Seed**: \`${g.seed}\``,
      `- **套牌阵容**: ${(g.pod || []).map((d, i) => `S${i} ${d}${i === g.subject_seat ? ' (AI)' : ''}`).join(' / ')}`,
      '',
    ];
    let good = 0, ok = 0, blunder = 0;
    const items = [];
    for (const st of (g.steps || [])) {
      const r = reviews[revKey(g, st)];
      if (!r || (!r.verdict && !r.note && !(r.tags && r.tags.length))) continue;
      if (r.verdict === 'good') good++; else if (r.verdict === 'ok') ok++; else if (r.verdict === 'blunder') blunder++;
      const badge = r.verdict === 'good' ? '👍 好棋' : r.verdict === 'ok' ? '🤔 商榷' : r.verdict === 'blunder' ? '❌ 失误' : '📝 备注';
      const chosenOpt = (st.options || []).find(o => o.idx === st.chosen);
      items.push(`- **Step #${st.step} (T${st.turn} · ${st.surface} · ${st.prompt})** — ${badge}`);
      items.push(`  - AI 执行: \`${chosenOpt ? chosenOpt.label : '?'}\`${st.mcts_overruled ? ' ⚡(MCTS推翻直觉)' : ''}`);
      if (r.tags && r.tags.length) items.push(`  - 标签: ${r.tags.join(', ')}`);
      if (r.note) items.push(`  - 评语: ${r.note}`);
    }
    lines.push(`## 汇总：👍 好棋 ${good} | 🤔 商榷 ${ok} | ❌ 失误 ${blunder}`, '');
    if (items.length) lines.push('## 关键决策点评', '', ...items);
    else lines.push('*(尚未标记任何决策步，可按键盘 1 / 2 / 3 或点击右侧按钮打分后再导出)*');
    return lines.join('\n');
  }

  $('exportBtn').onclick = () => { $('exportText').value = buildReviewMarkdown(); $('exportModal').style.display = 'flex'; };
  $('closeModal').onclick = () => { $('exportModal').style.display = 'none'; };
  $('copyExport').onclick = () => { navigator.clipboard && navigator.clipboard.writeText($('exportText').value); $('copyExport').textContent = '已复制 ✓'; setTimeout(() => { $('copyExport').textContent = '复制 Markdown'; }, 1500); };
  $('downloadExport').onclick = () => { const blob = new Blob([$('exportText').value], { type: 'text/markdown;charset=utf-8' }); const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `human_review_${curGame().game_id || 'game'}.md`; a.click(); };

  loadSavedReviews(curGame());
  syncLayout();
  computeFiltered();
  renderAll();
})();
</script>
</body>
</html>
"""
    return (
        tpl.replace("__TAILWIND_TAG__", tailwind_tag)
        .replace("__FALLBACK_VARS__", fallback_vars)
        .replace("__BODY_CLS__", body_cls)
        .replace("__THEME_BTN__", theme_btn_html)
        .replace("__USE_SCRYFALL__", use_scryfall)
        .replace("__EMBEDDED_JSON__", embedded_json)
    )

