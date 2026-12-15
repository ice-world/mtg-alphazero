"""Unit & integration tests for deck_import, weights_loader, and web_studio (Local Live Studio)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from unittest.mock import patch

import pytest

from mtg_alphazero.deck_import import (
    delete_custom_deck,
    fetch_deck_from_url,
    list_all_decks,
    parse_decklist_text,
    save_custom_deck,
    stage_pod_decks,
)
from mtg_alphazero.model import AlphaZeroV4Net, MODEL_FORMAT_V4
from mtg_alphazero.web_studio import LiveSession, create_studio_server, render_studio_html
from mtg_alphazero.weights_loader import (
    extract_gdrive_file_id,
    ingest_weight_bytes,
    list_weight_checkpoints,
)


def _sample_moxfield_text() -> str:
    return "\n".join(
        [
            "1 Sol Ring (CMR) 337 *F*",
            "1 Wear / Tear (CMR) 456",
            "1 Swords to Plowshares (CMR) 387 [Removal] ^Ramp^",
            "1 Swiftfoot Boots (CMR) 344 *E*",
            "48 Plains",
            "47 Mountain",
            "",
            "SIDEBOARD:",
            "1 Wyleth, Soul of Steel (CMR) 362 *F*",
            "",
            "MAYBEBOARD:",
            "1 Dark Confidant (2XM) 81",
        ]
    )


def test_parse_moxfield_mtgo_and_split_cards() -> None:
    parsed = parse_decklist_text(_sample_moxfield_text(), name="My Boros Voltron!")
    assert parsed["id"] == "My_Boros_Voltron"
    assert parsed["commanders"] == ["Wyleth, Soul of Steel"]
    assert parsed["commander_count"] == 1
    assert parsed["main_count"] == 99
    assert parsed["total_count"] == 100
    assert parsed["warnings"] == []
    assert "1 Wear // Tear" in parsed["dck_text"]
    assert "1 Sol Ring" in parsed["dck_text"]
    assert "1 Swords to Plowshares" in parsed["dck_text"]
    assert "Dark Confidant" not in parsed["dck_text"]


def test_parse_partner_override_and_singleton_warning() -> None:
    raw = "\n".join(
        [
            "1 Tymna the Weaver",
            "1 Thrasios, Triton Hero",
            "2 Sol Ring",
            "96 Forest",
        ]
    )
    parsed = parse_decklist_text(raw, commander_override=["Tymna the Weaver", "Thrasios, Triton Hero"])
    assert parsed["commander_count"] == 2
    assert parsed["main_count"] == 98
    assert parsed["total_count"] == 100
    assert any("Sol Ring" in w for w in parsed["warnings"])


def test_custom_deck_save_collision_delete_and_stage(tmp_path: Path) -> None:
    custom_dir = tmp_path / "custom_decks"
    # Colliding with built-in ArmForBattle must prefix Custom_ and update [metadata] Name=
    saved = save_custom_deck(_sample_moxfield_text(), name="ArmForBattle", custom_dir=custom_dir)
    assert saved["id"] == "Custom_ArmForBattle"
    assert saved["is_custom"] is True
    dck_content = Path(saved["path"]).read_text(encoding="utf-8")
    assert "Name=Custom_ArmForBattle" in dck_content

    all_decks = list_all_decks(custom_dir=custom_dir)
    ids = {d["id"] for d in all_decks}
    assert "Custom_ArmForBattle" in ids
    assert "ArmForBattle" in ids
    assert len([d for d in all_decks if not d["is_custom"]]) >= 38

    stage_dir = stage_pod_decks(
        ["Custom_ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"],
        tmp_path / "staged",
        custom_dir=custom_dir,
    )
    for stem in ("Custom_ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"):
        assert (stage_dir / f"{stem}.dck").is_file()

    assert delete_custom_deck("ArmForBattle", custom_dir=custom_dir) is False
    assert delete_custom_deck("Custom_ArmForBattle", custom_dir=custom_dir) is True
    assert not (custom_dir / "Custom_ArmForBattle.dck").exists()


def test_fetch_deck_from_url_moxfield_403_and_archidekt_ok() -> None:
    err_403 = urllib.error.HTTPError(
        url="https://api2.moxfield.com/v3/decks/all/abc123",
        code=403,
        msg="Forbidden",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b"blocked"),
    )
    with patch("urllib.request.urlopen", side_effect=err_403):
        res = fetch_deck_from_url("https://www.moxfield.com/decks/abc123")
    assert res["ok"] is False
    assert res["needs_paste"] is True
    assert res["source"] == "moxfield"
    assert "Export" in res["error"]

    arch_payload = {
        "name": "Archidekt Test",
        "cards": [
            {"quantity": 1, "categories": ["Commander"], "card": {"oracleCard": {"name": "Krenko, Mob Boss"}}},
            {"quantity": 1, "categories": ["Ramp"], "card": {"oracleCard": {"name": "Sol Ring"}}},
            {"quantity": 98, "categories": ["Land"], "card": {"oracleCard": {"name": "Mountain"}}},
            {"quantity": 1, "categories": ["Maybeboard"], "card": {"oracleCard": {"name": "Wheel of Fortune"}}},
        ],
    }

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    with patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps(arch_payload).encode("utf-8"))):
        res2 = fetch_deck_from_url("https://archidekt.com/decks/987654/krenko")
    assert res2["ok"] is True
    assert res2["parsed"]["commanders"] == ["Krenko, Mob Boss"]
    assert res2["parsed"]["total_count"] == 100
    assert "Wheel of Fortune" not in res2["raw_text"]


def test_extract_gdrive_file_id_formats() -> None:
    fid = "1aBcDeFgHiJkLmNoPqRsTuVwXyZ012345"
    assert extract_gdrive_file_id(f"https://drive.google.com/file/d/{fid}/view?usp=sharing") == fid
    assert extract_gdrive_file_id(f"https://drive.google.com/open?id={fid}") == fid
    assert extract_gdrive_file_id(f"https://drive.google.com/uc?export=download&id={fid}") == fid
    assert extract_gdrive_file_id(fid) == fid
    with pytest.raises(ValueError):
        extract_gdrive_file_id("https://example.com/no-id-here")


def test_ingest_weight_bytes_html_rejection_and_pt_auto_convert(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Anyone with the link"):
        ingest_weight_bytes(b"<!DOCTYPE html><html><body>Sign in to Google Drive</body></html>", "champion.json", dest_dir=tmp_path)

    # Create a tiny real AlphaZeroV4Net .pt bundle and verify automatic .pt -> .json conversion
    model = AlphaZeroV4Net(hidden_dim=16)
    pt_path = tmp_path / "src_ckpt.pt"
    json_path = tmp_path / "src_ckpt.json"
    model.save_bundle(pt_path, json_path, metadata={"iteration": 8})

    info_pt = ingest_weight_bytes(pt_path.read_bytes(), "champion_iter_008.pt", dest_dir=tmp_path / "out", source="upload")
    assert info_pt["format"] == MODEL_FORMAT_V4
    assert info_pt["hidden_dim"] == 16
    assert info_pt["converted_from_pt"] == "champion_iter_008.pt"
    assert Path(info_pt["path"]).is_file()

    info_json = ingest_weight_bytes(json_path.read_bytes(), "direct_v4.json", dest_dir=tmp_path / "out", source="upload")
    assert info_json["format"] == MODEL_FORMAT_V4

    listed = list_weight_checkpoints(extra_dirs=[tmp_path / "out"])
    names = {w["name"] for w in listed}
    assert "champion_iter_008.json" in names
    assert "direct_v4.json" in names


def test_render_studio_html_js_syntax_and_artifact_rules() -> None:
    for for_artifact in (False, True):
        html = render_studio_html(for_artifact=for_artifact)
        if for_artifact:
            assert ":root" not in html
            assert "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js" in html
            # Ensure no font-size < 12px anywhere in artifact CSS/HTML
            small_fonts = [int(m) for m in re.findall(r"font-size\s*:\s*(\d+)px", html) if int(m) < 12]
            assert small_fonts == [], f"Found sub-12px fonts in artifact HTML: {small_fonts}"
        else:
            assert ":root {" in html

        # Extract inline <script> (the last script block) and verify syntax with Node.js
        scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
        assert len(scripts) == 1
        res = subprocess.run(["node", "--check", "-"], input=scripts[0], text=True, capture_output=True, check=False)
        assert res.returncode == 0, f"node --check failed (for_artifact={for_artifact}): {res.stderr}"


def test_studio_http_and_live_sse_end_to_end(tmp_path: Path) -> None:
    custom_dir = tmp_path / "decks"
    weights_dir = tmp_path / "weights"
    sessions_dir = tmp_path / "sessions"
    art_cache = tmp_path / "art"
    art_cache.mkdir(parents=True, exist_ok=True)

    # Pre-seed cached Scryfall art for "Sol Ring" so /api/art works 100% offline
    art_key = hashlib.sha1("sol ring|240|74".encode("utf-8")).hexdigest()[:16]
    fake_webp = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00\x30\x01\x00\x9d\x01\x2a\x01\x00\x01\x00\x00\x00"
    (art_cache / f"{art_key}.webp").write_bytes(fake_webp)

    server, state = create_studio_server(
        host="127.0.0.1",
        port=0,
        custom_decks_dir=custom_dir,
        weights_dir=weights_dir,
        sessions_dir=sessions_dir,
        art_cache_dir=art_cache,
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            body = r.read().decode("utf-8")
            assert "MTG Commander AI" in body

        # 2. GET /api/status & /api/decks
        status_j = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read())
        assert "cpu_count" in status_j and "ready" in status_j
        decks_j = json.loads(urllib.request.urlopen(f"{base}/api/decks", timeout=5).read())
        assert len(decks_j["decks"]) >= 38

        # 3. POST /api/decks/import-text -> GET /api/decks -> DELETE /api/decks/<id>
        req = urllib.request.Request(
            f"{base}/api/decks/import-text",
            data=json.dumps({"text": _sample_moxfield_text(), "name": "StudioTestDeck"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        imp = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert imp["ok"] is True
        assert imp["deck"]["id"] == "StudioTestDeck"

        del_req = urllib.request.Request(f"{base}/api/decks/StudioTestDeck", method="DELETE")
        del_res = json.loads(urllib.request.urlopen(del_req, timeout=5).read())
        assert del_res["ok"] is True

        # 4. POST /api/weights/upload (.pt auto-conversion!) -> GET /api/weights
        model = AlphaZeroV4Net(hidden_dim=16)
        tmp_pt = tmp_path / "upload_v4.pt"
        model.save_bundle(tmp_pt, tmp_path / "upload_v4.json", metadata={"iteration": 1})
        up_req = urllib.request.Request(
            f"{base}/api/weights/upload",
            data=json.dumps(
                {
                    "filename": "upload_v4.pt",
                    "content_base64": base64.b64encode(tmp_pt.read_bytes()).decode("ascii"),
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        up_res = json.loads(urllib.request.urlopen(up_req, timeout=10).read())
        assert up_res["ok"] is True
        assert up_res["weight"]["format"] == MODEL_FORMAT_V4
        weights_j = json.loads(urllib.request.urlopen(f"{base}/api/weights", timeout=5).read())
        assert any(w["name"] == "upload_v4.json" for w in weights_j["weights"])

        # 5. GET /api/art (offline cache hit)
        with urllib.request.urlopen(f"{base}/api/art?name=Sol%20Ring", timeout=5) as r_art:
            assert r_art.status == 200
            assert r_art.headers.get("Content-Type") == "image/webp"
            assert r_art.read() == fake_webp

        # 6. Live SSE stream /api/sessions/<id>/stream + /bundle
        sid = "live_test_sse"
        sess = LiveSession(
            session_id=sid,
            session_dir=sessions_dir / sid,
            pod=["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"],
            ai_seat=0,
            weight_path=str(up_res["weight"]["path"]),
            weight_label="upload_v4.json",
            seed=42,
            use_mcts=True,
            sims=8,
            nn_value_weight=0.20,
            status="running",
        )
        sess.session_dir.mkdir(parents=True, exist_ok=True)
        state.sessions[sid] = sess

        def _producer() -> None:
            time.sleep(0.1)
            sess.publish({"type": "game_start", "pod": sess.pod, "subject_seat": 0, "seed": 42})
            sess.publish({"type": "decision", "step": 1, "turn": 1, "surface": "priority", "prompt": "Main 1", "chosen": 2, "options": []})
            sess.status = "finished"
            sess.winner_seat = 0
            sess.ai_won = True
            sess.publish({"type": "status", "status": "finished", "winner_seat": 0, "ai_won": True, "turns": 5})
            sess.close_subscribers()

        threading.Thread(target=_producer, daemon=True).start()
        sse_events: list[dict[str, object]] = []
        saw_done = False
        with urllib.request.urlopen(f"{base}/api/sessions/{sid}/stream", timeout=5) as r_sse:
            for raw_line in r_sse:
                ln = raw_line.decode("utf-8").strip()
                if ln == "event: done":
                    saw_done = True
                elif ln.startswith("data: "):
                    obj = json.loads(ln[6:])
                    if obj:
                        sse_events.append(obj)
        assert saw_done is True
        types = [e.get("type") for e in sse_events]
        assert types == ["game_start", "decision", "status"]

        bundle_j = json.loads(urllib.request.urlopen(f"{base}/api/sessions/{sid}/bundle", timeout=5).read())
        assert len(bundle_j["games"]) == 1
        assert len(bundle_j["games"][0]["steps"]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_studio_zero_torch_and_format_parity(tmp_path: Path) -> None:
    from mtg_alphazero.model import (
        MODEL_FORMAT,
        MODEL_FORMAT_V3,
        MODEL_FORMAT_V4,
        MODEL_FORMAT_V5_ONNX,
        AlphaZeroV5TransformerNet,
    )
    from mtg_alphazero.weights_loader import VALID_JSON_FORMATS, pack_v5_onnx_zip

    assert VALID_JSON_FORMATS == {MODEL_FORMAT, MODEL_FORMAT_V3, MODEL_FORMAT_V4, MODEL_FORMAT_V5_ONNX}

    # Verify CLI + Web Studio + Deck Importer + JSON/ONNX-ZIP Weight Loader work with ZERO torch/numpy installed
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None; "
        "import mtg_alphazero.cli, mtg_alphazero.web_studio, mtg_alphazero.deck_import, mtg_alphazero.weights_loader; "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run(["python3", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Zero-torch import failed: {res.stderr}"
    assert "ZERO_TORCH_OK" in res.stdout

    # Verify V5 ONNX zip bundle round-trip + sibling verification + zero-torch ingestion
    src_dir = tmp_path / "src_v5"
    src_dir.mkdir()
    m5 = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    m5_json = src_dir / "champ_v5.json"
    m5.export_onnx_v5(m5_json, metadata={"iteration": 7})
    zpath = pack_v5_onnx_zip(m5_json)
    assert zpath.is_file()
    dest_dir = tmp_path / "studio_v5"
    info = ingest_weight_bytes(zpath.read_bytes(), zpath.name, dest_dir=dest_dir, source="upload")
    assert info["format"] == MODEL_FORMAT_V5_ONNX
    assert info["iteration"] == 7
    assert info["onnx_ready"] is True
    assert Path(info["path"]).is_file()
    listed = list_weight_checkpoints(studio_dir=dest_dir)
    assert any(w["path"] == info["path"] and w["format"] == MODEL_FORMAT_V5_ONNX for w in listed)


def test_launch_studio_helpers(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("launch_studio", Path(__file__).resolve().parents[1] / "scripts" / "launch_studio.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_java_major_version('openjdk version "21.0.4" 2024-07-16') == 21
    assert mod.parse_java_major_version('java version "17.0.10"') == 17
    assert mod.parse_java_major_version('java version "1.8.0_392"') == 8
    assert mod.parse_java_major_version("no version here") is None

    # Fake macOS Google Drive CloudStorage folder discovery
    fake_home = tmp_path / "home"
    runs_dir = fake_home / "Library" / "CloudStorage" / "GoogleDrive-user@example.com" / "My Drive" / "mtg-alphazero" / "runs"
    runs_dir.mkdir(parents=True)
    discovered = mod.discover_gdrive_weight_dirs(home=fake_home)
    assert runs_dir.resolve() in discovered

    # overlay_needs_build detects missing or stale compiled overlay
    fake_java = tmp_path / "java"
    fake_java.mkdir()
    src_java = fake_java / "AlphaZeroDriver.java"
    src_java.write_text("// src", encoding="utf-8")
    assert mod.overlay_needs_build(fake_java) is True
    (fake_java / "java.args").write_text("-cp .", encoding="utf-8")
    cls_file = fake_java / "classes" / "forge" / "ai" / "anvil" / "AlphaZeroDriver.class"
    cls_file.parent.mkdir(parents=True)
    cls_file.write_bytes(b"\xca\xfe\xba\xbe")
    assert mod.overlay_needs_build(fake_java) is False


def test_oracle_text_encoder_excluded_from_weights(tmp_path: Path) -> None:
    listed = list_weight_checkpoints()
    names = {w["name"] for w in listed}
    assert "oracle_text_svd16.json" not in names
    assert "oracle_text_svd32.json" not in names
    assert "baseline_25param_combat04.json" in names
    assert "baseline_25param_transfer20.json" in names

    enc_path = Path(__file__).resolve().parents[1] / "checkpoints" / "oracle_text_svd16.json"
    if enc_path.is_file():
        with pytest.raises(ValueError, match="不是有效的"):
            ingest_weight_bytes(enc_path.read_bytes(), "oracle_text_svd16.json", dest_dir=tmp_path)


def test_gdrive_auto_sync_and_iteration_tracking(tmp_path: Path) -> None:
    from mtg_alphazero.weights_loader import load_sync_config, sync_saved_gdrive_weights

    with pytest.raises(ValueError, match="文件夹链接"):
        extract_gdrive_file_id("https://drive.google.com/drive/folders/1aBcDeFgHiJkLmNoPqRsTuVwXyZ")

    # Build two real V4 JSON checkpoints (Iter 8 then Iter 12)
    m8 = AlphaZeroV4Net(hidden_dim=16)
    p8 = tmp_path / "m8.json"
    m8.export_java_json(p8, metadata={"iteration": 8, "train_final": {"val_seat_win_acc": 0.571}})
    m12 = AlphaZeroV4Net(hidden_dim=16)
    p12 = tmp_path / "m12.json"
    m12.export_java_json(p12, metadata={"iteration": 12, "train_final": {"val_seat_win_acc": 0.5785}})

    wdir = tmp_path / "studio_weights"
    url = "https://drive.google.com/file/d/1aBcDeFgHiJkLmNoPqRsTuVwXyZ012345/view?usp=sharing"

    def _fake_dl_factory(src_json: Path):
        def _fake(url_or_id: str, *, dest_dir: Path | None = None, label: str | None = None, timeout_sec: float = 45.0):
            return ingest_weight_bytes(src_json.read_bytes(), "champion.json", dest_dir=dest_dir, source="gdrive:mock")

        return _fake

    # 1. Initial sync -> Iter 8, updated=True
    with patch("mtg_alphazero.weights_loader.download_gdrive_weights", side_effect=_fake_dl_factory(p8)):
        r1 = sync_saved_gdrive_weights(dest_dir=wdir, url=url, auto_sync=True)
    assert r1["ok"] is True and r1["updated"] is True and r1["skipped"] is False
    assert r1["weight"]["iteration"] == 8
    assert load_sync_config(wdir)["last_iteration"] == 8

    # 2. Fast-path skip within min_interval_sec (no network call)
    with patch("mtg_alphazero.weights_loader.download_gdrive_weights", side_effect=AssertionError("should skip")):
        r2 = sync_saved_gdrive_weights(dest_dir=wdir, min_interval_sec=120.0)
    assert r2["skipped"] is True and r2["updated"] is False and r2["weight"]["iteration"] == 8

    # 3. Same content -> updated=False
    with patch("mtg_alphazero.weights_loader.download_gdrive_weights", side_effect=_fake_dl_factory(p8)):
        r3 = sync_saved_gdrive_weights(dest_dir=wdir, min_interval_sec=0.0)
    assert r3["skipped"] is False and r3["updated"] is False

    # 4. Remote file updated to Iter 12 -> updated=True, prev_iteration=8 -> 12
    with patch("mtg_alphazero.weights_loader.download_gdrive_weights", side_effect=_fake_dl_factory(p12)):
        r4 = sync_saved_gdrive_weights(dest_dir=wdir, min_interval_sec=0.0)
    assert r4["skipped"] is False and r4["updated"] is True
    assert r4["prev_iteration"] == 8
    assert r4["weight"]["iteration"] == 12
    assert r4["sync"]["last_iteration"] == 12

    # 5. list_weight_checkpoints excludes studio_sync.json and tags [Iter 12]
    listed = list_weight_checkpoints(studio_dir=wdir)
    assert all(w["name"] != "studio_sync.json" for w in listed)
    champ = next(w for w in listed if w["name"] == "champion.json")
    assert "[Iter 12]" in champ["label"]
    assert champ["val_seat_win_acc"] == 0.5785

    # 6. HTTP /api/weights & /api/weights/sync config_only toggle
    server, _ = create_studio_server(host="127.0.0.1", port=0, weights_dir=wdir, custom_decks_dir=tmp_path / "d", sessions_dir=tmp_path / "s", art_cache_dir=tmp_path / "a")
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        wj = json.loads(urllib.request.urlopen(f"{base}/api/weights", timeout=5).read())
        assert wj["sync"]["last_iteration"] == 12
        assert wj["sync"]["auto_sync"] is True

        req = urllib.request.Request(
            f"{base}/api/weights/sync",
            data=json.dumps({"config_only": True, "auto_sync": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sj = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert sj["ok"] is True and sj["sync"]["auto_sync"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_v4_3_control_decks_and_stack_mcts_config() -> None:
    from mtg_alphazero.selfplay import mcts_jvm_props

    repo = Path(__file__).resolve().parents[1]
    cfg_v43 = json.loads((repo / "configs" / "v4_3_control.json").read_text(encoding="utf-8"))
    tr = cfg_v43["decks"]["train"]
    dv = cfg_v43["decks"]["dev"]
    tf = cfg_v43["decks"]["transfer"]

    assert len(tr) == 34 and len(set(tr)) == 34
    assert dv == ["ArmForBattle", "ElvenEmpire", "ReapTheTides", "SneakAttack"]
    assert tf == ["AdaptiveEnchantment", "FacelessMenace", "MercilessRage", "VampiricBloodlust"]
    assert set(tr).isdisjoint(dv) and set(tr).isdisjoint(tf) and set(dv).isdisjoint(tf)

    # Verify all 4 new control decks: 1+99=100, zero warnings, zero commander overlap with dev/transfer
    new_decks = ["BaralControl", "TalrandTempo", "GrandArbiterControl", "NivMizzetControl"]
    for nd in new_decks:
        assert nd in tr
        parsed = parse_decklist_text((repo / "decks" / f"{nd}.dck").read_text(encoding="utf-8"), name=nd)
        assert parsed["commander_count"] == 1
        assert parsed["main_count"] == 99
        assert parsed["total_count"] == 100
        assert parsed["warnings"] == [], f"{nd} warnings: {parsed['warnings']}"

    # Strict commander isolation across train vs dev/transfer
    split_cmdrs: dict[str, set[str]] = {"train": set(), "dev": set(), "transfer": set()}
    for sp in ("train", "dev", "transfer"):
        for d in cfg_v43["decks"][sp]:
            p = parse_decklist_text((repo / "decks" / f"{d}.dck").read_text(encoding="utf-8"), name=d)
            for c in p["commanders"]:
                split_cmdrs[sp].add(c.lower())
    assert split_cmdrs["train"].isdisjoint(split_cmdrs["dev"])
    assert split_cmdrs["train"].isdisjoint(split_cmdrs["transfer"])

    # Verify Stack-Response MCTS JVM props
    props = mcts_jvm_props(cfg_v43["mcts"], nn_value_weight=0.25, is_eval=True)
    assert "-Daz.mcts.stackSims=8" in props
    assert "-Daz.mcts.perTurnStack=3" in props
    assert "-Daz.mcts.counterHoldBonus=0.0800" in props


def test_studio_defaults_v5_and_clock_extra() -> None:
    from mtg_alphazero.web_studio import _load_default_mcts_cfg

    cfg = _load_default_mcts_cfg()
    assert cfg.get("gumbel") is True
    assert cfg.get("learned_mulligan") is True


def test_github_release_auto_sync_and_token_redaction(tmp_path: Path) -> None:
    from mtg_alphazero.model import AlphaZeroV5TransformerNet
    from mtg_alphazero.weights_loader import pack_v5_onnx_zip, sync_github_release_weights

    # Build two real V5 ONNX zips (Iter 5 then Iter 6)
    src5 = tmp_path / "src5"
    src5.mkdir()
    m5 = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    m5.export_onnx_v5(src5 / "champion.json", metadata={"iteration": 5})
    zip5 = pack_v5_onnx_zip(src5 / "champion.json").read_bytes()

    src6 = tmp_path / "src6"
    src6.mkdir()
    m6 = AlphaZeroV5TransformerNet(hidden_dim=32, num_layers=1, num_heads=4, ffn_dim=64)
    m6.export_onnx_v5(src6 / "champion.json", metadata={"iteration": 6})
    zip6 = pack_v5_onnx_zip(src6 / "champion.json").read_bytes()

    state = {"ver": 5, "dl_calls": 0}

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        assert "/releases/tags/v5-latest" in url
        v = state["ver"]
        rel = {
            "tag_name": "v5-latest",
            "assets": [
                {
                    "id": 1000 + v,
                    "name": "champion_v5_onnx.zip",
                    "updated_at": f"2026-12-06T17:0{v}:00Z",
                    "size": len(zip5 if v == 5 else zip6),
                    "url": f"https://api.github.com/repos/ice-world/mtg-alphazero/releases/assets/{1000 + v}",
                }
            ],
        }
        return _FakeResp(json.dumps(rel).encode("utf-8"))

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float = 90.0) -> _FakeResp:
            state["dl_calls"] += 1
            return _FakeResp(zip5 if state["ver"] == 5 else zip6)

    wdir = tmp_path / "studio_weights"
    with (
        patch("urllib.request.urlopen", side_effect=_fake_urlopen),
        patch("urllib.request.build_opener", return_value=_FakeOpener()),
    ):
        # 1. Initial sync -> Iter 5 downloaded
        r1 = sync_github_release_weights(dest_dir=wdir, repo="ice-world/mtg-alphazero", tag="v5-latest", token="test_dummy_pat_value")
        assert r1["ok"] is True and r1["updated"] is True
        assert r1["weight"]["iteration"] == 5
        assert state["dl_calls"] == 1
        assert "github_token" not in r1["sync"]
        assert r1["sync"]["has_github_token"] is True

        # 2. Same remote release version -> zero-bandwidth skip (no second zip download!)
        r2 = sync_github_release_weights(dest_dir=wdir, min_interval_sec=0.0)
        assert r2["ok"] is True and r2["updated"] is False and r2["up_to_date"] is True
        assert state["dl_calls"] == 1

        # 3. Release updated to Iter 6 -> downloads new V5 ONNX zip automatically
        state["ver"] = 6
        r3 = sync_github_release_weights(dest_dir=wdir, min_interval_sec=0.0)
        assert r3["ok"] is True and r3["updated"] is True
        assert r3["prev_iteration"] == 5
        assert r3["weight"]["iteration"] == 6
        assert state["dl_calls"] == 2
        assert "github_token" not in r3["sync"]

    # 4. Verify HTTP /api/weights redacts token
    server, _ = create_studio_server(
        host="127.0.0.1",
        port=0,
        weights_dir=wdir,
        custom_decks_dir=tmp_path / "d",
        sessions_dir=tmp_path / "s",
        art_cache_dir=tmp_path / "a",
    )
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        wj = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/weights", timeout=5).read())
        assert "github_token" not in wj["sync"]
        assert wj["sync"]["has_github_token"] is True
        assert wj["sync"]["source_type"] == "github_release"
        assert wj["sync"]["last_iteration"] == 6
    finally:
        server.shutdown()
        server.server_close()


def test_forge_multiface_card_name_normalization_and_staging(tmp_path: Path) -> None:
    """Verify MDFC/DFC `Front // Back` resolves to front-face only while Split/Room keeps `Front // Back`."""
    from mtg_alphazero.deck_import import resolve_forge_multiface_name, stage_pod_decks

    # Build minimal mock Forge cardsfolder matching real Forge CardRules.getName() semantics
    cf = tmp_path / "forge" / "forge-gui" / "res" / "cardsfolder"
    (cf / "s").mkdir(parents=True)
    (cf / "w").mkdir(parents=True)
    (cf / "r").mkdir(parents=True)
    (cf / "b").mkdir(parents=True)

    (cf / "s" / "sink_into_stupor_soporific_springs.txt").write_text(
        "Name:Sink into Stupor\nAlternateMode:Modal\n\nALTERNATE\n\nName:Soporific Springs\n",
        encoding="utf-8",
    )
    (cf / "w" / "wear_tear.txt").write_text(
        "Name:Wear\nAlternateMode:Split\n\nALTERNATE\n\nName:Tear\n",
        encoding="utf-8",
    )
    (cf / "r" / "roaring_furnace_steaming_sauna.txt").write_text(
        "Name:Roaring Furnace\nAlternateMode:Split\n\nALTERNATE\n\nName:Steaming Sauna\n",
        encoding="utf-8",
    )
    (cf / "b" / "bonecrusher_giant_stomp.txt").write_text(
        "Name:Bonecrusher Giant\nAlternateMode:Adventure\n\nALTERNATE\n\nName:Stomp\n",
        encoding="utf-8",
    )

    fdir = tmp_path / "forge"
    assert resolve_forge_multiface_name("Sink into Stupor // Soporific Springs", forge_dir=fdir) == "Sink into Stupor"
    assert resolve_forge_multiface_name("Bonecrusher Giant // Stomp", forge_dir=fdir) == "Bonecrusher Giant"
    assert resolve_forge_multiface_name("Wear // Tear", forge_dir=fdir) == "Wear // Tear"
    assert resolve_forge_multiface_name("Roaring Furnace // Steaming Sauna", forge_dir=fdir) == "Roaring Furnace // Steaming Sauna"

    # Existing custom .dck file with raw Moxfield MDFC name auto-heals on stage_pod_decks()
    custom_dir = tmp_path / "custom_decks"
    custom_dir.mkdir()
    (custom_dir / "KeeneTest.dck").write_text(
        "[metadata]\nName=KeeneTest\n[Commander]\n1 Nine-Fingers Keene\n[Main]\n"
        "1 Sink into Stupor // Soporific Springs\n1 Wear // Tear\n1 Bonecrusher Giant // Stomp\n",
        encoding="utf-8",
    )
    staged = stage_pod_decks(["KeeneTest"], tmp_path / "stage", custom_dir=custom_dir, forge_dir=fdir)
    staged_txt = (staged / "KeeneTest.dck").read_text(encoding="utf-8")
    assert "1 Sink into Stupor\n" in staged_txt
    assert "Soporific Springs" not in staged_txt
    assert "1 Wear // Tear\n" in staged_txt
    assert "1 Bonecrusher Giant\n" in staged_txt


def test_pioneer_1v1_deck_parse_catalog_and_http_api(tmp_path: Path) -> None:
    from mtg_alphazero.deck_import import (
        delete_custom_deck,
        list_all_decks,
        parse_decklist_text,
        save_custom_deck,
        stage_pod_decks,
    )
    from mtg_alphazero.model import build_model

    # 1. Pioneer 60-card parsing: allows 4-of, warns on 5-of, keeps [Sideboard], NO [Commander]
    pioneer_txt = (
        "[Main]\n"
        "4 Monastery Swiftspear\n"
        "4 Lightning Strike\n"
        "5 Play with Fire\n"
        "47 Mountain\n"
        "[Sideboard]\n"
        "2 Fry\n"
    )
    parsed = parse_decklist_text(pioneer_txt, name="MyBurn", game_format="pioneer")
    assert parsed["format"] == "Constructed"
    assert parsed["valid_structure"] is True
    assert parsed["total_count"] == 60
    assert parsed["sideboard_count"] == 2
    assert "[Commander]" not in parsed["dck_text"]
    assert "[Sideboard]" in parsed["dck_text"]
    assert any("4 张上限" in w for w in parsed["warnings"])
    assert not any("指挥官" in w for w in parsed["warnings"])

    # 2. Save, list (16 built-in + 1 custom), stage, and delete Pioneer custom deck
    custom_dir = tmp_path / "custom_decks"
    saved = save_custom_deck(pioneer_txt, name="StudioBurnTest", custom_dir=custom_dir, game_format="pioneer")
    assert saved["id"] == "StudioBurnTest"
    assert saved["format"] == "Constructed"
    all_p = list_all_decks(custom_dir=custom_dir, game_format="pioneer")
    ids = {d["id"] for d in all_p}
    assert {"GruulVehicles", "SelesnyaAngels", "MonoBlackDemons", "AzoriusControl", "StudioBurnTest"}.issubset(ids)
    assert len(all_p) >= 17
    by_id = {d["id"]: d for d in all_p}
    assert by_id["GruulVehicles"]["split"] == "dev"
    assert by_id["MonoBlackDemons"]["split"] == "transfer"
    assert by_id["MonoBlackDemons"].get("tier") == "T1"

    staged = stage_pod_decks(["StudioBurnTest", "GruulVehicles"], tmp_path / "stage_p", custom_dir=custom_dir, game_format="pioneer")
    assert (staged / "StudioBurnTest.dck").is_file()
    assert (staged / "GruulVehicles.dck").is_file()
    assert delete_custom_deck("StudioBurnTest", custom_dir=custom_dir, game_format="pioneer") is True

    # 3. HTTP server Pioneer endpoints + V9 arch_tag metadata detection
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(parents=True)
    m9 = build_model({"arch": "v9_transformer", "hidden_dim": 32, "num_layers": 1, "num_heads": 4, "ffn_dim": 64})
    m9.export_onnx_v5(weights_dir / "v9_test.json", metadata={"iteration": 3})

    server, _ = create_studio_server(
        host="127.0.0.1",
        port=0,
        custom_decks_dir=custom_dir,
        weights_dir=weights_dir,
        sessions_dir=tmp_path / "sessions",
        art_cache_dir=tmp_path / "art",
        default_format="pioneer",
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        p_decks = json.loads(urllib.request.urlopen(f"{base}/api/decks?format=pioneer", timeout=5).read())
        assert p_decks["format"] == "Constructed"
        assert len(p_decks["decks"]) >= 25

        w_res = json.loads(urllib.request.urlopen(f"{base}/api/weights", timeout=5).read())
        v9_rows = [w for w in w_res["weights"] if w["name"] == "v9_test.json"]
        assert len(v9_rows) == 1
        assert v9_rows[0]["is_v9"] is True
        assert v9_rows[0]["arch_tag"] == "V9 Pioneer"
        assert v9_rows[0]["deck_dim"] == 56

        imp_req = urllib.request.Request(
            f"{base}/api/decks/import-text",
            data=json.dumps({"text": pioneer_txt, "name": "HttpPioneerBurn", "format": "pioneer"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        imp = json.loads(urllib.request.urlopen(imp_req, timeout=5).read())
        assert imp["ok"] is True and imp["deck"]["format"] == "Constructed"

        del_req = urllib.request.Request(f"{base}/api/decks/HttpPioneerBurn?format=pioneer", method="DELETE")
        del_res = json.loads(urllib.request.urlopen(del_req, timeout=5).read())
        assert del_res["ok"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_pioneer_1v1_live_forge_duel_and_batch_bench(tmp_path: Path) -> None:
    """Live Forge end-to-end verification of Pioneer 1v1 single duel + Swap-Sides batch benchmark + replay bundle."""
    from mtg_alphazero.forge_env import JAVA_DIR, resolve_forge_dir
    from mtg_alphazero.model import build_model

    try:
        forge_dir = resolve_forge_dir()
    except Exception:
        pytest.skip("Local Forge checkout not available")
    if not (forge_dir / "forge-gui-desktop" / "target" / "classes").is_dir() or not (JAVA_DIR / "java.args").is_file():
        pytest.skip("Forge or Java overlay not compiled")

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(parents=True)
    m9 = build_model({"arch": "v9_transformer", "hidden_dim": 32, "num_layers": 1, "num_heads": 4, "ffn_dim": 64})
    w_json = weights_dir / "v9_smoke.json"
    m9.export_onnx_v5(w_json, metadata={"iteration": 1})

    server, _ = create_studio_server(
        host="127.0.0.1",
        port=0,
        forge_dir=forge_dir,
        custom_decks_dir=tmp_path / "decks",
        weights_dir=weights_dir,
        sessions_dir=tmp_path / "sessions",
        art_cache_dir=tmp_path / "art",
        default_format="pioneer",
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Run 1-pair (2 games) Swap-Sides batch benchmark via HTTP API (policy-only for fast CI runtime)
        start_req = urllib.request.Request(
            f"{base}/api/bench/start",
            data=json.dumps(
                {
                    "pod": ["GruulVehicles", "SelesnyaAngels"],
                    "weight_path": str(w_json),
                    "opponent_mode": "forge",
                    "pairs": 1,
                    "use_mcts": False,
                    "sims": 4,
                    "nn_value_weight": 0.65,
                    "seed": 20261211,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = json.loads(urllib.request.urlopen(start_req, timeout=10).read())
        assert started["ok"] is True
        bid = started["bench"]["bench_id"]

        deadline = time.time() + 90.0
        bench = started["bench"]
        while bench["status"] == "running" and time.time() < deadline:
            time.sleep(0.6)
            bench = json.loads(urllib.request.urlopen(f"{base}/api/bench/{bid}", timeout=10).read())["bench"]

        assert bench["status"] == "finished", f"Batch benchmark did not finish cleanly: {bench}"
        assert bench["completed_pairs"] == 1
        assert bench["natural_games"] == 2
        assert bench["matched_opening_hands"] == 1
        assert bench["h2h_total_games"] == 2
        p0 = bench["pairs"][0]
        assert p0["game_a"]["has_replay"] is True
        assert p0["game_b"]["has_replay"] is True

        # Verify instant replay loading for Game A
        bundle = json.loads(urllib.request.urlopen(f"{base}/api/bench/{bid}/game/p00_a/bundle", timeout=10).read())
        assert len(bundle["games"]) == 1
        g0 = bundle["games"][0]
        assert len(g0["steps"]) > 0
        st0 = g0["steps"][0]
        assert len(st0["seats"]) == 2
        # Verify zero hidden-information leakage: opponent seat has NO hand array
        for seat in st0["seats"]:
            if seat["seat"] != st0["actor_seat"]:
                assert "hand" not in seat
    finally:
        server.shutdown()
        server.server_close()


