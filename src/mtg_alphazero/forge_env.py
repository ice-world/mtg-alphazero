"""Cross-platform Forge setup, patching, Maven build, and AlphaZero Java overlay compiler."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]
JAVA_DIR = REPO_ROOT / "java"
PATCHES_DIR = REPO_ROOT / "patches"
DEFAULT_RUNTIME_FORGE = REPO_ROOT / ".runtime" / "forge"
DEFAULT_CLASSPATH_CACHE = REPO_ROOT / ".runtime" / "forge-maven-classpath.txt"
DEFAULT_JARS_DIR = REPO_ROOT / ".runtime" / "jars"
ONNXRUNTIME_VERSION = "1.32.0"
ONNXRUNTIME_MAVEN_URL = (
    f"https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime/"
    f"{ONNXRUNTIME_VERSION}/onnxruntime-{ONNXRUNTIME_VERSION}.jar"
)


def ensure_onnxruntime_jar() -> Path:
    """Resolve or download the cross-platform C++ ONNX Runtime Java fat JAR into .runtime/jars/."""
    target = DEFAULT_JARS_DIR / f"onnxruntime-{ONNXRUNTIME_VERSION}.jar"
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    m2 = (
        Path.home()
        / ".m2"
        / "repository"
        / "com"
        / "microsoft"
        / "onnxruntime"
        / "onnxruntime"
        / ONNXRUNTIME_VERSION
        / f"onnxruntime-{ONNXRUNTIME_VERSION}.jar"
    )
    if m2.is_file() and m2.stat().st_size > 1_000_000:
        return m2
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".jar.tmp")
    print(f"[build] Downloading ONNX Runtime Java {ONNXRUNTIME_VERSION} -> {target} ...", flush=True)
    try:
        urllib.request.urlretrieve(ONNXRUNTIME_MAVEN_URL, tmp)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 occurrence of hook in {label}, found {cnt}: {old[:80]!r}")
    return text.replace(old, new)


def resolve_forge_dir(forge_dir: str | Path | None = None) -> Path:
    """Find Forge checkout from CLI flag, FORGE_DIR env, .runtime/forge, or local sibling."""
    candidates: list[Path] = []
    if forge_dir:
        candidates.append(Path(forge_dir))
    if os.environ.get("FORGE_DIR"):
        candidates.append(Path(os.environ["FORGE_DIR"]))
    candidates.append(DEFAULT_RUNTIME_FORGE)
    # Local convenience fallback on machines that already built D:\code\MTG\anvil-edh-forge
    candidates.append(REPO_ROOT.parent / "MTG" / "anvil-edh-forge")

    for c in candidates:
        if (c / "forge-gui-desktop").is_dir() and (c / "forge-gui" / "res").is_dir():
            return c.resolve()
    raise FileNotFoundError(
        "Forge checkout not found. Run `mtg-alphazero setup` to clone & build Tyrathalis/forge, "
        "or pass `--forge-dir` / set `FORGE_DIR`."
    )


def _find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        for ext in (".cmd", ".bat", ".exe"):
            found = shutil.which(name + ext)
            if found:
                return found
    raise FileNotFoundError(f"Required tool `{name}` not found on PATH.")


def setup_forge(
    forge_dir: Path | None = None,
    drive_cache_tar: Path | None = None,
    skip_maven: bool = False,
) -> Path:
    """Clone pinned Tyrathalis/forge, apply 4-player EDH patch, and compile with Maven.

    Supports optional tarball caching (e.g. on Google Drive for fast Colab restarts).
    """
    pins = json.loads((PATCHES_DIR / "UPSTREAM_PINS.json").read_text(encoding="utf-8"))["forge"]
    target = (forge_dir or DEFAULT_RUNTIME_FORGE).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    # 1. Restore from Google Drive cache tarball if provided and target not present
    if drive_cache_tar and drive_cache_tar.is_file() and not (target / "forge-gui-desktop" / "target" / "classes").is_dir():
        print(f"[setup] Restoring cached Forge build from {drive_cache_tar} ...", flush=True)
        subprocess.run(["tar", "-xzf", str(drive_cache_tar), "-C", str(target.parent)], check=True)
        if (target / "forge-gui-desktop" / "target" / "classes").is_dir():
            print(f"[setup] Restored Forge build at {target}", flush=True)
            return target

    # 2. Clone pinned commit if missing
    if not (target / ".git").exists():
        print(f"[setup] Cloning {pins['repo']} into {target} ...", flush=True)
        subprocess.run(
            ["git", "clone", "-c", "core.autocrlf=false", "--filter=blob:none", pins["repo"], str(target)],
            check=True,
        )
        subprocess.run(["git", "-C", str(target), "checkout", pins["commit"]], check=True)

    # 3. Apply 4-player EDH patch idempotently
    patch_file = REPO_ROOT / pins["patch"]
    if patch_file.is_file() and patch_file.stat().st_size > 0:
        check_rev = subprocess.run(
            ["git", "-C", str(target), "apply", "--ignore-whitespace", "--reverse", "--check", str(patch_file)],
            capture_output=True,
        )
        if check_rev.returncode == 0:
            print("[setup] forge-edh.patch already applied.", flush=True)
        else:
            subprocess.run(["git", "-C", str(target), "apply", "--ignore-whitespace", str(patch_file)], check=True)
            print("[setup] Applied forge-edh.patch.", flush=True)

    # 4. Compile Forge modules + cache Maven runtime classpath in one reactor pass
    if not skip_maven:
        print("[setup] Building Forge via Maven (first build takes ~2-4 min) ...", flush=True)
        ensure_maven_classpath(target, force=True)

    # 5. Save cache tarball to Google Drive if requested
    if drive_cache_tar and not drive_cache_tar.is_file():
        drive_cache_tar.parent.mkdir(parents=True, exist_ok=True)
        print(f"[setup] Caching compiled Forge to {drive_cache_tar} ...", flush=True)
        subprocess.run(
            ["tar", "-czf", str(drive_cache_tar), "-C", str(target.parent), target.name],
            check=True,
        )
    return target


def ensure_maven_classpath(forge_dir: Path, force: bool = False) -> list[str]:
    """Resolve all compiled Forge module class directories + Maven dependency JARs."""
    module_dirs = [
        forge_dir / "forge-gui-desktop" / "target" / "test-classes",
        forge_dir / "forge-gui-desktop" / "target" / "classes",
        forge_dir / "forge-gui" / "target" / "classes",
        forge_dir / "forge-ai" / "target" / "classes",
        forge_dir / "forge-game" / "target" / "classes",
        forge_dir / "forge-core" / "target" / "classes",
    ]
    cp_file = DEFAULT_CLASSPATH_CACHE
    cp_file.parent.mkdir(parents=True, exist_ok=True)
    cache_meta = cp_file.with_suffix(".meta.json")
    need_build = force or not cp_file.is_file() or not cache_meta.is_file()
    if not need_build:
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if meta.get("forge_dir") != str(forge_dir):
            need_build = True
    if any(not d.is_dir() for d in module_dirs[1:]):
        need_build = True

    if need_build:
        mvn = _find_tool("mvn")
        print("[build] Resolving Forge Maven reactor classpath ...", flush=True)
        # Note: -am includes sibling reactor modules (forge-core/game/ai/gui) and runs
        # forge-gui-desktop last so cp_file receives the full desktop classpath.
        subprocess.run(
            [
                mvn,
                "-pl",
                "forge-gui-desktop",
                "-am",
                "-DskipTests",
                "-Dcheckstyle.skip=true",
                "test-compile",
                "dependency:build-classpath",
                "-DincludeScope=test",
                f"-Dmdep.outputFile={cp_file}",
                "-q",
            ],
            cwd=forge_dir,
            check=True,
        )
        cache_meta.write_text(json.dumps({"forge_dir": str(forge_dir)}), encoding="utf-8")

    missing = [d for d in module_dirs[1:] if not d.is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Compiled Forge classes missing under {forge_dir}: {[str(m) for m in missing]}. "
            "Run `mtg-alphazero setup` first."
        )

    raw_cp = cp_file.read_text(encoding="utf-8").strip()
    jar_entries = [p for p in raw_cp.split(os.pathsep) if p.strip()]
    entries: list[str] = [str(d) for d in module_dirs if d.is_dir()] + jar_entries
    # Deduplicate while preserving precedence
    seen: set[str] = set()
    deduped: list[str] = []
    for e in entries:
        norm = os.path.normpath(e)
        if norm not in seen and os.path.exists(norm):
            seen.add(norm)
            deduped.append(norm)
    return deduped


def build_overlay(forge_dir: str | Path | None = None, force_cp: bool = False) -> Path:
    """Generate patched Forge hooks and compile the unified AlphaZero-MCTS Java overlay."""
    forge = resolve_forge_dir(forge_dir)
    gen_dir = JAVA_DIR / "generated"
    cls_dir = JAVA_DIR / "classes"
    if gen_dir.exists():
        shutil.rmtree(gen_dir)
    if cls_dir.exists():
        shutil.rmtree(cls_dir)
    gen_dir.mkdir(parents=True, exist_ok=True)
    cls_dir.mkdir(parents=True, exist_ok=True)

    def save_gen(name: str, content: str) -> Path:
        p = gen_dir / f"{name}.java"
        p.write_text(content, encoding="utf-8", newline="\n")
        return p

    # 1. AnvilRun.java — wire AlphaZeroDriver job scheduling, preflight, and finish hooks
    anvil_run = (forge / "forge-gui-desktop/src/main/java/forge/view/AnvilRun.java").read_text(encoding="utf-8")
    anvil_run = _replace_once(
        anvil_run,
        "for (int g = 0; g < nGames; g++) {",
        """if (System.getProperty("az.preflight") != null) {
                for (String filename : System.getProperty("az.preflight").split(",")) {
                    Deck loaded = SimulateMatch.deckFromCommandLineParameter(filename + ".dck", type, System.getProperty("anvil.deckdir"));
                    for (var entry : loaded.getMain())
                        System.out.println("AZ_CARD\\t" + filename + "\\tmain\\t" + entry.getValue() + "\\t" + entry.getKey().getName());
                    for (var commander : loaded.getCommanders())
                        System.out.println("AZ_CARD\\t" + filename + "\\tcommander\\t1\\t" + commander.getName());
                }
                System.exit(0);
            }
            for (int g = 0; g < nGames; g++) {""",
        "AnvilRun.preflight",
    )
    anvil_run = _replace_once(
        anvil_run,
        "if (tapeGames != null && tapeGames.get(idx).seed != seed)",
        "if (forge.ai.anvil.AlphaZeroDriver.configured()) seed = forge.ai.anvil.AlphaZeroDriver.begin(g);\n"
        "                if (tapeGames != null && tapeGames.get(idx).seed != seed)",
        "AnvilRun.begin",
    )
    anvil_run = _replace_once(
        anvil_run,
        "List<Deck> decks = new ArrayList<>();",
        "if (forge.ai.anvil.AlphaZeroDriver.configured()) pair = forge.ai.anvil.AlphaZeroDriver.decks();\n"
        "                List<Deck> decks = new ArrayList<>();",
        "AnvilRun.decks",
    )
    anvil_run = _replace_once(
        anvil_run,
        "Census.endGame(winner, turns);",
        "forge.ai.anvil.AlphaZeroDriver.finish();\n                Census.endGame(winner, turns);",
        "AnvilRun.finish",
    )
    anvil_run = _replace_once(
        anvil_run,
        "(params.get(\"d\").size() == 2 || params.get(\"d\").size() == 4)",
        "(params.get(\"d\").size() >= 2 && params.get(\"d\").size() <= 4)",
        "AnvilRun.multiFormatPlayers",
    )
    anvil_run = _replace_once(
        anvil_run,
        "RegisteredPlayer rp = type.equals(GameType.Commander)\n"
        "                            ? RegisteredPlayer.forCommander(d) : new RegisteredPlayer(d);",
        "RegisteredPlayer rp = RegisteredPlayer.forVariants(\n"
        "                            decks.size(), java.util.EnumSet.of(type), d, null, false, null, null);",
        "AnvilRun.forVariants",
    )
    anvil_run = _replace_once(
        anvil_run,
        "final boolean[] drawClockHit = {false};",
        'extraS += Math.max(0, Integer.getInteger("az.clockExtraSec", 0));\n'
        "                final boolean[] drawClockHit = {false};",
        "AnvilRun.clockExtraSec",
    )
    gen_files = [save_gen("AnvilRun", anvil_run)]

    # 2. PlayerControllerAnvil.java — route priority, combat, and opening hand hooks
    pca = (forge / "forge-ai/src/main/java/forge/ai/anvil/PlayerControllerAnvil.java").read_text(encoding="utf-8")
    for method, player_arg, is_atk in [("declareAttackers", "attacker", "true"), ("declareBlockers", "defender", "false")]:
        anchor = f"public void {method}(Player {player_arg}, Combat combat) {{"
        pca = _replace_once(
            pca,
            anchor,
            anchor + f"\n        if (AlphaZeroDriver.combatEnabled({player_arg}) && EdhCombat.apply(this, {player_arg}, combat, {is_atk}, () -> super.{method}({player_arg}, combat))) return;",
            f"PlayerControllerAnvil.{method}",
        )
    pca = _replace_once(
        pca,
        "private List<SpellAbility> chooseSpellAbilityToPlayInner() {",
        "private List<SpellAbility> chooseSpellAbilityToPlayInner() {\n"
        "        if (AlphaZeroDriver.acts(player)) return AlphaZeroDriver.choose(player, () -> super.chooseSpellAbilityToPlay());",
        "PlayerControllerAnvil.priority",
    )
    pca = _replace_once(
        pca,
        "public boolean mulliganKeepHand(Player firstPlayer, int cardsToReturn) {",
        "public boolean mulliganKeepHand(Player firstPlayer, int cardsToReturn) {\n"
        "        if (AlphaZeroDriver.configured() && !getGame().isSimulationCopy()) {\n"
        "            return AlphaZeroDriver.mulliganKeepHand(player, firstPlayer, cardsToReturn, () -> super.mulliganKeepHand(firstPlayer, cardsToReturn));\n"
        "        }",
        "PlayerControllerAnvil.mulligan",
    )
    pca = _replace_once(
        pca,
        "public CardCollectionView tuckCardsViaMulligan(CardCollectionView hand, int cardsToReturn) {",
        "public CardCollectionView tuckCardsViaMulligan(CardCollectionView hand, int cardsToReturn) {\n"
        "        if (AlphaZeroDriver.acts(player)) {\n"
        "            return AlphaZeroDriver.tuckCardsViaMulligan(player, hand, cardsToReturn, () -> super.tuckCardsViaMulligan(hand, cardsToReturn));\n"
        "        }",
        "PlayerControllerAnvil.tuckCardsViaMulligan",
    )
    gen_files.append(save_gen("PlayerControllerAnvil", pca))

    # 3. MulliganService.java — record post-mulligan kept hands for strict pairing verification
    mull = (forge / "forge-game/src/main/java/forge/game/mulligan/MulliganService.java").read_text(encoding="utf-8")
    mull = _replace_once(
        mull,
        "        runPostMulligans();",
        "        runPostMulligans();\n        forge.ai.anvil.AlphaZeroDriver.kept(game);",
        "MulliganService.kept",
    )
    gen_files.append(save_gen("MulliganService", mull))

    # 4. CensusPlayerController.java — track play telemetry & hook V4/V5 in-resolution choices (Groups A + B + C)
    census = (forge / "forge-ai/src/main/java/forge/ai/anvil/CensusPlayerController.java").read_text(encoding="utf-8")
    census = _replace_once(
        census,
        "boolean __r = super.playChosenSpellAbility(sa);",
        "boolean __r = super.playChosenSpellAbility(sa);\n        AlphaZeroDriver.played(getPlayer(), sa, __r);",
        "CensusPlayerController.played",
    )
    # Group A: Redirect, Prepared Trigger/Copy, Direct Target, Modal/Spree
    census = _replace_once(
        census,
        "TargetChoices __r = super.chooseNewTargetsFor(ability, filter, optional);",
        "TargetChoices __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseNewTargetsFor(getPlayer(), ability, filter, optional, () -> super.chooseNewTargetsFor(ability, filter, optional))\n"
        "            : super.chooseNewTargetsFor(ability, filter, optional);",
        "CensusPlayerController.chooseNewTargetsFor",
    )
    census = _replace_once(
        census,
        "Surfaces.retargetPrepared(getGame(), getPlayer(), __o, __min, __max, cur);",
        "Surfaces.retargetPrepared(getGame(), getPlayer(), __o, __min, __max, cur);\n"
        "                if (AlphaZeroDriver.acts(getPlayer())) AlphaZeroDriver.retargetPrepared(getPlayer(), cur, __o, __min, __max, \"Trigger Targets\");",
        "CensusPlayerController.preparedTrigger",
    )
    census = _replace_once(
        census,
        "Surfaces.retargetPrepared(getGame(), getPlayer(), __o, __min, __max, cur, \"chooseTargetsFor\");",
        "Surfaces.retargetPrepared(getGame(), getPlayer(), __o, __min, __max, cur, \"chooseTargetsFor\");\n"
        "                if (AlphaZeroDriver.acts(getPlayer())) AlphaZeroDriver.retargetPrepared(getPlayer(), cur, __o, __min, __max, \"Copy Targets\");",
        "CensusPlayerController.preparedCopy",
    )
    census = _replace_once(
        census,
        "boolean __r = super.chooseTargetsFor(currentAbility);",
        "boolean __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseTargetsFor(getPlayer(), currentAbility, () -> super.chooseTargetsFor(currentAbility))\n"
        "            : super.chooseTargetsFor(currentAbility);",
        "CensusPlayerController.chooseTargetsFor",
    )
    census = _replace_once(
        census,
        "List<AbilitySub> __r = super.chooseModeForAbility(sa, possible, min, num, allowRepeat);",
        "List<AbilitySub> __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseModesForAbility(getPlayer(), sa, possible, min, num, allowRepeat, () -> super.chooseModeForAbility(sa, possible, min, num, allowRepeat))\n"
        "            : super.chooseModeForAbility(sa, possible, min, num, allowRepeat);",
        "CensusPlayerController.chooseModeForAbility",
    )
    # Group B: Scry, Surveil, Brainstorm/Zone Ordering, WillPutCardOnTop, Simultaneous Triggers
    census = _replace_once(
        census,
        "ImmutablePair<CardCollection, CardCollection> __r = super.arrangeForScry(topN);",
        "ImmutablePair<CardCollection, CardCollection> __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.arrangeForScryOrSurveil(getPlayer(), topN, false, () -> super.arrangeForScry(topN))\n"
        "            : super.arrangeForScry(topN);",
        "CensusPlayerController.arrangeForScry",
    )
    census = _replace_once(
        census,
        "ImmutablePair<CardCollection, CardCollection> __r = super.arrangeForSurveil(topN);",
        "ImmutablePair<CardCollection, CardCollection> __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.arrangeForScryOrSurveil(getPlayer(), topN, true, () -> super.arrangeForSurveil(topN))\n"
        "            : super.arrangeForSurveil(topN);",
        "CensusPlayerController.arrangeForSurveil",
    )
    census = _replace_once(
        census,
        "CardCollectionView __r = super.orderMoveToZoneList(cards, destinationZone, source);",
        "CardCollectionView __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.orderMoveToZoneList(getPlayer(), cards, destinationZone, source, () -> super.orderMoveToZoneList(cards, destinationZone, source))\n"
        "            : super.orderMoveToZoneList(cards, destinationZone, source);",
        "CensusPlayerController.orderMoveToZoneList",
    )
    census = _replace_once(
        census,
        "boolean __r = super.willPutCardOnTop(c);",
        "boolean __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.willPutCardOnTop(getPlayer(), c, () -> super.willPutCardOnTop(c))\n"
        "            : super.willPutCardOnTop(c);",
        "CensusPlayerController.willPutCardOnTop",
    )
    census = _replace_once(
        census,
        "List<SpellAbility> __r = super.orderSimultaneousSa(activePlayerSAs);",
        "List<SpellAbility> __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.orderSimultaneousSa(getPlayer(), activePlayerSAs, () -> super.orderSimultaneousSa(activePlayerSAs))\n"
        "            : super.orderSimultaneousSa(activePlayerSAs);",
        "CensusPlayerController.orderSimultaneousSa",
    )
    # Group C: Tutors, Multi-Card Effects/Discard/Sac/Destroy, Convoke/Improvise, Tax, Confirm, Piles
    census = _replace_once(
        census,
        "Card __r = super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList, delayedReveal, selectPrompt, isOptional, decider);",
        "if (delayedReveal != null && AlphaZeroDriver.acts(getPlayer())) reveal(delayedReveal);\n"
        "        Card __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseSingleCardForZone(getPlayer(), destination, origin, sa, fetchList, selectPrompt, isOptional, () -> super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList, delayedReveal, selectPrompt, isOptional, decider))\n"
        "            : super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList, delayedReveal, selectPrompt, isOptional, decider);",
        "CensusPlayerController.chooseSingleCardForZoneChange",
    )
    census = _replace_once(
        census,
        "CardCollectionView __r = super.chooseCardsForEffect(sourceList, sa, title, min, max, isOptional, params);",
        "CardCollectionView __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsForEffect(getPlayer(), sourceList, sa, title, min, max, isOptional, () -> super.chooseCardsForEffect(sourceList, sa, title, min, max, isOptional, params))\n"
        "            : super.chooseCardsForEffect(sourceList, sa, title, min, max, isOptional, params);",
        "CensusPlayerController.chooseCardsForEffect",
    )
    census = _replace_once(
        census,
        "T __r = super.chooseSingleEntityForEffect(optionList, delayedReveal, sa, title, isOptional, relatedPlayer, params);",
        "T __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseSingleEntity(getPlayer(), optionList, sa, title, isOptional, () -> super.chooseSingleEntityForEffect(optionList, delayedReveal, sa, title, isOptional, relatedPlayer, params))\n"
        "            : super.chooseSingleEntityForEffect(optionList, delayedReveal, sa, title, isOptional, relatedPlayer, params);",
        "CensusPlayerController.chooseSingleEntityForEffect",
    )
    census = _replace_once(
        census,
        "CardCollection __r = super.chooseCardsToDiscardFrom(playerDiscard, sa, validCards, min, max, visibleToChooser);",
        "CardCollection __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsMulti(getPlayer(), validCards, sa, \"Discard\", min, max, true, () -> super.chooseCardsToDiscardFrom(playerDiscard, sa, validCards, min, max, visibleToChooser))\n"
        "            : super.chooseCardsToDiscardFrom(playerDiscard, sa, validCards, min, max, visibleToChooser);",
        "CensusPlayerController.chooseCardsToDiscardFrom",
    )
    census = _replace_once(
        census,
        "CardCollectionView __r = super.chooseCardsToDiscardToMaximumHandSize(numDiscard);",
        "CardCollectionView __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsMulti(getPlayer(), getPlayer().getCardsIn(ZoneType.Hand), null, \"Discard to hand size\", numDiscard, numDiscard, true, () -> super.chooseCardsToDiscardToMaximumHandSize(numDiscard))\n"
        "            : super.chooseCardsToDiscardToMaximumHandSize(numDiscard);",
        "CensusPlayerController.chooseCardsToDiscardToMaximumHandSize",
    )
    census = _replace_once(
        census,
        "CardCollectionView __r = super.choosePermanentsToSacrifice(sa, min, max, validTargets, message);",
        "CardCollectionView __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsMulti(getPlayer(), validTargets, sa, \"Sacrifice: \" + (message == null ? \"\" : message), min, max, true, () -> super.choosePermanentsToSacrifice(sa, min, max, validTargets, message))\n"
        "            : super.choosePermanentsToSacrifice(sa, min, max, validTargets, message);",
        "CensusPlayerController.choosePermanentsToSacrifice",
    )
    census = _replace_once(
        census,
        "CardCollectionView __r = super.choosePermanentsToDestroy(sa, min, max, validTargets, message);",
        "CardCollectionView __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsMulti(getPlayer(), validTargets, sa, \"Destroy: \" + (message == null ? \"\" : message), min, max, true, () -> super.choosePermanentsToDestroy(sa, min, max, validTargets, message))\n"
        "            : super.choosePermanentsToDestroy(sa, min, max, validTargets, message);",
        "CensusPlayerController.choosePermanentsToDestroy",
    )
    census = _replace_once(
        census,
        "Map<Card, ManaCostShard> __r = super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts, creatures, maxReduction);",
        "Map<Card, ManaCostShard> __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsForConvokeOrImprovise(getPlayer(), sa, manaCost, untappedCards, artifacts, creatures, maxReduction, () -> super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts, creatures, maxReduction))\n"
        "            : super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts, creatures, maxReduction);",
        "CensusPlayerController.chooseCardsForConvokeOrImprovise",
    )
    census = _replace_once(
        census,
        "boolean __r = super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers);",
        "boolean __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.payCostToPreventEffect(getPlayer(), cost, sa, alreadyPaid, allPayers, () -> super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers))\n"
        "            : super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers);",
        "CensusPlayerController.payCostToPreventEffect",
    )
    census = _replace_once(
        census,
        "boolean __r = super.confirmTrigger(sa);",
        "boolean __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.confirmTrigger(getPlayer(), sa, () -> super.confirmTrigger(sa))\n"
        "            : super.confirmTrigger(sa);",
        "CensusPlayerController.confirmTrigger",
    )
    census = _replace_once(
        census,
        "boolean __r = super.chooseCardsPile(sa, pile1, pile2, faceUp);",
        "boolean __r = AlphaZeroDriver.acts(getPlayer())\n"
        "            ? AlphaZeroDriver.chooseCardsPile(getPlayer(), sa, pile1, pile2, faceUp, () -> super.chooseCardsPile(sa, pile1, pile2, faceUp))\n"
        "            : super.chooseCardsPile(sa, pile1, pile2, faceUp);",
        "CensusPlayerController.chooseCardsPile",
    )
    gen_files.append(save_gen("CensusPlayerController", census))

    # 5. PhaseHandler.java — safe cross-combat phase & extra-turn schedule copying (incl. delayed triggers like Final Fortune!)
    phase = (forge / "forge-game/src/main/java/forge/game/phase/PhaseHandler.java").read_text(encoding="utf-8")
    phase_mark = "    public final boolean devAdvanceToPhase(PhaseType targetPhase) {"
    phase = _replace_once(
        phase,
        phase_mark,
        """    public void searchCopySchedule(PhaseHandler source) {
        if (!game.isSimulationCopy()) throw new IllegalStateException("live schedule");
        nCombatsThisTurn = source.nCombatsThisTurn;
        extraPhases.clear();
        for (var entry : source.extraPhases.entrySet()) {
            Stack<ExtraPhase> copy = new Stack<>();
            for (ExtraPhase e : entry.getValue()) {
                ExtraPhase epCopy = new ExtraPhase(e.getPhase());
                for (forge.game.trigger.Trigger deltrig : e.getDelayedTriggers()) {
                    forge.game.card.Card liveHost = deltrig.getHostCard();
                    forge.game.card.Card simHost = liveHost != null ? game.findById(liveHost.getId()) : null;
                    if (simHost != null) {
                        epCopy.addTrigger(deltrig.copy(simHost, true));
                    }
                }
                copy.add(epCopy);
            }
            extraPhases.put(entry.getKey(), copy);
        }
        extraTurns.clear();
        java.util.List<Player> liveReg = source.game.getRegisteredPlayers();
        java.util.List<Player> simReg = game.getRegisteredPlayers();
        for (ExtraTurn et : source.extraTurns) {
            int pidx = et.getPlayer() != null ? liveReg.indexOf(et.getPlayer()) : -1;
            if (pidx < 0 || pidx >= simReg.size()) continue;
            ExtraTurn etCopy = new ExtraTurn(simReg.get(pidx));
            for (forge.game.trigger.Trigger deltrig : et.getDelayedTriggers()) {
                forge.game.card.Card liveHost = deltrig.getHostCard();
                forge.game.card.Card simHost = liveHost != null ? game.findById(liveHost.getId()) : null;
                if (simHost != null) {
                    etCopy.addTrigger(deltrig.copy(simHost, true));
                }
            }
            extraTurns.push(etCopy);
        }
    }
    public boolean searchNextPhase() {
        if (!game.isSimulationCopy()) throw new IllegalStateException("live advance");
        if (game.isGameOver() || checkStateBasedEffects()) return false;
        onPhaseEnd();
        advanceToNextPhase();
        onPhaseBegin();
        return !game.isGameOver();
    }
    public void searchDeclareBlockers() {
        if (!game.isSimulationCopy()) throw new IllegalStateException("live blockers");
        if (combat == null || phase != PhaseType.COMBAT_DECLARE_BLOCKERS) {
            throw new IllegalStateException("missing block root");
        }
        for (Card b : new java.util.ArrayList<>(combat.getAllBlockers())) {
            combat.undoBlockingAssignment(b);
        }
        game.getStack().freezeStack(null);
        declareBlockersTurnBasedAction();
        game.getStack().unfreezeStack();
    }
"""
        + phase_mark,
        "PhaseHandler.search",
    )
    gen_files.append(save_gen("PhaseHandler", phase))

    # 6. CardDamageHistory.java — copy attack history into simulation copies
    hist = (forge / "forge-game/src/main/java/forge/game/card/CardDamageHistory.java").read_text(encoding="utf-8")
    hist_mark = "    public final int getCreatureAttacksThisTurn() {"
    hist = _replace_once(
        hist,
        hist_mark,
        """    public void searchCopyAttackHistory(CardDamageHistory source, java.util.function.Function<GameEntity, GameEntity> map) {
        attackedThisTurn = new java.util.ArrayList<>();
        for (GameEntity target : source.attackedThisTurn) attackedThisTurn.add(map.apply(target));
        attacksThisGame = source.attacksThisGame;
        creatureAttackedThisCombat = source.creatureAttackedThisCombat;
        creatureBlockedThisCombat = source.creatureBlockedThisCombat;
        creatureGotBlockedThisCombat = source.creatureGotBlockedThisCombat;
        attackedBattleThisTurn = source.attackedBattleThisTurn;
    }
"""
        + hist_mark,
        "CardDamageHistory.search",
    )
    gen_files.append(save_gen("CardDamageHistory", hist))

    # 7. GameStateEvaluator.java — expose static evaluation on simulation copies
    ev = (forge / "forge-ai/src/main/java/forge/ai/simulation/GameStateEvaluator.java").read_text(encoding="utf-8")
    ev_mark = "    private Score getScoreForGameStateImpl("
    ev = _replace_once(
        ev,
        ev_mark,
        """    public Score searchStaticScore(Game game, Player p) {
        if (!game.isSimulationCopy()) throw new IllegalStateException("score expects a copy");
        if (game.isGameOver() || !p.isInGame()) return getTerminalScore(game, p);
        return getScoreForGameStateImpl(game, p);
    }
"""
        + ev_mark,
        "GameStateEvaluator.search",
    )
    gen_files.append(save_gen("GameStateEvaluator", ev))

    # 8. AiCostDecision.java — honor model-directed Sacrifice, Exile (Force of Will/Chrome Mox/Breach), and Discard extra costs
    acd = (forge / "forge-ai/src/main/java/forge/ai/AiCostDecision.java").read_text(encoding="utf-8")
    acd_mark = "    public PaymentDecision visit(CostSacrifice cost) {"
    acd = _replace_once(
        acd,
        acd_mark,
        acd_mark
        + "\n        Card __azSac = forge.ai.anvil.AlphaZeroDriver.consumeDirectedSacrifice(player, ability, cost);"
        + "\n        if (__azSac != null) return PaymentDecision.card(__azSac);",
        "AiCostDecision.sacrifice",
    )
    acd = _replace_once(
        acd,
        "    public PaymentDecision visit(CostExile cost) {",
        "    public PaymentDecision visit(CostExile cost) {"
        + "\n        CardCollection __azEx = forge.ai.anvil.AlphaZeroDriver.consumeDirectedExileCost(player, ability, cost);"
        + "\n        if (__azEx != null) return PaymentDecision.card(__azEx);",
        "AiCostDecision.exile",
    )
    acd = _replace_once(
        acd,
        "    public PaymentDecision visit(CostDiscard cost) {",
        "    public PaymentDecision visit(CostDiscard cost) {"
        + "\n        CardCollection __azDis = forge.ai.anvil.AlphaZeroDriver.consumeDirectedDiscardCost(player, ability, cost);"
        + "\n        if (__azDis != null) { discarded.addAll(__azDis); return PaymentDecision.card(__azDis); }",
        "AiCostDecision.discard",
    )
    gen_files.append(save_gen("AiCostDecision", acd))

    # 9. ComputerUtilMana.java — preserve colors needed for instant-speed counterspells/interaction (AI seat only!)
    cum = (forge / "forge-ai/src/main/java/forge/ai/ComputerUtilMana.java").read_text(encoding="utf-8")
    cum_mark = "            AiDeckStatistics stats = AiDeckStatistics.fromCards(hand);"
    cum = _replace_once(
        cum,
        cum_mark,
        cum_mark
        + "\n            if (sa.getActivatingPlayer() != null && sa.getActivatingPlayer().getGame() != null"
        + "\n                    && (forge.ai.anvil.AlphaZeroDriver.acts(sa.getActivatingPlayer()) || sa.getActivatingPlayer().getGame().isSimulationCopy())) {"
        + "\n                forge.ai.anvil.EdhFeatures.boostInstantManaReservePips(hand, stats.maxPips);"
        + "\n            }",
        "ComputerUtilMana.instantReserve",
    )
    gen_files.append(save_gen("ComputerUtilMana", cum))

    # Write cross-platform java.args with java/classes first (+ C++ ONNX Runtime Java fat JAR)
    ort_jar = ensure_onnxruntime_jar()
    cp_entries = [str(cls_dir), str(ort_jar)] + ensure_maven_classpath(forge, force=force_cp)
    cp_str = os.pathsep.join(cp_entries)
    args_file = JAVA_DIR / "java.args"
    # Quote classpath cleanly for javac/java @argfile on both Windows and Linux
    escaped_cp = cp_str.replace("\\", "/")
    args_file.write_text(f'-classpath\n"{escaped_cp}"\n', encoding="utf-8", newline="\n")

    overlay_sources = [
        JAVA_DIR / "OracleTextEncoder.java",
        JAVA_DIR / "EdhFeatures.java",
        JAVA_DIR / "BeliefDeterminizer.java",
        JAVA_DIR / "OnnxV5Net.java",
        JAVA_DIR / "AlphaZeroNet.java",
        JAVA_DIR / "V5TacticalTeacher.java",
        JAVA_DIR / "EdhCombat.java",
        JAVA_DIR / "AlphaZeroDriver.java",
        JAVA_DIR / "AlphaZeroMcts.java",
        *gen_files,
    ]
    javac = _find_tool("javac")
    print(f"[build] Compiling {len(overlay_sources)} Java files against {forge} ...", flush=True)
    try:
        subprocess.run(
            [
                javac,
                f"@{args_file}",
                "--release",
                "17",
                "-encoding",
                "UTF-8",
                "-proc:none",
                "-d",
                str(cls_dir),
                *[str(f) for f in overlay_sources],
            ],
            check=True,
        )
    except Exception:
        args_file.unlink(missing_ok=True)
        raise
    print(f"[build] Overlay built cleanly -> {cls_dir}", flush=True)
    return args_file


def resolve_forge_worker_cwd(forge_dir: Path) -> Path:
    """Resolve the JVM working directory so Forge's `../forge-gui/res/languages` lookup succeeds.

    In `Forge v.GIT` builds, `GuiDesktop.getAssetsDir()` returns `"../forge-gui/"` relative to cwd,
    so cwd MUST be a direct child of a directory containing `forge-gui/res/languages`.
    """
    candidates: list[Path] = []
    if os.environ.get("FORGE_WORKER_CWD"):
        candidates.append(Path(os.environ["FORGE_WORKER_CWD"]))
    # Standard full clone (Colab / `mtg-alphazero setup`): forge_dir/forge-gui-desktop -> ../forge-gui/
    candidates.append(forge_dir / "forge-gui-desktop")
    # Local sparse-checkout fallback beside anvil-bench-24: anvil-bench-24/worker -> ../forge-gui/
    candidates.append(forge_dir.parent / "anvil-bench-24" / "worker")

    for cwd in candidates:
        assets = cwd.parent / "forge-gui"
        if cwd.is_dir() and (assets / "res" / "languages").is_dir() and (assets / "res" / "cardsfolder").is_dir():
            return cwd
    raise FileNotFoundError(
        f"Could not find a Forge worker cwd with sibling `../forge-gui/res/languages`. "
        f"Checked: {[str(c) for c in candidates]}. Run `mtg-alphazero setup` for a full Forge checkout."
    )


def forge_worker_env(forge_dir: Path) -> dict[str, str]:
    """Environment for headless Forge JVM workers (prevents AWT dead-DISPLAY crash on Colab/Linux)."""
    env = dict(os.environ)
    env["FORGE_DIR"] = str(forge_dir)
    if sys.platform != "win32":
        env.pop("DISPLAY", None)
    return env


def forge_java_base_cmd(
    args_file: Path,
    deck_dir: Path,
    heap_mb: int,
    active_cpus: int = 2,
) -> list[str]:
    """Build cross-platform base Java command for Forge workers."""
    cmd = [
        _find_tool("java"),
        f"@{args_file}",
        f"-Xmx{heap_mb}m",
        f"-XX:ActiveProcessorCount={active_cpus}",
        "-XX:+ExitOnOutOfMemoryError",
        "-Dfile.encoding=UTF-8",
        "-Danvil.nogui=on",
        "-Danvil.crash.trace=true",
        f"-Danvil.deckdir={deck_dir}",
    ]
    text_enc = REPO_ROOT / "checkpoints" / "oracle_text_svd16.json"
    if text_enc.is_file():
        cmd.append(f"-Daz.textEncoder={text_enc}")
    text_enc_v5 = REPO_ROOT / "checkpoints" / "oracle_text_svd32.json"
    if text_enc_v5.is_file():
        cmd.append(f"-Daz.textEncoderV5={text_enc_v5}")
    dense_enc_v5 = REPO_ROOT / "checkpoints" / "oracle_text_dense32_int8.bin"
    if dense_enc_v5.is_file():
        cmd.append(f"-Daz.denseTextEncoderV5={dense_enc_v5}")
    if sys.platform != "win32":
        cmd.append("-Djava.awt.headless=true")
    return cmd
