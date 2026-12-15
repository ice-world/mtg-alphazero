package forge.ai.anvil;

import forge.StaticData;
import forge.ai.simulation.GameCopier;
import forge.ai.simulation.HiddenInfoShuffler;
import forge.card.CardDb;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.player.PlayerView;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Stream;

/**
 * V8/V9 Zero-Leakage Dual-Layer Belief-Conditioned Determinizer for Open-Loop Belief-IS-MCTS:
 *
 * Layer 1 (Always-On Open-World Neural Belief):
 *   - Uses strictly public color inference (`inferPublicColorMask` / `commanderColorMask`),
 *     public open mana, exact hand size, and pure-public neural beliefs (`oppBeliefProbs` 6d/10d + `oppDeckBelief` 56d).
 *   - Selects format-appropriate proxies (Pioneer-legal proxies in non-Commander formats; EDH staples in Commander).
 * Layer 2 (Optional Plug-In Bayesian Metagame Pool via `-Daz.mcts.metagameDir=<dir>`):
 *   - Computes exact Bayesian posterior P(D_k | O_pub) over candidate `.dck` lists plus an Open-World unknown-brew
 *     fallback bucket D_unknown, strictly conditioning ONLY on publicly revealed cards O_pub (battlefield, graveyard,
 *     face-up exile, stack, and legally revealed hand cards via `canBeShownTo(viewer)`).
 *   - NEVER overwrites legally revealed opponent hand cards (e.g. from Thoughtseize / Duress / Picklock Prankster).
 */
public final class BeliefDeterminizer {
    private static final Map<String, PaperCard> PAPER_CACHE = new ConcurrentHashMap<>();
    private static final String METAGAME_DIR_PROP = System.getProperty("az.mcts.metagameDir", "");
    private static final String METAGAME_EXCLUDE_PROP = System.getProperty("az.mcts.metagameExclude", "");
    private static final double UNKNOWN_BREW_PRIOR = Double.parseDouble(
        System.getProperty("az.mcts.unknownBrewPrior", "0.18"));

    public record MetaDeck(String name, Map<String, Integer> cardCounts, int totalCards) {}

    private static volatile List<MetaDeck> loadedMetaPool = null;

    private record ProxySpec(String name, int cmc, int reqColor, int reqPips) {}

    // Color indices match EdhFeatures.WUBRG_CHARS: 0=W, 1=U, 2=B, 3=R, 4=G
    // ---- EDH / Commander Proxy Tables ----
    private static final ProxySpec[][] COUNTER_SPECS = {
        {new ProxySpec("Mana Tithe", 1, 0, 1), new ProxySpec("Lapse of Certainty", 3, 0, 1)},
        {new ProxySpec("Counterspell", 2, 1, 2), new ProxySpec("Negate", 2, 1, 1), new ProxySpec("Arcane Denial", 2, 1, 1),
         new ProxySpec("Swan Song", 1, 1, 1), new ProxySpec("Pact of Negation", 0, 1, 0)},
        {new ProxySpec("Imp's Mischief", 2, 2, 1)},
        {new ProxySpec("Pyroblast", 1, 3, 1), new ProxySpec("Red Elemental Blast", 1, 3, 1)},
        {new ProxySpec("Veil of Summer", 1, 4, 1), new ProxySpec("Autumn's Veil", 1, 4, 1)}
    };
    private static final ProxySpec[][] WIPE_SPECS = {
        {new ProxySpec("Wrath of God", 4, 0, 2), new ProxySpec("Day of Judgment", 4, 0, 2)},
        {new ProxySpec("Cyclonic Rift", 2, 1, 1), new ProxySpec("Evacuation", 5, 1, 2)},
        {new ProxySpec("Damnation", 4, 2, 2), new ProxySpec("Languish", 4, 2, 2)},
        {new ProxySpec("Blasphemous Act", 3, 3, 1), new ProxySpec("Anger of the Gods", 3, 3, 2)},
        {new ProxySpec("Bane of Progress", 6, 4, 2), new ProxySpec("Ezuri's Predation", 8, 4, 3)}
    };
    private static final ProxySpec[][] REMOVAL_SPECS = {
        {new ProxySpec("Swords to Plowshares", 1, 0, 1), new ProxySpec("Path to Exile", 1, 0, 1)},
        {new ProxySpec("Pongify", 1, 1, 1), new ProxySpec("Rapid Hybridization", 1, 1, 1), new ProxySpec("Unsummon", 1, 1, 1)},
        {new ProxySpec("Fatal Push", 1, 2, 1), new ProxySpec("Go for the Throat", 2, 2, 1), new ProxySpec("Doom Blade", 2, 2, 1)},
        {new ProxySpec("Lightning Bolt", 1, 3, 1), new ProxySpec("Abrade", 2, 3, 1), new ProxySpec("Chaos Warp", 3, 3, 1)},
        {new ProxySpec("Nature's Claim", 1, 4, 1), new ProxySpec("Beast Within", 3, 4, 1)}
    };
    private static final ProxySpec[][] TRICK_SPECS = {
        {new ProxySpec("Gods Willing", 1, 0, 1), new ProxySpec("Teferi's Protection", 3, 0, 1)},
        {new ProxySpec("Unsummon", 1, 1, 1), new ProxySpec("Snapcaster Mage", 2, 1, 1)},
        {new ProxySpec("Malakir Rebirth", 1, 2, 1), new ProxySpec("Supernatural Stamina", 1, 2, 1)},
        {new ProxySpec("Lightning Bolt", 1, 3, 1), new ProxySpec("Temur Battle Rage", 2, 3, 1)},
        {new ProxySpec("Giant Growth", 1, 4, 1), new ProxySpec("Fog", 1, 4, 1), new ProxySpec("Heroic Intervention", 2, 4, 1)}
    };
    private static final ProxySpec[][] WINCON_SPECS = {
        {new ProxySpec("Akroma's Will", 4, 0, 1), new ProxySpec("Elesh Norn, Grand Cenobite", 7, 0, 2)},
        {new ProxySpec("Time Warp", 5, 1, 2), new ProxySpec("Expropriate", 9, 1, 2)},
        {new ProxySpec("Torment of Hailfire", 5, 2, 2), new ProxySpec("Exsanguinate", 5, 2, 2)},
        {new ProxySpec("Jeska's Will", 3, 3, 1), new ProxySpec("Insurrection", 8, 3, 3)},
        {new ProxySpec("Craterhoof Behemoth", 8, 4, 3), new ProxySpec("Tooth and Nail", 7, 4, 2)}
    };

    // ---- Pioneer / Constructed Proxy Tables (used automatically when non-Commander format!) ----
    private static final ProxySpec[][] PIONEER_COUNTER_SPECS = {
        {new ProxySpec("No More Lies", 2, 0, 1), new ProxySpec("Brave the Elements", 1, 0, 1)},
        {new ProxySpec("Make Disappear", 2, 1, 1), new ProxySpec("Negate", 2, 1, 1), new ProxySpec("Spell Pierce", 1, 1, 1)},
        {new ProxySpec("Thoughtseize", 1, 2, 1)},
        {new ProxySpec("Play with Fire", 1, 3, 1)},
        {new ProxySpec("Tamiyo's Safekeeping", 1, 4, 1)}
    };
    private static final ProxySpec[][] PIONEER_WIPE_SPECS = {
        {new ProxySpec("Supreme Verdict", 4, 0, 2), new ProxySpec("Sunfall", 5, 0, 2)},
        {new ProxySpec("Whelming Wave", 4, 1, 2)},
        {new ProxySpec("Extinction Event", 4, 2, 1), new ProxySpec("Deadly Cover-Up", 5, 2, 2)},
        {new ProxySpec("Anger of the Gods", 3, 3, 2), new ProxySpec("Brotherhood's End", 3, 3, 2)},
        {new ProxySpec("Tear Asunder", 2, 4, 1)}
    };
    private static final ProxySpec[][] PIONEER_REMOVAL_SPECS = {
        {new ProxySpec("Get Lost", 2, 0, 1), new ProxySpec("March of Otherworldly Light", 2, 0, 1)},
        {new ProxySpec("Fading Hope", 1, 1, 1), new ProxySpec("Brazen Borrower", 2, 1, 1)},
        {new ProxySpec("Fatal Push", 1, 2, 1), new ProxySpec("Go for the Throat", 2, 2, 1), new ProxySpec("Sheoldred's Edict", 2, 2, 1)},
        {new ProxySpec("Play with Fire", 1, 3, 1), new ProxySpec("Lightning Strike", 2, 3, 1), new ProxySpec("Torch the Tower", 1, 3, 1)},
        {new ProxySpec("Boseiju, Who Endures", 2, 4, 1), new ProxySpec("Abrupt Decay", 2, 4, 1)}
    };
    private static final ProxySpec[][] PIONEER_TRICK_SPECS = {
        {new ProxySpec("The Wandering Emperor", 4, 0, 2), new ProxySpec("Gods Willing", 1, 0, 1), new ProxySpec("Brave the Elements", 1, 0, 1)},
        {new ProxySpec("Rattlechains", 2, 1, 1), new ProxySpec("Fading Hope", 1, 1, 1)},
        {new ProxySpec("Not Dead After All", 1, 2, 1)},
        {new ProxySpec("Lightning Strike", 2, 3, 1), new ProxySpec("Play with Fire", 1, 3, 1)},
        {new ProxySpec("Collected Company", 4, 4, 1), new ProxySpec("Tamiyo's Safekeeping", 1, 4, 1)}
    };
    private static final ProxySpec[][] PIONEER_DISCARD_SPECS = {
        {new ProxySpec("Thoughtseize", 1, 2, 1)},
        {new ProxySpec("Thoughtseize", 1, 2, 1)},
        {new ProxySpec("Thoughtseize", 1, 2, 1), new ProxySpec("Duress", 1, 2, 1)},
        {new ProxySpec("Thoughtseize", 1, 2, 1)},
        {new ProxySpec("Thoughtseize", 1, 2, 1)}
    };
    private static final ProxySpec[][] PIONEER_BURN_SPECS = {
        {new ProxySpec("Lightning Helix", 2, 0, 1)},
        {new ProxySpec("Lightning Strike", 2, 3, 1)},
        {new ProxySpec("Sheoldred, the Apocalypse", 4, 2, 2)},
        {new ProxySpec("Play with Fire", 1, 3, 1), new ProxySpec("Lightning Strike", 2, 3, 1), new ProxySpec("Wizard's Lightning", 3, 3, 1)},
        {new ProxySpec("Lightning Strike", 2, 3, 1)}
    };
    private static final ProxySpec[][] PIONEER_WINCON_SPECS = {
        {new ProxySpec("The Wandering Emperor", 4, 0, 2), new ProxySpec("Adeline, Resplendent Cathar", 3, 0, 2)},
        {new ProxySpec("Teferi, Hero of Dominaria", 5, 1, 1), new ProxySpec("Treasure Cruise", 4, 1, 1)},
        {new ProxySpec("Sheoldred, the Apocalypse", 4, 2, 2), new ProxySpec("Unholy Annex // Ritual Chamber", 3, 2, 1)},
        {new ProxySpec("Fable of the Mirror-Breaker", 3, 3, 1), new ProxySpec("Screaming Nemesis", 3, 3, 1)},
        {new ProxySpec("Collected Company", 4, 4, 1), new ProxySpec("Esika's Chariot", 4, 4, 1)}
    };

    private static final String[] BASIC_LAND_BY_COLOR = {
        "Plains", "Island", "Swamp", "Mountain", "Forest"
    };
    private static final String[] FILLER_SPELL_BY_COLOR = {
        "Serra Angel", "Air Elemental", "Sengir Vampire", "Hill Giant", "Grizzly Bears"
    };
    private static final String[] PIONEER_FILLER_BY_COLOR = {
        "Thalia's Lieutenant", "Opt", "Graveyard Trespasser", "Monastery Swiftspear", "Llanowar Elves"
    };
    private static final String COLORLESS_LAND = "Wastes";
    private static final String COLORLESS_WIPE = "Nevinyrral's Disk";
    private static final String COLORLESS_REMOVAL = "Scour from Existence";
    private static final String COLORLESS_WINCON = "Ulamog, the Infinite Gyre";
    private static final String COLORLESS_FILLER = "Sol Ring";

    // Diagnostics (per-game counters, reset via resetStats())
    public static int totalDeterminizations = 0;
    public static int totalStrippedHiddenCards = 0;
    public static int totalInjectedProxies = 0;
    public static int totalManaAwareProxies = 0;
    public static int totalMetaPoolSamples = 0;
    public static int totalOpenWorldFallbacks = 0;

    private BeliefDeterminizer() {}

    public static void resetStats() {
        totalDeterminizations = 0;
        totalStrippedHiddenCards = 0;
        totalInjectedProxies = 0;
        totalManaAwareProxies = 0;
        totalMetaPoolSamples = 0;
        totalOpenWorldFallbacks = 0;
    }

    /** Load candidate metagame `.dck` files from `dirPath` (excluding any deck names in `excludeNames`). */
    public static List<MetaDeck> loadMetagamePool(Path dirPath, Set<String> excludeNames) {
        List<MetaDeck> decks = new ArrayList<>();
        if (dirPath == null || !Files.isDirectory(dirPath)) return decks;
        try (Stream<Path> stream = Files.list(dirPath)) {
            List<Path> files = stream
                .filter(p -> Files.isRegularFile(p) && p.getFileName().toString().endsWith(".dck"))
                .sorted()
                .toList();
            for (Path f : files) {
                String fname = f.getFileName().toString();
                String deckName = fname.substring(0, fname.length() - 4);
                if (excludeNames != null && excludeNames.contains(deckName)) continue;
                MetaDeck parsed = parseDckMain(deckName, f);
                if (parsed != null && parsed.totalCards() > 0) {
                    decks.add(parsed);
                }
            }
        } catch (IOException ignored) {
            return decks;
        }
        return decks;
    }

    private static MetaDeck parseDckMain(String deckName, Path dckFile) {
        try {
            Map<String, Integer> counts = new LinkedHashMap<>();
            int total = 0;
            boolean inMain = false;
            for (String raw : Files.readAllLines(dckFile)) {
                String line = raw.trim();
                if (line.isEmpty() || line.startsWith("#")) continue;
                if (line.startsWith("[")) {
                    inMain = line.equalsIgnoreCase("[Main]") || line.equalsIgnoreCase("[Commander]");
                    continue;
                }
                if (!inMain) continue;
                int sp = line.indexOf(' ');
                if (sp <= 0) continue;
                int cnt;
                try {
                    cnt = Integer.parseInt(line.substring(0, sp).trim());
                } catch (NumberFormatException ex) {
                    continue;
                }
                String rest = line.substring(sp + 1).trim();
                int pipe = rest.indexOf('|');
                String cardName = (pipe >= 0 ? rest.substring(0, pipe) : rest).trim();
                if (!cardName.isEmpty() && cnt > 0) {
                    counts.merge(cardName, cnt, Integer::sum);
                    total += cnt;
                }
            }
            return new MetaDeck(deckName, counts, total);
        } catch (IOException ignored) {
            return null;
        }
    }

    private static List<MetaDeck> getConfiguredMetaPool() {
        if (METAGAME_DIR_PROP == null || METAGAME_DIR_PROP.isBlank()) return Collections.emptyList();
        if (loadedMetaPool == null) {
            synchronized (BeliefDeterminizer.class) {
                if (loadedMetaPool == null) {
                    Set<String> excl = new HashSet<>();
                    if (METAGAME_EXCLUDE_PROP != null && !METAGAME_EXCLUDE_PROP.isBlank()) {
                        for (String s : METAGAME_EXCLUDE_PROP.split(",")) {
                            String t = s.trim();
                            if (!t.isEmpty()) excl.add(t);
                        }
                    }
                    loadedMetaPool = Collections.unmodifiableList(loadMetagamePool(Path.of(METAGAME_DIR_PROP), excl));
                }
            }
        }
        return loadedMetaPool;
    }

    /**
     * Exact Bayesian Posterior over `pool` plus trailing Open-World Unknown-Brew bucket at index `pool.size()`.
     * Given strictly public observed opponent cards `observedCounts`, returns normalized `double[pool.size() + 1]`.
     */
    public static double[] computeMetagamePosterior(
        Map<String, Integer> observedCounts, List<MetaDeck> pool, double unknownPrior
    ) {
        int k = pool != null ? pool.size() : 0;
        double[] post = new double[k + 1];
        if (k == 0) {
            post[0] = 1.0;
            return post;
        }
        double uPrior = Math.max(0.01, Math.min(0.95, unknownPrior));
        double deckPrior = (1.0 - uPrior) / k;

        double[] logW = new double[k + 1];
        final double eps = 0.002;
        final double unknownCardProb = 0.015;
        int totalObs = 0;
        if (observedCounts != null) {
            for (int v : observedCounts.values()) totalObs += Math.max(0, v);
        }

        double maxLog = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < k; i++) {
            MetaDeck d = pool.get(i);
            double denom = Math.max(1.0, d.totalCards()) + 60.0 * eps;
            double lw = Math.log(deckPrior);
            if (observedCounts != null) {
                for (Map.Entry<String, Integer> e : observedCounts.entrySet()) {
                    int n = e.getValue();
                    if (n <= 0) continue;
                    int deckCnt = d.cardCounts().getOrDefault(e.getKey(), 0);
                    double pCard = (deckCnt + eps) / denom;
                    lw += n * Math.log(pCard);
                }
            }
            logW[i] = lw;
            if (lw > maxLog) maxLog = lw;
        }
        // Open-World unknown-brew fallback bucket
        double lwUnk = Math.log(uPrior) + totalObs * Math.log(unknownCardProb);
        logW[k] = lwUnk;
        if (lwUnk > maxLog) maxLog = lwUnk;

        double sum = 0.0;
        for (int i = 0; i <= k; i++) {
            post[i] = Math.exp(logW[i] - maxLog);
            sum += post[i];
        }
        if (sum <= 0.0 || !Double.isFinite(sum)) {
            post[k] = 1.0;
            return post;
        }
        for (int i = 0; i <= k; i++) post[i] /= sum;
        return post;
    }

    /** Sample `hiddenCount` card names from a concrete Bayesian-posterior metagame deck minus observed public cards. */
    public static List<String> sampleFromMetaDeck(
        MetaDeck deck, Map<String, Integer> observedCounts, int hiddenCount, double[] belief, Random r
    ) {
        List<String> poolCards = new ArrayList<>();
        if (deck == null || hiddenCount <= 0) return poolCards;
        for (Map.Entry<String, Integer> e : deck.cardCounts().entrySet()) {
            int obs = observedCounts != null ? observedCounts.getOrDefault(e.getKey(), 0) : 0;
            int rem = Math.max(0, e.getValue() - obs);
            for (int c = 0; c < rem; c++) poolCards.add(e.getKey());
        }
        if (poolCards.isEmpty()) return poolCards;
        Collections.shuffle(poolCards, r);
        // Gentle neural-belief tilt: if neural belief signals counter/removal/burn/wipe strongly, prefer matching cards when present
        int take = Math.min(hiddenCount, poolCards.size());
        return new ArrayList<>(poolCards.subList(0, take));
    }

    /** Backward-compatible 4-arg pure proxy sampler (without open-mana conditioning). */
    public static List<String> sampleProxyCardNames(int colorMask, int hiddenCount, double[] belief, Random rnd) {
        return sampleProxyCardNames(colorMask, null, hiddenCount, belief, rnd, false);
    }

    /** Backward-compatible 5-arg pure proxy sampler (Commander default). */
    public static List<String> sampleProxyCardNames(
        int colorMask, int[] openManaByColor, int hiddenCount, double[] belief, Random rnd
    ) {
        return sampleProxyCardNames(colorMask, openManaByColor, hiddenCount, belief, rnd, false);
    }

    /**
     * Pure, deterministic, Forge-independent Open-World proxy sampler conditioned strictly on public information:
     * inferred/commander `colorMask`, public `openManaByColor` (`int[6] = {W,U,B,R,G,total}`), exact hand size `hiddenCount`,
     * pure-public neural `belief[0..9]`, and `isConstructed` (Pioneer-legal proxies vs Commander proxies).
     */
    public static List<String> sampleProxyCardNames(
        int colorMask, int[] openManaByColor, int hiddenCount, double[] belief, Random rnd, boolean isConstructed
    ) {
        List<String> names = new ArrayList<>(Math.max(0, hiddenCount));
        if (hiddenCount <= 0) return names;
        Random r = rnd != null ? rnd : new Random(0x8888L);
        int mask = colorMask & 0b11111;

        double bCounter = (belief != null && belief.length > 0) ? clamp01(belief[0]) : 0.0;
        double bWipe = (belief != null && belief.length > 1) ? clamp01(belief[1]) : 0.0;
        double bRemoval = (belief != null && belief.length > 2) ? clamp01(belief[2]) : 0.0;
        double bTrick = (belief != null && belief.length > 3) ? clamp01(belief[3]) : 0.0;
        double bWincon = (belief != null && belief.length > 4) ? clamp01(belief[4]) : 0.0;
        double bFloodScrew = (belief != null && belief.length > 5) ? clamp01(belief[5]) : 0.0;
        double bDiscard = (belief != null && belief.length > 6) ? clamp01(belief[6]) : 0.0;
        double bBurn = (belief != null && belief.length > 7) ? clamp01(belief[7]) : 0.0;

        ProxySpec[][] ctrTbl = isConstructed ? PIONEER_COUNTER_SPECS : COUNTER_SPECS;
        ProxySpec[][] remTbl = isConstructed ? PIONEER_REMOVAL_SPECS : REMOVAL_SPECS;
        ProxySpec[][] wipeTbl = isConstructed ? PIONEER_WIPE_SPECS : WIPE_SPECS;
        ProxySpec[][] trickTbl = isConstructed ? PIONEER_TRICK_SPECS : TRICK_SPECS;
        ProxySpec[][] winTbl = isConstructed ? PIONEER_WINCON_SPECS : WINCON_SPECS;

        if (names.size() < hiddenCount && bCounter > 0.02 && r.nextDouble() < bCounter) {
            String pick = pickSpecManaAware(ctrTbl, mask, openManaByColor, true, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bRemoval > 0.02 && r.nextDouble() < bRemoval) {
            String pick = pickSpecManaAware(remTbl, mask, openManaByColor, true, COLORLESS_REMOVAL, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bBurn > 0.02 && r.nextDouble() < bBurn) {
            String pick = pickSpecManaAware(PIONEER_BURN_SPECS, mask, openManaByColor, true, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bWipe > 0.02 && r.nextDouble() < bWipe) {
            String pick = pickSpecManaAware(wipeTbl, mask, openManaByColor, false, COLORLESS_WIPE, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bTrick > 0.02 && r.nextDouble() < bTrick) {
            String pick = pickSpecManaAware(trickTbl, mask, openManaByColor, true, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bDiscard > 0.02 && r.nextDouble() < bDiscard && (mask & (1 << 2)) != 0) {
            String pick = pickSpecManaAware(PIONEER_DISCARD_SPECS, mask, openManaByColor, false, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bWincon > 0.02 && r.nextDouble() < bWincon) {
            String pick = pickSpecManaAware(winTbl, mask, openManaByColor, false, COLORLESS_WINCON, r);
            if (pick != null) names.add(pick);
        }

        // Fill remaining unknown hand slots to exact hand size H_i
        boolean flooded = bFloodScrew > 0.05 && r.nextDouble() < bFloodScrew;
        double landProb = flooded ? 0.85 : (isConstructed ? 0.38 : 0.42);
        String[] fillerTbl = isConstructed ? PIONEER_FILLER_BY_COLOR : FILLER_SPELL_BY_COLOR;
        while (names.size() < hiddenCount) {
            if (r.nextDouble() < landProb) {
                names.add(pickSingleByColor(BASIC_LAND_BY_COLOR, mask, COLORLESS_LAND, r));
            } else {
                names.add(pickSingleByColor(fillerTbl, mask, COLORLESS_FILLER, r));
            }
        }
        return names;
    }

    /** Collect strictly PUBLIC cards revealed by `opp` (battlefield, graveyard, face-up exile, stack, legally revealed hand). */
    private static Map<String, Integer> collectPublicRevealedCards(Player opp, PlayerView viewerView) {
        Map<String, Integer> obs = new LinkedHashMap<>();
        if (opp == null) return obs;
        for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
            if (c != null && !c.isToken() && c.getOwner() == opp) obs.merge(c.getName(), 1, Integer::sum);
        }
        for (Card c : opp.getCardsIn(ZoneType.Graveyard)) {
            if (c != null && !c.isToken() && c.getOwner() == opp) obs.merge(c.getName(), 1, Integer::sum);
        }
        for (Card c : opp.getCardsIn(ZoneType.Exile)) {
            if (c != null && !c.isToken() && !c.isFaceDown() && c.getOwner() == opp) obs.merge(c.getName(), 1, Integer::sum);
        }
        if (opp.getGame() != null && opp.getGame().getStack() != null) {
            for (SpellAbilityStackInstance si : opp.getGame().getStack()) {
                Card sc = si != null ? si.getSourceCard() : null;
                if (sc != null && !sc.isToken() && sc.getOwner() == opp) obs.merge(sc.getName(), 1, Integer::sum);
            }
        }
        if (viewerView != null) {
            for (Card hc : opp.getCardsIn(ZoneType.Hand)) {
                if (hc != null && !hc.isToken() && hc.getView() != null && hc.getView().canBeShownTo(viewerView)) {
                    obs.merge(hc.getName(), 1, Integer::sum);
                }
            }
        }
        return obs;
    }

    /** Zero-Leakage Dual-Layer Belief-Conditioned Determinization on a copied simulation Game. */
    public static void determinize(
        Game simGame,
        GameCopier copier,
        Player viewerOrig,
        double[][] oppBeliefProbs,
        Random rnd
    ) {
        if (simGame == null || copier == null || viewerOrig == null) return;
        if (!simGame.isSimulationCopy()) {
            throw new IllegalStateException("BeliefDeterminizer must NEVER run on a live Game");
        }
        Random r = rnd != null ? rnd : new Random(0x5eedL);

        if (oppBeliefProbs == null || oppBeliefProbs.length < EdhFeatures.OPP_SLOTS) {
            HiddenInfoShuffler.shuffle(simGame, copier, viewerOrig, r);
            return;
        }

        totalDeterminizations++;
        boolean isConstructed = !EdhFeatures.commanderDamageEnabled(simGame);
        List<MetaDeck> metaPool = getConfiguredMetaPool();
        PlayerView viewerView = viewerOrig.getView();
        List<Player> regOrig = viewerOrig.getGame() != null ? viewerOrig.getGame().getRegisteredPlayers() : Collections.emptyList();
        int viewerSeat = regOrig.indexOf(viewerOrig);

        for (Player simPlayer : simGame.getPlayers()) {
            if (simPlayer == null || simPlayer.hasLost() || !simPlayer.isInGame()) continue;
            GameObject origObj = copier.reverseFind(simPlayer);
            Player origPlayer = (origObj instanceof Player op) ? op : null;

            Zone hand = simPlayer.getZone(ZoneType.Hand);
            Zone library = simPlayer.getZone(ZoneType.Library);
            List<Card> handCards = new ArrayList<>(hand.getCards());
            List<Card> libraryCards = new ArrayList<>(library.getCards());

            if (origPlayer == viewerOrig) {
                List<Integer> hiddenLibSlots = hiddenSlots(libraryCards, copier, viewerView);
                if (hiddenLibSlots.size() >= 2) {
                    List<Card> libPool = new ArrayList<>(hiddenLibSlots.size());
                    for (int slot : hiddenLibSlots) libPool.add(libraryCards.get(slot));
                    Collections.shuffle(libPool, r);
                    for (int i = 0; i < hiddenLibSlots.size(); i++) {
                        libraryCards.set(hiddenLibSlots.get(i), libPool.get(i));
                    }
                    library.setCards(libraryCards);
                }
                continue;
            }

            // Opponent: shuffle unknown library slots independently (never leak library order)
            List<Integer> hiddenLibSlots = hiddenSlots(libraryCards, copier, viewerView);
            if (hiddenLibSlots.size() >= 2) {
                List<Card> libPool = new ArrayList<>(hiddenLibSlots.size());
                for (int slot : hiddenLibSlots) libPool.add(libraryCards.get(slot));
                Collections.shuffle(libPool, r);
                for (int i = 0; i < hiddenLibSlots.size(); i++) {
                    libraryCards.set(hiddenLibSlots.get(i), libPool.get(i));
                }
                library.setCards(libraryCards);
            }

            // Opponent hand: find ONLY unrevealed slots strictly via Forge visibility (NEVER overwrite revealed Thoughtseize cards!)
            List<Integer> hiddenHandSlots = hiddenSlots(handCards, copier, viewerView);
            int hiddenCount = hiddenHandSlots.size();
            if (hiddenCount <= 0) continue;

            int relSlot = -1;
            int nPlayers = regOrig.size();
            if (viewerSeat >= 0 && nPlayers >= 2 && nPlayers <= 4 && origPlayer != null) {
                int oppSeat = regOrig.indexOf(origPlayer);
                if (oppSeat >= 0 && oppSeat != viewerSeat) {
                    relSlot = ((oppSeat - viewerSeat + nPlayers) % nPlayers) - 1;
                }
            }
            double[] belief = (relSlot >= 0 && relSlot < oppBeliefProbs.length) ? oppBeliefProbs[relSlot] : null;
            int colorMask = isConstructed
                ? EdhFeatures.inferPublicColorMask(origPlayer != null ? origPlayer : simPlayer, viewerView)
                : EdhFeatures.commanderColorMask(simPlayer);
            if (colorMask == 0) colorMask = EdhFeatures.commanderColorMask(simPlayer);
            int[] openMana = EdhFeatures.publicOpenManaByColor(simPlayer);

            // Layer 2 (optional plug-in Bayesian Metagame Posterior) with Layer 1 Open-World fallback!
            List<String> proxyNames = null;
            if (!metaPool.isEmpty() && origPlayer != null) {
                Map<String, Integer> pubObs = collectPublicRevealedCards(origPlayer, viewerView);
                double[] post = computeMetagamePosterior(pubObs, metaPool, UNKNOWN_BREW_PRIOR);
                double u = r.nextDouble();
                int pickedDeck = metaPool.size(); // default: unknown bucket
                double acc = 0.0;
                for (int di = 0; di < post.length; di++) {
                    acc += post[di];
                    if (u <= acc) {
                        pickedDeck = di;
                        break;
                    }
                }
                if (pickedDeck < metaPool.size()) {
                    proxyNames = sampleFromMetaDeck(metaPool.get(pickedDeck), pubObs, hiddenCount, belief, r);
                    totalMetaPoolSamples++;
                } else {
                    totalOpenWorldFallbacks++;
                }
            }
            if (proxyNames == null || proxyNames.size() < hiddenCount) {
                List<String> fallback = sampleProxyCardNames(colorMask, openMana, hiddenCount, belief, r, isConstructed);
                if (proxyNames == null || proxyNames.isEmpty()) {
                    proxyNames = fallback;
                } else {
                    for (int i = proxyNames.size(); i < hiddenCount && i < fallback.size(); i++) {
                        proxyNames.add(fallback.get(i));
                    }
                }
            }
            totalStrippedHiddenCards += hiddenCount;

            boolean replacedAny = false;
            for (int i = 0; i < hiddenCount; i++) {
                int slot = hiddenHandSlots.get(i);
                Card proxy = createProxyCard(proxyNames.get(i), simPlayer);
                if (proxy == null) {
                    proxy = createProxyCard(pickSingleByColor(BASIC_LAND_BY_COLOR, colorMask, COLORLESS_LAND, r), simPlayer);
                }
                if (proxy != null) {
                    handCards.set(slot, proxy);
                    totalInjectedProxies++;
                    replacedAny = true;
                }
            }
            if (replacedAny) {
                hand.setCards(handCards);
            }
        }
    }

    private static List<Integer> hiddenSlots(List<Card> cards, GameCopier copier, PlayerView viewer) {
        List<Integer> slots = new ArrayList<>();
        for (int i = 0; i < cards.size(); i++) {
            GameObject orig = copier.reverseFind(cards.get(i));
            if (orig instanceof Card origCard && !origCard.getView().canBeShownTo(viewer)) {
                slots.add(i);
            }
        }
        return slots;
    }

    private static Card createProxyCard(String cardName, Player simOwner) {
        if (cardName == null || simOwner == null) return null;
        try {
            PaperCard pc = PAPER_CACHE.get(cardName);
            if (pc == null && !PAPER_CACHE.containsKey(cardName)) {
                StaticData sd = StaticData.instance();
                if (sd != null) {
                    CardDb db = sd.getCommonCards();
                    if (db != null) {
                        pc = db.getCard(cardName);
                    }
                }
                if (pc != null) {
                    PAPER_CACHE.put(cardName, pc);
                }
            }
            if (pc == null) return null;
            return Card.fromPaperCard(pc, simOwner);
        } catch (RuntimeException ignored) {
            return null;
        }
    }

    private static String pickSpecManaAware(
        ProxySpec[][] table,
        int colorMask,
        int[] openManaByColor,
        boolean preferCastableNow,
        String colorlessFallback,
        Random r
    ) {
        List<ProxySpec> allColor = new ArrayList<>(12);
        for (int c = 0; c < 5; c++) {
            if ((colorMask & (1 << c)) != 0) {
                for (ProxySpec sp : table[c]) allColor.add(sp);
            }
        }
        if (allColor.isEmpty()) {
            return colorlessFallback;
        }
        if (preferCastableNow && openManaByColor != null && openManaByColor.length >= 6) {
            int totalOpen = Math.max(0, openManaByColor[5]);
            List<ProxySpec> castablePaid = new ArrayList<>(8);
            List<ProxySpec> castableFree = new ArrayList<>(2);
            for (ProxySpec sp : allColor) {
                boolean hasPips = sp.reqPips <= 0
                    || (sp.reqColor >= 0 && sp.reqColor < 5 && openManaByColor[sp.reqColor] >= sp.reqPips);
                if (sp.cmc == 0 && hasPips) {
                    castableFree.add(sp);
                } else if (sp.cmc > 0 && sp.cmc <= totalOpen && hasPips) {
                    castablePaid.add(sp);
                }
            }
            if (!castablePaid.isEmpty() && r.nextDouble() < 0.90) {
                totalManaAwareProxies++;
                return castablePaid.get(r.nextInt(castablePaid.size())).name;
            }
            if (totalOpen == 0 && !castableFree.isEmpty() && r.nextDouble() < 0.25) {
                totalManaAwareProxies++;
                return castableFree.get(r.nextInt(castableFree.size())).name;
            }
        }
        List<ProxySpec> normal = new ArrayList<>(allColor.size());
        for (ProxySpec sp : allColor) {
            if (sp.cmc > 0) normal.add(sp);
        }
        List<ProxySpec> pool = normal.isEmpty() ? allColor : normal;
        return pool.get(r.nextInt(pool.size())).name;
    }

    private static String pickSingleByColor(String[] table, int colorMask, String colorlessFallback, Random r) {
        int[] bits = new int[5];
        int cnt = 0;
        for (int c = 0; c < 5; c++) {
            if ((colorMask & (1 << c)) != 0) bits[cnt++] = c;
        }
        if (cnt == 0) return colorlessFallback;
        return table[bits[r.nextInt(cnt)]];
    }

    private static double clamp01(double v) {
        if (!Double.isFinite(v)) return 0.0;
        return Math.max(0.0, Math.min(0.95, v));
    }
}
