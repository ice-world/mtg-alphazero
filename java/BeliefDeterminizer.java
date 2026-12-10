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
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/**
 * V8 Zero-Leakage Belief-Conditioned Determinizer for Open-Loop Belief-IS-MCTS.
 *
 * For every rollout simulation copy `simGame`:
 * 1. Shuffles the viewer's own hidden library (preserving viewer's hand and any revealed cards).
 * 2. STRICT ZERO-LEAKAGE STRIP: Removes every unknown card from each opponent's simulated hand
 *    (determined solely via Forge's public visibility check `canBeShownTo(viewer)`), NEVER reading
 *    any hidden card's name, type, cost, or oracle text.
 * 3. Injects canonical proxy cards sampled strictly from:
 *    - Public opponent commander color identity (`EdhFeatures.commanderColorMask(simOpp)`)
 *    - Public opponent hand size `H_i`
 *    - Pure-public neural belief probabilities `oppBeliefProbs[relSlot][0..5]` from `encoder.onnx`
 *      ([0: counter, 1: board_wipe, 2: instant_removal, 3: combat_trick_or_flash, 4: combo_or_wincon, 5: flood_or_screw]).
 */
public final class BeliefDeterminizer {
    private static final Map<String, PaperCard> PAPER_CACHE = new ConcurrentHashMap<>();
    private static final PaperCard MISSING_SENTINEL = null;

    private record ProxySpec(String name, int cmc, int reqColor, int reqPips) {}

    // Color indices match EdhFeatures.WUBRG_CHARS: 0=W, 1=U, 2=B, 3=R, 4=G
    private static final ProxySpec[][] COUNTER_SPECS = {
        {new ProxySpec("Mana Tithe", 1, 0, 1), new ProxySpec("Lapse of Certainty", 3, 0, 1)},                                      // W
        {new ProxySpec("Counterspell", 2, 1, 2), new ProxySpec("Negate", 2, 1, 1), new ProxySpec("Arcane Denial", 2, 1, 1),
         new ProxySpec("Swan Song", 1, 1, 1), new ProxySpec("Pact of Negation", 0, 1, 0)},                                         // U
        {new ProxySpec("Imp's Mischief", 2, 2, 1)},                                                                                // B
        {new ProxySpec("Pyroblast", 1, 3, 1), new ProxySpec("Red Elemental Blast", 1, 3, 1)},                                      // R
        {new ProxySpec("Veil of Summer", 1, 4, 1), new ProxySpec("Autumn's Veil", 1, 4, 1)}                                        // G
    };
    private static final ProxySpec[][] WIPE_SPECS = {
        {new ProxySpec("Wrath of God", 4, 0, 2), new ProxySpec("Day of Judgment", 4, 0, 2)},                                       // W
        {new ProxySpec("Cyclonic Rift", 2, 1, 1), new ProxySpec("Evacuation", 5, 1, 2)},                                           // U
        {new ProxySpec("Damnation", 4, 2, 2), new ProxySpec("Languish", 4, 2, 2)},                                                 // B
        {new ProxySpec("Blasphemous Act", 3, 3, 1), new ProxySpec("Anger of the Gods", 3, 3, 2)},                                  // R
        {new ProxySpec("Bane of Progress", 6, 4, 2), new ProxySpec("Ezuri's Predation", 8, 4, 3)}                                  // G
    };
    private static final ProxySpec[][] REMOVAL_SPECS = {
        {new ProxySpec("Swords to Plowshares", 1, 0, 1), new ProxySpec("Path to Exile", 1, 0, 1)},                                 // W
        {new ProxySpec("Pongify", 1, 1, 1), new ProxySpec("Rapid Hybridization", 1, 1, 1), new ProxySpec("Unsummon", 1, 1, 1)},   // U
        {new ProxySpec("Fatal Push", 1, 2, 1), new ProxySpec("Go for the Throat", 2, 2, 1), new ProxySpec("Doom Blade", 2, 2, 1)}, // B
        {new ProxySpec("Lightning Bolt", 1, 3, 1), new ProxySpec("Abrade", 2, 3, 1), new ProxySpec("Chaos Warp", 3, 3, 1)},       // R
        {new ProxySpec("Nature's Claim", 1, 4, 1), new ProxySpec("Beast Within", 3, 4, 1)}                                         // G
    };
    private static final ProxySpec[][] TRICK_SPECS = {
        {new ProxySpec("Gods Willing", 1, 0, 1), new ProxySpec("Teferi's Protection", 3, 0, 1)},                                   // W
        {new ProxySpec("Unsummon", 1, 1, 1), new ProxySpec("Snapcaster Mage", 2, 1, 1)},                                           // U
        {new ProxySpec("Malakir Rebirth", 1, 2, 1), new ProxySpec("Supernatural Stamina", 1, 2, 1)},                               // B
        {new ProxySpec("Lightning Bolt", 1, 3, 1), new ProxySpec("Temur Battle Rage", 2, 3, 1)},                                   // R
        {new ProxySpec("Giant Growth", 1, 4, 1), new ProxySpec("Fog", 1, 4, 1), new ProxySpec("Heroic Intervention", 2, 4, 1)}     // G
    };
    private static final ProxySpec[][] WINCON_SPECS = {
        {new ProxySpec("Akroma's Will", 4, 0, 1), new ProxySpec("Elesh Norn, Grand Cenobite", 7, 0, 2)},                           // W
        {new ProxySpec("Time Warp", 5, 1, 2), new ProxySpec("Expropriate", 9, 1, 2)},                                              // U
        {new ProxySpec("Torment of Hailfire", 5, 2, 2), new ProxySpec("Exsanguinate", 5, 2, 2)},                                   // B
        {new ProxySpec("Jeska's Will", 3, 3, 1), new ProxySpec("Insurrection", 8, 3, 3)},                                          // R
        {new ProxySpec("Craterhoof Behemoth", 8, 4, 3), new ProxySpec("Tooth and Nail", 7, 4, 2)}                                  // G
    };
    private static final String[] BASIC_LAND_BY_COLOR = {
        "Plains", "Island", "Swamp", "Mountain", "Forest"
    };
    private static final String[] FILLER_SPELL_BY_COLOR = {
        "Serra Angel", "Air Elemental", "Sengir Vampire", "Hill Giant", "Grizzly Bears"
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

    private BeliefDeterminizer() {}

    public static void resetStats() {
        totalDeterminizations = 0;
        totalStrippedHiddenCards = 0;
        totalInjectedProxies = 0;
        totalManaAwareProxies = 0;
    }

    /**
     * Backward-compatible 4-arg pure proxy sampler (without open-mana conditioning).
     */
    public static List<String> sampleProxyCardNames(int colorMask, int hiddenCount, double[] belief, Random rnd) {
        return sampleProxyCardNames(colorMask, null, hiddenCount, belief, rnd);
    }

    /**
     * Pure, deterministic, Forge-independent proxy sampler conditioned strictly on public information:
     * commander `colorMask`, optional public `openManaByColor` (`int[6] = {W,U,B,R,G,total}`), exact hand size `hiddenCount`,
     * and pure-public neural `belief[0..5]`.
     */
    public static List<String> sampleProxyCardNames(
        int colorMask, int[] openManaByColor, int hiddenCount, double[] belief, Random rnd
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

        // Tactical interaction sampling order: instant interaction prioritized by currently castable open mana!
        if (names.size() < hiddenCount && bCounter > 0.02 && r.nextDouble() < bCounter) {
            String pick = pickSpecManaAware(COUNTER_SPECS, mask, openManaByColor, true, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bRemoval > 0.02 && r.nextDouble() < bRemoval) {
            String pick = pickSpecManaAware(REMOVAL_SPECS, mask, openManaByColor, true, COLORLESS_REMOVAL, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bWipe > 0.02 && r.nextDouble() < bWipe) {
            String pick = pickSpecManaAware(WIPE_SPECS, mask, openManaByColor, false, COLORLESS_WIPE, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bTrick > 0.02 && r.nextDouble() < bTrick) {
            String pick = pickSpecManaAware(TRICK_SPECS, mask, openManaByColor, true, null, r);
            if (pick != null) names.add(pick);
        }
        if (names.size() < hiddenCount && bWincon > 0.02 && r.nextDouble() < bWincon) {
            String pick = pickSpecManaAware(WINCON_SPECS, mask, openManaByColor, false, COLORLESS_WINCON, r);
            if (pick != null) names.add(pick);
        }

        // Fill remaining unknown hand slots to exact hand size H_i
        boolean flooded = bFloodScrew > 0.05 && r.nextDouble() < bFloodScrew;
        double landProb = flooded ? 0.85 : 0.42;
        while (names.size() < hiddenCount) {
            if (r.nextDouble() < landProb) {
                names.add(pickSingleByColor(BASIC_LAND_BY_COLOR, mask, COLORLESS_LAND, r));
            } else {
                names.add(pickSingleByColor(FILLER_SPELL_BY_COLOR, mask, COLORLESS_FILLER, r));
            }
        }
        return names;
    }

    /**
     * Zero-Leakage Belief-Conditioned Determinization on a copied simulation Game.
     *
     * @param simGame        copied simulation Game (must be `isSimulationCopy()`)
     * @param copier         GameCopier used to build `simGame`
     * @param viewerOrig     acting AI player in the original game (defines public visibility)
     * @param oppBeliefProbs `[3][beliefDim]` pure-public neural belief probabilities from `encoder.onnx`
     * @param rnd            deterministic per-simulation RNG
     */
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

        // If belief head is unavailable (legacy V4/V5/V7 model), fall back cleanly to HiddenInfoShuffler
        if (oppBeliefProbs == null || oppBeliefProbs.length < EdhFeatures.OPP_SLOTS) {
            HiddenInfoShuffler.shuffle(simGame, copier, viewerOrig, r);
            return;
        }

        totalDeterminizations++;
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
                // Viewer: shuffle ONLY unknown library slots; preserve own hand & known/revealed cards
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

            // Opponent hand: find unknown slots strictly via Forge visibility (NEVER read hidden card attributes!)
            List<Integer> hiddenHandSlots = hiddenSlots(handCards, copier, viewerView);
            int hiddenCount = hiddenHandSlots.size();
            if (hiddenCount <= 0) continue;

            // Map opponent to relative belief slot 0..(nPlayers-2)
            int relSlot = -1;
            int nPlayers = regOrig.size();
            if (viewerSeat >= 0 && nPlayers >= 2 && nPlayers <= 4 && origPlayer != null) {
                int oppSeat = regOrig.indexOf(origPlayer);
                if (oppSeat >= 0 && oppSeat != viewerSeat) {
                    relSlot = ((oppSeat - viewerSeat + nPlayers) % nPlayers) - 1;
                }
            }
            double[] belief = (relSlot >= 0 && relSlot < oppBeliefProbs.length) ? oppBeliefProbs[relSlot] : null;
            int colorMask = EdhFeatures.commanderColorMask(simPlayer);
            int[] openMana = EdhFeatures.publicOpenManaByColor(simPlayer);

            // Sample canonical proxy card names purely from public color identity + public open mana + public belief probs
            List<String> proxyNames = sampleProxyCardNames(colorMask, openMana, hiddenCount, belief, r);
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
        // Fallback: color-identity pool (prefer non-free normal spells unless free is the only choice)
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
