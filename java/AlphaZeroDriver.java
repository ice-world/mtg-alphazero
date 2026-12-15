package forge.ai.anvil;

import com.google.gson.Gson;
import forge.ai.ComputerUtilMana;
import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.card.CardLists;
import forge.game.card.CardPredicates;
import forge.game.combat.Combat;
import forge.game.cost.Cost;
import forge.game.cost.CostDiscard;
import forge.game.cost.CostExile;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostSacrifice;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetChoices;
import forge.game.spellability.TargetRestrictions;
import forge.game.trigger.WrappedAbility;
import forge.game.zone.ZoneType;
import forge.util.collect.FCollectionView;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.function.Predicate;
import java.util.function.Supplier;
import java.util.zip.GZIPOutputStream;
import org.apache.commons.lang3.tuple.ImmutablePair;

/**
 * V4.3 / V5 AlphaZero + Gumbel Cross-Combat MCTS + Unified Autoregressive Pointer + Fast Teacher-Corpus driver.
 * Drives:
 * - Priority: lands, spells, equips, activated/sacrifice abilities, costly mana abilities, counterspells,
 *   multi-target & multi-node spells, discretized X-cost (incl. Convoke) spells, and modal/Spree/Charm spells.
 * - Combat: rich tactical attack/block plans (gang-blocks, split-attacks, planeswalker & Battle Siege attacks).
 * - Unified Autoregressive Sub-Decisions (Groups A+B+C+D): multi-target/redirect/triggers/multi-mode-Spree,
 *   Scry/Surveil/Brainstorm/topdeck ordering + simultaneous triggers, multi-card tutors/discards/sac/destroy,
 *   non-sac Exile/Discard extra costs, Convoke/Improvise, tax prevention, optional triggers, Fact-or-Fiction piles,
 *   and learned Mulligan + London tuck (with Stage-0 V5TacticalTeacher cold-start on Forge-weak surfaces).
 * - Cardsformer post-action 8-dim state-delta auxiliary supervision backfilling (training-only).
 */
public final class AlphaZeroDriver {
    private static final Gson JSON = new Gson();
    private static final String CONFIG = System.getProperty("az.jobs");
    private static final double AVOIDABLE_DELEGATE_PENALTY = Double.parseDouble(
        System.getProperty("az.mcts.avoidableDelegatePenalty", "0.0"));
    private static final double TEACHER_PRIORITY_RATE = Double.parseDouble(
        System.getProperty("az.teacher.priorityRate", "0.35"));
    private static final double TEACHER_COMBAT_RATE = Double.parseDouble(
        System.getProperty("az.teacher.combatRate", "0.80"));
    private static final boolean TEACHER_V5 = Boolean.parseBoolean(
        System.getProperty("az.teacher.v5", "false"));
    private static final boolean TEACHER_V8 = Boolean.parseBoolean(
        System.getProperty("az.teacher.v8", "false"));
    private static final boolean TEACHER_V9 = Boolean.parseBoolean(
        System.getProperty("az.teacher.v9", "false"));
    private static final boolean LEARNED_MULLIGAN = Boolean.parseBoolean(
        System.getProperty("az.mulligan.learned", "true"));
    private static final boolean SUB_SURFACE_GREEDY = Boolean.parseBoolean(
        System.getProperty("az.policy.subSurfaceGreedy", "false"));
    private static List<String> jobs;
    private static int currentJobIndex = -1;
    private static boolean shutdownHookAdded = false;
    private static PrintWriter auditOut;
    private static PrintWriter trajOut;
    private static PrintWriter replayOut;
    private static int replayStepSeq = 0;
    private static final Map<String, Map<String, Object>> replayCardDb = new LinkedHashMap<>();
    private static double[] lastReplayPriorPi;
    private static double[] lastReplayMctsPi;
    private static double lastReplayMctsQ;
    private static double lastReplayNnV;
    private static boolean lastReplaySearched;
    private static Random rng;
    private static String[] pod;
    private static final Map<String, AlphaZeroNet> netCache = new HashMap<>();
    private static final AlphaZeroNet[] seatNets = new AlphaZeroNet[4];
    private static final boolean[] seatControlled = new boolean[4];
    private static final boolean[] seatUseMcts = new boolean[4];
    private static final boolean[] seatRecordTraj = new boolean[4];
    private static final boolean[] seatGreedy = new boolean[4];
    private static final boolean[] seatTeacher = new boolean[4];
    private static final Player[] lastPlayerRef = new Player[4];
    @SuppressWarnings("unchecked")
    private static final Map<String, Object>[] pendingTrajRow = new Map[4];
    private static final double[][] pendingDeltaSnap = new double[4][];
    private static int activeSeat;
    private static int subject, decisions, accepted, rejected, delegated, passed, played, playFailed;
    private static int subChoices, subChoiceAccepted, subChoiceDelegated;
    private static int combatWindows, nativeCombat, attackAssignments, blockAssignments, combatDropped, combatForced, combatFallback;
    private static long seed;
    private static String gameId;
    private static final Map<Integer, List<List<String>>> hands = new TreeMap<>();
    private static final Map<Integer, List<String>> keptHands = new TreeMap<>();
    // Game-identity-keyed directed sacrifice & extra-cost play tracking (separates live game vs sim copies cleanly)
    private static final Map<Game, Integer> pendingSacCardId = Collections.synchronizedMap(new IdentityHashMap<>());
    private static final Map<Game, SpellAbility> pendingExtraCostSa = Collections.synchronizedMap(new IdentityHashMap<>());

    // Strictly player-visible Known-Top-of-Library tracker (records ONLY cards explicitly placed on top by Scry/Surveil/Brainstorm;
    // NEVER inspects unknown library cards or library order!).
    private static final class KnownTopState {
        int expectedLibSize;
        int turnSet;
        final List<Integer> topCardIds = new ArrayList<>();
    }
    private static final Map<Game, Map<Integer, KnownTopState>> knownTopByGame =
        Collections.synchronizedMap(new IdentityHashMap<>());

    public static final class Move {
        public final SpellAbility sa;
        public final GameObject target; // Player, Card (battlefield/gy/exile), or stack SpellAbility
        public final Card sacCard;      // Optional directed single-permanent sacrifice cost card
        public final int xValue;        // > 0 for discretized X-cost mana spells/abilities
        public final boolean isMultiTarget; // True when spell requires multi-target or multi-node autoregressive targeting
        public final boolean isMultiMode;   // True when spell is modal (Charm/Spree)
        public List<GameObject> multiTargets; // Optional pre-selected targets (used by M3 MA Gumbel beam arms)
        public final double[] f = new double[EdhFeatures.V9_ACTION_DIM];
        public double offset;
        public int targetSeat = -1;
        public int targetEntity = -1;
        public int groupId;

        public Move(SpellAbility ability, GameObject tgt, Card sac, int grpId) {
            this(ability, tgt, sac, 0, grpId, false, false, null);
        }

        public Move(SpellAbility ability, GameObject tgt, Card sac, int xVal, int grpId) {
            this(ability, tgt, sac, xVal, grpId, false, false, null);
        }

        public Move(
            SpellAbility ability, GameObject tgt, Card sac, int xVal, int grpId,
            boolean multiTarget, boolean multiMode, List<GameObject> preTargets
        ) {
            this.sa = ability;
            this.target = tgt;
            this.sacCard = sac;
            this.xValue = xVal;
            this.groupId = grpId;
            this.isMultiTarget = multiTarget;
            this.isMultiMode = multiMode;
            this.multiTargets = preTargets;
        }
    }

    public static boolean configured() {
        return CONFIG != null && !CONFIG.isBlank();
    }

    public static boolean isReplayEnabled(Player p) {
        return replayOut != null && p != null && p.getGame() != null && !p.getGame().isSimulationCopy();
    }

    public static int seatOf(Player p) {
        return p.getGame().getRegisteredPlayers().indexOf(p);
    }

    public static void setActiveSeat(Player p) {
        if (p == null || p.getGame() == null) return;
        int s = seatOf(p);
        if (s >= 0 && s < 4) {
            activeSeat = s;
            if (!p.getGame().isSimulationCopy()) {
                lastPlayerRef[s] = p;
            }
        }
    }

    public static AlphaZeroNet currentNet() {
        return (activeSeat >= 0 && activeSeat < 4) ? seatNets[activeSeat] : null;
    }

    public static AlphaZeroNet netFor(Player p) {
        int s = seatOf(p);
        if (s >= 0 && s < 4 && seatNets[s] != null) return seatNets[s];
        return currentNet();
    }

    public static boolean isV9Seat(int s) {
        if (s < 0 || s >= 4) return false;
        if (seatNets[s] != null && seatNets[s].isV9()) return true;
        return seatTeacher[s] && TEACHER_V9;
    }

    public static boolean isV9Mode(Player p) {
        if (p == null || p.getGame() == null) return false;
        AlphaZeroNet n = netFor(p);
        if (n != null && n.isV9()) return true;
        return isTeacherSeat(p) && TEACHER_V9;
    }

    public static boolean isV8Seat(int s) {
        if (s < 0 || s >= 4) return false;
        if (isV9Seat(s)) return true;
        if (seatNets[s] != null && seatNets[s].isV8()) return true;
        return seatTeacher[s] && TEACHER_V8;
    }

    public static boolean isV8Mode(Player p) {
        if (p == null || p.getGame() == null) return false;
        if (isV9Mode(p)) return true;
        AlphaZeroNet n = netFor(p);
        if (n != null && n.isV8()) return true;
        return isTeacherSeat(p) && TEACHER_V8;
    }

    public static boolean isV5Seat(int s) {
        if (s < 0 || s >= 4) return false;
        if (isV9Seat(s)) return true;
        if (seatNets[s] != null && seatNets[s].isV5()) return true;
        return seatTeacher[s] && (TEACHER_V5 || TEACHER_V8 || TEACHER_V9);
    }

    public static boolean isV5Mode(Player p) {
        if (p == null || p.getGame() == null) return false;
        if (isV9Mode(p)) return true;
        AlphaZeroNet n = netFor(p);
        if (n != null && n.isV5()) return true;
        return isTeacherSeat(p) && (TEACHER_V5 || TEACHER_V8 || TEACHER_V9);
    }

    public static EdhFeatures.Observation encodeForSeat(Player p, double surfaceCode) {
        return encodeForSeat(p, surfaceCode, null);
    }

    public static EdhFeatures.Observation encodeForSeat(Player p, double surfaceCode, EdhFeatures.V5ArContext arCtx) {
        if (isV9Mode(p)) {
            EdhFeatures.V5ArContext ctx = buildV5ArContext(p, arCtx);
            return EdhFeatures.encodeObservationV9(p, surfaceCode, ctx);
        }
        if (isV5Mode(p)) {
            EdhFeatures.V5ArContext ctx = buildV5ArContext(p, arCtx);
            int oppDim = isV8Mode(p) ? EdhFeatures.V8_OPP_DIM : EdhFeatures.V5_OPP_DIM;
            return EdhFeatures.encodeObservationV5(p, surfaceCode, ctx, oppDim);
        }
        return EdhFeatures.encodeObservation(p, surfaceCode);
    }

    /** V6: Populate live 4-seat NN win probabilities on `obs` so threat-leader features use the Value Head instead of static power. */
    public static void populateThreatProbs(Player p, EdhFeatures.Observation obs) {
        if (p == null || obs == null || p.getGame() == null || p.getGame().isSimulationCopy()) return;
        AlphaZeroNet net = netFor(p);
        if (net == null || !net.isV3()) return;
        try {
            double[] probs = net.seatWinProbsFromEncoded(net.encodeObservation(obs));
            if (probs != null && probs.length == 4) {
                obs.nnSeatWinProbs = probs;
            }
        } catch (RuntimeException ignored) {
            // Best-effort live threat estimation; fallback to static power/life if unavailable
        }
    }

    private static EdhFeatures.V5ArContext buildV5ArContext(Player p, EdhFeatures.V5ArContext base) {
        List<Card> knownTop = getKnownTopCards(p);
        if (base == null) {
            return new EdhFeatures.V5ArContext(0, 0, 0, 0.0, Collections.emptySet(), knownTop);
        }
        return new EdhFeatures.V5ArContext(
            base.arStep, base.maxSteps, base.remainingSlots, base.budgetRemaining, base.selectedCardIds,
            base.knownTopCards.isEmpty() ? knownTop : base.knownTopCards
        );
    }

    /** Record cards explicitly placed on top of `p`'s library (index 0 = very top). Strictly player-visible! */
    public static void recordKnownTopCards(Player p, List<Card> toTop, int cardsRemovedFromLib) {
        if (p == null || p.getGame() == null) return;
        Game g = p.getGame();
        int seat = seatOf(p);
        Map<Integer, KnownTopState> map = knownTopByGame.computeIfAbsent(g, k -> new HashMap<>());
        if (toTop == null || toTop.isEmpty()) {
            map.remove(seat);
            return;
        }
        KnownTopState st = new KnownTopState();
        st.expectedLibSize = Math.max(0, p.getCardsIn(ZoneType.Library).size() - Math.max(0, cardsRemovedFromLib));
        st.turnSet = g.getPhaseHandler().getTurn();
        for (int i = 0; i < Math.min(4, toTop.size()); i++) {
            Card c = toTop.get(i);
            if (c != null) st.topCardIds.add(c.getId());
        }
        map.put(seat, st);
    }

    /** Retrieve still-valid known top cards for `p` WITHOUT ever inspecting unknown library cards or order. */
    public static List<Card> getKnownTopCards(Player p) {
        if (p == null || p.getGame() == null) return Collections.emptyList();
        Game g = p.getGame();
        Map<Integer, KnownTopState> map = knownTopByGame.get(g);
        if (map == null) return Collections.emptyList();
        int seat = seatOf(p);
        KnownTopState st = map.get(seat);
        if (st == null || st.topCardIds.isEmpty()) return Collections.emptyList();
        int curTurn = g.getPhaseHandler().getTurn();
        int curLibSize = p.getCardsIn(ZoneType.Library).size();
        // Invalidate if library grew unexpectedly, shrank past tracked depth, or went stale across turns
        if (curTurn > st.turnSet + 2 || curLibSize > st.expectedLibSize + 1) {
            map.remove(seat);
            return Collections.emptyList();
        }
        int drawn = st.expectedLibSize - curLibSize;
        if (drawn > 0) {
            if (drawn >= st.topCardIds.size()) {
                map.remove(seat);
                return Collections.emptyList();
            }
            st.topCardIds.subList(0, drawn).clear();
            st.expectedLibSize = curLibSize;
        }
        List<Card> out = new ArrayList<>(st.topCardIds.size());
        for (int cid : st.topCardIds) {
            Card c = g.findById(cid);
            if (c != null && c.isInZone(ZoneType.Library) && c.getOwner() == p) {
                out.add(c);
            }
        }
        if (out.isEmpty()) map.remove(seat);
        return out;
    }

    public static Random currentRng() {
        return rng;
    }

    public static boolean isGreedyMode() {
        return activeSeat >= 0 && activeSeat < 4 && seatGreedy[activeSeat];
    }

    public static boolean isGreedySeat(int s) {
        return s >= 0 && s < 4 && seatGreedy[s];
    }

    public static boolean usesMcts(Player p) {
        int s = seatOf(p);
        return s >= 0 && s < 4 && seatUseMcts[s];
    }

    public static boolean isTeacherSeat(Player p) {
        if (p == null || p.getGame() == null || p.getGame().isSimulationCopy()) return false;
        int s = seatOf(p);
        return s >= 0 && s < 4 && seatTeacher[s];
    }

    public static boolean shouldRecordTeacherCombat() {
        return rng != null && rng.nextDouble() < TEACHER_COMBAT_RATE;
    }

    public static synchronized void closeStreams() {
        flushAllPendingTrajRows();
        if (auditOut != null) {
            auditOut.flush();
            auditOut.close();
            auditOut = null;
        }
        if (trajOut != null) {
            trajOut.flush();
            trajOut.close();
            trajOut = null;
        }
        if (replayOut != null) {
            replayOut.flush();
            replayOut.close();
            replayOut = null;
        }
    }

    /**
     * Self-play De-Delegation exploration shaping: nudges index 0 (Delegate) down only when
     * avoidable_delegate (f[39] > 0.5) is active AND the seat is NOT in greedy/eval mode.
     */
    public static double[] applyExplorationPenalty(int actorSeat, List<double[]> fs, double[] logits) {
        if (AVOIDABLE_DELEGATE_PENALTY <= 0.0 || isGreedySeat(actorSeat) || fs == null || fs.isEmpty() || logits.length == 0) {
            return logits;
        }
        double[] f0 = fs.get(0);
        if (f0 == null || f0.length <= 39 || f0[39] <= 0.5) {
            return logits;
        }
        double[] shaped = Arrays.copyOf(logits, logits.length);
        shaped[0] -= AVOIDABLE_DELEGATE_PENALTY;
        return shaped;
    }

    private static AlphaZeroNet loadNetCached(String path) throws IOException {
        AlphaZeroNet cached = netCache.get(path);
        if (cached != null) return cached;
        AlphaZeroNet loaded = AlphaZeroNet.load(path);
        netCache.put(path, loaded);
        return loaded;
    }

    public static void setPendingSacrifice(Game game, Card sacCard) {
        if (game == null) return;
        if (sacCard == null) {
            pendingSacCardId.remove(game);
        } else {
            pendingSacCardId.put(game, sacCard.getId());
        }
    }

    public static void clearPendingSacrifice(Game game) {
        if (game != null) {
            pendingSacCardId.remove(game);
            pendingExtraCostSa.remove(game);
        }
    }

    public static void setPendingExtraCostPlay(Game game, SpellAbility sa) {
        if (game == null) return;
        if (sa == null) pendingExtraCostSa.remove(game);
        else pendingExtraCostSa.put(game, sa);
    }

    /** Called by hooked AiCostDecision.visit(CostSacrifice) to honor model-directed sacrifice selection. */
    public static Card consumeDirectedSacrifice(Player player, SpellAbility ability, CostSacrifice cost) {
        if (player == null || ability == null || cost == null) return null;
        Game game = player.getGame();
        Integer cid = pendingSacCardId.remove(game);
        if (cid == null) return null;
        if (cost.payCostFromSource() || "OriginalHost".equals(cost.getType()) || "All".equalsIgnoreCase(cost.getAmount())) {
            return null;
        }
        if (cost.getAbilityAmount(ability) != 1) return null;
        Card c = game.findById(cid);
        if (c == null || c.getController() != player || !c.isInZone(ZoneType.Battlefield)) return null;
        if (!c.canBeSacrificedBy(ability, false)) return null;
        CardCollectionView valid = CardLists.getValidCards(
            player.getCardsIn(ZoneType.Battlefield), cost.getType().split(";"), player, ability.getHostCard(), ability);
        return valid.contains(c) ? c : null;
    }

    public static long begin(int index) {
        try {
            currentJobIndex = index;
            if (jobs == null) {
                jobs = Files.readAllLines(Path.of(CONFIG));
                auditOut = new PrintWriter(Files.newBufferedWriter(Path.of(System.getProperty("az.audit"))));
                String trajPath = System.getProperty("az.trajectories");
                if (trajPath != null && !trajPath.isBlank()) {
                    if (trajPath.endsWith(".gz")) {
                        trajOut = new PrintWriter(new OutputStreamWriter(
                            new GZIPOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(trajPath))), 8192, true),
                            StandardCharsets.UTF_8));
                    } else {
                        trajOut = new PrintWriter(Files.newBufferedWriter(Path.of(trajPath)));
                    }
                }
                String replayPath = System.getProperty("az.replayLog");
                if (replayPath != null && !replayPath.isBlank()) {
                    replayOut = new PrintWriter(Files.newBufferedWriter(Path.of(replayPath), StandardCharsets.UTF_8));
                }
                if (!shutdownHookAdded) {
                    shutdownHookAdded = true;
                    Runtime.getRuntime().addShutdownHook(new Thread(AlphaZeroDriver::closeStreams));
                }
            }
            Arrays.fill(seatNets, null);
            Arrays.fill(seatControlled, false);
            Arrays.fill(seatUseMcts, false);
            Arrays.fill(seatRecordTraj, false);
            Arrays.fill(seatGreedy, false);
            Arrays.fill(seatTeacher, false);
            Arrays.fill(lastPlayerRef, null);
            Arrays.fill(pendingTrajRow, null);
            Arrays.fill(pendingDeltaSnap, null);

            String[] fields = jobs.get(index).split("\t");
            gameId = fields[0];
            seed = Long.parseLong(fields[1]);
            subject = Integer.parseInt(fields[2]);
            String mode = fields[3];
            pod = Arrays.stream(fields[5].split(",")).map(s -> s + ".dck").toArray(String[]::new);

            if ("teacher".equals(mode)) {
                for (int s = 0; s < 4; s++) {
                    seatControlled[s] = true;
                    seatRecordTraj[s] = true;
                    seatTeacher[s] = true;
                    seatUseMcts[s] = false;
                    seatGreedy[s] = false;
                }
            } else if ("league".equals(mode) && fields.length >= 7) {
                String[] specs = fields[6].split(";");
                for (int s = 0; s < Math.min(4, specs.length); s++) {
                    String spec = specs[s].trim();
                    if (spec.isEmpty() || "forge".equals(spec)) continue;
                    int bar = spec.indexOf('|');
                    String smode = bar >= 0 ? spec.substring(0, bar) : spec;
                    String spath = bar >= 0 ? spec.substring(bar + 1) : fields[4];
                    seatNets[s] = loadNetCached(spath);
                    seatControlled[s] = true;
                    seatUseMcts[s] = smode.startsWith("mcts");
                    seatRecordTraj[s] = "mcts".equals(smode) || "policy_rec".equals(smode) || "policy_greedy_rec".equals(smode);
                    seatGreedy[s] = smode.endsWith("_greedy") || smode.contains("_greedy_") || "eval".equals(smode) || "greedy".equals(smode);
                }
            } else if (!"forge".equals(mode) && subject >= 0 && subject < 4) {
                seatNets[subject] = loadNetCached(fields[4]);
                seatControlled[subject] = true;
                seatUseMcts[subject] = !"policy".equals(mode) && !"policy_greedy".equals(mode);
                seatRecordTraj[subject] = true;
                seatGreedy[subject] = "greedy".equals(mode) || "eval".equals(mode) || "policy_greedy".equals(mode);
            }
            activeSeat = (subject >= 0 && subject < 4) ? subject : 0;

            rng = new Random(seed ^ 0x20261203cafebabeL);
            decisions = accepted = rejected = delegated = passed = played = playFailed = 0;
            subChoices = subChoiceAccepted = subChoiceDelegated = 0;
            combatWindows = nativeCombat = attackAssignments = blockAssignments = combatDropped = combatForced = combatFallback = 0;
            replayStepSeq = 0;
            replayCardDb.clear();
            lastReplayPriorPi = null;
            lastReplayMctsPi = null;
            lastReplaySearched = false;
            hands.clear();
            keptHands.clear();
            pendingSacCardId.clear();
            pendingExtraCostSa.clear();
            knownTopByGame.clear();
            EdhFeatures.resetPublicHistory();
            AlphaZeroMcts.beginGame(gameId, seed, subject);
            if (replayOut != null) {
                Map<String, Object> hdr = new LinkedHashMap<>();
                hdr.put("type", "game_start");
                hdr.put("game_id", gameId);
                hdr.put("seed", seed);
                hdr.put("subject_seat", subject);
                hdr.put("mode", mode);
                hdr.put("pod", Arrays.stream(fields[5].split(",")).toList());
                replayOut.println(JSON.toJson(hdr));
                replayOut.flush();
            }
            return seed;
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    public static String[] decks() {
        return pod;
    }

    private static int seat(Player p) {
        return seatOf(p);
    }

    public static boolean acts(Player p) {
        if (p == null || p.getGame() == null) return false;
        int s = seatOf(p);
        return configured() && !p.getGame().isSimulationCopy() && s >= 0 && s < 4 && seatControlled[s];
    }

    public static boolean combatEnabled(Player p) {
        return acts(p);
    }

    public static void recordCombatResult(boolean attack, CombatRealizer.Result r) {
        combatWindows++;
        if (r == null) {
            nativeCombat++;
            return;
        }
        if (attack) attackAssignments += r.applied;
        else blockAssignments += r.applied;
        combatDropped += r.dropped;
        combatForced += r.forced;
        if (r.fallback) combatFallback++;
    }

    public static void opening(Player p) {
        if (!configured() || p.getGame().isSimulationCopy()) return;
        List<String> cards = new ArrayList<>();
        for (Card c : p.getCardsIn(ZoneType.Hand)) cards.add(c.getName());
        Collections.sort(cards);
        hands.computeIfAbsent(seat(p), k -> new ArrayList<>()).add(cards);
    }

    public static void kept(Game game) {
        if (!configured() || game.isSimulationCopy() || !keptHands.isEmpty()) return;
        for (Player p : game.getRegisteredPlayers()) {
            List<String> cards = new ArrayList<>();
            for (Card c : p.getCardsIn(ZoneType.Hand)) cards.add(c.getName());
            Collections.sort(cards);
            keptHands.put(seat(p), cards);
        }
    }

    public static void played(Player p, SpellAbility sa, boolean ok) {
        if (p != null) clearPendingSacrifice(p.getGame());
        if (acts(p)) {
            if (ok) played++;
            else playFailed++;
        }
    }

    public static void finish() {
        if (!configured()) return;
        flushAllPendingTrajRows();
        pendingSacCardId.clear();
        pendingExtraCostSa.clear();
        knownTopByGame.clear();
        Arrays.fill(lastPlayerRef, null);
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("id", gameId);
        rec.put("seed", seed);
        rec.put("hands", hands);
        rec.put("keptHands", keptHands);
        rec.put("decisions", decisions);
        rec.put("accepted", accepted);
        rec.put("rejected", rejected);
        rec.put("delegate", delegated);
        rec.put("pass", passed);
        rec.put("played", played);
        rec.put("playFailed", playFailed);
        rec.put("subChoices", subChoices);
        rec.put("subChoiceAccepted", subChoiceAccepted);
        rec.put("subChoiceDelegated", subChoiceDelegated);
        rec.put("combatWindows", combatWindows);
        rec.put("nativeCombat", nativeCombat);
        rec.put("attackAssignments", attackAssignments);
        rec.put("blockAssignments", blockAssignments);
        rec.put("combatDropped", combatDropped);
        rec.put("combatForced", combatForced);
        rec.put("combatFallback", combatFallback);
        rec.put("mcts", AlphaZeroMcts.totals());
        if (auditOut != null) {
            auditOut.println(JSON.toJson(rec));
            auditOut.flush();
        }
        if (replayOut != null) {
            Map<String, Object> end = new LinkedHashMap<>();
            end.put("type", "game_end");
            end.put("game_id", gameId);
            end.put("seed", seed);
            end.put("subject_seat", subject);
            end.put("kept_hand", keptHands.getOrDefault(subject, List.of()));
            end.put("decisions", decisions);
            end.put("accepted", accepted);
            end.put("delegated", delegated);
            end.put("passed", passed);
            end.put("subChoices", subChoices);
            end.put("mcts", AlphaZeroMcts.totals());
            end.put("card_db", replayCardDb);
            replayOut.println(JSON.toJson(end));
            replayOut.flush();
            replayCardDb.clear();
        }
        if (trajOut != null) trajOut.flush();
        if (jobs != null && currentJobIndex >= jobs.size() - 1) {
            closeStreams();
        }
    }

    private static List<Card> sacrificeCandidates(Player p, SpellAbility sa) {
        if (sa.getPayCosts() == null) return Collections.singletonList(null);
        CostSacrifice sac = sa.getPayCosts().getCostPartByType(CostSacrifice.class);
        if (sac == null || sac.payCostFromSource() || "OriginalHost".equals(sac.getType())) {
            return Collections.singletonList(null);
        }
        if ("All".equalsIgnoreCase(sac.getAmount()) || sac.getAbilityAmount(sa) != 1) {
            return List.of(); // Multi-sac / sac-all delegates to Forge safely
        }
        CardCollectionView valid = CardLists.getValidCards(
            p.getCardsIn(ZoneType.Battlefield), sac.getType().split(";"), p, sa.getHostCard(), sa);
        valid = CardLists.filter(valid, CardPredicates.canBeSacrificedBy(sa, false));
        if (valid.isEmpty()) return List.of();

        Combat combat = p.getGame().getPhaseHandler().getCombat();
        Map<String, Card> unique = new LinkedHashMap<>();
        for (Card c : valid) {
            boolean blocking = combat != null && combat.isBlocking(c);
            String sig = c.getName() + "|" + c.isToken() + "|" + c.getNetPower() + "|" + c.getNetToughness()
                + "|" + c.isTapped() + "|" + blocking;
            unique.putIfAbsent(sig, c);
            if (unique.size() >= 6) break;
        }
        return new ArrayList<>(unique.values());
    }

    public static int estimateAvailableMana(Player p) {
        return EdhFeatures.trueAvailableMana(p);
    }

    /** Discretize playable mana-only X values into up to 3 choices: {1, maxX/2, maxX}; empty if non-mana X or unpayable. */
    private static List<Integer> xCandidates(Player p, SpellAbility sa) {
        if (sa.getPayCosts() == null || !sa.getPayCosts().hasXInAnyCostPart()) {
            return Collections.singletonList(0);
        }
        for (CostPart cp : sa.getPayCosts().getCostParts()) {
            if (!(cp instanceof CostPartMana) && cp.getAmount() != null && cp.getAmount().contains("X")) {
                return List.of(); // Non-mana X (e.g. Sacrifice X) delegates safely
            }
        }
        ManaCost mc = sa.getPayCosts().getTotalMana();
        if (mc == null || mc.countX() <= 0) return List.of();
        int xCount = mc.countX();
        int baseCmc = mc.getCMC();
        int avail = estimateAvailableMana(p);
        Card host = sa.getHostCard();
        if (host != null && host.hasKeyword(Keyword.CONVOKE)) {
            int convokeHelp = 0;
            for (Card c : p.getCreaturesInPlay()) {
                if (!c.isTapped() && c.getManaAbilities().isEmpty()) convokeHelp++;
            }
            avail += convokeHelp;
        }
        int maxX = (avail - baseCmc) / xCount;
        if (maxX < 1) return List.of();
        LinkedHashSet<Integer> xs = new LinkedHashSet<>();
        xs.add(1);
        if (maxX >= 4) xs.add(maxX / 2);
        xs.add(maxX);
        return new ArrayList<>(xs);
    }

    /** Gather legal target candidates for one targeting node `node` (used by both priority & autoregressive targeting). */
    public static List<GameObject> legalTargetCandidatesForNode(Player p, SpellAbility rootSa, SpellAbility node, Set<GameObject> alreadyPicked) {
        List<GameObject> targets = new ArrayList<>();
        if (node == null || !node.usesTargeting()) return targets;
        TargetRestrictions tr = node.getTargetRestrictions();
        if (tr == null) return targets;
        if (tr.getZone().contains(ZoneType.Stack)) {
            boolean isPureCounter = rootSa != null && rootSa.getApi() != null && "Counter".equals(rootSa.getApi().name());
            for (SpellAbilityStackInstance si : p.getGame().getStack()) {
                SpellAbility stackSa = si.getSpellAbility();
                if (stackSa == null || (alreadyPicked != null && alreadyPicked.contains(stackSa))) continue;
                if (isPureCounter && stackSa.getActivatingPlayer() == p) continue;
                if (node.canTargetSpellAbility(stackSa)) {
                    targets.add(stackSa);
                }
            }
        }
        List<Card> gyOrExileTargets = new ArrayList<>();
        for (GameEntity e : tr.getAllCandidates(node)) {
            if (alreadyPicked != null && alreadyPicked.contains(e)) continue;
            if (e instanceof Card c) {
                if (c.isInZone(ZoneType.Battlefield)) {
                    if (rootSa != null && rootSa.isEquip() && c.isEquippedBy(rootSa.getHostCard())) continue;
                    if (node.canTarget(c)) targets.add(c);
                } else if (c.isInZone(ZoneType.Graveyard) || c.isInZone(ZoneType.Exile)) {
                    if (node.canTarget(c)) gyOrExileTargets.add(c);
                }
            } else if (e instanceof Player) {
                if (node.canTarget(e)) targets.add(e);
            }
        }
        if (!gyOrExileTargets.isEmpty()) {
            gyOrExileTargets.sort((a, b) -> {
                int saScore = (a.isCreature() ? 100 : 0) + a.getCMC() * 6 + Math.max(0, a.getNetPower()) * 3;
                int sbScore = (b.isCreature() ? 100 : 0) + b.getCMC() * 6 + Math.max(0, b.getNetPower()) * 3;
                int cmp = Integer.compare(sbScore, saScore);
                return cmp != 0 ? cmp : Integer.compare(a.getId(), b.getId());
            });
            int lim = Math.min(8, gyOrExileTargets.size());
            for (int i = 0; i < lim; i++) targets.add(gyOrExileTargets.get(i));
        }
        return targets;
    }

    public static List<Move> options(Player p, SpellAbility sa, int groupId) {
        List<Move> moves = new ArrayList<>();
        boolean v5 = isV5Mode(p);
        boolean supportedKind = sa.isLandAbility() || sa.isSpell() || sa.isEquip()
            || (sa.isAbility() && !sa.isTrigger() && (!sa.isManaAbility() || (v5 && EdhFeatures.isCostlyManaAbility(sa))));
        if (!supportedKind) return moves;

        List<Integer> xChoices = xCandidates(p, sa);
        if (xChoices.isEmpty()) return moves;

        List<Card> sacChoices = sacrificeCandidates(p, sa);
        if (sacChoices.isEmpty()) return moves;

        boolean isCharm = false;
        boolean needsMultiTarget = false;
        int targetNodeCount = 0;
        SpellAbility singleNode = null;
        for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
            if (part.getApi() != null && "Charm".equals(part.getApi().name())) {
                isCharm = true;
                break;
            }
            if (!part.usesTargeting()) continue;
            TargetRestrictions tr = part.getTargetRestrictions();
            int minT = tr.getMinTargets(part.getHostCard(), part);
            int maxT = tr.getMaxTargets(part.getHostCard(), part);
            targetNodeCount++;
            if (targetNodeCount > 1 || minT > 1 || maxT != 1) {
                needsMultiTarget = true;
            }
            if (singleNode == null) singleNode = part;
        }

        // Modal / Charm / Spree spells: CastPlanRealizer realizes mode-less, then chooseModesForAbility picks mode(s)!
        if (isCharm) {
            if (v5) {
                for (int xv : xChoices) {
                    for (Card sac : sacChoices) {
                        moves.add(new Move(sa, null, sac, xv, groupId, false, true, null));
                        if (moves.size() >= 8) break;
                    }
                    if (moves.size() >= 8) break;
                }
            } else if (xChoices.size() == 1 && xChoices.get(0) == 0) {
                for (Card sac : sacChoices) {
                    moves.add(new Move(sa, null, sac, 0, groupId, false, true, null));
                    if (moves.size() >= 6) break;
                }
            }
            return moves;
        }

        // Multi-target / multi-node spells (V5 autoregressive targeting; V4 skips safely)
        if (needsMultiTarget) {
            if (!v5) return moves;
            for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
                if (!part.usesTargeting()) continue;
                TargetRestrictions tr = part.getTargetRestrictions();
                int minT = tr.getMinTargets(part.getHostCard(), part);
                List<GameObject> cands = legalTargetCandidatesForNode(p, sa, part, null);
                if (cands.size() < minT) return moves;
            }
            for (int xv : xChoices) {
                for (Card sac : sacChoices) {
                    moves.add(new Move(sa, null, sac, xv, groupId, true, false, null));
                    if (moves.size() >= 8) break;
                }
                if (moves.size() >= 8) break;
            }
            return moves;
        }

        List<GameObject> targets = new ArrayList<>();
        if (singleNode == null) {
            targets.add(null);
        } else {
            TargetRestrictions tr = singleNode.getTargetRestrictions();
            if (tr.getMinTargets(singleNode.getHostCard(), singleNode) == 0) {
                targets.add(null); // Legal 0-target option for "up to one target" spells/planeswalker abilities
            }
            targets.addAll(legalTargetCandidatesForNode(p, sa, singleNode, null));
            if (targets.isEmpty()) return moves;
        }

        for (int xv : xChoices) {
            for (Card sac : sacChoices) {
                for (GameObject tgt : targets) {
                    if (sac != null && tgt == sac) continue;
                    moves.add(new Move(sa, tgt, sac, xv, groupId, false, false, null));
                    if (moves.size() >= 24) break;
                }
                if (moves.size() >= 24) break;
            }
            if (moves.size() >= 24) break;
        }
        if (moves.isEmpty()) return moves;

        AlphaZeroNet curNet = netFor(p);
        boolean useLegacyOffset = (curNet != null && !curNet.isV3()) && moves.size() > 1;
        if (useLegacyOffset) {
            double off = -Math.log(moves.size());
            for (Move m : moves) m.offset = off;
        }
        return moves;
    }

    private static String priorityMoveDedupKey(Move m) {
        if (m == null || m.sa == null || m.sa.getHostCard() == null) return "";
        SpellAbility sa = m.sa;
        int hostId = sa.getHostCard().getId();
        String stateName = sa.getCardStateName() != null ? sa.getCardStateName().name() : "";
        String api = sa.getApi() != null ? sa.getApi().name() : "";
        String costStr = sa.getPayCosts() != null ? sa.getPayCosts().toSimpleString() : "";
        String tgtKey = "N";
        if (m.target instanceof Card tc) {
            tgtKey = "C" + tc.getId();
        } else if (m.target instanceof Player tp) {
            tgtKey = "P" + tp.getId();
        } else if (m.target instanceof SpellAbility tsa) {
            tgtKey = "S" + (tsa.getHostCard() != null ? tsa.getHostCard().getId() : System.identityHashCode(tsa));
        }
        int sacId = m.sacCard != null ? m.sacCard.getId() : -1;
        StringBuilder sb = new StringBuilder(64);
        sb.append(hostId).append('|').append(stateName).append('|')
          .append(sa.isLandAbility() ? 'L' : (sa.isSpell() ? 'S' : 'A')).append('|')
          .append(api).append('|').append(costStr).append('|')
          .append(tgtKey).append('|').append(sacId).append('|')
          .append(m.xValue).append('|')
          .append(m.isMultiTarget ? '1' : '0').append(m.isMultiMode ? '1' : '0');
        if (!sa.isSpell()) {
            sb.append('|').append(sa.getDescription() != null ? sa.getDescription() : "");
        }
        return sb.toString();
    }

    public static List<Move> buildPriorityMenu(Player p, EdhFeatures.Observation obs) {
        List<Move> menu = new ArrayList<>();
        Move nativeMove = new Move(null, null, null, 0, 0);
        Move pass = new Move(null, null, null, 0, 1);
        nativeMove.f[0] = 1.0;
        pass.f[1] = 1.0;
        menu.add(nativeMove);
        menu.add(pass);
        boolean v5 = isV5Mode(p);
        int nextGroupId = 2;
        Set<String> seenMoveKeys = new HashSet<>();
        for (SpellAbility sa : AnvilOptions.priorityOptions(p.getGame(), p)) {
            List<Move> saMoves = options(p, sa, nextGroupId);
            if (saMoves.isEmpty()) continue;
            boolean addedAny = false;
            for (Move m : saMoves) {
                String dkey = priorityMoveDedupKey(m);
                if (!dkey.isEmpty() && !seenMoveKeys.add(dkey)) {
                    continue;
                }
                if (v5) {
                    EdhFeatures.fillPriorityFeaturesV5(p, m.sa, m.target, m.sacCard, m.xValue, m.isMultiTarget, m.isMultiMode, obs, m.f);
                } else {
                    EdhFeatures.fillPriorityFeatures(p, m.sa, m.target, m.sacCard, m.xValue, obs, m.f);
                }
                m.targetSeat = EdhFeatures.targetSeatOf(p, m.target);
                m.targetEntity = obs.entityIndexOf(m.target != null ? m.target : m.sa.getHostCard());
                menu.add(m);
                addedAny = true;
            }
            if (addedAny) {
                nextGroupId++;
            }
        }
        if (menu.size() > 2) {
            nativeMove.f[39] = 1.0; // avoidable_delegate: explicit plays exist
        }
        return menu;
    }

    private static CastPlanAnswer.Ref toRef(Player p, GameObject obj) {
        if (obj instanceof Player tp) {
            return new CastPlanAnswer.Ref(true, seat(tp), 0, false);
        } else if (obj instanceof Card tc) {
            return new CastPlanAnswer.Ref(false, 0, tc.getId(), false);
        } else if (obj instanceof SpellAbility stackSa && stackSa.getHostCard() != null) {
            return new CastPlanAnswer.Ref(false, 0, stackSa.getHostCard().getId(), true);
        }
        return null;
    }

    public static CastPlanRealizer.Result realize(Player p, Move m) {
        List<CastPlanAnswer.Ref> refs = new ArrayList<>();
        if (m.multiTargets != null && !m.multiTargets.isEmpty()) {
            for (GameObject go : m.multiTargets) {
                CastPlanAnswer.Ref r = toRef(p, go);
                if (r != null) refs.add(r);
            }
        } else if (m.isMultiTarget) {
            boolean recordTraj = !p.getGame().isSimulationCopy();
            List<GameObject> picked = pickAutoregressiveTargets(p, m.sa, m.xValue, recordTraj);
            if (picked == null) {
                // Delegate / failed to pick legal multi-targets -> let caller delegate cleanly
                return CastPlanRealizer.realize(p.getGame(), p, List.of(m.sa), new CastPlanAnswer(1, false, List.of(), m.xValue > 0, m.xValue));
            }
            for (GameObject go : picked) {
                CastPlanAnswer.Ref r = toRef(p, go);
                if (r != null) refs.add(r);
            }
        } else if (m.target != null) {
            CastPlanAnswer.Ref r = toRef(p, m.target);
            if (r != null) refs.add(r);
        }
        CastPlanAnswer plan = new CastPlanAnswer(1, false, refs, m.xValue > 0, m.xValue);
        return CastPlanRealizer.realize(p.getGame(), p, List.of(m.sa), plan);
    }

    private static boolean sameTarget(GameObject a, GameObject b) {
        if (a == null && b == null) return true;
        if (a == null || b == null) return false;
        if (a == b) return true;
        if (a instanceof Card ca && b instanceof Card cb) return ca.getId() == cb.getId();
        if (a instanceof Player pa && b instanceof Player pb) return pa.getId() == pb.getId();
        if (a instanceof SpellAbility sa1 && b instanceof SpellAbility sa2) {
            Card h1 = sa1.getHostCard(), h2 = sa2.getHostCard();
            return h1 != null && h2 != null && h1.getId() == h2.getId();
        }
        return false;
    }

    private static int matchTeacherPriorityMove(List<SpellAbility> res, List<Move> menu, boolean v5) {
        if (res == null || res.isEmpty() || res.get(0) == null) {
            return 1; // Pass
        }
        SpellAbility picked = res.get(0);
        Card host = picked.getHostCard();
        if (host == null) return 0;
        int hostId = host.getId();
        GameObject pickedTgt = null;
        int totalTgts = 0;
        for (SpellAbility part = picked; part != null; part = part.getSubAbility()) {
            if (part.usesTargeting() && part.getTargets() != null) {
                for (GameEntity ge : part.getTargets().getTargetEntities()) {
                    totalTgts++;
                    if (pickedTgt == null) pickedTgt = ge;
                }
                for (SpellAbility ts : part.getTargets().getTargetSpells()) {
                    totalTgts++;
                    if (pickedTgt == null) pickedTgt = ts;
                }
            }
        }
        if (totalTgts > 1 && !v5) return 0; // Multi-target spell -> Delegate in V4
        Integer xObj = picked.getXManaCostPaid();
        int pickedX = xObj != null ? xObj : 0;

        int bestIdx = 0;
        int bestScore = 0;
        for (int i = 2; i < menu.size(); i++) {
            Move m = menu.get(i);
            if (m.sa == null || m.sa.getHostCard() == null) continue;
            if (m.sa.getHostCard().getId() != hostId) continue;
            if (m.sa.isLandAbility() != picked.isLandAbility()) continue;
            if (!Objects.equals(m.sa.getApi(), picked.getApi())) continue;
            if (!m.isMultiMode && !m.isMultiTarget && !sameTarget(m.target, pickedTgt)) continue;
            int score = 100;
            if (m.isMultiTarget && totalTgts > 1) score += 10;
            if (m.xValue == pickedX) {
                score += 25;
            } else if (m.xValue > 0 && pickedX > 0) {
                score += Math.max(1, 20 - Math.abs(m.xValue - pickedX));
            }
            if (score > bestScore) {
                bestScore = score;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    public static List<SpellAbility> choose(Player p, Supplier<List<SpellAbility>> nativeAction) {
        setActiveSeat(p);
        clearPendingSacrifice(p.getGame());
        if (isTeacherSeat(p)) {
            if (rng != null && rng.nextDouble() >= TEACHER_PRIORITY_RATE) {
                return nativeAction.get();
            }
            boolean v5 = isV5Mode(p);
            EdhFeatures.Observation obs = encodeForSeat(p, 0.0);
            List<Move> menu = buildPriorityMenu(p, obs);
            List<SpellAbility> nativeRes = nativeAction.get();
            if (menu.size() > 2) {
                int chosen = matchTeacherPriorityMove(nativeRes, menu, v5);
                List<double[]> fs = new ArrayList<>(menu.size());
                List<Double> offsets = new ArrayList<>(menu.size());
                List<Integer> targetSeats = new ArrayList<>(menu.size());
                List<Integer> targetEntities = new ArrayList<>(menu.size());
                List<Integer> groupIds = new ArrayList<>(menu.size());
                for (Move m : menu) {
                    fs.add(m.f);
                    offsets.add(m.offset);
                    targetSeats.add(m.targetSeat);
                    targetEntities.add(m.targetEntity);
                    groupIds.add(m.groupId);
                }
                recordTeacherTrajectory(
                    seatOf(p), p.getGame().getPhaseHandler().getTurn(), "priority",
                    obs, fs, offsets, targetSeats, targetEntities, groupIds, chosen);
                if (v5 && chosen >= 2 && menu.get(chosen).isMultiTarget && nativeRes != null && !nativeRes.isEmpty()) {
                    recordTeacherMultiTargetCast(p, nativeRes.get(0));
                }
            }
            return nativeRes;
        }
        EdhFeatures.Observation obs = encodeForSeat(p, 0.0);
        populateThreatProbs(p, obs);
        List<Move> menu = buildPriorityMenu(p, obs);
        if (menu.size() == 2) return nativeAction.get();

        int chosen;
        if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isMainWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.choosePriority(p, obs, menu);
        } else if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isStackWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.chooseStackResponse(p, obs, menu, false);
        } else if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isOwnStackWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.chooseStackResponse(p, obs, menu, true);
        } else if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isEndStepWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.chooseEndStep(p, obs, menu);
        } else if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isOwnUpkeepWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.chooseTacticalWindow(p, obs, menu, true);
        } else if (AlphaZeroMcts.isEnabled() && usesMcts(p) && AlphaZeroMcts.isOppCombatBeginWindowEligible(p, menu)) {
            chosen = AlphaZeroMcts.chooseTacticalWindow(p, obs, menu, false);
        } else {
            List<double[]> fs = new ArrayList<>(menu.size());
            List<Double> offsets = new ArrayList<>(menu.size());
            List<Integer> targetSeats = new ArrayList<>(menu.size());
            List<Integer> targetEntities = new ArrayList<>(menu.size());
            List<Integer> groupIds = new ArrayList<>(menu.size());
            for (Move m : menu) {
                fs.add(m.f);
                offsets.add(m.offset);
                targetSeats.add(m.targetSeat);
                targetEntities.add(m.targetEntity);
                groupIds.add(m.groupId);
            }
            chosen = pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }

        if (isReplayEnabled(p)) {
            logReplayPriority(p, obs, menu, chosen);
        }

        Move selected = menu.get(chosen);
        if (chosen == 0) {
            delegated++;
            return nativeAction.get();
        }
        if (chosen == 1) {
            passed++;
            return null;
        }
        AnvilOptions.invalidate(p.getGame(), p);
        CastPlanRealizer.Result applied = realize(p, selected);
        if (applied.sa == null) {
            rejected++;
            return nativeAction.get();
        }
        if (selected.sacCard != null) {
            setPendingSacrifice(p.getGame(), selected.sacCard);
        }
        setPendingExtraCostPlay(p.getGame(), applied.sa);
        accepted++;
        return Collections.singletonList(applied.sa);
    }

    // ---- Unified Autoregressive Pointer & In-Resolution Choice Hooks (Groups A + B + C + D) ----

    private static int actionDimFor(Player p) {
        if (isV9Mode(p)) return EdhFeatures.V9_ACTION_DIM;
        return isV5Mode(p) ? EdhFeatures.V5_ACTION_DIM : EdhFeatures.ACTION_DIM;
    }

    private static double[] encodeCardForSeat(Player p, Card c, int zoneCode, Combat combat) {
        return encodeCardForSeat(p, c, zoneCode, combat, false);
    }

    private static double[] encodeCardForSeat(Player p, Card c, int zoneCode, Combat combat, boolean selectedInAr) {
        if (isV9Mode(p)) {
            return EdhFeatures.encodeCardEntityV5(p, c, zoneCode, combat, selectedInAr, EdhFeatures.V9_ENTITY_DIM);
        }
        return isV5Mode(p)
            ? EdhFeatures.encodeCardEntityV5(p, c, zoneCode, combat, selectedInAr, EdhFeatures.V5_ENTITY_DIM)
            : EdhFeatures.encodeCardEntity(p, c, zoneCode, combat);
    }

    private static double[] encodeModeForSeat(Player p, SpellAbility parent, SpellAbility mode) {
        if (isV9Mode(p)) {
            return EdhFeatures.encodeModeEntityV5(p, parent, mode, false, EdhFeatures.V9_ENTITY_DIM);
        }
        return isV5Mode(p)
            ? EdhFeatures.encodeModeEntityV5(p, parent, mode, false, EdhFeatures.V5_ENTITY_DIM)
            : EdhFeatures.encodeModeEntity(p, parent, mode);
    }

    private static int findSynthEntityIdx(EdhFeatures.Observation obs, int synthId) {
        if (obs == null || obs.entityCardIds == null) return -1;
        for (int j = 0; j < obs.entityCardIds.length; j++) {
            if (obs.entityCardIds[j] == synthId) return j;
        }
        return -1;
    }

    public static Map<String, Object> buildPublicArStepJson(
        List<double[]> actions, List<Double> offsets, List<Integer> targetSeats,
        List<Integer> targetEntities, int chosen
    ) {
        return buildArStepJson(actions, offsets, targetSeats, targetEntities, chosen, null);
    }

    private static Map<String, Object> buildArStepJson(
        List<double[]> actions, List<Double> offsets, List<Integer> targetSeats,
        List<Integer> targetEntities, int chosen, double[] priorPi
    ) {
        Map<String, Object> st = new LinkedHashMap<>();
        List<double[]> rounded = new ArrayList<>(actions.size());
        for (double[] a : actions) rounded.add(roundArray(a));
        st.put("actions", rounded);
        st.put("offsets", offsets);
        st.put("target_seats", targetSeats);
        st.put("target_entities", targetEntities);
        st.put("chosen", chosen);
        if (priorPi != null) st.put("prior_pi", roundArray(priorPi));
        return st;
    }

    private static List<Card> shortlistCards(Player p, CardCollectionView sourceList, boolean isNegative, int maxCap) {
        List<Card> deduped = new ArrayList<>();
        Set<String> seenSig = new HashSet<>();
        for (Card c : sourceList) {
            if (c == null) continue;
            String zt = c.getZone() != null ? String.valueOf(c.getZone().getZoneType()) : "None";
            String sig = c.getName() + "|" + zt + "|" + c.isTapped() + "|" + c.getNetPower() + "|" + c.getNetToughness();
            if (seenSig.add(sig)) deduped.add(c);
        }
        if (deduped.size() <= maxCap) {
            return deduped;
        }
        int availMana = estimateAvailableMana(p);
        Map<Integer, Integer> scoreCache = new HashMap<>(deduped.size() * 2);
        for (Card c : deduped) {
            scoreCache.put(c.getId(), EdhFeatures.tutorPriorityScore(p, c, availMana));
        }
        if (isNegative) {
            deduped.sort((a, b) -> {
                int cmp = Integer.compare(scoreCache.getOrDefault(a.getId(), 0), scoreCache.getOrDefault(b.getId(), 0));
                return cmp != 0 ? cmp : Integer.compare(a.getId(), b.getId());
            });
            List<Card> out = new ArrayList<>(maxCap);
            int half = maxCap / 2;
            for (int i = 0; i < half; i++) out.add(deduped.get(i));
            for (int i = deduped.size() - (maxCap - half); i < deduped.size(); i++) out.add(deduped.get(i));
            return out;
        }
        deduped.sort((a, b) -> {
            int cmp = Integer.compare(scoreCache.getOrDefault(b.getId(), 0), scoreCache.getOrDefault(a.getId(), 0));
            return cmp != 0 ? cmp : Integer.compare(a.getId(), b.getId());
        });
        return new ArrayList<>(deduped.subList(0, maxCap));
    }

    /**
     * Unified V5 Autoregressive Pointer Sequence Runner.
     * Encodes the observation ONCE, then iteratively steps `scorePointerStep` with GRU `arCtx`
     * to select between `minPick` and `maxPick` items (cards, targets, modes, triggers, or ordering).
     * Returns null ONLY when step 0 selects Delegate (`allowDelegate == true`).
     */
    private static <T> List<T> runAutoregressivePointer(
        Player p, String surface, String title, SpellAbility sa,
        List<T> candidates, int[] candEntityIds, EdhFeatures.Observation obs,
        int minPick, int maxPick, boolean allowRepeat, boolean allowStopAfterMin,
        boolean allowDelegate, boolean isNegative, boolean recordTraj
    ) {
        AlphaZeroNet curNet = netFor(p);
        if (curNet == null || !curNet.isV5() || candidates.isEmpty()) return null;
        int actorSeat = seatOf(p);
        int aDim = actionDimFor(p);
        AlphaZeroNet.EncodedObs enc = curNet.encodeObservation(obs);
        double nnV = curNet.valueFromEncoded(enc);

        List<Integer> remaining = new ArrayList<>(candidates.size());
        for (int i = 0; i < candidates.size(); i++) remaining.add(i);

        List<T> selected = new ArrayList<>();
        float[] arCtx = null;

        List<double[]> step0Fs = null;
        List<Double> step0Offs = null;
        List<Integer> step0Seats = null;
        List<Integer> step0Ents = null;
        List<Integer> step0Grps = null;
        double[] step0Probs = null;
        int step0Chosen = 0;
        List<Map<String, Object>> extraArSteps = new ArrayList<>();

        int effMax = Math.min(maxPick, allowRepeat ? maxPick : candidates.size());
        String effTitle = isNegative ? ("Discard/Sacrifice: " + (title == null ? "" : title)) : (title == null ? "" : title);

        for (int step = 0; step < effMax; step++) {
            if (remaining.isEmpty()) break;
            boolean includeDel = (step == 0 && allowDelegate);
            boolean includeStop = (step >= minPick && allowStopAfterMin);
            int nOpts = (includeDel ? 1 : 0) + (includeStop ? 1 : 0) + remaining.size();

            List<double[]> fs = new ArrayList<>(nOpts);
            List<Double> offs = new ArrayList<>(nOpts);
            List<Integer> seats = new ArrayList<>(nOpts);
            List<Integer> ents = new ArrayList<>(nOpts);
            List<Integer> grps = new ArrayList<>(nOpts);

            int delIdx = -1;
            int stopIdx = -1;
            if (includeDel) {
                delIdx = fs.size();
                double[] fDel = new double[aDim];
                fDel[0] = 1.0;
                fDel[39] = 1.0;
                fDel[52] = step / 8.0;
                fs.add(fDel);
                offs.add(0.0);
                seats.add(-1);
                ents.add(-1);
                grps.add(0);
            }
            if (includeStop) {
                stopIdx = fs.size();
                double[] fStop = new double[aDim];
                fStop[31] = -1.0;
                fStop[51] = 1.0; // is_stop_or_confirm
                fStop[52] = Math.min(8, step) / 8.0;
                fs.add(fStop);
                offs.add(0.0);
                seats.add(-1);
                ents.add(-1);
                grps.add(fs.size());
            }
            int candStartIdx = fs.size();
            for (int cIdx : remaining) {
                T item = candidates.get(cIdx);
                double[] fc = new double[aDim];
                GameObject go = (item instanceof GameObject g) ? g : null;
                EdhFeatures.fillSubChoiceFeatures(p, go, sa, effTitle, obs, fc);
                fc[52] = Math.min(8, step) / 8.0;
                fs.add(fc);
                offs.add(0.0);
                seats.add(go != null ? EdhFeatures.targetSeatOf(p, go) : -1);
                int entSlot = (candEntityIds != null && cIdx < candEntityIds.length)
                    ? findSynthEntityIdx(obs, candEntityIds[cIdx])
                    : (go != null ? obs.entityIndexOf(go) : -1);
                ents.add(entSlot);
                grps.add(fs.size());
            }

            OnnxV5Net.PointerResult pr = curNet.scorePointerStep(enc, arCtx, fs, offs, seats, ents);
            double[] probs = AlphaZeroNet.softmax(pr.logits);
            int chosen = (isGreedySeat(actorSeat) || SUB_SURFACE_GREEDY) ? argmax(probs) : sampleCategorical(probs);
            arCtx = (chosen >= 0 && chosen < pr.nextArCtx.length) ? pr.nextArCtx[chosen] : null;

            if (step == 0) {
                step0Fs = fs;
                step0Offs = offs;
                step0Seats = seats;
                step0Ents = ents;
                step0Grps = grps;
                step0Probs = probs;
                step0Chosen = chosen;
            } else {
                extraArSteps.add(buildArStepJson(fs, offs, seats, ents, chosen, probs));
            }

            if (chosen == delIdx) {
                if (recordTraj) {
                    recordTrajectoryWithAr(
                        actorSeat, p.getGame().getPhaseHandler().getTurn(), surface, obs,
                        step0Fs, step0Offs, step0Seats, step0Ents, step0Grps,
                        null, step0Probs, nnV, nnV, step0Chosen, false, false, null);
                }
                return null;
            }
            if (chosen == stopIdx) {
                break;
            }
            int pickOffset = chosen - candStartIdx;
            if (pickOffset < 0 || pickOffset >= remaining.size()) break;
            int pickedCandIdx = remaining.get(pickOffset);
            selected.add(candidates.get(pickedCandIdx));
            if (!allowRepeat) {
                remaining.remove(pickOffset);
            }
        }

        if (recordTraj && step0Fs != null) {
            recordTrajectoryWithAr(
                actorSeat, p.getGame().getPhaseHandler().getTurn(), surface, obs,
                step0Fs, step0Offs, step0Seats, step0Ents, step0Grps,
                null, step0Probs, nnV, nnV, step0Chosen, false, false,
                extraArSteps.isEmpty() ? null : extraArSteps);
        }
        return selected;
    }

    /** Record a Stage-0 Teacher multi-step autoregressive sequence in the exact same format as `runAutoregressivePointer`. */
    private static <T> void recordTeacherArSequence(
        Player p, String surface, String title, SpellAbility sa,
        List<T> candidates, int[] candEntityIds, EdhFeatures.Observation obs,
        List<T> teacherSeq, int minPick, int maxPick, boolean allowRepeat,
        boolean allowStopAfterMin, boolean allowDelegate, boolean isNegative
    ) {
        if (candidates.isEmpty() || !isTeacherSeat(p)) return;
        int aDim = actionDimFor(p);
        List<Integer> remaining = new ArrayList<>(candidates.size());
        for (int i = 0; i < candidates.size(); i++) remaining.add(i);

        List<double[]> step0Fs = null;
        List<Double> step0Offs = null;
        List<Integer> step0Seats = null;
        List<Integer> step0Ents = null;
        List<Integer> step0Grps = null;
        int step0Chosen = 0;
        List<Map<String, Object>> extraArSteps = new ArrayList<>();

        int effMax = Math.min(maxPick, allowRepeat ? maxPick : candidates.size());
        String effTitle = isNegative ? ("Discard/Sacrifice: " + (title == null ? "" : title)) : (title == null ? "" : title);
        int seqLen = teacherSeq != null ? teacherSeq.size() : 0;
        int totalSteps = Math.min(effMax, seqLen + (allowStopAfterMin && seqLen < effMax ? 1 : 0));
        if (totalSteps == 0 && allowStopAfterMin) totalSteps = 1;

        for (int step = 0; step < totalSteps; step++) {
            if (remaining.isEmpty()) break;
            boolean includeDel = (step == 0 && allowDelegate);
            boolean includeStop = (step >= minPick && allowStopAfterMin);
            int nOpts = (includeDel ? 1 : 0) + (includeStop ? 1 : 0) + remaining.size();

            List<double[]> fs = new ArrayList<>(nOpts);
            List<Double> offs = new ArrayList<>(nOpts);
            List<Integer> seats = new ArrayList<>(nOpts);
            List<Integer> ents = new ArrayList<>(nOpts);
            List<Integer> grps = new ArrayList<>(nOpts);

            int delIdx = -1;
            int stopIdx = -1;
            if (includeDel) {
                delIdx = fs.size();
                double[] fDel = new double[aDim];
                fDel[0] = 1.0;
                fDel[39] = 1.0;
                fDel[52] = step / 8.0;
                fs.add(fDel);
                offs.add(0.0);
                seats.add(-1);
                ents.add(-1);
                grps.add(0);
            }
            if (includeStop) {
                stopIdx = fs.size();
                double[] fStop = new double[aDim];
                fStop[31] = -1.0;
                fStop[51] = 1.0;
                fStop[52] = Math.min(8, step) / 8.0;
                fs.add(fStop);
                offs.add(0.0);
                seats.add(-1);
                ents.add(-1);
                grps.add(fs.size());
            }
            int candStartIdx = fs.size();
            for (int cIdx : remaining) {
                T item = candidates.get(cIdx);
                double[] fc = new double[aDim];
                GameObject go = (item instanceof GameObject g) ? g : null;
                EdhFeatures.fillSubChoiceFeatures(p, go, sa, effTitle, obs, fc);
                fc[52] = Math.min(8, step) / 8.0;
                fs.add(fc);
                offs.add(0.0);
                seats.add(go != null ? EdhFeatures.targetSeatOf(p, go) : -1);
                int entSlot = (candEntityIds != null && cIdx < candEntityIds.length)
                    ? findSynthEntityIdx(obs, candEntityIds[cIdx])
                    : (go != null ? obs.entityIndexOf(go) : -1);
                ents.add(entSlot);
                grps.add(fs.size());
            }

            int chosen = delIdx >= 0 ? delIdx : 0;
            if (step >= seqLen) {
                if (stopIdx >= 0) chosen = stopIdx;
            } else {
                T want = teacherSeq.get(step);
                int matchedRemPos = -1;
                for (int r = 0; r < remaining.size(); r++) {
                    T cand = candidates.get(remaining.get(r));
                    if (itemsMatch(cand, want)) {
                        matchedRemPos = r;
                        break;
                    }
                }
                if (matchedRemPos >= 0) {
                    chosen = candStartIdx + matchedRemPos;
                    if (!allowRepeat) remaining.remove(matchedRemPos);
                } else if (stopIdx >= 0) {
                    chosen = stopIdx;
                }
            }

            if (step == 0) {
                step0Fs = fs;
                step0Offs = offs;
                step0Seats = seats;
                step0Ents = ents;
                step0Grps = grps;
                step0Chosen = chosen;
            } else {
                extraArSteps.add(buildArStepJson(fs, offs, seats, ents, chosen, null));
            }
            if (chosen == stopIdx || (step == 0 && chosen == delIdx)) break;
        }

        if (step0Fs != null) {
            subChoices++;
            recordTrajectoryWithAr(
                seatOf(p), p.getGame().getPhaseHandler().getTurn(), surface, obs,
                step0Fs, step0Offs, step0Seats, step0Ents, step0Grps,
                null, null, 0.0, 0.0, step0Chosen, false, true,
                extraArSteps.isEmpty() ? null : extraArSteps);
        }
    }

    private static boolean itemsMatch(Object a, Object b) {
        if (a == b) return true;
        if (a == null || b == null) return false;
        if (a instanceof Card ca && b instanceof Card cb) {
            return ca.getId() == cb.getId() || cardChoiceSig(ca).equals(cardChoiceSig(cb));
        }
        if (a instanceof GameObject ga && b instanceof GameObject gb) return sameTarget(ga, gb);
        if (a instanceof SpellAbility sa1 && b instanceof SpellAbility sa2) {
            return Objects.equals(sa1.getDescription(), sa2.getDescription());
        }
        return a.equals(b);
    }

    /** Unified V5 Binary Choice helper (returns null on Delegate; Boolean.TRUE / FALSE otherwise). */
    private static Boolean pickBinaryV5(
        Player p, String surface, String title, SpellAbility sa,
        List<double[]> extraEntVecs, List<Integer> extraEntIds, boolean allowDelegate, boolean recordTraj
    ) {
        AlphaZeroNet curNet = netFor(p);
        if (curNet == null || !curNet.isV5()) return null;
        int aDim = actionDimFor(p);
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        EdhFeatures.Observation obs = (extraEntVecs != null && !extraEntVecs.isEmpty())
            ? EdhFeatures.withCandidateEntities(baseObs, extraEntVecs, extraEntIds)
            : baseObs;

        List<double[]> fs = new ArrayList<>(3);
        List<Double> offs = new ArrayList<>(3);
        List<Integer> seats = new ArrayList<>(3);
        List<Integer> ents = new ArrayList<>(3);
        List<Integer> grps = new ArrayList<>(3);

        int delIdx = -1;
        if (allowDelegate) {
            delIdx = 0;
            double[] fDel = new double[aDim];
            fDel[0] = 1.0;
            fDel[39] = 1.0;
            fs.add(fDel);
            offs.add(0.0);
            seats.add(-1);
            ents.add(-1);
            grps.add(0);
        }
        int yesIdx = fs.size();
        double[] fYes = new double[aDim];
        EdhFeatures.fillSubChoiceFeatures(p, null, sa, title, obs, fYes);
        fYes[33] = -1.0;
        fYes[51] = 1.0;
        fs.add(fYes);
        offs.add(0.0);
        seats.add(-1);
        ents.add(sa != null && sa.getHostCard() != null ? obs.entityIndexOf(sa.getHostCard()) : -1);
        grps.add(yesIdx);

        int noIdx = fs.size();
        double[] fNo = new double[aDim];
        EdhFeatures.fillSubChoiceFeatures(p, null, sa, title, obs, fNo);
        fNo[33] = 1.0;
        fNo[51] = 0.0;
        fs.add(fNo);
        offs.add(0.0);
        seats.add(-1);
        ents.add(sa != null && sa.getHostCard() != null ? obs.entityIndexOf(sa.getHostCard()) : -1);
        grps.add(noIdx);

        int actorSeat = seatOf(p);
        AlphaZeroNet.EncodedObs enc = curNet.encodeObservation(obs);
        double nnV = curNet.valueFromEncoded(enc);
        double[] logits = curNet.scoreActionsEncoded(enc, fs, offs, seats, ents);
        double[] probs = AlphaZeroNet.softmax(logits);
        int chosen = (isGreedySeat(actorSeat) || SUB_SURFACE_GREEDY) ? argmax(probs) : sampleCategorical(probs);
        if (recordTraj) {
            subChoices++;
            recordTrajectory(
                actorSeat, p.getGame().getPhaseHandler().getTurn(), surface, obs,
                fs, offs, seats, ents, grps, null, probs, nnV, nnV, chosen, false, false);
        }
        if (chosen == delIdx) {
            if (recordTraj) subChoiceDelegated++;
            return null;
        }
        if (recordTraj) subChoiceAccepted++;
        return chosen == yesIdx;
    }

    private static void recordTeacherBinaryV5(
        Player p, String surface, String title, SpellAbility sa,
        List<double[]> extraEntVecs, List<Integer> extraEntIds, boolean allowDelegate, boolean teacherYes
    ) {
        if (!isTeacherSeat(p) || !isV5Mode(p)) return;
        int aDim = actionDimFor(p);
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        EdhFeatures.Observation obs = (extraEntVecs != null && !extraEntVecs.isEmpty())
            ? EdhFeatures.withCandidateEntities(baseObs, extraEntVecs, extraEntIds)
            : baseObs;

        List<double[]> fs = new ArrayList<>(3);
        List<Double> offs = new ArrayList<>(3);
        List<Integer> seats = new ArrayList<>(3);
        List<Integer> ents = new ArrayList<>(3);
        List<Integer> grps = new ArrayList<>(3);

        if (allowDelegate) {
            double[] fDel = new double[aDim];
            fDel[0] = 1.0;
            fDel[39] = 1.0;
            fs.add(fDel);
            offs.add(0.0);
            seats.add(-1);
            ents.add(-1);
            grps.add(0);
        }
        int yesIdx = fs.size();
        double[] fYes = new double[aDim];
        EdhFeatures.fillSubChoiceFeatures(p, null, sa, title, obs, fYes);
        fYes[33] = -1.0;
        fYes[51] = 1.0;
        fs.add(fYes);
        offs.add(0.0);
        seats.add(-1);
        ents.add(sa != null && sa.getHostCard() != null ? obs.entityIndexOf(sa.getHostCard()) : -1);
        grps.add(yesIdx);

        int noIdx = fs.size();
        double[] fNo = new double[aDim];
        EdhFeatures.fillSubChoiceFeatures(p, null, sa, title, obs, fNo);
        fNo[33] = 1.0;
        fNo[51] = 0.0;
        fs.add(fNo);
        offs.add(0.0);
        seats.add(-1);
        ents.add(sa != null && sa.getHostCard() != null ? obs.entityIndexOf(sa.getHostCard()) : -1);
        grps.add(noIdx);

        subChoices++;
        recordTeacherTrajectory(
            seatOf(p), p.getGame().getPhaseHandler().getTurn(), surface, obs,
            fs, offs, seats, ents, grps, teacherYes ? yesIdx : noIdx);
    }

    // ---- GROUP A: Multi-Target Autoregressive Realization, Redirect, Prepared Trigger/Copy, Multi-Mode/Spree ----

    /** Autoregressively select targets for every targeting node in `sa` (used by V5 multi-target realize & M3 beam search). */
    public static List<GameObject> pickAutoregressiveTargets(Player p, SpellAbility sa, int xValue, boolean recordTraj) {
        if (p == null || sa == null) return null;
        AlphaZeroNet curNet = netFor(p);
        if (curNet == null || !curNet.isV5()) return null;

        List<GameObject> allPicked = new ArrayList<>();
        Set<GameObject> pickedInNode = new HashSet<>();
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
            if (!part.usesTargeting()) continue;
            TargetRestrictions tr = part.getTargetRestrictions();
            int minT = tr.getMinTargets(part.getHostCard(), part);
            int maxT = tr.getMaxTargets(part.getHostCard(), part);
            if (part.isDividedAsYouChoose()) {
                int div = xValue > 0 ? xValue : Math.max(minT, 4);
                maxT = Math.min(maxT, div);
            }
            maxT = Math.min(Math.max(minT, maxT), 6);
            pickedInNode.clear();
            List<GameObject> cands = legalTargetCandidatesForNode(p, sa, part, null);
            if (cands.size() < minT) return null;
            if (cands.size() > 16) cands = new ArrayList<>(cands.subList(0, 16));

            EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
            List<double[]> extraVecs = new ArrayList<>();
            List<Integer> extraIds = new ArrayList<>();
            int[] candEntIds = new int[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                GameObject go = cands.get(i);
                if (go instanceof Card c) {
                    extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                    extraIds.add(c.getId());
                    candEntIds[i] = c.getId();
                } else if (go instanceof SpellAbility ssa && ssa.getHostCard() != null) {
                    extraVecs.add(encodeCardForSeat(p, ssa.getHostCard(), EdhFeatures.ZONE_STACK, combat));
                    extraIds.add(ssa.getHostCard().getId());
                    candEntIds[i] = ssa.getHostCard().getId();
                } else {
                    candEntIds[i] = -999999;
                }
            }
            EdhFeatures.Observation obs = extraVecs.isEmpty()
                ? baseObs
                : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

            List<GameObject> nodePicked = runAutoregressivePointer(
                p, "target", "Choose Targets", part, cands, candEntIds, obs,
                minT, maxT, false, maxT > minT, true, false, recordTraj);
            if (nodePicked == null || nodePicked.size() < minT) return null;
            allPicked.addAll(nodePicked);
        }
        return allPicked;
    }

    public record BeamAssignment(List<GameObject> targets, double logProb, String signature) {}

    /**
     * MA Gumbel Top-k Stochastic Beam Search (without replacement) for combinatorial multi-target spells.
     * Encodes each targeting node ONCE, then uses Gumbel-perturbed autoregressive `scorePointerStep`
     * rollouts to return up to `beamWidth` distinct legal complete target assignments.
     */
    public static List<BeamAssignment> sampleTopKTargetsForMove(Player p, SpellAbility sa, int xValue, int beamWidth) {
        List<BeamAssignment> out = new ArrayList<>();
        if (p == null || sa == null || beamWidth <= 0) return out;
        AlphaZeroNet curNet = netFor(p);
        if (curNet == null || !curNet.isV5()) return out;
        int aDim = actionDimFor(p);

        // Collect all targeting nodes + candidate pools once
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<SpellAbility> nodes = new ArrayList<>();
        List<List<GameObject>> nodeCands = new ArrayList<>();
        List<int[]> nodeEntIds = new ArrayList<>();
        List<EdhFeatures.Observation> nodeObs = new ArrayList<>();
        List<AlphaZeroNet.EncodedObs> nodeEncs = new ArrayList<>();
        List<Integer> nodeMins = new ArrayList<>();
        List<Integer> nodeMaxs = new ArrayList<>();

        for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
            if (!part.usesTargeting()) continue;
            TargetRestrictions tr = part.getTargetRestrictions();
            int minT = tr.getMinTargets(part.getHostCard(), part);
            int maxT = tr.getMaxTargets(part.getHostCard(), part);
            if (part.isDividedAsYouChoose()) {
                int div = xValue > 0 ? xValue : Math.max(minT, 4);
                maxT = Math.min(maxT, div);
            }
            maxT = Math.min(Math.max(minT, maxT), 6);
            List<GameObject> cands = legalTargetCandidatesForNode(p, sa, part, null);
            if (cands.size() < minT) return out;
            if (cands.size() > 16) cands = new ArrayList<>(cands.subList(0, 16));

            EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
            List<double[]> extraVecs = new ArrayList<>();
            List<Integer> extraIds = new ArrayList<>();
            int[] candEntIds = new int[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                GameObject go = cands.get(i);
                if (go instanceof Card c) {
                    extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                    extraIds.add(c.getId());
                    candEntIds[i] = c.getId();
                } else if (go instanceof SpellAbility ssa && ssa.getHostCard() != null) {
                    extraVecs.add(encodeCardForSeat(p, ssa.getHostCard(), EdhFeatures.ZONE_STACK, combat));
                    extraIds.add(ssa.getHostCard().getId());
                    candEntIds[i] = ssa.getHostCard().getId();
                } else {
                    candEntIds[i] = -999999;
                }
            }
            EdhFeatures.Observation obs = extraVecs.isEmpty()
                ? baseObs
                : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
            nodes.add(part);
            nodeCands.add(cands);
            nodeEntIds.add(candEntIds);
            nodeObs.add(obs);
            nodeEncs.add(curNet.encodeObservation(obs));
            nodeMins.add(minT);
            nodeMaxs.add(maxT);
        }
        if (nodes.isEmpty()) return out;

        Random r = currentRng();
        Set<String> seenSigs = new HashSet<>();
        int attempts = Math.max(beamWidth * 3, 6);
        for (int attempt = 0; attempt < attempts && out.size() < beamWidth; attempt++) {
            boolean greedyAttempt = (attempt == 0);
            List<GameObject> totalPicked = new ArrayList<>();
            double totalLogP = 0.0;
            boolean ok = true;

            for (int ni = 0; ni < nodes.size(); ni++) {
                SpellAbility part = nodes.get(ni);
                List<GameObject> cands = nodeCands.get(ni);
                int[] candEntIds = nodeEntIds.get(ni);
                EdhFeatures.Observation obs = nodeObs.get(ni);
                AlphaZeroNet.EncodedObs enc = nodeEncs.get(ni);
                int minT = nodeMins.get(ni);
                int maxT = nodeMaxs.get(ni);

                List<Integer> rem = new ArrayList<>(cands.size());
                for (int i = 0; i < cands.size(); i++) rem.add(i);
                float[] arCtx = null;
                int pickedCount = 0;

                for (int step = 0; step < maxT && !rem.isEmpty(); step++) {
                    boolean incStop = (step >= minT && maxT > minT);
                    int nOpts = (incStop ? 1 : 0) + rem.size();
                    List<double[]> fs = new ArrayList<>(nOpts);
                    List<Double> offs = new ArrayList<>(nOpts);
                    List<Integer> seats = new ArrayList<>(nOpts);
                    List<Integer> ents = new ArrayList<>(nOpts);
                    int stopIdx = -1;
                    if (incStop) {
                        stopIdx = 0;
                        double[] fStop = new double[aDim];
                        fStop[31] = -1.0;
                        fStop[51] = 1.0;
                        fStop[52] = Math.min(8, step) / 8.0;
                        fs.add(fStop);
                        offs.add(0.0);
                        seats.add(-1);
                        ents.add(-1);
                    }
                    int startIdx = fs.size();
                    for (int cIdx : rem) {
                        GameObject go = cands.get(cIdx);
                        double[] fc = new double[aDim];
                        EdhFeatures.fillSubChoiceFeatures(p, go, part, "Choose Targets", obs, fc);
                        fc[52] = Math.min(8, step) / 8.0;
                        fs.add(fc);
                        offs.add(0.0);
                        seats.add(EdhFeatures.targetSeatOf(p, go));
                        ents.add(findSynthEntityIdx(obs, candEntIds[cIdx]));
                    }
                    OnnxV5Net.PointerResult pr = curNet.scorePointerStep(enc, arCtx, fs, offs, seats, ents);
                    double[] logP = AlphaZeroNet.logSoftmax(pr.logits);
                    int chosen = 0;
                    double bestScore = Double.NEGATIVE_INFINITY;
                    for (int oi = 0; oi < logP.length; oi++) {
                        double gNoise = 0.0;
                        if (!greedyAttempt && r != null) {
                            double u = Math.max(1e-12, Math.min(1.0 - 1e-12, r.nextDouble()));
                            gNoise = -Math.log(-Math.log(u));
                        }
                        double sc = logP[oi] + gNoise;
                        if (sc > bestScore) {
                            bestScore = sc;
                            chosen = oi;
                        }
                    }
                    totalLogP += logP[chosen];
                    arCtx = (chosen < pr.nextArCtx.length) ? pr.nextArCtx[chosen] : null;
                    if (chosen == stopIdx) break;
                    int pos = chosen - startIdx;
                    if (pos < 0 || pos >= rem.size()) {
                        ok = false;
                        break;
                    }
                    int pickedIdx = rem.remove(pos);
                    totalPicked.add(cands.get(pickedIdx));
                    pickedCount++;
                }
                if (!ok || pickedCount < minT) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            StringBuilder sb = new StringBuilder();
            for (GameObject go : totalPicked) {
                if (sb.length() > 0) sb.append(',');
                if (go instanceof Card c) sb.append('c').append(c.getId());
                else if (go instanceof Player pl) sb.append('p').append(seatOf(pl));
                else if (go instanceof SpellAbility ssa && ssa.getHostCard() != null) sb.append('s').append(ssa.getHostCard().getId());
            }
            String sig = sb.toString();
            if (seenSigs.add(sig)) {
                out.add(new BeamAssignment(totalPicked, totalLogP, sig));
            }
        }
        out.sort((a, b) -> Double.compare(b.logProb(), a.logProb()));
        return out;
    }

    private static void recordTeacherMultiTargetCast(Player p, SpellAbility pickedSa) {
        if (p == null || pickedSa == null || !isTeacherSeat(p) || !isV5Mode(p)) return;
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        for (SpellAbility part = pickedSa; part != null; part = part.getSubAbility()) {
            if (!part.usesTargeting() || part.getTargets() == null) continue;
            TargetRestrictions tr = part.getTargetRestrictions();
            int minT = tr.getMinTargets(part.getHostCard(), part);
            int maxT = Math.min(6, Math.max(minT, tr.getMaxTargets(part.getHostCard(), part)));
            List<GameObject> pickedSeq = new ArrayList<>();
            for (GameObject go : part.getTargets()) pickedSeq.add(go);
            if (pickedSeq.isEmpty()) continue;
            List<GameObject> cands = legalTargetCandidatesForNode(p, pickedSa, part, null);
            for (GameObject go : pickedSeq) {
                if (!cands.contains(go)) cands.add(go);
            }
            if (cands.size() < 2) continue;
            if (cands.size() > 16) cands = new ArrayList<>(cands.subList(0, 16));
            EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
            List<double[]> extraVecs = new ArrayList<>();
            List<Integer> extraIds = new ArrayList<>();
            int[] candEntIds = new int[cands.size()];
            for (int i = 0; i < cands.size(); i++) {
                GameObject go = cands.get(i);
                if (go instanceof Card c) {
                    extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                    extraIds.add(c.getId());
                    candEntIds[i] = c.getId();
                } else {
                    candEntIds[i] = -999999;
                }
            }
            EdhFeatures.Observation obs = extraVecs.isEmpty()
                ? baseObs
                : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
            recordTeacherArSequence(
                p, "target", "Choose Targets", part, cands, candEntIds, obs,
                pickedSeq, minT, maxT, false, maxT > minT, true, false);
        }
    }

    /** Group A Hook: chooseNewTargetsFor (Deflecting Swat, Return the Favor, Untimely Malfunction — Forge native returns null!). */
    public static TargetChoices chooseNewTargetsFor(
        Player p, SpellAbility ability, Predicate<GameObject> filter, boolean optional, Supplier<TargetChoices> nativeFn
    ) {
        if (!acts(p) || ability == null || !ability.usesTargeting() || !isV5Mode(p)) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        TargetRestrictions tr = ability.getTargetRestrictions();
        if (tr == null) return nativeFn.get();

        List<GameObject> cands = new ArrayList<>();
        if (tr.getZone().contains(ZoneType.Stack)) {
            for (SpellAbilityStackInstance si : p.getGame().getStack()) {
                SpellAbility ssa = si.getSpellAbility();
                if (ssa != null && ssa != ability && ability.canTargetSpellAbility(ssa) && (filter == null || filter.test(ssa))) {
                    cands.add(ssa);
                }
            }
        }
        for (GameEntity e : tr.getAllCandidates(ability)) {
            if (ability.canTarget(e) && (filter == null || filter.test(e))) {
                cands.add(e);
            }
        }
        if (cands.isEmpty()) return nativeFn.get();
        if (cands.size() > 16) cands = new ArrayList<>(cands.subList(0, 16));

        int minT = optional ? 0 : Math.max(1, tr.getMinTargets(ability.getHostCard(), ability));
        int maxT = Math.min(6, Math.max(1, tr.getMaxTargets(ability.getHostCard(), ability)));
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>();
        List<Integer> extraIds = new ArrayList<>();
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            GameObject go = cands.get(i);
            if (go instanceof Card c) {
                extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                extraIds.add(c.getId());
                candEntIds[i] = c.getId();
            } else if (go instanceof SpellAbility ssa && ssa.getHostCard() != null) {
                extraVecs.add(encodeCardForSeat(p, ssa.getHostCard(), EdhFeatures.ZONE_STACK, combat));
                extraIds.add(ssa.getHostCard().getId());
                candEntIds[i] = ssa.getHostCard().getId();
            } else {
                candEntIds[i] = -999999;
            }
        }
        EdhFeatures.Observation obs = extraVecs.isEmpty() ? baseObs : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            TargetChoices tc = V5TacticalTeacher.chooseNewTargets(p, ability, filter, optional);
            List<GameObject> seq = new ArrayList<>();
            if (tc != null) {
                for (GameObject t : tc) seq.add(t);
            }
            recordTeacherArSequence(
                p, "target", "Redirect Targets", ability, cands, candEntIds, obs,
                seq, minT, maxT, false, optional || maxT > minT, true, false);
            return tc != null ? tc : nativeFn.get();
        }

        List<GameObject> picked = runAutoregressivePointer(
            p, "target", "Redirect Targets", ability, cands, candEntIds, obs,
            minT, maxT, false, optional || maxT > minT, true, false, true);
        if (picked == null) {
            subChoiceDelegated++;
            TargetChoices fallback = nativeFn.get();
            return fallback != null ? fallback : V5TacticalTeacher.chooseNewTargets(p, ability, filter, optional);
        }
        subChoiceAccepted++;
        if (picked.isEmpty() && optional) {
            return ability.getTargets();
        }
        TargetChoices tc = new TargetChoices();
        for (GameObject go : picked) tc.add(go);
        return tc;
    }

    /** Group A Hook: preparedTrigger & preparedCopy — retarget prepared triggers and spell copies with V5 pointer! */
    public static void retargetPrepared(Player p, SpellAbility cur, List<GameEntity> candidates, int min, int max, String label) {
        if (!acts(p) || !isV5Mode(p) || cur == null || candidates == null || candidates.size() < 2) return;
        setActiveSeat(p);
        int effMin = Math.max(0, min);
        int effMax = Math.min(6, Math.max(effMin, max));
        if (effMax <= 0) return;

        List<GameObject> cands = new ArrayList<>(Math.min(16, candidates.size()));
        for (int i = 0; i < Math.min(16, candidates.size()); i++) cands.add(candidates.get(i));

        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>();
        List<Integer> extraIds = new ArrayList<>();
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            GameObject go = cands.get(i);
            if (go instanceof Card c) {
                extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                extraIds.add(c.getId());
                candEntIds[i] = c.getId();
            } else {
                candEntIds[i] = -999999;
            }
        }
        EdhFeatures.Observation obs = extraVecs.isEmpty() ? baseObs : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            List<GameObject> existing = new ArrayList<>();
            if (cur.getTargets() != null) {
                for (GameObject go : cur.getTargets()) existing.add(go);
            }
            recordTeacherArSequence(
                p, "target", label, cur, cands, candEntIds, obs,
                existing, effMin, effMax, false, effMax > effMin, true, false);
            return;
        }

        List<GameObject> picked = runAutoregressivePointer(
            p, "target", label, cur, cands, candEntIds, obs,
            effMin, effMax, false, effMax > effMin, true, false, true);
        if (picked == null || picked.size() < effMin) {
            subChoiceDelegated++;
            return; // Keep Forge's prepared targets intact!
        }
        TargetChoices saved = cur.getTargets() != null ? cur.getTargets().clone() : null;
        cur.resetTargets();
        boolean allOk = true;
        for (GameObject go : picked) {
            if (cur.canTarget(go)) cur.getTargets().add(go);
            else allOk = false;
        }
        if (!allOk || !cur.isTargetNumberValid()) {
            cur.resetTargets();
            if (saved != null) cur.setTargets(saved);
            subChoiceDelegated++;
        } else {
            subChoiceAccepted++;
        }
    }

    /** Group A Hook: chooseTargetsFor (when Forge asks controller directly to target a mode/trigger/copy). */
    public static boolean chooseTargetsFor(Player p, SpellAbility currentAbility, Supplier<Boolean> nativeFn) {
        if (!acts(p) || !isV5Mode(p) || currentAbility == null || !currentAbility.usesTargeting()) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        SpellAbility targetNode = Surfaces.unwrap(currentAbility);
        List<GameEntity> raw = Surfaces.targetOptions(currentAbility, null);
        if (raw == null || raw.size() < 2) return nativeFn.get();
        int minT = Surfaces.targetMin(currentAbility);
        int maxT = Math.min(6, Math.max(minT, Surfaces.targetMax(currentAbility)));
        if (maxT <= 0) return nativeFn.get();

        List<GameObject> cands = new ArrayList<>(Math.min(16, raw.size()));
        for (int i = 0; i < Math.min(16, raw.size()); i++) cands.add(raw.get(i));
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>();
        List<Integer> extraIds = new ArrayList<>();
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            GameObject go = cands.get(i);
            if (go instanceof Card c) {
                extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                extraIds.add(c.getId());
                candEntIds[i] = c.getId();
            } else {
                candEntIds[i] = -999999;
            }
        }
        EdhFeatures.Observation obs = extraVecs.isEmpty() ? baseObs : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            boolean ok = nativeFn.get();
            if (ok && targetNode.getTargets() != null) {
                List<GameObject> seq = new ArrayList<>();
                for (GameObject go : targetNode.getTargets()) seq.add(go);
                recordTeacherArSequence(
                    p, "target", "Choose Targets", targetNode, cands, candEntIds, obs,
                    seq, minT, maxT, false, maxT > minT, true, false);
            }
            return ok;
        }

        List<GameObject> picked = runAutoregressivePointer(
            p, "target", "Choose Targets", targetNode, cands, candEntIds, obs,
            minT, maxT, false, maxT > minT, true, false, true);
        if (picked == null || picked.size() < minT) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        targetNode.resetTargets();
        for (GameObject go : picked) {
            if (targetNode.canTarget(go)) targetNode.getTargets().add(go);
        }
        if (targetNode.isTargetNumberValid()) {
            subChoiceAccepted++;
            return true;
        }
        targetNode.resetTargets();
        subChoiceDelegated++;
        return nativeFn.get();
    }

    /** Group A Hook: chooseModeForAbility — supports BOTH single-mode (V4 & V5) AND multi-mode/Spree/repeatable (V5)! */
    public static List<AbilitySub> chooseModesForAbility(
        Player p, SpellAbility sa, List<AbilitySub> possible, int min, int num, boolean allowRepeat,
        Supplier<List<AbilitySub>> nativeFn
    ) {
        if (!acts(p) || possible == null || possible.size() < 2) {
            return nativeFn.get();
        }
        boolean v5 = isV5Mode(p);
        if (!v5) {
            if (min == 1 && num == 1) {
                return chooseSingleMode(p, sa, possible, nativeFn);
            }
            return nativeFn.get();
        }
        setActiveSeat(p);
        int cap = Math.min(8, possible.size());
        List<AbilitySub> cands = new ArrayList<>(possible.subList(0, cap));
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        int[] candEntIds = new int[cap];
        for (int i = 0; i < cap; i++) {
            extraVecs.add(encodeModeForSeat(p, sa, cands.get(i)));
            int synthId = -(20000 + i);
            extraIds.add(synthId);
            candEntIds[i] = synthId;
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
        int effMax = Math.max(min, Math.min(num, allowRepeat ? Math.min(num, 6) : cap));

        if (isTeacherSeat(p)) {
            List<AbilitySub> res = (num > 1 || allowRepeat)
                ? V5TacticalTeacher.chooseModes(p, sa, possible, min, num, allowRepeat)
                : nativeFn.get();
            if (res == null || res.size() < min) res = nativeFn.get();
            recordTeacherArSequence(
                p, "mode", "Choose Mode", sa, cands, candEntIds, obs,
                res, min, effMax, allowRepeat, effMax > min, true, false);
            return res;
        }

        List<AbilitySub> picked = runAutoregressivePointer(
            p, "mode", "Choose Mode", sa, cands, candEntIds, obs,
            min, effMax, allowRepeat, effMax > min, true, false, true);
        if (picked == null || picked.size() < min) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        return picked;
    }

    // ---- GROUP B: Scry, Surveil, Brainstorm/Library-Order, WillPutCardOnTop, OrderSimultaneousSa ----

    /** Group B Hook: arrangeForScry & arrangeForSurveil (deterministic top order + Known-Top-of-Library update!). */
    public static ImmutablePair<CardCollection, CardCollection> arrangeForScryOrSurveil(
        Player p, CardCollection topN, boolean isSurveil, Supplier<ImmutablePair<CardCollection, CardCollection>> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p) || topN == null || topN.isEmpty()) {
            ImmutablePair<CardCollection, CardCollection> res = nativeFn.get();
            if (res != null && res.getLeft() != null && p != null) {
                recordKnownTopCards(p, res.getLeft(), isSurveil && res.getRight() != null ? res.getRight().size() : 0);
            }
            return res;
        }
        setActiveSeat(p);
        int cap = Math.min(8, topN.size());
        List<Card> cands = new ArrayList<>(cap);
        for (int i = 0; i < cap; i++) cands.add(topN.get(i));

        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        int[] candEntIds = new int[cap];
        for (int i = 0; i < cap; i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_KNOWN_TOP, combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
        String surface = isSurveil ? "surveil" : "scry";
        String title = isSurveil ? "Surveil Top Keep Order" : "Scry Top Keep Order";

        if (isTeacherSeat(p)) {
            ImmutablePair<CardCollection, CardCollection> res = V5TacticalTeacher.arrangeScryOrSurveil(p, topN, isSurveil);
            List<Card> keptSeq = res.getLeft() != null ? new ArrayList<>(res.getLeft()) : Collections.emptyList();
            recordTeacherArSequence(
                p, surface, title, null, cands, candEntIds, obs,
                keptSeq, 0, cap, false, true, true, false);
            recordKnownTopCards(p, res.getLeft(), isSurveil && res.getRight() != null ? res.getRight().size() : 0);
            return res;
        }

        List<Card> pickedTop = runAutoregressivePointer(
            p, surface, title, null, cands, candEntIds, obs,
            0, cap, false, true, true, false, true);
        if (pickedTop == null) {
            subChoiceDelegated++;
            ImmutablePair<CardCollection, CardCollection> res = V5TacticalTeacher.arrangeScryOrSurveil(p, topN, isSurveil);
            recordKnownTopCards(p, res.getLeft(), isSurveil && res.getRight() != null ? res.getRight().size() : 0);
            return res;
        }
        subChoiceAccepted++;
        CardCollection toTop = new CardCollection(pickedTop);
        Set<Integer> topIds = new HashSet<>();
        for (Card c : pickedTop) topIds.add(c.getId());
        CardCollection toRest = new CardCollection();
        for (Card c : topN) {
            if (!topIds.contains(c.getId())) toRest.add(c);
        }
        recordKnownTopCards(p, toTop, isSurveil ? toRest.size() : 0);
        return ImmutablePair.of(toTop, toRest);
    }

    /** Group B Hook: orderMoveToZoneList (Brainstorm, Sensei's Divining Top, Sylvan Library, graveyard/bottom ordering). */
    public static CardCollectionView orderMoveToZoneList(
        Player p, CardCollectionView cards, ZoneType destZone, SpellAbility source, Supplier<CardCollectionView> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p) || cards == null || cards.size() < 2) {
            CardCollectionView res = nativeFn.get();
            if (destZone == ZoneType.Library && res != null && p != null) {
                List<Card> rev = new ArrayList<>();
                for (int i = res.size() - 1; i >= 0; i--) rev.add(res.get(i));
                recordKnownTopCards(p, rev, 0);
            }
            return res;
        }
        setActiveSeat(p);
        int cap = Math.min(8, cards.size());
        List<Card> cands = new ArrayList<>(cap);
        for (int i = 0; i < cap; i++) cands.add(cards.get(i));
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        int[] candEntIds = new int[cap];
        for (int i = 0; i < cap; i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            CardCollectionView res = nativeFn.get();
            List<Card> seq = new ArrayList<>();
            if (res != null) {
                for (int i = 0; i < Math.min(cap, res.size()); i++) seq.add(res.get(i));
            }
            recordTeacherArSequence(
                p, "order", "Order Cards -> " + destZone, source, cands, candEntIds, obs,
                seq, cap, cap, false, false, true, false);
            if (destZone == ZoneType.Library && res != null) {
                List<Card> rev = new ArrayList<>();
                for (int i = res.size() - 1; i >= 0; i--) rev.add(res.get(i));
                recordKnownTopCards(p, rev, 0);
            }
            return res;
        }

        List<Card> ordered = runAutoregressivePointer(
            p, "order", "Order Cards -> " + destZone, source, cands, candEntIds, obs,
            cap, cap, false, false, true, false, true);
        if (ordered == null || ordered.size() < cap) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        CardCollection out = new CardCollection(ordered);
        for (int i = cap; i < cards.size(); i++) out.add(cards.get(i));
        if (destZone == ZoneType.Library) {
            List<Card> rev = new ArrayList<>();
            for (int i = out.size() - 1; i >= 0; i--) rev.add(out.get(i));
            recordKnownTopCards(p, rev, 0);
        }
        return out;
    }

    /** Group B Hook: willPutCardOnTop (Tuck/Top-or-Bottom decisions; updates Known-Top-of-Library!). */
    public static boolean willPutCardOnTop(Player p, Card c, Supplier<Boolean> nativeFn) {
        if (!acts(p) || !isV5Mode(p) || c == null) {
            boolean res = nativeFn.get();
            if (res && c != null && p != null) recordKnownTopCards(p, List.of(c), 0);
            return res;
        }
        setActiveSeat(p);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> ev = List.of(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
        List<Integer> eid = List.of(c.getId());
        if (isTeacherSeat(p)) {
            boolean res = nativeFn.get();
            recordTeacherBinaryV5(p, "order", "Put Card On Top", null, ev, eid, true, res);
            if (res) recordKnownTopCards(p, List.of(c), 0);
            return res;
        }
        Boolean pick = pickBinaryV5(p, "order", "Put Card On Top", null, ev, eid, true, true);
        boolean res = pick != null ? pick : nativeFn.get();
        if (res) recordKnownTopCards(p, List.of(c), 0);
        return res;
    }

    /** Group B Hook: orderSimultaneousSa (stack ordering of simultaneous triggers for combo sequencing!). */
    public static List<SpellAbility> orderSimultaneousSa(
        Player p, List<SpellAbility> activePlayerSAs, Supplier<List<SpellAbility>> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p) || activePlayerSAs == null || activePlayerSAs.size() < 2) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        int cap = Math.min(8, activePlayerSAs.size());
        List<SpellAbility> cands = new ArrayList<>(activePlayerSAs.subList(0, cap));
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        int[] candEntIds = new int[cap];
        for (int i = 0; i < cap; i++) {
            extraVecs.add(encodeModeForSeat(p, cands.get(i), cands.get(i)));
            int synthId = -(30000 + i);
            extraIds.add(synthId);
            candEntIds[i] = synthId;
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            List<SpellAbility> res = nativeFn.get();
            List<SpellAbility> seq = res != null ? res.subList(0, Math.min(cap, res.size())) : Collections.emptyList();
            recordTeacherArSequence(
                p, "order", "Order Simultaneous Triggers", null, cands, candEntIds, obs,
                seq, cap, cap, false, false, true, false);
            return res;
        }

        List<SpellAbility> ordered = runAutoregressivePointer(
            p, "order", "Order Simultaneous Triggers", null, cands, candEntIds, obs,
            cap, cap, false, false, true, false, true);
        if (ordered == null || ordered.size() < cap) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        List<SpellAbility> out = new ArrayList<>(ordered);
        for (int i = cap; i < activePlayerSAs.size(); i++) out.add(activePlayerSAs.get(i));
        return out;
    }

    // ---- GROUP C: Multi-Card Tutors/Discard/Sac/Destroy, Non-Sac Extra Costs, Convoke, Tax, Confirm, Piles ----

    /** Core single-card selector (V4 & V5 compatible). Returns null on Delegate. */
    private static Card pickSingleCardCore(Player p, CardCollectionView sourceList, SpellAbility sa, String title, boolean isNegative) {
        if (!acts(p) || sourceList == null || sourceList.size() < 2) {
            return null;
        }
        AlphaZeroNet curNet = netFor(p);
        if (curNet == null || !curNet.isV4()) {
            return null;
        }
        setActiveSeat(p);
        List<Card> cands = shortlistCards(p, sourceList, isNegative, 12);
        if (cands.size() < 2) {
            return null;
        }
        int cap = cands.size();

        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        for (Card c : cands) {
            extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
            extraIds.add(c.getId());
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        int aDim = actionDimFor(p);
        List<double[]> fs = new ArrayList<>(cap + 1);
        List<Double> offsets = new ArrayList<>(cap + 1);
        List<Integer> targetSeats = new ArrayList<>(cap + 1);
        List<Integer> targetEntities = new ArrayList<>(cap + 1);
        List<Integer> groupIds = new ArrayList<>(cap + 1);

        double[] fDel = new double[aDim];
        fDel[0] = 1.0;
        fDel[39] = 1.0;
        fs.add(fDel);
        offsets.add(0.0);
        targetSeats.add(-1);
        targetEntities.add(-1);
        groupIds.add(0);

        String effTitle = isNegative ? ("Discard/Sacrifice: " + (title == null ? "" : title)) : (title == null ? "" : title);
        for (int i = 0; i < cap; i++) {
            Card c = cands.get(i);
            double[] fc = new double[aDim];
            EdhFeatures.fillSubChoiceFeatures(p, c, sa, effTitle, obs, fc);
            fs.add(fc);
            offsets.add(0.0);
            targetSeats.add(EdhFeatures.targetSeatOf(p, c));
            targetEntities.add(obs.entityIndexOf(c));
            groupIds.add(i + 1);
        }

        subChoices++;
        int chosen = pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "choice");
        if (isReplayEnabled(p)) {
            List<String> labels = new ArrayList<>(cap + 1);
            List<String> srcCards = new ArrayList<>(cap + 1);
            labels.add("Delegate (Forge AI)");
            srcCards.add(null);
            for (Card c : cands) {
                registerReplayCard(c);
                labels.add(formatCardSummary(c));
                srcCards.add(c.getName());
            }
            logReplayDecision(p, "choice", effTitle.isBlank() ? "Card Choice" : effTitle, obs, labels, srcCards, null, chosen);
        }
        if (chosen <= 0 || chosen > cap) {
            subChoiceDelegated++;
            return null;
        }
        subChoiceAccepted++;
        return cands.get(chosen - 1);
    }

    private static String cardChoiceSig(Card c) {
        String zt = c.getZone() != null ? String.valueOf(c.getZone().getZoneType()) : "None";
        return c.getName() + "|" + zt + "|" + c.isTapped() + "|" + c.getNetPower() + "|" + c.getNetToughness();
    }

    private static void recordTeacherCardChoice(
        Player p, CardCollectionView sourceList, SpellAbility sa, String title, boolean isNegative, Card picked
    ) {
        if (sourceList == null || sourceList.size() < 2) return;
        List<Card> cands = shortlistCards(p, sourceList, isNegative, 12);
        if (cands.size() < 2) return;

        int chosenIdx = 0;
        if (picked != null) {
            for (int i = 0; i < cands.size(); i++) {
                if (cands.get(i).getId() == picked.getId()) {
                    chosenIdx = i + 1;
                    break;
                }
            }
            if (chosenIdx == 0) {
                String pSig = cardChoiceSig(picked);
                for (int i = 0; i < cands.size(); i++) {
                    if (cardChoiceSig(cands.get(i)).equals(pSig)) {
                        chosenIdx = i + 1;
                        break;
                    }
                }
            }
            if (chosenIdx == 0) {
                cands.set(cands.size() - 1, picked);
                chosenIdx = cands.size();
            }
        }

        int cap = cands.size();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        for (Card c : cands) {
            extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
            extraIds.add(c.getId());
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        int aDim = actionDimFor(p);
        List<double[]> fs = new ArrayList<>(cap + 1);
        List<Double> offsets = new ArrayList<>(cap + 1);
        List<Integer> targetSeats = new ArrayList<>(cap + 1);
        List<Integer> targetEntities = new ArrayList<>(cap + 1);
        List<Integer> groupIds = new ArrayList<>(cap + 1);

        double[] fDel = new double[aDim];
        fDel[0] = 1.0;
        fDel[39] = 1.0;
        fs.add(fDel);
        offsets.add(0.0);
        targetSeats.add(-1);
        targetEntities.add(-1);
        groupIds.add(0);

        String effTitle = isNegative ? ("Discard/Sacrifice: " + (title == null ? "" : title)) : (title == null ? "" : title);
        for (int i = 0; i < cap; i++) {
            Card c = cands.get(i);
            double[] fc = new double[aDim];
            EdhFeatures.fillSubChoiceFeatures(p, c, sa, effTitle, obs, fc);
            fs.add(fc);
            offsets.add(0.0);
            targetSeats.add(EdhFeatures.targetSeatOf(p, c));
            targetEntities.add(obs.entityIndexOf(c));
            groupIds.add(i + 1);
        }
        subChoices++;
        recordTeacherTrajectory(
            seatOf(p), p.getGame().getPhaseHandler().getTurn(), "choice",
            obs, fs, offsets, targetSeats, targetEntities, groupIds, chosenIdx);
    }

    /** Unified multi-card selector (min..max) covering single-card V4/V5 AND multi-card V5 autoregressive picks! */
    public static CardCollection chooseCardsMulti(
        Player p, CardCollectionView sourceList, SpellAbility sa, String title, int min, int max, boolean isNegative,
        Supplier<? extends CardCollectionView> nativeFn
    ) {
        if (min <= 1 && max == 1) {
            return chooseSingleCardDirected(p, sourceList, sa, title, isNegative, nativeFn);
        }
        if (!acts(p) || !isV5Mode(p) || sourceList == null || sourceList.size() < 2 || max <= 0) {
            CardCollectionView res = nativeFn.get();
            return res instanceof CardCollection cc ? cc : (res == null ? new CardCollection() : new CardCollection(res));
        }
        setActiveSeat(p);
        int effMin = Math.max(0, Math.min(min, sourceList.size()));
        int effMax = Math.min(6, Math.min(max, sourceList.size()));
        if (effMin >= sourceList.size()) {
            CardCollectionView res = nativeFn.get();
            return res instanceof CardCollection cc ? cc : (res == null ? new CardCollection() : new CardCollection(res));
        }

        List<Card> cands = shortlistCards(p, sourceList, isNegative, 14);
        if (cands.size() < Math.max(2, effMin)) {
            CardCollectionView res = nativeFn.get();
            return res instanceof CardCollection cc ? cc : (res == null ? new CardCollection() : new CardCollection(res));
        }
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cands.size());
        List<Integer> extraIds = new ArrayList<>(cands.size());
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            CardCollectionView res = nativeFn.get();
            List<Card> seq = new ArrayList<>();
            if (res != null) {
                for (Card c : res) seq.add(c);
            }
            recordTeacherArSequence(
                p, "choice", title, sa, cands, candEntIds, obs,
                seq, effMin, effMax, false, effMax > effMin, true, isNegative);
            return res instanceof CardCollection cc ? cc : (res == null ? new CardCollection() : new CardCollection(res));
        }

        List<Card> picked = runAutoregressivePointer(
            p, "choice", title, sa, cands, candEntIds, obs,
            effMin, effMax, false, effMax > effMin, true, isNegative, true);
        if (picked == null || picked.size() < effMin) {
            subChoiceDelegated++;
            CardCollectionView res = nativeFn.get();
            return res instanceof CardCollection cc ? cc : (res == null ? new CardCollection() : new CardCollection(res));
        }
        subChoiceAccepted++;
        return new CardCollection(picked);
    }

    /** Hook for chooseSingleCardForZoneChange — ALL Forge Library Tutors (Godo, Demonic Tutor, Rampant Growth, Cultivate, Fetchlands, etc.). */
    public static Card chooseSingleCardForZone(
        Player p, ZoneType destination, List<ZoneType> origin, SpellAbility sa,
        CardCollection fetchList, String selectPrompt, boolean isOptional, Supplier<Card> nativeFn
    ) {
        boolean isNegative = (destination == ZoneType.Exile) && (origin != null && !origin.contains(ZoneType.Library));
        if (isTeacherSeat(p)) {
            Card nativePick = nativeFn.get();
            recordTeacherCardChoice(p, fetchList, sa, "Tutor: " + (selectPrompt == null ? "" : selectPrompt), isNegative, nativePick);
            return nativePick;
        }
        Card picked = pickSingleCardCore(p, fetchList, sa, "Tutor: " + (selectPrompt == null ? "" : selectPrompt), isNegative);
        return picked != null ? picked : nativeFn.get();
    }

    /** Hook for chooseCardsForEffect (auto-detects positive vs negative from title; supports min..max in V5). */
    public static CardCollection chooseCardsForEffect(
        Player p, CardCollectionView sourceList, SpellAbility sa, String title, int min, int max, boolean isOptional,
        Supplier<CardCollectionView> nativeFn
    ) {
        String low = title == null ? "" : title.toLowerCase(Locale.ROOT);
        boolean isNegative = low.contains("discard") || low.contains("sacrifice")
            || low.contains("exile") || low.contains("destroy") || low.contains("lose");
        int effMin = isOptional ? 0 : min;
        return chooseCardsMulti(p, sourceList, sa, title, effMin, max, isNegative, nativeFn);
    }

    /** Legacy single-card alias kept for compatibility. */
    public static CardCollection chooseSingleCard(
        Player p, CardCollectionView sourceList, SpellAbility sa, String title, boolean isOptional,
        Supplier<CardCollectionView> nativeFn
    ) {
        return chooseCardsForEffect(p, sourceList, sa, title, isOptional ? 0 : 1, 1, isOptional, nativeFn);
    }

    /** Hook for single-card CardCollection choices with explicit positive/negative sign (Discard, Sacrifice, Destroy). */
    public static CardCollection chooseSingleCardDirected(
        Player p, CardCollectionView sourceList, SpellAbility sa, String title, boolean isNegative,
        Supplier<? extends CardCollectionView> nativeFn
    ) {
        if (isTeacherSeat(p)) {
            CardCollectionView res = nativeFn.get();
            Card nativePick = (res != null && res.size() == 1) ? res.get(0) : null;
            recordTeacherCardChoice(p, sourceList, sa, title, isNegative, nativePick);
            if (res instanceof CardCollection cc) return cc;
            return res == null ? new CardCollection() : new CardCollection(res);
        }
        Card picked = pickSingleCardCore(p, sourceList, sa, title, isNegative);
        if (picked != null) {
            return new CardCollection(picked);
        }
        CardCollectionView fallback = nativeFn.get();
        if (fallback instanceof CardCollection cc) return cc;
        return fallback == null ? new CardCollection() : new CardCollection(fallback);
    }

    /** Group C Hook: AiCostDecision.visit(CostExile) — Force of Will / Chrome Mox / Underworld Breach Escape / Delve-like exile costs! */
    public static CardCollection consumeDirectedExileCost(Player player, SpellAbility ability, CostExile cost) {
        if (!acts(player) || !isV5Mode(player) || ability == null || cost == null) return null;
        SpellAbility armed = pendingExtraCostSa.get(player.getGame());
        if (armed == null || (armed != ability && armed.getHostCard() != ability.getHostCard())) return null;
        String type = cost.getType();
        if (cost.payCostFromSource() || "All".equals(type) || type.contains("FromTopGrave") || type.contains("+withTotalCMCGE")) {
            return null;
        }
        if (cost.getFrom() == null || cost.getFrom().isEmpty() || cost.getFrom().contains(ZoneType.Library) || cost.zoneRestriction == 0) {
            return null;
        }
        int amt = cost.getAbilityAmount(ability);
        if (amt <= 0 || amt > 6) return null;
        CardCollectionView valid = CardLists.getValidCards(
            player.getCardsIn(cost.getFrom()), type.split(";"), player, ability.getHostCard(), ability);
        if (valid.size() <= amt) return null; // No real choice
        List<Card> cands = shortlistCards(player, valid, true, 12);
        if (cands.size() <= amt) return null;

        Combat combat = player.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(player, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cands.size());
        List<Integer> extraIds = new ArrayList<>(cands.size());
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(player, c, zoneCodeOf(player, c), combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
        if (isTeacherSeat(player)) return null; // Let Forge pick in teacher mode (cost dry-run safe)
        List<Card> picked = runAutoregressivePointer(
            player, "cost", "Exile Extra Cost", ability, cands, candEntIds, obs,
            amt, amt, false, false, true, true, true);
        if (picked == null || picked.size() != amt) {
            subChoiceDelegated++;
            return null;
        }
        subChoiceAccepted++;
        return new CardCollection(picked);
    }

    /** Group C Hook: AiCostDecision.visit(CostDiscard) — Mox Diamond / Pitch / Discard extra costs! */
    public static CardCollection consumeDirectedDiscardCost(Player player, SpellAbility ability, CostDiscard cost) {
        if (!acts(player) || !isV5Mode(player) || ability == null || cost == null) return null;
        SpellAbility armed = pendingExtraCostSa.get(player.getGame());
        if (armed == null || (armed != ability && armed.getHostCard() != ability.getHostCard())) return null;
        String type = cost.getType();
        if (cost.payCostFromSource() || "LastDrawn".equals(type) || "Hand".equals(type) || "Random".equals(type)
            || type.contains("WithSameName") || type.contains("+WithDifferentNames")) {
            return null;
        }
        int amt = cost.getAbilityAmount(ability);
        if (amt <= 0 || amt > 6) return null;
        CardCollectionView valid = CardLists.getValidCards(
            player.getCardsIn(ZoneType.Hand), type.split(";"), player, ability.getHostCard(), ability);
        if (valid.size() <= amt) return null;
        List<Card> cands = shortlistCards(player, valid, true, 12);
        if (cands.size() <= amt) return null;
        if (isTeacherSeat(player)) return null;

        Combat combat = player.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(player, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cands.size());
        List<Integer> extraIds = new ArrayList<>(cands.size());
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(player, c, EdhFeatures.ZONE_OWN_HAND, combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);
        List<Card> picked = runAutoregressivePointer(
            player, "cost", "Discard Extra Cost", ability, cands, candEntIds, obs,
            amt, amt, false, false, true, true, true);
        if (picked == null || picked.size() != amt) {
            subChoiceDelegated++;
            return null;
        }
        subChoiceAccepted++;
        return new CardCollection(picked);
    }

    /** Group C Hook: chooseCardsForConvokeOrImprovise (Chord of Calling, Whir of Invention, March of the Multitudes). */
    public static Map<Card, ManaCostShard> chooseCardsForConvokeOrImprovise(
        Player p, SpellAbility sa, ManaCost manaCost, CardCollectionView untappedCards,
        boolean artifacts, boolean creatures, Integer maxReduction, Supplier<Map<Card, ManaCostShard>> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p) || untappedCards == null || untappedCards.size() < 2 || manaCost == null) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        CardCollection nonManaUntapped = CardLists.filter(untappedCards, c -> c.getManaAbilities().isEmpty());
        if (nonManaUntapped.size() < 2) return nativeFn.get();
        int maxCap = Math.min(6, Math.min(nonManaUntapped.size(), maxReduction != null ? maxReduction : manaCost.getCMC()));
        if (maxCap <= 0) return nativeFn.get();

        List<Card> cands = shortlistCards(p, nonManaUntapped, true, 12);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cands.size());
        List<Integer> extraIds = new ArrayList<>(cands.size());
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            Card c = cands.get(i);
            extraVecs.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_BATTLEFIELD, combat));
            extraIds.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        if (isTeacherSeat(p)) {
            Map<Card, ManaCostShard> res = nativeFn.get();
            List<Card> seq = res != null ? new ArrayList<>(res.keySet()) : Collections.emptyList();
            recordTeacherArSequence(
                p, "cost", "Convoke/Improvise", sa, cands, candEntIds, obs,
                seq, 0, maxCap, false, true, true, false);
            return res;
        }

        List<Card> picked = runAutoregressivePointer(
            p, "cost", "Convoke/Improvise", sa, cands, candEntIds, obs,
            0, maxCap, false, true, true, false, true);
        if (picked == null) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        if (picked.isEmpty()) return Collections.emptyMap();
        return ComputerUtilMana.getConvokeOrImproviseFromList(manaCost, new CardCollection(picked), artifacts, creatures);
    }

    /** Group C Hook: payCostToPreventEffect (Rhystic Study, Smothering Tithe, Mystic Remora, Esper Sentinel, Ward, Spell Pierce!). */
    public static boolean payCostToPreventEffect(
        Player p, Cost cost, SpellAbility sa, boolean alreadyPaid, FCollectionView<Player> allPayers, Supplier<Boolean> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p) || alreadyPaid || cost == null || !cost.canPay(sa, p, true)) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        if (isTeacherSeat(p)) {
            boolean res = nativeFn.get();
            recordTeacherBinaryV5(p, "tax", "Pay Tax To Prevent", sa, null, null, true, res);
            return res;
        }
        Boolean pick = pickBinaryV5(p, "tax", "Pay Tax To Prevent", sa, null, null, true, true);
        return pick != null ? pick : nativeFn.get();
    }

    /** Group C Hook: confirmTrigger (Optional may-triggers: Rhystic Study, Smothering Tithe, Esper Sentinel, etc.). */
    public static boolean confirmTrigger(Player p, WrappedAbility sa, Supplier<Boolean> nativeFn) {
        if (!acts(p) || !isV5Mode(p) || sa == null) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        if (isTeacherSeat(p)) {
            boolean res = nativeFn.get();
            recordTeacherBinaryV5(p, "confirm", "Confirm Optional Trigger", sa, null, null, true, res);
            return res;
        }
        Boolean pick = pickBinaryV5(p, "confirm", "Confirm Optional Trigger", sa, null, null, true, true);
        return pick != null ? pick : nativeFn.get();
    }

    /** Group C Hook: chooseCardsPile (Fact or Fiction, Sphinx of Uthuun, etc.). */
    public static boolean chooseCardsPile(
        Player p, SpellAbility sa, CardCollectionView pile1, CardCollectionView pile2, String faceUp, Supplier<Boolean> nativeFn
    ) {
        if (!acts(p) || !isV5Mode(p)) return nativeFn.get();
        setActiveSeat(p);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> ev = new ArrayList<>();
        List<Integer> eid = new ArrayList<>();
        if (pile1 != null) {
            for (Card c : pile1) {
                ev.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_LIBRARY_TUTOR, combat, true));
                eid.add(c.getId());
            }
        }
        if (pile2 != null) {
            for (Card c : pile2) {
                ev.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_LIBRARY_TUTOR, combat, false));
                eid.add(c.getId());
            }
        }
        if (isTeacherSeat(p)) {
            boolean res = nativeFn.get();
            recordTeacherBinaryV5(p, "choice", "Choose Pile 1 vs Pile 2", sa, ev, eid, true, res);
            return res;
        }
        Boolean pick = pickBinaryV5(p, "choice", "Choose Pile 1 vs Pile 2", sa, ev, eid, true, true);
        return pick != null ? pick : nativeFn.get();
    }

    // ---- GROUP D: Learned Mulligan & London Tuck (V5 only, controlled by -Daz.mulligan.learned=true) ----

    /** Group D Hook: mulliganKeepHand (records opening hand audit + V5 learned keep/mulligan decision). */
    public static boolean mulliganKeepHand(Player p, Player firstPlayer, int cardsToReturn, Supplier<Boolean> nativeFn) {
        opening(p);
        if (!LEARNED_MULLIGAN || !acts(p) || !isV5Mode(p)) {
            return nativeFn.get();
        }
        CardCollectionView hand = p.getCardsIn(ZoneType.Hand);
        if (hand == null || hand.size() - Math.max(0, cardsToReturn) <= 4) {
            return true; // Safety cap: never mulligan below 4 cards
        }
        setActiveSeat(p);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> ev = new ArrayList<>(hand.size());
        List<Integer> eid = new ArrayList<>(hand.size());
        for (Card c : hand) {
            ev.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_OWN_HAND, combat));
            eid.add(c.getId());
        }
        if (isTeacherSeat(p)) {
            boolean keep = V5TacticalTeacher.mulliganKeep(p, hand, cardsToReturn);
            recordTeacherBinaryV5(p, "mulligan", "Keep Opening Hand", null, ev, eid, false, keep);
            return keep;
        }
        Boolean pick = pickBinaryV5(p, "mulligan", "Keep Opening Hand", null, ev, eid, false, true);
        return pick != null ? pick : nativeFn.get();
    }

    /** Group D Hook: tuckCardsViaMulligan (London Mulligan bottom-deck selection). */
    public static CardCollectionView tuckCardsViaMulligan(
        Player p, CardCollectionView hand, int cardsToReturn, Supplier<CardCollectionView> nativeFn
    ) {
        if (!LEARNED_MULLIGAN || !acts(p) || !isV5Mode(p) || hand == null || cardsToReturn <= 0 || hand.size() <= cardsToReturn) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        List<Card> cands = new ArrayList<>(hand.size());
        for (Card c : hand) cands.add(c);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> ev = new ArrayList<>(cands.size());
        List<Integer> eid = new ArrayList<>(cands.size());
        int[] candEntIds = new int[cands.size()];
        for (int i = 0; i < cands.size(); i++) {
            Card c = cands.get(i);
            ev.add(encodeCardForSeat(p, c, EdhFeatures.ZONE_OWN_HAND, combat));
            eid.add(c.getId());
            candEntIds[i] = c.getId();
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, ev, eid);

        if (isTeacherSeat(p)) {
            CardCollection tucked = V5TacticalTeacher.tuckMulliganCards(p, hand, cardsToReturn);
            recordTeacherArSequence(
                p, "mulligan", "London Mulligan Tuck", null, cands, candEntIds, obs,
                new ArrayList<>(tucked), cardsToReturn, cardsToReturn, false, false, false, true);
            return tucked;
        }
        List<Card> picked = runAutoregressivePointer(
            p, "mulligan", "London Mulligan Tuck", null, cands, candEntIds, obs,
            cardsToReturn, cardsToReturn, false, false, false, true, true);
        if (picked == null || picked.size() < cardsToReturn) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        return new CardCollection(picked);
    }

    /** Hook for chooseSingleEntityForEffect (single permanent or player choice during resolution). */
    public static <T extends GameEntity> T chooseSingleEntity(
        Player p, FCollectionView<T> optionList, SpellAbility sa, String title, boolean isOptional,
        Supplier<T> nativeFn
    ) {
        if (!acts(p) || optionList == null || optionList.size() < 2) {
            return nativeFn.get();
        }
        boolean teacher = isTeacherSeat(p);
        AlphaZeroNet curNet = teacher ? null : netFor(p);
        if (!teacher && (curNet == null || !curNet.isV4())) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        T teacherPick = teacher ? nativeFn.get() : null;

        List<T> cands = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (T e : optionList) {
            String sig = e instanceof Card c ? ("c:" + c.getName() + "|" + c.isTapped() + "|" + c.getNetPower()) : ("e:" + e.getId());
            if (seen.add(sig)) cands.add(e);
            if (cands.size() >= 12) break;
        }
        if (cands.size() < 2) return teacher ? teacherPick : nativeFn.get();

        int teacherIdx = 0;
        if (teacher && teacherPick != null) {
            for (int i = 0; i < cands.size(); i++) {
                if (cands.get(i).getId() == teacherPick.getId()) {
                    teacherIdx = i + 1;
                    break;
                }
            }
            if (teacherIdx == 0 && teacherPick instanceof Card pc) {
                String pSig = "c:" + pc.getName() + "|" + pc.isTapped() + "|" + pc.getNetPower();
                for (int i = 0; i < cands.size(); i++) {
                    if (cands.get(i) instanceof Card cc && ("c:" + cc.getName() + "|" + cc.isTapped() + "|" + cc.getNetPower()).equals(pSig)) {
                        teacherIdx = i + 1;
                        break;
                    }
                }
            }
            if (teacherIdx == 0) {
                cands.set(cands.size() - 1, teacherPick);
                teacherIdx = cands.size();
            }
        }

        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        Combat combat = p.getGame().getPhaseHandler().getCombat();
        List<double[]> extraVecs = new ArrayList<>();
        List<Integer> extraIds = new ArrayList<>();
        for (T e : cands) {
            if (e instanceof Card c) {
                extraVecs.add(encodeCardForSeat(p, c, zoneCodeOf(p, c), combat));
                extraIds.add(c.getId());
            }
        }
        EdhFeatures.Observation obs = extraVecs.isEmpty() ? baseObs : EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        int cap = cands.size();
        int aDim = actionDimFor(p);
        List<double[]> fs = new ArrayList<>(cap + 1);
        List<Double> offsets = new ArrayList<>(cap + 1);
        List<Integer> targetSeats = new ArrayList<>(cap + 1);
        List<Integer> targetEntities = new ArrayList<>(cap + 1);
        List<Integer> groupIds = new ArrayList<>(cap + 1);

        double[] fDel = new double[aDim];
        fDel[0] = 1.0;
        fDel[39] = 1.0;
        fs.add(fDel);
        offsets.add(0.0);
        targetSeats.add(-1);
        targetEntities.add(-1);
        groupIds.add(0);

        for (int i = 0; i < cap; i++) {
            T e = cands.get(i);
            double[] fc = new double[aDim];
            EdhFeatures.fillSubChoiceFeatures(p, e, sa, title, obs, fc);
            fs.add(fc);
            offsets.add(0.0);
            targetSeats.add(EdhFeatures.targetSeatOf(p, e));
            targetEntities.add(obs.entityIndexOf(e));
            groupIds.add(i + 1);
        }

        subChoices++;
        if (teacher) {
            recordTeacherTrajectory(
                seatOf(p), p.getGame().getPhaseHandler().getTurn(), "choice",
                obs, fs, offsets, targetSeats, targetEntities, groupIds, teacherIdx);
            return teacherPick;
        }
        int chosen = pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "choice");
        if (isReplayEnabled(p)) {
            List<String> labels = new ArrayList<>(cap + 1);
            labels.add("Delegate (Forge AI)");
            for (T e : cands) {
                labels.add(e instanceof Card c ? formatCardSummary(c) : ("Seat " + seatOf((Player) e) + " (" + deckName(seatOf((Player) e)) + ")"));
            }
            logReplayDecision(p, "choice", (title == null || title.isBlank()) ? "Choose Entity" : title, obs, labels, chosen);
        }
        if (chosen <= 0 || chosen > cap) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        return cands.get(chosen - 1);
    }

    /** Legacy V4 single-mode hook (min==1 && num==1); V5 routes through chooseModesForAbility. */
    public static List<AbilitySub> chooseSingleMode(
        Player p, SpellAbility sa, List<AbilitySub> possible, Supplier<List<AbilitySub>> nativeFn
    ) {
        if (!acts(p) || possible == null || possible.size() < 2) {
            return nativeFn.get();
        }
        boolean teacher = isTeacherSeat(p);
        AlphaZeroNet curNet = teacher ? null : netFor(p);
        if (!teacher && (curNet == null || !curNet.isV4())) {
            return nativeFn.get();
        }
        setActiveSeat(p);
        List<AbilitySub> teacherRes = teacher ? nativeFn.get() : null;
        int cap = Math.min(8, possible.size());
        EdhFeatures.Observation baseObs = encodeForSeat(p, 1.5);
        List<double[]> extraVecs = new ArrayList<>(cap);
        List<Integer> extraIds = new ArrayList<>(cap);
        for (int i = 0; i < cap; i++) {
            extraVecs.add(encodeModeForSeat(p, sa, possible.get(i)));
            extraIds.add(-(20000 + i));
        }
        EdhFeatures.Observation obs = EdhFeatures.withCandidateEntities(baseObs, extraVecs, extraIds);

        int aDim = actionDimFor(p);
        List<double[]> fs = new ArrayList<>(cap + 1);
        List<Double> offsets = new ArrayList<>(cap + 1);
        List<Integer> targetSeats = new ArrayList<>(cap + 1);
        List<Integer> targetEntities = new ArrayList<>(cap + 1);
        List<Integer> groupIds = new ArrayList<>(cap + 1);

        double[] fDel = new double[aDim];
        fDel[0] = 1.0;
        fDel[39] = 1.0;
        fs.add(fDel);
        offsets.add(0.0);
        targetSeats.add(-1);
        targetEntities.add(-1);
        groupIds.add(0);

        for (int i = 0; i < cap; i++) {
            AbilitySub m = possible.get(i);
            double[] fc = new double[aDim];
            EdhFeatures.fillSubChoiceFeatures(p, m, sa, "Choose mode", obs, fc);
            fs.add(fc);
            offsets.add(0.0);
            targetSeats.add(-1);
            targetEntities.add(findSynthEntityIdx(obs, -(20000 + i)));
            groupIds.add(i + 1);
        }

        subChoices++;
        if (teacher) {
            int tIdx = 0;
            if (teacherRes != null && !teacherRes.isEmpty() && teacherRes.get(0) != null) {
                AbilitySub tp = teacherRes.get(0);
                for (int i = 0; i < cap; i++) {
                    if (possible.get(i) == tp || Objects.equals(possible.get(i).getDescription(), tp.getDescription())) {
                        tIdx = i + 1;
                        break;
                    }
                }
            }
            recordTeacherTrajectory(
                seatOf(p), p.getGame().getPhaseHandler().getTurn(), "choice",
                obs, fs, offsets, targetSeats, targetEntities, groupIds, tIdx);
            return teacherRes;
        }
        int chosen = pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "choice");
        if (isReplayEnabled(p)) {
            List<String> labels = new ArrayList<>(cap + 1);
            labels.add("Delegate (Forge AI)");
            for (int i = 0; i < cap; i++) {
                String desc = possible.get(i).getDescription();
                if (desc == null || desc.isBlank()) desc = "Mode " + (i + 1);
                if (desc.length() > 90) desc = desc.substring(0, 87) + "...";
                labels.add(desc);
            }
            String hostName = (sa != null && sa.getHostCard() != null) ? sa.getHostCard().getName() : "Modal Spell";
            logReplayDecision(p, "choice", "Choose Mode: " + hostName, obs, labels, chosen);
        }
        if (chosen <= 0 || chosen > cap) {
            subChoiceDelegated++;
            return nativeFn.get();
        }
        subChoiceAccepted++;
        return Collections.singletonList(possible.get(chosen - 1));
    }

    private static int zoneCodeOf(Player p, Card c) {
        if (c.isInZone(ZoneType.Battlefield)) return EdhFeatures.ZONE_BATTLEFIELD;
        if (c.isInZone(ZoneType.Hand) && c.getController() == p) return EdhFeatures.ZONE_OWN_HAND;
        if (c.isInZone(ZoneType.Stack)) return EdhFeatures.ZONE_STACK;
        if (c.isInZone(ZoneType.Command)) return EdhFeatures.ZONE_COMMAND;
        if (c.isInZone(ZoneType.Graveyard)) return EdhFeatures.ZONE_GRAVEYARD;
        return EdhFeatures.ZONE_LIBRARY_TUTOR;
    }

    public static int pickPolicyOnly(
        Player p, EdhFeatures.Observation obs, List<double[]> fs, List<Double> offsets,
        List<Integer> targetSeats, List<Integer> groupIds, String surface
    ) {
        return pickPolicyOnly(p, obs, fs, offsets, targetSeats, null, groupIds, surface);
    }

    public static int pickPolicyOnly(
        Player p, EdhFeatures.Observation obs, List<double[]> fs, List<Double> offsets,
        List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds, String surface
    ) {
        setActiveSeat(p);
        int actorSeat = seatOf(p);
        AlphaZeroNet curNet = netFor(p);
        AlphaZeroNet.EncodedObs enc = curNet.encodeObservation(obs);
        double nnV = curNet.valueFromEncoded(enc);
        double[] logits = curNet.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        boolean isSubSurface = !"priority".equals(surface) && !"attack".equals(surface) && !"block".equals(surface);
        double[] effLogits = isSubSurface ? logits : applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueProbs = curNet.isV3()
            ? AlphaZeroNet.expProbs(AlphaZeroNet.hierarchicalLogSoftmax(logits, groupIds))
            : AlphaZeroNet.softmax(logits);
        double[] sampleProbs = (effLogits == logits)
            ? trueProbs
            : (curNet.isV3()
                ? AlphaZeroNet.expProbs(AlphaZeroNet.hierarchicalLogSoftmax(effLogits, groupIds))
                : AlphaZeroNet.softmax(effLogits));
        int chosen = (isGreedySeat(actorSeat) || (SUB_SURFACE_GREEDY && isSubSurface)) ? argmax(trueProbs) : sampleCategorical(sampleProbs);
        recordTrajectory(
            actorSeat, p.getGame().getPhaseHandler().getTurn(), surface, obs, fs, offsets,
            targetSeats, targetEntities, groupIds, null, trueProbs, nnV, nnV, chosen, false, false);
        return chosen;
    }

    /** V8: Fast policy-only selection reusing already computed prior probabilities & value (zero duplicate ONNX pass). */
    public static int pickPolicyOnlyPrecomputed(
        Player p, EdhFeatures.Observation obs, List<double[]> fs, List<Double> offsets,
        List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds,
        String surface, double[] trueProbs, double[] sampleProbs, double nnV
    ) {
        int actorSeat = seatOf(p);
        int chosen = isGreedySeat(actorSeat) ? argmax(trueProbs) : sampleCategorical(sampleProbs);
        recordTrajectory(
            actorSeat, p.getGame().getPhaseHandler().getTurn(), surface, obs, fs, offsets,
            targetSeats, targetEntities, groupIds, null, trueProbs, nnV, nnV, chosen, false, false);
        return chosen;
    }

    public static void recordTeacherTrajectory(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds, int chosen
    ) {
        recordTrajectory(
            actorSeat, turn, surface, obs, actions, offsets, targetSeats, targetEntities, groupIds,
            null, null, 0.0, 0.0, chosen, false, true);
    }

    public static void recordTeacherTrajectoryWithAr(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds,
        int chosen, List<Map<String, Object>> arSteps
    ) {
        recordTrajectoryWithAr(
            actorSeat, turn, surface, obs, actions, offsets, targetSeats, targetEntities, groupIds,
            null, null, 0.0, 0.0, chosen, false, true, arSteps);
    }

    /** V9: Attach winning combat AR supervision steps onto the most recently recorded pending row for `actorSeat`. */
    public static synchronized void attachPendingArSteps(int actorSeat, List<Map<String, Object>> arSteps) {
        if (actorSeat < 0 || actorSeat >= 4 || arSteps == null || arSteps.isEmpty()) return;
        Map<String, Object> pending = pendingTrajRow[actorSeat];
        if (pending != null) {
            pending.put("ar_steps", arSteps);
        }
    }

    public static void recordTrajectory(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> groupIds,
        double[] mctsPi, double[] priorPi, double mctsQ, double nnV, int chosen, boolean searched
    ) {
        recordTrajectory(actorSeat, turn, surface, obs, actions, offsets, targetSeats, null, groupIds, mctsPi, priorPi, mctsQ, nnV, chosen, searched, false);
    }

    public static void recordTrajectory(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds,
        double[] mctsPi, double[] priorPi, double mctsQ, double nnV, int chosen, boolean searched
    ) {
        recordTrajectory(actorSeat, turn, surface, obs, actions, offsets, targetSeats, targetEntities, groupIds, mctsPi, priorPi, mctsQ, nnV, chosen, searched, false);
    }

    public static void recordTrajectory(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds,
        double[] mctsPi, double[] priorPi, double mctsQ, double nnV, int chosen, boolean searched, boolean isTeacher
    ) {
        recordTrajectoryWithAr(
            actorSeat, turn, surface, obs, actions, offsets, targetSeats, targetEntities, groupIds,
            mctsPi, priorPi, mctsQ, nnV, chosen, searched, isTeacher, null);
    }

    private static synchronized void flushAllPendingTrajRows() {
        for (int s = 0; s < 4; s++) {
            Map<String, Object> prev = pendingTrajRow[s];
            if (prev != null && trajOut != null) {
                if (isV5Seat(s)) {
                    double[] endSnap = lastPlayerRef[s] != null ? EdhFeatures.extractDeltaSnapshot(lastPlayerRef[s]) : pendingDeltaSnap[s];
                    prev.put("state_delta", roundArray(EdhFeatures.computeStateDelta(pendingDeltaSnap[s], endSnap)));
                }
                trajOut.println(JSON.toJson(prev));
            }
            pendingTrajRow[s] = null;
            pendingDeltaSnap[s] = null;
        }
    }

    private static synchronized void recordTrajectoryWithAr(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<double[]> actions,
        List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities, List<Integer> groupIds,
        double[] mctsPi, double[] priorPi, double mctsQ, double nnV, int chosen, boolean searched,
        boolean isTeacher, List<Map<String, Object>> arSteps
    ) {
        int decIdx = decisions++;
        if (replayOut != null && !isTeacher) {
            lastReplayPriorPi = priorPi;
            lastReplayMctsPi = mctsPi;
            lastReplayMctsQ = mctsQ;
            lastReplayNnV = nnV;
            lastReplaySearched = searched;
        }
        if (trajOut == null || actorSeat < 0 || actorSeat >= 4 || !seatRecordTraj[actorSeat]) return;

        boolean v5 = isV5Seat(actorSeat);
        boolean v9 = isV9Seat(actorSeat);
        double[] curSnap = (v5 && lastPlayerRef[actorSeat] != null)
            ? EdhFeatures.extractDeltaSnapshot(lastPlayerRef[actorSeat])
            : null;

        // Cardsformer post-action state-delta backfilling: flush previous pending row for this seat with delta(prev -> now)
        if (pendingTrajRow[actorSeat] != null) {
            if (v5 && pendingDeltaSnap[actorSeat] != null && curSnap != null) {
                pendingTrajRow[actorSeat].put("state_delta", roundArray(EdhFeatures.computeStateDelta(pendingDeltaSnap[actorSeat], curSnap)));
            }
            trajOut.println(JSON.toJson(pendingTrajRow[actorSeat]));
            pendingTrajRow[actorSeat] = null;
            pendingDeltaSnap[actorSeat] = null;
        }

        int targetActionDim = v9 ? EdhFeatures.V9_ACTION_DIM : (v5 ? EdhFeatures.V5_ACTION_DIM : EdhFeatures.ACTION_DIM);
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("game_id", gameId);
        row.put("seat", actorSeat);
        row.put("decision", decIdx);
        row.put("turn", turn);
        row.put("surface", surface);
        row.put("state", roundArray(obs.globalState));
        row.put("opponents", roundMatrix(obs.opponents));
        row.put("seat_alive", obs.seatAlive);
        if (obs.selfDeck != null && obs.selfDeck.length > 0) {
            row.put("self_deck", roundArray(obs.selfDeck));
        }
        if (obs.entities != null && obs.entities.length > 0) {
            row.put("entities", roundMatrix4(obs.entities));
        }
        List<double[]> roundedActions = new ArrayList<>(actions.size());
        for (double[] a : actions) {
            if (a.length > targetActionDim) {
                roundedActions.add(roundArray(Arrays.copyOf(a, targetActionDim)));
            } else {
                roundedActions.add(roundArray(a));
            }
        }
        row.put("actions", roundedActions);
        row.put("offsets", offsets);
        row.put("target_seats", targetSeats);
        if (targetEntities != null) {
            row.put("target_entities", targetEntities);
        }
        row.put("group_ids", groupIds);
        row.put("mcts_pi", mctsPi != null ? roundArray(mctsPi) : null);
        row.put("prior_pi", priorPi != null ? roundArray(priorPi) : null);
        row.put("mcts_q", roundVal(mctsQ));
        row.put("nn_v", roundVal(nnV));
        row.put("chosen", chosen);
        row.put("searched", searched);
        if (isTeacher) {
            row.put("teacher", true);
        }
        if (arSteps != null && !arSteps.isEmpty()) {
            row.put("ar_steps", arSteps);
        }
        if (v5 && lastPlayerRef[actorSeat] != null) {
            int bDim = v9 ? EdhFeatures.V9_BELIEF_DIM : (isV8Seat(actorSeat) ? EdhFeatures.V8_BELIEF_DIM : EdhFeatures.V7_BELIEF_DIM);
            row.put("opp_belief", EdhFeatures.encodeOppBeliefTargets(lastPlayerRef[actorSeat], bDim));
            if (v9) {
                row.put("opp_deck_target", roundMatrix4(EdhFeatures.encodeOppDeckProfileTargets(lastPlayerRef[actorSeat])));
                row.put("opp_hand_sem_target", roundMatrix4(EdhFeatures.encodeOppHandSemTargets(lastPlayerRef[actorSeat])));
                row.put("opp_oracle_priv", roundMatrix4(EdhFeatures.encodeOppOraclePrivTargets(lastPlayerRef[actorSeat])));
            }
        }

        if (v5 && curSnap != null) {
            pendingTrajRow[actorSeat] = row;
            pendingDeltaSnap[actorSeat] = curSnap;
        } else {
            trajOut.println(JSON.toJson(row));
        }
    }

    // ---- Zero-Overhead Visual Replay Trace Logger (active ONLY when -Daz.replayLog is set) ----

    private static String deckName(int seatIdx) {
        if (pod != null && seatIdx >= 0 && seatIdx < pod.length && pod[seatIdx] != null) {
            String d = pod[seatIdx];
            return d.endsWith(".dck") ? d.substring(0, d.length() - 4) : d;
        }
        return "Seat " + seatIdx;
    }

    private static String formatCardSummary(Card c) {
        if (c == null) return "?";
        StringBuilder sb = new StringBuilder(c.getName());
        ManaCost mc = c.getManaCost();
        if (mc != null && !mc.isNoCost() && !c.isLand()) {
            sb.append(" ").append(mc.getShortString());
        }
        if (c.isCreature()) {
            sb.append(" (").append(c.getNetPower()).append("/").append(c.getNetToughness()).append(")");
        } else if (c.isPlaneswalker()) {
            sb.append(" (PW L").append(c.getCurrentLoyalty()).append(")");
        }
        return sb.toString();
    }

    private static String formatMoveLabel(Player p, Move m, int idx) {
        if (idx == 0) return "Delegate (Forge AI)";
        if (idx == 1) return "Pass Priority";
        if (m == null || m.sa == null) return "Action #" + idx;
        Card host = m.sa.getHostCard();
        String hostStr = host != null ? formatCardSummary(host) : "Ability";
        StringBuilder sb = new StringBuilder();
        if (m.sa.isLandAbility()) {
            sb.append("Play Land: ").append(host != null ? host.getName() : "Land");
        } else if (m.sa.isSpell()) {
            sb.append("Cast ").append(hostStr);
        } else if (m.sa.isEquip()) {
            sb.append("Equip ").append(host != null ? host.getName() : "Equipment");
        } else {
            sb.append("Activate ").append(host != null ? host.getName() : "Ability");
            String desc = m.sa.getParamOrDefault("SpellDescription", "");
            if (!desc.isBlank()) {
                if (desc.length() > 48) desc = desc.substring(0, 45) + "...";
                sb.append(" [").append(desc).append("]");
            }
        }
        if (m.xValue > 0) sb.append(" (X=").append(m.xValue).append(")");
        if (m.sacCard != null) sb.append(" [Sac: ").append(m.sacCard.getName()).append("]");
        if (m.target != null) {
            sb.append(" -> ");
            if (m.target instanceof Player tp) {
                int ts = seatOf(tp);
                sb.append("S").append(ts).append(" ").append(deckName(ts)).append(" (").append(tp.getLife()).append(" life)");
            } else if (m.target instanceof Card tc) {
                Player ctrl = tc.getController();
                int cs = ctrl != null ? seatOf(ctrl) : -1;
                if (cs >= 0) sb.append("S").append(cs).append("'s ");
                sb.append(formatCardSummary(tc));
            } else if (m.target instanceof SpellAbility tsa && tsa.getHostCard() != null) {
                sb.append("Stack: ").append(tsa.getHostCard().getName());
            } else {
                sb.append(m.target);
            }
        }
        return sb.toString();
    }

    private static String cardColors(Card c) {
        if (c == null) return "C";
        var col = c.getColor();
        if (col == null) return c.isLand() ? "L" : "C";
        StringBuilder sb = new StringBuilder();
        if (col.hasWhite()) sb.append('W');
        if (col.hasBlue()) sb.append('U');
        if (col.hasBlack()) sb.append('B');
        if (col.hasRed()) sb.append('R');
        if (col.hasGreen()) sb.append('G');
        if (sb.length() == 0) return c.isLand() ? "L" : "C";
        return sb.toString();
    }

    private static void registerReplayCard(Card c) {
        if (replayOut == null || c == null) return;
        String name = c.getName();
        if (name == null || name.isBlank() || replayCardDb.containsKey(name)) return;
        Map<String, Object> info = new LinkedHashMap<>();
        ManaCost mc = c.getManaCost();
        info.put("mana", (mc != null && !mc.isNoCost()) ? mc.getShortString() : "");
        info.put("colors", cardColors(c));
        info.put("type_line", c.getType() != null ? c.getType().toString() : "");
        String oracle = c.getOracleText();
        if (oracle != null && oracle.length() > 360) oracle = oracle.substring(0, 357) + "...";
        info.put("oracle", oracle != null ? oracle : "");
        if (c.isCreature()) {
            info.put("pt", c.getNetPower() + "/" + c.getNetToughness());
        } else if (c.isPlaneswalker()) {
            info.put("loyalty", c.getCurrentLoyalty());
        }
        replayCardDb.put(name, info);
    }

    private static Map<String, Object> makeArrow(int fromSeat, String fromCard, int toSeat, String toCard, String kind) {
        Map<String, Object> a = new LinkedHashMap<>();
        a.put("from_seat", fromSeat);
        if (fromCard != null) a.put("from_card", fromCard);
        a.put("to_seat", toSeat);
        if (toCard != null) a.put("to_card", toCard);
        a.put("kind", kind);
        return a;
    }

    public static void logReplayPriority(Player p, EdhFeatures.Observation obs, List<Move> menu, int chosen) {
        if (!isReplayEnabled(p)) return;
        int actorSeat = seatOf(p);
        List<String> labels = new ArrayList<>(menu.size());
        List<String> sourceCards = new ArrayList<>(menu.size());
        List<List<Map<String, Object>>> optArrows = new ArrayList<>(menu.size());
        for (int i = 0; i < menu.size(); i++) {
            Move m = menu.get(i);
            labels.add(formatMoveLabel(p, m, i));
            String srcName = (i >= 2 && m != null && m.sa != null && m.sa.getHostCard() != null)
                ? m.sa.getHostCard().getName()
                : null;
            if (i >= 2 && m != null && m.sa != null && m.sa.getHostCard() != null) {
                registerReplayCard(m.sa.getHostCard());
            }
            sourceCards.add(srcName);
            List<Map<String, Object>> arrows = new ArrayList<>();
            if (i >= 2 && m != null && m.target != null) {
                String ak = (m.sa != null && m.sa.isEquip()) ? "equip" : "spell";
                if (m.target instanceof Player tp) {
                    arrows.add(makeArrow(actorSeat, srcName, seatOf(tp), null, ak));
                } else if (m.target instanceof Card tc) {
                    registerReplayCard(tc);
                    Player ctrl = tc.getController();
                    arrows.add(makeArrow(actorSeat, srcName, ctrl != null ? seatOf(ctrl) : -1, tc.getName(), ak));
                }
            }
            optArrows.add(arrows);
        }
        String phase = String.valueOf(p.getGame().getPhaseHandler().getPhase());
        logReplayDecision(p, "priority", "Priority (" + phase + ")", obs, labels, sourceCards, optArrows, chosen);
    }

    public static void logReplayCombat(
        Player p, EdhFeatures.Observation obs, Combat combat, List<EdhCombat.Plan> menu, boolean attacking, int chosen
    ) {
        if (!isReplayEnabled(p)) return;
        Game g = p.getGame();
        int actorSeat = seatOf(p);
        List<String> labels = new ArrayList<>(menu.size());
        List<String> sourceCards = new ArrayList<>(menu.size());
        List<List<Map<String, Object>>> optArrows = new ArrayList<>(menu.size());
        for (int i = 0; i < menu.size(); i++) {
            sourceCards.add(null);
            List<Map<String, Object>> arrows = new ArrayList<>();
            EdhCombat.Plan pl = menu.get(i);
            if (pl.isNative) {
                labels.add("Delegate (Forge AI)");
            } else if (pl.map.isEmpty()) {
                labels.add(attacking ? "No Attacks (Hold Back)" : "No Blocks (Take Damage)");
            } else {
                labels.add((pl.isArProposal ? "[AR] " : "") + formatCombatPlanLabel(g, pl, attacking));
                for (CombatMapAnswer.Assignment a : pl.map) {
                    Card left = g.findById(a.left.entity);
                    String lName = left != null ? left.getName() : null;
                    if (a.right.isPlayer) {
                        arrows.add(makeArrow(actorSeat, lName, a.right.player, null, attacking ? "attack" : "block"));
                    } else {
                        Card rc = g.findById(a.right.entity);
                        int tSeat = (rc != null && rc.getController() != null) ? seatOf(rc.getController()) : -1;
                        arrows.add(makeArrow(actorSeat, lName, tSeat, rc != null ? rc.getName() : null, attacking ? "attack" : "block"));
                    }
                    if (arrows.size() >= 8) break;
                }
            }
            optArrows.add(arrows);
        }
        logReplayDecision(p, attacking ? "attack" : "block", attacking ? "Declare Attackers" : "Declare Blockers", obs, labels, sourceCards, optArrows, chosen);
    }

    private static String formatCombatPlanLabel(Game g, EdhCombat.Plan pl, boolean attacking) {
        if (pl.map.isEmpty()) return attacking ? "No Attacks" : "No Blocks";
        StringBuilder sb = new StringBuilder(attacking ? "Attack: " : "Block: ");
        int shown = 0;
        for (CombatMapAnswer.Assignment a : pl.map) {
            if (shown > 0) sb.append(", ");
            if (shown >= 5) {
                sb.append("+").append(pl.map.size() - shown).append(" more");
                break;
            }
            Card left = g.findById(a.left.entity);
            String lName = left != null ? (left.getName() + "(" + left.getNetPower() + "/" + left.getNetToughness() + ")") : ("#" + a.left.entity);
            String rName;
            if (a.right.isPlayer) {
                rName = "S" + a.right.player + " " + deckName(a.right.player);
            } else {
                Card rc = g.findById(a.right.entity);
                rName = rc != null ? rc.getName() : ("#" + a.right.entity);
            }
            sb.append(lName).append("->").append(rName);
            shown++;
        }
        if (attacking) {
            int pwr = (int) Math.round(pl.f[18] * 8.0);
            int safe = (int) Math.round(pl.f[20] * 8.0);
            sb.append(" [").append(pwr).append(" dmg");
            if (safe > 0) sb.append(", ").append(safe).append(" safe");
            if (pl.f[22] > 0.5) sb.append(", LETHAL");
            sb.append("]");
        }
        return sb.toString();
    }

    private static List<String> cardKeywords(Card c) {
        List<String> kw = new ArrayList<>();
        if (c.hasKeyword(Keyword.FLYING)) kw.add("Flying");
        if (c.hasKeyword(Keyword.TRAMPLE)) kw.add("Trample");
        if (c.hasKeyword(Keyword.DEATHTOUCH)) kw.add("Deathtouch");
        if (c.hasKeyword(Keyword.LIFELINK)) kw.add("Lifelink");
        if (c.hasKeyword(Keyword.VIGILANCE)) kw.add("Vigilance");
        if (c.hasKeyword(Keyword.FIRST_STRIKE)) kw.add("First Strike");
        if (c.hasKeyword(Keyword.DOUBLE_STRIKE)) kw.add("Double Strike");
        if (c.hasKeyword(Keyword.HASTE)) kw.add("Haste");
        if (c.hasKeyword(Keyword.MENACE)) kw.add("Menace");
        if (c.hasKeyword(Keyword.INDESTRUCTIBLE)) kw.add("Indestructible");
        if (c.hasKeyword(Keyword.HEXPROOF)) kw.add("Hexproof");
        if (c.hasKeyword(Keyword.REACH)) kw.add("Reach");
        return kw;
    }

    private static void logReplayDecision(
        Player p, String surface, String prompt, EdhFeatures.Observation obs, List<String> labels, int chosen
    ) {
        logReplayDecision(p, surface, prompt, obs, labels, null, null, chosen);
    }

    private static void logReplayDecision(
        Player p, String surface, String prompt, EdhFeatures.Observation obs,
        List<String> labels, List<String> sourceCards, List<List<Map<String, Object>>> optArrows, int chosen
    ) {
        if (!isReplayEnabled(p)) return;
        Game g = p.getGame();
        int actorSeat = seatOf(p);
        List<Player> reg = g.getRegisteredPlayers();

        // Compute seat NN win probabilities rotated into absolute seat order [0..nSeats-1]
        int nSeats = Math.max(2, Math.min(4, reg.size()));
        double[] absWinProbs = new double[4];
        for (int s = 0; s < nSeats; s++) {
            absWinProbs[s] = roundVal(1.0 / nSeats);
        }
        AlphaZeroNet curNet = netFor(p);
        if (curNet != null) {
            if (curNet.isV3()) {
                double[] rel = curNet.seatWinProbsFromEncoded(curNet.encodeObservation(obs));
                for (int r = 0; r < nSeats; r++) {
                    absWinProbs[(actorSeat + r) % nSeats] = roundVal(rel[r]);
                }
                for (int s = nSeats; s < 4; s++) {
                    absWinProbs[s] = 0.0;
                }
            } else {
                double pSelf = Math.max(0.0, Math.min(1.0, 0.5 * (lastReplayNnV + 1.0)));
                double pOther = (1.0 - pSelf) / Math.max(1, nSeats - 1);
                for (int s = 0; s < nSeats; s++) {
                    absWinProbs[s] = roundVal(s == actorSeat ? pSelf : pOther);
                }
            }
        }

        // Player-visible 4-seat board snapshot (NEVER reads opponents' hidden hands or library order!)
        List<Map<String, Object>> seatSnaps = new ArrayList<>(reg.size());
        for (int s = 0; s < reg.size(); s++) {
            Player pl = reg.get(s);
            Map<String, Object> ss = new LinkedHashMap<>();
            ss.put("seat", s);
            ss.put("deck", deckName(s));
            ss.put("is_ai", s < 4 && seatControlled[s]);
            ss.put("alive", !pl.hasLost() && pl.isInGame());
            ss.put("life", pl.getLife());
            ss.put("hand_count", pl.getCardsIn(ZoneType.Hand).size());
            ss.put("library_count", pl.getCardsIn(ZoneType.Library).size());
            ss.put("graveyard_count", pl.getCardsIn(ZoneType.Graveyard).size());
            ss.put("mana_pool", pl.getManaPool().totalMana());

            int landsTotal = 0, landsUntapped = 0;
            List<Map<String, Object>> creatures = new ArrayList<>();
            List<Map<String, Object>> others = new ArrayList<>();
            for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                registerReplayCard(c);
                if (c.isLand()) {
                    landsTotal++;
                    if (!c.isTapped()) landsUntapped++;
                }
                if (c.isCreature()) {
                    Map<String, Object> cm = new LinkedHashMap<>();
                    cm.put("name", c.getName());
                    cm.put("colors", cardColors(c));
                    cm.put("power", c.getNetPower());
                    cm.put("toughness", c.getNetToughness());
                    cm.put("damage", c.getDamage());
                    cm.put("tapped", c.isTapped());
                    cm.put("sick", c.isSick());
                    cm.put("commander", c.isCommander());
                    cm.put("token", c.isToken());
                    List<String> kw = cardKeywords(c);
                    if (!kw.isEmpty()) cm.put("keywords", kw);
                    creatures.add(cm);
                } else if (!c.isLand()) {
                    Map<String, Object> om = new LinkedHashMap<>();
                    om.put("name", c.getName());
                    om.put("colors", cardColors(c));
                    om.put("kind", c.isPlaneswalker() ? "PW" : c.isArtifact() ? "Artifact" : c.isEnchantment() ? "Enchantment" : "Other");
                    om.put("tapped", c.isTapped());
                    if (c.isPlaneswalker()) om.put("loyalty", c.getCurrentLoyalty());
                    if (c.isCommander()) om.put("commander", true);
                    others.add(om);
                }
            }
            ss.put("lands_total", landsTotal);
            ss.put("lands_untapped", landsUntapped);
            ss.put("creatures", creatures);
            ss.put("others", others);

            List<Map<String, Object>> cmds = new ArrayList<>();
            for (Card cmd : pl.getCommanders()) {
                Card liveCmd = g.getCardState(cmd);
                if (liveCmd == null) liveCmd = cmd;
                registerReplayCard(liveCmd);
                Map<String, Object> cm = new LinkedHashMap<>();
                cm.put("name", liveCmd.getName());
                cm.put("colors", cardColors(liveCmd));
                cm.put("zone", liveCmd.getZone() != null ? String.valueOf(liveCmd.getZone().getZoneType()) : "Unknown");
                cmds.add(cm);
            }
            ss.put("commanders", cmds);

            int maxCmdDmg = 0;
            for (Map.Entry<Card, Integer> ce : pl.getCommanderDamage()) {
                if (ce.getValue() != null && ce.getValue() > maxCmdDmg) maxCmdDmg = ce.getValue();
            }
            ss.put("cmd_dmg_taken", maxCmdDmg);

            List<String> gy = new ArrayList<>();
            CardCollectionView gyCards = pl.getCardsIn(ZoneType.Graveyard);
            for (int i = gyCards.size() - 1; i >= 0 && gy.size() < 10; i--) {
                registerReplayCard(gyCards.get(i));
                gy.add(gyCards.get(i).getName());
            }
            ss.put("graveyard", gy);

            // Own hand ONLY (strict no-hidden-information leakage)
            if (pl == p) {
                List<Map<String, Object>> ownHand = new ArrayList<>();
                for (Card hc : pl.getCardsIn(ZoneType.Hand)) {
                    registerReplayCard(hc);
                    Map<String, Object> hm = new LinkedHashMap<>();
                    hm.put("name", hc.getName());
                    hm.put("colors", cardColors(hc));
                    ManaCost mc = hc.getManaCost();
                    hm.put("mana", (mc != null && !mc.isNoCost()) ? mc.getShortString() : "");
                    hm.put("cmc", hc.getCMC());
                    hm.put("kind", hc.isLand() ? "Land" : hc.isCreature() ? "Creature" : hc.isInstant() ? "Instant"
                        : hc.isSorcery() ? "Sorcery" : hc.isArtifact() ? "Artifact" : hc.isEnchantment() ? "Enchantment"
                        : hc.isPlaneswalker() ? "PW" : "Card");
                    ownHand.add(hm);
                }
                ss.put("hand", ownHand);
            }
            seatSnaps.add(ss);
        }

        List<Map<String, Object>> stackItems = new ArrayList<>();
        for (SpellAbilityStackInstance si : g.getStack()) {
            Map<String, Object> sm = new LinkedHashMap<>();
            Card sc = si.getSourceCard();
            if (sc != null) registerReplayCard(sc);
            sm.put("card", sc != null ? sc.getName() : "Ability");
            sm.put("colors", sc != null ? cardColors(sc) : "C");
            Player ap = si.getActivatingPlayer();
            sm.put("controller_seat", ap != null ? seatOf(ap) : -1);
            String desc = si.getStackDescription();
            if (desc != null && desc.length() > 110) desc = desc.substring(0, 107) + "...";
            sm.put("text", desc != null ? desc : "");
            stackItems.add(sm);
        }

        List<Map<String, Object>> combatItems = new ArrayList<>();
        Combat combat = g.getPhaseHandler().getCombat();
        if (combat != null && !combat.getAttackers().isEmpty()) {
            for (Card atk : combat.getAttackers()) {
                registerReplayCard(atk);
                Map<String, Object> cm = new LinkedHashMap<>();
                cm.put("attacker", atk.getName());
                cm.put("pt", atk.getNetPower() + "/" + atk.getNetToughness());
                cm.put("controller_seat", atk.getController() != null ? seatOf(atk.getController()) : -1);
                GameEntity def = combat.getDefenderByAttacker(atk);
                cm.put("defender", def instanceof Player dp ? ("S" + seatOf(dp) + " " + deckName(seatOf(dp)))
                    : (def instanceof Card dc ? dc.getName() : "?"));
                cm.put("defender_seat", def instanceof Player dp ? seatOf(dp) : (def instanceof Card dc && dc.getController() != null ? seatOf(dc.getController()) : -1));
                List<String> blks = new ArrayList<>();
                for (Card blk : combat.getBlockers(atk)) {
                    registerReplayCard(blk);
                    blks.add(blk.getName() + " (" + blk.getNetPower() + "/" + blk.getNetToughness() + ")");
                }
                cm.put("blockers", blks);
                combatItems.add(cm);
            }
        }

        List<Map<String, Object>> opts = new ArrayList<>(labels.size());
        int priorBest = 0;
        double bestPriorVal = -1.0;
        for (int i = 0; i < labels.size(); i++) {
            Map<String, Object> om = new LinkedHashMap<>();
            om.put("idx", i);
            om.put("label", labels.get(i));
            if (sourceCards != null && i < sourceCards.size() && sourceCards.get(i) != null) {
                om.put("source_card", sourceCards.get(i));
            }
            if (optArrows != null && i < optArrows.size() && !optArrows.get(i).isEmpty()) {
                om.put("arrows", optArrows.get(i));
            }
            double pr = (lastReplayPriorPi != null && i < lastReplayPriorPi.length) ? lastReplayPriorPi[i] : 0.0;
            if (pr > bestPriorVal) {
                bestPriorVal = pr;
                priorBest = i;
            }
            om.put("prior", roundVal(pr));
            if (lastReplayMctsPi != null && i < lastReplayMctsPi.length) {
                om.put("mcts", roundVal(lastReplayMctsPi[i]));
            }
            opts.add(om);
        }

        Map<String, Object> step = new LinkedHashMap<>();
        step.put("type", "decision");
        step.put("game_id", gameId);
        step.put("step", replayStepSeq++);
        step.put("turn", g.getPhaseHandler().getTurn());
        step.put("phase", String.valueOf(g.getPhaseHandler().getPhase()));
        Player turnP = g.getPhaseHandler().getPlayerTurn();
        step.put("active_seat", turnP != null ? seatOf(turnP) : -1);
        step.put("actor_seat", actorSeat);
        step.put("surface", surface);
        step.put("prompt", prompt);
        step.put("searched", lastReplaySearched);
        step.put("nn_v", roundVal(lastReplayNnV));
        step.put("mcts_q", roundVal(lastReplayMctsQ));
        step.put("nn_seat_win_probs", absWinProbs);
        step.put("chosen", chosen);
        step.put("prior_best", priorBest);
        step.put("mcts_overruled", lastReplaySearched && chosen != priorBest);
        step.put("options", opts);
        step.put("stack", stackItems);
        step.put("combat", combatItems);
        step.put("seats", seatSnaps);
        replayOut.println(JSON.toJson(step));
        replayOut.flush();
    }

    public static int sampleCategorical(double[] probs) {
        double u = rng.nextDouble();
        int idx = 0;
        while (idx < probs.length - 1 && (u -= probs[idx]) >= 0.0) idx++;
        return idx;
    }

    public static int argmax(double[] vals) {
        int best = 0;
        for (int i = 1; i < vals.length; i++) {
            if (vals[i] > vals[best]) best = i;
        }
        return best;
    }

    private static double roundVal(double v) {
        return Math.rint(v * 1e5) / 1e5;
    }

    private static double[] roundArray(double[] arr) {
        double[] out = new double[arr.length];
        for (int i = 0; i < arr.length; i++) out[i] = roundVal(arr[i]);
        return out;
    }

    private static double[][] roundMatrix(double[][] mat) {
        double[][] out = new double[mat.length][];
        for (int i = 0; i < mat.length; i++) out[i] = roundArray(mat[i]);
        return out;
    }

    private static double[][] roundMatrix4(double[][] mat) {
        double[][] out = new double[mat.length][];
        for (int i = 0; i < mat.length; i++) {
            double[] r = mat[i];
            double[] o = new double[r.length];
            for (int j = 0; j < r.length; j++) o[j] = Math.rint(r[j] * 1e4) / 1e4;
            out[i] = o;
        }
        return out;
    }
}
