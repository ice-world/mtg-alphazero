package forge.ai.anvil;

import forge.ai.ComputerUtil;
import forge.ai.PlayerControllerAi;
import forge.ai.simulation.GameSimulator;
import forge.ai.simulation.GameStateEvaluator;
import forge.ai.simulation.HiddenInfoShuffler;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.zone.ZoneType;
import forge.util.MyRandom;
import java.util.*;

/**
 * V5 AlphaZero-style Open-Loop Information-Set MCTS with:
 * - MA Gumbel Top-k Stochastic Beam Search + Gumbel Sequential Halving + Completed Q-values
 * - Cross-combat rollouts (MAIN1 + up to 2 combats, MAIN2 multi-step, ATTACK, BLOCK)
 * - Opponent Stack-Response, Own-Stack Hold-Priority, and Opponent End-Step empty-stack MCTS windows
 * - Dynamic Combo Depth Extension (3 -> 6 when mana/draw/untap/extra-phase triggers)
 * - 1-Opponent-Turn Lookahead (safe delayed-trigger Final Fortune & Stax/Counter valuation on determinized copies)
 * - Counterspell hold-up-mana option valuation (strictly player-visible, zero hidden-info leakage)
 */
public final class AlphaZeroMcts {
    private static final boolean ON = Boolean.parseBoolean(System.getProperty("az.mcts.on", "true"));
    private static final boolean AUDIT = Boolean.parseBoolean(System.getProperty("az.mcts.integrity", "false"));
    private static final boolean USE_GUMBEL = Boolean.parseBoolean(System.getProperty("az.mcts.gumbel", "true"));
    private static final int MAIN_SIMS = Integer.getInteger("az.mcts.sims", 16);
    private static final int ATTACK_SIMS = Integer.getInteger("az.mcts.attackSims", 12);
    private static final int BLOCK_SIMS = Integer.getInteger("az.mcts.blockSims", 8);
    private static final int STACK_SIMS = Integer.getInteger("az.mcts.stackSims", 8);
    private static final int OWN_STACK_SIMS = Integer.getInteger("az.mcts.ownStackSims", 6);
    private static final int END_STEP_SIMS = Integer.getInteger("az.mcts.endStepSims", 6);
    private static final int MAX_DEPTH = Integer.getInteger("az.mcts.depth", 3);
    private static final int COMBO_MAX_DEPTH = Integer.getInteger("az.mcts.comboMaxDepth", 6);
    private static final int PER_TURN_MAIN = Integer.getInteger("az.mcts.perTurnMain", 3);
    private static final int PER_TURN_ATTACK = Integer.getInteger("az.mcts.perTurnAttack", 2);
    private static final int PER_TURN_BLOCK = Integer.getInteger("az.mcts.perTurnBlock", 2);
    private static final int PER_TURN_STACK = Integer.getInteger("az.mcts.perTurnStack", 3);
    private static final int PER_TURN_OWN_STACK = Integer.getInteger("az.mcts.perTurnOwnStack", 2);
    private static final int PER_TURN_END_STEP = Integer.getInteger("az.mcts.perTurnEndStep", 2);
    private static final int BEAM_WIDTH = Integer.getInteger("az.mcts.beamWidth", 3);
    private static final int GUMBEL_MAX_ACTIONS = Integer.getInteger("az.mcts.gumbelMaxActions", 8);
    private static final double GUMBEL_C_VISIT = Double.parseDouble(System.getProperty("az.mcts.gumbelCVisit", "16.0"));
    private static final double GUMBEL_C_SCALE = Double.parseDouble(System.getProperty("az.mcts.gumbelCScale", "0.5"));
    private static final double C_PUCT = Double.parseDouble(System.getProperty("az.mcts.cpuct", "1.6"));
    private static final double FPU_REDUCTION = Double.parseDouble(System.getProperty("az.mcts.fpuReduction", "0.20"));
    private static final double FPU_ROOT_REDUCTION = Double.parseDouble(System.getProperty("az.mcts.fpuRootReduction", "0.05"));
    private static final double DIR_ALPHA = Double.parseDouble(System.getProperty("az.mcts.dirichletAlpha", "0.3"));
    private static final double DIR_EPS = Double.parseDouble(System.getProperty("az.mcts.dirichletEps", "0.25"));
    private static final double TEMP = Double.parseDouble(System.getProperty("az.mcts.temperature", "1.0"));
    private static final double NN_VALUE_WEIGHT = Double.parseDouble(System.getProperty("az.mcts.nnValueWeight", "0.0"));
    private static final double COUNTER_HOLD_BONUS = Double.parseDouble(System.getProperty("az.mcts.counterHoldBonus", "0.08"));
    private static final double OPP_TURN_LOOKAHEAD_PROB = Double.parseDouble(System.getProperty("az.mcts.oppTurnLookaheadProb", "0.0"));

    private static String gameId;
    private static long gameSeed, elapsedNanos;
    private static final int[] mainTurn = new int[4];
    private static final int[] mainTurnUses = new int[4];
    private static final int[] atkTurn = new int[4];
    private static final int[] atkTurnUses = new int[4];
    private static final int[] blkTurn = new int[4];
    private static final int[] blkTurnUses = new int[4];
    private static final int[] stackTurn = new int[4];
    private static final int[] stackTurnUses = new int[4];
    private static final int[] ownStackTurn = new int[4];
    private static final int[] ownStackTurnUses = new int[4];
    private static final int[] endStepTurn = new int[4];
    private static final int[] endStepTurnUses = new int[4];
    private static int mainWindows, mainSearched, mainChanged, mainTrials, mainValid, mainDeep, mainFailed;
    private static int atkRoots, atkSearched, atkChanged, atkTrials, atkValid, extraCombats;
    private static int blkRoots, blkSearched, blkChanged, blkTrials, blkValid;
    private static int stackWindows, stackSearched, stackChanged, stackTrials, stackValid, stackFailed;
    private static int ownStackWindows, ownStackSearched, ownStackChanged;
    private static int endStepWindows, endStepSearched, endStepChanged, endStepTrials, endStepValid;
    private static int comboExtended, oppLookaheads, beamExpanded;
    private static final Map<String, Integer> errors = new TreeMap<>();

    public static boolean isEnabled() {
        return ON;
    }

    public static void beginGame(String id, long seed, int seat) {
        gameId = id;
        gameSeed = seed;
        elapsedNanos = 0;
        Arrays.fill(mainTurn, -1);
        Arrays.fill(atkTurn, -1);
        Arrays.fill(blkTurn, -1);
        Arrays.fill(stackTurn, -1);
        Arrays.fill(ownStackTurn, -1);
        Arrays.fill(endStepTurn, -1);
        Arrays.fill(mainTurnUses, 0);
        Arrays.fill(atkTurnUses, 0);
        Arrays.fill(blkTurnUses, 0);
        Arrays.fill(stackTurnUses, 0);
        Arrays.fill(ownStackTurnUses, 0);
        Arrays.fill(endStepTurnUses, 0);
        mainWindows = mainSearched = mainChanged = mainTrials = mainValid = mainDeep = mainFailed = 0;
        atkRoots = atkSearched = atkChanged = atkTrials = atkValid = extraCombats = 0;
        blkRoots = blkSearched = blkChanged = blkTrials = blkValid = 0;
        stackWindows = stackSearched = stackChanged = stackTrials = stackValid = stackFailed = 0;
        ownStackWindows = ownStackSearched = ownStackChanged = 0;
        endStepWindows = endStepSearched = endStepChanged = endStepTrials = endStepValid = 0;
        comboExtended = oppLookaheads = beamExpanded = 0;
        errors.clear();
    }

    public static Map<String, Object> totals() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("enabled", ON);
        m.put("gumbel", USE_GUMBEL);
        m.put("mainWindows", mainWindows);
        m.put("mainSearched", mainSearched);
        m.put("mainChanged", mainChanged);
        m.put("mainTrials", mainTrials);
        m.put("mainValid", mainValid);
        m.put("mainDeep", mainDeep);
        m.put("mainFailed", mainFailed);
        m.put("attackRoots", atkRoots);
        m.put("attackSearched", atkSearched);
        m.put("attackChanged", atkChanged);
        m.put("attackTrials", atkTrials);
        m.put("attackValid", atkValid);
        m.put("blockRoots", blkRoots);
        m.put("blockSearched", blkSearched);
        m.put("blockChanged", blkChanged);
        m.put("blockTrials", blkTrials);
        m.put("blockValid", blkValid);
        m.put("stackWindows", stackWindows);
        m.put("stackSearched", stackSearched);
        m.put("stackChanged", stackChanged);
        m.put("stackTrials", stackTrials);
        m.put("stackValid", stackValid);
        m.put("stackFailed", stackFailed);
        m.put("ownStackWindows", ownStackWindows);
        m.put("ownStackSearched", ownStackSearched);
        m.put("ownStackChanged", ownStackChanged);
        m.put("endStepWindows", endStepWindows);
        m.put("endStepSearched", endStepSearched);
        m.put("endStepChanged", endStepChanged);
        m.put("endStepTrials", endStepTrials);
        m.put("endStepValid", endStepValid);
        m.put("extraCombats", extraCombats);
        m.put("comboExtended", comboExtended);
        m.put("oppLookaheads", oppLookaheads);
        m.put("beamExpanded", beamExpanded);
        m.put("ms", elapsedNanos / 1e6);
        m.put("errors", errors);
        return m;
    }

    private static boolean isSupportedPlayerCount(Game g) {
        if (g == null) return false;
        int n = g.getRegisteredPlayers().size();
        return n >= 2 && n <= 4;
    }

    public static boolean isMainWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        PhaseType phase = g.getPhaseHandler().getPhase();
        if ((phase != PhaseType.MAIN1 && phase != PhaseType.MAIN2)
            || !g.getPhaseHandler().isPlayerTurn(p)
            || !g.getStack().isEmpty()
            || !isSupportedPlayerCount(g)
            || g.getPlayers().size() < 2) {
            return false;
        }
        boolean hasNonLand = false;
        int landCount = 0;
        for (AlphaZeroDriver.Move m : menu) {
            if (m.sa == null) continue;
            if (m.sa.isLandAbility()) landCount++;
            else hasNonLand = true;
        }
        return hasNonLand || landCount >= 2;
    }

    /** Eligible whenever an opponent has a spell/ability on the stack and `p` has at least one explicit instant response. */
    public static boolean isStackWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        if (STACK_SIMS <= 0
            || g.isSimulationCopy()
            || g.getStack().isEmpty()
            || !isSupportedPlayerCount(g)
            || g.getPlayers().size() < 2
            || menu == null
            || menu.size() <= 2) {
            return false;
        }
        boolean hasOppSpellOnStack = false;
        for (SpellAbilityStackInstance si : g.getStack()) {
            SpellAbility stackSa = si.getSpellAbility();
            if (stackSa != null && stackSa.isSpell() && stackSa.getActivatingPlayer() != p) {
                hasOppSpellOnStack = true;
                break;
            }
        }
        if (!hasOppSpellOnStack) return false;
        for (AlphaZeroDriver.Move m : menu) {
            if (m.sa != null && !m.sa.isLandAbility()) return true;
        }
        return false;
    }

    /** V5 Own-Stack Hold-Priority Window: our own spell is on top of stack and we have an instant/copy/combo response! */
    public static boolean isOwnStackWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        if (OWN_STACK_SIMS <= 0
            || !AlphaZeroDriver.isV5Mode(p)
            || g.isSimulationCopy()
            || g.getStack().isEmpty()
            || !isSupportedPlayerCount(g)
            || g.getPlayers().size() < 2
            || menu == null
            || menu.size() <= 2) {
            return false;
        }
        SpellAbility top = g.getStack().peekAbility();
        if (top == null || !top.isSpell() || top.getActivatingPlayer() != p) return false;
        for (AlphaZeroDriver.Move m : menu) {
            if (m.sa != null && !m.sa.isLandAbility()) return true;
        }
        return false;
    }

    /** V5 Opponent End-Step Empty-Stack Window: flash threats, EOT tutors/draw/removal, or holding mana vs passing! */
    public static boolean isEndStepWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        if (END_STEP_SIMS <= 0
            || !AlphaZeroDriver.isV5Mode(p)
            || g.isSimulationCopy()
            || g.getPhaseHandler().isPlayerTurn(p)
            || g.getPhaseHandler().getPhase() != PhaseType.END_OF_TURN
            || !g.getStack().isEmpty()
            || !isSupportedPlayerCount(g)
            || g.getPlayers().size() < 2
            || menu == null
            || menu.size() <= 2) {
            return false;
        }
        for (AlphaZeroDriver.Move m : menu) {
            if (m.sa != null && !m.sa.isLandAbility()) return true;
        }
        return false;
    }

    private static final class Node {
        final Map<String, Edge> edges = new LinkedHashMap<>();
        int visits;
        double valueSum;
    }

    private static final class Edge {
        final Node next = new Node();
        int visits, valid;
        double sum, validSum;
    }

    private record Choice(String key, AlphaZeroDriver.Move move, double prior, int origIdx, List<GameObject> beamTargets) {
        Choice(String key, AlphaZeroDriver.Move move, double prior) {
            this(key, move, prior, -1, null);
        }
    }

    private enum Step { PLAY, PASS, INVALID }

    @FunctionalInterface
    private interface TrialRunner {
        int run(long simSeed, String forcedRootKey);
    }

    private static String baseKeyOfMove(AlphaZeroDriver.Move m) {
        if (m.sa == null) {
            return m.f[0] == 1.0 ? "native" : "pass";
        }
        String tgt = m.target instanceof Card c ? "c" + c.getId()
            : m.target instanceof Player tp ? "p" + tp.getId()
            : (m.target instanceof SpellAbility tsa && tsa.getHostCard() != null ? "s" + tsa.getHostCard().getId() : "-");
        String sac = m.sacCard != null ? "sac" + m.sacCard.getId() : "-";
        return m.sa.getHostCard().getId() + "/" + m.sa.isLandAbility() + "/" + m.sa.getApi()
            + "/" + m.sa.getPayCosts() + "/" + m.sa.getParamOrDefault("SpellDescription", "") + "/" + tgt + "/" + sac + "/x" + m.xValue;
    }

    private static List<Choice> buildPriorityChoices(
        Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> menu, double[] precomputedProbs
    ) {
        return buildPriorityChoices(p, obs, menu, precomputedProbs, true);
    }

    private static List<Choice> buildPriorityChoices(
        Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> menu, double[] precomputedProbs, boolean needPriors
    ) {
        double[] probs = precomputedProbs;
        if (probs == null && needPriors) {
            List<double[]> fs = new ArrayList<>(menu.size());
            List<Double> offsets = new ArrayList<>(menu.size());
            List<Integer> targetSeats = new ArrayList<>(menu.size());
            List<Integer> targetEntities = new ArrayList<>(menu.size());
            List<Integer> groupIds = new ArrayList<>(menu.size());
            for (AlphaZeroDriver.Move m : menu) {
                fs.add(m.f);
                offsets.add(m.offset);
                targetSeats.add(m.targetSeat);
                targetEntities.add(m.targetEntity);
                groupIds.add(m.groupId);
            }
            AlphaZeroNet net = AlphaZeroDriver.currentNet();
            double[] logits = net.scoreActions(obs, fs, offsets, targetSeats, targetEntities);
            probs = net.isV3()
                ? AlphaZeroNet.expProbs(AlphaZeroNet.hierarchicalLogSoftmax(logits, groupIds))
                : AlphaZeroNet.softmax(logits);
        }
        Map<String, Integer> counts = new HashMap<>();
        List<Choice> out = new ArrayList<>(menu.size());
        for (int i = 0; i < menu.size(); i++) {
            AlphaZeroDriver.Move m = menu.get(i);
            String key = baseKeyOfMove(m);
            int occ = counts.merge(key, 1, Integer::sum);
            out.add(new Choice(key + "#" + occ, m, probs != null ? probs[i] : 0.0, i, null));
        }
        return out;
    }

    private static List<Choice> buildCombatChoices(
        Player p, EdhFeatures.Observation obs, List<EdhCombat.Plan> plans, double[] precomputedProbs, boolean attacking
    ) {
        double[] probs = precomputedProbs;
        if (probs == null) {
            List<double[]> fs = new ArrayList<>(plans.size());
            List<Integer> targetSeats = new ArrayList<>(plans.size());
            List<Integer> targetEntities = new ArrayList<>(plans.size());
            for (EdhCombat.Plan pl : plans) {
                fs.add(pl.f);
                targetSeats.add(pl.targetSeat);
                targetEntities.add(pl.targetEntity);
            }
            probs = AlphaZeroNet.softmax(
                AlphaZeroDriver.currentNet().scoreActions(obs, fs, Collections.nCopies(plans.size(), 0.0), targetSeats, targetEntities));
        }
        String prefix = attacking ? "attack:" : "block:";
        List<Choice> out = new ArrayList<>(plans.size());
        for (int i = 0; i < plans.size(); i++) {
            String key = i == 0 ? (prefix + "native") : i == 1 ? (prefix + "none") : (prefix + plans.get(i).signature());
            out.add(new Choice(key, null, probs[i]));
        }
        return out;
    }

    private static Choice selectPuct(Node node, List<Choice> options, Map<String, Double> rootNoisyPriors, boolean atRoot) {
        double bestScore = Double.NEGATIVE_INFINITY;
        Choice chosen = null;
        double sqrtParent = Math.sqrt(1.0 + node.visits);
        double fpu = node.visits > 0
            ? ((node.valueSum / node.visits) - (atRoot ? FPU_ROOT_REDUCTION : FPU_REDUCTION))
            : 0.0;
        for (Choice c : options) {
            Edge e = node.edges.computeIfAbsent(c.key(), k -> new Edge());
            double q = e.visits == 0 ? fpu : (e.sum / e.visits);
            double prior = (rootNoisyPriors != null && rootNoisyPriors.containsKey(c.key()))
                ? rootNoisyPriors.get(c.key())
                : c.prior();
            double score = q + C_PUCT * prior * sqrtParent / (1.0 + e.visits);
            if (score > bestScore) {
                bestScore = score;
                chosen = c;
            }
        }
        return chosen;
    }

    private static final class Route {
        Node node;
        final List<Node> parents = new ArrayList<>();
        final List<Edge> edges = new ArrayList<>();
        final Set<String> rootKeys;
        final Map<String, Double> rootPriors;
        final String forcedRootKey;
        final Map<String, List<GameObject>> rootBeamTargets;
        boolean extraCombat = false;

        Route(Node root, Set<String> legal, Map<String, Double> noisyPriors, String forcedKey) {
            this(root, legal, noisyPriors, forcedKey, null);
        }

        Route(
            Node root, Set<String> legal, Map<String, Double> noisyPriors,
            String forcedKey, Map<String, List<GameObject>> beamTargets
        ) {
            this.node = root;
            this.rootKeys = legal;
            this.rootPriors = noisyPriors;
            this.forcedRootKey = forcedKey;
            this.rootBeamTargets = beamTargets;
        }

        boolean isForcedRoot() {
            return edges.isEmpty() && forcedRootKey != null;
        }

        void pushDirectEdge(String edgeKey) {
            Edge edge = node.edges.computeIfAbsent(edgeKey, k -> new Edge());
            parents.add(node);
            edges.add(edge);
            node = edge.next;
        }

        private static String stripBeamSuffix(String k) {
            int bar = k == null ? -1 : k.indexOf("|b");
            return bar >= 0 ? k.substring(0, bar) : k;
        }

        Choice decide(List<Choice> candidates) {
            boolean atRoot = edges.isEmpty();
            if (atRoot && forcedRootKey != null) {
                String baseForced = stripBeamSuffix(forcedRootKey);
                Choice action = null;
                for (Choice c : candidates) {
                    if (forcedRootKey.equals(c.key()) || baseForced.equals(c.key())) {
                        action = c;
                        break;
                    }
                }
                if (action == null) {
                    throw new IllegalStateException("forced root action unavailable: " + forcedRootKey);
                }
                Edge edge = node.edges.computeIfAbsent(forcedRootKey, k -> new Edge());
                parents.add(node);
                edges.add(edge);
                node = edge.next;
                List<GameObject> bt = (rootBeamTargets != null) ? rootBeamTargets.get(forcedRootKey) : null;
                if (bt != null) {
                    return new Choice(forcedRootKey, action.move(), action.prior(), action.origIdx(), bt);
                }
                return action;
            }
            if (atRoot) {
                Set<String> baseRootKeys = new HashSet<>(rootKeys.size() * 2);
                for (String rk : rootKeys) baseRootKeys.add(stripBeamSuffix(rk));
                candidates.removeIf(c -> !rootKeys.contains(c.key()) && !baseRootKeys.contains(c.key()));
            }
            if (candidates.isEmpty()) throw new IllegalStateException("no matching legal actions");
            Choice action = selectPuct(node, candidates, atRoot ? rootPriors : null, atRoot);
            Edge edge = node.edges.computeIfAbsent(action.key(), k -> new Edge());
            parents.add(node);
            edges.add(edge);
            node = edge.next;
            return action;
        }

        void popLast() {
            if (!edges.isEmpty()) {
                int last = edges.size() - 1;
                node = parents.remove(last);
                edges.remove(last);
            }
        }

        void backup(double value, boolean valid) {
            for (int i = 0; i < edges.size(); i++) {
                Edge e = edges.get(i);
                e.visits++;
                e.sum += value;
                if (valid) {
                    e.valid++;
                    e.validSum += value;
                }
                Node parent = parents.get(i);
                parent.visits++;
                parent.valueSum += value;
            }
        }
    }

    private static final class CombatProjection extends PlayerControllerAi {
        final Route route;
        final Player active;
        final Map<String, EdhCombat.Plan> rootPlans;
        Combat lastCombat;

        CombatProjection(Game g, Player p, Route r, Map<String, EdhCombat.Plan> rootPlansByKey) {
            super(g, p, p.getLobbyPlayer());
            this.route = r;
            this.active = p;
            this.rootPlans = rootPlansByKey;
            getAi().setUseSimulation(null);
        }

        @Override
        public void declareAttackers(Player p, Combat combat) {
            if (p != active || lastCombat == combat) {
                super.declareAttackers(p, combat);
                return;
            }
            lastCombat = combat;
            // Exact root attack realization avoids sim-copy defender-list drift (e.g. Planeswalker/tax cards)
            if (route.edges.isEmpty() && route.forcedRootKey != null && rootPlans != null && rootPlans.containsKey(route.forcedRootKey)) {
                route.pushDirectEdge(route.forcedRootKey);
                if ("attack:native".equals(route.forcedRootKey)) {
                    super.declareAttackers(p, combat);
                } else {
                    EdhCombat.Plan pl = rootPlans.get(route.forcedRootKey);
                    CombatRealizer.realizeAttack(p.getGame(), p, combat, getAi(), new CombatMapAnswer(pl.map));
                }
                return;
            }
            EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.5);
            List<EdhCombat.Plan> plans = EdhCombat.plans(p, combat, obs, true);
            if (plans.isEmpty()) {
                super.declareAttackers(p, combat);
                return;
            }
            List<Choice> actions = buildCombatChoices(p, obs, plans, null, true);
            Choice which = route.decide(new ArrayList<>(actions));
            int ix = actions.indexOf(which);
            if (ix <= 0) {
                super.declareAttackers(p, combat);
            } else {
                CombatRealizer.realizeAttack(p.getGame(), p, combat, getAi(), new CombatMapAnswer(plans.get(ix).map));
            }
        }
    }

    private static final class BlockProjection extends PlayerControllerAi {
        final Route route;
        final Player active;
        final Map<String, EdhCombat.Plan> rootPlans;
        Combat lastCombat;

        BlockProjection(Game g, Player p, Route r, Map<String, EdhCombat.Plan> rootPlansByKey) {
            super(g, p, p.getLobbyPlayer());
            this.route = r;
            this.active = p;
            this.rootPlans = rootPlansByKey;
            getAi().setUseSimulation(null);
        }

        @Override
        public void declareBlockers(Player p, Combat combat) {
            if (p != active || lastCombat == combat) {
                super.declareBlockers(p, combat);
                return;
            }
            lastCombat = combat;
            if (route.edges.isEmpty() && route.forcedRootKey != null && rootPlans != null && rootPlans.containsKey(route.forcedRootKey)) {
                route.pushDirectEdge(route.forcedRootKey);
                if ("block:native".equals(route.forcedRootKey)) {
                    super.declareBlockers(p, combat);
                } else {
                    EdhCombat.Plan pl = rootPlans.get(route.forcedRootKey);
                    CombatRealizer.realizeBlock(p.getGame(), p, combat, new CombatMapAnswer(pl.map));
                }
                return;
            }
            EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 1.0);
            List<EdhCombat.Plan> plans = EdhCombat.plans(p, combat, obs, false);
            if (plans.isEmpty()) {
                super.declareBlockers(p, combat);
                return;
            }
            List<Choice> actions = buildCombatChoices(p, obs, plans, null, false);
            Choice which = route.decide(new ArrayList<>(actions));
            int ix = actions.indexOf(which);
            if (ix <= 0) {
                super.declareBlockers(p, combat);
            } else {
                CombatRealizer.realizeBlock(p.getGame(), p, combat, new CombatMapAnswer(plans.get(ix).map));
            }
        }
    }

    /** Map live-game GameObjects (Card/Player/Stack SA) onto their simulation-copy equivalents. */
    private static List<GameObject> mapObjectsToSim(Game simGame, List<GameObject> liveObjs) {
        if (liveObjs == null || liveObjs.isEmpty()) return null;
        List<GameObject> out = new ArrayList<>(liveObjs.size());
        List<Player> simPlayers = simGame.getRegisteredPlayers();
        for (GameObject lo : liveObjs) {
            if (lo instanceof Card lc) {
                Card sc = simGame.findById(lc.getId());
                if (sc == null) return null;
                out.add(sc);
            } else if (lo instanceof Player lp) {
                int idx = lp.getGame() != null ? lp.getGame().getRegisteredPlayers().indexOf(lp) : -1;
                if (idx < 0 || idx >= simPlayers.size()) return null;
                out.add(simPlayers.get(idx));
            } else if (lo instanceof SpellAbility lsa && lsa.getHostCard() != null) {
                int hid = lsa.getHostCard().getId();
                SpellAbility found = null;
                for (SpellAbilityStackInstance si : simGame.getStack()) {
                    if (si.getSourceCard() != null && si.getSourceCard().getId() == hid) {
                        found = si.getSpellAbility();
                        break;
                    }
                }
                if (found == null) return null;
                out.add(found);
            } else {
                return null;
            }
        }
        return out;
    }

    private static Step applyMainStep(Game game, Player p, AlphaZeroDriver.Move m, List<GameObject> liveBeamTargets) {
        if (m.sa == null && m.f[1] == 1.0) return Step.PASS;
        PlayerControllerAi pc = (PlayerControllerAi) p.getController();
        if (m.sa == null) {
            List<SpellAbility> nativePlays = pc.chooseSpellAbilityToPlay();
            if (nativePlays == null || nativePlays.isEmpty()) return Step.PASS;
            if (!pc.playChosenSpellAbility(nativePlays.get(0))) return Step.INVALID;
        } else {
            List<GameObject> simTargets = liveBeamTargets != null ? mapObjectsToSim(game, liveBeamTargets) : null;
            if (simTargets != null) {
                m.multiTargets = simTargets;
            }
            SpellAbility sa = AlphaZeroDriver.realize(p, m).sa;
            if (sa == null) return Step.INVALID;
            if (sa.isLandAbility()) {
                if (!sa.canPlay()) return Step.INVALID;
                sa.resolve();
            } else {
                game.copyLastState();
                if (m.sacCard != null) AlphaZeroDriver.setPendingSacrifice(game, m.sacCard);
                try {
                    if (!ComputerUtil.handlePlayingSpellAbility(p, sa, actual -> {
                        if (m.xValue > 0) {
                            actual.setXManaCostPaid(m.xValue);
                        }
                        if (simTargets != null && !simTargets.isEmpty()) {
                            int ti = 0;
                            for (SpellAbility part = actual; part != null; part = part.getSubAbility()) {
                                if (!part.usesTargeting()) continue;
                                part.resetTargets();
                                int maxT = part.getTargetRestrictions().getMaxTargets(part.getHostCard(), part);
                                int added = 0;
                                while (ti < simTargets.size() && added < maxT && part.canTarget(simTargets.get(ti))) {
                                    part.getTargets().add(simTargets.get(ti++));
                                    added++;
                                }
                            }
                        } else if (m.target != null) {
                            for (SpellAbility part = actual; part != null; part = part.getSubAbility()) {
                                if (part.usesTargeting()) {
                                    part.resetTargets();
                                    part.getTargets().add(m.target);
                                }
                            }
                        }
                    })) return Step.INVALID;
                } finally {
                    AlphaZeroDriver.clearPendingSacrifice(game);
                }
            }
        }
        Player opp = p.getWeakestOpponent();
        if (opp != null && !game.isGameOver()) GameSimulator.resolveStack(game, opp);
        AnvilOptions.invalidate(game, p);
        return Step.PLAY;
    }

    private static void settleStack(Game game, Player p) {
        if (!game.isGameOver() && p.isInGame() && p.getWeakestOpponent() != null) {
            GameSimulator.resolveStack(game, p.getWeakestOpponent());
        }
    }

    private static int countUntappedPerms(Player p) {
        int cnt = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isTapped()) cnt++;
        }
        return cnt;
    }

    /** Dynamic Combo Depth trigger: extends rollout budget 3 -> 6 ONLY on non-land rituals, draw engines, untappers, or extra turns! */
    private static boolean comboStepTriggered(
        AlphaZeroDriver.Move played, Player p, int prevMana, int prevHand, int prevUntapped
    ) {
        if (played == null || played.sa == null || played.sa.isLandAbility()) return false;
        if (EdhFeatures.trueAvailableMana(p) > prevMana) return true;
        if (p.getCardsIn(ZoneType.Hand).size() >= prevHand) return true;
        if (countUntappedPerms(p) >= prevUntapped + 2) return true;
        return false;
    }

    private static boolean shouldRunOppLookahead(long simSeed) {
        if (OPP_TURN_LOOKAHEAD_PROB <= 0.0) return false;
        if (OPP_TURN_LOOKAHEAD_PROB >= 1.0) return true;
        return (Math.abs(simSeed % 1000L) / 1000.0) < OPP_TURN_LOOKAHEAD_PROB;
    }

    /**
     * 1-Opponent-Turn Lookahead on an already HiddenInfoShuffler-determinized simulation copy:
     * Uses Forge's native `devAdvanceThroughTurnEnd(PhaseType.MAIN1, resolver)` so delayed end-of-turn
     * triggers (e.g., Final Fortune lose-the-game, Necropotence, extra turns) resolve faithfully, then
     * allows the next opponent up to 2 fast non-simulated native plays in MAIN1 to evaluate Stax/Counters.
     */
    private static void advanceOneOpponentTurn(Game g, Player p) {
        if (g.isGameOver() || !p.isInGame()) return;
        PhaseHandler ph = g.getPhaseHandler();
        oppLookaheads++;
        try {
            settleStack(g, p);
            if (g.isGameOver() || !p.isInGame()) return;
            if (!ph.devAdvanceThroughTurnEnd(PhaseType.MAIN1, () -> settleStack(g, p))) return;
            if (g.isGameOver() || !p.isInGame()) return;
            Player cur = ph.getPlayerTurn();
            if (cur != null && cur != p && cur.isInGame() && ph.is(PhaseType.MAIN1)
                && cur.getController() instanceof PlayerControllerAi oppAi) {
                // Critical: disable nested Forge GameSimulator inside our MCTS rollout!
                oppAi.getAi().setUseSimulation(null);
                for (int k = 0; k < 2 && !g.isGameOver() && p.isInGame() && cur.isInGame(); k++) {
                    List<SpellAbility> plays = oppAi.chooseSpellAbilityToPlay();
                    if (plays == null || plays.isEmpty()) break;
                    if (!oppAi.playChosenSpellAbility(plays.get(0))) break;
                    settleStack(g, p);
                }
            }
        } catch (RuntimeException ignored) {
            // Safe best-effort lookahead; evaluate whatever state was reached
        }
    }

    private static void advanceCrossCombat(Game g, Player p, Route route, boolean fromAttack) {
        PhaseHandler ph = g.getPhaseHandler();
        if (fromAttack) {
            Combat combat = ph.getCombat();
            if (combat == null || !ph.is(PhaseType.COMBAT_DECLARE_ATTACKERS)) {
                throw new IllegalStateException("missing attack root");
            }
            combat.clearAttackers();
            combat.initConstraints();
            ph.devDeclareAttackers();
        }
        int endedCombats = 0;
        int initialTurn = ph.getTurn();
        for (int step = 0; step < 24 && !g.isGameOver() && p.isInGame(); step++) {
            settleStack(g, p);
            if (g.isGameOver() || ph.getTurn() != initialTurn || ph.is(PhaseType.MAIN2)) return;
            boolean atEnd = ph.is(PhaseType.COMBAT_END);
            if (atEnd && ++endedCombats >= 2) return;
            if (!ph.searchNextPhase()) return;
            if (atEnd && ph.is(PhaseType.COMBAT_BEGIN)) route.extraCombat = true;
        }
    }

    private static void advanceBlockCombat(Game g, Player p) {
        PhaseHandler ph = g.getPhaseHandler();
        ph.searchDeclareBlockers();
        int initialTurn = ph.getTurn();
        for (int step = 0; step < 10 && !g.isGameOver() && p.isInGame(); step++) {
            settleStack(g, p);
            if (g.isGameOver() || !p.isInGame()
                || ph.getTurn() != initialTurn
                || ph.is(PhaseType.COMBAT_END)
                || ph.is(PhaseType.MAIN2)) {
                return;
            }
            if (!ph.searchNextPhase()) return;
        }
    }

    private static double evaluateLeaf(
        Game g, Player p, GameStateEvaluator eval, int initialStaticScore, double rootNnV, double surfaceCode,
        double initialHoldReadiness
    ) {
        if (g.isGameOver() || !p.isInGame()) {
            boolean won = p.isInGame() && !p.hasLost();
            return won ? 1.0 : -1.0;
        }
        double staticVal = Math.tanh(((double) eval.searchStaticScore(g, p).value - initialStaticScore) / 400.0);
        if (COUNTER_HOLD_BONUS > 0.0 && initialHoldReadiness >= 0.0) {
            double holdDelta = COUNTER_HOLD_BONUS * (EdhFeatures.counterHoldReadiness(p) - initialHoldReadiness);
            staticVal = Math.max(-1.0, Math.min(1.0, staticVal + holdDelta));
        }
        if (NN_VALUE_WEIGHT <= 0.0 || AlphaZeroDriver.currentNet().isLinearOnly()) {
            return staticVal;
        }
        double nnVal = AlphaZeroDriver.currentNet().evaluateValue(AlphaZeroDriver.encodeForSeat(p, surfaceCode));
        double nnDelta = Math.tanh((nnVal - rootNnV) * 2.5);
        return NN_VALUE_WEIGHT * nnDelta + (1.0 - NN_VALUE_WEIGHT) * staticVal;
    }

    private static int runCrossCombatTrial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, boolean fromAttack, String forcedRootKey, double rootNnV,
        Map<String, List<GameObject>> rootBeamTargets, Map<String, EdhCombat.Plan> rootPlans
    ) {
        GameSimulator sim = GameSimulator.forRollout(live.getGame(), live, false);
        Game g = sim.getSimulatedGameState();
        Player p = sim.getSimulatedAiPlayer();
        if (g == live.getGame() || !g.isSimulationCopy() || p == live) {
            throw new IllegalStateException("simulation identity violation");
        }
        var copier = sim.getGameCopier();
        g.getPhaseHandler().searchCopySchedule(live.getGame().getPhaseHandler());
        for (Card old : live.getGame().getCardsIn(ZoneType.Battlefield)) {
            Card c = copier.find(old);
            if (c != null) c.getDamageHistory().searchCopyAttackHistory(old.getDamageHistory(), copier::find);
        }
        HiddenInfoShuffler.shuffle(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = eval.searchStaticScore(g, p).value;
        double initialHold = fromAttack ? -1.0 : EdhFeatures.counterHoldReadiness(p);
        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey, rootBeamTargets);
        if (!fromAttack) {
            int maxSteps = Math.max(1, MAX_DEPTH - 1);
            int comboCap = Math.max(maxSteps, COMBO_MAX_DEPTH);
            for (int d = 0; d < maxSteps; d++) {
                if (g.isGameOver() || !p.isInGame()
                    || g.getPhaseHandler().getPhase() != PhaseType.MAIN1
                    || !g.getStack().isEmpty()) {
                    break;
                }
                int prevMana = EdhFeatures.trueAvailableMana(p);
                int prevHand = p.getCardsIn(ZoneType.Hand).size();
                int prevUntapped = countUntappedPerms(p);
                EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
                List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
                if (d > 0 && menu.size() <= 2) break;
                if (menu.isEmpty()) break;
                Choice c = route.decide(buildPriorityChoices(p, obs, menu, null, !route.isForcedRoot()));
                Step step = applyMainStep(g, p, c.move(), c.beamTargets());
                if (step == Step.INVALID) {
                    if (d == 0) {
                        route.backup(-1.0, false);
                        return 0;
                    }
                    route.popLast();
                    break;
                }
                if (step == Step.PASS) break;
                if (maxSteps < comboCap && comboStepTriggered(c.move(), p, prevMana, prevHand, prevUntapped)) {
                    maxSteps++;
                    comboExtended++;
                }
            }
        }
        if (!g.isGameOver() && p.isInGame()) {
            CombatProjection proj = new CombatProjection(g, p, route, rootPlans);
            p.runWithController(() -> advanceCrossCombat(g, p, route, fromAttack), proj);
        }
        if (!fromAttack && !g.isGameOver() && p.isInGame() && shouldRunOppLookahead(seed)) {
            advanceOneOpponentTurn(g, p);
        }
        if (route.edges.isEmpty()) return 0;
        double value = evaluateLeaf(g, p, eval, initialStatic, rootNnV, fromAttack ? 0.5 : 0.0, initialHold);
        route.backup(value, true);
        if (route.extraCombat) extraCombats++;
        return route.edges.size();
    }

    private static int runBlockTrial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, String forcedRootKey, double rootNnV, Map<String, EdhCombat.Plan> rootPlans
    ) {
        GameSimulator sim = GameSimulator.forRollout(live.getGame(), live, false);
        Game g = sim.getSimulatedGameState();
        Player p = sim.getSimulatedAiPlayer();
        if (g == live.getGame() || !g.isSimulationCopy() || p == live) {
            throw new IllegalStateException("simulation identity violation");
        }
        var copier = sim.getGameCopier();
        g.getPhaseHandler().searchCopySchedule(live.getGame().getPhaseHandler());
        for (Card old : live.getGame().getCardsIn(ZoneType.Battlefield)) {
            Card c = copier.find(old);
            if (c != null) c.getDamageHistory().searchCopyAttackHistory(old.getDamageHistory(), copier::find);
        }
        HiddenInfoShuffler.shuffle(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = eval.searchStaticScore(g, p).value;
        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey);
        BlockProjection proj = new BlockProjection(g, p, route, rootPlans);
        p.runWithController(() -> advanceBlockCombat(g, p), proj);
        if (route.edges.isEmpty()) return 0;
        double value = evaluateLeaf(g, p, eval, initialStatic, rootNnV, 1.0, -1.0);
        route.backup(value, true);
        return route.edges.size();
    }

    private static int runMain2Trial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, String forcedRootKey, double rootNnV, Map<String, List<GameObject>> rootBeamTargets
    ) {
        GameSimulator sim = GameSimulator.forRollout(live.getGame(), live, false);
        Game g = sim.getSimulatedGameState();
        Player p = sim.getSimulatedAiPlayer();
        if (g == live.getGame() || !g.isSimulationCopy() || p == live) {
            throw new IllegalStateException("simulation identity violation");
        }
        g.getPhaseHandler().searchCopySchedule(live.getGame().getPhaseHandler());
        HiddenInfoShuffler.shuffle(g, sim.getGameCopier(), live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;
        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = eval.searchStaticScore(g, p).value;
        double initialHold = EdhFeatures.counterHoldReadiness(p);

        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey, rootBeamTargets);
        boolean valid = true;
        int maxSteps = MAX_DEPTH;
        int comboCap = Math.max(maxSteps, COMBO_MAX_DEPTH);
        for (int depth = 0; depth < maxSteps; depth++) {
            int prevMana = EdhFeatures.trueAvailableMana(p);
            int prevHand = p.getCardsIn(ZoneType.Hand).size();
            int prevUntapped = countUntappedPerms(p);
            EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
            List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
            if ((menu.size() <= 2 && depth > 0) || menu.isEmpty()) break;
            List<Choice> opts = buildPriorityChoices(p, obs, menu, null, !route.isForcedRoot());
            Choice c = route.decide(opts);
            Edge edge = route.edges.get(route.edges.size() - 1);
            Step step = applyMainStep(g, p, c.move(), c.beamTargets());
            if (step == Step.INVALID) {
                if (depth == 0) {
                    valid = false;
                } else {
                    route.popLast();
                }
                break;
            }
            if (step == Step.PASS || g.isGameOver() || !p.isInGame()) break;
            boolean extended = maxSteps < comboCap && comboStepTriggered(c.move(), p, prevMana, prevHand, prevUntapped);
            if (extended) {
                maxSteps++;
                comboExtended++;
            } else if (edge.visits == 0) {
                break;
            }
        }
        if (valid && !g.isGameOver() && p.isInGame() && shouldRunOppLookahead(seed)) {
            advanceOneOpponentTurn(g, p);
        }
        if (route.edges.isEmpty()) return 0;
        double value = valid ? evaluateLeaf(g, p, eval, initialStatic, rootNnV, 0.0, initialHold) : -1.0;
        route.backup(value, valid);
        return valid ? route.edges.size() : 0;
    }

    /** Opponent End-Step Empty-Stack rollout: tests flash threats, EOT instant draw/tutors/removal vs passing! */
    private static int runEndStepTrial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, String forcedRootKey, double rootNnV, Map<String, List<GameObject>> rootBeamTargets
    ) {
        GameSimulator sim = GameSimulator.forRollout(live.getGame(), live, false);
        Game g = sim.getSimulatedGameState();
        Player p = sim.getSimulatedAiPlayer();
        if (g == live.getGame() || !g.isSimulationCopy() || p == live) {
            throw new IllegalStateException("simulation identity violation");
        }
        g.getPhaseHandler().searchCopySchedule(live.getGame().getPhaseHandler());
        HiddenInfoShuffler.shuffle(g, sim.getGameCopier(), live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = eval.searchStaticScore(g, p).value;
        double initialHold = EdhFeatures.counterHoldReadiness(p);
        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey, rootBeamTargets);

        EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
        List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
        if (menu.isEmpty()) return 0;
        Choice c = route.decide(buildPriorityChoices(p, obs, menu, null, !route.isForcedRoot()));
        Step step = applyMainStep(g, p, c.move(), c.beamTargets());
        if (step == Step.INVALID) {
            route.backup(-1.0, false);
            return 0;
        }
        settleStack(g, p);
        if (!g.isGameOver() && p.isInGame() && shouldRunOppLookahead(seed)) {
            advanceOneOpponentTurn(g, p);
        }
        if (route.edges.isEmpty()) return 0;
        double value = evaluateLeaf(g, p, eval, initialStatic, rootNnV, 0.0, initialHold);
        route.backup(value, true);
        return route.edges.size();
    }

    /** Stack-Response & Own-Stack Hold-Priority rollout (`copyStack = true`). */
    private static int runStackResponseTrial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, String forcedRootKey, double rootNnV, Map<String, List<GameObject>> rootBeamTargets
    ) {
        GameSimulator sim = GameSimulator.forRollout(live.getGame(), live, true);
        Game g = sim.getSimulatedGameState();
        Player p = sim.getSimulatedAiPlayer();
        if (g == live.getGame() || !g.isSimulationCopy() || p == live) {
            throw new IllegalStateException("simulation identity violation");
        }
        var copier = sim.getGameCopier();
        g.getPhaseHandler().searchCopySchedule(live.getGame().getPhaseHandler());
        for (Card old : live.getGame().getCardsIn(ZoneType.Battlefield)) {
            Card c = copier.find(old);
            if (c != null) {
                c.getDamageHistory().searchCopyAttackHistory(old.getDamageHistory(), copier::find);
            }
        }
        HiddenInfoShuffler.shuffle(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        if (g.getStack().isEmpty()) {
            return 0;
        }
        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = eval.searchStaticScore(g, p).value;
        double initialHold = EdhFeatures.counterHoldReadiness(p);

        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey, rootBeamTargets);
        EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
        List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
        if (menu.isEmpty()) return 0;
        Choice c = route.decide(buildPriorityChoices(p, obs, menu, null, !route.isForcedRoot()));
        Step step = applyMainStep(g, p, c.move(), c.beamTargets());
        if (step == Step.INVALID) {
            route.backup(-1.0, false);
            return 0;
        }
        settleStack(g, p);
        if (route.edges.isEmpty()) return 0;
        double value = evaluateLeaf(g, p, eval, initialStatic, rootNnV, 0.0, initialHold);
        route.backup(value, true);
        return route.edges.size();
    }

    /**
     * MA Gumbel Top-k Stochastic Beam Root Expansion:
     * Expands combinatorial multi-target moves in `baseChoices` into up to `BEAM_WIDTH` concrete
     * target-assignment arms (sharing the parent move's prior mass via normalized beam log-probs).
     */
    private record BeamRoot(
        List<Choice> choices,
        double[] trueLogProbs,
        double[] truePriorProbs,
        double[] exploreLogProbs,
        Map<String, List<GameObject>> beamTargetsByKey
    ) {}

    private static BeamRoot expandMultiTargetBeamArms(
        Player p, AlphaZeroNet net, List<Choice> baseChoices,
        double[] baseTrueLogProbs, double[] baseTruePriorProbs, double[] baseExploreLogProbs
    ) {
        if (net == null || !net.isV5() || BEAM_WIDTH <= 1) {
            return new BeamRoot(baseChoices, baseTrueLogProbs, baseTruePriorProbs, baseExploreLogProbs, null);
        }
        boolean anyMulti = false;
        for (Choice c : baseChoices) {
            if (c.move() != null && c.move().isMultiTarget) {
                anyMulti = true;
                break;
            }
        }
        if (!anyMulti) {
            return new BeamRoot(baseChoices, baseTrueLogProbs, baseTruePriorProbs, baseExploreLogProbs, null);
        }

        List<Choice> expChoices = new ArrayList<>(baseChoices.size() + 6);
        List<Double> expTrueLog = new ArrayList<>(baseChoices.size() + 6);
        List<Double> expTruePrior = new ArrayList<>(baseChoices.size() + 6);
        List<Double> expExploreLog = new ArrayList<>(baseChoices.size() + 6);
        Map<String, List<GameObject>> beamMap = new HashMap<>();
        int expandedSpells = 0;

        for (int i = 0; i < baseChoices.size(); i++) {
            Choice c = baseChoices.get(i);
            if (c.move() != null && c.move().isMultiTarget && expandedSpells < 3) {
                List<AlphaZeroDriver.BeamAssignment> beams =
                    AlphaZeroDriver.sampleTopKTargetsForMove(p, c.move().sa, c.move().xValue, BEAM_WIDTH);
                if (beams.size() >= 2) {
                    expandedSpells++;
                    beamExpanded++;
                    double[] bLogits = new double[beams.size()];
                    for (int bi = 0; bi < beams.size(); bi++) bLogits[bi] = beams.get(bi).logProb();
                    double[] bLogP = AlphaZeroNet.logSoftmax(bLogits);
                    double[] bProb = AlphaZeroNet.expProbs(bLogP);
                    for (int bi = 0; bi < beams.size(); bi++) {
                        String bKey = c.key() + "|b" + bi;
                        List<GameObject> tgts = beams.get(bi).targets();
                        expChoices.add(new Choice(bKey, c.move(), c.prior() * bProb[bi], c.origIdx(), tgts));
                        expTrueLog.add(baseTrueLogProbs[i] + bLogP[bi]);
                        expTruePrior.add(baseTruePriorProbs[i] * bProb[bi]);
                        expExploreLog.add(baseExploreLogProbs[i] + bLogP[bi]);
                        beamMap.put(bKey, tgts);
                    }
                    continue;
                } else if (beams.size() == 1) {
                    String bKey = c.key() + "|b0";
                    List<GameObject> tgts = beams.get(0).targets();
                    expChoices.add(new Choice(bKey, c.move(), c.prior(), c.origIdx(), tgts));
                    expTrueLog.add(baseTrueLogProbs[i]);
                    expTruePrior.add(baseTruePriorProbs[i]);
                    expExploreLog.add(baseExploreLogProbs[i]);
                    beamMap.put(bKey, tgts);
                    continue;
                }
            }
            expChoices.add(c);
            expTrueLog.add(baseTrueLogProbs[i]);
            expTruePrior.add(baseTruePriorProbs[i]);
            expExploreLog.add(baseExploreLogProbs[i]);
        }
        double[] tLog = new double[expChoices.size()];
        double[] tPrior = new double[expChoices.size()];
        double[] eLog = new double[expChoices.size()];
        for (int i = 0; i < expChoices.size(); i++) {
            tLog[i] = expTrueLog.get(i);
            tPrior[i] = expTruePrior.get(i);
            eLog[i] = expExploreLog.get(i);
        }
        return new BeamRoot(expChoices, tLog, tPrior, eLog, beamMap.isEmpty() ? null : beamMap);
    }

    public static int chooseStackResponse(Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> live) {
        return chooseStackResponse(p, obs, live, false);
    }

    public static int chooseStackResponse(
        Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> live, boolean isOwnStack
    ) {
        Game g = p.getGame();
        int turn = g.getPhaseHandler().getTurn();
        int actorSeat = AlphaZeroDriver.seatOf(p);
        AlphaZeroDriver.setActiveSeat(p);
        List<double[]> fs = new ArrayList<>(live.size());
        List<Double> offsets = new ArrayList<>(live.size());
        List<Integer> targetSeats = new ArrayList<>(live.size());
        List<Integer> targetEntities = new ArrayList<>(live.size());
        List<Integer> groupIds = new ArrayList<>(live.size());
        for (AlphaZeroDriver.Move m : live) {
            fs.add(m.f);
            offsets.add(m.offset);
            targetSeats.add(m.targetSeat);
            targetEntities.add(m.targetEntity);
            groupIds.add(m.groupId);
        }
        int budget = isOwnStack ? OWN_STACK_SIMS : STACK_SIMS;
        if (budget <= 0 || actorSeat < 0 || actorSeat >= 4) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        int[] turnArr = isOwnStack ? ownStackTurn : stackTurn;
        int[] usesArr = isOwnStack ? ownStackTurnUses : stackTurnUses;
        int maxUses = isOwnStack ? PER_TURN_OWN_STACK : PER_TURN_STACK;
        if (turn != turnArr[actorSeat]) {
            turnArr[actorSeat] = turn;
            usesArr[actorSeat] = 0;
        }
        if (usesArr[actorSeat] >= maxUses) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        usesArr[actorSeat]++;
        if (isOwnStack) ownStackWindows++;
        else stackWindows++;

        AlphaZeroNet net = AlphaZeroDriver.netFor(p);
        AlphaZeroNet.EncodedObs enc = net.encodeObservation(obs);
        double nnV = net.valueFromEncoded(enc);
        double[] logits = net.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        double[] effLogits = AlphaZeroDriver.applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueLogProbs = net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(logits, groupIds) : AlphaZeroNet.logSoftmax(logits);
        double[] truePriorProbs = AlphaZeroNet.expProbs(trueLogProbs);
        double[] exploreLogProbs = (effLogits == logits)
            ? trueLogProbs
            : (net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(effLogits, groupIds) : AlphaZeroNet.logSoftmax(effLogits));
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        long salt = (long) (stackWindows + ownStackWindows) * 0x7F4A7C159E3779B9L;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        int surfType = isOwnStack ? 4 : 3;
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, budget, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
                    (simSeed, forcedKey) -> {
                        stackTrials++;
                        try {
                            int d = runStackResponseTrial(p, root, keys, null, simSeed, forcedKey, nnV, br.beamTargetsByKey());
                            if (d > 0) stackValid++;
                            else stackFailed++;
                            return d;
                        } catch (RuntimeException ex) {
                            stackFailed++;
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during stack-response MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, surfType);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < budget; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    stackTrials++;
                    try {
                        if (runStackResponseTrial(p, root, keys, noisyPriors, simSeed, null, nnV, br.beamTargetsByKey()) > 0) stackValid++;
                        else stackFailed++;
                    } catch (RuntimeException ex) {
                        stackFailed++;
                        recordError(ex);
                    }
                }
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during stack-response MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, surfType);
            }
        } finally {
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    /** V5 Opponent End-Step Empty-Stack MCTS root. */
    public static int chooseEndStep(Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> live) {
        Game g = p.getGame();
        int turn = g.getPhaseHandler().getTurn();
        int actorSeat = AlphaZeroDriver.seatOf(p);
        AlphaZeroDriver.setActiveSeat(p);
        List<double[]> fs = new ArrayList<>(live.size());
        List<Double> offsets = new ArrayList<>(live.size());
        List<Integer> targetSeats = new ArrayList<>(live.size());
        List<Integer> targetEntities = new ArrayList<>(live.size());
        List<Integer> groupIds = new ArrayList<>(live.size());
        for (AlphaZeroDriver.Move m : live) {
            fs.add(m.f);
            offsets.add(m.offset);
            targetSeats.add(m.targetSeat);
            targetEntities.add(m.targetEntity);
            groupIds.add(m.groupId);
        }
        if (END_STEP_SIMS <= 0 || actorSeat < 0 || actorSeat >= 4) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        if (turn != endStepTurn[actorSeat]) {
            endStepTurn[actorSeat] = turn;
            endStepTurnUses[actorSeat] = 0;
        }
        if (endStepTurnUses[actorSeat] >= PER_TURN_END_STEP) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        endStepTurnUses[actorSeat]++;
        endStepWindows++;

        AlphaZeroNet net = AlphaZeroDriver.netFor(p);
        AlphaZeroNet.EncodedObs enc = net.encodeObservation(obs);
        double nnV = net.valueFromEncoded(enc);
        double[] logits = net.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        double[] effLogits = AlphaZeroDriver.applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueLogProbs = net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(logits, groupIds) : AlphaZeroNet.logSoftmax(logits);
        double[] truePriorProbs = AlphaZeroNet.expProbs(trueLogProbs);
        double[] exploreLogProbs = (effLogits == logits)
            ? trueLogProbs
            : (net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(effLogits, groupIds) : AlphaZeroNet.logSoftmax(effLogits));
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        long salt = (long) endStepWindows * 0x517cc1b727220a95L;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, END_STEP_SIMS, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
                    (simSeed, forcedKey) -> {
                        endStepTrials++;
                        try {
                            int d = runEndStepTrial(p, root, keys, null, simSeed, forcedKey, nnV, br.beamTargetsByKey());
                            if (d > 0) endStepValid++;
                            return d;
                        } catch (RuntimeException ex) {
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during end-step MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, 5);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < END_STEP_SIMS; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    endStepTrials++;
                    try {
                        if (runEndStepTrial(p, root, keys, noisyPriors, simSeed, null, nnV, br.beamTargetsByKey()) > 0) endStepValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during end-step MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, 5);
            }
        } finally {
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    public static int choosePriority(Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> live) {
        Game g = p.getGame();
        int turn = g.getPhaseHandler().getTurn();
        int actorSeat = AlphaZeroDriver.seatOf(p);
        AlphaZeroDriver.setActiveSeat(p);
        List<double[]> fs = new ArrayList<>(live.size());
        List<Double> offsets = new ArrayList<>(live.size());
        List<Integer> targetSeats = new ArrayList<>(live.size());
        List<Integer> targetEntities = new ArrayList<>(live.size());
        List<Integer> groupIds = new ArrayList<>(live.size());
        for (AlphaZeroDriver.Move m : live) {
            fs.add(m.f);
            offsets.add(m.offset);
            targetSeats.add(m.targetSeat);
            targetEntities.add(m.targetEntity);
            groupIds.add(m.groupId);
        }
        if (actorSeat < 0 || actorSeat >= 4) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        if (turn != mainTurn[actorSeat]) {
            mainTurn[actorSeat] = turn;
            mainTurnUses[actorSeat] = 0;
        }
        if (mainTurnUses[actorSeat] >= PER_TURN_MAIN) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        mainTurnUses[actorSeat]++;
        mainWindows++;

        AlphaZeroNet net = AlphaZeroDriver.netFor(p);
        AlphaZeroNet.EncodedObs enc = net.encodeObservation(obs);
        double nnV = net.valueFromEncoded(enc);
        double[] logits = net.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        double[] effLogits = AlphaZeroDriver.applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueLogProbs = net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(logits, groupIds) : AlphaZeroNet.logSoftmax(logits);
        double[] truePriorProbs = AlphaZeroNet.expProbs(trueLogProbs);
        double[] exploreLogProbs = (effLogits == logits)
            ? trueLogProbs
            : (net.isV3() ? AlphaZeroNet.hierarchicalLogSoftmax(effLogits, groupIds) : AlphaZeroNet.logSoftmax(effLogits));
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        boolean isMain1 = g.getPhaseHandler().getPhase() == PhaseType.MAIN1;
        long salt = (long) mainWindows * 0x9E3779B97F4A7C15L;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, MAIN_SIMS, GUMBEL_MAX_ACTIONS, vRoot, salt,
                    (simSeed, forcedKey) -> {
                        mainTrials++;
                        try {
                            int depth = isMain1
                                ? runCrossCombatTrial(p, root, keys, null, simSeed, false, forcedKey, nnV, br.beamTargetsByKey(), null)
                                : runMain2Trial(p, root, keys, null, simSeed, forcedKey, nnV, br.beamTargetsByKey());
                            if (depth > 0) {
                                mainValid++;
                                if (depth >= 2) mainDeep++;
                            } else {
                                mainFailed++;
                            }
                            return depth;
                        } catch (RuntimeException ex) {
                            mainFailed++;
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during main-phase MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, 0);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < MAIN_SIMS; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    mainTrials++;
                    try {
                        int depth = isMain1
                            ? runCrossCombatTrial(p, root, keys, noisyPriors, simSeed, false, null, nnV, br.beamTargetsByKey(), null)
                            : runMain2Trial(p, root, keys, noisyPriors, simSeed, null, nnV, br.beamTargetsByKey());
                        if (depth > 0) {
                            mainValid++;
                            if (depth >= 2) mainDeep++;
                        } else {
                            mainFailed++;
                        }
                    } catch (RuntimeException ex) {
                        mainFailed++;
                        recordError(ex);
                    }
                }
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during main-phase MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, 0);
            }
        } finally {
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    public static int chooseAttack(Player p, EdhFeatures.Observation obs, List<EdhCombat.Plan> plans) {
        Game g = p.getGame();
        int actorSeat = AlphaZeroDriver.seatOf(p);
        AlphaZeroDriver.setActiveSeat(p);
        List<double[]> fs = new ArrayList<>(plans.size());
        List<Integer> targetSeats = new ArrayList<>(plans.size());
        List<Integer> targetEntities = new ArrayList<>(plans.size());
        List<Integer> groupIds = new ArrayList<>(plans.size());
        for (int i = 0; i < plans.size(); i++) {
            EdhCombat.Plan pl = plans.get(i);
            fs.add(pl.f);
            targetSeats.add(pl.targetSeat);
            targetEntities.add(pl.targetEntity);
            groupIds.add(i);
        }
        List<Double> offsets = Collections.nCopies(plans.size(), 0.0);

        if (ATTACK_SIMS <= 0 || g.isSimulationCopy() || actorSeat < 0 || actorSeat >= 4
            || !isSupportedPlayerCount(g) || g.getPlayers().size() < 2
            || !g.getPhaseHandler().isPlayerTurn(p)) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "attack");
        }
        int turn = g.getPhaseHandler().getTurn();
        if (turn != atkTurn[actorSeat]) {
            atkTurn[actorSeat] = turn;
            atkTurnUses[actorSeat] = 0;
        }
        if (atkTurnUses[actorSeat] >= PER_TURN_ATTACK) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "attack");
        }
        atkTurnUses[actorSeat]++;
        atkRoots++;

        AlphaZeroNet net = AlphaZeroDriver.netFor(p);
        AlphaZeroNet.EncodedObs enc = net.encodeObservation(obs);
        double nnV = net.valueFromEncoded(enc);
        double[] logits = net.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        double[] effLogits = AlphaZeroDriver.applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueLogProbs = AlphaZeroNet.logSoftmax(logits);
        double[] truePriorProbs = AlphaZeroNet.expProbs(trueLogProbs);
        double[] exploreLogProbs = (effLogits == logits) ? trueLogProbs : AlphaZeroNet.logSoftmax(effLogits);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        List<Choice> choices = buildCombatChoices(p, obs, plans, truePriorProbs, true);
        Set<String> keys = new HashSet<>();
        Map<String, EdhCombat.Plan> rootPlans = new HashMap<>(plans.size() * 2);
        for (int i = 0; i < choices.size(); i++) {
            String k = choices.get(i).key();
            keys.add(k);
            rootPlans.put(k, plans.get(i));
        }

        Node root = new Node();
        long salt = (long) atkRoots * 0x5DEECE66DL;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(choices.size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    choices, exploreLogProbs, gumbel, root, ATTACK_SIMS, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
                    (simSeed, forcedKey) -> {
                        atkTrials++;
                        try {
                            int d = runCrossCombatTrial(p, root, keys, null, simSeed, true, forcedKey, nnV, null, rootPlans);
                            if (d > 0) atkValid++;
                            return d;
                        } catch (RuntimeException ex) {
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during attack MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "attack", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, trueLogProbs, truePriorProbs, truePriorProbs, gumbel, finalists, nnV, priorBest, 1);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(choices);
                for (int i = 0; i < ATTACK_SIMS; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    atkTrials++;
                    try {
                        if (runCrossCombatTrial(p, root, keys, noisyPriors, simSeed, true, null, nnV, null, rootPlans) > 0) atkValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during attack MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "attack", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, truePriorProbs, nnV, priorBest, 1);
            }
        } finally {
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    public static int chooseBlock(Player p, EdhFeatures.Observation obs, List<EdhCombat.Plan> plans) {
        Game g = p.getGame();
        int actorSeat = AlphaZeroDriver.seatOf(p);
        AlphaZeroDriver.setActiveSeat(p);
        List<double[]> fs = new ArrayList<>(plans.size());
        List<Integer> targetSeats = new ArrayList<>(plans.size());
        List<Integer> targetEntities = new ArrayList<>(plans.size());
        List<Integer> groupIds = new ArrayList<>(plans.size());
        for (int i = 0; i < plans.size(); i++) {
            EdhCombat.Plan pl = plans.get(i);
            fs.add(pl.f);
            targetSeats.add(pl.targetSeat);
            targetEntities.add(pl.targetEntity);
            groupIds.add(i);
        }
        List<Double> offsets = Collections.nCopies(plans.size(), 0.0);

        if (BLOCK_SIMS <= 0 || g.isSimulationCopy() || actorSeat < 0 || actorSeat >= 4
            || !isSupportedPlayerCount(g) || g.getPlayers().size() < 2
            || g.getPhaseHandler().isPlayerTurn(p)
            || !g.getPhaseHandler().is(PhaseType.COMBAT_DECLARE_BLOCKERS)) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "block");
        }
        int turn = g.getPhaseHandler().getTurn();
        if (turn != blkTurn[actorSeat]) {
            blkTurn[actorSeat] = turn;
            blkTurnUses[actorSeat] = 0;
        }
        if (blkTurnUses[actorSeat] >= PER_TURN_BLOCK) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "block");
        }
        blkTurnUses[actorSeat]++;
        blkRoots++;

        AlphaZeroNet net = AlphaZeroDriver.netFor(p);
        AlphaZeroNet.EncodedObs enc = net.encodeObservation(obs);
        double nnV = net.valueFromEncoded(enc);
        double[] logits = net.scoreActionsEncoded(enc, fs, offsets, targetSeats, targetEntities);
        double[] effLogits = AlphaZeroDriver.applyExplorationPenalty(actorSeat, fs, logits);
        double[] trueLogProbs = AlphaZeroNet.logSoftmax(logits);
        double[] truePriorProbs = AlphaZeroNet.expProbs(trueLogProbs);
        double[] exploreLogProbs = (effLogits == logits) ? trueLogProbs : AlphaZeroNet.logSoftmax(effLogits);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        List<Choice> choices = buildCombatChoices(p, obs, plans, truePriorProbs, false);
        Set<String> keys = new HashSet<>();
        Map<String, EdhCombat.Plan> rootPlans = new HashMap<>(plans.size() * 2);
        for (int i = 0; i < choices.size(); i++) {
            String k = choices.get(i).key();
            keys.add(k);
            rootPlans.put(k, plans.get(i));
        }

        Node root = new Node();
        long salt = (long) blkRoots * 0x2545F4914F6CDD1DL;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(choices.size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    choices, exploreLogProbs, gumbel, root, BLOCK_SIMS, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
                    (simSeed, forcedKey) -> {
                        blkTrials++;
                        try {
                            int d = runBlockTrial(p, root, keys, null, simSeed, forcedKey, nnV, rootPlans);
                            if (d > 0) blkValid++;
                            return d;
                        } catch (RuntimeException ex) {
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during block MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "block", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, trueLogProbs, truePriorProbs, truePriorProbs, gumbel, finalists, nnV, priorBest, 2);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(choices);
                for (int i = 0; i < BLOCK_SIMS; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    blkTrials++;
                    try {
                        if (runBlockTrial(p, root, keys, noisyPriors, simSeed, null, nnV, rootPlans) > 0) blkValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during block MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "block", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, truePriorProbs, nnV, priorBest, 2);
            }
        } finally {
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    private static List<Integer> runGumbelSequentialHalving(
        List<Choice> choices, double[] logProbs, double[] gumbel, Node root,
        int simBudget, int maxConsidered, double vRoot, long salt, TrialRunner runner
    ) {
        int n = choices.size();
        int m = Math.min(n, Math.max(2, Math.min(maxConsidered, Math.max(2, simBudget / 2))));
        List<Integer> active = new ArrayList<>(n);
        for (int i = 0; i < n; i++) active.add(i);
        active.sort((a, b) -> Double.compare(gumbel[b] + logProbs[b], gumbel[a] + logProbs[a]));
        if (active.size() > m) {
            active = new ArrayList<>(active.subList(0, m));
        }

        int numPhases = Math.max(1, (int) Math.ceil(Math.log(active.size()) / Math.log(2.0)));
        int remaining = simBudget;
        long roundIdx = 0;

        for (int phase = 0; phase < numPhases && remaining > 0; phase++) {
            int k = active.size();
            int phasesLeft = numPhases - phase;
            if (phase == numPhases - 1 || k <= 2) {
                while (remaining > 0) {
                    long simSeed = gameSeed ^ salt ^ ((roundIdx++) * 0x632be59bd9b4e019L);
                    for (int idx : active) {
                        if (remaining <= 0) break;
                        MyRandom.setRandom(new Random(simSeed));
                        runner.run(simSeed, choices.get(idx).key());
                        remaining--;
                    }
                }
                break;
            }
            int visitsPerAction = Math.max(1, remaining / (phasesLeft * k));
            for (int r = 0; r < visitsPerAction && remaining > 0; r++) {
                long simSeed = gameSeed ^ salt ^ ((roundIdx++) * 0x632be59bd9b4e019L);
                for (int idx : active) {
                    if (remaining <= 0) break;
                    MyRandom.setRandom(new Random(simSeed));
                    runner.run(simSeed, choices.get(idx).key());
                    remaining--;
                }
            }
            if (k > 2) {
                double maxN = maxValidVisits(root, choices);
                int nextK = Math.max(2, k / 2);
                active.sort((a, b) -> Double.compare(
                    gumbel[b] + logProbs[b] + sigma(edgeQ(root, choices.get(b).key(), vRoot), maxN),
                    gumbel[a] + logProbs[a] + sigma(edgeQ(root, choices.get(a).key(), vRoot), maxN)
                ));
                active = new ArrayList<>(active.subList(0, nextK));
            }
        }
        return active;
    }

    private static double[] aggregateBeamPi(int baseSize, List<Choice> choices, double[] armPi) {
        if (choices.size() == baseSize) return armPi;
        double[] out = new double[baseSize];
        double sum = 0.0;
        for (int i = 0; i < choices.size(); i++) {
            int oi = choices.get(i).origIdx();
            if (oi >= 0 && oi < baseSize) {
                out[oi] += armPi[i];
                sum += armPi[i];
            }
        }
        if (sum > 0.0) {
            for (int i = 0; i < baseSize; i++) out[i] /= sum;
        }
        return out;
    }

    private static int finalizeGumbelRoot(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> liveMoves,
        List<double[]> fs, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities,
        List<Integer> groupIds, List<Choice> choices, Node root, double[] logProbs,
        double[] basePriorProbs, double[] armPriorProbs, double[] gumbel, List<Integer> finalists,
        double nnV, int priorBest, int surfaceType
    ) {
        int n = choices.size();
        int baseSize = fs.size();
        double sumValidVisits = 0.0;
        double maxValidN = 0.0;
        double sumVisitedPrior = 0.0;
        double weightedQ = 0.0;
        int viable = 0;

        for (int i = 0; i < n; i++) {
            Edge e = root.edges.get(choices.get(i).key());
            if (e != null && e.valid > 0) {
                viable++;
                sumValidVisits += e.valid;
                if (e.valid > maxValidN) maxValidN = e.valid;
                double q = e.validSum / e.valid;
                sumVisitedPrior += armPriorProbs[i];
                weightedQ += armPriorProbs[i] * q;
            }
        }

        if (viable < 2 || sumValidVisits <= 0.0) {
            int chosen = AlphaZeroDriver.isGreedySeat(actorSeat) ? priorBest : AlphaZeroDriver.sampleCategorical(basePriorProbs);
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, null, basePriorProbs, nnV, nnV, chosen, false);
            return chosen;
        }

        double vRoot = rootValueBaseline(nnV);
        double vMix = (sumVisitedPrior > 1e-8)
            ? (vRoot + (sumValidVisits / sumVisitedPrior) * weightedQ) / (1.0 + sumValidVisits)
            : vRoot;

        double[] completedQ = new double[n];
        double[] improvedLogits = new double[n];
        for (int i = 0; i < n; i++) {
            Edge e = root.edges.get(choices.get(i).key());
            if (e != null && e.valid > 0) {
                completedQ[i] = e.validSum / e.valid;
            } else if (e != null && e.visits > 0) {
                completedQ[i] = -1.0;
            } else {
                completedQ[i] = vMix;
            }
            improvedLogits[i] = logProbs[i] + sigma(completedQ[i], maxValidN);
        }
        double[] armMctsPi = AlphaZeroNet.softmax(improvedLogits);
        double[] mctsPi = aggregateBeamPi(baseSize, choices, armMctsPi);

        int chosenArm = -1;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int idx : finalists) {
            Edge e = root.edges.get(choices.get(idx).key());
            if (e == null || e.valid == 0) continue;
            double score = gumbel[idx] + improvedLogits[idx];
            if (score > bestScore) {
                bestScore = score;
                chosenArm = idx;
            }
        }
        if (chosenArm < 0) {
            for (int i = 0; i < n; i++) {
                Edge e = root.edges.get(choices.get(i).key());
                if (e == null || e.valid == 0) continue;
                double score = gumbel[i] + improvedLogits[i];
                if (score > bestScore) {
                    bestScore = score;
                    chosenArm = i;
                }
            }
        }
        int chosenBase = priorBest;
        if (chosenArm >= 0) {
            Choice winChoice = choices.get(chosenArm);
            chosenBase = (winChoice.origIdx() >= 0 && winChoice.origIdx() < baseSize) ? winChoice.origIdx() : chosenArm;
            if (liveMoves != null && chosenBase < liveMoves.size() && winChoice.beamTargets() != null) {
                liveMoves.get(chosenBase).multiTargets = winChoice.beamTargets();
            }
        }

        recordSearchOutcome(surfaceType, chosenBase != priorBest);
        AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, mctsPi, basePriorProbs, vMix, nnV, chosenBase, true);
        return chosenBase;
    }

    private static int finalizePuctRoot(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> liveMoves,
        List<double[]> fs, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities,
        List<Integer> groupIds, List<Choice> choices, Node root, double[] basePriorProbs,
        double nnV, int priorBest, int surfaceType
    ) {
        int n = choices.size();
        int baseSize = fs.size();
        double[] visits = new double[n];
        double totalValidVisits = 0.0;
        double qWeightedSum = 0.0;
        int viable = 0;

        for (int i = 0; i < n; i++) {
            Edge e = root.edges.get(choices.get(i).key());
            if (e != null && e.valid > 0) {
                viable++;
                visits[i] = e.valid;
                totalValidVisits += e.valid;
                qWeightedSum += (e.validSum / e.valid) * e.valid;
            }
        }

        if (viable < 2 || totalValidVisits <= 0.0) {
            int chosen = AlphaZeroDriver.isGreedySeat(actorSeat) ? priorBest : AlphaZeroDriver.sampleCategorical(basePriorProbs);
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, null, basePriorProbs, nnV, nnV, chosen, false);
            return chosen;
        }

        double[] armMctsPi = new double[n];
        for (int i = 0; i < n; i++) armMctsPi[i] = visits[i] / totalValidVisits;
        double[] mctsPi = aggregateBeamPi(baseSize, choices, armMctsPi);
        double rootQ = qWeightedSum / totalValidVisits;

        int chosenArm;
        double effTemp = AlphaZeroDriver.isGreedySeat(actorSeat) ? 0.0 : TEMP;
        if (effTemp <= 1e-4) {
            chosenArm = 0;
            double bestV = -1.0, bestQ = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                Edge e = root.edges.get(choices.get(i).key());
                if (e == null || e.valid == 0) continue;
                double q = e.validSum / e.valid;
                if (e.valid > bestV || (e.valid == bestV && q > bestQ)) {
                    bestV = e.valid;
                    bestQ = q;
                    chosenArm = i;
                }
            }
        } else {
            double[] tempDist = new double[n];
            double sum = 0.0;
            double invT = 1.0 / effTemp;
            for (int i = 0; i < n; i++) {
                tempDist[i] = visits[i] > 0.0 ? Math.pow(visits[i], invT) : 0.0;
                sum += tempDist[i];
            }
            for (int i = 0; i < n; i++) tempDist[i] /= sum;
            chosenArm = AlphaZeroDriver.sampleCategorical(tempDist);
        }

        Choice winChoice = choices.get(chosenArm);
        int chosenBase = (winChoice.origIdx() >= 0 && winChoice.origIdx() < baseSize) ? winChoice.origIdx() : chosenArm;
        if (liveMoves != null && chosenBase < liveMoves.size() && winChoice.beamTargets() != null) {
            liveMoves.get(chosenBase).multiTargets = winChoice.beamTargets();
        }

        recordSearchOutcome(surfaceType, chosenBase != priorBest);
        AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, mctsPi, basePriorProbs, rootQ, nnV, chosenBase, true);
        return chosenBase;
    }

    private static void recordSearchOutcome(int surfaceType, boolean changed) {
        if (surfaceType == 0) {
            mainSearched++;
            if (changed) mainChanged++;
        } else if (surfaceType == 1) {
            atkSearched++;
            if (changed) atkChanged++;
        } else if (surfaceType == 2) {
            blkSearched++;
            if (changed) blkChanged++;
        } else if (surfaceType == 3) {
            stackSearched++;
            if (changed) stackChanged++;
        } else if (surfaceType == 4) {
            ownStackSearched++;
            if (changed) ownStackChanged++;
        } else {
            endStepSearched++;
            if (changed) endStepChanged++;
        }
    }

    private static double rootValueBaseline(double nnV) {
        // Both staticVal and nnDelta in evaluateLeaf are root-relative improvements centered at 0.0
        return 0.0;
    }

    private static double sigma(double q, double maxVisits) {
        double q01 = 0.5 * (Math.max(-1.0, Math.min(1.0, q)) + 1.0);
        return (GUMBEL_C_VISIT + maxVisits) * GUMBEL_C_SCALE * q01;
    }

    private static double edgeQ(Node root, String key, double fallback) {
        Edge e = root.edges.get(key);
        if (e != null && e.valid > 0) return e.validSum / e.valid;
        if (e != null && e.visits > 0) return -1.0;
        return fallback;
    }

    private static double maxValidVisits(Node root, List<Choice> choices) {
        double best = 0.0;
        for (Choice c : choices) {
            Edge e = root.edges.get(c.key());
            if (e != null && e.valid > best) best = e.valid;
        }
        return best;
    }

    private static double[] sampleGumbelNoise(int k) {
        double[] g = new double[k];
        if (AlphaZeroDriver.isGreedyMode()) return g;
        Random r = AlphaZeroDriver.currentRng();
        for (int i = 0; i < k; i++) {
            double u = Math.max(1e-12, Math.min(1.0 - 1e-12, r.nextDouble()));
            g[i] = -Math.log(-Math.log(u));
        }
        return g;
    }

    private static Map<String, Double> buildRootPriors(List<Choice> choices) {
        if (AlphaZeroDriver.isGreedyMode() || DIR_EPS <= 0.0 || choices.size() <= 1) {
            return null;
        }
        double[] noise = sampleDirichlet(choices.size(), DIR_ALPHA, AlphaZeroDriver.currentRng());
        Map<String, Double> out = new HashMap<>(choices.size() * 2);
        for (int i = 0; i < choices.size(); i++) {
            double mixed = (1.0 - DIR_EPS) * choices.get(i).prior() + DIR_EPS * noise[i];
            out.put(choices.get(i).key(), mixed);
        }
        return out;
    }

    private static double[] sampleDirichlet(int k, double alpha, Random r) {
        double[] g = new double[k];
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            g[i] = sampleGamma(alpha, r);
            sum += g[i];
        }
        if (sum <= 0.0) {
            Arrays.fill(g, 1.0 / k);
            return g;
        }
        for (int i = 0; i < k; i++) g[i] /= sum;
        return g;
    }

    private static double sampleGamma(double alpha, Random r) {
        if (alpha < 1.0) {
            double u = Math.max(1e-12, r.nextDouble());
            return sampleGamma(alpha + 1.0, r) * Math.pow(u, 1.0 / alpha);
        }
        double d = alpha - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x = r.nextGaussian();
            double v = 1.0 + c * x;
            if (v <= 0.0) continue;
            v = v * v * v;
            double u = r.nextDouble();
            if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
            if (Math.log(Math.max(1e-12, u)) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) return d * v;
        }
    }

    private static long fingerprint(Game game) {
        long h = 17;
        for (Player p : game.getRegisteredPlayers()) {
            h = 31 * h + p.getLife();
            for (ZoneType z : List.of(ZoneType.Library, ZoneType.Hand, ZoneType.Command,
                    ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile)) {
                h = 31 * h + z.ordinal();
                for (Card c : p.getCardsIn(z)) {
                    h = 31 * h + c.getId();
                    h = 31 * h + (c.isTapped() ? 1 : 0);
                }
            }
        }
        return h;
    }

    private static void recordError(RuntimeException ex) {
        String loc = ex.getStackTrace().length == 0 ? "?" : ex.getStackTrace()[0].toString();
        errors.merge(ex.getClass().getSimpleName() + "@" + loc, 1, Integer::sum);
    }
}
