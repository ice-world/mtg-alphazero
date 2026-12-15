package forge.ai.anvil;

import forge.ai.AiPlayDecision;
import forge.ai.ComputerUtil;
import forge.ai.ComputerUtilCost;
import forge.ai.PlayerControllerAi;
import forge.ai.simulation.GameSimulator;
import forge.ai.simulation.GameStateEvaluator;
import forge.ai.simulation.HiddenInfoShuffler;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.keyword.Keyword;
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
    private static final int UPKEEP_SIMS = Integer.getInteger("az.mcts.upkeepSims", 0);
    private static final int COMBAT_BEGIN_SIMS = Integer.getInteger("az.mcts.combatBeginSims", 0);
    private static final int MAX_DEPTH = Integer.getInteger("az.mcts.depth", 3);
    private static final int COMBO_MAX_DEPTH = Integer.getInteger("az.mcts.comboMaxDepth", 6);
    private static final int PER_TURN_MAIN = Integer.getInteger("az.mcts.perTurnMain", 3);
    private static final int PER_TURN_ATTACK = Integer.getInteger("az.mcts.perTurnAttack", 2);
    private static final int PER_TURN_BLOCK = Integer.getInteger("az.mcts.perTurnBlock", 2);
    private static final int PER_TURN_STACK = Integer.getInteger("az.mcts.perTurnStack", 3);
    private static final int PER_TURN_OWN_STACK = Integer.getInteger("az.mcts.perTurnOwnStack", 2);
    private static final int PER_TURN_END_STEP = Integer.getInteger("az.mcts.perTurnEndStep", 2);
    private static final int PER_TURN_UPKEEP = Integer.getInteger("az.mcts.perTurnUpkeep", 1);
    private static final int PER_TURN_COMBAT_BEGIN = Integer.getInteger("az.mcts.perTurnCombatBegin", 1);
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
    private static final double PLAYOUT_CAP_FULL_PROB = Double.parseDouble(System.getProperty("az.mcts.playoutCapFullProb", "1.0"));
    private static final int PLAYOUT_CAP_FAST_SIMS = Integer.getInteger("az.mcts.playoutCapFastSims", 6);

    // V8 Frontier Search Upgrades (all backward-compatible defaults so V5/V7 behavior is preserved when disabled)
    private static final boolean GUMBEL_MIN_MAX_NORM = Boolean.parseBoolean(System.getProperty("az.mcts.gumbelMinMaxNorm", "false"));
    private static final double GUMBEL_SIGMA_MIN_SPAN = Double.parseDouble(System.getProperty("az.mcts.gumbelSigmaMinSpan", "0.08"));
    private static final double TRIVIAL_MAX_PRIOR = Double.parseDouble(System.getProperty("az.mcts.trivialMaxPrior", "1.0"));
    private static final double PLAYOUT_CAP_MIN_ENTROPY = Double.parseDouble(System.getProperty("az.mcts.playoutCapMinEntropy", "0.0"));
    private static final boolean QUOTA_FULL_CAP_ONLY = Boolean.parseBoolean(System.getProperty("az.mcts.quotaFullCapOnly", "false"));
    private static final double FULL_CAP_OPP_LOOKAHEAD_PROB = Double.parseDouble(System.getProperty("az.mcts.fullCapOppLookaheadProb", "-1.0"));
    private static final boolean BELIEF_DETERMINIZE = Boolean.parseBoolean(System.getProperty("az.mcts.beliefDeterminize", "false"));
    private static final double GT_CFR_ETA = Double.parseDouble(System.getProperty("az.mcts.gtCfrEta", "0.0"));
    private static final double NN_VALUE_WEIGHT_CAP = Double.parseDouble(System.getProperty("az.mcts.nnValueWeightCap", "1.0"));
    private static final boolean UNCERTAINTY_ADAPTIVE_VAL = Boolean.parseBoolean(System.getProperty("az.mcts.uncertaintyAdaptiveVal", "false"));
    private static final boolean ADAPTIVE_SIMS = Boolean.parseBoolean(System.getProperty("az.mcts.adaptiveSims", "false"));
    private static final int ADAPTIVE_MAX_SIMS = Integer.getInteger("az.mcts.adaptiveMaxSims", 64);
    private static final int LEAF_BATCH_SIZE = Integer.getInteger("az.mcts.leafBatchSize", 1);
    private static final boolean CRACKBACK_LOOKAHEAD = Boolean.parseBoolean(System.getProperty("az.mcts.crackbackLookahead", "false"));
    private static final boolean MULTI_OPP_STACK_RESPONSE = Boolean.parseBoolean(System.getProperty("az.mcts.multiOppStackResponse", "false"));
    private static final double ANTI_KINGMAKING_WEIGHT = Double.parseDouble(System.getProperty("az.mcts.antiKingmakingWeight", "0.0"));

    // V9 Long-Horizon Search Upgrades (all backward-compatible defaults so V5/V7/V8 behavior is preserved when disabled)
    private static final double LEAF_ABS_WEIGHT = Double.parseDouble(System.getProperty("az.mcts.leafAbsWeight", "0.0"));
    private static final boolean ONE_CYCLE_LOOKAHEAD = Boolean.parseBoolean(System.getProperty("az.mcts.oneCycleLookahead", "false"));
    private static final boolean COMBAT_LOOKAHEAD = Boolean.parseBoolean(System.getProperty("az.mcts.combatLookahead", "false"));
    private static final boolean GUARD_TRIVIAL_BYPASS = Boolean.parseBoolean(System.getProperty("az.mcts.guardTrivialBypass", "false"));
    private static final double GAME_BUDGET_SEC = Double.parseDouble(System.getProperty("az.mcts.gameBudgetSec", "0.0"));
    private static final boolean V9_ONLY_SEARCH = Boolean.parseBoolean(System.getProperty("az.mcts.v9OnlySearch", "false"));
    private static final double NON_V9_NN_VALUE_WEIGHT_CAP = Double.parseDouble(System.getProperty("az.mcts.nonV9NnValueWeightCap", "1.0"));

    private static final class PendingLeaf {
        final Route route;
        final EdhFeatures.Observation leafObs;
        final double staticVal;
        final double rootNnV;
        final double effNnW;

        PendingLeaf(Route route, EdhFeatures.Observation leafObs, double staticVal, double rootNnV, double effNnW) {
            this.route = route;
            this.leafObs = leafObs;
            this.staticVal = staticVal;
            this.rootNnV = rootNnV;
            this.effNnW = effNnW;
        }
    }

    // Active root-search context (strictly cleared in finally block)
    private static double[][] activeRootOppBeliefProbs = null;
    private static boolean activeRootFullCap = true;
    private static double activeRootEffNnW = 0.0;
    private static double activeRootMaxOppWinProb = 0.25;
    private static int activeRootNumPlayers = 4;
    private static boolean activeRootIsV9 = false;
    private static final List<PendingLeaf> pendingLeaves = new ArrayList<>(8);

    private static String gameId;
    private static long gameSeed, elapsedNanos, gameStartNanos;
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
    private static final int[] upkeepTurn = new int[4];
    private static final int[] upkeepTurnUses = new int[4];
    private static final int[] combatBeginTurn = new int[4];
    private static final int[] combatBeginTurnUses = new int[4];
    private static int mainWindows, mainSearched, mainChanged, mainTrials, mainValid, mainDeep, mainFailed;
    private static int atkRoots, atkSearched, atkChanged, atkTrials, atkValid, extraCombats;
    private static int blkRoots, blkSearched, blkChanged, blkTrials, blkValid;
    private static int stackWindows, stackSearched, stackChanged, stackTrials, stackValid, stackFailed;
    private static int ownStackWindows, ownStackSearched, ownStackChanged;
    private static int endStepWindows, endStepSearched, endStepChanged, endStepTrials, endStepValid;
    private static int upkeepWindows, upkeepSearched, upkeepChanged, upkeepTrials, upkeepValid;
    private static int combatBeginWindows, combatBeginSearched, combatBeginChanged, combatBeginTrials, combatBeginValid;
    private static int comboExtended, oppLookaheads, oppCrackbackCombats, oppStackResponses, beamExpanded;
    private static int selfLookaheadResponses, oneCycleRollouts, main2GreedyPlays, attackLookaheads, blockLookaheads, trivialBypassGuarded, clockThrottled;
    private static int fullCapSearched, fastCapSearched, trivialBypassed, gtCfrTriggered, batchedLeafCalls, batchedLeafItems;
    private static final Map<String, Integer> errors = new TreeMap<>();

    public static boolean isEnabled() {
        return ON;
    }

    public static void beginGame(String id, long seed, int seat) {
        gameId = id;
        gameSeed = seed;
        elapsedNanos = 0;
        gameStartNanos = System.nanoTime();
        clearRootSearchContext();
        BeliefDeterminizer.resetStats();
        Arrays.fill(mainTurn, -1);
        Arrays.fill(atkTurn, -1);
        Arrays.fill(blkTurn, -1);
        Arrays.fill(stackTurn, -1);
        Arrays.fill(ownStackTurn, -1);
        Arrays.fill(endStepTurn, -1);
        Arrays.fill(upkeepTurn, -1);
        Arrays.fill(combatBeginTurn, -1);
        Arrays.fill(mainTurnUses, 0);
        Arrays.fill(atkTurnUses, 0);
        Arrays.fill(blkTurnUses, 0);
        Arrays.fill(stackTurnUses, 0);
        Arrays.fill(ownStackTurnUses, 0);
        Arrays.fill(endStepTurnUses, 0);
        Arrays.fill(upkeepTurnUses, 0);
        Arrays.fill(combatBeginTurnUses, 0);
        mainWindows = mainSearched = mainChanged = mainTrials = mainValid = mainDeep = mainFailed = 0;
        atkRoots = atkSearched = atkChanged = atkTrials = atkValid = extraCombats = 0;
        blkRoots = blkSearched = blkChanged = blkTrials = blkValid = 0;
        stackWindows = stackSearched = stackChanged = stackTrials = stackValid = stackFailed = 0;
        ownStackWindows = ownStackSearched = ownStackChanged = 0;
        endStepWindows = endStepSearched = endStepChanged = endStepTrials = endStepValid = 0;
        upkeepWindows = upkeepSearched = upkeepChanged = upkeepTrials = upkeepValid = 0;
        combatBeginWindows = combatBeginSearched = combatBeginChanged = combatBeginTrials = combatBeginValid = 0;
        comboExtended = oppLookaheads = oppCrackbackCombats = oppStackResponses = beamExpanded = 0;
        selfLookaheadResponses = oneCycleRollouts = main2GreedyPlays = attackLookaheads = blockLookaheads = trivialBypassGuarded = clockThrottled = 0;
        fullCapSearched = fastCapSearched = trivialBypassed = gtCfrTriggered = batchedLeafCalls = batchedLeafItems = 0;
        errors.clear();
    }

    public static Map<String, Object> totals() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("enabled", ON);
        m.put("gumbel", USE_GUMBEL);
        m.put("gumbelMinMaxNorm", GUMBEL_MIN_MAX_NORM);
        m.put("beliefDeterminize", BELIEF_DETERMINIZE);
        m.put("oneCycleLookahead", ONE_CYCLE_LOOKAHEAD);
        m.put("combatLookahead", COMBAT_LOOKAHEAD);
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
        m.put("upkeepWindows", upkeepWindows);
        m.put("upkeepSearched", upkeepSearched);
        m.put("upkeepChanged", upkeepChanged);
        m.put("combatBeginWindows", combatBeginWindows);
        m.put("combatBeginSearched", combatBeginSearched);
        m.put("combatBeginChanged", combatBeginChanged);
        m.put("extraCombats", extraCombats);
        m.put("comboExtended", comboExtended);
        m.put("oppLookaheads", oppLookaheads);
        m.put("oppCrackbackCombats", oppCrackbackCombats);
        m.put("oppStackResponses", oppStackResponses);
        m.put("selfLookaheadResponses", selfLookaheadResponses);
        m.put("oneCycleRollouts", oneCycleRollouts);
        m.put("main2GreedyPlays", main2GreedyPlays);
        m.put("attackLookaheads", attackLookaheads);
        m.put("blockLookaheads", blockLookaheads);
        m.put("beamExpanded", beamExpanded);
        m.put("fullCapSearched", fullCapSearched);
        m.put("fastCapSearched", fastCapSearched);
        m.put("trivialBypassed", trivialBypassed);
        m.put("trivialBypassGuarded", trivialBypassGuarded);
        m.put("clockThrottled", clockThrottled);
        m.put("gtCfrTriggered", gtCfrTriggered);
        m.put("beliefDeterminizations", BeliefDeterminizer.totalDeterminizations);
        m.put("beliefStrippedHidden", BeliefDeterminizer.totalStrippedHiddenCards);
        m.put("beliefManaAwareProxies", BeliefDeterminizer.totalManaAwareProxies);
        m.put("beliefMetaPoolSamples", BeliefDeterminizer.totalMetaPoolSamples);
        m.put("beliefOpenWorldFallbacks", BeliefDeterminizer.totalOpenWorldFallbacks);
        m.put("batchedLeafCalls", batchedLeafCalls);
        m.put("batchedLeafItems", batchedLeafItems);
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

    /** Eligible whenever an opponent has a spell (or high-impact V6 ability) on the stack and `p` has at least one explicit instant response. */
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
        boolean hasOppThreatOnStack = false;
        for (SpellAbilityStackInstance si : g.getStack()) {
            SpellAbility stackSa = si.getSpellAbility();
            if (stackSa != null && stackSa.getActivatingPlayer() != p) {
                if (stackSa.isSpell()) {
                    hasOppThreatOnStack = true;
                    break;
                }
                if (COMBAT_BEGIN_SIMS > 0 && stackSa.getHostCard() != null
                    && !stackSa.getHostCard().isLand()
                    && (stackSa.getHostCard().getCMC() >= 4 || stackSa.getHostCard().isCommander())) {
                    hasOppThreatOnStack = true;
                    break;
                }
            }
        }
        if (!hasOppThreatOnStack) return false;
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

    /** V6 Own Upkeep/Draw Window: prevents firing instants/flash prematurely in upkeep when holding mana for MAIN1 is better. */
    public static boolean isOwnUpkeepWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        PhaseType phase = g.getPhaseHandler().getPhase();
        if (UPKEEP_SIMS <= 0
            || !AlphaZeroDriver.isV5Mode(p)
            || g.isSimulationCopy()
            || !g.getPhaseHandler().isPlayerTurn(p)
            || (phase != PhaseType.UPKEEP && phase != PhaseType.DRAW)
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

    /** V6 Opponent Beginning-of-Combat Window: evaluates pre-attack tap-downs (e.g. Koma) and instant removal before attackers are declared. */
    public static boolean isOppCombatBeginWindowEligible(Player p, List<AlphaZeroDriver.Move> menu) {
        Game g = p.getGame();
        if (COMBAT_BEGIN_SIMS <= 0
            || !AlphaZeroDriver.isV5Mode(p)
            || g.isSimulationCopy()
            || g.getPhaseHandler().isPlayerTurn(p)
            || g.getPhaseHandler().getPhase() != PhaseType.COMBAT_BEGIN
            || !g.getStack().isEmpty()
            || !isSupportedPlayerCount(g)
            || g.getPlayers().size() < 2
            || menu == null
            || menu.size() <= 2) {
            return false;
        }
        Player active = g.getPhaseHandler().getPlayerTurn();
        boolean hasThreatAttacker = false;
        if (active != null && active != p) {
            for (Card c : active.getCreaturesInPlay()) {
                if (!c.isTapped() && (c.getNetPower() >= 4 || (c.isCommander() && c.getNetPower() >= 2))) {
                    hasThreatAttacker = true;
                    break;
                }
            }
        }
        if (!hasThreatAttacker) return false;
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
            EdhCombat.Plan pl = plans.get(i);
            String key = pl.isNative
                ? (prefix + "native")
                : (pl.map.isEmpty() ? (prefix + "none") : (prefix + pl.signature()));
            out.add(new Choice(key, null, probs[i], i, null));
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
                EdhCombat.Plan pl = rootPlans.get(route.forcedRootKey);
                if (pl == null || pl.isNative || "attack:native".equals(route.forcedRootKey)) {
                    super.declareAttackers(p, combat);
                } else {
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
            int ix = (which != null && which.origIdx() >= 0 && which.origIdx() < plans.size())
                ? which.origIdx()
                : actions.indexOf(which);
            if (ix < 0 || ix >= plans.size() || plans.get(ix).isNative) {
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
                EdhCombat.Plan pl = rootPlans.get(route.forcedRootKey);
                if (pl == null || pl.isNative || "block:native".equals(route.forcedRootKey)) {
                    super.declareBlockers(p, combat);
                } else {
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
            int ix = (which != null && which.origIdx() >= 0 && which.origIdx() < plans.size())
                ? which.origIdx()
                : actions.indexOf(which);
            if (ix < 0 || ix >= plans.size() || plans.get(ix).isNative) {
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
        if (!game.isGameOver()) settleStack(game, p);
        AnvilOptions.invalidate(game, p);
        return Step.PLAY;
    }

    /**
     * V8 Upgrade 3: Multiplayer-safe stack resolution with real clockwise opponent instant-speed responses.
     * Replaces Forge's single-opponent `GameSimulator.resolveStack(game, weakestOpponent)` TODO so ALL 3
     * BeliefDeterminizer-sampled opponents can genuinely cast Counterspell / Swords / Lightning Bolt on our stack!
     */
    private static void settleStack(Game game, Player p) {
        if (game == null || game.isGameOver() || p == null || !p.isInGame()) return;
        if (!MULTI_OPP_STACK_RESPONSE) {
            Player opp = p.getWeakestOpponent();
            if (opp != null) GameSimulator.resolveStack(game, opp);
            return;
        }
        // Disable nested GameSimulator on ALL alive opponents so none triggers recursive simulation blowup
        for (Player pl : game.getPlayers()) {
            if (pl != null && pl != p && pl.getController() instanceof PlayerControllerAi ai) {
                ai.getAi().setUseSimulation(null);
            }
        }
        PhaseHandler ph = game.getPhaseHandler();
        Player savedPrio = ph != null ? ph.getPriorityPlayer() : null;
        int oppResponses = 0;
        final Set<Card> affected = new HashSet<>();
        try {
            game.getAction().checkStateEffects(false, affected);
            game.getStack().addAllTriggeredAbilitiesToStack();
            int steps = 0;
            while (!game.getStack().isEmpty() && !game.isGameOver() && steps++ < 24) {
                SpellAbilityStackInstance top = game.getStack().peek();
                // Allow alive opponents clockwise to respond at instant speed to our real spells on full-cap roots (capped at 1)
                boolean responded = false;
                if (activeRootFullCap && oppResponses < 1 && top != null && top.isSpell()
                    && top.getActivatingPlayer() == p && ph != null) {
                    List<Player> players = game.getPlayers();
                    int pIdx = players.indexOf(p);
                    int np = players.size();
                    for (int off = 1; off < np; off++) {
                        Player opp = players.get((pIdx + off) % np);
                        if (opp == null || opp == p || opp.hasLost() || !opp.isInGame()) continue;
                        if (opp.getCardsIn(ZoneType.Hand).isEmpty()) continue;
                        if (EdhFeatures.trueAvailableMana(opp) <= 0) continue;
                        if (!(opp.getController() instanceof PlayerControllerAi oppAi)) continue;
                        oppAi.getAi().setUseSimulation(null);
                        try {
                            ph.setPriority(opp);
                            SpellAbility resp = findFastHandInstantResponse(game, opp, oppAi);
                            if (resp != null && oppAi.playChosenSpellAbility(resp)) {
                                oppResponses++;
                                oppStackResponses++;
                                responded = true;
                                break;
                            }
                        } catch (RuntimeException ignored) {
                            // Safe best-effort opponent stack response
                        }
                    }
                    if (savedPrio != null) ph.setPriority(savedPrio);
                    if (responded) {
                        game.getAction().checkStateEffects(false, affected);
                        game.getStack().addAllTriggeredAbilitiesToStack();
                        continue;
                    }
                }
                game.getStack().resolveStack();
                game.getAction().checkStateEffects(false, affected);
                game.getStack().addAllTriggeredAbilitiesToStack();
            }
        } catch (RuntimeException ignored) {
            Player fallbackOpp = p.getWeakestOpponent();
            if (fallbackOpp != null && !game.isGameOver() && !game.getStack().isEmpty()) {
                try {
                    GameSimulator.resolveStack(game, fallbackOpp);
                } catch (RuntimeException ignored2) {}
            }
        } finally {
            if (ph != null && savedPrio != null) {
                try {
                    ph.setPriority(savedPrio);
                } catch (RuntimeException ignored) {}
            }
        }
    }

    /**
     * Zero-thread-overhead opponent instant/flash stack response evaluator on an already determinized simulation copy.
     * Bypasses Forge's `AiController.chooseSpellAbilityToPlay()` OS-thread creation ("Game AI Eval") and full
     * battlefield activated-ability LKI scanning, evaluating ONLY castable instant/flash cards in `opp`'s determinized hand.
     */
    private static SpellAbility findFastHandInstantResponse(Game game, Player opp, PlayerControllerAi oppAi) {
        int openMana = EdhFeatures.trueAvailableMana(opp);
        for (Card c : opp.getCardsIn(ZoneType.Hand)) {
            if (c == null) continue;
            if (!c.isInstant() && !c.hasKeyword(Keyword.FLASH)) continue;
            if (c.getCMC() > openMana + 1) continue;
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa == null || !sa.isSpell() || sa.isLandAbility()) continue;
                sa.setActivatingPlayer(opp);
                if (!sa.canPlay()) continue;
                if (!ComputerUtilCost.canPayCost(sa, opp, false)) continue;
                sa.setLastStateBattlefield(game.getLastStateBattlefield());
                sa.setLastStateGraveyard(game.getLastStateGraveyard());
                try {
                    if (oppAi.getAi().canPlaySa(sa) == AiPlayDecision.WillPlay) {
                        return sa;
                    }
                } finally {
                    sa.clearLastState();
                }
            }
        }
        return null;
    }

    /**
     * Zero-thread-overhead opponent MAIN1 play evaluator on an already determinized simulation copy.
     * Plays an available land drop first, then evaluates castable non-land spells in `cur`'s determinized hand
     * ordered by CMC descending (prioritizing board wipes, removal, and big threats) without spawning "Game AI Eval" threads.
     */
    private static SpellAbility findFastHandMain1Play(Game game, Player cur, PlayerControllerAi oppAi) {
        List<Card> hand = new ArrayList<>();
        for (Card c : cur.getCardsIn(ZoneType.Hand)) {
            if (c != null) hand.add(c);
        }
        if (hand.isEmpty()) return null;
        // 1) Land drop first if legal
        for (Card c : hand) {
            if (!c.isLand()) continue;
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa == null || !sa.isLandAbility()) continue;
                sa.setActivatingPlayer(cur);
                if (sa.canPlay()) return sa;
            }
        }
        // 2) Castable non-land hand spells (highest CMC first: wipes/wincons/threats before fillers)
        int openMana = EdhFeatures.trueAvailableMana(cur);
        List<Card> spells = new ArrayList<>(hand.size());
        for (Card c : hand) {
            if (c.isLand()) continue;
            if (c.getCMC() > openMana + 1) continue;
            spells.add(c);
        }
        if (spells.isEmpty()) return null;
        spells.sort((a, b) -> Integer.compare(b.getCMC(), a.getCMC()));
        for (Card c : spells) {
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa == null || !sa.isSpell() || sa.isLandAbility()) continue;
                sa.setActivatingPlayer(cur);
                if (!sa.canPlay()) continue;
                if (!ComputerUtilCost.canPayCost(sa, cur, false)) continue;
                sa.setLastStateBattlefield(game.getLastStateBattlefield());
                sa.setLastStateGraveyard(game.getLastStateGraveyard());
                try {
                    if (oppAi.getAi().canPlaySa(sa) == AiPlayDecision.WillPlay) {
                        return sa;
                    }
                } finally {
                    sa.clearLastState();
                }
            }
        }
        return null;
    }

    private static boolean hasPotentialAttacker(Player cur) {
        if (cur == null || !cur.isInGame()) return false;
        for (Card c : cur.getCreaturesInPlay()) {
            if (c == null || c.isTapped()) continue;
            if (c.getNetPower() <= 0) continue;
            if (c.isSick() && !c.hasKeyword(Keyword.HASTE)) continue;
            if (c.hasKeyword(Keyword.DEFENDER)) continue;
            return true;
        }
        return false;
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
        double prob = FULL_CAP_OPP_LOOKAHEAD_PROB >= 0.0
            ? (activeRootFullCap ? FULL_CAP_OPP_LOOKAHEAD_PROB : 0.0)
            : OPP_TURN_LOOKAHEAD_PROB;
        if (prob <= 0.0) return false;
        if (prob >= 1.0) return true;
        return (Math.abs(simSeed % 1000L) / 1000.0) < prob;
    }

    private static double maxOppWinProb(AlphaZeroNet.EncodedObs enc) {
        if (enc == null || enc.v5 == null || enc.v5.seatWinProbs == null || enc.v5.seatWinProbs.length < 4) {
            return 0.25;
        }
        double best = 0.0;
        for (int s = 1; s < 4; s++) {
            if (enc.v5.seatWinProbs[s] > best) best = enc.v5.seatWinProbs[s];
        }
        return best;
    }

    private static boolean useV9SearchFeatures() {
        return !V9_ONLY_SEARCH || activeRootIsV9;
    }

    private static void beginRootSearchContext(Game g, AlphaZeroNet.EncodedObs enc, boolean fullCap) {
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        activeRootIsV9 = (curNet != null && curNet.isV9());
        activeRootOppBeliefProbs = (enc != null && enc.v5 != null) ? enc.v5.oppBeliefProbs : null;
        activeRootFullCap = fullCap;
        activeRootEffNnW = computeEffectiveNnValueWeight(activeRootOppBeliefProbs);
        activeRootMaxOppWinProb = maxOppWinProb(enc);
        activeRootNumPlayers = (g != null) ? g.getRegisteredPlayers().size() : 4;
        pendingLeaves.clear();
    }

    private static void clearRootSearchContext() {
        activeRootOppBeliefProbs = null;
        activeRootFullCap = true;
        activeRootEffNnW = Math.min(NN_VALUE_WEIGHT, NN_VALUE_WEIGHT_CAP);
        activeRootMaxOppWinProb = 0.25;
        activeRootNumPlayers = 4;
        activeRootIsV9 = false;
        pendingLeaves.clear();
    }

    /** V9 Dynamic Game-Clock Throttle: smoothly downshifts sims near the per-game budget to guarantee >=99% completion. */
    private static int throttleSimsByGameClock(int simBudget) {
        if (simBudget <= 0 || GAME_BUDGET_SEC <= 0.0 || gameStartNanos <= 0L) return simBudget;
        double frac = ((System.nanoTime() - gameStartNanos) * 1e-9) / GAME_BUDGET_SEC;
        if (frac >= 0.95) {
            clockThrottled++;
            return 0;
        }
        if (frac >= 0.85) {
            clockThrottled++;
            return Math.max(4, simBudget / 4);
        }
        if (frac >= 0.65) {
            clockThrottled++;
            return Math.max(4, simBudget / 2);
        }
        return simBudget;
    }

    /** V9 Trivial-Bypass Guard: do NOT skip MCTS when opp holds >=2 open mana + cards, or lethal/2-turn clock is live. */
    private static boolean hasTrivialBypassHazard(Game g, Player p) {
        if (!GUARD_TRIVIAL_BYPASS || !useV9SearchFeatures() || g == null || p == null) return false;
        int myLife = Math.max(1, p.getLife());
        int myUntappedPower = 0;
        for (Card c : p.getCreaturesInPlay()) {
            if (c != null && !c.isTapped() && c.getNetPower() > 0) myUntappedPower += c.getNetPower();
        }
        for (Player opp : g.getPlayers()) {
            if (opp == null || opp == p || opp.hasLost() || !opp.isInGame()) continue;
            if (!opp.getCardsIn(ZoneType.Hand).isEmpty() && EdhFeatures.trueAvailableMana(opp) >= 2) {
                return true;
            }
            int oppPower = 0;
            for (Card c : opp.getCreaturesInPlay()) {
                if (c != null && c.getNetPower() > 0) oppPower += c.getNetPower();
            }
            if (oppPower * 2 >= myLife) return true;
            if (myUntappedPower * 2 >= Math.max(1, opp.getLife())) return true;
        }
        return false;
    }

    private static double computeEffectiveNnValueWeight(double[][] beliefProbs) {
        double seatCap = activeRootIsV9 ? NN_VALUE_WEIGHT_CAP : Math.min(NN_VALUE_WEIGHT_CAP, NON_V9_NN_VALUE_WEIGHT_CAP);
        double w = Math.max(0.0, Math.min(NN_VALUE_WEIGHT, seatCap));
        if (w <= 0.0 || !UNCERTAINTY_ADAPTIVE_VAL || beliefProbs == null) return w;
        // Mean normalized Bernoulli variance 4 * b * (1 - b) in [0, 1] across opponent belief entries
        double sumVar = 0.0;
        int cnt = 0;
        for (double[] row : beliefProbs) {
            if (row == null) continue;
            for (double b : row) {
                double cb = Math.max(0.0, Math.min(1.0, b));
                sumVar += 4.0 * cb * (1.0 - cb);
                cnt++;
            }
        }
        if (cnt == 0) return w;
        double uncertainty = sumVar / cnt;
        double scaled = w * (1.0 - 0.35 * uncertainty);
        return Math.max(Math.min(0.15, w), Math.min(w, scaled));
    }

    private static double maxOppInteractionBelief(double[][] beliefProbs) {
        if (beliefProbs == null) return 0.0;
        double best = 0.0;
        for (double[] row : beliefProbs) {
            if (row == null) continue;
            if (row.length > 0 && row[0] > best) best = row[0]; // counter
            if (row.length > 2 && row[2] > best) best = row[2]; // instant removal
        }
        return best;
    }

    private static void determinizeRollout(Game g, forge.ai.simulation.GameCopier copier, Player live, Random rnd) {
        if (BELIEF_DETERMINIZE && activeRootOppBeliefProbs != null) {
            BeliefDeterminizer.determinize(g, copier, live, activeRootOppBeliefProbs, rnd);
        } else {
            HiddenInfoShuffler.shuffle(g, copier, live, rnd);
        }
    }

    /**
     * V9 Fast Self Instant Response inside 1-Cycle Lookahead:
     * When `p` holds open mana and castable instant/flash cards during the opponent's turn (stack response,
     * pre-combat removal/flash blocker, or end-step flash/draw), evaluates `p`'s legal priority menu with the
     * neural policy prior (zero OS threads, zero recursion) and plays the argmax non-delegate action if better than Pass.
     */
    private static boolean runSelfInstantResponse(Game g, Player p) {
        if (g == null || p == null || g.isGameOver() || !p.isInGame()) return false;
        int openMana = EdhFeatures.trueAvailableMana(p);
        if (openMana <= 0) return false;
        boolean hasCastableInstant = false;
        for (Card c : p.getCardsIn(ZoneType.Hand)) {
            if (c == null || c.isLand()) continue;
            if ((c.isInstant() || c.hasKeyword(Keyword.FLASH)) && c.getCMC() <= openMana + 1) {
                hasCastableInstant = true;
                break;
            }
        }
        if (!hasCastableInstant) return false;
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        if (curNet == null || curNet.isLinearOnly()) return false;

        PhaseHandler ph = g.getPhaseHandler();
        Player savedPrio = ph != null ? ph.getPriorityPlayer() : null;
        try {
            if (ph != null) ph.setPriority(p);
            AnvilOptions.invalidate(g, p);
            EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
            List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
            if (menu == null || menu.size() <= 2) return false;
            List<Choice> choices = buildPriorityChoices(p, obs, menu, null, true);
            int bestIdx = 1; // index 1 = Pass
            double bestPrior = (choices.size() > 1) ? choices.get(1).prior() : 0.0;
            for (int i = 2; i < choices.size(); i++) {
                AlphaZeroDriver.Move m = choices.get(i).move();
                if (m == null || m.sa == null || m.sa.isLandAbility()) continue;
                if (choices.get(i).prior() > bestPrior) {
                    bestPrior = choices.get(i).prior();
                    bestIdx = i;
                }
            }
            if (bestIdx >= 2) {
                Step step = applyMainStep(g, p, choices.get(bestIdx).move(), null);
                if (step == Step.PLAY) {
                    selfLookaheadResponses++;
                    return true;
                }
            }
        } catch (RuntimeException ignored) {
            // Best-effort self instant response inside simulation copy
        } finally {
            if (ph != null && savedPrio != null) {
                try {
                    ph.setPriority(savedPrio);
                } catch (RuntimeException ignored) {}
            }
        }
        return false;
    }

    /**
     * Post-Combat MAIN2 Continuation inside MAIN1 Cross-Combat Rollouts:
     * Gives `PASS` in MAIN1 full, symmetric credit for casting non-haste creatures, lands, and sorceries in MAIN2
     * after combat resolves (eliminating the artificial MAIN1->MAIN2 horizon cutoff that forced non-haste plays in MAIN1).
     * Uses the neural policy prior greedily (stopping whenever PASS beats all non-delegate plays) with zero OS threads.
     */
    private static void playGreedyMain2(Game g, Player p, int maxSteps) {
        playGreedyMainPhase(g, p, PhaseType.MAIN2, maxSteps);
    }

    private static void playGreedyMainPhase(Game g, Player p, PhaseType targetPhase, int maxSteps) {
        if (g == null || p == null || maxSteps <= 0 || g.isGameOver() || !p.isInGame()) return;
        PhaseHandler ph = g.getPhaseHandler();
        if (ph == null || !ph.is(targetPhase) || !ph.isPlayerTurn(p) || !g.getStack().isEmpty()) return;
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        if (curNet == null) return;

        Player savedPrio = ph.getPriorityPlayer();
        try {
            for (int step = 0; step < maxSteps; step++) {
                if (g.isGameOver() || !p.isInGame() || !ph.is(targetPhase)
                    || !ph.isPlayerTurn(p) || !g.getStack().isEmpty()) {
                    break;
                }
                ph.setPriority(p);
                AnvilOptions.invalidate(g, p);
                EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
                List<AlphaZeroDriver.Move> menu = AlphaZeroDriver.buildPriorityMenu(p, obs);
                if (menu == null || menu.size() <= 2) break;
                List<Choice> choices = buildPriorityChoices(p, obs, menu, null, true);
                int bestIdx = 1; // index 1 = Pass; index 0 = Delegate (excluded)
                double bestPrior = (choices.size() > 1) ? choices.get(1).prior() : 0.0;
                for (int i = 2; i < choices.size(); i++) {
                    AlphaZeroDriver.Move m = choices.get(i).move();
                    if (m == null || m.sa == null) continue;
                    if (choices.get(i).prior() > bestPrior) {
                        bestPrior = choices.get(i).prior();
                        bestIdx = i;
                    }
                }
                if (bestIdx < 2) break;
                Step res = applyMainStep(g, p, choices.get(bestIdx).move(), null);
                if (res != Step.PLAY) break;
                main2GreedyPlays++;
            }
        } catch (RuntimeException ignored) {
            // Safe best-effort main-phase continuation inside simulation copy
        } finally {
            if (savedPrio != null) {
                try {
                    ph.setPriority(savedPrio);
                } catch (RuntimeException ignored) {}
            }
        }
    }

    /**
     * V9 1v1 Block 1-Cycle Lookahead:
     * After resolving current blockers (`COMBAT_END` / `MAIN2` on opponent's turn), continues through:
     *   1) Opponent MAIN2 (up to 2 fast spells — catches burn/follow-up lethal if we failed to block!)
     *   2) `p`'s next untap turn (MAIN1 greedy plays + fast combat + MAIN2 greedy plays)
     *   3) Opponent's NEXT turn (MAIN1 + opponent's next attack swing -> back to `p`'s untap MAIN1)
     * So if not blocking drops `p` into lethal range on opp's Main2 or next attack, `g.isGameOver()` returns -1.0!
     */
    private static void advanceAfterBlockOneCycle(Game g, Player p) {
        if (g == null || p == null || g.isGameOver() || !p.isInGame()) return;
        for (Player pl : g.getPlayers()) {
            if (pl.getController() instanceof PlayerControllerAi ai) {
                ai.getAi().setUseSimulation(null);
            }
        }
        PhaseHandler ph = g.getPhaseHandler();
        blockLookaheads++;
        try {
            settleStack(g, p);
            if (g.isGameOver() || !p.isInGame()) return;
            Player cur = ph.getPlayerTurn();
            if (cur != null && cur != p && cur.isInGame()) {
                if (ph.is(PhaseType.COMBAT_END)) {
                    ph.devAdvanceToPhase(PhaseType.MAIN2, () -> settleStack(g, p));
                }
                if (!g.isGameOver() && p.isInGame() && cur.isInGame()
                    && ph.getPlayerTurn() == cur && ph.is(PhaseType.MAIN2)
                    && cur.getController() instanceof PlayerControllerAi oppAi) {
                    for (int k = 0; k < 2 && !g.isGameOver() && p.isInGame() && cur.isInGame(); k++) {
                        SpellAbility play = findFastHandMain1Play(g, cur, oppAi);
                        if (play == null) break;
                        if (!oppAi.playChosenSpellAbility(play)) break;
                        settleStack(g, p);
                    }
                }
            }
            if (g.isGameOver() || !p.isInGame()) return;
            // Advance to p's untap MAIN1 and play a quick greedy turn (MAIN1 -> Combat -> MAIN2)
            if (!ph.devAdvanceThroughTurnEnd(PhaseType.MAIN1, () -> settleStack(g, p))) return;
            if (g.isGameOver() || !p.isInGame()) return;
            if (ph.getPlayerTurn() == p && ph.is(PhaseType.MAIN1)) {
                playGreedyMainPhase(g, p, PhaseType.MAIN1, 2);
                if (!g.isGameOver() && p.isInGame() && hasPotentialAttacker(p)) {
                    advanceOppCombat(g, p, false);
                }
                if (!g.isGameOver() && p.isInGame() && ph.getPlayerTurn() == p) {
                    if (ph.getPhase().isBefore(PhaseType.MAIN2, false)) {
                        ph.devAdvanceToPhase(PhaseType.MAIN2, () -> settleStack(g, p));
                    }
                    playGreedyMainPhase(g, p, PhaseType.MAIN2, 2);
                }
            }
            if (g.isGameOver() || !p.isInGame()) return;
            // Advance through opponent's NEXT turn (Main1 + next combat swing) so 2-turn lethal is directly visible
            advanceOneOpponentTurn(g, p);
        } catch (RuntimeException ignored) {
            // Safe best-effort post-block 1-cycle lookahead
        }
    }

    /**
     * V8/V9 Opponent-Turn + Crackback Combat + 1-Cycle Lookahead with Self Instant Response.
     * Advances to the next opponent's MAIN1 (up to 2 fast non-simulated native plays), allows `p` up to 1 fast
     * neural-prior instant/flash response when `ONE_CYCLE_LOOKAHEAD` is active (on opp stack, COMBAT_BEGIN, or EOT),
     * runs opponent Combat (`advanceOppCombat`), and in 1v1 with `ONE_CYCLE_LOOKAHEAD` advances cleanly to `p`'s
     * next untap MAIN1 so holding up counters/removal/flash shows full 1-cycle payoff inside MCTS!
     */
    private static void advanceOneOpponentTurn(Game g, Player p) {
        if (g.isGameOver() || !p.isInGame()) return;
        PhaseHandler ph = g.getPhaseHandler();
        oppLookaheads++;
        int selfResponses = 0;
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
                boolean useOneCycle = ONE_CYCLE_LOOKAHEAD && useV9SearchFeatures();
                for (int k = 0; k < 2 && !g.isGameOver() && p.isInGame() && cur.isInGame(); k++) {
                    SpellAbility play = findFastHandMain1Play(g, cur, oppAi);
                    if (play == null) break;
                    boolean isSpell = !play.isLandAbility();
                    if (!oppAi.playChosenSpellAbility(play)) break;
                    if (useOneCycle && isSpell && selfResponses < 1 && !g.getStack().isEmpty()) {
                        if (runSelfInstantResponse(g, p)) {
                            selfResponses++;
                        }
                    }
                    settleStack(g, p);
                }
                if (CRACKBACK_LOOKAHEAD && !g.isGameOver() && p.isInGame() && cur.isInGame() && hasPotentialAttacker(cur)) {
                    oppCrackbackCombats++;
                    selfResponses += advanceOppCombat(g, p, useOneCycle && selfResponses < 1);
                }
                // V9 1-Cycle Lookahead (1v1): give p an EOT flash/instant check if unused, then advance to p's next untap MAIN1
                if (useOneCycle && activeRootNumPlayers <= 2 && !g.isGameOver() && p.isInGame()) {
                    if (selfResponses < 1 && ph.getPlayerTurn() == cur && ph.getPhase().isBefore(PhaseType.END_OF_TURN, false)) {
                        if (ph.devAdvanceToPhase(PhaseType.END_OF_TURN, () -> settleStack(g, p))
                            && !g.isGameOver() && p.isInGame() && ph.is(PhaseType.END_OF_TURN)) {
                            if (runSelfInstantResponse(g, p)) {
                                selfResponses++;
                            }
                        }
                    }
                    if (!g.isGameOver() && p.isInGame() && ph.getPlayerTurn() == cur) {
                        if (ph.devAdvanceThroughTurnEnd(PhaseType.MAIN1, () -> settleStack(g, p))) {
                            oneCycleRollouts++;
                        }
                    }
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

    private static void advanceOppCombat(Game g, Player p) {
        advanceOppCombat(g, p, false);
    }

    private static int advanceOppCombat(Game g, Player p, boolean allowSelfCombatBeginResponse) {
        if (g.isGameOver() || !p.isInGame()) return 0;
        for (Player pl : g.getPlayers()) {
            if (pl != p && pl.getController() instanceof PlayerControllerAi ai) {
                ai.getAi().setUseSimulation(null);
            }
        }
        PhaseHandler ph = g.getPhaseHandler();
        int initialTurn = ph.getTurn();
        int responded = 0;
        try {
            for (int step = 0; step < 10 && !g.isGameOver() && p.isInGame(); step++) {
                settleStack(g, p);
                if (g.isGameOver() || !p.isInGame()
                    || ph.getTurn() != initialTurn
                    || ph.is(PhaseType.COMBAT_END)
                    || ph.is(PhaseType.MAIN2)) {
                    return responded;
                }
                if (allowSelfCombatBeginResponse && responded == 0 && ph.is(PhaseType.COMBAT_BEGIN)) {
                    if (runSelfInstantResponse(g, p)) {
                        responded++;
                    }
                }
                if (!ph.searchNextPhase()) return responded;
            }
            settleStack(g, p);
        } catch (RuntimeException ignored) {
            // Safe best-effort combat rollout; evaluate whatever state was reached
        }
        return responded;
    }

    private static double commanderEngineScore(Player p) {
        if (p == null || !p.isInGame()) return 0.0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isCommander()) continue;
            if (!c.getTriggers().isEmpty()) return 0.06;
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa != null && !sa.isManaAbility() && !sa.isSpell()) return 0.06;
            }
        }
        return 0.0;
    }

    private static int countAliveOpps(Game g, Player p) {
        if (g == null || p == null) return 0;
        int cnt = 0;
        for (Player pl : g.getPlayers()) {
            if (pl != p && pl.isInGame() && !pl.hasLost()) cnt++;
        }
        return cnt;
    }

    private static double lifeCurve1v1(int life) {
        double l = Math.max(1.0, (double) life);
        return 12.0 * Math.min(l, 25.0) + 180.0 * Math.log(l / 20.0);
    }

    /**
     * Static board score wrapper that fixes Forge GameStateEvaluator's severe 1v1 life-vs-creature distortion
     * (Forge values 1 life = 2 pts vs a 1/1 token = 105 pts, causing static-heavy MCTS to refuse attacking/blocking).
     * Leaves 4-player Commander (activeRootNumPlayers > 2) untouched for 100% backward compatibility.
     */
    private static int adjustedStaticScore(Game g, Player p, GameStateEvaluator eval) {
        int base = eval.searchStaticScore(g, p).value;
        if (activeRootNumPlayers > 2 || g == null || p == null || !p.isInGame()) {
            return base;
        }
        Player opp = null;
        for (Player pl : g.getPlayers()) {
            if (pl != p && pl.isInGame() && !pl.hasLost()) {
                opp = pl;
                break;
            }
        }
        if (opp == null) return base;
        int myLife = p.getLife();
        int oppLife = opp.getLife();
        double adj = lifeCurve1v1(myLife) - lifeCurve1v1(oppLife);

        int myPow = 0, myBlkTough = 0, oppPow = 0, oppBlkTough = 0;
        for (Card c : p.getCreaturesInPlay()) {
            if (c == null) continue;
            if (!c.hasKeyword(Keyword.DEFENDER)) myPow += Math.max(0, c.getNetCombatDamage());
            if (c.isUntapped()) myBlkTough += Math.max(0, c.getNetToughness());
        }
        for (Card c : opp.getCreaturesInPlay()) {
            if (c == null) continue;
            if (!c.hasKeyword(Keyword.DEFENDER)) oppPow += Math.max(0, c.getNetCombatDamage());
            if (c.isUntapped()) oppBlkTough += Math.max(0, c.getNetToughness());
        }
        if (oppPow > 0 && myLife <= oppPow) {
            double scale = (myBlkTough >= oppPow) ? 0.45 : 1.0;
            adj -= scale * Math.min(260.0, 22.0 * (oppPow - myLife + 2));
        }
        if (myPow > 0 && oppLife <= myPow) {
            double scale = (oppBlkTough >= myPow) ? 0.45 : 1.0;
            adj += scale * Math.min(200.0, 16.0 * (myPow - oppLife + 2));
        }
        return base + (int) Math.round(adj);
    }

    private static double computeStaticLeafVal(
        Game g, Player p, GameStateEvaluator eval, int initialStaticScore,
        double initialHoldReadiness, double initialCmdEngine, double extraStaticPenalty
    ) {
        double staticVal = Math.tanh(((double) adjustedStaticScore(g, p, eval) - initialStaticScore) / 400.0);
        if (COUNTER_HOLD_BONUS > 0.0 && initialHoldReadiness >= 0.0) {
            double holdDelta = COUNTER_HOLD_BONUS * (EdhFeatures.counterHoldReadiness(p) - initialHoldReadiness);
            staticVal = Math.max(-1.0, Math.min(1.0, staticVal + holdDelta));
        }
        double cmdDelta = initialCmdEngine >= 0.0 ? (commanderEngineScore(p) - initialCmdEngine) : 0.0;
        if (cmdDelta != 0.0 || extraStaticPenalty != 0.0) {
            staticVal = Math.max(-1.0, Math.min(1.0, staticVal + cmdDelta + extraStaticPenalty));
        }
        return staticVal;
    }

    private static double evaluateLeaf(
        Game g, Player p, GameStateEvaluator eval, int initialStaticScore, double rootNnV, double surfaceCode,
        double initialHoldReadiness
    ) {
        return evaluateLeaf(g, p, eval, initialStaticScore, rootNnV, surfaceCode, initialHoldReadiness, -1.0, 0.0);
    }

    private static double blendLeafValue(
        AlphaZeroNet curNet, AlphaZeroNet.EncodedObs leafEnc, double rootNnV, double staticVal, double effNnW
    ) {
        double nnVal = curNet.valueFromEncoded(leafEnc);
        double nnDelta = Math.tanh((nnVal - rootNnV) * 2.5);
        double effLeafAbsW = useV9SearchFeatures() ? LEAF_ABS_WEIGHT : 0.0;
        double nnSignal = (effLeafAbsW > 0.0)
            ? (effLeafAbsW * Math.max(-1.0, Math.min(1.0, nnVal)) + (1.0 - effLeafAbsW) * nnDelta)
            : nnDelta;
        // Auto-disable anti-kingmaking in 2-player (1v1) games where zero-sum opp win prob = 1 - self win prob
        if (ANTI_KINGMAKING_WEIGHT > 0.0 && activeRootNumPlayers > 2 && leafEnc != null && leafEnc.v5 != null) {
            double leafMaxOpp = maxOppWinProb(leafEnc);
            if (leafMaxOpp > 0.40) {
                double kingmakeDelta = leafMaxOpp - activeRootMaxOppWinProb;
                if (kingmakeDelta > 0.0) {
                    nnSignal = Math.max(-1.0, Math.min(1.0, nnSignal - ANTI_KINGMAKING_WEIGHT * kingmakeDelta * 2.5));
                }
            }
        }
        return effNnW * nnSignal + (1.0 - effNnW) * staticVal;
    }

    private static double evaluateLeaf(
        Game g, Player p, GameStateEvaluator eval, int initialStaticScore, double rootNnV, double surfaceCode,
        double initialHoldReadiness, double initialCmdEngine, double extraStaticPenalty
    ) {
        if (g.isGameOver() || !p.isInGame()) {
            boolean won = p.isInGame() && !p.hasLost();
            return won ? 1.0 : -1.0;
        }
        double staticVal = computeStaticLeafVal(g, p, eval, initialStaticScore, initialHoldReadiness, initialCmdEngine, extraStaticPenalty);
        double effNnW = activeRootEffNnW;
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        if (effNnW <= 0.0 || curNet == null || curNet.isLinearOnly()) {
            return staticVal;
        }
        AlphaZeroNet.EncodedObs leafEnc = curNet.encodeObservation(AlphaZeroDriver.encodeForSeat(p, surfaceCode));
        return blendLeafValue(curNet, leafEnc, rootNnV, staticVal, effNnW);
    }

    private static void finishLeafAndBackup(
        Route route, Game g, Player p, GameStateEvaluator eval, int initialStaticScore, double rootNnV,
        double surfaceCode, double initialHoldReadiness, double initialCmdEngine, double extraStaticPenalty
    ) {
        if (g.isGameOver() || !p.isInGame()) {
            boolean won = p.isInGame() && !p.hasLost();
            route.backup(won ? 1.0 : -1.0, true);
            return;
        }
        double effNnW = activeRootEffNnW;
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        if (LEAF_BATCH_SIZE > 1 && effNnW > 0.0 && curNet != null && curNet.isV5()) {
            double staticVal = computeStaticLeafVal(g, p, eval, initialStaticScore, initialHoldReadiness, initialCmdEngine, extraStaticPenalty);
            EdhFeatures.Observation leafObs = AlphaZeroDriver.encodeForSeat(p, surfaceCode);
            pendingLeaves.add(new PendingLeaf(route, leafObs, staticVal, rootNnV, effNnW));
            if (pendingLeaves.size() >= LEAF_BATCH_SIZE) {
                flushPendingLeaves();
            }
            return;
        }
        double value = evaluateLeaf(g, p, eval, initialStaticScore, rootNnV, surfaceCode, initialHoldReadiness, initialCmdEngine, extraStaticPenalty);
        route.backup(value, true);
    }

    private static void flushPendingLeaves() {
        int n = pendingLeaves.size();
        if (n == 0) return;
        AlphaZeroNet curNet = AlphaZeroDriver.currentNet();
        List<EdhFeatures.Observation> obsList = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            obsList.add(pendingLeaves.get(i).leafObs);
        }
        AlphaZeroNet.EncodedObs[] encs = curNet.encodeObservationsBatch(obsList);
        batchedLeafCalls++;
        batchedLeafItems += n;
        for (int i = 0; i < n; i++) {
            PendingLeaf pl = pendingLeaves.get(i);
            double value = blendLeafValue(curNet, encs[i], pl.rootNnV, pl.staticVal, pl.effNnW);
            pl.route.backup(value, true);
        }
        pendingLeaves.clear();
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
        determinizeRollout(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialHold = fromAttack ? -1.0 : EdhFeatures.counterHoldReadiness(p);
        double initialCmdEngine = commanderEngineScore(p);
        int initialCreatures = p.getCreaturesInPlay().size();
        int initialAliveOpps = countAliveOpps(g, p);
        boolean castBoardPumpFinisher = false;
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
                if (d == 0 && c.move() != null && c.move().sa != null
                    && EdhFeatures.isBoardPumpFinisher(c.move().sa.getHostCard())) {
                    castBoardPumpFinisher = true;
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
        boolean doAtkLookahead = fromAttack && COMBAT_LOOKAHEAD && useV9SearchFeatures() && activeRootNumPlayers <= 2;
        if ((!fromAttack || doAtkLookahead) && !g.isGameOver() && p.isInGame()) {
            playGreedyMain2(g, p, fromAttack ? 2 : 3);
        }
        if (((!fromAttack && shouldRunOppLookahead(seed)) || doAtkLookahead) && !g.isGameOver() && p.isInGame()) {
            if (doAtkLookahead) attackLookaheads++;
            advanceOneOpponentTurn(g, p);
        }
        if (route.edges.isEmpty()) return 0;
        double extraStaticPenalty = (castBoardPumpFinisher && initialCreatures <= 2
            && countAliveOpps(g, p) >= initialAliveOpps) ? -0.12 : 0.0;
        double leafSurface = (fromAttack && !doAtkLookahead) ? 0.5 : 0.0;
        finishLeafAndBackup(
            route, g, p, eval, initialStatic, rootNnV, leafSurface, initialHold, initialCmdEngine, extraStaticPenalty);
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
        determinizeRollout(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialCmdEngine = commanderEngineScore(p);
        Route route = new Route(root, rootKeys, rootPriors, forcedRootKey);
        BlockProjection proj = new BlockProjection(g, p, route, rootPlans);
        p.runWithController(() -> advanceBlockCombat(g, p), proj);
        boolean doBlkLookahead = COMBAT_LOOKAHEAD && useV9SearchFeatures() && activeRootNumPlayers <= 2;
        if (doBlkLookahead && !g.isGameOver() && p.isInGame()) {
            advanceAfterBlockOneCycle(g, p);
        }
        if (route.edges.isEmpty()) return 0;
        finishLeafAndBackup(route, g, p, eval, initialStatic, rootNnV, doBlkLookahead ? 0.0 : 1.0, -1.0, initialCmdEngine, 0.0);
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
        determinizeRollout(g, sim.getGameCopier(), live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;
        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialHold = EdhFeatures.counterHoldReadiness(p);
        double initialCmdEngine = commanderEngineScore(p);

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
        if (valid) {
            finishLeafAndBackup(route, g, p, eval, initialStatic, rootNnV, 0.0, initialHold, initialCmdEngine, 0.0);
            return route.edges.size();
        }
        route.backup(-1.0, false);
        return 0;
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
        determinizeRollout(g, sim.getGameCopier(), live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialHold = EdhFeatures.counterHoldReadiness(p);
        double initialCmdEngine = commanderEngineScore(p);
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
        finishLeafAndBackup(route, g, p, eval, initialStatic, rootNnV, 0.0, initialHold, initialCmdEngine, 0.0);
        return route.edges.size();
    }

    /** V6 Tactical Window rollout: Own Upkeep/Draw -> MAIN1 credit (isUpkeep=true) or Opponent COMBAT_BEGIN -> combat damage (isUpkeep=false). */
    private static int runTacticalWindowTrial(
        Player live, Node root, Set<String> rootKeys, Map<String, Double> rootPriors,
        long seed, String forcedRootKey, double rootNnV, Map<String, List<GameObject>> rootBeamTargets,
        boolean isUpkeep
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
        determinizeRollout(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialHold = EdhFeatures.counterHoldReadiness(p);
        double initialCmdEngine = commanderEngineScore(p);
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

        if (isUpkeep) {
            PhaseHandler ph = g.getPhaseHandler();
            try {
                for (int s = 0; s < 4 && !g.isGameOver() && p.isInGame(); s++) {
                    if (ph.is(PhaseType.MAIN1) && ph.isPlayerTurn(p)) break;
                    if (!ph.isPlayerTurn(p) || (ph.getPhase() != PhaseType.UPKEEP && ph.getPhase() != PhaseType.DRAW)) break;
                    if (!ph.searchNextPhase()) break;
                    settleStack(g, p);
                }
                if (!g.isGameOver() && p.isInGame()
                    && ph.is(PhaseType.MAIN1) && ph.isPlayerTurn(p)
                    && g.getStack().isEmpty()) {
                    EdhFeatures.Observation m1Obs = AlphaZeroDriver.encodeForSeat(p, 0.0);
                    List<AlphaZeroDriver.Move> m1Menu = AlphaZeroDriver.buildPriorityMenu(p, m1Obs);
                    if (m1Menu.size() > 2) {
                        List<Choice> m1Choices = buildPriorityChoices(p, m1Obs, m1Menu, null, true);
                        Choice best = null;
                        double bestPrior = Double.NEGATIVE_INFINITY;
                        for (Choice mc : m1Choices) {
                            if (mc.prior() > bestPrior) {
                                bestPrior = mc.prior();
                                best = mc;
                            }
                        }
                        if (best != null && best.move() != null && best.move().sa != null) {
                            applyMainStep(g, p, best.move(), null);
                            settleStack(g, p);
                        }
                    }
                }
            } catch (RuntimeException ignored) {
                // Safe best-effort upkeep->MAIN1 lookahead; evaluate reached state
            }
        } else {
            advanceOppCombat(g, p);
        }

        if (route.edges.isEmpty()) return 0;
        finishLeafAndBackup(route, g, p, eval, initialStatic, rootNnV, 0.0, initialHold, initialCmdEngine, 0.0);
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
        determinizeRollout(g, copier, live, new Random(seed ^ 0x491dab13L));
        g.AI_TIMEOUT = 2;

        if (g.getStack().isEmpty()) {
            return 0;
        }
        GameStateEvaluator eval = new GameStateEvaluator();
        int initialStatic = adjustedStaticScore(g, p, eval);
        double initialHold = EdhFeatures.counterHoldReadiness(p);
        double initialCmdEngine = commanderEngineScore(p);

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
        finishLeafAndBackup(route, g, p, eval, initialStatic, rootNnV, 0.0, initialHold, initialCmdEngine, 0.0);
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
        int budget = throttleSimsByGameClock(isOwnStack ? OWN_STACK_SIMS : STACK_SIMS);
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
        double[] sampleProbs = (effLogits == logits) ? truePriorProbs : AlphaZeroNet.expProbs(exploreLogProbs);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);
        double maxPrior = (priorBest >= 0 && priorBest < truePriorProbs.length) ? truePriorProbs[priorBest] : 0.0;
        if (TRIVIAL_MAX_PRIOR < 1.0 && maxPrior >= Math.min(TRIVIAL_MAX_PRIOR, 0.88)) {
            trivialBypassed++;
            return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
        }
        usesArr[actorSeat]++;
        if (isOwnStack) ownStackWindows++;
        else stackWindows++;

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
        beginRootSearchContext(g, enc, true);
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
                flushPendingLeaves();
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during stack-response MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, surfType);
            }
        } finally {
            clearRootSearchContext();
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
        int endStepBudget = throttleSimsByGameClock(END_STEP_SIMS);
        if (endStepBudget <= 0 || actorSeat < 0 || actorSeat >= 4) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        if (turn != endStepTurn[actorSeat]) {
            endStepTurn[actorSeat] = turn;
            endStepTurnUses[actorSeat] = 0;
        }
        if (endStepTurnUses[actorSeat] >= PER_TURN_END_STEP) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }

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
        double[] sampleProbs = (effLogits == logits) ? truePriorProbs : AlphaZeroNet.expProbs(exploreLogProbs);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);
        double maxPrior = (priorBest >= 0 && priorBest < truePriorProbs.length) ? truePriorProbs[priorBest] : 0.0;
        if (TRIVIAL_MAX_PRIOR < 1.0 && maxPrior >= Math.min(TRIVIAL_MAX_PRIOR, 0.80)) {
            trivialBypassed++;
            return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
        }
        endStepTurnUses[actorSeat]++;
        endStepWindows++;

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        long salt = (long) endStepWindows * 0x517cc1b727220a95L;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        beginRootSearchContext(g, enc, true);
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, endStepBudget, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during end-step MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, 5);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < endStepBudget; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    endStepTrials++;
                    try {
                        if (runEndStepTrial(p, root, keys, noisyPriors, simSeed, null, nnV, br.beamTargetsByKey()) > 0) endStepValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during end-step MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, 5);
            }
        } finally {
            clearRootSearchContext();
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    /** V6 Tactical Window MCTS root: Own Upkeep/Draw (isUpkeep=true) or Opponent Beginning-of-Combat (isUpkeep=false). */
    public static int chooseTacticalWindow(
        Player p, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> live, boolean isUpkeep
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
        int budget = throttleSimsByGameClock(isUpkeep ? UPKEEP_SIMS : COMBAT_BEGIN_SIMS);
        if (budget <= 0 || actorSeat < 0 || actorSeat >= 4) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }
        int[] turnArr = isUpkeep ? upkeepTurn : combatBeginTurn;
        int[] usesArr = isUpkeep ? upkeepTurnUses : combatBeginTurnUses;
        int maxUses = isUpkeep ? PER_TURN_UPKEEP : PER_TURN_COMBAT_BEGIN;
        if (turn != turnArr[actorSeat]) {
            turnArr[actorSeat] = turn;
            usesArr[actorSeat] = 0;
        }
        if (usesArr[actorSeat] >= maxUses) {
            return AlphaZeroDriver.pickPolicyOnly(p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority");
        }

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
        double[] sampleProbs = (effLogits == logits) ? truePriorProbs : AlphaZeroNet.expProbs(exploreLogProbs);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);
        double maxPrior = (priorBest >= 0 && priorBest < truePriorProbs.length) ? truePriorProbs[priorBest] : 0.0;
        if (TRIVIAL_MAX_PRIOR < 1.0 && maxPrior >= Math.min(TRIVIAL_MAX_PRIOR, 0.80)) {
            trivialBypassed++;
            return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
        }
        usesArr[actorSeat]++;
        if (isUpkeep) upkeepWindows++;
        else combatBeginWindows++;

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        long salt = (long) (isUpkeep ? upkeepWindows : combatBeginWindows)
            * (isUpkeep ? 0x6C62272E07BB0142L : 0x94D049BB133111EBL);
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        int surfType = isUpkeep ? 6 : 7;
        beginRootSearchContext(g, enc, true);
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, budget, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
                    (simSeed, forcedKey) -> {
                        if (isUpkeep) upkeepTrials++;
                        else combatBeginTrials++;
                        try {
                            int d = runTacticalWindowTrial(p, root, keys, null, simSeed, forcedKey, nnV, br.beamTargetsByKey(), isUpkeep);
                            if (d > 0) {
                                if (isUpkeep) upkeepValid++;
                                else combatBeginValid++;
                            }
                            return d;
                        } catch (RuntimeException ex) {
                            recordError(ex);
                            return 0;
                        }
                    }
                );
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during tactical-window MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, surfType);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < budget; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    if (isUpkeep) upkeepTrials++;
                    else combatBeginTrials++;
                    try {
                        if (runTacticalWindowTrial(p, root, keys, noisyPriors, simSeed, null, nnV, br.beamTargetsByKey(), isUpkeep) > 0) {
                            if (isUpkeep) upkeepValid++;
                            else combatBeginValid++;
                        }
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during tactical-window MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, surfType);
            }
        } finally {
            clearRootSearchContext();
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
        int nonLandNonPassCount = 0;
        for (AlphaZeroDriver.Move m : live) {
            fs.add(m.f);
            offsets.add(m.offset);
            targetSeats.add(m.targetSeat);
            targetEntities.add(m.targetEntity);
            groupIds.add(m.groupId);
            if (m.sa != null && !m.sa.isLandAbility()) {
                nonLandNonPassCount++;
            }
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

        // V8: Compute prior FIRST before consuming turn quota so trivial land/single-spell turns bypass at ZERO quota cost!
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
        double[] sampleProbs = (effLogits == logits) ? truePriorProbs : AlphaZeroNet.expProbs(exploreLogProbs);
        int priorBest = AlphaZeroDriver.argmax(truePriorProbs);

        double maxPrior = 0.0;
        double secondPrior = 0.0;
        double priorEntropy = 0.0;
        for (double pr : truePriorProbs) {
            if (pr > maxPrior) {
                secondPrior = maxPrior;
                maxPrior = pr;
            } else if (pr > secondPrior) {
                secondPrior = pr;
            }
            if (pr > 1e-12) {
                priorEntropy -= pr * Math.log(pr);
            }
        }

        // V8 Pillar 2.1 + V9 Hazard Guard: Zero-Quota Trivial Move Bypass (blocked when opp holds open mana or lethal/2-turn clock!)
        boolean greedyMode = AlphaZeroDriver.isGreedyMode();
        if (TRIVIAL_MAX_PRIOR < 1.0) {
            double effTrivialCap = greedyMode ? Math.max(TRIVIAL_MAX_PRIOR, 0.96) : TRIVIAL_MAX_PRIOR;
            AlphaZeroDriver.Move bestMove = (priorBest >= 0 && priorBest < live.size()) ? live.get(priorBest) : null;
            boolean clearPlainLand = bestMove != null && bestMove.sa != null && bestMove.sa.isLandAbility()
                && !EdhFeatures.isFetchLandAbility(bestMove.sa)
                && maxPrior >= 0.55 && (maxPrior - secondPrior) >= 0.20;
            boolean trivialFork = (maxPrior > effTrivialCap) || (nonLandNonPassCount < 2) || clearPlainLand;
            if (trivialFork) {
                boolean guarded = !clearPlainLand && nonLandNonPassCount >= 1 && hasTrivialBypassHazard(g, p);
                if (guarded) {
                    trivialBypassGuarded++;
                } else {
                    trivialBypassed++;
                    return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                        p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
                }
            }
        }

        // V8 Pillar 2.2: Entropy-Gated Unified Playout-Cap Randomization (active in both train and eval)
        boolean fullCap;
        if (PLAYOUT_CAP_MIN_ENTROPY > 0.0) {
            boolean highUncertainty = (priorEntropy >= PLAYOUT_CAP_MIN_ENTROPY) || ((maxPrior - secondPrior) < 0.25);
            if (!highUncertainty) {
                if (PLAYOUT_CAP_FAST_SIMS <= 0) {
                    trivialBypassed++;
                    return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                        p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
                }
                fullCap = false;
            } else {
                fullCap = greedyMode
                    || PLAYOUT_CAP_FULL_PROB >= 1.0
                    || MAIN_SIMS <= PLAYOUT_CAP_FAST_SIMS
                    || AlphaZeroDriver.currentRng().nextDouble() < PLAYOUT_CAP_FULL_PROB;
            }
        } else {
            fullCap = greedyMode
                || PLAYOUT_CAP_FULL_PROB >= 1.0
                || MAIN_SIMS <= PLAYOUT_CAP_FAST_SIMS
                || AlphaZeroDriver.currentRng().nextDouble() < PLAYOUT_CAP_FULL_PROB;
        }

        boolean isMain1 = g.getPhaseHandler().getPhase() == PhaseType.MAIN1;
        int simBudget = fullCap ? MAIN_SIMS : Math.max(4, Math.min(MAIN_SIMS, PLAYOUT_CAP_FAST_SIMS));
        if (fullCap && ADAPTIVE_SIMS && ADAPTIVE_MAX_SIMS > simBudget) {
            double[][] beliefProbs = (enc != null && enc.v5 != null) ? enc.v5.oppBeliefProbs : null;
            double maxIntBelief = maxOppInteractionBelief(beliefProbs);
            if (priorEntropy >= 1.25 || maxIntBelief >= 0.50) {
                simBudget = Math.min(ADAPTIVE_MAX_SIMS, (int) Math.round(simBudget * 1.5));
            }
        }
        simBudget = throttleSimsByGameClock(simBudget);
        if (simBudget <= 0) {
            return AlphaZeroDriver.pickPolicyOnlyPrecomputed(
                p, obs, fs, offsets, targetSeats, targetEntities, groupIds, "priority", truePriorProbs, sampleProbs, nnV);
        }

        if (!QUOTA_FULL_CAP_ONLY || fullCap) {
            mainTurnUses[actorSeat]++;
        }
        mainWindows++;

        List<Choice> baseChoices = buildPriorityChoices(p, obs, live, truePriorProbs);
        BeamRoot br = expandMultiTargetBeamArms(p, net, baseChoices, trueLogProbs, truePriorProbs, exploreLogProbs);
        Set<String> keys = new HashSet<>();
        for (Choice c : br.choices()) keys.add(c.key());

        Node root = new Node();
        int maxAct = fullCap ? GUMBEL_MAX_ACTIONS : Math.min(4, GUMBEL_MAX_ACTIONS);
        long salt = (long) mainWindows * 0x9E3779B97F4A7C15L;
        long start = System.nanoTime();
        long beforeFp = AUDIT ? fingerprint(g) : 0L;
        Random saved = MyRandom.getRandom();
        beginRootSearchContext(g, enc, fullCap);
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(br.choices().size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    br.choices(), br.exploreLogProbs(), gumbel, root, simBudget, maxAct, vRoot, salt,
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during main-phase MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, br.trueLogProbs(), truePriorProbs, br.truePriorProbs(), gumbel, finalists, nnV, priorBest, 0, fullCap);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(br.choices());
                for (int i = 0; i < simBudget; i++) {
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during main-phase MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "priority", obs, live, fs, offsets, targetSeats, targetEntities, groupIds, br.choices(), root, truePriorProbs, nnV, priorBest, 0, fullCap);
            }
        } finally {
            clearRootSearchContext();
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

        int attackBudget = throttleSimsByGameClock(ATTACK_SIMS);
        if (attackBudget <= 0 || g.isSimulationCopy() || actorSeat < 0 || actorSeat >= 4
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
        beginRootSearchContext(g, enc, true);
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(choices.size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    choices, exploreLogProbs, gumbel, root, attackBudget, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during attack MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "attack", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, trueLogProbs, truePriorProbs, truePriorProbs, gumbel, finalists, nnV, priorBest, 1);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(choices);
                for (int i = 0; i < attackBudget; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    atkTrials++;
                    try {
                        if (runCrossCombatTrial(p, root, keys, noisyPriors, simSeed, true, null, nnV, null, rootPlans) > 0) atkValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during attack MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "attack", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, truePriorProbs, nnV, priorBest, 1);
            }
        } finally {
            clearRootSearchContext();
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

        int blockBudget = throttleSimsByGameClock(BLOCK_SIMS);
        if (blockBudget <= 0 || g.isSimulationCopy() || actorSeat < 0 || actorSeat >= 4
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
        beginRootSearchContext(g, enc, true);
        try {
            if (USE_GUMBEL) {
                double[] gumbel = sampleGumbelNoise(choices.size());
                double vRoot = rootValueBaseline(nnV);
                List<Integer> finalists = runGumbelSequentialHalving(
                    choices, exploreLogProbs, gumbel, root, blockBudget, Math.min(6, GUMBEL_MAX_ACTIONS), vRoot, salt,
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
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during block MCTS");
                }
                return finalizeGumbelRoot(actorSeat, turn, "block", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, trueLogProbs, truePriorProbs, truePriorProbs, gumbel, finalists, nnV, priorBest, 2);
            } else {
                Map<String, Double> noisyPriors = buildRootPriors(choices);
                for (int i = 0; i < blockBudget; i++) {
                    long simSeed = gameSeed ^ salt ^ ((i / 2L) * 0x632be59bd9b4e019L);
                    MyRandom.setRandom(new Random(simSeed));
                    blkTrials++;
                    try {
                        if (runBlockTrial(p, root, keys, noisyPriors, simSeed, null, nnV, rootPlans) > 0) blkValid++;
                    } catch (RuntimeException ex) {
                        recordError(ex);
                    }
                }
                flushPendingLeaves();
                if (AUDIT && beforeFp != fingerprint(g)) {
                    throw new IllegalStateException("live state mutated during block MCTS");
                }
                return finalizePuctRoot(actorSeat, turn, "block", obs, null, fs, offsets, targetSeats, targetEntities, groupIds, choices, root, truePriorProbs, nnV, priorBest, 2);
            }
        } finally {
            clearRootSearchContext();
            MyRandom.setRandom(saved);
            elapsedNanos += System.nanoTime() - start;
        }
    }

    private static boolean isProtectedGumbelArm(Choice c) {
        if (c == null || c.move() == null) return false;
        AlphaZeroDriver.Move m = c.move();
        if (m.sa == null) {
            return m.f != null && m.f.length > 1 && m.f[1] > 0.5;
        }
        if (m.f != null && m.f.length > 6 && m.f[6] > 0.5) return true;
        if (EdhFeatures.isNetPositiveFastMana(m.sa)) return true;
        return EdhFeatures.isTacticalModalAbility(m.sa) || EdhFeatures.isFetchLandAbility(m.sa);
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
            List<Integer> selected = new ArrayList<>(active.subList(0, m));
            int promoted = 0;
            for (int i = m; i < active.size() && promoted < 3; i++) {
                int candIdx = active.get(i);
                if (!isProtectedGumbelArm(choices.get(candIdx))) continue;
                int evictSlot = -1;
                for (int slot = m - 1; slot >= 1; slot--) {
                    if (!isProtectedGumbelArm(choices.get(selected.get(slot)))) {
                        evictSlot = slot;
                        break;
                    }
                }
                if (evictSlot < 0) break;
                selected.set(evictSlot, candIdx);
                promoted++;
            }
            active = selected;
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
                flushPendingLeaves();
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
            flushPendingLeaves();
            if (k > 2) {
                double maxN = maxValidVisits(root, choices);
                double[] qArr = new double[n];
                boolean[] validArr = new boolean[n];
                for (int idx : active) {
                    Edge e = root.edges.get(choices.get(idx).key());
                    validArr[idx] = (e != null && e.valid > 0);
                    qArr[idx] = edgeQ(root, choices.get(idx).key(), vRoot);
                }
                double[] sigArr = computeRootSigmaValues(
                    qArr, validArr, maxN, GUMBEL_MIN_MAX_NORM, GUMBEL_SIGMA_MIN_SPAN, GUMBEL_C_VISIT, GUMBEL_C_SCALE);
                int nextK = Math.max(2, k / 2);
                active.sort((a, b) -> Double.compare(
                    gumbel[b] + logProbs[b] + sigArr[b],
                    gumbel[a] + logProbs[a] + sigArr[a]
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
        return finalizeGumbelRoot(
            actorSeat, turn, surface, obs, liveMoves, fs, offsets, targetSeats, targetEntities,
            groupIds, choices, root, logProbs, basePriorProbs, armPriorProbs, gumbel, finalists,
            nnV, priorBest, surfaceType, true
        );
    }

    private static int finalizeGumbelRoot(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> liveMoves,
        List<double[]> fs, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities,
        List<Integer> groupIds, List<Choice> choices, Node root, double[] logProbs,
        double[] basePriorProbs, double[] armPriorProbs, double[] gumbel, List<Integer> finalists,
        double nnV, int priorBest, int surfaceType, boolean recordAsSearched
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
        boolean[] validMask = new boolean[n];
        for (int i = 0; i < n; i++) {
            Edge e = root.edges.get(choices.get(i).key());
            if (e != null && e.valid > 0) {
                completedQ[i] = e.validSum / e.valid;
                validMask[i] = true;
            } else if (e != null && e.visits > 0) {
                completedQ[i] = -1.0;
            } else {
                completedQ[i] = vMix;
            }
        }
        double[] sigVals = computeRootSigmaValues(
            completedQ, validMask, maxValidN, GUMBEL_MIN_MAX_NORM, GUMBEL_SIGMA_MIN_SPAN, GUMBEL_C_VISIT, GUMBEL_C_SCALE);
        double[] improvedLogits = new double[n];
        for (int i = 0; i < n; i++) {
            improvedLogits[i] = logProbs[i] + sigVals[i];
        }
        double[] armMctsPi = AlphaZeroNet.softmax(improvedLogits);

        // V8 Pillar 4.2: Lightweight Root Regret-Matching (GT-CFR) on high-interaction / stack contested roots
        if (GT_CFR_ETA > 0.0) {
            double maxIntBelief = maxOppInteractionBelief(activeRootOppBeliefProbs);
            boolean isStackRoot = (surfaceType == 3 || surfaceType == 4);
            if (maxIntBelief > 0.35 || isStackRoot) {
                gtCfrTriggered++;
                double meanQ = sumVisitedPrior > 1e-8 ? (weightedQ / sumVisitedPrior) : vMix;
                double[] cfrLogits = new double[n];
                double sqrtN = Math.sqrt(Math.max(1.0, maxValidN));
                for (int i = 0; i < n; i++) {
                    double rVal = Math.max(-0.5, Math.min(0.5, completedQ[i] - meanQ));
                    cfrLogits[i] = logProbs[i] + GT_CFR_ETA * sqrtN * rVal;
                }
                double[] armCfrPi = AlphaZeroNet.softmax(cfrLogits);
                double blendStrength = isStackRoot ? 0.25 : 0.25 * Math.min(1.0, (maxIntBelief - 0.35) / 0.45);
                for (int i = 0; i < n; i++) {
                    armMctsPi[i] = (1.0 - blendStrength) * armMctsPi[i] + blendStrength * armCfrPi[i];
                }
            }
        }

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

        if (recordAsSearched) {
            recordSearchOutcome(surfaceType, chosenBase != priorBest);
            if (surfaceType == 0) fullCapSearched++;
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, mctsPi, basePriorProbs, vMix, nnV, chosenBase, true);
        } else {
            fastCapSearched++;
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, null, basePriorProbs, vMix, nnV, chosenBase, false);
        }
        return chosenBase;
    }

    private static int finalizePuctRoot(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> liveMoves,
        List<double[]> fs, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities,
        List<Integer> groupIds, List<Choice> choices, Node root, double[] basePriorProbs,
        double nnV, int priorBest, int surfaceType
    ) {
        return finalizePuctRoot(
            actorSeat, turn, surface, obs, liveMoves, fs, offsets, targetSeats, targetEntities,
            groupIds, choices, root, basePriorProbs, nnV, priorBest, surfaceType, true
        );
    }

    private static int finalizePuctRoot(
        int actorSeat, int turn, String surface, EdhFeatures.Observation obs, List<AlphaZeroDriver.Move> liveMoves,
        List<double[]> fs, List<Double> offsets, List<Integer> targetSeats, List<Integer> targetEntities,
        List<Integer> groupIds, List<Choice> choices, Node root, double[] basePriorProbs,
        double nnV, int priorBest, int surfaceType, boolean recordAsSearched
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

        if (recordAsSearched) {
            recordSearchOutcome(surfaceType, chosenBase != priorBest);
            if (surfaceType == 0) fullCapSearched++;
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, mctsPi, basePriorProbs, rootQ, nnV, chosenBase, true);
        } else {
            fastCapSearched++;
            AlphaZeroDriver.recordTrajectory(actorSeat, turn, surface, obs, fs, offsets, targetSeats, targetEntities, groupIds, null, basePriorProbs, rootQ, nnV, chosenBase, false);
        }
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
        } else if (surfaceType == 5) {
            endStepSearched++;
            if (changed) endStepChanged++;
        } else if (surfaceType == 6) {
            upkeepSearched++;
            if (changed) upkeepChanged++;
        } else if (surfaceType == 7) {
            combatBeginSearched++;
            if (changed) combatBeginChanged++;
        }
    }

    private static double rootValueBaseline(double nnV) {
        // Static score and nnDelta are centered at 0.0; when V9 LEAF_ABS_WEIGHT > 0, the root leaf evaluates to
        // activeRootEffNnW * LEAF_ABS_WEIGHT * clamp(nnV, -1, 1).
        double effLeafAbsW = useV9SearchFeatures() ? LEAF_ABS_WEIGHT : 0.0;
        if (effLeafAbsW > 0.0 && activeRootEffNnW > 0.0) {
            return activeRootEffNnW * effLeafAbsW * Math.max(-1.0, Math.min(1.0, nnV));
        }
        return 0.0;
    }

    /**
     * V8 Pillar 1.1: Compute Gumbel root `sigma(Q)` transformation for all root arms.
     * - Legacy mode (`useMinMaxNorm == false`): `(cVisit + maxVisits) * cScale * (clamp(Q, -1, 1) + 1) / 2`
     * - V8 Root Min-Max mode (`useMinMaxNorm == true`):
     *   `q_norm = (Q - Q_min) / max(Q_max - Q_min, minSpan)` across valid visited arms,
     *   preventing noise amplification on near-tied arms (via `minSpan = 0.08`) while restoring strong
     *   policy-improvement pull (`+3..5` logits) whenever MCTS finds a real tactical advantage!
     */
    public static double[] computeRootSigmaValues(
        double[] completedQ, boolean[] validMask, double maxVisits,
        boolean useMinMaxNorm, double minSpan, double cVisit, double cScale
    ) {
        int n = completedQ.length;
        double[] out = new double[n];
        double mult = (cVisit + Math.max(0.0, maxVisits)) * cScale;
        if (!useMinMaxNorm) {
            for (int i = 0; i < n; i++) {
                double q01 = 0.5 * (Math.max(-1.0, Math.min(1.0, completedQ[i])) + 1.0);
                out[i] = mult * q01;
            }
            return out;
        }
        double qMin = Double.POSITIVE_INFINITY;
        double qMax = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            if (validMask != null && i < validMask.length && !validMask[i]) continue;
            double q = completedQ[i];
            if (q < qMin) qMin = q;
            if (q > qMax) qMax = q;
        }
        if (!Double.isFinite(qMin) || !Double.isFinite(qMax)) {
            for (int i = 0; i < n; i++) {
                double q = completedQ[i];
                if (q < qMin) qMin = q;
                if (q > qMax) qMax = q;
            }
        }
        double span = Math.max(qMax - qMin, Math.max(1e-4, minSpan));
        for (int i = 0; i < n; i++) {
            double qNorm = Math.max(-0.5, Math.min(1.0, (completedQ[i] - qMin) / span));
            out[i] = mult * qNorm;
        }
        return out;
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
