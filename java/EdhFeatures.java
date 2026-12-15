package forge.ai.anvil;

import forge.card.CardRules;
import forge.card.CardType;
import forge.card.ColorSet;
import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
import forge.deck.CardPool;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.GameType;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.cost.CostDiscard;
import forge.game.cost.CostExile;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayLife;
import forge.game.cost.CostSacrifice;
import forge.game.keyword.Keyword;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.player.PlayerView;
import forge.game.spellability.AbilityManaPart;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetChoices;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.trigger.Trigger;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Strictly player-visible state encoding across any 2-4 player MTG format (Commander, Constructed, Brawl, etc.):
 * - V4: 28 global + 3x16 opponents + Top-24x52 visible entities + 44-dim action features
 * - V5/V8: 44 global + 3x20/26 opponents + Top-64x80 visible entities + 56-dim action features
 * - V9: 52 global + 3x30 opponents + 56d order-invariant [SELF_DECK] + Top-64x82 entities (incl. revealed opp hand)
 *       + 62-dim action features + training-only offline OppDeckBelief/OppHandSem/52d Oracle Critic targets.
 * Aligned 1-to-1 with src/mtg_alphazero/features.py. NEVER reads opponents' hidden hands or unknown library order in inference.
 */
public final class EdhFeatures {
    public static final int STATE_DIM = 24;
    public static final int GLOBAL_DIM = 28;
    public static final int OPP_SLOTS = 3;
    public static final int OPP_DIM = 16;
    public static final int MAX_ENTITIES = 24;
    public static final int ENTITY_DIM = 52;
    public static final int TEXT_EMB_DIM = OracleTextEncoder.TEXT_EMB_DIM;
    public static final int ACTION_DIM = 44;
    public static final int V3_ACTION_DIM = 40;

    // V5 Schema constants (aligned 1-to-1 with src/mtg_alphazero/features.py)
    public static final int V5_GLOBAL_DIM = 44;
    public static final int V5_OPP_DIM = 20;
    public static final int V5_MAX_ENTITIES = 64;
    public static final int V5_ENTITY_DIM = 80;
    public static final int V5_TEXT_EMB_DIM = OracleTextEncoder.V5_TEXT_EMB_DIM;
    public static final int V5_ACTION_DIM = 56;
    public static final int V5_AUX_DELTA_DIM = 8;

    // V8 Schema constants (aligned 1-to-1 with src/mtg_alphazero/features.py)
    public static final int V8_OPP_DIM = 26;
    public static final int V7_BELIEF_DIM = 3;
    public static final int V8_BELIEF_DIM = 6;

    // V9 Schema constants (aligned 1-to-1 with src/mtg_alphazero/features.py)
    public static final int V9_GLOBAL_DIM = 52;
    public static final int V9_OPP_DIM = 30;
    public static final int V9_ENTITY_DIM = 82;
    public static final int V9_DECK_STRUCT_DIM = 24;
    public static final int V9_DECK_SEM_DIM = V5_TEXT_EMB_DIM;
    public static final int V9_DECK_DIM = 56;
    public static final int V9_ACTION_DIM = 62;
    public static final int V9_BELIEF_DIM = 10;
    public static final int V9_HAND_SEM_DIM = V5_TEXT_EMB_DIM;
    public static final int V9_DECK_BELIEF_DIM = 56;
    public static final int V9_ORACLE_PRIV_DIM = 52;
    public static final int ZONE_OPP_REVEALED_HAND = 7;

    // V8/V9 100%-PUBLIC per-game opponent behavioral history (NEVER reads hidden hands or library order!)
    private static int pubHistLastTurn = -1;
    private static int pubHistLastActiveSeat = -1;
    private static final int[] pubConsecOpenManaPasses = new int[4];
    private static final int[] pubCurTurnSpells = new int[4];
    private static final int[] pubPrevTurnSpells = new int[4];
    private static final int[] pubLastOpenMana = new int[4];
    private static final int[] pubTurnsTaken = new int[4];
    private static final int[] pubCastOnOtherTurn = new int[4];
    private static final int[][] pubTargetedTurn = new int[4][4];

    static {
        resetPublicHistory();
    }

    /** Reset strictly public per-game behavioral history at the start of each live game. */
    public static void resetPublicHistory() {
        pubHistLastTurn = -1;
        pubHistLastActiveSeat = -1;
        Arrays.fill(pubConsecOpenManaPasses, 0);
        Arrays.fill(pubCurTurnSpells, 0);
        Arrays.fill(pubPrevTurnSpells, 0);
        Arrays.fill(pubLastOpenMana, 0);
        Arrays.fill(pubTurnsTaken, 0);
        Arrays.fill(pubCastOnOtherTurn, -1);
        for (int i = 0; i < 4; i++) {
            Arrays.fill(pubTargetedTurn[i], -1);
        }
    }

    /** Record a strictly public hostile action (attack or stack targeting) from actorSeat to victimSeat on `turn`. */
    public static void recordPublicTarget(int actorSeat, int victimSeat, int turn) {
        if (actorSeat >= 0 && actorSeat < 4 && victimSeat >= 0 && victimSeat < 4 && actorSeat != victimSeat) {
            if (turn > pubTargetedTurn[actorSeat][victimSeat]) {
                pubTargetedTurn[actorSeat][victimSeat] = turn;
            }
        }
    }

    /**
     * Update strictly player-visible per-game public opponent behavior history from live Game state.
     * No-op on simulation copies so MCTS rollouts never mutate live game tracking.
     */
    public static void observePublicGameState(Game g) {
        if (g == null || g.isSimulationCopy() || g.getPhaseHandler() == null) return;
        List<Player> reg = g.getRegisteredPlayers();
        if (reg == null || reg.size() < 2 || reg.size() > 4) return;
        int turn = g.getPhaseHandler().getTurn();
        Player active = g.getPhaseHandler().getPlayerTurn();
        int actSeat = active != null ? reg.indexOf(active) : -1;

        if (actSeat >= 0 && actSeat < 4) {
            if (actSeat != pubHistLastActiveSeat || turn != pubHistLastTurn) {
                if (pubHistLastActiveSeat >= 0 && pubHistLastActiveSeat < 4) {
                    int prev = pubHistLastActiveSeat;
                    pubPrevTurnSpells[prev] = pubCurTurnSpells[prev];
                    if (pubLastOpenMana[prev] >= 2 && pubCurTurnSpells[prev] <= 1) {
                        pubConsecOpenManaPasses[prev] = Math.min(8, pubConsecOpenManaPasses[prev] + 1);
                    } else {
                        pubConsecOpenManaPasses[prev] = 0;
                    }
                }
                pubCurTurnSpells[actSeat] = 0;
                pubTurnsTaken[actSeat]++;
            }
            pubHistLastTurn = turn;
            pubHistLastActiveSeat = actSeat;

            // Count strictly public spells cast this turn (both active player and instant-speed off-turn casters)
            if (g.getStack() != null && g.getStack().getSpellsCastThisTurn() != null) {
                int castByActive = 0;
                for (SpellAbility castSa : g.getStack().getSpellsCastThisTurn()) {
                    if (castSa == null) continue;
                    Player caster = castSa.getActivatingPlayer();
                    if (caster == active) {
                        castByActive++;
                    } else if (caster != null) {
                        int cSeat = reg.indexOf(caster);
                        if (cSeat >= 0 && cSeat < 4 && turn > pubCastOnOtherTurn[cSeat]) {
                            pubCastOnOtherTurn[cSeat] = turn;
                        }
                    }
                }
                if (castByActive > pubCurTurnSpells[actSeat]) {
                    pubCurTurnSpells[actSeat] = castByActive;
                }
            }
            // Track active player's public untapped mana sources (for open-mana pass detection at turn end)
            if (active != null && !active.hasLost() && active.isInGame()) {
                int openSources = 0;
                for (Card c : active.getCardsIn(ZoneType.Battlefield)) {
                    if (!c.isTapped() && (c.isLand() || !c.getManaAbilities().isEmpty())) {
                        openSources++;
                    }
                }
                pubLastOpenMana[actSeat] = openSources;
            }
        }

        // Scan strictly public Stack for hostile targeting & off-turn casts between seats
        if (g.getStack() != null) {
            for (SpellAbilityStackInstance si : g.getStack()) {
                SpellAbility sa = si != null ? si.getSpellAbility() : null;
                if (sa == null) continue;
                Player caster = sa.getActivatingPlayer();
                int casterSeat = caster != null ? reg.indexOf(caster) : -1;
                if (casterSeat < 0 || casterSeat >= reg.size()) continue;
                if (casterSeat != actSeat && sa.isSpell() && turn > pubCastOnOtherTurn[casterSeat]) {
                    pubCastOnOtherTurn[casterSeat] = turn;
                }
                for (int v = 0; v < reg.size(); v++) {
                    if (v == casterSeat) continue;
                    Player vp = reg.get(v);
                    if (vp != null && stackTargetsPlayerOrOwned(sa, vp)) {
                        recordPublicTarget(casterSeat, v, turn);
                    }
                }
            }
        }

        // Scan strictly public Combat assignments for hostile attacks between seats
        Combat combat = g.getPhaseHandler().getCombat();
        if (combat != null) {
            Player atkPlayer = combat.getAttackingPlayer();
            int atkSeat = atkPlayer != null ? reg.indexOf(atkPlayer) : -1;
            if (atkSeat >= 0 && atkSeat < 4) {
                for (Card atk : combat.getAttackers()) {
                    GameObject def = combat.getDefenderByAttacker(atk);
                    Player defPlayer = def instanceof Player dp ? dp
                        : (def instanceof Card dc ? dc.getController() : null);
                    int defSeat = defPlayer != null ? reg.indexOf(defPlayer) : -1;
                    if (defSeat >= 0 && defSeat < 4 && defSeat != atkSeat) {
                        recordPublicTarget(atkSeat, defSeat, turn);
                    }
                }
            }
        }
    }

    public static final int ZONE_BATTLEFIELD = 0;
    public static final int ZONE_OWN_HAND = 1;
    public static final int ZONE_STACK = 2;
    public static final int ZONE_COMMAND = 3;
    public static final int ZONE_GRAVEYARD = 4;
    public static final int ZONE_LIBRARY_TUTOR = 5;
    public static final int ZONE_KNOWN_TOP = 6;

    private static final ManaCostShard[] WUBRG_SHARDS = {
        ManaCostShard.WHITE, ManaCostShard.BLUE, ManaCostShard.BLACK, ManaCostShard.RED, ManaCostShard.GREEN
    };
    private static final String[] WUBRG_CHARS = {"W", "U", "B", "R", "G"};

    public static final class V5ArContext {
        public final int arStep;
        public final int maxSteps;
        public final int remainingSlots;
        public final double budgetRemaining;
        public final Set<Integer> selectedCardIds;
        public final List<Card> knownTopCards;

        public V5ArContext(
            int arStep,
            int maxSteps,
            int remainingSlots,
            double budgetRemaining,
            Set<Integer> selectedCardIds,
            List<Card> knownTopCards
        ) {
            this.arStep = arStep;
            this.maxSteps = Math.max(1, maxSteps);
            this.remainingSlots = Math.max(0, remainingSlots);
            this.budgetRemaining = Math.max(0.0, budgetRemaining);
            this.selectedCardIds = selectedCardIds != null ? selectedCardIds : Collections.emptySet();
            this.knownTopCards = knownTopCards != null ? knownTopCards : Collections.emptyList();
        }

        public static final V5ArContext EMPTY = new V5ArContext(0, 1, 0, 0.0, Collections.emptySet(), Collections.emptyList());
    }

    private EdhFeatures() {}

    public static final class Observation {
        public final double[] globalState;   // [GLOBAL_DIM = 28]
        public final double[][] opponents;   // [OPP_SLOTS = 3][OPP_DIM = 16]
        public final double[] seatAlive;     // [4]: slot 0 = self, slots 1..3 = opponents in turn order
        public final double[][] entities;    // [E <= 24][ENTITY_DIM = 52]
        public final int[] entityCardIds;    // [E] Forge card IDs (or negative synthetic IDs for modes)
        public final int maxOppPower;
        public final int maxOppLife;
        /** Optional V6 live NN 4-seat win probabilities [self, opp1, opp2, opp3] derived strictly from visible state. */
        public double[] nnSeatWinProbs;
        /** Optional V9 order-invariant remaining-library own-deck profile [V9_DECK_DIM = 56] (NEVER reads library order). */
        public double[] selfDeck;

        public Observation(double[] globalState, double[][] opponents, double[] seatAlive, int maxOppPower, int maxOppLife) {
            this(globalState, opponents, seatAlive, new double[0][0], new int[0], maxOppPower, maxOppLife);
        }

        public Observation(
            double[] globalState,
            double[][] opponents,
            double[] seatAlive,
            double[][] entities,
            int[] entityCardIds,
            int maxOppPower,
            int maxOppLife
        ) {
            this.globalState = globalState;
            this.opponents = opponents;
            this.seatAlive = seatAlive;
            this.entities = entities != null ? entities : new double[0][0];
            this.entityCardIds = entityCardIds != null ? entityCardIds : new int[0];
            this.maxOppPower = maxOppPower;
            this.maxOppLife = maxOppLife;
        }

        /** Find entity pool index (0..E-1) for a targeted Card or stack SpellAbility, or -1 if absent. */
        public int entityIndexOf(GameObject target) {
            if (target == null || entityCardIds.length == 0) return -1;
            int id = -1;
            if (target instanceof Card c) {
                id = c.getId();
            } else if (target instanceof SpellAbility sa && sa.getHostCard() != null) {
                id = sa.getHostCard().getId();
            }
            if (id < 0) return -1;
            for (int i = 0; i < entityCardIds.length; i++) {
                if (entityCardIds[i] == id) return i;
            }
            return -1;
        }
    }

    /** Build a new Observation ensuring every candidate entity (e.g. tutor library cards or modes) sits in the entity pool. */
    public static Observation withCandidateEntities(Observation base, List<double[]> candVecs, List<Integer> candIds) {
        int maxCap = (base.globalState != null && base.globalState.length >= V5_GLOBAL_DIM) ? V5_MAX_ENTITIES : MAX_ENTITIES;
        int nCand = Math.min(candVecs.size(), Math.min(candIds.size(), maxCap));
        List<double[]> mergedVecs = new ArrayList<>(maxCap);
        List<Integer> mergedIds = new ArrayList<>(maxCap);
        Set<Integer> seen = new HashSet<>();

        // Keep highest-priority existing board/stack/commander entities first while reserving room for all candidates
        int keepBase = Math.max(0, maxCap - nCand);
        for (int i = 0; i < Math.min(keepBase, base.entities.length); i++) {
            int cid = i < base.entityCardIds.length ? base.entityCardIds[i] : -(100000 + i);
            if (seen.add(cid)) {
                mergedVecs.add(base.entities[i]);
                mergedIds.add(cid);
            }
        }
        for (int i = 0; i < nCand && mergedVecs.size() < maxCap; i++) {
            int cid = candIds.get(i);
            if (seen.add(cid)) {
                mergedVecs.add(candVecs.get(i));
                mergedIds.add(cid);
            }
        }
        for (int i = keepBase; i < base.entities.length && mergedVecs.size() < maxCap; i++) {
            int cid = i < base.entityCardIds.length ? base.entityCardIds[i] : -(100000 + i);
            if (seen.add(cid)) {
                mergedVecs.add(base.entities[i]);
                mergedIds.add(cid);
            }
        }

        double[][] entArr = mergedVecs.toArray(new double[0][]);
        int[] idArr = new int[mergedIds.size()];
        for (int i = 0; i < mergedIds.size(); i++) idArr[i] = mergedIds.get(i);
        Observation out = new Observation(base.globalState, base.opponents, base.seatAlive, entArr, idArr, base.maxOppPower, base.maxOppLife);
        out.nnSeatWinProbs = base.nnSeatWinProbs;
        out.selfDeck = base.selfDeck;
        return out;
    }

    /** Format-aware starting life (40 for Commander, 20 for Constructed, 25/30 for Brawl, etc.). */
    public static int startingLife(Player p) {
        if (p != null) {
            int sl = p.getStartingLife();
            if (sl > 0) return sl;
        }
        return 40;
    }

    /** Upper life clamp for normalization (60 for 40-life Commander, 30 for 20-life Constructed). */
    public static int lifeCap(int startLife) {
        return Math.max(30, (startLife * 3) / 2);
    }

    /** True iff 21-point commander combat damage loss rule is active in this game. */
    public static boolean commanderDamageEnabled(Game g) {
        return g != null && g.getRules() != null && g.getRules().hasAppliedVariant(GameType.Commander);
    }

    /** Relative seat slot from `self`'s perspective: 0 = self, 1..(N-1) = opponents in turn order, -1 = unknown. */
    public static int relSeat(Player self, Player other) {
        if (other == null) return -1;
        if (other == self) return 0;
        List<Player> reg = self.getGame().getRegisteredPlayers();
        int myIdx = reg.indexOf(self);
        int oIdx = reg.indexOf(other);
        int n = reg.size();
        if (myIdx < 0 || oIdx < 0 || n < 2 || n > 4) return -1;
        return (oIdx - myIdx + n) % n;
    }

    public static int targetSeatOf(Player self, GameObject target) {
        if (target == null) return -1;
        Player owner = target instanceof Player tp ? tp
            : (target instanceof Card tc ? tc.getController()
            : (target instanceof SpellAbility tsa ? tsa.getActivatingPlayer() : null));
        return relSeat(self, owner);
    }

    /** Legacy 24-dim state helper (slices globalState[0..23]). */
    public static double[] encodeState(Player p) {
        Observation obs = encodeObservation(p, 0.0);
        double[] s = new double[STATE_DIM];
        System.arraycopy(obs.globalState, 0, s, 0, STATE_DIM);
        return s;
    }

    /** Full V4+Text visible observation: 28 global + 3x16 opponents + 4-seat alive + Top-24x52 visible entities. */
    public static Observation encodeObservation(Player p, double surfaceCode) {
        return encodeObservation(p, surfaceCode, true);
    }

    private static Observation encodeObservation(Player p, double surfaceCode, boolean includeEntities) {
        double[] s = new double[GLOBAL_DIM];
        double[][] opps = new double[OPP_SLOTS][OPP_DIM];
        double[] seatAlive = new double[4];
        seatAlive[0] = (!p.hasLost() && p.isInGame()) ? 1.0 : 0.0;

        Game g = p.getGame();
        PhaseType phase = g.getPhaseHandler().getPhase();
        int turn = g.getPhaseHandler().getTurn();
        int startLife = startingLife(p);
        int lCap = lifeCap(startLife);
        double lifeDiv = (double) startLife;
        boolean cmdDmgOn = commanderDamageEnabled(g);

        s[0] = Math.min(turn, 40) / 20.0;
        s[1] = g.getPhaseHandler().isPlayerTurn(p) ? 1.0 : 0.0;
        s[2] = phase == PhaseType.MAIN1 ? 1.0 : 0.0;
        s[3] = (phase != null && phase.name().startsWith("COMBAT_")) ? 1.0 : 0.0;
        s[4] = phase == PhaseType.MAIN2 ? 1.0 : 0.0;
        s[5] = Math.min(g.getStack().size(), 5) / 5.0;
        s[6] = clamp(p.getLife(), 0, lCap) / lifeDiv;

        int minOppLife = lCap, maxOppLife = 0, aliveOpps = 0;
        int oppCreaturesTotal = 0, oppPowerTotal = 0, maxOppPower = 0;

        List<Player> reg = g.getRegisteredPlayers();
        int mySeat = reg.indexOf(p);
        int nPlayers = reg.size();
        Player[] orderedOpps = new Player[OPP_SLOTS];
        if (mySeat >= 0 && nPlayers >= 2 && nPlayers <= 4) {
            int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
            for (int slot = 0; slot < oppCount; slot++) {
                orderedOpps[slot] = reg.get((mySeat + slot + 1) % nPlayers);
            }
        } else {
            int slot = 0;
            for (Player opp : p.getOpponents()) {
                if (slot < OPP_SLOTS) orderedOpps[slot++] = opp;
            }
        }

        for (int slot = 0; slot < OPP_SLOTS; slot++) {
            Player opp = orderedOpps[slot];
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            aliveOpps++;
            seatAlive[slot + 1] = 1.0;

            int life = clamp(opp.getLife(), 0, lCap);
            if (life < minOppLife) minOppLife = life;
            if (life > maxOppLife) maxOppLife = life;

            int oLandsTotal = 0, oLandsUntapped = 0, oNonlandManaUntapped = 0;
            int oCreatures = 0, oPower = 0, oTough = 0, oOtherPerms = 0;
            for (Card c : opp.getCardsIn(ZoneType.Battlefield)) {
                if (c.isLand()) {
                    oLandsTotal++;
                    if (!c.isTapped()) oLandsUntapped++;
                } else {
                    if (!c.isTapped() && !c.getManaAbilities().isEmpty()) {
                        oNonlandManaUntapped++;
                    }
                    if (c.isCreature()) {
                        oCreatures++;
                        oPower += Math.max(0, c.getNetPower());
                        oTough += Math.max(0, c.getNetToughness());
                    } else {
                        oOtherPerms++;
                    }
                }
            }
            oppCreaturesTotal += oCreatures;
            oppPowerTotal += oPower;
            if (oPower > maxOppPower) maxOppPower = oPower;

            boolean oCmdBoard = false;
            int dmgFromOppCmdsToMe = 0;
            for (Card cmd : opp.getCommanders()) {
                Card liveCmd = resolveLivePublicCommander(opp, g, cmd);
                if (liveCmd != null && liveCmd.isInZone(ZoneType.Battlefield)) oCmdBoard = true;
                if (cmdDmgOn) {
                    int d = p.getCommanderDamage(cmd);
                    if (d > dmgFromOppCmdsToMe) dmgFromOppCmdsToMe = d;
                }
            }
            int dmgFromMyCmdsToOpp = 0;
            if (cmdDmgOn) {
                for (Card myCmd : p.getCommanders()) {
                    int d = opp.getCommanderDamage(myCmd);
                    if (d > dmgFromMyCmdsToOpp) dmgFromMyCmdsToOpp = d;
                }
            }

            double[] f = opps[slot];
            f[0] = 1.0;
            f[1] = (slot + 1) / 3.0;
            f[2] = g.getPhaseHandler().isPlayerTurn(opp) ? 1.0 : 0.0;
            f[3] = life / lifeDiv;
            f[4] = Math.min(opp.getCardsIn(ZoneType.Hand).size(), 10) / 7.0;
            f[5] = Math.min(oLandsTotal, 15) / 10.0;
            f[6] = Math.min(oLandsUntapped, 15) / 10.0;
            f[7] = Math.min(oNonlandManaUntapped, 8) / 4.0;
            f[8] = Math.min(oCreatures, 12) / 6.0;
            f[9] = Math.min(oPower, 40) / 20.0;
            f[10] = Math.min(oTough, 40) / 20.0;
            f[11] = Math.min(oOtherPerms, 10) / 6.0;
            f[12] = oCmdBoard ? 1.0 : 0.0;
            f[13] = Math.min(dmgFromOppCmdsToMe, 21) / 21.0;
            f[14] = Math.min(dmgFromMyCmdsToOpp, 21) / 21.0;
            f[15] = Math.min(opp.getCardsIn(ZoneType.Graveyard).size(), 30) / 15.0;
        }
        if (aliveOpps == 0) {
            minOppLife = 0;
            maxOppLife = 0;
        }
        s[7] = minOppLife / lifeDiv;
        s[8] = maxOppLife / lifeDiv;
        s[9] = aliveOpps / 3.0;

        s[10] = Math.min(p.getCardsIn(ZoneType.Hand).size(), 10) / 7.0;

        int landsTotal = 0, landsUntapped = 0, ownNonlandManaUntapped = 0;
        int ownCreatures = 0, ownPower = 0, ownTough = 0, ownOtherPerms = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c.isLand()) {
                landsTotal++;
                if (!c.isTapped()) landsUntapped++;
            } else {
                if (!c.isTapped() && !c.getManaAbilities().isEmpty()) {
                    ownNonlandManaUntapped++;
                }
                if (c.isCreature()) {
                    ownCreatures++;
                    ownPower += Math.max(0, c.getNetPower());
                    ownTough += Math.max(0, c.getNetToughness());
                } else {
                    ownOtherPerms++;
                }
            }
        }
        s[11] = Math.min(landsTotal, 15) / 10.0;
        s[12] = Math.min(landsUntapped, 15) / 10.0;
        s[13] = Math.min(p.getLandsPlayedThisTurn(), 2) / 2.0;

        s[14] = Math.min(ownCreatures, 12) / 6.0;
        s[15] = Math.min(ownPower, 40) / 20.0;
        s[16] = Math.min(ownTough, 40) / 20.0;
        s[17] = Math.min(ownOtherPerms, 10) / 6.0;

        s[18] = Math.min(oppCreaturesTotal, 24) / 12.0;
        s[19] = Math.min(oppPowerTotal, 80) / 30.0;
        s[20] = Math.min(maxOppPower, 40) / 20.0;

        boolean cmdBoard = false, cmdZone = false;
        for (Card cmd : p.getCommanders()) {
            Card liveCmd = resolveLivePublicCommander(p, g, cmd);
            if (liveCmd != null) {
                if (liveCmd.isInZone(ZoneType.Battlefield)) cmdBoard = true;
                if (liveCmd.isInZone(ZoneType.Command)) cmdZone = true;
            }
        }
        s[21] = cmdBoard ? 1.0 : 0.0;
        s[22] = cmdZone ? 1.0 : 0.0;
        s[23] = Math.min(p.getCardsIn(ZoneType.Graveyard).size(), 30) / 15.0;

        int maxCmdDmgTaken = 0;
        for (Map.Entry<Card, Integer> entry : p.getCommanderDamage()) {
            if (entry.getValue() != null && entry.getValue() > maxCmdDmgTaken) {
                maxCmdDmgTaken = entry.getValue();
            }
        }
        s[24] = Math.min(ownNonlandManaUntapped, 8) / 4.0;
        s[25] = Math.min(p.getTotalCommanderCast(), 5) / 5.0;
        s[26] = Math.min(maxCmdDmgTaken, 21) / 21.0;
        s[27] = surfaceCode;

        // Collect strictly player-visible Top-24 entities (skipped by V5 which builds its own Top-64 pool)
        if (!includeEntities) {
            return new Observation(s, opps, seatAlive, null, null, maxOppPower, maxOppLife);
        }
        EntityPool pool = extractVisibleEntities(p, g);
        return new Observation(s, opps, seatAlive, pool.vectors, pool.cardIds, maxOppPower, maxOppLife);
    }

    /**
     * Resolve a potentially stale commander Card reference from Player.getCommanders() to its
     * live Card ONLY in public Command/Battlefield zones (O(|Command|+|Battlefield|), never scans
     * hidden Libraries/Hands and avoids Game.getCardState's full 400-card scan inside MCTS hot loops).
     */
    static Card resolveLivePublicCommander(Player owner, Game g, Card cmd) {
        if (cmd == null) return null;
        int id = cmd.getId();
        if (owner != null) {
            for (Card c : owner.getCardsIn(ZoneType.Command)) {
                if (c.getId() == id) return c;
            }
            for (Card c : owner.getCardsIn(ZoneType.Battlefield)) {
                if (c.getId() == id) return c;
            }
        }
        if (g != null) {
            for (Player pl : g.getPlayers()) {
                if (pl == null || pl == owner) continue;
                for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                    if (c.getId() == id) return c;
                }
            }
        }
        return null;
    }

    private record ScoredCard(Card card, int zoneCode, int priority) {}
    private record EntityPool(double[][] vectors, int[] cardIds) {}

    private static EntityPool extractVisibleEntities(Player self, Game g) {
        Combat combat = g.getPhaseHandler().getCombat();
        Map<Integer, ScoredCard> bestByCardId = new LinkedHashMap<>();

        // 1. Public Stack spells/abilities
        for (SpellAbilityStackInstance si : g.getStack()) {
            Card sc = si.getSourceCard();
            if (sc != null) {
                addCandidate(bestByCardId, sc, ZONE_STACK, 950 + sc.getCMC() * 5);
            }
        }

        // 2. All alive players' public zones (Battlefield, Command, top Graveyard)
        for (Player pl : g.getPlayers()) {
            if (pl == null || pl.hasLost() || !pl.isInGame()) continue;
            for (Card cmd : pl.getCommanders()) {
                Card liveCmd = resolveLivePublicCommander(pl, g, cmd);
                if (liveCmd == null) continue;
                if (liveCmd.isInZone(ZoneType.Battlefield)) {
                    addCandidate(bestByCardId, liveCmd, ZONE_BATTLEFIELD, 1000 + Math.max(0, liveCmd.getNetPower()) * 5);
                } else if (liveCmd.isInZone(ZoneType.Command)) {
                    addCandidate(bestByCardId, liveCmd, ZONE_COMMAND, 880 + liveCmd.getCMC() * 3);
                }
            }
            for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                if (c.isLand() && !c.isCreature()) continue;
                boolean inCombat = combat != null && (combat.isAttacking(c) || combat.isBlocking(c));
                int prio = inCombat ? 820 : 500;
                if (c.isCommander()) prio += 400;
                if (c.isPlaneswalker()) prio += 90;
                prio += Math.min(12, c.getCMC()) * 10;
                if (c.isCreature()) {
                    prio += Math.max(0, c.getNetPower()) * 8 + Math.max(0, c.getNetToughness()) * 3;
                }
                if (hasEvasion(c)) prio += 20;
                if (hasCombatKeyword(c)) prio += 20;
                if (!c.getStaticAbilities().isEmpty() || !c.getTriggers().isEmpty()) prio += 25;
                addCandidate(bestByCardId, c, ZONE_BATTLEFIELD, prio);
            }
            // Top public graveyard non-land threats/reanimation targets
            for (Card gc : pl.getCardsIn(ZoneType.Graveyard)) {
                if (gc.isLand()) continue;
                int prio = (pl == self ? 160 : 120) + Math.min(10, gc.getCMC()) * 6
                    + (gc.isCreature() ? Math.max(0, gc.getNetPower()) * 4 : 0);
                addCandidate(bestByCardId, gc, ZONE_GRAVEYARD, prio);
            }
        }

        // 3. OWN hand non-land cards ONLY (zero hidden opponent hand leakage!)
        for (Card hc : self.getCardsIn(ZoneType.Hand)) {
            if (hc.isLand()) continue;
            int prio = 340 + Math.min(10, hc.getCMC()) * 8 + (hc.isCreature() ? Math.max(0, hc.getNetPower()) * 3 : 10);
            addCandidate(bestByCardId, hc, ZONE_OWN_HAND, prio);
        }

        List<ScoredCard> ranked = new ArrayList<>(bestByCardId.values());
        ranked.sort((a, b) -> {
            int cmp = Integer.compare(b.priority, a.priority);
            return cmp != 0 ? cmp : Integer.compare(a.card.getId(), b.card.getId());
        });
        int count = Math.min(MAX_ENTITIES, ranked.size());
        double[][] vectors = new double[count][ENTITY_DIM];
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) {
            ScoredCard sc = ranked.get(i);
            vectors[i] = encodeCardEntity(self, sc.card, sc.zoneCode, combat);
            ids[i] = sc.card.getId();
        }
        return new EntityPool(vectors, ids);
    }

    private static void addCandidate(Map<Integer, ScoredCard> map, Card c, int zoneCode, int prio) {
        ScoredCard prev = map.get(c.getId());
        if (prev == null || prio > prev.priority) {
            map.put(c.getId(), new ScoredCard(c, zoneCode, prio));
        }
    }

    /** Encode any visible Card into the 52-dim V4+Text entity vector (20 core + 16 AST + 16 Oracle SVD). */
    public static double[] encodeCardEntity(Player perspective, Card c, int zoneCode, Combat combat) {
        double[] e = new double[ENTITY_DIM];
        if (c == null) return e;

        int ownerSeat = relSeat(perspective, c.getController() != null ? c.getController() : c.getOwner());
        if (ownerSeat >= 0 && ownerSeat < 4) e[ownerSeat] = 1.0;

        if (zoneCode == ZONE_BATTLEFIELD) e[4] = 1.0;
        else if (zoneCode == ZONE_OWN_HAND) e[5] = 1.0;
        else if (zoneCode == ZONE_STACK) e[6] = 1.0;
        else e[7] = 1.0;

        e[8] = c.isCommander() ? 1.0 : 0.0;
        e[9] = Math.min(10, Math.max(0, c.getCMC())) / 5.0;
        if (c.isCreature()) {
            e[10] = clamp(c.getNetPower(), 0, 16) / 8.0;
            e[11] = clamp(c.getNetToughness(), 0, 16) / 8.0;
            e[12] = 1.0;
        }
        e[13] = (!c.isCreature() && !c.isLand() && (c.isArtifact() || c.isEnchantment() || c.isPlaneswalker())) ? 1.0 : 0.0;
        e[14] = (zoneCode == ZONE_BATTLEFIELD && (c.isTapped() || (c.isCreature() && c.isSick()))) ? 1.0 : 0.0;
        e[15] = hasEvasion(c) ? 1.0 : 0.0;
        e[16] = hasCombatKeyword(c) ? 1.0 : 0.0;
        boolean hasManaOrAct = !c.getManaAbilities().isEmpty();
        if (!hasManaOrAct) {
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa.isAbility() && !sa.isTrigger()) {
                    hasManaOrAct = true;
                    break;
                }
            }
        }
        e[17] = hasManaOrAct ? 1.0 : 0.0;
        e[18] = (combat != null && (combat.isAttacking(c) || combat.isBlocking(c))) ? 1.0 : 0.0;
        e[19] = zoneCode == ZONE_GRAVEYARD ? 1.0 : (zoneCode == ZONE_LIBRARY_TUTOR ? 0.5 : 0.0);

        // 20..35: Live Forge Rule-AST ability semantics (strictly read-only, zero game mutation!)
        fillCardAstFeatures(c, e);

        // 36..51: Universal Frozen Oracle-Text SVD-16 embedding (cached per card!)
        String typeLine = c.getType() != null ? c.getType().toString() : "";
        double[] textEmb = OracleTextEncoder.encode(c.getName(), typeLine, c.getOracleText());
        System.arraycopy(textEmb, 0, e, 36, TEXT_EMB_DIM);
        return e;
    }

    /** Encode a modal Charm sub-ability into the same 52-dim entity space for unified mode selection. */
    public static double[] encodeModeEntity(Player perspective, SpellAbility parentSa, SpellAbility modeSa) {
        double[] e = new double[ENTITY_DIM];
        e[0] = 1.0; // self
        e[6] = 1.0; // stack/casting context
        Card host = parentSa != null ? parentSa.getHostCard() : (modeSa != null ? modeSa.getHostCard() : null);
        if (host != null) {
            e[9] = Math.min(10, Math.max(0, host.getCMC())) / 5.0;
        }
        if (modeSa != null) {
            classifySpellAbilityChain(modeSa, e);
            String desc = modeSa.getParamOrDefault("SpellDescription", modeSa.getDescription());
            double[] textEmb = OracleTextEncoder.encode(host != null ? host.getName() : "", "Modal Mode", desc);
            System.arraycopy(textEmb, 0, e, 36, TEXT_EMB_DIM);
        }
        return e;
    }

    private static void fillCardAstFeatures(Card c, double[] e) {
        // Static abilities (lords, anthems, cost reductions/taxes, restrictions)
        for (StaticAbility st : c.getStaticAbilities()) {
            Set<StaticAbilityMode> modes = st.getMode();
            if (modes == null) continue;
            for (StaticAbilityMode m : modes) {
                String mn = m.name();
                if ("Continuous".equals(mn)) {
                    if (st.hasParam("AddPower") || st.hasParam("AddToughness") || st.hasParam("AddKeyword") || st.hasParam("AddAbility")) {
                        e[20] = 1.0;
                    }
                } else if (mn.contains("Cost") || mn.contains("Cant") || mn.contains("Raise") || mn.contains("Reduce")) {
                    e[21] = 1.0;
                }
            }
        }

        // Triggers (ETB, death/sac, attack/combat/damage, spellcast/landfall/phase) + SVar effect inspection
        for (Trigger tr : c.getTriggers()) {
            String mode = tr.getMode() != null ? tr.getMode().name() : "";
            String dest = tr.getParam("Destination");
            String orig = tr.getParam("Origin");
            if ("ChangesZone".equals(mode) || "ChangesZoneAll".equals(mode)) {
                if ("Battlefield".equals(dest)) e[23] = 1.0;
                if ("Graveyard".equals(dest) && "Battlefield".equals(orig)) e[24] = 1.0;
            } else if ("Sacrificed".equals(mode)) {
                e[24] = 1.0;
            } else if ("Attacks".equals(mode) || "AttackersDeclared".equals(mode) || "DamageDone".equals(mode) || "CombatDamageDoneOnce".equals(mode)) {
                e[25] = 1.0;
            } else if ("SpellCast".equals(mode) || "LandPlayed".equals(mode) || "Drawn".equals(mode) || "Phase".equals(mode)) {
                String ph = tr.getParam("Phase");
                if ("BeginCombat".equals(ph)) e[25] = 1.0;
                else e[26] = 1.0;
            }
            // Read-only SVar chain inspection (follows Execute$ and SubAbility$ without mutating Trigger!)
            String exec = tr.getParam("Execute");
            if (exec != null && !exec.isEmpty()) {
                inspectSvarChain(c, exec, e, 0);
            }
        }

        // SpellAbilities (cast spell + activated abilities + equip)
        for (SpellAbility sa : c.getSpellAbilities()) {
            classifySpellAbilityChain(sa, e);
        }

        // Haste / Flash speed threat signal
        if (c.hasKeyword(Keyword.HASTE) || c.hasKeyword(Keyword.FLASH)) {
            e[35] = 1.0;
        }
    }

    private static void inspectSvarChain(Card c, String svarName, double[] e, int depth) {
        if (depth >= 4 || svarName == null || svarName.isEmpty()) return;
        String body = c.getSVar(svarName);
        if (body == null || body.isEmpty()) return;
        classifyRawAbilityScript(body, e);
        int subIdx = body.indexOf("SubAbility$");
        if (subIdx >= 0) {
            int start = subIdx + "SubAbility$".length();
            int end = body.indexOf('|', start);
            String next = (end >= 0 ? body.substring(start, end) : body.substring(start)).trim();
            inspectSvarChain(c, next, e, depth + 1);
        }
    }

    private static void classifyRawAbilityScript(String script, double[] e) {
        if (script.contains("AddPhase") || script.contains("AddTurn")) e[22] = 1.0;
        if (script.contains("CopyPermanent") || script.contains("DB$ Token")) {
            e[31] = 1.0;
            if (script.contains("CopyPermanent")) e[22] = 1.0;
        }
        if (script.contains("DB$ Draw") || script.contains("DB$ Dig") || script.contains("DB$ Scry") || script.contains("DB$ Surveil")) e[27] = 1.0;
        if (script.contains("Origin$ Library") && script.contains("ChangeZone")) e[28] = 1.0;
        if (script.contains("Destroy") || script.contains("Exile") || script.contains("DealDamage") || script.contains("DamageAll")
            || script.contains("Sacrifice") || script.contains("Fight")) e[29] = 1.0;
        if (script.contains("DB$ Mana") || script.contains("Untap") || (script.contains("ChangeType$ Land") && script.contains("ChangeZone"))) e[30] = 1.0;
        if (script.contains("Origin$ Graveyard") || script.contains("DB$ Mill")) e[32] = 1.0;
        if (script.contains("DB$ Pump") || script.contains("PutCounter") || script.contains("Attach") || script.contains("Proliferate")) e[33] = 1.0;
        if (script.contains("DB$ Counter") || script.contains("Protection") || script.contains("PreventDamage") || script.contains("Regenerate")) e[34] = 1.0;
        if (script.contains("LoseLife") || script.contains("Drain") || script.contains("GainLife")) e[35] = 1.0;
    }

    private static void classifySpellAbilityChain(SpellAbility sa, double[] e) {
        int steps = 0;
        for (SpellAbility part = sa; part != null && steps < 6; part = part.getSubAbility(), steps++) {
            String api = part.getApi() != null ? part.getApi().name() : "";
            if (part.isEquip()) e[33] = 1.0;
            if (oneOf(api, "AddPhase", "AddTurn")) e[22] = 1.0;
            if (oneOf(api, "Draw", "DrawDiscard", "Dig", "DigUntil", "Scry", "Surveil")) e[27] = 1.0;
            if (oneOf(api, "ChangeZone", "ChangeZoneAll")) {
                String orig = part.getParamOrDefault("Origin", "");
                String ct = part.getParamOrDefault("ChangeType", "");
                if (orig.contains("Library")) {
                    e[28] = 1.0;
                    if (ct.contains("Land")) e[30] = 1.0;
                }
                if (orig.contains("Graveyard")) e[32] = 1.0;
                String dest = part.getParamOrDefault("Destination", "");
                if (dest.contains("Exile") || dest.contains("Graveyard")) e[29] = 1.0;
            }
            if (oneOf(api, "Destroy", "DestroyAll", "Exile", "DealDamage", "DamageAll", "Sacrifice", "SacrificeAll", "Fight", "Tap", "GainControl")) e[29] = 1.0;
            if (oneOf(api, "Mana", "Untap", "UntapAll")) e[30] = 1.0;
            if (oneOf(api, "Token", "CopyPermanent", "Clone")) {
                e[31] = 1.0;
                if ("CopyPermanent".equals(api)) e[22] = 1.0;
            }
            if (oneOf(api, "Mill")) e[32] = 1.0;
            if ("Attach".equals(api) && isDebuffAura(sa.getHostCard(), part)) {
                e[29] = 1.0;
            } else if ("Pump".equals(api) && (part.getParamOrDefault("NumDef", "").startsWith("-") || part.getParamOrDefault("NumAtt", "").startsWith("-"))) {
                e[29] = 1.0;
            } else if (oneOf(api, "Pump", "PumpAll", "PutCounter", "PutCounterAll", "Attach", "Proliferate")) {
                e[33] = 1.0;
            }
            if (oneOf(api, "Counter", "Protection", "Regenerate", "PreventDamage")) e[34] = 1.0;
            if (oneOf(api, "LoseLife", "Drain", "GainLife")) e[35] = 1.0;
        }
    }

    /** V6: Classify whether an Aura/Attach ability is a lockdown/debuff/removal/theft/curse Aura rather than a friendly buff. */
    public static boolean isDebuffAura(Card c, SpellAbility sa) {
        if (c == null) return false;
        boolean isAura = c.isAura() || (sa != null && sa.getApi() != null && "Attach".equals(sa.getApi().name()) && !sa.isEquip());
        if (!isAura) return false;
        if (c.isCurse()) return true;
        if (sa != null) {
            String aiLogic = sa.getParamOrDefault("AILogic", "").toLowerCase(Locale.ROOT);
            if (aiLogic.contains("curse") || aiLogic.contains("debuff") || aiLogic.contains("control") || aiLogic.contains("pacif")) {
                return true;
            }
            String valid = sa.getParamOrDefault("ValidTgts", "").toLowerCase(Locale.ROOT);
            if (valid.contains("oppctrl") || valid.contains("opponent")) {
                return true;
            }
        }
        for (StaticAbility st : c.getStaticAbilities()) {
            String mode = st.getParamOrDefault("Mode", "");
            String addHidden = st.getParamOrDefault("AddHiddenKeyword", "").toLowerCase(Locale.ROOT);
            String addPow = st.getParamOrDefault("AddPower", "");
            String addTgh = st.getParamOrDefault("AddToughness", "");
            if ("CantAttack".equals(mode) || "CantBlock".equals(mode) || "CantAttackBlock".equals(mode)
                || "CantActivate".equals(mode) || "GainControl".equals(mode)) {
                return true;
            }
            if (st.hasParam("RemoveAllAbilities") || st.hasParam("RemoveCardTypes")
                || addHidden.contains("doesn't untap") || addHidden.contains("can't attack") || addHidden.contains("can't block")) {
                return true;
            }
            if (addPow.startsWith("-") || addTgh.startsWith("-")) {
                return true;
            }
        }
        String oracle = c.getOracleText();
        if (oracle != null) {
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("loses all abilities")
                || low.contains("can't attack")
                || low.contains("can't block")
                || low.contains("doesn't untap")
                || low.contains("you control enchanted")
                || low.contains("enchanted creature gets -")
                || low.contains("enchanted permanent is a")
                || low.contains("enchanted creature is a")
                || low.contains("has base power and toughness 0/")
                || low.contains("has base power and toughness 1/1")
                || low.contains("activated abilities can't be activated")
                || low.contains("enchant player")) {
                return true;
            }
        }
        return false;
    }

    /** V6: Identify net-positive or cheap fast-mana rocks/rituals (e.g. Sol Ring, Mana Vault, Arcane Signet, Dark Ritual). */
    public static boolean isNetPositiveFastMana(SpellAbility sa) {
        if (sa == null || !sa.isSpell() || sa.getHostCard() == null) return false;
        Card c = sa.getHostCard();
        if (c.isLand()) return false;
        int cmc = c.getCMC();
        if (sa.getPayCosts() != null && sa.getPayCosts().hasManaCost() && sa.getPayCosts().getTotalMana() != null) {
            cmc = Math.min(cmc, sa.getPayCosts().getTotalMana().getCMC());
        }
        if (cmc > 2) return false;
        String api = sa.getApi() != null ? sa.getApi().name() : "";
        if ("Mana".equals(api)) return true;
        if (!c.getManaAbilities().isEmpty()) {
            if (cmc <= 1) return true;
            // 2-CMC mana rock/dork (Signet, Talisman, etc.)
            return c.isArtifact() || c.isCreature();
        }
        return false;
    }

    /** V6: Identify high-CMC board-wide pump finishers (e.g. Craterhoof Behemoth, Moonshaker Cavalry, End-Raze Forerunners). */
    public static boolean isBoardPumpFinisher(Card c) {
        if (c == null || c.getCMC() < 5) return false;
        String oracle = c.getOracleText();
        if (oracle == null) return false;
        String low = oracle.toLowerCase(Locale.ROOT);
        return (low.contains("creatures you control get +") || low.contains("each creature you control gets +"))
            && (low.contains("until end of turn") || low.contains("trample") || low.contains("flying") || low.contains("haste"));
    }

    /** V6: Identify sacrifice-to-fetch land abilities (e.g. Tranquil Landscape, Evolving Wilds, fetchlands). */
    public static boolean isFetchLandAbility(SpellAbility sa) {
        if (sa == null || sa.isLandAbility() || sa.isSpell() || sa.getHostCard() == null) return false;
        if (!sa.getHostCard().isLand()) return false;
        for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
            String api = part.getApi() != null ? part.getApi().name() : "";
            if ("ChangeZone".equals(api)
                && part.getParamOrDefault("Origin", "").contains("Library")
                && part.getParamOrDefault("ChangeType", "").contains("Land")) {
                return true;
            }
        }
        return false;
    }

    /** V6: Identify tactical modal/charm activated abilities (e.g. Koma's tap-down/indestructible ability). */
    public static boolean isTacticalModalAbility(SpellAbility sa) {
        if (sa == null || sa.isLandAbility() || sa.isSpell()) return false;
        String api = sa.getApi() != null ? sa.getApi().name() : "";
        if ("Charm".equals(api)) return true;
        String desc = (sa.getDescription() != null ? sa.getDescription() : "").toLowerCase(Locale.ROOT);
        if (desc.contains("choose one") || desc.contains("tap target") || desc.contains("indestructible")) {
            return true;
        }
        return false;
    }

    public static boolean hasEvasion(Card c) {
        return c.hasKeyword(Keyword.FLYING) || c.hasKeyword(Keyword.TRAMPLE)
            || c.hasKeyword(Keyword.MENACE) || c.hasKeyword(Keyword.FEAR) || c.hasKeyword(Keyword.SHADOW);
    }

    public static boolean hasCombatKeyword(Card c) {
        return c.hasKeyword(Keyword.DEATHTOUCH) || c.hasKeyword(Keyword.FIRST_STRIKE)
            || c.hasKeyword(Keyword.DOUBLE_STRIKE) || c.hasKeyword(Keyword.LIFELINK)
            || c.hasKeyword(Keyword.VIGILANCE) || c.hasKeyword(Keyword.INDESTRUCTIBLE)
            || c.hasKeyword(Keyword.HEXPROOF) || c.hasKeyword(Keyword.WARD) || c.hasKeyword(Keyword.SHROUD);
    }

    public static boolean isThreatLeader(Player self, Player candidate, Observation obs) {
        if (candidate == null || candidate == self || obs == null || candidate.hasLost() || !candidate.isInGame()) {
            return false;
        }
        // V6: Prefer live player-visible NN 4-seat win probabilities when populated and decisive
        if (obs.nnSeatWinProbs != null && obs.nnSeatWinProbs.length >= 4) {
            int candRel = relSeat(self, candidate);
            if (candRel >= 1 && candRel <= 3) {
                double bestOpp = -1.0;
                for (int r = 1; r <= 3; r++) {
                    if (obs.seatAlive != null && r < obs.seatAlive.length && obs.seatAlive[r] <= 0.5) continue;
                    if (obs.nnSeatWinProbs[r] > bestOpp) bestOpp = obs.nnSeatWinProbs[r];
                }
                if (bestOpp >= 0.28) {
                    return obs.nnSeatWinProbs[candRel] >= bestOpp - 0.025;
                }
            }
        }
        int pow = 0;
        for (Card c : candidate.getCreaturesInPlay()) {
            pow += Math.max(0, c.getNetPower());
        }
        if (obs.maxOppPower > 0 && pow >= obs.maxOppPower) return true;
        return obs.maxOppPower == 0 && obs.maxOppLife > 0 && clamp(candidate.getLife(), 0, 60) >= obs.maxOppLife;
    }

    public static void fillPriorityFeatures(Player p, SpellAbility sa, GameObject target, Card sacCard, Observation obs, double[] f) {
        fillPriorityFeatures(p, sa, target, sacCard, 0, obs, f);
    }

    public static void fillPriorityFeatures(Player p, SpellAbility sa, GameObject target, Card sacCard, int xValue, Observation obs, double[] f) {
        Card c = sa.getHostCard();
        String api = sa.getApi() == null ? "" : sa.getApi().name();

        // Indices 2..15 match StudyDriver.java exactly
        f[2] = sa.isLandAbility() ? 1.0 : 0.0;
        f[3] = (sa.isSpell() && c.isCreature()) ? 1.0 : 0.0;
        f[4] = (sa.isSpell() && c.isPermanent() && !c.isCreature()) ? 1.0 : 0.0;
        f[5] = sa.isSpell() ? Math.min(c.getCMC() + Math.max(0, xValue), 10) / 5.0 : 0.0;
        f[6] = c.isCommander() ? 1.0 : 0.0;
        f[7] = sa.isEquip() ? 1.0 : 0.0;
        f[8] = oneOf(api, "Draw", "DrawDiscard", "Dig", "DigUntil") ? 1.0 : 0.0;
        f[9] = p.getGame().getPhaseHandler().isPlayerTurn(p) ? 0.0 : 1.0;
        f[10] = p.getGame().getStack().isEmpty() ? 0.0 : 1.0;

        Player targetOwner = null;
        boolean targetIsGyOrExile = false;
        boolean stackHighThreat = false;
        boolean stackHitsSelfOrWipe = false;
        boolean debuffAura = isDebuffAura(c, sa);
        boolean negPump = "Pump".equals(api)
            && (sa.getParamOrDefault("NumDef", "").startsWith("-") || sa.getParamOrDefault("NumAtt", "").startsWith("-"));
        if (target != null) {
            boolean harm = oneOf(api, "DealDamage", "Destroy", "Exile", "ChangeZone", "PumpAll", "Sacrifice", "Fight", "Counter", "Tap", "GainControl", "LoseLife")
                || debuffAura || negPump;
            boolean help = (!debuffAura && !negPump) && oneOf(api, "Equip", "Pump", "PutCounter", "GainLife", "Draw", "Attach");
            if (target instanceof Player tp) {
                targetOwner = tp;
            } else if (target instanceof Card tc) {
                targetOwner = tc.getController() != null ? tc.getController() : tc.getOwner();
                targetIsGyOrExile = tc.isInZone(ZoneType.Graveyard) || tc.isInZone(ZoneType.Exile);
                // Reanimating/returning own graveyard card is helpful, exiling opponent's graveyard card is harmful
                if (targetIsGyOrExile && oneOf(api, "ChangeZone")) {
                    String dest = sa.getParamOrDefault("Destination", "");
                    if (dest.contains("Battlefield") || dest.contains("Hand")) {
                        harm = false;
                        help = true;
                    }
                }
            } else if (target instanceof SpellAbility stackSa) {
                targetOwner = stackSa.getActivatingPlayer();
            }
            double side = targetOwner == p ? -1.0 : 1.0;
            f[11] = harm ? side : 0.0;
            f[12] = help ? -side : 0.0;
            if (target instanceof Card t) {
                double val = Math.min(10, Math.max(t.getCMC(), t.isCreature() ? t.getNetPower() : 0)) / 5.0;
                f[13] = harm ? side * val : (help && targetIsGyOrExile ? val : 0.0);
                int damage = 0;
                try {
                    String dmgParam = sa.getParamOrDefault("NumDmg", "0");
                    damage = "X".equalsIgnoreCase(dmgParam) ? Math.max(0, xValue) : Integer.parseInt(dmgParam);
                } catch (NumberFormatException ignored) {
                }
                f[14] = (damage > 0 && t.isCreature() && t.getNetToughness() - t.getDamage() <= damage) ? side : 0.0;
            } else if (target instanceof SpellAbility stackSa) {
                Card stackHost = stackSa.getHostCard();
                int cmc = stackHost != null ? stackHost.getCMC() : 2;
                Integer xPaid = stackSa.getXManaCostPaid();
                double effThreat = Math.max(1.0, cmc + (xPaid != null && xPaid > 0 ? xPaid : 0));
                boolean isCommander = stackHost != null && stackHost.isCommander();
                boolean isWipe = isStackBoardWipe(stackSa);
                boolean hitsSelf = stackTargetsPlayerOrOwned(stackSa, p);
                boolean isHighLev = isStackHighLeverage(stackSa);
                if (isCommander) effThreat += 3.0;
                if (isWipe) effThreat += 5.0;
                if (hitsSelf) effThreat += 4.0;
                if (isHighLev) effThreat += 2.5;
                f[13] = harm ? side * Math.min(10.0, effThreat) / 5.0 : 0.0;
                f[14] = (harm && (hitsSelf || isWipe)) ? side : 0.0;
                stackHighThreat = harm && side > 0 && (effThreat >= 5.0 || isCommander || isWipe || isHighLev);
                stackHitsSelfOrWipe = harm && side > 0 && (hitsSelf || isWipe);
            } else if (harm && targetOwner != null) {
                int tStart = startingLife(targetOwner);
                f[15] = side * (1.0 - Math.min(tStart, Math.max(0, targetOwner.getLife())) / (double) tStart);
            }
        } else if (isTacticalModalAbility(sa)) {
            // V6: Modal/charm activated abilities (e.g. Koma tap-down / indestructible) carry real interaction value
            if (obs != null && obs.maxOppPower > 0) {
                f[11] = 0.65;
                f[13] = Math.min(10, obs.maxOppPower) / 10.0;
            } else {
                f[12] = 0.5;
            }
        }

        // Indices 25..31: enriched land & spell features
        if (sa.isLandAbility()) {
            fillLandFeatures(p, c, f);
        }
        f[29] = (sa.isSpell() && c.isInstantOrSorcery()) ? 1.0 : 0.0;
        boolean fetchLand = isFetchLandAbility(sa);
        boolean ramp = oneOf(api, "Mana") || fetchLand
            || (sa.isSpell() && !c.isLand() && !c.getManaAbilities().isEmpty())
            || (oneOf(api, "ChangeZone") && sa.getParamOrDefault("ChangeType", "").contains("Land"));
        f[30] = ramp ? 1.0 : 0.0;
        f[31] = 0.0; // priority surface

        // Indices 32..39: V3 activated/sacrifice/mass/counterspell/threat features
        f[32] = (!sa.isLandAbility() && !sa.isSpell() && !sa.isEquip()) ? 1.0 : 0.0;
        f[33] = (sa.getPayCosts() != null && sa.getPayCosts().hasSpecificCostType(CostSacrifice.class)) ? 1.0 : 0.0;
        if (sacCard != null) {
            Combat combat = p.getGame().getPhaseHandler().getCombat();
            boolean blockingNow = combat != null && combat.isBlocking(sacCard);
            f[34] = (sacCard.isToken() || blockingNow || fetchLand) ? 1.0 : 0.0;
        } else if (fetchLand) {
            f[34] = 1.0;
        } else {
            f[34] = 0.0;
        }
        f[35] = (target == null && oneOf(api, "DestroyAll", "DamageAll", "PumpAll", "SacrificeAll", "ChangeZoneAll")) ? 1.0 : 0.0;
        f[36] = (oneOf(api, "Counter") || target instanceof SpellAbility) ? 1.0 : 0.0;
        f[38] = (targetOwner != null && isThreatLeader(p, targetOwner, obs)) ? 1.0 : 0.0;
        f[39] = 0.0;

        // Indices 40..43: V4 extensions (42/43 encode combat plan/lethal on combat surface, stack threat/urgency on priority surface)
        f[40] = targetIsGyOrExile ? 1.0 : 0.0;
        f[41] = xValue > 0 ? Math.min(10, xValue) / 5.0 : 0.0;
        f[42] = stackHighThreat ? 1.0 : 0.0;
        f[43] = stackHitsSelfOrWipe ? 1.0 : 0.0;
    }

    /** Tactical impact + castability score for shortlisting unrestricted library tutors (>12 unique cards). */
    public static int tutorPriorityScore(Player p, Card c, int availMana) {
        if (c == null) return 0;
        double[] ast = new double[ENTITY_DIM];
        fillCardAstFeatures(c, ast);
        int score = 0;
        if (c.isCommander()) score += 500;
        if (c.isLand()) {
            // Lands rank below spells unless fetchList is lands-only or player is mana-screwed
            int landsInHand = 0;
            for (Card hc : p.getCardsIn(ZoneType.Hand)) if (hc.isLand()) landsInHand++;
            int landsInPlay = p.getLandsInPlay().size();
            boolean manaShort = landsInHand == 0 && landsInPlay < 5;
            int mask = cardProducedColorMask(c, commanderColorMask(p));
            score += (manaShort ? 120 : -40) + Integer.bitCount(mask) * 18;
            return score;
        }
        if (ast[22] > 0.5) score += 130; // extra combat / extra turn / clone-copy engine (e.g. Helm of the Host)
        if (ast[28] > 0.5) score += 105; // tutor
        if (ast[29] > 0.5) score += 80;  // removal / wipe
        if (ast[27] > 0.5) score += 80;  // draw / dig engine (e.g. Rhystic Study)
        if (ast[30] > 0.5) score += 75;  // ramp / fast mana (e.g. Sol Ring)
        if (ast[32] > 0.5) score += 70;  // reanimate / graveyard recursion
        if (ast[34] > 0.5) score += 70;  // counterspell / protection
        if (ast[20] > 0.5 || ast[21] > 0.5) score += 65; // lord / anthem / tax
        if (ast[31] > 0.5) score += 55;  // token generator
        if (ast[23] > 0.5 || ast[25] > 0.5 || ast[26] > 0.5) score += 35; // ETB / combat / engine trigger
        if (c.isEquipment() || c.isPlaneswalker()) score += 25;
        int cmc = Math.max(0, c.getCMC());
        if (cmc <= availMana + 1) score += 45; // castable now or next turn
        score += Math.min(10, cmc) * 4 + (c.isCreature() ? Math.min(10, Math.max(0, c.getNetPower())) * 2 : 0);
        return score;
    }

    /**
     * Encode an in-resolution choice candidate (Tutor card, Discard/Sacrifice card, Single Entity, or Charm Mode)
     * into ACTION_DIM=44 WITHOUT polluting Priority/Combat skip_w slots (f[2..15], f[25..30]).
     * Full card/mode semantics (20 core + 16 AST + 16 Oracle SVD) flow through target-entity binding (u_tgt_ent).
     */
    public static void fillSubChoiceFeatures(
        Player p, GameObject candidate, SpellAbility sourceSa, String title, Observation obs, double[] f
    ) {
        String lowTitle = title == null ? "" : title.toLowerCase(Locale.ROOT);
        boolean isNegative = lowTitle.contains("discard") || lowTitle.contains("sacrifice")
            || lowTitle.contains("exile") || lowTitle.contains("destroy") || lowTitle.contains("lose");
        f[9] = p.getGame().getPhaseHandler().isPlayerTurn(p) ? 0.0 : 1.0;
        f[10] = p.getGame().getStack().isEmpty() ? 0.0 : 1.0;
        // Zero-skip_w channels cleanly inform act_fc that this is a choice surface (-1.0) and its polarity (+1 neg / -1 pos)
        f[31] = -1.0;
        f[33] = isNegative ? 1.0 : -1.0;

        if (candidate instanceof Card c) {
            Player owner = c.getController() != null ? c.getController() : c.getOwner();
            f[38] = (owner != null && isThreatLeader(p, owner, obs)) ? 1.0 : 0.0;
            f[40] = (c.isInZone(ZoneType.Graveyard) || c.isInZone(ZoneType.Exile)) ? 1.0 : 0.0;
        } else if (candidate instanceof Player tp) {
            f[38] = isThreatLeader(p, tp, obs) ? 1.0 : 0.0;
        }
    }

    private static void fillLandFeatures(Player p, Card land, double[] f) {
        String oracle = land.getOracleText();
        String low = oracle == null ? "" : oracle.toLowerCase();
        boolean tapped = low.contains("enters tapped") || low.contains("enters the battlefield tapped");
        boolean conditionalTapped = tapped
            && (low.contains("unless") || low.contains("pay 2 life") || low.contains("you may reveal"));
        f[25] = (tapped && !conditionalTapped) ? 1.0 : 0.0;
        f[37] = conditionalTapped ? 1.0 : 0.0;

        int cmdColors = commanderColorMask(p);
        int landMask = cardProducedColorMask(land, cmdColors);
        int distinctColors = Integer.bitCount(landMask);
        f[26] = distinctColors / 5.0;

        int boardMask = 0;
        for (Card bLand : p.getLandsInPlay()) {
            boardMask |= cardProducedColorMask(bLand, cmdColors);
        }

        int[] handPips = new int[5];
        int totalPips = 0;
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            if (hc.isLand()) continue;
            ManaCost mc = hc.getManaCost();
            if (mc == null) continue;
            for (int cIdx = 0; cIdx < 5; cIdx++) {
                int cnt = mc.getShardCount(WUBRG_SHARDS[cIdx]);
                handPips[cIdx] += cnt;
                totalPips += cnt;
            }
        }
        // V6: Also include uncast Commander(s) in Command Zone so land drops prioritize fixing Commander colors
        for (Card cmd : p.getCardsIn(ZoneType.Command)) {
            if (!cmd.isCommander()) continue;
            ManaCost mc = cmd.getManaCost();
            if (mc == null) continue;
            for (int cIdx = 0; cIdx < 5; cIdx++) {
                int cnt = mc.getShardCount(WUBRG_SHARDS[cIdx]);
                handPips[cIdx] += cnt;
                totalPips += cnt;
            }
        }

        boolean fixesMissing = false;
        int matchedPips = 0;
        for (int cIdx = 0; cIdx < 5; cIdx++) {
            int bit = 1 << cIdx;
            if ((landMask & bit) != 0) {
                matchedPips += handPips[cIdx];
                if (handPips[cIdx] > 0 && (boardMask & bit) == 0) {
                    fixesMissing = true;
                }
            }
        }
        f[27] = fixesMissing ? 1.0 : 0.0;
        f[28] = totalPips > 0 ? Math.min(1.0, (double) matchedPips / totalPips) : 0.0;
    }

    public static int commanderColorMask(Player p) {
        if (p == null) return 0b11111;
        int mask = 0;
        for (Card cmd : p.getCommanders()) {
            var ci = cmd.getRules() != null ? cmd.getRules().getColorIdentity() : cmd.getColor();
            if (ci != null) {
                if (ci.hasWhite()) mask |= 1 << 0;
                if (ci.hasBlue())  mask |= 1 << 1;
                if (ci.hasBlack()) mask |= 1 << 2;
                if (ci.hasRed())   mask |= 1 << 3;
                if (ci.hasGreen()) mask |= 1 << 4;
            }
        }
        if (mask != 0) return mask;
        // Non-Commander formats (Pioneer, Standard, Modern, etc.): infer strictly from PUBLIC zones (zero hidden-hand reads!)
        mask = inferPublicColorMask(p, null);
        return mask == 0 ? 0b11111 : mask;
    }

    /** Infer a player's color mask strictly from public battlefield/graveyard/exile/stack (+ legally revealed hand cards if viewer != null). */
    public static int inferPublicColorMask(Player p, PlayerView viewerView) {
        if (p == null) return 0;
        int mask = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            mask |= publicCardColorBits(c);
        }
        for (Card c : p.getCardsIn(ZoneType.Graveyard)) {
            mask |= publicCardColorBits(c);
        }
        for (Card c : p.getCardsIn(ZoneType.Exile)) {
            if (!c.isFaceDown()) mask |= publicCardColorBits(c);
        }
        if (p.getGame() != null && p.getGame().getStack() != null) {
            for (SpellAbilityStackInstance si : p.getGame().getStack()) {
                if (si != null && si.getActivatingPlayer() == p && si.getSourceCard() != null) {
                    mask |= publicCardColorBits(si.getSourceCard());
                }
            }
        }
        if (viewerView != null) {
            for (Card hc : p.getCardsIn(ZoneType.Hand)) {
                if (hc != null && hc.getView() != null && hc.getView().canBeShownTo(viewerView)) {
                    mask |= publicCardColorBits(hc);
                }
            }
        }
        return mask;
    }

    private static int publicCardColorBits(Card c) {
        if (c == null) return 0;
        int mask = 0;
        if (c.isLand()) {
            for (SpellAbility ma : c.getManaAbilities()) {
                AbilityManaPart mp = ma.getManaPart();
                if (mp == null) continue;
                String orig = mp.getOrigProduced();
                if (orig == null) continue;
                String up = orig.toUpperCase(Locale.ROOT);
                if (up.contains("COMBO") || up.contains("ANY")) continue; // Don't inflate all 5 colors from Mana Confluence
                for (int i = 0; i < 5; i++) {
                    if (up.contains(WUBRG_CHARS[i])) mask |= (1 << i);
                }
            }
            if (mask == 0) {
                var ci = c.getRules() != null ? c.getRules().getColorIdentity() : null;
                if (ci != null) {
                    if (ci.hasWhite()) mask |= 1 << 0;
                    if (ci.hasBlue())  mask |= 1 << 1;
                    if (ci.hasBlack()) mask |= 1 << 2;
                    if (ci.hasRed())   mask |= 1 << 3;
                    if (ci.hasGreen()) mask |= 1 << 4;
                }
            }
            return mask;
        }
        ColorSet col = c.getColor();
        if (col != null) {
            if (col.hasWhite()) mask |= 1 << 0;
            if (col.hasBlue())  mask |= 1 << 1;
            if (col.hasBlack()) mask |= 1 << 2;
            if (col.hasRed())   mask |= 1 << 3;
            if (col.hasGreen()) mask |= 1 << 4;
        }
        ManaCost mc = c.getManaCost();
        if (mc != null && !mc.isNoCost()) {
            for (int i = 0; i < 5; i++) {
                if (mc.getShardCount(WUBRG_SHARDS[i]) > 0) mask |= (1 << i);
            }
        }
        return mask;
    }

    public static int cardProducedColorMask(Card card, int cmdColorMask) {
        int mask = 0;
        for (SpellAbility ma : card.getManaAbilities()) {
            AbilityManaPart mp = ma.getManaPart();
            if (mp == null) continue;
            String orig = mp.getOrigProduced();
            if (orig == null) continue;
            String up = orig.toUpperCase();
            if (up.contains("COMBO") || up.contains("ANY")) {
                mask |= cmdColorMask;
                continue;
            }
            for (int i = 0; i < 5; i++) {
                if (up.contains(WUBRG_CHARS[i])) mask |= (1 << i);
            }
        }
        if (card.isLand()) {
            // V6: Recognize fetchlands (e.g. Tranquil Landscape, Evolving Wilds, true fetches) as color-fixing sources
            for (SpellAbility sa : card.getSpellAbilities()) {
                if (!isFetchLandAbility(sa)) continue;
                for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
                    String api = part.getApi() != null ? part.getApi().name() : "";
                    if (!"ChangeZone".equals(api)) continue;
                    String ct = part.getParamOrDefault("ChangeType", "").toLowerCase(Locale.ROOT);
                    int fetchMask = 0;
                    if (ct.contains("plains"))   fetchMask |= 1 << 0;
                    if (ct.contains("island"))   fetchMask |= 1 << 1;
                    if (ct.contains("swamp"))    fetchMask |= 1 << 2;
                    if (ct.contains("mountain")) fetchMask |= 1 << 3;
                    if (ct.contains("forest"))   fetchMask |= 1 << 4;
                    if (fetchMask == 0 && ct.contains("basic")) {
                        fetchMask = cmdColorMask;
                    }
                    mask |= (fetchMask & cmdColorMask);
                }
            }
        }
        if (mask == 0 && card.getOracleText() != null) {
            String low = card.getOracleText().toLowerCase();
            if (low.contains("commander's color identity") || low.contains("mana of any color")) {
                mask = cmdColorMask;
            }
        }
        return mask;
    }

    /**
     * 100% public: count untapped battlefield mana sources per WUBRG color + total available open mana.
     * Returns int[6] = {openW, openU, openB, openR, openG, totalOpenMana}. Never reads hidden zones.
     */
    public static int[] publicOpenManaByColor(Player p) {
        int[] out = new int[6];
        if (p == null || p.hasLost() || !p.isInGame()) return out;
        int cmdMask = commanderColorMask(p);
        int sources = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c == null || c.isTapped()) continue;
            if (c.isCreature() && c.isSick()) continue;
            if (c.getManaAbilities().isEmpty()) continue;
            int cm = cardProducedColorMask(c, cmdMask);
            sources++;
            for (int i = 0; i < 5; i++) {
                if ((cm & (1 << i)) != 0) out[i]++;
            }
        }
        int poolAmt = 0;
        if (p.getManaPool() != null) {
            poolAmt = p.getManaPool().totalMana();
        }
        out[5] = Math.max(sources, trueAvailableMana(p)) + poolAmt;
        return out;
    }

    /** True if any part of a stack spell/ability is a mass removal / board wipe effect. */
    public static boolean isStackBoardWipe(SpellAbility stackSa) {
        for (SpellAbility part = stackSa; part != null; part = part.getSubAbility()) {
            String pApi = part.getApi() != null ? part.getApi().name() : "";
            if (oneOf(pApi, "DestroyAll", "DamageAll", "SacrificeAll", "ChangeZoneAll")) {
                return true;
            }
            if ("PumpAll".equals(pApi)) {
                String numDef = part.getParamOrDefault("NumDef", "");
                if (numDef.startsWith("-")) return true;
            }
        }
        return false;
    }

    /** True if any part of a stack spell/ability is a tutor, extra turn, or counterspell. */
    public static boolean isStackHighLeverage(SpellAbility stackSa) {
        for (SpellAbility part = stackSa; part != null; part = part.getSubAbility()) {
            String pApi = part.getApi() != null ? part.getApi().name() : "";
            if (oneOf(pApi, "Counter", "AddTurn", "AddPhase", "CopySpellAbility", "GainControl")) {
                return true;
            }
            if ("ChangeZone".equals(pApi) && "Library".equalsIgnoreCase(part.getParamOrDefault("Origin", ""))) {
                return true;
            }
        }
        return false;
    }

    /** True if any part of a stack spell/ability directly targets `p`, a permanent controlled by `p`, or a stack spell by `p`. */
    public static boolean stackTargetsPlayerOrOwned(SpellAbility stackSa, Player p) {
        if (stackSa == null || p == null) return false;
        for (SpellAbility part = stackSa; part != null; part = part.getSubAbility()) {
            TargetChoices tc = part.getTargets();
            if (tc == null) continue;
            for (Player tp : tc.getTargetPlayers()) {
                if (tp == p) return true;
            }
            for (Card c : tc.getTargetCards()) {
                if (c != null && c.getController() == p) return true;
            }
            for (SpellAbility ts : tc.getTargetSpells()) {
                if (ts != null && ts.getActivatingPlayer() == p) return true;
            }
        }
        return false;
    }

    /** True if `c` is an instant-speed card with a Counter spell ability. */
    public static boolean isInstantCounterspell(Card c) {
        if (c == null || c.isLand()) return false;
        if (!c.isInstant() && !c.hasKeyword(Keyword.FLASH)) return false;
        for (SpellAbility sa : c.getSpellAbilities()) {
            for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
                String pApi = part.getApi() != null ? part.getApi().name() : "";
                if ("Counter".equals(pApi)) return true;
            }
        }
        return false;
    }

    /** True if `c` is a non-land card with a mass removal / board wipe ability or oracle text. */
    public static boolean isCardBoardWipe(Card c) {
        if (c == null || c.isLand()) return false;
        for (SpellAbility sa : c.getSpellAbilities()) {
            int steps = 0;
            for (SpellAbility part = sa; part != null && steps < 12; part = part.getSubAbility(), steps++) {
                String pApi = part.getApi() != null ? part.getApi().name() : "";
                if (oneOf(pApi, "DestroyAll", "DamageAll", "SacrificeAll", "ChangeZoneAll")) {
                    return true;
                }
                if ("PumpAll".equals(pApi)) {
                    String numDef = part.getParamOrDefault("NumDef", "");
                    if (numDef.startsWith("-")) return true;
                }
            }
        }
        String oracle = c.getOracleText();
        if (oracle != null) {
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("destroy all creatures")
                || low.contains("exile all creatures")
                || low.contains("all creatures get -")
                || low.contains("return all creatures to their owners' hands")
                || (low.contains("deals ") && low.contains("damage to each creature"))) {
                return true;
            }
        }
        return false;
    }

    /** True if `c` is an instant-speed (Instant or Flash) card with removal/interaction ability. */
    public static boolean isCardInstantRemoval(Card c) {
        if (c == null || c.isLand()) return false;
        if (!c.isInstant() && !c.hasKeyword(Keyword.FLASH)) return false;
        for (SpellAbility sa : c.getSpellAbilities()) {
            if (isDebuffAura(c, sa)) return true;
            int steps = 0;
            for (SpellAbility part = sa; part != null && steps < 12; part = part.getSubAbility(), steps++) {
                String pApi = part.getApi() != null ? part.getApi().name() : "";
                if (oneOf(pApi, "Destroy", "Exile", "DealDamage", "Fight", "Tap", "GainControl", "Sacrifice")) {
                    return true;
                }
                if ("ChangeZone".equals(pApi)) {
                    String orig = part.getParamOrDefault("Origin", "").trim();
                    if (orig.isEmpty() || orig.contains("Battlefield") || orig.toLowerCase(Locale.ROOT).contains("battlefield")) {
                        return true;
                    }
                }
                if (isDebuffAura(c, part)) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Estimate max mana produced by a single untapped mana source permanent (handles Sol Ring/Basalt/Kinnan). */
    public static int manaProducedByCard(Card c, boolean hasNonlandManaDoubler) {
        if (c == null || c.isTapped() || c.getManaAbilities().isEmpty()) return 0;
        if (c.isCreature() && c.isSick() && !c.hasKeyword(Keyword.HASTE)) return 0;
        int best = 0;
        for (SpellAbility ma : c.getManaAbilities()) {
            // Skip costly non-tap mana abilities here (counted separately when casting)
            if (isCostlyManaAbility(ma)) continue;
            AbilityManaPart mp = ma.getManaPart();
            if (mp == null) continue;
            int amt = 1;
            String orig = mp.getOrigProduced();
            if (orig != null && !orig.isBlank()) {
                String[] toks = orig.trim().split("\\s+");
                if (toks.length > 1) amt = Math.max(amt, toks.length);
            }
            String amtParam = ma.getParam("Amount");
            if (amtParam != null && amtParam.chars().allMatch(Character::isDigit)) {
                try {
                    amt = Math.max(amt, Integer.parseInt(amtParam));
                } catch (NumberFormatException ignored) {
                }
            }
            if (amt > best) best = amt;
        }
        if (best <= 0) best = 1;
        if (hasNonlandManaDoubler && !c.isLand()) {
            best += 1;
        }
        return best;
    }

    /** True if `p` controls a Kinnan-style nonland mana bonus permanent. */
    public static boolean controlsNonlandManaDoubler(Player p) {
        if (p == null) return false;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            String oracle = c.getOracleText();
            if (oracle == null) continue;
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("tap a nonland permanent for mana") && low.contains("add one mana")) {
                return true;
            }
        }
        return false;
    }

    /** Real untapped mana availability counting multi-mana sources (Sol Ring, Basalt Monolith, Kinnan, floating). */
    public static int trueAvailableMana(Player p) {
        if (p == null || !p.isInGame()) return 0;
        int total = p.getManaPool().totalMana();
        boolean doubler = controlsNonlandManaDoubler(p);
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isTapped() && !c.getManaAbilities().isEmpty()) {
                total += manaProducedByCard(c, doubler);
            }
        }
        return total;
    }

    /** True if `sa` is a mana ability with a non-trivial cost (pay life, sacrifice, exile, discard — e.g. Treasonous Ogre, Food Chain, Spirit Guide, Altars). */
    public static boolean isCostlyManaAbility(SpellAbility sa) {
        if (sa == null || !sa.isManaAbility() || sa.getPayCosts() == null) return false;
        for (CostPart cp : sa.getPayCosts().getCostParts()) {
            if (cp instanceof CostPayLife || cp instanceof CostSacrifice || cp instanceof CostExile || cp instanceof CostDiscard) {
                return true;
            }
        }
        return false;
    }

    /** Strictly player-visible check: does `p` hold an instant counterspell castable for 0 mana via alternative cost? */
    public static boolean hasFreeCounterReady(Player p) {
        if (p == null || !p.isInGame()) return false;
        boolean ownCommanderOnBoard = false;
        boolean hasNontokenBlueCreature = false;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCommander()) ownCommanderOnBoard = true;
            if (c.isCreature() && !c.isToken() && c.getColor() != null && c.getColor().hasBlue()) {
                hasNontokenBlueCreature = true;
            }
        }
        int blueCardsInHand = 0;
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            if (hc.getColor() != null && hc.getColor().hasBlue()) blueCardsInHand++;
        }
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            if (!isInstantCounterspell(hc)) continue;
            ManaCost mc = hc.getManaCost();
            if (mc != null && !mc.isNoCost() && mc.getCMC() == 0) {
                return true; // Pact of Negation, Mental Misstep (life)
            }
            for (StaticAbility st : hc.getStaticAbilities()) {
                Set<StaticAbilityMode> modes = st.getMode();
                if (modes == null) continue;
                boolean isAlt = false;
                for (StaticAbilityMode m : modes) {
                    if ("AlternativeCost".equals(m.name())) {
                        isAlt = true;
                        break;
                    }
                }
                if (!isAlt) continue;
                String costStr = st.getParamOrDefault("Cost", "");
                String isPres = st.getParamOrDefault("IsPresent", "");
                if ("0".equals(costStr.trim())) {
                    if (isPres.contains("IsCommander")) {
                        if (ownCommanderOnBoard) return true;
                    } else {
                        return true;
                    }
                }
                if (costStr.contains("ExileFromHand") && costStr.contains("Blue") && blueCardsInHand >= 2) {
                    return true; // Force of Will / Force of Negation
                }
                if (costStr.contains("Sac<") && costStr.contains("Blue") && hasNontokenBlueCreature) {
                    return true; // Flare of Denial
                }
            }
        }
        return false;
    }

    /**
     * Strictly player-visible readiness score in {0.0, 1.0, 1.25} indicating whether `p` currently holds
     * at least one instant-speed counterspell in OWN hand castable either via open mana OR free alternative cost.
     */
    public static double counterHoldReadiness(Player p) {
        if (p == null || !p.isInGame()) return 0.0;
        List<Card> countersInHand = null;
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            if (isInstantCounterspell(hc)) {
                if (countersInHand == null) countersInHand = new ArrayList<>(4);
                countersInHand.add(hc);
            }
        }
        if (countersInHand == null || countersInHand.isEmpty()) return 0.0;

        int cmdColors = commanderColorMask(p);
        boolean doubler = controlsNonlandManaDoubler(p);
        int untappedTotal = p.getManaPool().totalMana();
        int[] untappedByColor = new int[5];
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c.isTapped() || c.getManaAbilities().isEmpty()) continue;
            if (c.isCreature() && c.isSick() && !c.hasKeyword(Keyword.HASTE)) continue;
            int amt = manaProducedByCard(c, doubler);
            untappedTotal += amt;
            int mask = cardProducedColorMask(c, cmdColors);
            for (int i = 0; i < 5; i++) {
                if ((mask & (1 << i)) != 0) untappedByColor[i] += amt;
            }
        }

        int ready = hasFreeCounterReady(p) ? 1 : 0;
        for (Card ctr : countersInHand) {
            ManaCost mc = ctr.getManaCost();
            if (mc == null || mc.isNoCost()) continue;
            int minMana = mc.getCMC() + (mc.getShardCount(ManaCostShard.X) > 0 ? 1 : 0);
            if (untappedTotal < minMana) continue;
            boolean colorsOk = true;
            for (int i = 0; i < 5; i++) {
                if (untappedByColor[i] < mc.getShardCount(WUBRG_SHARDS[i])) {
                    colorsOk = false;
                    break;
                }
            }
            if (colorsOk) ready++;
        }
        if (ready <= 0) return 0.0;
        return ready == 1 ? 1.0 : 1.25;
    }

    /**
     * Called by hooked ComputerUtilMana.sortManaAbilities (AI seat only) to prioritize preserving
     * colors needed for instant-speed counterspells & instant interaction in own hand when paying generic mana.
     */
    public static void boostInstantManaReservePips(Iterable<Card> remainingHand, int[] maxPips) {
        if (remainingHand == null || maxPips == null || maxPips.length < 5) return;
        for (Card hc : remainingHand) {
            if (hc == null || hc.isLand()) continue;
            boolean isCtr = isInstantCounterspell(hc);
            if (!isCtr && !hc.isInstant() && !hc.hasKeyword(Keyword.FLASH)) continue;
            ManaCost mc = hc.getManaCost();
            if (mc == null || mc.isNoCost()) continue;
            int bonus = isCtr ? 6 : 2;
            for (int i = 0; i < 5; i++) {
                int pips = mc.getShardCount(WUBRG_SHARDS[i]);
                if (pips > 0) {
                    maxPips[i] += pips * bonus;
                }
            }
        }
    }

    // ---- V5 / V8 / V9 Observation, Own-Deck Profile, Entity, Action & Offline Target Encoders ----

    private static final class DeckCardProfile {
        final boolean isLand;
        final boolean isCreature;
        final boolean isInstantOrSorcery;
        final boolean isEnchantmentOrAura;
        final boolean isAura;
        final boolean isArtifactOrVehicle;
        final boolean isPlaneswalker;
        final boolean isPermanent;
        final int cmc;
        final int pipMask; // bits 0..4 for W,U,B,R,G
        final boolean isRamp;
        final boolean isDrawFilter;
        final boolean isSpotRemoval;
        final boolean isBoardWipe;
        final boolean isCounterspell;
        final boolean isDiscardDisrupt;
        final boolean isBurnReach;
        final boolean isTutorDig;
        final boolean isGySynergy;
        final boolean isTopendFinisher;
        final double[] sem32; // length 32

        DeckCardProfile(PaperCard pc) {
            CardRules rules = pc != null ? pc.getRules() : null;
            CardType ct = rules != null ? rules.getType() : null;
            this.isLand = ct != null && ct.isLand();
            this.isCreature = ct != null && ct.isCreature();
            this.isInstantOrSorcery = ct != null && (ct.isInstant() || ct.isSorcery());
            this.isAura = ct != null && ct.hasSubtype("Aura");
            this.isEnchantmentOrAura = ct != null && (ct.isEnchantment() || this.isAura);
            boolean isVehicle = ct != null && ct.hasSubtype("Vehicle");
            this.isArtifactOrVehicle = ct != null && (ct.isArtifact() || isVehicle);
            this.isPlaneswalker = ct != null && ct.isPlaneswalker();
            this.isPermanent = ct != null && ct.isPermanent();

            ManaCost mc = rules != null ? rules.getManaCost() : null;
            this.cmc = (mc != null && !mc.isNoCost()) ? Math.max(0, mc.getCMC()) : 0;
            int pm = 0;
            if (!this.isLand) {
                if (mc != null && !mc.isNoCost()) {
                    for (int i = 0; i < 5; i++) {
                        if (mc.getShardCount(WUBRG_SHARDS[i]) > 0) pm |= (1 << i);
                    }
                }
                ColorSet col = rules != null ? rules.getColor() : null;
                if (col != null) {
                    if (col.hasWhite()) pm |= 1 << 0;
                    if (col.hasBlue())  pm |= 1 << 1;
                    if (col.hasBlack()) pm |= 1 << 2;
                    if (col.hasRed())   pm |= 1 << 3;
                    if (col.hasGreen()) pm |= 1 << 4;
                }
            }
            this.pipMask = pm;

            String oracle = rules != null && rules.getOracleText() != null ? rules.getOracleText() : "";
            String low = oracle.toLowerCase(Locale.ROOT);
            this.isRamp = !this.isLand && (low.contains("add {") || low.contains("add one mana") || low.contains("add two mana")
                || (low.contains("search your library for") && low.contains("land"))
                || low.contains("treasure token") || low.contains("additional land"));
            this.isDrawFilter = !this.isLand && (low.contains("draw a card") || low.contains("draw two") || low.contains("draw three")
                || low.contains("draw cards") || low.contains("scry ") || low.contains("surveil ") || low.contains("connive"));
            this.isBoardWipe = !this.isLand && (low.contains("destroy all") || low.contains("exile all")
                || low.contains("all creatures get -") || low.contains("each creature gets -")
                || (low.contains("deals ") && low.contains("damage to each creature")));
            this.isSpotRemoval = !this.isLand && !this.isBoardWipe && (low.contains("destroy target") || low.contains("exile target")
                || (low.contains("deals ") && low.contains("damage to target")) || low.contains("target creature gets -")
                || low.contains("fights target") || low.contains("return target") && low.contains("to its owner's hand"));
            this.isCounterspell = !this.isLand && low.contains("counter target");
            this.isDiscardDisrupt = !this.isLand && (low.contains("discards") || (low.contains("discard") && low.contains("opponent"))
                || (low.contains("reveals their hand") && low.contains("choose")));
            this.isBurnReach = !this.isLand && ((low.contains("deals ") && (low.contains("any target") || low.contains("target player")
                || low.contains("target opponent") || low.contains("each opponent")))
                || low.contains("each opponent loses") || low.contains("target opponent loses"));
            this.isTutorDig = !this.isLand && (low.contains("search your library") || low.contains("look at the top"));
            this.isGySynergy = !this.isLand && (low.contains("from your graveyard") || low.contains("in your graveyard")
                || low.contains("delve") || low.contains("escape") || low.contains("flashback")
                || low.contains("mill ") || low.contains("unearth") || low.contains("reanimate"));
            this.isTopendFinisher = !this.isLand && (this.cmc >= 4 || this.isPlaneswalker);

            if (this.isLand) {
                this.sem32 = new double[V5_TEXT_EMB_DIM];
            } else {
                String name = pc != null ? pc.getName() : "";
                String typeLine = ct != null ? ct.toString() : "";
                this.sem32 = OracleTextEncoder.encodeV5(name, typeLine, oracle);
            }
        }
    }

    private static final Map<String, DeckCardProfile> DECK_PROFILE_CACHE = new ConcurrentHashMap<>();

    private static DeckCardProfile profileForPaperCard(PaperCard pc) {
        if (pc == null) return null;
        String key = pc.getName();
        if (key == null || key.isEmpty()) return new DeckCardProfile(pc);
        return DECK_PROFILE_CACHE.computeIfAbsent(key, k -> new DeckCardProfile(pc));
    }

    /**
     * Collect unordered remaining-library multiset strictly as `registeredDeck - visibleZones` (own Hand +
     * all players' public Battlefield/Graveyard/Exile/Stack/Command).
     * NEVER accesses `ZoneType.Library`! Zero library-order leakage guaranteed.
     */
    private static Map<PaperCard, Integer> computeUnorderedRemainingDeck(Player p, Game g) {
        Map<PaperCard, Integer> rem = new LinkedHashMap<>();
        if (p == null || g == null) return rem;
        var regP = p.getRegisteredPlayer();
        if (regP == null || regP.getDeck() == null || regP.getDeck().getMain() == null) return rem;
        CardPool main = regP.getDeck().getMain();
        Map<String, PaperCard> nameToPc = new HashMap<>();
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (Map.Entry<PaperCard, Integer> entry : main) {
            PaperCard pc = entry.getKey();
            int cnt = entry.getValue() != null ? entry.getValue() : 0;
            if (pc == null || cnt <= 0) continue;
            nameToPc.putIfAbsent(pc.getName(), pc);
            counts.merge(pc.getName(), cnt, Integer::sum);
        }
        if (counts.isEmpty()) return rem;

        // Subtract cards owned by `p` in visible non-library zones (own hand + public zones across table)
        for (Card c : p.getCardsIn(ZoneType.Hand)) {
            if (!c.isToken() && c.getOwner() == p) decrementCount(counts, c.getName());
        }
        for (Player pl : g.getPlayers()) {
            if (pl == null) continue;
            for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                if (!c.isToken() && c.getOwner() == p) decrementCount(counts, c.getName());
            }
            for (Card c : pl.getCardsIn(ZoneType.Graveyard)) {
                if (!c.isToken() && c.getOwner() == p) decrementCount(counts, c.getName());
            }
            for (Card c : pl.getCardsIn(ZoneType.Exile)) {
                if (!c.isToken() && c.getOwner() == p) decrementCount(counts, c.getName());
            }
            for (Card c : pl.getCardsIn(ZoneType.Command)) {
                if (!c.isToken() && c.getOwner() == p) decrementCount(counts, c.getName());
            }
        }
        if (g.getStack() != null) {
            for (SpellAbilityStackInstance si : g.getStack()) {
                Card sc = si != null ? si.getSourceCard() : null;
                if (sc != null && !sc.isToken() && sc.getOwner() == p) {
                    decrementCount(counts, sc.getName());
                }
            }
        }
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            if (e.getValue() > 0) {
                PaperCard pc = nameToPc.get(e.getKey());
                if (pc != null) rem.put(pc, e.getValue());
            }
        }
        return rem;
    }

    private static void decrementCount(Map<String, Integer> counts, String name) {
        if (name == null) return;
        Integer cur = counts.get(name);
        if (cur != null && cur > 0) {
            counts.put(name, cur - 1);
        }
    }

    /**
     * V9 Order-Invariant Remaining-Library Profile (`[SELF_DECK]` 56d: 24d structural densities + 32d semantic centroid).
     * Computed strictly from `registeredDeck - visibleZones`; NEVER reads `ZoneType.Library` order!
     */
    public static double[] encodeOwnDeckProfile(Player p, Game g) {
        double[] out = new double[V9_DECK_DIM];
        if (p == null || g == null) return out;
        var regP = p.getRegisteredPlayer();
        int initSize = (regP != null && regP.getDeck() != null && regP.getDeck().getMain() != null)
            ? Math.max(1, regP.getDeck().getMain().countAll())
            : 60;
        Map<PaperCard, Integer> rem = computeUnorderedRemainingDeck(p, g);
        if (rem.isEmpty()) return out;

        int total = 0, lands = 0, nonlands = 0;
        int[] colorCnt = new int[5];
        double cmcSum = 0.0;
        int lowCmc = 0, creatures = 0, instSorc = 0, enchAura = 0, artVeh = 0, pws = 0;
        int ramp = 0, draw = 0, spotRem = 0, wipe = 0, counter = 0, discard = 0, burn = 0, tutorDig = 0, gySyn = 0, topend = 0;
        double[] semSum = new double[V9_DECK_SEM_DIM];

        for (Map.Entry<PaperCard, Integer> e : rem.entrySet()) {
            int cnt = e.getValue();
            if (cnt <= 0) continue;
            DeckCardProfile prof = profileForPaperCard(e.getKey());
            if (prof == null) continue;
            total += cnt;
            if (prof.isLand) {
                lands += cnt;
                continue;
            }
            nonlands += cnt;
            for (int c = 0; c < 5; c++) {
                if ((prof.pipMask & (1 << c)) != 0) colorCnt[c] += cnt;
            }
            cmcSum += prof.cmc * cnt;
            if (prof.cmc <= 2) lowCmc += cnt;
            if (prof.isCreature) creatures += cnt;
            if (prof.isInstantOrSorcery) instSorc += cnt;
            if (prof.isEnchantmentOrAura) enchAura += cnt;
            if (prof.isArtifactOrVehicle) artVeh += cnt;
            if (prof.isPlaneswalker) pws += cnt;
            if (prof.isRamp) ramp += cnt;
            if (prof.isDrawFilter) draw += cnt;
            if (prof.isSpotRemoval) spotRem += cnt;
            if (prof.isBoardWipe) wipe += cnt;
            if (prof.isCounterspell) counter += cnt;
            if (prof.isDiscardDisrupt) discard += cnt;
            if (prof.isBurnReach) burn += cnt;
            if (prof.isTutorDig) tutorDig += cnt;
            if (prof.isGySynergy) gySyn += cnt;
            if (prof.isTopendFinisher) topend += cnt;
            for (int k = 0; k < V9_DECK_SEM_DIM; k++) {
                semSum[k] += prof.sem32[k] * cnt;
            }
        }

        double denomAll = Math.max(1, total);
        double denomNl = Math.max(1, nonlands);
        out[0] = Math.min(1.0, total / (double) initSize);
        out[1] = lands / denomAll;
        for (int c = 0; c < 5; c++) out[2 + c] = colorCnt[c] / denomNl;
        out[7] = Math.min(1.0, (cmcSum / denomNl) / 6.0);
        out[8] = lowCmc / denomNl;
        out[9] = creatures / denomAll;
        out[10] = instSorc / denomAll;
        out[11] = enchAura / denomAll;
        out[12] = artVeh / denomAll;
        out[13] = pws / denomAll;
        out[14] = ramp / denomNl;
        out[15] = draw / denomNl;
        out[16] = spotRem / denomNl;
        out[17] = wipe / denomNl;
        out[18] = counter / denomNl;
        out[19] = discard / denomNl;
        out[20] = burn / denomNl;
        out[21] = tutorDig / denomNl;
        out[22] = gySyn / denomNl;
        out[23] = topend / denomNl;

        // L2-normalized semantic centroid over remaining nonland cards
        double normSq = 0.0;
        for (int k = 0; k < V9_DECK_SEM_DIM; k++) normSq += semSum[k] * semSum[k];
        if (normSq > 1e-12) {
            double inv = 1.0 / Math.sqrt(normSq);
            for (int k = 0; k < V9_DECK_SEM_DIM; k++) out[V9_DECK_STRUCT_DIM + k] = semSum[k] * inv;
        }
        return out;
    }

    /**
     * V9 Action[56] (`deck_synergy_hit_density`): exact unordered remaining-deck hit ratio for dig/tutor/CoCo/Storm/Light-Paws spells.
     * Strictly uses `computeUnorderedRemainingDeck` (NEVER reads `ZoneType.Library` order!).
     */
    public static double computeDeckSynergyHitDensity(Player p, SpellAbility sa) {
        if (p == null || sa == null || sa.getHostCard() == null || p.getGame() == null) return 0.0;
        Card host = sa.getHostCard();
        String name = host.getName() != null ? host.getName().toLowerCase(Locale.ROOT) : "";
        String oracle = host.getOracleText() != null ? host.getOracleText().toLowerCase(Locale.ROOT) : "";
        boolean isCoCo = name.contains("collected company") || (oracle.contains("look at the top six") && oracle.contains("creature") && oracle.contains("mana value 3"));
        boolean isStormFest = name.contains("storm the festival") || (oracle.contains("look at the top five") && oracle.contains("permanent") && oracle.contains("mana value 5"));
        boolean isKnightEos = name.contains("knight-errant of eos") || (oracle.contains("look at the top six") && oracle.contains("creature cards with mana value"));
        boolean isLightPaws = name.contains("light-paws") || (oracle.contains("search your library for an aura"));
        boolean isCreatureDig = isCoCo || isKnightEos || name.contains("eldritch evolution") || name.contains("grisly salvage") || name.contains("kayla's reconstruction");
        boolean isDigOrTutor = isStormFest || isLightPaws || isCreatureDig
            || oracle.contains("look at the top") || oracle.contains("search your library");
        if (!isDigOrTutor) return 0.0;

        Map<PaperCard, Integer> rem = computeUnorderedRemainingDeck(p, p.getGame());
        if (rem.isEmpty()) return 0.0;
        int total = 0, hits = 0;
        for (Map.Entry<PaperCard, Integer> e : rem.entrySet()) {
            int cnt = e.getValue();
            if (cnt <= 0) continue;
            DeckCardProfile prof = profileForPaperCard(e.getKey());
            if (prof == null) continue;
            total += cnt;
            if (isCoCo) {
                if (prof.isCreature && prof.cmc <= 3) hits += cnt;
            } else if (isStormFest) {
                if (prof.isPermanent && !prof.isLand && prof.cmc <= 5) hits += cnt;
            } else if (isLightPaws) {
                if (prof.isAura) hits += cnt;
            } else if (isCreatureDig) {
                if (prof.isCreature) hits += cnt;
            } else {
                if (!prof.isLand) hits += cnt;
            }
        }
        return total > 0 ? Math.min(1.0, (double) hits / total) : 0.0;
    }

    /** V9 Entity[81] (`ent_is_sac_or_death_value`): true if token, has death/leaves trigger, or controller has free sac outlet. */
    public static boolean isSacOrDeathValueCard(Card c, Player owner) {
        if (c == null) return false;
        if (c.isToken()) return true;
        String name = c.getName() != null ? c.getName().toLowerCase(Locale.ROOT) : "";
        if (name.contains("cauldron familiar") || name.contains("unlucky witness") || name.contains("stitcher's supplier")
            || name.contains("mosswood dreadknight") || name.contains("voldaren epicure")) {
            return true;
        }
        for (Trigger tr : c.getTriggers()) {
            String mode = tr.getMode() != null ? tr.getMode().name() : "";
            String dest = tr.getParam("Destination");
            String orig = tr.getParam("Origin");
            if (("ChangesZone".equals(mode) || "ChangesZoneAll".equals(mode))
                && "Battlefield".equals(orig) && ("Graveyard".equals(dest) || dest == null)) {
                return true;
            }
            if ("Sacrificed".equals(mode)) return true;
        }
        if (owner != null && c.isCreature() && c.isInZone(ZoneType.Battlefield)) {
            for (Card bf : owner.getCardsIn(ZoneType.Battlefield)) {
                if (bf == null || bf.isTapped()) continue;
                String bn = bf.getName() != null ? bf.getName().toLowerCase(Locale.ROOT) : "";
                if (bn.contains("witch's oven") || bn.contains("woe strider") || bn.contains("ashnod's altar")
                    || bn.contains("phyrexian altar") || bn.contains("viscera seer") || bn.contains("deadly dispute")) {
                    return true;
                }
            }
        }
        return false;
    }

    /** V9 Global[48]: does `p`'s own graveyard contain a high-value recursion/reanimate payoff? */
    public static boolean hasGraveyardReanimatePayoff(Player p) {
        if (p == null) return false;
        for (Card gc : p.getCardsIn(ZoneType.Graveyard)) {
            if (gc == null || gc.isLand()) continue;
            String n = gc.getName() != null ? gc.getName().toLowerCase(Locale.ROOT) : "";
            if (n.contains("arclight phoenix") || n.contains("parhelion ii") || n.contains("esika's chariot")
                || n.contains("cauldron familiar") || n.contains("skysovereign") || n.contains("kroxa")) {
                return true;
            }
            if ((gc.isCreature() || (gc.getType() != null && gc.getType().hasSubtype("Vehicle"))) && gc.getCMC() >= 5) {
                return true;
            }
            String o = gc.getOracleText();
            if (o != null) {
                String low = o.toLowerCase(Locale.ROOT);
                if (low.contains("from your graveyard to the battlefield") || low.contains("escape—") || low.contains("unearth ")) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * V9 Action[57] (`preserves_hold_up_mana`):
     * +1.0 if casting `sa` on own turn still leaves enough untapped mana to cast the cheapest instant/counter in own hand;
     * -1.0 if casting `sa` taps below that hold-up threshold while holding an instant response;
     *  0.0 if on opponent's turn, not a mana-spending play, or holding no instant/flash response.
     */
    public static double computePreservesHoldUpMana(Player p, SpellAbility sa) {
        if (p == null || sa == null || p.getGame() == null) return 0.0;
        if (!p.getGame().getPhaseHandler().isPlayerTurn(p)) return 0.0;
        if (sa.isLandAbility()) return 0.0;
        Card host = sa.getHostCard();
        int minHoldCmc = 99;
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            if (hc == null || hc == host || hc.isLand()) continue;
            if (isInstantCounterspell(hc) || isCardInstantRemoval(hc) || isCardCombatTrickOrFlash(hc)) {
                int cmc = Math.max(0, hc.getCMC());
                if (cmc < minHoldCmc) minHoldCmc = cmc;
            }
        }
        if (minHoldCmc >= 99) return 0.0;
        int avail = trueAvailableMana(p);
        int spend = 0;
        if (sa.getPayCosts() != null && sa.getPayCosts().hasManaCost() && sa.getPayCosts().getTotalMana() != null) {
            spend = Math.max(0, sa.getPayCosts().getTotalMana().getCMC());
        } else if (sa.isSpell() && host != null) {
            spend = Math.max(0, host.getCMC());
        }
        if (spend <= 0) return 0.0;
        int remaining = avail - spend;
        return remaining >= minHoldCmc ? 1.0 : -1.0;
    }

    public static Observation encodeObservationForNet(AlphaZeroNet net, Player p, double surfaceCode, V5ArContext arCtx) {
        if (net != null && net.isV9()) {
            return encodeObservationV9(p, surfaceCode, arCtx);
        }
        if (net != null && net.isV5()) {
            int oppDim = net.oppDim() >= V8_OPP_DIM ? V8_OPP_DIM : V5_OPP_DIM;
            return encodeObservationV5(p, surfaceCode, arCtx, oppDim);
        }
        return encodeObservation(p, surfaceCode);
    }

    /** Full V5 strictly player-visible observation: 44 global + 3x20 opps + 4 alive + Top-64x80 entities. */
    public static Observation encodeObservationV5(Player p, double surfaceCode, V5ArContext arCtx) {
        return encodeObservationV5(p, surfaceCode, arCtx, V5_OPP_DIM);
    }

    /** Full V8 strictly player-visible observation: 44 global + 3x26 opps (+6 public history clues) + 4 alive + Top-64x80 entities. */
    public static Observation encodeObservationV8(Player p, double surfaceCode, V5ArContext arCtx) {
        return encodeObservationV5(p, surfaceCode, arCtx, V8_OPP_DIM);
    }

    /** Full V9 strictly player-visible observation: 52 global + 3x30 opps + 56d [SELF_DECK] + Top-64x82 entities (incl. revealed opp hand). */
    public static Observation encodeObservationV9(Player p, double surfaceCode, V5ArContext arCtx) {
        return encodeObservationV5Impl(p, surfaceCode, arCtx, V9_GLOBAL_DIM, V9_OPP_DIM, V9_ENTITY_DIM, true);
    }

    /** Full V5/V8 strictly player-visible observation with configurable opponent slot dim (20 or 26). Zero hidden-info reads. */
    public static Observation encodeObservationV5(Player p, double surfaceCode, V5ArContext arCtx, int oppDim) {
        if (oppDim >= V9_OPP_DIM) {
            return encodeObservationV9(p, surfaceCode, arCtx);
        }
        int effOppDim = oppDim >= V8_OPP_DIM ? V8_OPP_DIM : V5_OPP_DIM;
        return encodeObservationV5Impl(p, surfaceCode, arCtx, V5_GLOBAL_DIM, effOppDim, V5_ENTITY_DIM, false);
    }

    private static Observation encodeObservationV5Impl(
        Player p, double surfaceCode, V5ArContext arCtx, int gDim, int effOppDim, int entDim, boolean includeSelfDeck
    ) {
        V5ArContext ctx = arCtx != null ? arCtx : V5ArContext.EMPTY;
        Game g = p.getGame();
        if (effOppDim >= V8_OPP_DIM) {
            observePublicGameState(g);
        }
        Observation base = encodeObservation(p, surfaceCode, false);

        double[] gOut = new double[gDim];
        System.arraycopy(base.globalState, 0, gOut, 0, Math.min(GLOBAL_DIM, base.globalState.length));

        // 28..31: Dungeon & Initiative public state
        int completedDungeons = p.getCompletedDungeons() != null ? p.getCompletedDungeons().size() : 0;
        boolean inLastRoom = false;
        boolean approachCastBefore = false;
        for (Card cmd : p.getCardsIn(ZoneType.Command)) {
            if (cmd.getType() != null && cmd.getType().isDungeon() && cmd.isInLastRoom()) {
                inLastRoom = true;
            }
            if ("ApproachingSuns".equals(cmd.getName())) {
                approachCastBefore = true;
            }
        }
        gOut[28] = Math.min(completedDungeons, 4) / 4.0;
        gOut[29] = inLastRoom ? 1.0 : 0.0;
        gOut[30] = Math.min(p.getVenturedThisTurn(), 4) / 4.0;
        gOut[31] = p.hasInitiative() ? 1.0 : 0.0;

        // 32..35: Monarch / Poison / Storm / Approach
        gOut[32] = p.isMonarch() ? 1.0 : 0.0;
        gOut[33] = Math.min(p.getPoisonCounters(), 10) / 10.0;
        int turnSpells = 0;
        int ownInstSorcCastThisTurn = 0;
        if (g.getStack() != null && g.getStack().getSpellsCastThisTurn() != null) {
            turnSpells = g.getStack().getSpellsCastThisTurn().size();
            for (SpellAbility castSa : g.getStack().getSpellsCastThisTurn()) {
                if (castSa != null && castSa.getActivatingPlayer() == p
                    && castSa.getHostCard() != null && castSa.getHostCard().isInstantOrSorcery()) {
                    ownInstSorcCastThisTurn++;
                }
            }
        }
        gOut[34] = Math.min(turnSpells, 10) / 10.0;
        gOut[35] = approachCastBefore ? 1.0 : 0.0;

        // 36..39: True mana / Floating mana / Free counter / Unlocked Room doors
        int trueAvail = trueAvailableMana(p);
        int floating = p.getManaPool().totalMana();
        int unlockedRooms = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c.isRoom() && c.getUnlockedRooms() != null) {
                unlockedRooms += c.getUnlockedRooms().size();
            }
        }
        gOut[36] = Math.min(trueAvail, 20) / 10.0;
        gOut[37] = Math.min(floating, 12) / 6.0;
        gOut[38] = hasFreeCounterReady(p) ? 1.0 : 0.0;
        gOut[39] = Math.min(unlockedRooms, 6) / 6.0;

        // 40..43: Known top-of-library count & Autoregressive pointer context
        gOut[40] = Math.min(ctx.knownTopCards.size(), 4) / 4.0;
        gOut[41] = Math.min(ctx.arStep, 8) / 8.0;
        gOut[42] = Math.min(ctx.remainingSlots, 6) / 6.0;
        gOut[43] = Math.min(ctx.budgetRemaining, 10.0) / 10.0;

        List<Player> reg = g.getRegisteredPlayers();
        int mySeat = reg.indexOf(p);
        int nPlayers = reg.size();
        int turn = g.getPhaseHandler().getTurn();

        // 44..51: V9 global self-context extensions (100% player-visible!)
        if (gDim >= V9_GLOBAL_DIM) {
            gOut[44] = (g.getStartingPlayer() == p) ? 1.0 : 0.0;
            int myMull = p.getStats() != null ? Math.max(0, p.getStats().getMulliganCount()) : 0;
            gOut[45] = Math.min(myMull, 4) / 4.0;
            gOut[46] = Math.min(ownInstSorcCastThisTurn, 4) / 4.0;
            int gyTotal = 0, gyCreatVeh = 0;
            for (Card gc : p.getCardsIn(ZoneType.Graveyard)) {
                gyTotal++;
                if (gc.isCreature() || (gc.getType() != null && gc.getType().hasSubtype("Vehicle"))) {
                    gyCreatVeh++;
                }
            }
            gOut[47] = gyTotal > 0 ? ((double) gyCreatVeh / gyTotal) : 0.0;
            gOut[48] = hasGraveyardReanimatePayoff(p) ? 1.0 : 0.0;
            int myTurns = (mySeat >= 0 && mySeat < 4 && pubTurnsTaken[mySeat] > 0)
                ? pubTurnsTaken[mySeat]
                : Math.max(1, (turn + Math.max(1, nPlayers) - 1) / Math.max(1, nPlayers));
            int myLands = p.getLandsInPlay().size();
            gOut[49] = (myTurns >= 2 && myLands < myTurns && p.getLandsPlayedThisTurn() == 0) ? 1.0 : 0.0;

            int oppUntappedPower = 0;
            for (Player opp : p.getOpponents()) {
                if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
                for (Card oc : opp.getCreaturesInPlay()) {
                    if (!oc.isTapped()) oppUntappedPower += Math.max(0, oc.getNetPower());
                }
            }
            int ownLife = Math.max(1, p.getLife());
            gOut[50] = Math.max(-1.0, Math.min(1.0, (p.getLife() - oppUntappedPower) / (double) ownLife));
            gOut[51] = Math.max(0.0, Math.min(1.0, (nPlayers - 2) / 2.0));
        }

        // 3x20 (V5), 3x26 (V8), or 3x30 (V9) Opponents (all strictly public!)
        double[][] oppsOut = new double[OPP_SLOTS][effOppDim];
        Player[] orderedOpps = new Player[OPP_SLOTS];
        int[] orderedOppSeats = new int[OPP_SLOTS];
        Arrays.fill(orderedOppSeats, -1);
        if (mySeat >= 0 && nPlayers >= 2 && nPlayers <= 4) {
            int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
            for (int slot = 0; slot < oppCount; slot++) {
                int absIdx = (mySeat + slot + 1) % nPlayers;
                orderedOpps[slot] = reg.get(absIdx);
                orderedOppSeats[slot] = absIdx;
            }
        } else {
            int slot = 0;
            for (Player opp : p.getOpponents()) {
                if (slot < OPP_SLOTS) {
                    orderedOpps[slot] = opp;
                    orderedOppSeats[slot] = reg.indexOf(opp);
                    slot++;
                }
            }
        }
        for (int slot = 0; slot < OPP_SLOTS; slot++) {
            System.arraycopy(base.opponents[slot], 0, oppsOut[slot], 0, OPP_DIM);
            Player opp = orderedOpps[slot];
            if (opp != null && !opp.hasLost() && opp.isInGame()) {
                oppsOut[slot][16] = opp.hasInitiative() ? 1.0 : 0.0;
                oppsOut[slot][17] = opp.isMonarch() ? 1.0 : 0.0;
                oppsOut[slot][18] = Math.min(opp.getPoisonCounters(), 10) / 10.0;
                int oppD = opp.getCompletedDungeons() != null ? opp.getCompletedDungeons().size() : 0;
                oppsOut[slot][19] = Math.min(oppD, 4) / 4.0;
                if (effOppDim >= V8_OPP_DIM) {
                    int oppAbs = orderedOppSeats[slot];
                    int cmdMask = commanderColorMask(opp);
                    int openBlue = 0;
                    int openBW = 0;
                    for (Card bc : opp.getCardsIn(ZoneType.Battlefield)) {
                        if (bc.isTapped()) continue;
                        if (bc.isCreature() && bc.isSick() && !bc.hasKeyword(Keyword.HASTE)) continue;
                        if (!bc.isLand() && bc.getManaAbilities().isEmpty()) continue;
                        int cm = cardProducedColorMask(bc, cmdMask);
                        if ((cm & (1 << 1)) != 0) openBlue++;
                        if ((cm & ((1 << 0) | (1 << 2))) != 0) openBW++;
                    }
                    int gyTotal = 0;
                    int gyInstSorc = 0;
                    for (Card gc : opp.getCardsIn(ZoneType.Graveyard)) {
                        gyTotal++;
                        if (gc.isInstantOrSorcery()) gyInstSorc++;
                    }
                    oppsOut[slot][20] = (oppAbs >= 0 && oppAbs < 4) ? Math.min(pubConsecOpenManaPasses[oppAbs], 4) / 4.0 : 0.0;
                    oppsOut[slot][21] = Math.min(openBlue, 6) / 6.0;
                    oppsOut[slot][22] = Math.min(openBW, 6) / 6.0;
                    oppsOut[slot][23] = (oppAbs >= 0 && oppAbs < 4) ? Math.min(pubPrevTurnSpells[oppAbs], 6) / 6.0 : 0.0;
                    oppsOut[slot][24] = gyTotal > 0 ? ((double) gyInstSorc / gyTotal) : 0.0;
                    oppsOut[slot][25] = (oppAbs >= 0 && oppAbs < 4 && mySeat >= 0 && mySeat < 4
                        && pubTargetedTurn[oppAbs][mySeat] >= 0
                        && (turn - pubTargetedTurn[oppAbs][mySeat]) <= 2) ? 1.0 : 0.0;

                    if (effOppDim >= V9_OPP_DIM) {
                        int oppTurns = (oppAbs >= 0 && oppAbs < 4 && pubTurnsTaken[oppAbs] > 0)
                            ? pubTurnsTaken[oppAbs]
                            : Math.max(0, turn / Math.max(1, nPlayers));
                        int oppLands = opp.getLandsInPlay().size();
                        oppsOut[slot][26] = (oppTurns >= 2 && oppLands < oppTurns) ? 1.0 : 0.0;
                        oppsOut[slot][27] = Math.min(Math.max(0, opp.getNumDrawnThisTurn()), 4) / 4.0;
                        oppsOut[slot][28] = (oppAbs >= 0 && oppAbs < 4 && pubCastOnOtherTurn[oppAbs] >= 0
                            && (turn - pubCastOnOtherTurn[oppAbs]) <= 2) ? 1.0 : 0.0;
                        int oppMull = opp.getStats() != null ? Math.max(0, opp.getStats().getMulliganCount()) : 0;
                        oppsOut[slot][29] = Math.min(oppMull, 4) / 4.0;
                    }
                }
            }
        }

        EntityPool pool5 = extractVisibleEntitiesV5(p, g, ctx, entDim);
        Observation obs = new Observation(gOut, oppsOut, base.seatAlive, pool5.vectors, pool5.cardIds, base.maxOppPower, base.maxOppLife);
        if (includeSelfDeck) {
            obs.selfDeck = encodeOwnDeckProfile(p, g);
        }
        return obs;
    }

    private static EntityPool extractVisibleEntitiesV5(Player self, Game g, V5ArContext ctx, int entDim) {
        Combat combat = g.getPhaseHandler().getCombat();
        Map<Integer, ScoredCard> bestByCardId = new LinkedHashMap<>();
        PlayerView viewerView = self.getView();
        boolean includeRevealedOppHand = entDim >= V9_ENTITY_DIM;

        // 1. Public Stack spells/abilities
        for (SpellAbilityStackInstance si : g.getStack()) {
            Card sc = si.getSourceCard();
            if (sc != null) {
                addCandidate(bestByCardId, sc, ZONE_STACK, 980 + sc.getCMC() * 5);
            }
        }

        // 2. All alive players' public zones (Battlefield, Command, Graveyard) + V9 legally revealed opp hand cards
        for (Player pl : g.getPlayers()) {
            if (pl == null || pl.hasLost() || !pl.isInGame()) continue;
            for (Card cmd : pl.getCommanders()) {
                Card liveCmd = resolveLivePublicCommander(pl, g, cmd);
                if (liveCmd == null) continue;
                if (liveCmd.isInZone(ZoneType.Battlefield)) {
                    addCandidate(bestByCardId, liveCmd, ZONE_BATTLEFIELD, 1020 + Math.max(0, liveCmd.getNetPower()) * 5);
                } else if (liveCmd.isInZone(ZoneType.Command)) {
                    addCandidate(bestByCardId, liveCmd, ZONE_COMMAND, 900 + liveCmd.getCMC() * 3);
                }
            }
            for (Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                boolean isBasicLand = c.isLand() && c.isBasicLand() && !c.isCreature();
                if (isBasicLand) continue;
                boolean inCombat = combat != null && (combat.isAttacking(c) || combat.isBlocking(c));
                int prio = inCombat ? 840 : (c.isLand() ? 220 : 520);
                if (c.isCommander()) prio += 400;
                if (c.isPlaneswalker() || c.isBattle() || c.isRoom()) prio += 110;
                prio += Math.min(12, c.getCMC()) * 10;
                if (c.isCreature()) {
                    prio += Math.max(0, c.getNetPower()) * 8 + Math.max(0, c.getNetToughness()) * 3;
                }
                if (hasEvasion(c)) prio += 20;
                if (hasCombatKeyword(c)) prio += 20;
                if (!c.getStaticAbilities().isEmpty() || !c.getTriggers().isEmpty()) prio += 30;
                if (ctx.selectedCardIds.contains(c.getId())) prio += 300;
                addCandidate(bestByCardId, c, ZONE_BATTLEFIELD, prio);
            }
            for (Card gc : pl.getCardsIn(ZoneType.Graveyard)) {
                if (gc.isLand()) continue;
                int prio = (pl == self ? 190 : 140) + Math.min(10, gc.getCMC()) * 6
                    + (gc.isCreature() ? Math.max(0, gc.getNetPower()) * 4 : 0);
                if (ctx.selectedCardIds.contains(gc.getId())) prio += 300;
                addCandidate(bestByCardId, gc, ZONE_GRAVEYARD, prio);
            }
            // V9: Legally revealed opponent hand cards ONLY (strictly gated by Forge's canBeShownTo(viewerView)!)
            if (includeRevealedOppHand && pl != self && viewerView != null) {
                for (Card ohc : pl.getCardsIn(ZoneType.Hand)) {
                    if (ohc == null || ohc.getView() == null || !ohc.getView().canBeShownTo(viewerView)) continue;
                    int prio = 460 + Math.min(10, ohc.getCMC()) * 8 + (ohc.isLand() ? -120 : 20);
                    addCandidate(bestByCardId, ohc, ZONE_OPP_REVEALED_HAND, prio);
                }
            }
        }

        // 3. OWN hand cards ONLY (incl. non-basic MDFC/Channel lands; zero unrevealed opponent hand leakage!)
        for (Card hc : self.getCardsIn(ZoneType.Hand)) {
            if (hc.isBasicLand()) continue;
            int prio = (hc.isLand() ? 260 : 380) + Math.min(10, hc.getCMC()) * 8
                + (hc.isCreature() ? Math.max(0, hc.getNetPower()) * 3 : 12);
            if (ctx.selectedCardIds.contains(hc.getId())) prio += 300;
            addCandidate(bestByCardId, hc, ZONE_OWN_HAND, prio);
        }

        // 4. OWN explicitly known top-of-library cards ONLY (from Scry/Surveil/Brainstorm — zero hidden-order leakage!)
        for (Card kt : ctx.knownTopCards) {
            if (kt != null) {
                addCandidate(bestByCardId, kt, ZONE_KNOWN_TOP, 440 + Math.min(10, kt.getCMC()) * 6);
            }
        }

        List<ScoredCard> ranked = new ArrayList<>(bestByCardId.values());
        ranked.sort((a, b) -> {
            int cmp = Integer.compare(b.priority, a.priority);
            return cmp != 0 ? cmp : Integer.compare(a.card.getId(), b.card.getId());
        });
        int count = Math.min(V5_MAX_ENTITIES, ranked.size());
        double[][] vectors = new double[count][entDim];
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) {
            ScoredCard sc = ranked.get(i);
            boolean sel = ctx.selectedCardIds.contains(sc.card.getId());
            vectors[i] = encodeCardEntityV5(self, sc.card, sc.zoneCode, combat, sel, entDim);
            ids[i] = sc.card.getId();
        }
        return new EntityPool(vectors, ids);
    }

    /** Encode any visible Card into the 80-dim V5 entity vector (24 core + 24 AST + 32 Hybrid Text). */
    public static double[] encodeCardEntityV5(Player perspective, Card c, int zoneCode, Combat combat, boolean selectedInAr) {
        return encodeCardEntityV5(perspective, c, zoneCode, combat, selectedInAr, V5_ENTITY_DIM);
    }

    /** Encode any visible Card into the 80-dim (V5/V8) or 82-dim (V9) entity vector. */
    public static double[] encodeCardEntityV5(Player perspective, Card c, int zoneCode, Combat combat, boolean selectedInAr, int entDim) {
        int dim = entDim >= V9_ENTITY_DIM ? V9_ENTITY_DIM : V5_ENTITY_DIM;
        double[] e = new double[dim];
        if (c == null) return e;

        // 0..19: exact same core layout as V4
        Player cardOwner = c.getController() != null ? c.getController() : c.getOwner();
        int ownerSeat = relSeat(perspective, cardOwner);
        if (ownerSeat >= 0 && ownerSeat < 4) e[ownerSeat] = 1.0;
        if (zoneCode == ZONE_BATTLEFIELD) e[4] = 1.0;
        else if (zoneCode == ZONE_OWN_HAND) e[5] = 1.0;
        else if (zoneCode == ZONE_STACK) e[6] = 1.0;
        else e[7] = 1.0;

        e[8] = c.isCommander() ? 1.0 : 0.0;
        e[9] = Math.min(10, Math.max(0, c.getCMC())) / 5.0;
        if (c.isCreature()) {
            e[10] = clamp(c.getNetPower(), 0, 16) / 8.0;
            e[11] = clamp(c.getNetToughness(), 0, 16) / 8.0;
            e[12] = 1.0;
        }
        e[13] = (!c.isCreature() && !c.isLand() && (c.isArtifact() || c.isEnchantment() || c.isPlaneswalker() || c.isBattle())) ? 1.0 : 0.0;
        e[14] = (zoneCode == ZONE_BATTLEFIELD && (c.isTapped() || (c.isCreature() && c.isSick()))) ? 1.0 : 0.0;
        e[15] = hasEvasion(c) ? 1.0 : 0.0;
        e[16] = hasCombatKeyword(c) ? 1.0 : 0.0;
        boolean hasManaOrAct = !c.getManaAbilities().isEmpty();
        if (!hasManaOrAct) {
            for (SpellAbility sa : c.getSpellAbilities()) {
                if (sa.isAbility() && !sa.isTrigger()) {
                    hasManaOrAct = true;
                    break;
                }
            }
        }
        e[17] = hasManaOrAct ? 1.0 : 0.0;
        e[18] = (combat != null && (combat.isAttacking(c) || combat.isBlocking(c))) ? 1.0 : 0.0;
        e[19] = zoneCode == ZONE_GRAVEYARD ? 1.0 : (zoneCode == ZONE_LIBRARY_TUTOR ? 0.5 : 0.0);

        // 20..23: V5 core extensions (Battle/Room, defense/unlocked, AR selected, known top-of-library)
        boolean isBattle = c.isBattle();
        boolean isRoom = c.isRoom();
        e[20] = (isBattle || isRoom) ? 1.0 : 0.0;
        if (isBattle) {
            e[21] = Math.min(10, Math.max(0, c.getCurrentDefense())) / 10.0;
        } else if (isRoom) {
            int unl = c.getUnlockedRooms() != null ? c.getUnlockedRooms().size() : 0;
            e[21] = Math.min(2, unl) / 2.0;
        }
        e[22] = selectedInAr ? 1.0 : 0.0;
        e[23] = zoneCode == ZONE_KNOWN_TOP ? 1.0 : 0.0;

        // 24..47: 24-dim Forge live rule-AST (16 original at 24..39 + 8 new V5 channels at 40..47)
        double[] legacyAst = new double[ENTITY_DIM];
        fillCardAstFeatures(c, legacyAst);
        System.arraycopy(legacyAst, 20, e, 24, 16);
        fillCardAstExtensionsV5(c, e);

        // 48..79: 32-dim Hybrid Oracle-text semantic embedding (Dense int8 + Ridge-aligned SVD-32 fallback)
        String typeLine = c.getType() != null ? c.getType().toString() : "";
        double[] textEmb = OracleTextEncoder.encodeV5(c.getName(), typeLine, c.getOracleText());
        System.arraycopy(textEmb, 0, e, 48, V5_TEXT_EMB_DIM);

        // 80..81: V9 revealed opponent hand & sac/death-value flags
        if (dim >= V9_ENTITY_DIM) {
            e[80] = zoneCode == ZONE_OPP_REVEALED_HAND ? 1.0 : 0.0;
            e[81] = isSacOrDeathValueCard(c, cardOwner) ? 1.0 : 0.0;
        }
        return e;
    }

    /** Encode a modal Charm/Spree sub-ability into the 80-dim (V5) or 82-dim (V9) entity space. */
    public static double[] encodeModeEntityV5(Player perspective, SpellAbility parentSa, SpellAbility modeSa, boolean selectedInAr) {
        return encodeModeEntityV5(perspective, parentSa, modeSa, selectedInAr, V5_ENTITY_DIM);
    }

    public static double[] encodeModeEntityV5(Player perspective, SpellAbility parentSa, SpellAbility modeSa, boolean selectedInAr, int entDim) {
        int dim = entDim >= V9_ENTITY_DIM ? V9_ENTITY_DIM : V5_ENTITY_DIM;
        double[] e = new double[dim];
        e[0] = 1.0;
        e[6] = 1.0;
        e[22] = selectedInAr ? 1.0 : 0.0;
        Card host = parentSa != null ? parentSa.getHostCard() : (modeSa != null ? modeSa.getHostCard() : null);
        if (host != null) {
            e[9] = Math.min(10, Math.max(0, host.getCMC())) / 5.0;
        }
        if (modeSa != null) {
            double[] tmp = new double[ENTITY_DIM];
            classifySpellAbilityChain(modeSa, tmp);
            System.arraycopy(tmp, 20, e, 24, 16);
            String desc = modeSa.getParamOrDefault("SpellDescription", modeSa.getDescription());
            double[] textEmb = OracleTextEncoder.encodeV5(host != null ? host.getName() : "", "Modal Mode", desc);
            System.arraycopy(textEmb, 0, e, 48, V5_TEXT_EMB_DIM);
        }
        return e;
    }

    /** Populate V5 AST channels 40..47 strictly from read-only Forge StaticAbilities/SpellAbilities/Oracle. */
    private static void fillCardAstExtensionsV5(Card c, double[] e) {
        for (StaticAbility st : c.getStaticAbilities()) {
            Set<StaticAbilityMode> modes = st.getMode();
            if (modes == null) continue;
            for (StaticAbilityMode m : modes) {
                String mn = m.name();
                if ("ReduceCost".equals(mn) || "AlternativeCost".equals(mn)) {
                    e[40] = 1.0;
                }
                if (mn.startsWith("Cant") || "RaiseCost".equals(mn) || "DisableTriggers".equals(mn)) {
                    e[41] = 1.0;
                }
            }
        }
        for (SpellAbility sa : c.getSpellAbilities()) {
            for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
                String api = part.getApi() != null ? part.getApi().name() : "";
                if (oneOf(api, "ChangeTargets", "CopySpellAbility")) e[42] = 1.0;
                if ("ChangeZone".equals(api) && "Battlefield".equalsIgnoreCase(part.getParamOrDefault("Origin", ""))
                    && "Exile".equalsIgnoreCase(part.getParamOrDefault("Destination", ""))) {
                    e[43] = 1.0;
                }
                if (oneOf(api, "Venture", "TakeInitiative")) e[44] = 1.0;
                if (oneOf(api, "Scry", "Surveil", "RearrangeTopOfLibrary")) e[45] = 1.0;
                if ("AddTurn".equals(api) && part.hasParam("ExtraTurnDelayedTrigger")) e[46] = 1.0;
                if (oneOf(api, "Untap", "UntapAll")) e[47] = 1.0;
            }
        }
        String oracle = c.getOracleText();
        if (oracle != null) {
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("without paying its mana cost") || low.contains("rather than pay this spell")) e[40] = 1.0;
            if (low.contains("can't cast more than one") || low.contains("if a card would be put into an opponent's graveyard")) e[41] = 1.0;
            if (low.contains("choose new targets") || low.contains("copy target")) e[42] = 1.0;
            if (low.contains("exile") && low.contains("return") && low.contains("battlefield")) e[43] = 1.0;
            if (low.contains("venture into the dungeon") || low.contains("take the initiative")) e[44] = 1.0;
            if (low.contains("miracle") || low.contains("scry") || low.contains("surveil")) e[45] = 1.0;
            if (low.contains("lose the game at the beginning of that turn's end step")) e[46] = 1.0;
            if (low.contains("untap") || low.contains("add an additional") || low.contains("double the")) e[47] = 1.0;
        }
    }

    /** Populate V5 (56d) or V9 (62d) priority action vector (0..43 V4 + 44..55 V5 + 56..61 V9). */
    public static void fillPriorityFeaturesV5(
        Player p, SpellAbility sa, GameObject target, Card sacCard, int xValue,
        boolean isMultiTarget, boolean isMultiMode, Observation obs, double[] f
    ) {
        fillPriorityFeatures(p, sa, target, sacCard, xValue, obs, f);
        if (sa == null || f.length < V5_ACTION_DIM) return;
        Card c = sa.getHostCard();
        int printedCmc = c != null ? Math.max(0, c.getCMC()) : 0;
        int actualMana = printedCmc;
        if (sa.getPayCosts() != null) {
            if (sa.getPayCosts().hasManaCost() && sa.getPayCosts().getTotalMana() != null) {
                actualMana = Math.max(0, sa.getPayCosts().getTotalMana().getCMC());
            } else {
                actualMana = 0;
            }
        }
        // Fix f[5] to reflect ACTUAL payable mana (plus X) instead of printed card CMC!
        if (sa.isSpell()) {
            f[5] = Math.min(actualMana + Math.max(0, xValue), 10) / 5.0;
        }

        boolean isAlt = sa.getAlternativeCost() != null || (sa.isSpell() && actualMana < printedCmc);
        boolean isFree = sa.isSpell() && actualMana == 0 && printedCmc > 0;
        f[44] = isAlt ? 1.0 : 0.0;
        f[45] = isFree ? 1.0 : 0.0;
        f[46] = isCostlyManaAbility(sa) ? 1.0 : 0.0;
        f[47] = isMultiTarget ? 1.0 : 0.0;
        f[48] = isMultiMode ? 1.0 : 0.0;
        f[49] = 0.0; // battle attack on combat surface
        boolean ownOnStack = false;
        if (!p.getGame().getStack().isEmpty()) {
            SpellAbility top = p.getGame().getStack().peekAbility();
            if (top != null && top.getActivatingPlayer() == p) ownOnStack = true;
        }
        f[50] = ownOnStack ? 1.0 : 0.0;
        f[51] = 0.0; // stop/confirm
        f[52] = 0.0; // pointer step

        double exHand = 0.0, discOrGy = 0.0, payLife = 0.0;
        if (sa.getPayCosts() != null) {
            for (CostPart cp : sa.getPayCosts().getCostParts()) {
                if (cp instanceof CostExile ce) {
                    if (ce.getFrom() != null && ce.getFrom().contains(ZoneType.Hand)) exHand = 1.0;
                    else discOrGy = 1.0;
                } else if (cp instanceof CostDiscard) {
                    discOrGy = 1.0;
                } else if (cp instanceof CostPayLife cpl) {
                    int amt = Math.max(1, cpl.getAbilityAmount(sa));
                    payLife = Math.min(10, amt) / 10.0;
                }
            }
        }
        f[53] = exHand;
        f[54] = discOrGy;
        f[55] = payLife;

        // V9 action channels (56..61)
        if (f.length >= V9_ACTION_DIM) {
            f[56] = computeDeckSynergyHitDensity(p, sa);
            f[57] = computePreservesHoldUpMana(p, sa);
            f[58] = 0.0;
            f[59] = 0.0;
            f[60] = 0.0;
            f[61] = 0.0;
        }
    }

    /** Extract 8-dim player-visible snapshot for Cardsformer post-action/next-turn state-delta auxiliary supervision. */
    public static double[] extractDeltaSnapshot(Player p) {
        double[] snap = new double[V5_AUX_DELTA_DIM];
        if (p == null || p.getGame() == null) return snap;
        Game g = p.getGame();
        int startLife = startingLife(p);
        int lCap = lifeCap(startLife);
        int oppSlotsUsed = Math.max(1, Math.min(OPP_SLOTS, Math.max(1, g.getRegisteredPlayers().size() - 1)));
        int ownLife = clamp(p.getLife(), 0, lCap);
        int oppLifeSum = 0;
        int ownPower = 0;
        int oppPower = 0;
        for (Card c : p.getCreaturesInPlay()) ownPower += Math.max(0, c.getNetPower());
        for (Player opp : p.getOpponents()) {
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            oppLifeSum += clamp(opp.getLife(), 0, lCap);
            for (Card c : opp.getCreaturesInPlay()) oppPower += Math.max(0, c.getNetPower());
        }
        snap[0] = ownLife / (double) startLife;
        snap[1] = oppLifeSum / (oppSlotsUsed * (double) startLife);
        snap[2] = Math.min(ownPower, 40) / 20.0;
        snap[3] = Math.min(oppPower, 80) / 30.0;
        snap[4] = Math.min(p.getCardsIn(ZoneType.Hand).size(), 12) / 7.0;
        snap[5] = Math.min(p.getCardsIn(ZoneType.Graveyard).size(), 30) / 15.0;
        snap[6] = Math.min(trueAvailableMana(p), 20) / 10.0;
        snap[7] = Math.min(g.getStack().size(), 5) / 5.0;
        return snap;
    }

    public static double[] computeStateDelta(double[] before, double[] after) {
        double[] delta = new double[V5_AUX_DELTA_DIM];
        if (before == null || after == null) return delta;
        int n = Math.min(V5_AUX_DELTA_DIM, Math.min(before.length, after.length));
        for (int i = 0; i < n; i++) {
            delta[i] = Math.max(-2.0, Math.min(2.0, after[i] - before[i]));
        }
        return delta;
    }

    /** True if `c` is an instant/flash combat trick, protection spell, fog, or flash creature threat. */
    public static boolean isCardCombatTrickOrFlash(Card c) {
        if (c == null || c.isLand()) return false;
        if (!c.isInstant() && !c.hasKeyword(Keyword.FLASH)) return false;
        if (c.isCreature() && c.hasKeyword(Keyword.FLASH)) return true;
        for (SpellAbility sa : c.getSpellAbilities()) {
            int steps = 0;
            for (SpellAbility part = sa; part != null && steps < 8; part = part.getSubAbility(), steps++) {
                String pApi = part.getApi() != null ? part.getApi().name() : "";
                if (oneOf(pApi, "Pump", "PumpAll", "Protection", "PreventDamage", "Regenerate", "Fog", "Phases")) {
                    if ("Pump".equals(pApi) && (part.getParamOrDefault("NumDef", "").startsWith("-")
                        || part.getParamOrDefault("NumAtt", "").startsWith("-"))) {
                        continue;
                    }
                    return true;
                }
            }
        }
        String oracle = c.getOracleText();
        if (oracle != null) {
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("indestructible") || low.contains("hexproof") || low.contains("phase out")
                || low.contains("prevent all combat damage") || low.contains("gets +")) {
                return true;
            }
        }
        return false;
    }

    /** True if `c` is a high-leverage finisher, tutor, extra-turn/combat, or combo wincon card. */
    public static boolean isCardComboOrWincon(Card c) {
        if (c == null || c.isLand()) return false;
        if (isBoardPumpFinisher(c)) return true;
        if (c.getCMC() >= 7) return true;
        for (SpellAbility sa : c.getSpellAbilities()) {
            int steps = 0;
            for (SpellAbility part = sa; part != null && steps < 8; part = part.getSubAbility(), steps++) {
                String pApi = part.getApi() != null ? part.getApi().name() : "";
                if (oneOf(pApi, "AddTurn", "AddPhase", "WinsGame", "CopyPermanent", "TakeExtraTurn")) {
                    return true;
                }
                if ("ChangeZone".equals(pApi) && "Library".equalsIgnoreCase(part.getParamOrDefault("Origin", ""))
                    && !part.getParamOrDefault("ChangeType", "").toLowerCase(Locale.ROOT).contains("land")) {
                    return true;
                }
            }
        }
        String oracle = c.getOracleText();
        if (oracle != null) {
            String low = oracle.toLowerCase(Locale.ROOT);
            if (low.contains("you win the game") || low.contains("extra turn")
                || low.contains("additional combat phase") || low.contains("each opponent loses")) {
                return true;
            }
        }
        return false;
    }

    /** True if `c` is targeted hand disruption (Thoughtseize, Duress, Go Blank, Liliana discard, etc.). */
    public static boolean isCardHandDisruption(Card c) {
        if (c == null || c.isLand()) return false;
        String oracle = c.getOracleText();
        if (oracle == null) return false;
        String low = oracle.toLowerCase(Locale.ROOT);
        return (low.contains("reveals their hand") && (low.contains("discard") || low.contains("exile")))
            || (low.contains("opponent discards"))
            || (low.contains("player discards") && low.contains("target"));
    }

    /** Estimate direct player-burn/reach damage of a non-land card (Play with Fire, Lightning Strike, Sheoldred's Edict, etc.). */
    public static int directBurnDamageOf(Card c) {
        if (c == null || c.isLand()) return 0;
        String oracle = c.getOracleText();
        if (oracle == null) return 0;
        String low = oracle.toLowerCase(Locale.ROOT);
        if (low.contains("any target") || low.contains("target player") || low.contains("target opponent") || low.contains("each opponent")) {
            if (low.contains("deals 5 damage")) return 5;
            if (low.contains("deals 4 damage")) return 4;
            if (low.contains("deals 3 damage")) return 3;
            if (low.contains("deals 2 damage")) return 2;
            if (low.contains("deals 1 damage")) return 1;
            if (low.contains("loses 2 life")) return 2;
            if (low.contains("loses 3 life")) return 3;
        }
        return 0;
    }

    /**
     * V7/V8/V9 TRAINING-ONLY privileged opponent hand belief target:
     * - beliefDim == 3 (V7): `[3 opps x 3]: [has_counter, has_wipe, has_instant_removal]`
     * - beliefDim == 6 (V8): `[3 opps x 6]: [0..2 V7, 3: combat_trick_or_flash, 4: combo_or_wincon, 5: is_flood_or_screw]`
     * - beliefDim == 10 (V9): `[3 opps x 10]: [0..5 V8, 6: hand_disruption, 7: direct_burn_or_reach, 8: castable_instant_now, 9: pw_or_sweeper_next_turn]`
     * MUST ONLY be called from offline trajectory logging in AlphaZeroDriver.recordTrajectoryWithAr;
     * NEVER called from encodeObservation*, fillPriorityFeatures, AlphaZeroMcts, or inference!
     */
    public static double[] encodeOppBeliefTargets(Player p) {
        return encodeOppBeliefTargets(p, V7_BELIEF_DIM);
    }

    public static double[] encodeOppBeliefTargets(Player p, int beliefDim) {
        int bDim = beliefDim >= V9_BELIEF_DIM ? V9_BELIEF_DIM : (beliefDim >= V8_BELIEF_DIM ? V8_BELIEF_DIM : V7_BELIEF_DIM);
        double[] out = new double[OPP_SLOTS * bDim];
        if (p == null || p.getGame() == null) return out;
        List<Player> regs = p.getGame().getRegisteredPlayers();
        int nPlayers = regs != null ? regs.size() : 0;
        if (nPlayers < 2 || nPlayers > 4) return out;
        int selfIdx = regs.indexOf(p);
        if (selfIdx < 0) return out;
        int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
        for (int rel = 1; rel <= oppCount; rel++) {
            Player opp = regs.get((selfIdx + rel) % nPlayers);
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            int base = (rel - 1) * bDim;
            int handSz = 0;
            int landsInHand = 0;
            int minNonlandCmc = 99;
            int oppAvailNow = trueAvailableMana(opp);
            int oppNextTurnMana = opp.getLandsInPlay().size() + 1;
            for (Card c : opp.getCardsIn(ZoneType.Hand)) {
                handSz++;
                if (c.isLand()) {
                    landsInHand++;
                    continue;
                }
                int cmc = Math.max(0, c.getCMC());
                if (cmc < minNonlandCmc) minNonlandCmc = cmc;

                if (out[base] == 0.0 && isInstantCounterspell(c)) {
                    out[base] = 1.0;
                }
                if (out[base + 1] == 0.0 && isCardBoardWipe(c)) {
                    out[base + 1] = 1.0;
                }
                if (out[base + 2] == 0.0 && isCardInstantRemoval(c)) {
                    out[base + 2] = 1.0;
                }
                if (bDim >= V8_BELIEF_DIM) {
                    if (out[base + 3] == 0.0 && isCardCombatTrickOrFlash(c)) {
                        out[base + 3] = 1.0;
                    }
                    if (out[base + 4] == 0.0 && isCardComboOrWincon(c)) {
                        out[base + 4] = 1.0;
                    }
                }
                if (bDim >= V9_BELIEF_DIM) {
                    if (out[base + 6] == 0.0 && isCardHandDisruption(c)) {
                        out[base + 6] = 1.0;
                    }
                    if (out[base + 7] == 0.0 && directBurnDamageOf(c) > 0) {
                        out[base + 7] = 1.0;
                    }
                    if (out[base + 8] == 0.0 && (c.isInstant() || c.hasKeyword(Keyword.FLASH)) && cmc <= oppAvailNow) {
                        out[base + 8] = 1.0;
                    }
                    if (out[base + 9] == 0.0 && (c.isPlaneswalker() || isCardBoardWipe(c)) && cmc <= oppNextTurnMana) {
                        out[base + 9] = 1.0;
                    }
                }
            }
            if (bDim >= V8_BELIEF_DIM && handSz >= 2) {
                int landsInPlay = opp.getLandsInPlay().size();
                boolean flood = (landsInHand == handSz)
                    || (landsInHand * 4 >= handSz * 3 && landsInPlay >= 5);
                boolean screw = (landsInHand == 0 && landsInPlay <= 3 && minNonlandCmc > landsInPlay + 1);
                if (flood || screw) {
                    out[base + 5] = 1.0;
                }
            }
        }
        return out;
    }

    /**
     * V9 TRAINING-ONLY offline supervision target for `OppDeckBeliefHead`: `[3][56]` exact mirror of `[SELF_DECK]`.
     * MUST ONLY be called from offline trajectory logging in AlphaZeroDriver; NEVER called during inference/MCTS!
     */
    public static double[][] encodeOppDeckProfileTargets(Player p) {
        double[][] out = new double[OPP_SLOTS][V9_DECK_BELIEF_DIM];
        if (p == null || p.getGame() == null) return out;
        Game g = p.getGame();
        List<Player> regs = g.getRegisteredPlayers();
        int nPlayers = regs != null ? regs.size() : 0;
        if (nPlayers < 2 || nPlayers > 4) return out;
        int selfIdx = regs.indexOf(p);
        if (selfIdx < 0) return out;
        int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
        for (int rel = 1; rel <= oppCount; rel++) {
            Player opp = regs.get((selfIdx + rel) % nPlayers);
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            out[rel - 1] = encodeOwnDeckProfile(opp, g);
        }
        return out;
    }

    /**
     * V9 TRAINING-ONLY offline supervision target for `OppHandSemHead`: `[3][32]` L2-normalized mean V5 Oracle embedding
     * of each alive opponent's hidden hand cards. NEVER called during inference/MCTS!
     */
    public static double[][] encodeOppHandSemTargets(Player p) {
        double[][] out = new double[OPP_SLOTS][V9_HAND_SEM_DIM];
        if (p == null || p.getGame() == null) return out;
        List<Player> regs = p.getGame().getRegisteredPlayers();
        int nPlayers = regs != null ? regs.size() : 0;
        if (nPlayers < 2 || nPlayers > 4) return out;
        int selfIdx = regs.indexOf(p);
        if (selfIdx < 0) return out;
        int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
        for (int rel = 1; rel <= oppCount; rel++) {
            Player opp = regs.get((selfIdx + rel) % nPlayers);
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            double[] sum = new double[V9_HAND_SEM_DIM];
            int cnt = 0;
            for (Card c : opp.getCardsIn(ZoneType.Hand)) {
                if (c == null || c.isLand()) continue;
                String tl = c.getType() != null ? c.getType().toString() : "";
                double[] emb = OracleTextEncoder.encodeV5(c.getName(), tl, c.getOracleText());
                for (int k = 0; k < V9_HAND_SEM_DIM; k++) sum[k] += emb[k];
                cnt++;
            }
            if (cnt > 0) {
                double normSq = 0.0;
                for (int k = 0; k < V9_HAND_SEM_DIM; k++) normSq += sum[k] * sum[k];
                if (normSq > 1e-12) {
                    double inv = 1.0 / Math.sqrt(normSq);
                    for (int k = 0; k < V9_HAND_SEM_DIM; k++) out[rel - 1][k] = sum[k] * inv;
                }
            }
        }
        return out;
    }

    /**
     * V9 TRAINING-ONLY Entity-Level Suphx Privileged Oracle Critic features: `[3][52]`:
     *   0..15: true hidden-hand tactical/castability stats (16d)
     *  16..47: pooled L2-normalized dense Oracle embedding of opponent's true hand (32d)
     *  48..51: top-3 library land ratio & avg CMC for opp and self (4d)
     * STRICTLY offline trajectory logging ONLY; NEVER exported to ONNX or called during inference/MCTS!
     */
    public static double[][] encodeOppOraclePrivTargets(Player p) {
        double[][] out = new double[OPP_SLOTS][V9_ORACLE_PRIV_DIM];
        if (p == null || p.getGame() == null) return out;
        List<Player> regs = p.getGame().getRegisteredPlayers();
        int nPlayers = regs != null ? regs.size() : 0;
        if (nPlayers < 2 || nPlayers > 4) return out;
        int selfIdx = regs.indexOf(p);
        if (selfIdx < 0) return out;
        double[] selfTop3 = top3LibraryStats(p);
        int oppCount = Math.min(OPP_SLOTS, nPlayers - 1);
        for (int rel = 1; rel <= oppCount; rel++) {
            Player opp = regs.get((selfIdx + rel) % nPlayers);
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            double[] row = out[rel - 1];
            int oppAvail = trueAvailableMana(opp);
            int[] openMana = publicOpenManaByColor(opp);
            int handSz = 0, lands = 0, nonlands = 0;
            int castableNow = 0, castableInstNow = 0, colorCastable = 0;
            int creatures = 0, removal = 0, wipes = 0, counters = 0, discards = 0, pws = 0, drawTutor = 0;
            int burnDmg = 0, maxCmc = 0;
            double cmcSum = 0.0;
            double[] semSum = new double[V9_HAND_SEM_DIM];

            for (Card c : opp.getCardsIn(ZoneType.Hand)) {
                if (c == null) continue;
                handSz++;
                if (c.isLand()) {
                    lands++;
                    continue;
                }
                nonlands++;
                int cmc = Math.max(0, c.getCMC());
                cmcSum += cmc;
                if (cmc > maxCmc) maxCmc = cmc;
                boolean colorOk = true;
                ManaCost mc = c.getManaCost();
                if (mc != null && !mc.isNoCost()) {
                    for (int ci = 0; ci < 5; ci++) {
                        if (openMana[ci] < mc.getShardCount(WUBRG_SHARDS[ci])) {
                            colorOk = false;
                            break;
                        }
                    }
                }
                if (colorOk) colorCastable++;
                if (cmc <= oppAvail && colorOk) {
                    castableNow++;
                    if (c.isInstant() || c.hasKeyword(Keyword.FLASH)) castableInstNow++;
                }
                if (c.isCreature()) creatures++;
                if (isCardInstantRemoval(c)) removal++;
                if (isCardBoardWipe(c)) wipes++;
                if (isInstantCounterspell(c)) counters++;
                if (isCardHandDisruption(c)) discards++;
                if (c.isPlaneswalker()) pws++;
                burnDmg += directBurnDamageOf(c);
                String o = c.getOracleText() != null ? c.getOracleText().toLowerCase(Locale.ROOT) : "";
                if (o.contains("draw ") || o.contains("search your library") || o.contains("look at the top")) drawTutor++;

                String tl = c.getType() != null ? c.getType().toString() : "";
                double[] emb = OracleTextEncoder.encodeV5(c.getName(), tl, c.getOracleText());
                for (int k = 0; k < V9_HAND_SEM_DIM; k++) semSum[k] += emb[k];
            }

            row[0] = Math.min(handSz, 7) / 7.0;
            row[1] = handSz > 0 ? ((double) lands / handSz) : 0.0;
            row[2] = nonlands > 0 ? Math.min(1.0, (cmcSum / nonlands) / 6.0) : 0.0;
            row[3] = Math.min(castableNow, 4) / 4.0;
            row[4] = Math.min(castableInstNow, 3) / 3.0;
            row[5] = Math.min(creatures, 4) / 4.0;
            row[6] = Math.min(removal, 3) / 3.0;
            row[7] = Math.min(wipes, 2) / 2.0;
            row[8] = Math.min(counters, 3) / 3.0;
            row[9] = Math.min(discards, 2) / 2.0;
            row[10] = Math.min(burnDmg, 10) / 10.0;
            row[11] = Math.min(pws, 2) / 2.0;
            row[12] = Math.min(drawTutor, 3) / 3.0;
            row[13] = Math.min(maxCmc, 7) / 7.0;
            row[14] = nonlands > 0 ? ((double) colorCastable / nonlands) : 0.0;
            row[15] = (burnDmg >= Math.max(1, p.getLife())) ? 1.0 : 0.0;

            double normSq = 0.0;
            for (int k = 0; k < V9_HAND_SEM_DIM; k++) normSq += semSum[k] * semSum[k];
            if (normSq > 1e-12) {
                double inv = 1.0 / Math.sqrt(normSq);
                for (int k = 0; k < V9_HAND_SEM_DIM; k++) row[16 + k] = semSum[k] * inv;
            }
            double[] oppTop3 = top3LibraryStats(opp);
            row[48] = oppTop3[0];
            row[49] = oppTop3[1];
            row[50] = selfTop3[0];
            row[51] = selfTop3[1];
        }
        return out;
    }

    /** Offline-only top-3 library quality helper used exclusively inside `encodeOppOraclePrivTargets`. */
    private static double[] top3LibraryStats(Player pl) {
        double[] st = new double[2];
        if (pl == null) return st;
        var lib = pl.getCardsIn(ZoneType.Library);
        if (lib == null || lib.isEmpty()) return st;
        int n = Math.min(3, lib.size());
        int lands = 0;
        double cmcSum = 0.0;
        for (int i = 0; i < n; i++) {
            Card c = lib.get(i);
            if (c == null) continue;
            if (c.isLand()) lands++;
            else cmcSum += Math.max(0, c.getCMC());
        }
        st[0] = lands / (double) n;
        int nl = Math.max(1, n - lands);
        st[1] = Math.min(1.0, (cmcSum / nl) / 6.0);
        return st;
    }

    private static boolean oneOf(String s, String... values) {
        for (String v : values) if (v.equals(s)) return true;
        return false;
    }

    private static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
