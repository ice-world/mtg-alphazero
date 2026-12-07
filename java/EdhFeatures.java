package forge.ai.anvil;

import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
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
import forge.game.spellability.AbilityManaPart;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetChoices;
import forge.game.staticability.StaticAbility;
import forge.game.staticability.StaticAbilityMode;
import forge.game.trigger.Trigger;
import forge.game.zone.ZoneType;
import java.util.*;

/**
 * Strictly player-visible state encoding across any 2-4 player MTG format (Commander, Constructed, Brawl, etc.):
 * - V4: 28 global + 3x16 opponents + Top-24x52 visible entities + 44-dim action features
 * - V5: 44 global + 3x20 opponents + Top-64x80 visible entities (24 core + 24 AST + 32 Hybrid Text)
 *       + 56-dim action/pointer features + 8-dim Cardsformer post-action state delta snapshot
 * Aligned 1-to-1 with src/mtg_alphazero/features.py. NEVER reads opponents' hidden hands or unknown library order.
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
        return new Observation(base.globalState, base.opponents, base.seatAlive, entArr, idArr, base.maxOppPower, base.maxOppLife);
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
            if (oneOf(api, "Destroy", "DestroyAll", "Exile", "DealDamage", "DamageAll", "Sacrifice", "SacrificeAll", "Fight")) e[29] = 1.0;
            if (oneOf(api, "Mana", "Untap", "UntapAll")) e[30] = 1.0;
            if (oneOf(api, "Token", "CopyPermanent", "Clone")) {
                e[31] = 1.0;
                if ("CopyPermanent".equals(api)) e[22] = 1.0;
            }
            if (oneOf(api, "Mill")) e[32] = 1.0;
            if (oneOf(api, "Pump", "PumpAll", "PutCounter", "PutCounterAll", "Attach", "Proliferate")) e[33] = 1.0;
            if (oneOf(api, "Counter", "Protection", "Regenerate", "PreventDamage")) e[34] = 1.0;
            if (oneOf(api, "LoseLife", "Drain", "GainLife")) e[35] = 1.0;
        }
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
        if (target != null) {
            boolean harm = oneOf(api, "DealDamage", "Destroy", "Exile", "ChangeZone", "PumpAll", "Sacrifice", "Fight", "Counter");
            boolean help = oneOf(api, "Equip", "Pump", "PutCounter", "GainLife", "Draw", "Attach");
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
        }

        // Indices 25..31: enriched land & spell features
        if (sa.isLandAbility()) {
            fillLandFeatures(p, c, f);
        }
        f[29] = (sa.isSpell() && c.isInstantOrSorcery()) ? 1.0 : 0.0;
        boolean ramp = oneOf(api, "Mana") || (sa.isSpell() && !c.isLand() && !c.getManaAbilities().isEmpty())
            || (oneOf(api, "ChangeZone") && sa.getParamOrDefault("ChangeType", "").contains("Land"));
        f[30] = ramp ? 1.0 : 0.0;
        f[31] = 0.0; // priority surface

        // Indices 32..39: V3 activated/sacrifice/mass/counterspell/threat features
        f[32] = (!sa.isLandAbility() && !sa.isSpell() && !sa.isEquip()) ? 1.0 : 0.0;
        f[33] = (sa.getPayCosts() != null && sa.getPayCosts().hasSpecificCostType(CostSacrifice.class)) ? 1.0 : 0.0;
        if (sacCard != null) {
            Combat combat = p.getGame().getPhaseHandler().getCombat();
            boolean blockingNow = combat != null && combat.isBlocking(sacCard);
            f[34] = (sacCard.isToken() || blockingNow) ? 1.0 : 0.0;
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

    private static int commanderColorMask(Player p) {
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
        return mask == 0 ? 0b11111 : mask;
    }

    private static int cardProducedColorMask(Card card, int cmdColorMask) {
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
        if (mask == 0 && card.getOracleText() != null) {
            String low = card.getOracleText().toLowerCase();
            if (low.contains("commander's color identity") || low.contains("mana of any color")) {
                mask = cmdColorMask;
            }
        }
        return mask;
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

    // ---- V5 Observation, Entity, Action & Cardsformer State-Delta Encoders ----

    public static Observation encodeObservationForNet(AlphaZeroNet net, Player p, double surfaceCode, V5ArContext arCtx) {
        if (net != null && net.isV5()) {
            return encodeObservationV5(p, surfaceCode, arCtx);
        }
        return encodeObservation(p, surfaceCode);
    }

    /** Full V5 strictly player-visible observation: 44 global + 3x20 opps + 4 alive + Top-64x80 entities. */
    public static Observation encodeObservationV5(Player p, double surfaceCode, V5ArContext arCtx) {
        V5ArContext ctx = arCtx != null ? arCtx : V5ArContext.EMPTY;
        Observation base = encodeObservation(p, surfaceCode, false);
        Game g = p.getGame();

        double[] g5 = new double[V5_GLOBAL_DIM];
        System.arraycopy(base.globalState, 0, g5, 0, Math.min(GLOBAL_DIM, base.globalState.length));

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
        g5[28] = Math.min(completedDungeons, 4) / 4.0;
        g5[29] = inLastRoom ? 1.0 : 0.0;
        g5[30] = Math.min(p.getVenturedThisTurn(), 4) / 4.0;
        g5[31] = p.hasInitiative() ? 1.0 : 0.0;

        // 32..35: Monarch / Poison / Storm / Approach
        g5[32] = p.isMonarch() ? 1.0 : 0.0;
        g5[33] = Math.min(p.getPoisonCounters(), 10) / 10.0;
        int turnSpells = g.getStack() != null && g.getStack().getSpellsCastThisTurn() != null
            ? g.getStack().getSpellsCastThisTurn().size() : 0;
        g5[34] = Math.min(turnSpells, 10) / 10.0;
        g5[35] = approachCastBefore ? 1.0 : 0.0;

        // 36..39: True mana / Floating mana / Free counter / Unlocked Room doors
        int trueAvail = trueAvailableMana(p);
        int floating = p.getManaPool().totalMana();
        int unlockedRooms = 0;
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (c.isRoom() && c.getUnlockedRooms() != null) {
                unlockedRooms += c.getUnlockedRooms().size();
            }
        }
        g5[36] = Math.min(trueAvail, 20) / 10.0;
        g5[37] = Math.min(floating, 12) / 6.0;
        g5[38] = hasFreeCounterReady(p) ? 1.0 : 0.0;
        g5[39] = Math.min(unlockedRooms, 6) / 6.0;

        // 40..43: Known top-of-library count & Autoregressive pointer context
        g5[40] = Math.min(ctx.knownTopCards.size(), 4) / 4.0;
        g5[41] = Math.min(ctx.arStep, 8) / 8.0;
        g5[42] = Math.min(ctx.remainingSlots, 6) / 6.0;
        g5[43] = Math.min(ctx.budgetRemaining, 10.0) / 10.0;

        // 3x20 Opponents (copy V4 0..15 + 4 new public opponent channels)
        double[][] opps5 = new double[OPP_SLOTS][V5_OPP_DIM];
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
            System.arraycopy(base.opponents[slot], 0, opps5[slot], 0, OPP_DIM);
            Player opp = orderedOpps[slot];
            if (opp != null && !opp.hasLost() && opp.isInGame()) {
                opps5[slot][16] = opp.hasInitiative() ? 1.0 : 0.0;
                opps5[slot][17] = opp.isMonarch() ? 1.0 : 0.0;
                opps5[slot][18] = Math.min(opp.getPoisonCounters(), 10) / 10.0;
                int oppD = opp.getCompletedDungeons() != null ? opp.getCompletedDungeons().size() : 0;
                opps5[slot][19] = Math.min(oppD, 4) / 4.0;
            }
        }

        EntityPool pool5 = extractVisibleEntitiesV5(p, g, ctx);
        return new Observation(g5, opps5, base.seatAlive, pool5.vectors, pool5.cardIds, base.maxOppPower, base.maxOppLife);
    }

    private static EntityPool extractVisibleEntitiesV5(Player self, Game g, V5ArContext ctx) {
        Combat combat = g.getPhaseHandler().getCombat();
        Map<Integer, ScoredCard> bestByCardId = new LinkedHashMap<>();

        // 1. Public Stack spells/abilities
        for (SpellAbilityStackInstance si : g.getStack()) {
            Card sc = si.getSourceCard();
            if (sc != null) {
                addCandidate(bestByCardId, sc, ZONE_STACK, 980 + sc.getCMC() * 5);
            }
        }

        // 2. All alive players' public zones (Battlefield incl. Battles/Rooms/utility lands, Command, Graveyard)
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
                if (isBasicLand) continue; // Keep non-basic utility lands (Nykthos, Cradle, Otawara, Emergence Zone) in V5 64-slot pool!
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
        }

        // 3. OWN hand cards ONLY (incl. non-basic MDFC/Channel lands; zero opponent hidden-hand leakage!)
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
        double[][] vectors = new double[count][V5_ENTITY_DIM];
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) {
            ScoredCard sc = ranked.get(i);
            boolean sel = ctx.selectedCardIds.contains(sc.card.getId());
            vectors[i] = encodeCardEntityV5(self, sc.card, sc.zoneCode, combat, sel);
            ids[i] = sc.card.getId();
        }
        return new EntityPool(vectors, ids);
    }

    /** Encode any visible Card into the 80-dim V5 entity vector (24 core + 24 AST + 32 Hybrid Text). */
    public static double[] encodeCardEntityV5(Player perspective, Card c, int zoneCode, Combat combat, boolean selectedInAr) {
        double[] e = new double[V5_ENTITY_DIM];
        if (c == null) return e;

        // 0..19: exact same core layout as V4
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
        return e;
    }

    /** Encode a modal Charm/Spree sub-ability into the 80-dim V5 entity space. */
    public static double[] encodeModeEntityV5(Player perspective, SpellAbility parentSa, SpellAbility modeSa, boolean selectedInAr) {
        double[] e = new double[V5_ENTITY_DIM];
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

    /** Populate V5 56-dim priority action vector (0..43 aligned with V4 + real actual mana in f[5] + 44..55 V5 channels). */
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
    }

    /** Extract 8-dim player-visible snapshot for Cardsformer post-action state-delta auxiliary supervision. */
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

    private static boolean oneOf(String s, String... values) {
        for (String v : values) if (v.equals(s)) return true;
        return false;
    }

    private static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
