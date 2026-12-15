package forge.ai.anvil;

import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import java.util.*;

/**
 * Generates rich tactical 2-4P attack/block plans using strictly player-visible battlefield info:
 * - Structured Anchors: careful / all-out / evasive-safe / crackback-hold / multi-opp split / PW / Battle attacks;
 *   preserve / gang-block-kill / gang+chump-lethal / chump-lethal / block-biggest / full-block defenses.
 * - V9 Autoregressive Combat Proposal: reuses OnnxV5Net `ArPointer` to sequentially assign attackers/blockers
 *   and propose 4 diverse custom combat plans (< 1.5ms), merged & deduplicated with structured anchors for Gumbel MCTS!
 * - Optional `-Daz.combat.disableNative=true` removes Forge `native` combat delegation once explicit plans exist.
 * Encodes each plan into the shared V9 62-dim action space + target seat + target entity.
 */
public final class EdhCombat {
    private static final boolean DISABLE_NATIVE = Boolean.parseBoolean(
        System.getProperty("az.combat.disableNative", "false"));
    private static final boolean AR_PROPOSAL_ENABLED = Boolean.parseBoolean(
        System.getProperty("az.combat.arProposal", "true"));
    private static final int AR_PROPOSAL_COUNT = Integer.getInteger("az.combat.arProposalCount", 4);

    public static final class Plan {
        public final List<CombatMapAnswer.Assignment> map = new ArrayList<>();
        public final double[] f = new double[EdhFeatures.V9_ACTION_DIM];
        public int targetSeat = -1;
        public int targetEntity = -1;
        public boolean isNative = false;
        public boolean isArProposal = false;

        public Plan() {
            f[31] = 1.0; // surface_is_combat
        }

        public String signature() {
            List<String> items = new ArrayList<>(map.size());
            for (var a : map) {
                items.add(a.left.entity + "/" + (a.right.isPlayer ? "p" + a.right.player : "c" + a.right.entity));
            }
            Collections.sort(items);
            return String.join(" ", items);
        }
    }

    private static CastPlanAnswer.Ref ref(GameEntity e, Player perspective) {
        if (e instanceof Card c) return new CastPlanAnswer.Ref(false, 0, c.getId(), false);
        return new CastPlanAnswer.Ref(true, perspective.getGame().getRegisteredPlayers().indexOf(e), 0, false);
    }

    private static double scale(int n) {
        return Math.min(24, Math.max(0, n)) / 8.0;
    }

    private static boolean hasFirstOrDouble(Card c) {
        return c.hasKeyword(Keyword.FIRST_STRIKE) || c.hasKeyword(Keyword.DOUBLE_STRIKE);
    }

    private static int combatDamageOf(Card c) {
        int pow = Math.max(0, c.getNetPower());
        return c.hasKeyword(Keyword.DOUBLE_STRIKE) ? 2 * pow : pow;
    }

    private static boolean oneKillsOther(Card dealer, Card victim) {
        if (victim.hasKeyword(Keyword.INDESTRUCTIBLE)) return false;
        int dmg = combatDamageOf(dealer);
        if (dmg <= 0) return false;
        if (dealer.hasKeyword(Keyword.DEATHTOUCH)) return true;
        return dmg >= Math.max(1, victim.getNetToughness() - victim.getDamage());
    }

    private static boolean attackerEndangeredBy(Card atk, Player defender) {
        if (atk.hasKeyword(Keyword.INDESTRUCTIBLE)) return false;
        boolean atkFirst = hasFirstOrDouble(atk);
        for (Card blk : defender.getCreaturesInPlay()) {
            if (!CombatUtil.canBlock(atk, blk)) continue;
            if (atkFirst && !hasFirstOrDouble(blk) && oneKillsOther(atk, blk)) continue;
            if (oneKillsOther(blk, atk)) return true;
        }
        return false;
    }

    private static boolean attackerBlockableBy(Card atk, Player defender) {
        int count = 0;
        for (Card blk : defender.getCreaturesInPlay()) {
            if (CombatUtil.canBlock(atk, blk)) count++;
        }
        return atk.hasKeyword(Keyword.MENACE) ? count >= 2 : count >= 1;
    }

    private static int commanderDamageTo(Player target, Card c) {
        if (target == null || c == null || !c.isCommander()) return 0;
        if (!EdhFeatures.commanderDamageEnabled(target.getGame())) return 0;
        Card realCmd = c.getRealCommander();
        return Math.max(target.getCommanderDamage(c), realCmd != null ? target.getCommanderDamage(realCmd) : 0);
    }

    /** Compute V9 combat action channels `f[58..61]` for any attack or block plan. */
    private static void populateV9CombatFeatures(Plan plan, Player p, Combat combat, boolean attacking) {
        if (plan == null || plan.f.length < EdhFeatures.V9_ACTION_DIM || p == null || p.getGame() == null) return;
        if (plan.isNative) return;

        // Check if relevant opponent holds >= 2 open mana & >= 1 card in hand (instant trap / Wandering Emperor signal!)
        boolean oppOpenTrap = false;
        if (!plan.map.isEmpty()) {
            for (Player opp : p.getOpponents()) {
                if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
                if (!opp.getCardsIn(ZoneType.Hand).isEmpty() && EdhFeatures.trueAvailableMana(opp) >= 2) {
                    oppOpenTrap = true;
                    break;
                }
            }
        }
        plan.f[61] = oppOpenTrap ? 1.0 : 0.0;

        if (attacking) {
            Set<Integer> tappedAttackers = new HashSet<>();
            Map<Integer, Integer> pwDmg = new HashMap<>();
            for (CombatMapAnswer.Assignment a : plan.map) {
                Card c = p.getGame().findById(a.left.entity);
                if (c != null) {
                    if (!c.hasKeyword(Keyword.VIGILANCE)) tappedAttackers.add(c.getId());
                    if (!a.right.isPlayer) {
                        Card tgt = p.getGame().findById(a.right.entity);
                        if (tgt != null && tgt.isPlaneswalker()) {
                            pwDmg.merge(tgt.getId(), combatDamageOf(c), Integer::sum);
                        }
                    }
                }
            }
            // Estimate crackback survival margin using remaining untapped creatures vs opponents' total creature power
            int oppTotalPow = 0;
            int maxOppThreat = 0;
            for (Player opp : p.getOpponents()) {
                if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
                for (Card oc : opp.getCreaturesInPlay()) {
                    int op = combatDamageOf(oc);
                    oppTotalPow += op;
                    if (op > maxOppThreat) maxOppThreat = op;
                }
            }
            int stayBackAbsorb = 0;
            for (Card mine : p.getCreaturesInPlay()) {
                if (mine.isTapped() || tappedAttackers.contains(mine.getId())) continue;
                stayBackAbsorb += Math.max(mine.getNetToughness(), Math.min(maxOppThreat, 3));
            }
            int estCrackback = Math.max(0, oppTotalPow - stayBackAbsorb);
            int life = Math.max(1, p.getLife());
            plan.f[58] = Math.max(-1.0, Math.min(1.0, (p.getLife() - estCrackback) / (double) life));

            boolean killsPw = false;
            for (Map.Entry<Integer, Integer> e : pwDmg.entrySet()) {
                Card pw = p.getGame().findById(e.getKey());
                if (pw != null && e.getValue() >= Math.max(1, pw.getCurrentLoyalty())) {
                    killsPw = true;
                    break;
                }
            }
            plan.f[59] = killsPw ? 1.0 : 0.0;
            plan.f[60] = 0.0;
        } else {
            plan.f[58] = 0.0;
            plan.f[59] = 0.0;
            boolean usesFodder = false;
            for (CombatMapAnswer.Assignment a : plan.map) {
                Card blk = p.getGame().findById(a.left.entity);
                if (blk != null && EdhFeatures.isSacOrDeathValueCard(blk, p)) {
                    usesFodder = true;
                    break;
                }
            }
            plan.f[60] = usesFodder ? 1.0 : 0.0;
        }
    }

    private static Plan attackSinglePlayer(Player p, Player target, EdhFeatures.Observation obs, int mode) {
        // mode 0 = careful, mode 1 = all-out, mode 2 = evasive/unblockable-only
        Plan plan = new Plan();
        plan.targetSeat = EdhFeatures.relSeat(p, target);
        int power = 0, exposed = 0, safePower = 0;
        boolean cmdDmgOn = EdhFeatures.commanderDamageEnabled(p.getGame());
        boolean cmdSafeLethal = false;
        for (Card c : p.getCreaturesInPlay()) {
            if (!CombatUtil.canAttack(c, target) || c.getNetPower() <= 0) continue;
            boolean blockable = attackerBlockableBy(c, target);
            boolean dangerous = blockable && attackerEndangeredBy(c, target);
            if (mode == 0 && dangerous) continue;
            if (mode == 2 && blockable) continue;
            plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(target, p)));
            int dmg = combatDamageOf(c);
            power += dmg;
            if (!blockable) {
                safePower += dmg;
                if (cmdDmgOn && c.isCommander() && commanderDamageTo(target, c) + dmg >= 21) {
                    cmdSafeLethal = true;
                }
            }
            if (dangerous) exposed += Math.max(1, c.getCMC());
        }
        int targetStart = EdhFeatures.startingLife(target);
        boolean isLethal = safePower >= target.getLife() || cmdSafeLethal;
        plan.f[18] = scale(power);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[21] = Math.max(0, targetStart - target.getLife()) / (double) targetStart;
        plan.f[22] = isLethal ? 1.0 : 0.0;
        plan.f[38] = EdhFeatures.isThreatLeader(p, target, obs) ? 1.0 : 0.0;
        plan.f[42] = mode == 2 ? 1.0 : 0.0;
        plan.f[43] = isLethal ? 1.0 : 0.0;
        return plan;
    }

    /** V9 Anchor: Crackback-Hold attack — holds back enough blockers to survive opponent's crackback while attacking with surplus/vigilance/evasive creatures! */
    private static Plan attackCrackbackHold(Player p, Player target, EdhFeatures.Observation obs) {
        Plan plan = new Plan();
        plan.targetSeat = EdhFeatures.relSeat(p, target);
        int oppPow = 0;
        for (Player opp : p.getOpponents()) {
            if (opp == null || opp.hasLost() || !opp.isInGame()) continue;
            for (Card oc : opp.getCreaturesInPlay()) oppPow += combatDamageOf(oc);
        }
        if (oppPow <= 0 || oppPow < p.getLife() / 2) return plan;

        List<Card> candidates = new ArrayList<>();
        for (Card c : p.getCreaturesInPlay()) {
            if (CombatUtil.canAttack(c, target) && c.getNetPower() > 0) candidates.add(c);
        }
        if (candidates.size() < 2) return plan;

        // Sort best attackers first: vigilance, evasive/unblockable, high power, low toughness
        candidates.sort((a, b) -> {
            int sa = (a.hasKeyword(Keyword.VIGILANCE) ? 100 : 0) + (!attackerBlockableBy(a, target) ? 40 : 0) + combatDamageOf(a) * 5 - a.getNetToughness() * 3;
            int sb = (b.hasKeyword(Keyword.VIGILANCE) ? 100 : 0) + (!attackerBlockableBy(b, target) ? 40 : 0) + combatDamageOf(b) * 5 - b.getNetToughness() * 3;
            return Integer.compare(sb, sa);
        });

        // Reserve blockers from the tail (highest toughness / non-vigilance) until crackback is non-lethal
        int needBlockers = Math.min(candidates.size() - 1, Math.max(1, (oppPow - Math.max(0, p.getLife() - 3)) / 3));
        Set<Integer> holdIds = new HashSet<>();
        for (int i = candidates.size() - 1; i >= 0 && holdIds.size() < needBlockers; i--) {
            Card c = candidates.get(i);
            if (!c.hasKeyword(Keyword.VIGILANCE)) holdIds.add(c.getId());
        }

        int power = 0, exposed = 0, safePower = 0;
        for (Card c : candidates) {
            if (holdIds.contains(c.getId())) continue;
            boolean blockable = attackerBlockableBy(c, target);
            boolean dangerous = blockable && attackerEndangeredBy(c, target);
            plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(target, p)));
            int dmg = combatDamageOf(c);
            power += dmg;
            if (!blockable) safePower += dmg;
            if (dangerous) exposed += Math.max(1, c.getCMC());
        }
        int targetStart = EdhFeatures.startingLife(target);
        plan.f[18] = scale(power);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[21] = Math.max(0, targetStart - target.getLife()) / (double) targetStart;
        plan.f[22] = safePower >= target.getLife() ? 1.0 : 0.0;
        plan.f[38] = EdhFeatures.isThreatLeader(p, target, obs) ? 1.0 : 0.0;
        plan.f[42] = 1.0; // tactical crackback-hold plan
        plan.f[43] = safePower >= target.getLife() ? 1.0 : 0.25;
        return plan;
    }

    /** Multi-opponent split attack: send each attacker to its best safe/unblockable opponent target. */
    private static Plan attackSplitSafe(Player p, List<Player> defenders, EdhFeatures.Observation obs, boolean lethalFocus) {
        Plan plan = new Plan();
        if (defenders.size() < 2) return plan;

        List<Player> ranked = new ArrayList<>(defenders);
        ranked.sort((a, b) -> {
            int sa = (EdhFeatures.isThreatLeader(p, a, obs) ? 40 : 0) + Math.max(0, EdhFeatures.startingLife(a) - a.getLife());
            int sb = (EdhFeatures.isThreatLeader(p, b, obs) ? 40 : 0) + Math.max(0, EdhFeatures.startingLife(b) - b.getLife());
            return Integer.compare(sb, sa);
        });

        Map<Player, Integer> assignedDmg = new HashMap<>();
        int power = 0, exposed = 0, safePower = 0;
        boolean cmdDmgOn = EdhFeatures.commanderDamageEnabled(p.getGame());
        boolean anyCmdSafeLethal = false;
        Set<Player> hitPlayers = new HashSet<>();
        Player primaryTarget = null;
        int primaryDmg = 0;

        List<Card> attackers = new ArrayList<>();
        for (Card c : p.getCreaturesInPlay()) {
            if (c.getNetPower() > 0) attackers.add(c);
        }
        attackers.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));

        for (Card c : attackers) {
            Player bestDef = null;
            int bestScore = Integer.MIN_VALUE;
            boolean bestBlockable = true, bestDangerous = false;
            int dmg = combatDamageOf(c);
            for (Player d : ranked) {
                if (!CombatUtil.canAttack(c, d)) continue;
                boolean blockable = attackerBlockableBy(c, d);
                boolean dangerous = blockable && attackerEndangeredBy(c, d);
                if (dangerous && !lethalFocus) continue;
                int already = assignedDmg.getOrDefault(d, 0);
                int remLife = d.getLife() - already;
                if (remLife <= 0 && !blockable) continue;
                boolean cmdLethalHit = cmdDmgOn && c.isCommander() && (commanderDamageTo(d, c) + dmg >= 21);
                int dStart = EdhFeatures.startingLife(d);
                int score = (!blockable ? 50 : (!dangerous ? 25 : -15))
                    + (EdhFeatures.isThreatLeader(p, d, obs) ? 20 : 0)
                    + ((remLife > 0 && dmg >= remLife) || cmdLethalHit ? 35 : 0)
                    + Math.max(0, dStart - d.getLife()) / 2;
                if (score > bestScore) {
                    bestScore = score;
                    bestDef = d;
                    bestBlockable = blockable;
                    bestDangerous = dangerous;
                }
            }
            if (bestDef == null) continue;
            plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(bestDef, p)));
            hitPlayers.add(bestDef);
            int nextDmg = assignedDmg.merge(bestDef, dmg, Integer::sum);
            if (nextDmg > primaryDmg) {
                primaryDmg = nextDmg;
                primaryTarget = bestDef;
            }
            power += dmg;
            if (!bestBlockable) {
                safePower += dmg;
                if (cmdDmgOn && c.isCommander() && commanderDamageTo(bestDef, c) + dmg >= 21) {
                    anyCmdSafeLethal = true;
                }
            }
            if (bestDangerous) exposed += Math.max(1, c.getCMC());
        }
        if (hitPlayers.size() < 2) {
            plan.map.clear();
            return plan;
        }
        plan.targetSeat = primaryTarget != null ? EdhFeatures.relSeat(p, primaryTarget) : -1;
        boolean anyLethal = anyCmdSafeLethal;
        for (Map.Entry<Player, Integer> e : assignedDmg.entrySet()) {
            if (e.getValue() >= e.getKey().getLife()) anyLethal = true;
        }
        int pStart = primaryTarget != null ? EdhFeatures.startingLife(primaryTarget) : 40;
        plan.f[18] = scale(power);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[21] = primaryTarget != null ? Math.max(0, pStart - primaryTarget.getLife()) / (double) pStart : 0.0;
        plan.f[22] = anyLethal ? 1.0 : 0.0;
        plan.f[38] = primaryTarget != null && EdhFeatures.isThreatLeader(p, primaryTarget, obs) ? 1.0 : 0.0;
        plan.f[42] = 1.0;
        plan.f[43] = anyLethal ? 1.0 : 0.5;
        return plan;
    }

    /** Focused safe attack plan to kill/pressure an opponent's Planeswalker (+ send excess to face!). */
    private static Plan attackPlaneswalker(Player p, Card pw, EdhFeatures.Observation obs) {
        Plan plan = new Plan();
        Player controller = pw.getController();
        if (controller == null || controller == p) return plan;
        plan.targetSeat = EdhFeatures.relSeat(p, controller);
        plan.targetEntity = obs.entityIndexOf(pw);
        int loyalty = Math.max(1, pw.getCurrentLoyalty());
        int committed = 0, exposed = 0, safePower = 0;

        List<Card> attackers = new ArrayList<>();
        for (Card c : p.getCreaturesInPlay()) {
            if (c.getNetPower() > 0 && CombatUtil.canAttack(c, pw)) attackers.add(c);
        }
        attackers.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));

        for (Card c : attackers) {
            boolean blockable = attackerBlockableBy(c, controller);
            boolean dangerous = blockable && attackerEndangeredBy(c, controller);
            if (dangerous) continue;
            int dmg = combatDamageOf(c);
            if (committed < loyalty + 2) {
                plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(pw, p)));
                committed += dmg;
                if (!blockable) safePower += dmg;
            } else if (CombatUtil.canAttack(c, controller)) {
                // Send remaining safe attackers at the opponent's face!
                plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(controller, p)));
                committed += dmg;
                if (!blockable) safePower += dmg;
            }
        }
        plan.f[18] = scale(committed);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[38] = EdhFeatures.isThreatLeader(p, controller, obs) ? 1.0 : 0.0;
        plan.f[42] = 1.0;
        plan.f[43] = committed >= loyalty ? 1.0 : 0.5;
        return plan;
    }

    /** Focused attack plan to defeat/flip a Battle Siege protected by an opponent. */
    private static Plan attackBattle(Player p, Card battle, EdhFeatures.Observation obs) {
        Plan plan = new Plan();
        Player protector = battle.getProtectingPlayer();
        if (protector == null || protector == p) return plan;
        plan.targetSeat = EdhFeatures.relSeat(p, protector);
        plan.targetEntity = obs.entityIndexOf(battle);
        int defense = Math.max(1, battle.getCurrentDefense());
        int committed = 0, exposed = 0, safePower = 0;

        List<Card> attackers = new ArrayList<>();
        for (Card c : p.getCreaturesInPlay()) {
            if (c.getNetPower() > 0 && CombatUtil.canAttack(c, battle)) attackers.add(c);
        }
        attackers.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));

        for (Card c : attackers) {
            boolean blockable = attackerBlockableBy(c, protector);
            boolean dangerous = blockable && attackerEndangeredBy(c, protector);
            if (dangerous && committed >= defense) continue;
            plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(battle, p)));
            int dmg = combatDamageOf(c);
            committed += dmg;
            if (!blockable) safePower += dmg;
            if (dangerous) exposed += Math.max(1, c.getCMC());
            if (committed >= defense + 2) break;
        }
        plan.f[18] = scale(committed);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[38] = EdhFeatures.isThreatLeader(p, protector, obs) ? 1.0 : 0.0;
        plan.f[42] = 1.0;
        plan.f[43] = committed >= defense ? 1.0 : 0.5;
        plan.f[49] = 1.0;
        return plan;
    }

    private static int cardValue(Card c) {
        int v = Math.max(1, c.getCMC()) * 2 + Math.max(0, c.getNetPower()) + Math.max(0, c.getNetToughness());
        if (c.isCommander()) v += 8;
        if (c.isToken()) v = Math.max(1, v / 2);
        if (EdhFeatures.hasEvasion(c) || EdhFeatures.hasCombatKeyword(c)) v += 2;
        return v;
    }

    /** Generate tactical blocking plans (modes 0..5). */
    private static Plan block(Player p, Combat combat, EdhFeatures.Observation obs, int mode) {
        List<Card> threats = new ArrayList<>();
        int totalIncoming = 0;
        for (Card a : combat.getAttackers()) {
            if (combat.getDefendingPlayerRelatedTo(a) == p) {
                threats.add(a);
                totalIncoming += combatDamageOf(a);
            }
        }
        threats.sort(Comparator
            .comparingInt((Card a) -> a.isCommander() ? 1 : 0).reversed()
            .thenComparingInt(EdhCombat::combatDamageOf).reversed()
            .thenComparingInt(Card::getId));

        Set<Card> used = new HashSet<>();
        Plan plan = new Plan();
        Player activeAttacker = p.getGame().getPhaseHandler().getPlayerTurn();
        plan.targetSeat = EdhFeatures.relSeat(p, activeAttacker);
        if (!threats.isEmpty()) {
            plan.targetEntity = obs.entityIndexOf(threats.get(0));
        }

        int saved = 0, sacrificed = 0, killedAttackers = 0;
        boolean usedGangBlock = false;
        int remainingDamage = totalIncoming;
        int life = p.getLife();
        boolean allowGang = (mode == 1 || mode == 2 || mode == 5);

        for (Card a : threats) {
            int atkDmg = combatDamageOf(a);
            int atkTough = Math.max(1, a.getNetToughness() - a.getDamage());
            boolean menace = a.hasKeyword(Keyword.MENACE);
            boolean trample = a.hasKeyword(Keyword.TRAMPLE);
            boolean atkFirst = hasFirstOrDouble(a);
            boolean lethalCmd = a.isCommander()
                && EdhFeatures.commanderDamageEnabled(p.getGame())
                && (commanderDamageTo(p, a) + atkDmg >= 21);
            boolean lethalLife = remainingDamage >= life;

            List<Card> avail = new ArrayList<>();
            for (Card b : p.getCreaturesInPlay()) {
                if (!used.contains(b) && CombatUtil.canBlock(a, b, combat)) avail.add(b);
            }
            if (avail.isEmpty() || (menace && avail.size() < 2)) continue;

            Card bestSingle = null;
            int bestSingleScore = Integer.MIN_VALUE;
            boolean singleKills = false;
            boolean singleDies = false;
            if (!menace) {
                for (Card b : avail) {
                    boolean bFirst = hasFirstOrDouble(b);
                    boolean bKillsA = oneKillsOther(b, a);
                    boolean aKillsB = oneKillsOther(a, b) && !(bFirst && !atkFirst && bKillsA);
                    if (atkFirst && !bFirst && aKillsB) bKillsA = false;
                    boolean sacFodder = EdhFeatures.isSacOrDeathValueCard(b, p);

                    if (aKillsB && !bKillsA && !sacFodder) {
                        if (mode == 0 || mode == 1) continue;
                        if ((mode == 2 || mode == 3) && !lethalLife && !lethalCmd) continue;
                        if (mode == 4 && !lethalLife && !lethalCmd && !(a.isCommander() || atkDmg >= 4)) continue;
                        if (mode == 4 && b.isCommander() && !lethalLife && !lethalCmd) continue;
                    }
                    int score = (aKillsB ? (sacFodder ? 4 : -2 * cardValue(b)) : 14) + (bKillsA ? cardValue(a) + 8 : 0);
                    if (trample && !bKillsA) score -= Math.max(0, atkDmg - b.getNetToughness());
                    if (score > bestSingleScore) {
                        bestSingleScore = score;
                        bestSingle = b;
                        singleKills = bKillsA;
                        singleDies = aKillsB;
                    }
                }
            }

            if (bestSingle != null && (!singleDies || singleKills || EdhFeatures.isSacOrDeathValueCard(bestSingle, p))) {
                used.add(bestSingle);
                plan.map.add(new CombatMapAnswer.Assignment(ref(bestSingle, p), ref(a, p)));
                int dmgBlocked = trample ? Math.min(atkDmg, Math.max(0, bestSingle.getNetToughness())) : atkDmg;
                saved += dmgBlocked;
                remainingDamage = Math.max(0, remainingDamage - dmgBlocked);
                if (singleDies) sacrificed += Math.max(1, bestSingle.getCMC());
                if (singleKills) killedAttackers++;
                continue;
            }

            if (allowGang && avail.size() >= 2 && !a.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                avail.sort(Comparator.comparingInt(EdhCombat::cardValue).thenComparingInt(Card::getId));
                List<Card> gang = new ArrayList<>();
                int sumPow = 0;
                int sumTough = 0;
                boolean hasDeathtouchSurviving = false;
                int firstStrikeRemDmg = atkFirst ? Math.max(0, a.getNetPower()) : 0;

                for (Card b : avail) {
                    if (gang.size() >= 3) break;
                    gang.add(b);
                    int bt = Math.max(1, b.getNetToughness() - b.getDamage());
                    sumTough += bt;
                    boolean diesToFirstStrike = atkFirst && !hasFirstOrDouble(b)
                        && (a.hasKeyword(Keyword.DEATHTOUCH) ? firstStrikeRemDmg > 0 : firstStrikeRemDmg >= bt);
                    if (diesToFirstStrike) {
                        firstStrikeRemDmg = Math.max(0, firstStrikeRemDmg - (a.hasKeyword(Keyword.DEATHTOUCH) ? 1 : bt));
                    } else {
                        sumPow += combatDamageOf(b);
                        if (b.hasKeyword(Keyword.DEATHTOUCH) && b.getNetPower() > 0) hasDeathtouchSurviving = true;
                    }
                    boolean killsNow = (sumPow >= atkTough || hasDeathtouchSurviving);
                    if (killsNow && gang.size() >= 2) break;
                }

                boolean gangKills = gang.size() >= 2 && (sumPow >= atkTough || hasDeathtouchSurviving);
                if (gangKills) {
                    int remAtk = atkDmg;
                    int lostVal = 0;
                    int lostCmc = 0;
                    List<Card> byValDesc = new ArrayList<>(gang);
                    byValDesc.sort(Comparator.comparingInt(EdhCombat::cardValue).reversed());
                    for (Card gb : byValDesc) {
                        if (gb.hasKeyword(Keyword.INDESTRUCTIBLE)) continue;
                        int need = a.hasKeyword(Keyword.DEATHTOUCH) ? 1 : Math.max(1, gb.getNetToughness() - gb.getDamage());
                        if (remAtk >= need) {
                            remAtk -= need;
                            lostVal += cardValue(gb);
                            lostCmc += Math.max(1, gb.getCMC());
                        }
                    }
                    boolean worthIt = a.isCommander() || lethalLife || lethalCmd
                        || cardValue(a) + 2 >= lostVal || mode == 5;
                    if (worthIt) {
                        for (Card gb : gang) {
                            used.add(gb);
                            plan.map.add(new CombatMapAnswer.Assignment(ref(gb, p), ref(a, p)));
                        }
                        int dmgBlocked = trample ? Math.min(atkDmg, sumTough) : atkDmg;
                        saved += dmgBlocked;
                        remainingDamage = Math.max(0, remainingDamage - dmgBlocked);
                        sacrificed += lostCmc;
                        killedAttackers++;
                        usedGangBlock = true;
                        continue;
                    }
                }
            }

            if (bestSingle != null) {
                used.add(bestSingle);
                plan.map.add(new CombatMapAnswer.Assignment(ref(bestSingle, p), ref(a, p)));
                int dmgBlocked = trample ? Math.min(atkDmg, Math.max(0, bestSingle.getNetToughness())) : atkDmg;
                saved += dmgBlocked;
                remainingDamage = Math.max(0, remainingDamage - dmgBlocked);
                if (singleDies) sacrificed += Math.max(1, bestSingle.getCMC());
            } else if (menace && avail.size() >= 2 && (mode == 5 || ((mode == 2 || mode == 3) && (lethalLife || lethalCmd)))) {
                avail.sort(Comparator.comparingInt(EdhCombat::cardValue).thenComparingInt(Card::getId));
                Card b1 = avail.get(0), b2 = avail.get(1);
                used.add(b1);
                used.add(b2);
                plan.map.add(new CombatMapAnswer.Assignment(ref(b1, p), ref(a, p)));
                plan.map.add(new CombatMapAnswer.Assignment(ref(b2, p), ref(a, p)));
                int dmgBlocked = trample ? Math.min(atkDmg, b1.getNetToughness() + b2.getNetToughness()) : atkDmg;
                saved += dmgBlocked;
                remainingDamage = Math.max(0, remainingDamage - dmgBlocked);
                sacrificed += Math.max(1, b1.getCMC()) + Math.max(1, b2.getCMC());
                usedGangBlock = true;
            }
        }

        plan.f[23] = scale(saved);
        plan.f[24] = scale(sacrificed);
        plan.f[38] = EdhFeatures.isThreatLeader(p, activeAttacker, obs) ? 1.0 : 0.0;
        plan.f[42] = usedGangBlock ? 1.0 : 0.0;
        plan.f[43] = Math.min(4, killedAttackers) / 4.0;
        return plan;
    }

    /**
     * V9 Pillar 2: Autoregressive Attack Proposal using the shared `ArPointer` ONNX graph.
     * Encodes `obs` ONCE and runs `AR_PROPOSAL_COUNT` lightweight sequential creature-assignment passes
     * (1 greedy + K-1 Gumbel-perturbed) to discover custom split/hold-back/PW attack plans (< 1.5ms).
     */
    private static List<Plan> proposeArAttackPlans(
        Player p, Combat combat, EdhFeatures.Observation obs, List<GameEntity> defenders
    ) {
        List<Plan> out = new ArrayList<>();
        if (!AR_PROPOSAL_ENABLED || AR_PROPOSAL_COUNT <= 0 || defenders.isEmpty()) return out;
        AlphaZeroNet curNet = AlphaZeroDriver.netFor(p);
        if (curNet == null || !curNet.isV9()) return out;

        List<Card> attackers = new ArrayList<>();
        for (Card c : p.getCreaturesInPlay()) {
            if (c.getNetPower() <= 0) continue;
            for (GameEntity d : defenders) {
                if (CombatUtil.canAttack(c, d)) {
                    attackers.add(c);
                    break;
                }
            }
        }
        if (attackers.size() < 2) return out; // Single attacker is already exhaustively covered by anchors
        attackers.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));
        if (attackers.size() > 8) attackers = attackers.subList(0, 8);

        AlphaZeroNet.EncodedObs enc = curNet.encodeObservation(obs);
        Random r = AlphaZeroDriver.currentRng();
        for (int attempt = 0; attempt < AR_PROPOSAL_COUNT; attempt++) {
            boolean greedy = (attempt == 0);
            float[] arCtx = null;
            Plan plan = new Plan();
            plan.isArProposal = true;
            int totalPow = 0, totalExp = 0, totalSafe = 0;
            GameEntity primaryDef = null;

            for (int step = 0; step < attackers.size(); step++) {
                Card atk = attackers.get(step);
                int atkEnt = obs.entityIndexOf(atk);
                int dmg = combatDamageOf(atk);

                List<GameEntity> legalDefs = new ArrayList<>();
                for (GameEntity d : defenders) {
                    if (CombatUtil.canAttack(atk, d)) legalDefs.add(d);
                }
                if (legalDefs.isEmpty()) continue;

                int nOpts = 1 + legalDefs.size();
                List<double[]> fs = new ArrayList<>(nOpts);
                List<Double> offs = new ArrayList<>(nOpts);
                List<Integer> tSeats = new ArrayList<>(nOpts);
                List<Integer> tEnts = new ArrayList<>(nOpts);

                // Option 0: Hold Back
                double[] fHold = new double[EdhFeatures.V9_ACTION_DIM];
                fHold[17] = 1.0; // empty/hold
                fHold[31] = 1.0;
                fHold[52] = Math.min(8, step) / 8.0;
                fs.add(fHold);
                offs.add(0.0);
                tSeats.add(0);
                tEnts.add(atkEnt);

                for (GameEntity d : legalDefs) {
                    double[] fa = new double[EdhFeatures.V9_ACTION_DIM];
                    fa[31] = 1.0;
                    fa[52] = Math.min(8, step) / 8.0;
                    Player defPl = d instanceof Player pl ? pl : (d instanceof Card dc ? dc.getController() : null);
                    boolean blockable = defPl != null && attackerBlockableBy(atk, defPl);
                    boolean dangerous = blockable && defPl != null && attackerEndangeredBy(atk, defPl);
                    fa[18] = scale(dmg);
                    fa[19] = dangerous ? scale(Math.max(1, atk.getCMC())) : 0.0;
                    fa[20] = !blockable ? scale(dmg) : 0.0;
                    if (d instanceof Card dc && dc.isPlaneswalker()) {
                        fa[59] = dmg >= Math.max(1, dc.getCurrentLoyalty()) ? 1.0 : 0.5;
                    } else if (d instanceof Card dc && dc.isBattle()) {
                        fa[49] = 1.0;
                    }
                    fs.add(fa);
                    offs.add(0.0);
                    tSeats.add(defPl != null ? EdhFeatures.relSeat(p, defPl) : -1);
                    tEnts.add(d instanceof Card dc ? obs.entityIndexOf(dc) : atkEnt);
                }

                OnnxV5Net.PointerResult pr = curNet.scorePointerStep(enc, arCtx, fs, offs, tSeats, tEnts);
                double[] logP = AlphaZeroNet.logSoftmax(pr.logits);
                int pick = pickGumbelArgmax(logP, greedy, r);
                arCtx = (pick >= 0 && pick < pr.nextArCtx.length) ? pr.nextArCtx[pick] : null;
                if (pick > 0) {
                    GameEntity chosenDef = legalDefs.get(pick - 1);
                    plan.map.add(new CombatMapAnswer.Assignment(ref(atk, p), ref(chosenDef, p)));
                    if (primaryDef == null) primaryDef = chosenDef;
                    Player defPl = chosenDef instanceof Player pl ? pl : (chosenDef instanceof Card dc ? dc.getController() : null);
                    boolean blockable = defPl != null && attackerBlockableBy(atk, defPl);
                    boolean dangerous = blockable && defPl != null && attackerEndangeredBy(atk, defPl);
                    totalPow += dmg;
                    if (!blockable) totalSafe += dmg;
                    if (dangerous) totalExp += Math.max(1, atk.getCMC());
                }
            }
            if (!plan.map.isEmpty()) {
                Player primPl = primaryDef instanceof Player pl ? pl : (primaryDef instanceof Card dc ? dc.getController() : null);
                int pStart = primPl != null ? EdhFeatures.startingLife(primPl) : 20;
                plan.targetSeat = primPl != null ? EdhFeatures.relSeat(p, primPl) : -1;
                plan.targetEntity = primaryDef instanceof Card dc ? obs.entityIndexOf(dc) : -1;
                plan.f[18] = scale(totalPow);
                plan.f[19] = scale(totalExp);
                plan.f[20] = scale(totalSafe);
                plan.f[21] = primPl != null ? Math.max(0, pStart - primPl.getLife()) / (double) pStart : 0.0;
                plan.f[22] = (primPl != null && totalSafe >= primPl.getLife()) ? 1.0 : 0.0;
                plan.f[38] = primPl != null && EdhFeatures.isThreatLeader(p, primPl, obs) ? 1.0 : 0.0;
                plan.f[42] = 1.0;
                plan.f[43] = plan.f[22];
                out.add(plan);
            }
        }
        return out;
    }

    /**
     * V9 Pillar 2: Autoregressive Block Proposal using the shared `ArPointer` ONNX graph.
     * Sequentially assigns each legal blocker `{Don't Block, Block attacker_k}` with hard `CombatUtil.canBlock`
     * masking and post-pass Menace legality validation (< 1.5ms).
     */
    private static List<Plan> proposeArBlockPlans(Player p, Combat combat, EdhFeatures.Observation obs) {
        List<Plan> out = new ArrayList<>();
        if (!AR_PROPOSAL_ENABLED || AR_PROPOSAL_COUNT <= 0) return out;
        AlphaZeroNet curNet = AlphaZeroDriver.netFor(p);
        if (curNet == null || !curNet.isV9()) return out;

        List<Card> threats = new ArrayList<>();
        for (Card a : combat.getAttackers()) {
            if (combat.getDefendingPlayerRelatedTo(a) == p) threats.add(a);
        }
        if (threats.isEmpty()) return out;
        threats.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));
        if (threats.size() > 8) threats = threats.subList(0, 8);

        List<Card> blockers = new ArrayList<>();
        for (Card b : p.getCreaturesInPlay()) {
            for (Card a : threats) {
                if (CombatUtil.canBlock(a, b, combat)) {
                    blockers.add(b);
                    break;
                }
            }
        }
        if (blockers.size() < 2) return out;
        blockers.sort(Comparator.comparingInt(EdhCombat::cardValue).thenComparingInt(Card::getId));
        if (blockers.size() > 8) blockers = blockers.subList(0, 8);

        AlphaZeroNet.EncodedObs enc = curNet.encodeObservation(obs);
        Random r = AlphaZeroDriver.currentRng();
        Player activeAttacker = p.getGame().getPhaseHandler().getPlayerTurn();

        for (int attempt = 0; attempt < AR_PROPOSAL_COUNT; attempt++) {
            boolean greedy = (attempt == 0);
            float[] arCtx = null;
            Map<Card, List<Card>> assignedByAtk = new LinkedHashMap<>();

            for (int step = 0; step < blockers.size(); step++) {
                Card blk = blockers.get(step);
                int blkEnt = obs.entityIndexOf(blk);
                boolean isFodder = EdhFeatures.isSacOrDeathValueCard(blk, p);
                List<Card> legalAtks = new ArrayList<>();
                for (Card a : threats) {
                    if (CombatUtil.canBlock(a, blk, combat)) legalAtks.add(a);
                }
                if (legalAtks.isEmpty()) continue;

                int nOpts = 1 + legalAtks.size();
                List<double[]> fs = new ArrayList<>(nOpts);
                List<Double> offs = new ArrayList<>(nOpts);
                List<Integer> tSeats = new ArrayList<>(nOpts);
                List<Integer> tEnts = new ArrayList<>(nOpts);

                // Option 0: Don't block
                double[] fNo = new double[EdhFeatures.V9_ACTION_DIM];
                fNo[17] = 1.0;
                fNo[31] = 1.0;
                fNo[52] = Math.min(8, step) / 8.0;
                fs.add(fNo);
                offs.add(0.0);
                tSeats.add(0);
                tEnts.add(blkEnt);

                for (Card a : legalAtks) {
                    double[] fb = new double[EdhFeatures.V9_ACTION_DIM];
                    fb[31] = 1.0;
                    fb[52] = Math.min(8, step) / 8.0;
                    int atkDmg = combatDamageOf(a);
                    int prevBlks = assignedByAtk.getOrDefault(a, Collections.emptyList()).size();
                    boolean dies = oneKillsOther(a, blk);
                    boolean kills = oneKillsOther(blk, a);
                    fb[23] = prevBlks == 0 ? scale(a.hasKeyword(Keyword.TRAMPLE) ? Math.min(atkDmg, Math.max(0, blk.getNetToughness())) : atkDmg) : 0.0;
                    fb[24] = dies ? scale(Math.max(1, blk.getCMC())) : 0.0;
                    fb[42] = prevBlks > 0 ? 1.0 : 0.0;
                    fb[43] = kills ? 1.0 : 0.0;
                    fb[60] = isFodder ? 1.0 : 0.0;
                    fs.add(fb);
                    offs.add(0.0);
                    tSeats.add(EdhFeatures.relSeat(p, activeAttacker));
                    tEnts.add(obs.entityIndexOf(a));
                }

                OnnxV5Net.PointerResult pr = curNet.scorePointerStep(enc, arCtx, fs, offs, tSeats, tEnts);
                double[] logP = AlphaZeroNet.logSoftmax(pr.logits);
                int pick = pickGumbelArgmax(logP, greedy, r);
                arCtx = (pick >= 0 && pick < pr.nextArCtx.length) ? pr.nextArCtx[pick] : null;
                if (pick > 0) {
                    Card chosenAtk = legalAtks.get(pick - 1);
                    assignedByAtk.computeIfAbsent(chosenAtk, k -> new ArrayList<>()).add(blk);
                }
            }

            // Build legal plan enforcing Menace (drop any 1-blocker assignment on a Menace attacker)
            Plan plan = new Plan();
            plan.isArProposal = true;
            plan.targetSeat = EdhFeatures.relSeat(p, activeAttacker);
            plan.targetEntity = obs.entityIndexOf(threats.get(0));
            int saved = 0, sacrificed = 0, killedAtks = 0;
            boolean usedGang = false;
            for (Map.Entry<Card, List<Card>> e : assignedByAtk.entrySet()) {
                Card a = e.getKey();
                List<Card> bs = e.getValue();
                if (a.hasKeyword(Keyword.MENACE) && bs.size() < 2) continue;
                int sumPow = 0, sumTough = 0;
                for (Card b : bs) {
                    plan.map.add(new CombatMapAnswer.Assignment(ref(b, p), ref(a, p)));
                    sumPow += combatDamageOf(b);
                    sumTough += Math.max(0, b.getNetToughness());
                    if (oneKillsOther(a, b)) sacrificed += Math.max(1, b.getCMC());
                }
                int atkDmg = combatDamageOf(a);
                saved += a.hasKeyword(Keyword.TRAMPLE) ? Math.min(atkDmg, sumTough) : atkDmg;
                if (sumPow >= Math.max(1, a.getNetToughness() - a.getDamage())) killedAtks++;
                if (bs.size() >= 2) usedGang = true;
            }
            if (!plan.map.isEmpty()) {
                plan.f[23] = scale(saved);
                plan.f[24] = scale(sacrificed);
                plan.f[38] = EdhFeatures.isThreatLeader(p, activeAttacker, obs) ? 1.0 : 0.0;
                plan.f[42] = usedGang ? 1.0 : 0.0;
                plan.f[43] = Math.min(4, killedAtks) / 4.0;
                out.add(plan);
            }
        }
        return out;
    }

    private static int pickGumbelArgmax(double[] logP, boolean greedy, Random r) {
        int best = 0;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < logP.length; i++) {
            double g = 0.0;
            if (!greedy && r != null) {
                double u = Math.max(1e-12, Math.min(1.0 - 1e-12, r.nextDouble()));
                g = -Math.log(-Math.log(u));
            }
            double sc = logP[i] + g;
            if (sc > bestScore) {
                bestScore = sc;
                best = i;
            }
        }
        return best;
    }

    /** Convert the MCTS-winning complete combat plan into sequential per-creature `ar_steps` targets for `ArPointer` self-distillation! */
    public static List<Map<String, Object>> buildWinningCombatArSteps(
        Player p, Combat combat, EdhFeatures.Observation obs, Plan winningPlan, boolean attacking
    ) {
        List<Map<String, Object>> steps = new ArrayList<>();
        if (p == null || combat == null || obs == null || winningPlan == null || winningPlan.isNative) return steps;
        Map<Integer, CastPlanAnswer.Ref> chosenTargetByLeft = new HashMap<>();
        for (CombatMapAnswer.Assignment a : winningPlan.map) {
            chosenTargetByLeft.put(a.left.entity, a.right);
        }
        if (attacking) {
            List<GameEntity> defenders = new ArrayList<>();
            for (GameEntity d : combat.getDefenders()) {
                if (d instanceof Player pl && pl != p) defenders.add(pl);
                else if (d instanceof Card dc && ((dc.isBattle() && dc.getProtectingPlayer() != p) || (!dc.isBattle() && dc.getController() != p))) {
                    defenders.add(dc);
                }
            }
            List<Card> attackers = new ArrayList<>();
            for (Card c : p.getCreaturesInPlay()) {
                if (c.getNetPower() <= 0) continue;
                for (GameEntity d : defenders) {
                    if (CombatUtil.canAttack(c, d)) { attackers.add(c); break; }
                }
            }
            if (attackers.size() < 2) return steps;
            attackers.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));
            if (attackers.size() > 8) attackers = attackers.subList(0, 8);
            for (int step = 0; step < attackers.size(); step++) {
                Card atk = attackers.get(step);
                int atkEnt = obs.entityIndexOf(atk);
                int dmg = combatDamageOf(atk);
                List<GameEntity> legalDefs = new ArrayList<>();
                for (GameEntity d : defenders) if (CombatUtil.canAttack(atk, d)) legalDefs.add(d);
                if (legalDefs.isEmpty()) continue;

                List<double[]> fs = new ArrayList<>(1 + legalDefs.size());
                List<Double> offs = new ArrayList<>(1 + legalDefs.size());
                List<Integer> tSeats = new ArrayList<>(1 + legalDefs.size());
                List<Integer> tEnts = new ArrayList<>(1 + legalDefs.size());
                double[] fHold = new double[EdhFeatures.V9_ACTION_DIM];
                fHold[17] = 1.0; fHold[31] = 1.0; fHold[52] = Math.min(8, step) / 8.0;
                fs.add(fHold); offs.add(0.0); tSeats.add(0); tEnts.add(atkEnt);

                CastPlanAnswer.Ref want = chosenTargetByLeft.get(atk.getId());
                int chosenIdx = 0;
                for (int di = 0; di < legalDefs.size(); di++) {
                    GameEntity d = legalDefs.get(di);
                    CastPlanAnswer.Ref dref = ref(d, p);
                    if (want != null && want.isPlayer == dref.isPlayer
                        && (want.isPlayer ? want.player == dref.player : want.entity == dref.entity)) {
                        chosenIdx = di + 1;
                    }
                    double[] fa = new double[EdhFeatures.V9_ACTION_DIM];
                    fa[31] = 1.0; fa[52] = Math.min(8, step) / 8.0;
                    Player defPl = d instanceof Player pl ? pl : (d instanceof Card dc ? dc.getController() : null);
                    boolean blockable = defPl != null && attackerBlockableBy(atk, defPl);
                    boolean dangerous = blockable && defPl != null && attackerEndangeredBy(atk, defPl);
                    fa[18] = scale(dmg);
                    fa[19] = dangerous ? scale(Math.max(1, atk.getCMC())) : 0.0;
                    fa[20] = !blockable ? scale(dmg) : 0.0;
                    fs.add(fa); offs.add(0.0);
                    tSeats.add(defPl != null ? EdhFeatures.relSeat(p, defPl) : -1);
                    tEnts.add(d instanceof Card dc ? obs.entityIndexOf(dc) : atkEnt);
                }
                steps.add(AlphaZeroDriver.buildPublicArStepJson(fs, offs, tSeats, tEnts, chosenIdx));
            }
        } else {
            List<Card> threats = new ArrayList<>();
            for (Card a : combat.getAttackers()) if (combat.getDefendingPlayerRelatedTo(a) == p) threats.add(a);
            if (threats.isEmpty()) return steps;
            threats.sort(Comparator.comparingInt(EdhCombat::combatDamageOf).reversed().thenComparingInt(Card::getId));
            if (threats.size() > 8) threats = threats.subList(0, 8);
            List<Card> blockers = new ArrayList<>();
            for (Card b : p.getCreaturesInPlay()) {
                for (Card a : threats) if (CombatUtil.canBlock(a, b, combat)) { blockers.add(b); break; }
            }
            if (blockers.size() < 2) return steps;
            blockers.sort(Comparator.comparingInt(EdhCombat::cardValue).thenComparingInt(Card::getId));
            if (blockers.size() > 8) blockers = blockers.subList(0, 8);
            Player activeAttacker = p.getGame().getPhaseHandler().getPlayerTurn();

            for (int step = 0; step < blockers.size(); step++) {
                Card blk = blockers.get(step);
                int blkEnt = obs.entityIndexOf(blk);
                boolean isFodder = EdhFeatures.isSacOrDeathValueCard(blk, p);
                List<Card> legalAtks = new ArrayList<>();
                for (Card a : threats) if (CombatUtil.canBlock(a, blk, combat)) legalAtks.add(a);
                if (legalAtks.isEmpty()) continue;

                List<double[]> fs = new ArrayList<>(1 + legalAtks.size());
                List<Double> offs = new ArrayList<>(1 + legalAtks.size());
                List<Integer> tSeats = new ArrayList<>(1 + legalAtks.size());
                List<Integer> tEnts = new ArrayList<>(1 + legalAtks.size());
                double[] fNo = new double[EdhFeatures.V9_ACTION_DIM];
                fNo[17] = 1.0; fNo[31] = 1.0; fNo[52] = Math.min(8, step) / 8.0;
                fs.add(fNo); offs.add(0.0); tSeats.add(0); tEnts.add(blkEnt);

                CastPlanAnswer.Ref want = chosenTargetByLeft.get(blk.getId());
                int chosenIdx = 0;
                for (int ai = 0; ai < legalAtks.size(); ai++) {
                    Card a = legalAtks.get(ai);
                    if (want != null && !want.isPlayer && want.entity == a.getId()) chosenIdx = ai + 1;
                    double[] fb = new double[EdhFeatures.V9_ACTION_DIM];
                    fb[31] = 1.0; fb[52] = Math.min(8, step) / 8.0;
                    int atkDmg = combatDamageOf(a);
                    fb[23] = scale(a.hasKeyword(Keyword.TRAMPLE) ? Math.min(atkDmg, Math.max(0, blk.getNetToughness())) : atkDmg);
                    fb[24] = oneKillsOther(a, blk) ? scale(Math.max(1, blk.getCMC())) : 0.0;
                    fb[43] = oneKillsOther(blk, a) ? 1.0 : 0.0;
                    fb[60] = isFodder ? 1.0 : 0.0;
                    fs.add(fb); offs.add(0.0);
                    tSeats.add(EdhFeatures.relSeat(p, activeAttacker));
                    tEnts.add(obs.entityIndexOf(a));
                }
                steps.add(AlphaZeroDriver.buildPublicArStepJson(fs, offs, tSeats, tEnts, chosenIdx));
            }
        }
        return steps;
    }

    public static List<Plan> plans(Player p, Combat combat, EdhFeatures.Observation obs, boolean attacking) {
        return plans(p, combat, obs, attacking, true);
    }

    public static List<Plan> plans(Player p, Combat combat, EdhFeatures.Observation obs, boolean attacking, boolean includeArProposals) {
        List<Plan> menu = new ArrayList<>();
        boolean keepNative = !DISABLE_NATIVE || AlphaZeroDriver.isTeacherSeat(p) || !AlphaZeroDriver.isV9Mode(p);
        Plan nativePlan = new Plan();
        nativePlan.isNative = true;
        nativePlan.f[16] = 1.0;

        Plan empty = new Plan();
        empty.f[17] = 1.0;
        populateV9CombatFeatures(empty, p, combat, attacking);

        Map<String, Plan> unique = new LinkedHashMap<>();
        if (attacking) {
            List<Player> oppPlayers = new ArrayList<>();
            List<Card> oppPws = new ArrayList<>();
            List<Card> oppBattles = new ArrayList<>();
            List<GameEntity> allDefenders = new ArrayList<>();
            for (GameEntity d : combat.getDefenders()) {
                if (d instanceof Player pl && pl != p) {
                    oppPlayers.add(pl);
                    allDefenders.add(pl);
                } else if (d instanceof Card c) {
                    if (c.isBattle() && c.getProtectingPlayer() != null && c.getProtectingPlayer() != p) {
                        oppBattles.add(c);
                        allDefenders.add(c);
                    } else if (!c.isBattle() && c.getController() != p) {
                        oppPws.add(c);
                        allDefenders.add(c);
                    }
                }
            }
            for (Player d : oppPlayers) {
                for (int mode = 0; mode < 3; mode++) {
                    Plan plan = attackSinglePlayer(p, d, obs, mode);
                    if (!plan.map.isEmpty()) unique.putIfAbsent(plan.signature(), plan);
                }
                Plan hold = attackCrackbackHold(p, d, obs);
                if (!hold.map.isEmpty()) unique.putIfAbsent(hold.signature(), hold);
            }
            if (oppPlayers.size() >= 2) {
                for (boolean lethalFocus : new boolean[] {false, true}) {
                    Plan split = attackSplitSafe(p, oppPlayers, obs, lethalFocus);
                    if (!split.map.isEmpty()) unique.putIfAbsent(split.signature(), split);
                }
            }
            for (Card pw : oppPws) {
                Plan pwPlan = attackPlaneswalker(p, pw, obs);
                if (!pwPlan.map.isEmpty()) unique.putIfAbsent(pwPlan.signature(), pwPlan);
            }
            for (Card b : oppBattles) {
                Plan bPlan = attackBattle(p, b, obs);
                if (!bPlan.map.isEmpty()) unique.putIfAbsent(bPlan.signature(), bPlan);
            }
            if (includeArProposals && !p.getGame().isSimulationCopy()) {
                for (Plan arPlan : proposeArAttackPlans(p, combat, obs, allDefenders)) {
                    if (!arPlan.map.isEmpty()) unique.putIfAbsent(arPlan.signature(), arPlan);
                }
            }
        } else {
            for (int mode = 0; mode < 6; mode++) {
                Plan plan = block(p, combat, obs, mode);
                if (!plan.map.isEmpty()) unique.putIfAbsent(plan.signature(), plan);
            }
            if (includeArProposals && !p.getGame().isSimulationCopy()) {
                for (Plan arPlan : proposeArBlockPlans(p, combat, obs)) {
                    if (!arPlan.map.isEmpty()) unique.putIfAbsent(arPlan.signature(), arPlan);
                }
            }
        }
        if (unique.isEmpty()) return List.of();
        for (Plan pl : unique.values()) {
            populateV9CombatFeatures(pl, p, combat, attacking);
        }
        if (keepNative) {
            nativePlan.f[39] = 1.0; // avoidable_delegate: explicit combat plans are available
            menu.add(nativePlan);
        }
        menu.add(empty);
        menu.addAll(unique.values());
        return menu;
    }

    private static Set<String> planTokens(Plan plan) {
        Set<String> out = new HashSet<>(plan.map.size() * 2);
        for (var a : plan.map) {
            out.add(a.left.entity + "/" + (a.right.isPlayer ? "p" + a.right.player : "c" + a.right.entity));
        }
        return out;
    }

    private static Set<String> actualCombatTokens(Player p, Combat combat, boolean attacking) {
        Set<String> out = new HashSet<>();
        if (attacking) {
            for (Card atk : combat.getAttackers()) {
                if (atk.getController() != p) continue;
                GameEntity def = combat.getDefenderByAttacker(atk);
                if (def == null) continue;
                CastPlanAnswer.Ref dref = ref(def, p);
                out.add(atk.getId() + "/" + (dref.isPlayer ? "p" + dref.player : "c" + dref.entity));
            }
        } else {
            for (Card atk : combat.getAttackers()) {
                for (Card blk : combat.getBlockers(atk)) {
                    if (blk.getController() == p) {
                        out.add(blk.getId() + "/c" + atk.getId());
                    }
                }
            }
        }
        return out;
    }

    private static int matchTeacherCombatPlan(Set<String> actual, List<Plan> menu) {
        int emptyIdx = -1;
        for (int i = 0; i < menu.size(); i++) {
            if (!menu.get(i).isNative && menu.get(i).map.isEmpty()) { emptyIdx = i; break; }
        }
        if (actual.isEmpty()) return emptyIdx >= 0 ? emptyIdx : 0;
        int bestIdx = 0;
        double bestJacc = 0.0;
        for (int i = 0; i < menu.size(); i++) {
            if (menu.get(i).isNative || menu.get(i).map.isEmpty()) continue;
            Set<String> cand = planTokens(menu.get(i));
            if (cand.equals(actual)) return i;
            int inter = 0;
            for (String tok : actual) {
                if (cand.contains(tok)) inter++;
            }
            int union = actual.size() + cand.size() - inter;
            double jacc = union > 0 ? (double) inter / union : 0.0;
            if (jacc > bestJacc) {
                bestJacc = jacc;
                bestIdx = i;
            }
        }
        return bestJacc >= 0.70 ? bestIdx : 0;
    }

    public static boolean apply(PlayerControllerAnvil controller, Player p, Combat combat, boolean attacking) {
        return apply(controller, p, combat, attacking, null);
    }

    public static boolean apply(PlayerControllerAnvil controller, Player p, Combat combat, boolean attacking, Runnable nativeCombat) {
        AlphaZeroDriver.setActiveSeat(p);
        if (AlphaZeroDriver.isTeacherSeat(p)) {
            if (nativeCombat == null || !AlphaZeroDriver.shouldRecordTeacherCombat()) {
                return false;
            }
            EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, attacking ? 0.5 : 1.0);
            List<Plan> menu = plans(p, combat, obs, attacking, false);
            if (menu.isEmpty()) return false;
            nativeCombat.run();
            Set<String> actual = actualCombatTokens(p, combat, attacking);
            int chosen = matchTeacherCombatPlan(actual, menu);
            List<double[]> features = new ArrayList<>(menu.size());
            List<Integer> targetSeats = new ArrayList<>(menu.size());
            List<Integer> targetEntities = new ArrayList<>(menu.size());
            List<Integer> groupIds = new ArrayList<>(menu.size());
            for (int i = 0; i < menu.size(); i++) {
                Plan option = menu.get(i);
                features.add(option.f);
                targetSeats.add(option.targetSeat);
                targetEntities.add(option.targetEntity);
                groupIds.add(i);
            }
            // Extract sequential AR steps from Forge teacher's actual combat assignments when V9 teacher mode is active!
            List<Map<String, Object>> combatAr = null;
            if (AlphaZeroDriver.isV9Mode(p) && chosen >= 0 && chosen < menu.size() && !menu.get(chosen).isNative) {
                List<Map<String, Object>> built = buildWinningCombatArSteps(p, combat, obs, menu.get(chosen), attacking);
                if (!built.isEmpty()) combatAr = built;
            }
            AlphaZeroDriver.recordTeacherTrajectoryWithAr(
                AlphaZeroDriver.seatOf(p), p.getGame().getPhaseHandler().getTurn(),
                attacking ? "attack" : "block",
                obs, features, Collections.nCopies(menu.size(), 0.0), targetSeats, targetEntities, groupIds, chosen, combatAr);
            return true;
        }
        EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, attacking ? 0.5 : 1.0);
        AlphaZeroDriver.populateThreatProbs(p, obs);
        List<Plan> menu = plans(p, combat, obs, attacking, true);
        if (menu.isEmpty()) return false;
        List<double[]> features = new ArrayList<>(menu.size());
        List<Integer> targetSeats = new ArrayList<>(menu.size());
        List<Integer> targetEntities = new ArrayList<>(menu.size());
        List<Integer> groupIds = new ArrayList<>(menu.size());
        for (int i = 0; i < menu.size(); i++) {
            Plan option = menu.get(i);
            features.add(option.f);
            targetSeats.add(option.targetSeat);
            targetEntities.add(option.targetEntity);
            groupIds.add(i);
        }
        List<Double> offsets = Collections.nCopies(menu.size(), 0.0);

        int ix;
        if (AlphaZeroMcts.isEnabled() && AlphaZeroDriver.usesMcts(p)) {
            ix = attacking
                ? AlphaZeroMcts.chooseAttack(p, obs, menu)
                : AlphaZeroMcts.chooseBlock(p, obs, menu);
        } else {
            ix = AlphaZeroDriver.pickPolicyOnly(p, obs, features, offsets, targetSeats, targetEntities, groupIds, attacking ? "attack" : "block");
        }
        // V9 Pillar 2: attach sequential AR steps of the MCTS/policy-winning combat plan to the just-recorded trajectory!
        if (AlphaZeroDriver.isV9Mode(p) && ix >= 0 && ix < menu.size() && !menu.get(ix).isNative) {
            List<Map<String, Object>> arSteps = buildWinningCombatArSteps(p, combat, obs, menu.get(ix), attacking);
            if (!arSteps.isEmpty()) {
                AlphaZeroDriver.attachPendingArSteps(AlphaZeroDriver.seatOf(p), arSteps);
            }
        }
        if (AlphaZeroDriver.isReplayEnabled(p)) {
            AlphaZeroDriver.logReplayCombat(p, obs, combat, menu, attacking, ix);
        }
        if (ix < 0 || ix >= menu.size() || menu.get(ix).isNative) {
            AlphaZeroDriver.recordCombatResult(attacking, null);
            return false;
        }
        CombatMapAnswer answer = new CombatMapAnswer(menu.get(ix).map);
        CombatRealizer.Result result = attacking
            ? CombatRealizer.realizeAttack(p.getGame(), p, combat, controller.getAi(), answer)
            : CombatRealizer.realizeBlock(p.getGame(), p, combat, answer);
        AlphaZeroDriver.recordCombatResult(attacking, result);
        return true;
    }
}
