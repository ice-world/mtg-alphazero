package forge.ai.anvil;

import forge.game.GameEntity;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import java.util.*;

/**
 * Generates rich tactical Commander attack/block plans using strictly player-visible battlefield info:
 * - Attack: per-opponent (careful / all-out / evasive-safe), multi-opponent split-safe,
 *   split-lethal-plus-poke, and Planeswalker attack plans.
 * - Block: keyword-aware preserve, multi-blocker gang-block kill, gang-block + chump-lethal,
 *   chump-lethal (incl. 21 cmd dmg), block-biggest, and menace-aware full-block.
 * Encodes each plan into the shared 44-dim action space + target seat + target entity.
 */
public final class EdhCombat {
    public static final class Plan {
        public final List<CombatMapAnswer.Assignment> map = new ArrayList<>();
        public final double[] f = new double[EdhFeatures.V5_ACTION_DIM];
        public int targetSeat = -1;
        public int targetEntity = -1;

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
            // If attacker has first strike (and blocker doesn't) and attacker kills blocker first, attacker survives 1v1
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

    /** Multi-opponent split attack: send each attacker to its best safe/unblockable opponent target. */
    private static Plan attackSplitSafe(Player p, List<Player> defenders, EdhFeatures.Observation obs, boolean lethalFocus) {
        Plan plan = new Plan();
        if (defenders.size() < 2) return plan;

        // Rank defenders: lethal-vulnerable or threat-leader first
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
                // Avoid massive overkill on a player already dead to safe damage when another opponent is alive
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
        // Only emit as split plan if it actually splits across >= 2 opponents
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
        plan.f[42] = 1.0; // tactical split-attack
        plan.f[43] = anyLethal ? 1.0 : 0.5;
        return plan;
    }

    /** Focused safe attack plan to kill/pressure an opponent's Planeswalker. */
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
            plan.map.add(new CombatMapAnswer.Assignment(ref(c, p), ref(pw, p)));
            int dmg = combatDamageOf(c);
            committed += dmg;
            if (!blockable) safePower += dmg;
            if (committed >= loyalty + 2) break;
        }
        plan.f[18] = scale(committed);
        plan.f[19] = scale(exposed);
        plan.f[20] = scale(safePower);
        plan.f[38] = EdhFeatures.isThreatLeader(p, controller, obs) ? 1.0 : 0.0;
        plan.f[42] = 1.0; // tactical planeswalker attack
        plan.f[43] = committed >= loyalty ? 1.0 : 0.5;
        return plan;
    }

    /** Focused attack plan to defeat/flip a Battle Siege protected by an opponent (incl. own Invasion of Ikoria). */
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
        plan.f[42] = 1.0; // tactical battle attack
        plan.f[43] = committed >= defense ? 1.0 : 0.5;
        plan.f[49] = 1.0; // V5 is_battle_attack
        return plan;
    }

    private static int cardValue(Card c) {
        int v = Math.max(1, c.getCMC()) * 2 + Math.max(0, c.getNetPower()) + Math.max(0, c.getNetToughness());
        if (c.isCommander()) v += 8;
        if (c.isToken()) v = Math.max(1, v / 2);
        if (EdhFeatures.hasEvasion(c) || EdhFeatures.hasCombatKeyword(c)) v += 2;
        return v;
    }

    /**
     * Generate Commander-aware tactical blocking plans (with multi-blocker gang-blocks & menace awareness):
     *   mode 0: preserve (strictly safe/favorable 1v1 free-kills or positive trades)
     *   mode 1: gang_block_kill (multi-blocker 2v1/3v1 gang-blocks to kill commanders/threats + favorable 1v1)
     *   mode 2: gang_block_plus_chump_lethal (gang-block kills + chump remaining lethal/21-cmd-dmg threats)
     *   mode 3: chump_lethal (favorable 1v1 + chump lethal/21-cmd-dmg)
     *   mode 4: block_biggest (favorable 1v1 + cheap chumps on commanders or >=4-power threats)
     *   mode 5: full_block (menace-aware maximize damage prevented)
     */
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

            // 1. Try 1v1 block first (only legal if attacker does NOT have Menace)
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

                    if (aKillsB && !bKillsA) {
                        if (mode == 0 || mode == 1) continue;
                        if ((mode == 2 || mode == 3) && !lethalLife && !lethalCmd) continue;
                        if (mode == 4 && !lethalLife && !lethalCmd && !(a.isCommander() || atkDmg >= 4)) continue;
                        if (mode == 4 && b.isCommander() && !lethalLife && !lethalCmd) continue;
                    }
                    int score = (aKillsB ? -2 * cardValue(b) : 14) + (bKillsA ? cardValue(a) + 8 : 0);
                    if (trample && !bKillsA) score -= Math.max(0, atkDmg - b.getNetToughness());
                    if (score > bestSingleScore) {
                        bestSingleScore = score;
                        bestSingle = b;
                        singleKills = bKillsA;
                        singleDies = aKillsB;
                    }
                }
            }

            // If we found a clean favorable 1v1 (blocker survives or kills attacker cleanly), take it!
            if (bestSingle != null && (!singleDies || singleKills)) {
                used.add(bestSingle);
                plan.map.add(new CombatMapAnswer.Assignment(ref(bestSingle, p), ref(a, p)));
                int dmgBlocked = trample ? Math.min(atkDmg, Math.max(0, bestSingle.getNetToughness())) : atkDmg;
                saved += dmgBlocked;
                remainingDamage = Math.max(0, remainingDamage - dmgBlocked);
                if (singleDies) sacrificed += Math.max(1, bestSingle.getCMC());
                if (singleKills) killedAttackers++;
                continue;
            }

            // 2. Multi-blocker Gang-Block (2v1 or 3v1) to kill big threats/commanders or legally block Menace!
            if (allowGang && avail.size() >= 2 && !a.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                // Sort blockers cheapest-first so we sacrifice tokens/fodder before valuable pieces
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
                    boolean diesToFirstStrike = atkFirst && !hasFirstOrDouble(b) && (a.hasKeyword(Keyword.DEATHTOUCH) ? firstStrikeRemDmg > 0 : firstStrikeRemDmg >= bt);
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
                    // Estimate worst-case blocker losses (attacker kills highest-value blockers up to atkDmg)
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

            // 3. Fallback chump block (including 2-fodder Menace chump in mode 2/5 if lethal!)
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

    public static List<Plan> plans(Player p, Combat combat, EdhFeatures.Observation obs, boolean attacking) {
        List<Plan> menu = new ArrayList<>();
        Plan nativePlan = new Plan(), empty = new Plan();
        nativePlan.f[16] = 1.0;
        empty.f[17] = 1.0;
        menu.add(nativePlan);
        menu.add(empty);

        Map<String, Plan> unique = new LinkedHashMap<>();
        if (attacking) {
            List<Player> oppPlayers = new ArrayList<>();
            List<Card> oppPws = new ArrayList<>();
            List<Card> oppBattles = new ArrayList<>();
            for (GameEntity d : combat.getDefenders()) {
                if (d instanceof Player pl && pl != p) {
                    oppPlayers.add(pl);
                } else if (d instanceof Card c) {
                    if (c.isBattle() && c.getProtectingPlayer() != null && c.getProtectingPlayer() != p) {
                        oppBattles.add(c);
                    } else if (!c.isBattle() && c.getController() != p) {
                        oppPws.add(c);
                    }
                }
            }
            for (Player d : oppPlayers) {
                for (int mode = 0; mode < 3; mode++) {
                    Plan plan = attackSinglePlayer(p, d, obs, mode);
                    if (!plan.map.isEmpty()) unique.putIfAbsent(plan.signature(), plan);
                }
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
        } else {
            for (int mode = 0; mode < 6; mode++) {
                Plan plan = block(p, combat, obs, mode);
                if (!plan.map.isEmpty()) unique.putIfAbsent(plan.signature(), plan);
            }
        }
        if (unique.isEmpty()) return List.of();
        nativePlan.f[39] = 1.0; // avoidable_delegate: explicit combat plans are available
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
        if (actual.isEmpty()) return 1; // Explicit empty attack / no-block plan
        int bestIdx = 0;
        double bestJacc = 0.0;
        for (int i = 2; i < menu.size(); i++) {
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
        return bestJacc >= 0.70 ? bestIdx : 0; // Delegate only when Forge made a complex plan outside our menu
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
            List<Plan> menu = plans(p, combat, obs, attacking);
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
            AlphaZeroDriver.recordTeacherTrajectory(
                AlphaZeroDriver.seatOf(p), p.getGame().getPhaseHandler().getTurn(),
                attacking ? "attack" : "block",
                obs, features, Collections.nCopies(menu.size(), 0.0), targetSeats, targetEntities, groupIds, chosen);
            return true;
        }
        EdhFeatures.Observation obs = AlphaZeroDriver.encodeForSeat(p, attacking ? 0.5 : 1.0);
        AlphaZeroDriver.populateThreatProbs(p, obs);
        List<Plan> menu = plans(p, combat, obs, attacking);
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
        if (AlphaZeroDriver.isReplayEnabled(p)) {
            AlphaZeroDriver.logReplayCombat(p, obs, combat, menu, attacking, ix);
        }
        if (ix == 0) {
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
