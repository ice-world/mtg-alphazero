package forge.ai.anvil;

import forge.card.mana.ManaCost;
import forge.game.Game;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.SpellAbilityStackInstance;
import forge.game.spellability.TargetChoices;
import forge.game.spellability.TargetRestrictions;
import forge.game.zone.ZoneType;
import java.util.*;
import java.util.function.Predicate;
import org.apache.commons.lang3.tuple.ImmutablePair;

/**
 * Stage 0 Cold-Start Tactical Teacher Heuristics for the 4 surfaces where native Forge AI is weak or unimplemented:
 * 1. Redirecting targets (`chooseNewTargetsFor` — Forge native literally returns null!)
 * 2. Topdeck manipulation (`arrangeForScry` / `arrangeForSurveil` / `Brainstorm` — Forge shuffles top randomly!)
 * 3. Multi-mode / Spree / Repeatable Modal spells (`Mystic Confluence`, `Return the Favor`, `Season of Weaving`)
 * 4. Opening-hand Mulligan & London tuck (`mulliganKeepHand` / `tuckCardsViaMulligan` — cEDH fast-mana aware!)
 *
 * Used strictly for Stage 0 teacher cold-start labeling (and safe non-null fallback when Forge returns null),
 * allowing V5's Entity Transformer + Autoregressive Pointer to surpass these heuristics via MCTS self-play RL.
 */
public final class V5TacticalTeacher {
    private V5TacticalTeacher() {}

    /** Classify whether a SpellAbility is predominantly harmful to its target. */
    public static boolean isHarmfulAbility(SpellAbility sa) {
        if (sa == null) return false;
        if (EdhFeatures.isDebuffAura(sa.getHostCard(), sa)) {
            return true;
        }
        for (SpellAbility part = sa; part != null; part = part.getSubAbility()) {
            String api = part.getApi() != null ? part.getApi().name() : "";
            if ("Destroy".equals(api) || "Exile".equals(api) || "DealDamage".equals(api)
                || "Counter".equals(api) || "Sacrifice".equals(api) || "Fight".equals(api)
                || "Tap".equals(api) || "GainControl".equals(api) || "LoseLife".equals(api)) {
                return true;
            }
            if ("Pump".equals(api)) {
                String nd = part.getParamOrDefault("NumDef", "");
                String na = part.getParamOrDefault("NumAtt", "");
                if (nd.startsWith("-") || na.startsWith("-")) return true;
            }
            if ("ChangeZone".equals(api)) {
                String dest = part.getParamOrDefault("Destination", "");
                String orig = part.getParamOrDefault("Origin", "");
                if ("Battlefield".equalsIgnoreCase(orig) && !dest.contains("Battlefield")) return true;
                if ("Stack".equalsIgnoreCase(orig)) return true;
            }
        }
        return false;
    }

    /** Score a candidate target GameObject for `ability` from `p`'s perspective (higher = better target). */
    public static double scoreTarget(Player p, SpellAbility ability, GameObject cand) {
        if (p == null || cand == null) return -1e6;
        boolean harm = isHarmfulAbility(ability);
        if (cand instanceof SpellAbility stackSa) {
            Player owner = stackSa.getActivatingPlayer();
            boolean opp = owner != null && owner != p;
            Card host = stackSa.getHostCard();
            double base = host != null ? Math.max(1.0, host.getCMC()) : 2.0;
            if (host != null && host.isCommander()) base += 4.0;
            if (EdhFeatures.isStackBoardWipe(stackSa)) base += 6.0;
            if (EdhFeatures.stackTargetsPlayerOrOwned(stackSa, p)) base += 5.0;
            if (EdhFeatures.isStackHighLeverage(stackSa)) base += 3.0;
            return harm ? (opp ? base : -base - 5.0) : (opp ? -base : base);
        }
        if (cand instanceof Card c) {
            Player owner = c.getController() != null ? c.getController() : c.getOwner();
            boolean own = owner == p;
            boolean inGy = c.isInZone(ZoneType.Graveyard) || c.isInZone(ZoneType.Exile);
            double val = Math.max(1.0, c.getCMC()) + (c.isCreature() ? Math.max(0, c.getNetPower()) * 1.2 : 0.0);
            if (c.isCommander()) val += 6.0;
            if (c.isPlaneswalker()) val += 4.0;
            if (c.isBattle()) val += 3.0;
            if (!c.getStaticAbilities().isEmpty() || !c.getTriggers().isEmpty()) val += 2.0;
            if (inGy) {
                String dest = ability != null ? ability.getParamOrDefault("Destination", "") : "";
                boolean reanimate = dest.contains("Battlefield") || dest.contains("Hand");
                return reanimate ? (own ? val + 4.0 : val) : (own ? -val : val);
            }
            // Blink / flicker on own ETB creatures is positive
            if (ability != null && "ChangeZone".equals(ability.getApi() != null ? ability.getApi().name() : "")
                && "Exile".equalsIgnoreCase(ability.getParamOrDefault("Destination", ""))
                && ability.getSubAbility() != null) {
                return own ? (val + (c.getTriggers().isEmpty() ? 0.0 : 5.0)) : -val;
            }
            return harm ? (own ? -val - 4.0 : val) : (own ? val : -val - 4.0);
        }
        if (cand instanceof Player tp) {
            boolean own = tp == p;
            double threat = 2.0 + Math.max(0, 40 - tp.getLife()) * 0.1;
            return harm ? (own ? -10.0 : threat) : (own ? 8.0 : -5.0);
        }
        return 0.0;
    }

    /** 1. Tactical Redirect Teacher (`chooseNewTargetsFor` — fills Forge's `return null` gap!). */
    public static TargetChoices chooseNewTargets(
        Player p, SpellAbility ability, Predicate<GameObject> filter, boolean optional
    ) {
        if (p == null || ability == null || !ability.usesTargeting()) return null;
        TargetRestrictions tr = ability.getTargetRestrictions();
        if (tr == null) return null;

        List<GameObject> cands = new ArrayList<>();
        if (tr.getZone().contains(ZoneType.Stack)) {
            for (SpellAbilityStackInstance si : p.getGame().getStack()) {
                SpellAbility ssa = si.getSpellAbility();
                if (ssa == null || ssa == ability) continue;
                if (ability.canTargetSpellAbility(ssa) && (filter == null || filter.test(ssa))) {
                    cands.add(ssa);
                }
            }
        }
        for (GameEntity e : tr.getAllCandidates(ability)) {
            if (ability.canTarget(e) && (filter == null || filter.test(e))) {
                cands.add(e);
            }
        }
        if (cands.isEmpty()) return null;

        boolean harm = isHarmfulAbility(ability);
        TargetChoices curTargets = ability.getTargets();
        double curScore = 0.0;
        if (curTargets != null) {
            for (GameObject t : curTargets) curScore += scoreTarget(p, ability, t);
        }

        // Special counterspell redirect trick: if redirecting an opponent's Counter targeting our spell,
        // redirecting it to our own redirect spell (e.g. Deflecting Swat / Return the Favor) on the stack fizzles it!
        boolean isCounter = ability.getApi() != null && "Counter".equals(ability.getApi().name());
        cands.sort((a, b) -> {
            double sa = scoreTarget(p, ability, a);
            double sb = scoreTarget(p, ability, b);
            if (isCounter) {
                if (a instanceof SpellAbility s1 && s1.getHostCard() != null && s1.getApi() != null
                    && "ChangeTargets".equals(s1.getApi().name())) sa += 12.0;
                if (b instanceof SpellAbility s2 && s2.getHostCard() != null && s2.getApi() != null
                    && "ChangeTargets".equals(s2.getApi().name())) sb += 12.0;
            }
            return Double.compare(sb, sa);
        });

        int minT = Math.max(1, tr.getMinTargets(ability.getHostCard(), ability));
        int maxT = Math.max(minT, Math.min(cands.size(), tr.getMaxTargets(ability.getHostCard(), ability)));
        int want = Math.min(maxT, curTargets != null && !curTargets.isEmpty() ? curTargets.size() : minT);
        want = Math.max(minT, Math.min(want, cands.size()));

        TargetChoices picked = new TargetChoices();
        double newScore = 0.0;
        for (int i = 0; i < want; i++) {
            GameObject go = cands.get(i);
            picked.add(go);
            newScore += scoreTarget(p, ability, go);
        }
        if (optional && newScore <= curScore + 0.1) {
            return curTargets; // Keep original targets if no improvement
        }
        return picked;
    }

    /** 2. Tactical Scry / Surveil Teacher (fixes Forge's random top-order & zero Miracle/Reanimator awareness!). */
    public static ImmutablePair<CardCollection, CardCollection> arrangeScryOrSurveil(
        Player p, CardCollection topN, boolean isSurveil
    ) {
        CardCollection toTop = new CardCollection();
        CardCollection toBottomOrGy = new CardCollection();
        if (p == null || topN == null || topN.isEmpty()) {
            return ImmutablePair.of(toTop, toBottomOrGy);
        }

        int landsInHand = 0;
        for (Card hc : p.getCardsIn(ZoneType.Hand)) if (hc.isLand()) landsInHand++;
        int landsInPlay = p.getLandsInPlay().size();
        boolean needLand = landsInHand == 0 && landsInPlay < 5;
        boolean tooManyLands = landsInPlay >= 6 || landsInHand >= 3;
        int availMana = EdhFeatures.trueAvailableMana(p);

        boolean hasMiracleEnabler = false;
        boolean hasGyEngine = false;
        boolean isConstructed = !EdhFeatures.commanderDamageEnabled(p.getGame());
        for (Card bf : p.getCardsIn(ZoneType.Battlefield)) {
            String o = bf.getOracleText();
            if (o == null) continue;
            String low = o.toLowerCase(Locale.ROOT);
            if (low.contains("miracle")) hasMiracleEnabler = true;
            if (low.contains("graveyard") || low.contains("venture") || low.contains("escape")
                || low.contains("delve") || low.contains("surveil") || low.contains("food")) {
                hasGyEngine = true;
            }
        }
        for (Card hc : p.getCardsIn(ZoneType.Hand)) {
            String o = hc.getOracleText();
            if (o == null) continue;
            String low = o.toLowerCase(Locale.ROOT);
            if (low.contains("from a graveyard") || low.contains("from your graveyard")
                || low.contains("delve") || low.contains("greasefang") || low.contains("reanimate")) {
                hasGyEngine = true;
                break;
            }
        }
        for (Card gyc : p.getCardsIn(ZoneType.Graveyard)) {
            if (isGraveyardPayoffCard(gyc)) {
                hasGyEngine = true;
                break;
            }
        }

        List<Card> rankedTop = new ArrayList<>();
        Map<Integer, Double> topPriority = new HashMap<>();
        for (Card c : topN) {
            boolean isMiracle = c.hasKeyword(Keyword.MIRACLE) || (hasMiracleEnabler && c.isEnchantment() && c.getCMC() >= 4);
            if (isMiracle) {
                rankedTop.add(c);
                topPriority.put(c.getId(), 1000.0 + c.getCMC() * 10.0); // Put Miracle FIRST on top!
                continue;
            }
            if (c.isLand()) {
                if (needLand && !tooManyLands) {
                    rankedTop.add(c);
                    topPriority.put(c.getId(), 120.0);
                    needLand = false;
                } else {
                    toBottomOrGy.add(c);
                }
                continue;
            }
            // In Surveil, always bin cards that actively want to be in the graveyard (Arclight Phoenix, Parhelion II,
            // Cauldron Familiar, Flashback/Escape/Unearth/Disturb/Dredge, or reanimator fatties when GY engine is active)
            if (isSurveil) {
                if (isGraveyardPayoffCard(c)) {
                    toBottomOrGy.add(c);
                    continue;
                }
                if (hasGyEngine) {
                    String o = c.getOracleText() != null ? c.getOracleText().toLowerCase(Locale.ROOT) : "";
                    boolean gyValue = o.contains("flashback") || o.contains("escape") || o.contains("encore")
                        || o.contains("unearth") || o.contains("disturb")
                        || ((c.isCreature() || c.getType().hasSubtype("Vehicle")) && c.getCMC() >= Math.max(isConstructed ? 4 : 5, availMana + 2));
                    if (gyValue) {
                        toBottomOrGy.add(c);
                        continue;
                    }
                }
            }
            int score = EdhFeatures.tutorPriorityScore(p, c, availMana);
            boolean castableSoon = c.getCMC() <= availMana + 2;
            if (score >= 95 || castableSoon) {
                rankedTop.add(c);
                topPriority.put(c.getId(), (double) score + (castableSoon ? 40.0 : 0.0));
            } else {
                toBottomOrGy.add(c);
            }
        }
        // Order toTop deterministically so highest priority (Miracle first, then best next draw) is drawn first!
        rankedTop.sort((a, b) -> Double.compare(topPriority.getOrDefault(b.getId(), 0.0), topPriority.getOrDefault(a.getId(), 0.0)));
        toTop.addAll(rankedTop);
        return ImmutablePair.of(toTop, toBottomOrGy);
    }

    /** V9: Detect Pioneer/EDH cards that generate value specifically when placed into the graveyard. */
    private static boolean isGraveyardPayoffCard(Card c) {
        if (c == null) return false;
        String name = c.getName();
        if ("Arclight Phoenix".equals(name) || "Parhelion II".equals(name)
            || "Cauldron Familiar".equals(name) || "Skysovereign, Consul Flagship".equals(name)) {
            return true;
        }
        String o = c.getOracleText();
        if (o == null || o.isEmpty()) return false;
        String low = o.toLowerCase(Locale.ROOT);
        return low.contains("return " + (name != null ? name.toLowerCase(Locale.ROOT) : "") + " from your graveyard")
            || low.contains("return this card from your graveyard")
            || low.contains("flashback") || low.contains("escape") || low.contains("unearth")
            || low.contains("dredge") || low.contains("disturb");
    }

    /** 3. Tactical Multi-Mode / Spree / Repeatable Modal Teacher. */
    public static List<AbilitySub> chooseModes(
        Player p, SpellAbility sa, List<AbilitySub> possible, int min, int num, boolean allowRepeat
    ) {
        if (p == null || possible == null || possible.isEmpty()) return Collections.emptyList();
        int maxModes = Math.max(min, Math.min(num, allowRepeat ? num : possible.size()));
        boolean oppOnStack = false;
        for (SpellAbilityStackInstance si : p.getGame().getStack()) {
            if (si.getSpellAbility() != null && si.getSpellAbility().getActivatingPlayer() != p) {
                oppOnStack = true;
                break;
            }
        }
        int oppPerms = 0;
        for (Player opp : p.getOpponents()) {
            if (opp != null && opp.isInGame() && !opp.hasLost()) {
                oppPerms += opp.getCreaturesInPlay().size();
            }
        }

        List<Integer> idxs = new ArrayList<>();
        double[] scores = new double[possible.size()];
        for (int i = 0; i < possible.size(); i++) {
            AbilitySub m = possible.get(i);
            String api = m.getApi() != null ? m.getApi().name() : "";
            double sc = 1.0;
            if ("Counter".equals(api)) sc = oppOnStack ? 9.0 : -5.0;
            else if ("Destroy".equals(api) || "Exile".equals(api) || "DestroyAll".equals(api)) sc = oppPerms > 0 ? 7.5 : 0.5;
            else if ("Draw".equals(api) || "Dig".equals(api)) sc = 6.5;
            else if ("CopyPermanent".equals(api) || "CopySpellAbility".equals(api) || "Token".equals(api)) sc = 6.0;
            else if ("ChangeTargets".equals(api)) sc = oppOnStack ? 8.0 : -4.0;
            else if ("ChangeZone".equals(api)) sc = 5.5;
            else if ("Pump".equals(api) || "PutCounter".equals(api)) sc = 4.0;
            scores[i] = sc;
            idxs.add(i);
        }
        idxs.sort((a, b) -> Double.compare(scores[b], scores[a]));

        List<AbilitySub> chosen = new ArrayList<>();
        if (allowRepeat) {
            for (int k = 0; k < maxModes; k++) {
                int best = idxs.get(0);
                if (k >= min && scores[best] <= 0.0) break;
                chosen.add(possible.get(best));
            }
        } else {
            for (int idx : idxs) {
                if (chosen.size() >= maxModes) break;
                if (chosen.size() >= min && scores[idx] <= 0.0) break;
                chosen.add(possible.get(idx));
            }
        }
        return chosen;
    }

    /** 4a. Tactical Opening-Hand Mulligan Teacher (format-aware: 1v1 Constructed London vs 4P EDH free-first). */
    public static boolean mulliganKeep(Player p, CardCollectionView hand, int cardsToReturn) {
        if (p == null || hand == null || hand.isEmpty()) return true;
        int effectiveSize = Math.max(1, hand.size() - Math.max(0, cardsToReturn));
        if (effectiveSize <= 4) return true; // Never mulligan below 4

        boolean isCommander = EdhFeatures.commanderDamageEnabled(p.getGame());
        int lands = 0;
        int fastMana = 0; // 0-2 CMC rocks, dorks, rituals (Sol Ring, Llanowar Elves, Elvish Mystic)
        int oneDrops = 0; // 1 CMC spells/creatures (crucial for 1v1 Pioneer aggro/tempo)
        int earlyActions = 0; // <= 3 CMC spells/tutors/draw
        int twoOrLessActions = 0;
        for (Card c : hand) {
            if (c.isLand()) {
                lands++;
                continue;
            }
            int cmc = Math.max(0, c.getCMC());
            boolean isMana = !c.getManaAbilities().isEmpty();
            String o = c.getOracleText() != null ? c.getOracleText().toLowerCase(Locale.ROOT) : "";
            if (!isMana && cmc <= 2 && (o.contains("add {") || (o.contains("search your library for a") && o.contains("land")))) {
                isMana = true;
            }
            if (isMana && cmc <= 2) fastMana++;
            if (cmc <= 1) oneDrops++;
            if (cmc <= 2) twoOrLessActions++;
            if (cmc <= 3) earlyActions++;
        }

        if (!isCommander) {
            // 1v1 Constructed (Pioneer / Standard / Modern): NO free 1st mulligan!
            // Keep solid 2-4 land hands with action, plus aggressive 1-land + 1-drop/elf hands.
            if (lands == 0) return false;
            if (lands >= 6 && effectiveSize >= 6) return false;
            if (effectiveSize >= 7) {
                if (lands >= 2 && lands <= 4 && (earlyActions >= 1 || fastMana >= 1)) return true;
                if (lands == 5 && earlyActions >= 2) return true;
                if (lands == 1 && ((fastMana >= 1 && earlyActions >= 2) || (oneDrops >= 2 && twoOrLessActions >= 3))) {
                    return true;
                }
                return false;
            }
            if (effectiveSize == 6) {
                if (lands >= 2 && lands <= 4) return true;
                if (lands == 1 && (fastMana >= 1 || oneDrops >= 2)) return true;
                if (lands == 5 && earlyActions >= 1) return true;
                return false;
            }
            return lands >= 1 && lands <= 4;
        }

        int manaSources = lands + fastMana;
        if (lands == 0 && fastMana < 2) return false;
        if (lands >= 6 && effectiveSize >= 6) return false;
        if (effectiveSize >= 7) {
            // Free 1st EDH mulligan: keep balanced 2-4 land hands OR 1-land + fast-mana hands with early action
            if (lands >= 2 && lands <= 4 && (earlyActions >= 1 || fastMana >= 1)) return true;
            if (lands == 1 && fastMana >= 2) return true;
            if (lands == 5 && earlyActions >= 2) return true;
            return false;
        }
        if (effectiveSize == 6) {
            return manaSources >= 2 && lands >= 1 && lands <= 5;
        }
        return manaSources >= 1 && lands <= 4;
    }

    /** 4b. Tactical London Mulligan Tuck Teacher (bottoms excess lands or clunky uncastable high-CMC cards). */
    public static CardCollection tuckMulliganCards(Player p, CardCollectionView hand, int cardsToReturn) {
        CardCollection tucked = new CardCollection();
        if (hand == null || cardsToReturn <= 0) return tucked;
        List<Card> pool = new ArrayList<>();
        int landCnt = 0;
        for (Card c : hand) {
            pool.add(c);
            if (c.isLand()) landCnt++;
        }
        for (int k = 0; k < cardsToReturn && !pool.isEmpty(); k++) {
            final int curLands = landCnt;
            pool.sort((a, b) -> Double.compare(keepValue(a, curLands), keepValue(b, curLands)));
            Card worst = pool.remove(0);
            tucked.add(worst);
            if (worst.isLand()) landCnt--;
        }
        return tucked;
    }

    private static double keepValue(Card c, int curLands) {
        if (c.isLand()) {
            return curLands > 3 ? 1.0 : 8.5; // Tuck excess lands above 3; protect 1-3 lands
        }
        int cmc = Math.max(0, c.getCMC());
        boolean isFastMana = cmc <= 2 && !c.getManaAbilities().isEmpty();
        if (isFastMana) return 10.0;
        if (cmc <= 2) return 7.5;
        if (cmc == 3) return 6.0;
        if (cmc == 4) return 4.5;
        return Math.max(0.5, 4.0 - (cmc - 4) * 0.7);
    }
}
