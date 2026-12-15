//! Enhanced Combat Candidate Generation for `phase-az`.
//!
//! `engine::ai_support::validated_candidate_actions_for_semantic_owner` intentionally emits only
//! `{empty, single, full alpha-strike}` attacker declarations and `{empty, single, menace-gang}`
//! blocker declarations, whereas `phase-ai`'s `combat_ai.rs` searches rich partial attacks,
//! multi-attacker simultaneous blocks, and non-menace double/triple gang-blocks.
//!
//! This module closes that structural action-space asymmetry using purely rules-structural logic
//! (zero hardcoded card names, zero hidden-information inspection) while delegating 100% of
//! legality verification to the engine's own single authorities:
//! - [`engine::game::combat::complete_attacker_proposals`]
//! - [`engine::game::combat::complete_blocker_proposals`]

use std::collections::{BTreeMap, HashMap, HashSet};

use engine::ai_support::{
    validated_candidate_actions_for_semantic_owner, ActionMetadata, CandidateAction, TacticalClass,
};
use engine::game::combat::{
    complete_attacker_proposals, complete_blocker_proposals, creature_must_attack,
    has_cant_be_blocked_static, AttackTarget, BlockRequirement, CombatTaxPosture,
};
use engine::game::game_object::GameObject;
use engine::game::turn_control;
use engine::types::ability::{is_mana_ability, AbilityKind};
use engine::types::actions::GameAction;
use engine::types::card_type::CoreType;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::identifiers::ObjectId;
use engine::types::keywords::Keyword;
use engine::types::player::PlayerId;

const MAX_SMALL_ATTACKER_CANDIDATES: usize = 32;
const MAX_LARGE_ATTACKER_CANDIDATES: usize = 24;
const MAX_BLOCKER_CANDIDATES: usize = 28;
const MAX_MENACE_COMBOS_PER_ATTACKER: usize = 6;
const MAX_NON_MENACE_GANG_PER_ATTACKER: usize = 3;
const MAX_COMBINATORIAL_SEEDS: usize = 96;
const MAX_NON_PRIORITY_CHOICE_CANDIDATES: usize = 64;

/// Returns `true` for pure human-UI undo / navigation actions (`CancelCast`,
/// `BackToManaPayment`, `CancelAutoPass`) that undo a spell announcement or step
/// backwards out of mana-source selection without advancing game state.
///
/// CR 601.2: Announcing a spell commits the AI caster; UI-undo actions are strictly
/// fallback-only when no legal forward move exists.
///
/// Never matches genuine MTG rules choices or declines such as `PassPriority`,
/// `ChooseTarget { target: None }`, `DecideOptionalCost { index: 1 }`,
/// `DecideOptionalEffect { accept: false }`, `PayUnlessCost { pay: false }`,
/// `PayCombatTax { accept: false }`, or `RespondToSpliceOffer { card: None }`.
#[inline]
pub fn is_redundant_ui_undo_action(action: &GameAction) -> bool {
    matches!(
        action,
        GameAction::CancelCast | GameAction::BackToManaPayment | GameAction::CancelAutoPass
    )
}

/// Filters redundant human-UI undo actions (`CancelCast`, `BackToManaPayment`,
/// `CancelAutoPass`) from an AI candidate list whenever at least one genuine
/// non-undo legal candidate exists.
///
/// Safety fallback: if every legal candidate is a UI-undo action (e.g. a 0-target
/// or unpayable dead-end prompt where `CancelCast` / `BackToManaPayment` is the
/// sole legal exit), all candidates are preserved untouched so the AI can never
/// deadlock.
pub fn prune_redundant_ui_undo_actions(
    mut candidates: Vec<CandidateAction>,
) -> Vec<CandidateAction> {
    if candidates
        .iter()
        .any(|c| !is_redundant_ui_undo_action(&c.action))
    {
        candidates.retain(|c| !is_redundant_ui_undo_action(&c.action));
    }
    candidates
}

/// Deterministically bounds rare combinatorial non-priority choice explosions (e.g.
/// `WaitingFor::SearchChoice` with `up_to` enumerating `2^11 = 2048` subsets of identical
/// basic lands) to at most [`MAX_NON_PRIORITY_CHOICE_CANDIDATES`] (64) legal candidates.
///
/// - Exact no-op for `WaitingFor::Priority` (every legal spell/ability is always preserved)
///   and for any choice prompt with `<= 64` candidates.
/// - When bounding is triggered, always keeps index `0` (empty/decline/smallest) and
///   `len - 1` (full set) plus evenly strided intermediates across the full candidate span.
pub fn cap_oversized_choice_candidates(
    waiting_for: &WaitingFor,
    candidates: Vec<CandidateAction>,
) -> Vec<CandidateAction> {
    if matches!(waiting_for, WaitingFor::Priority { .. })
        || candidates.len() <= MAX_NON_PRIORITY_CHOICE_CANDIDATES
    {
        return candidates;
    }
    let n = candidates.len();
    let cap = MAX_NON_PRIORITY_CHOICE_CANDIDATES;
    let mut keep_indices = Vec::with_capacity(cap);
    for i in 0..cap {
        let idx = (i * (n - 1)) / (cap - 1);
        if keep_indices.last().copied() != Some(idx) {
            keep_indices.push(idx);
        }
    }
    let mut kept = Vec::with_capacity(keep_indices.len());
    let mut next_pos = 0usize;
    for (idx, cand) in candidates.into_iter().enumerate() {
        if next_pos < keep_indices.len() && idx == keep_indices[next_pos] {
            kept.push(cand);
            next_pos += 1;
        }
    }
    kept
}

/// Enhanced legal candidate generator for `phase-az`.
///
/// - For non-combat prompts, delegates to [`validated_candidate_actions_for_semantic_owner`]
///   and applies [`prune_redundant_ui_undo_actions`] so neural AI paths never waste policy
///   or search budget on redundant `CancelCast` / `BackToManaPayment` / `CancelAutoPass`
///   UI-undo loops while still preserving them as fallback when sole legal exits.
/// - For [`WaitingFor::DeclareAttackers`], expands base `{empty, single, alpha}` candidates with
///   full `2^n` partial subsets (for `<= 4` attackers) or bounded rules-structural tactical subsets
///   (up to 24 legal plans for `> 4` attackers), plus planeswalker/battle lethal-kill splits.
/// - For [`WaitingFor::DeclareBlockers`], expands base `{empty, single, menace-gang}` candidates
///   with non-menace double/triple gang-blocks, strategic simultaneous multi-attacker blocking
///   assignments, and bounded small-board multi-blocker matchings (up to 28 legal plans).
///
/// Every combat proposal is validated through the engine's `complete_*_proposals` authority with
/// `CombatTaxPosture::Refuse` and deduplicated deterministically.
pub fn enhanced_candidate_actions(
    state: &GameState,
    semantic_owner: PlayerId,
) -> Vec<CandidateAction> {
    match &state.waiting_for {
        WaitingFor::DeclareAttackers {
            player,
            valid_attacker_ids,
            valid_attack_targets,
            valid_attack_targets_by_attacker,
            ..
        } => {
            if *player != semantic_owner {
                return Vec::new();
            }
            enhanced_attacker_candidates(
                state,
                *player,
                valid_attacker_ids,
                valid_attack_targets,
                valid_attack_targets_by_attacker.as_ref(),
            )
        }
        WaitingFor::DeclareBlockers {
            player,
            valid_blocker_ids,
            valid_block_targets,
            block_requirements,
            ..
        } => {
            if *player != semantic_owner {
                return Vec::new();
            }
            enhanced_blocker_candidates(
                state,
                *player,
                valid_blocker_ids,
                valid_block_targets,
                block_requirements,
            )
        }
        _ => cap_oversized_choice_candidates(
            &state.waiting_for,
            prune_redundant_ui_undo_actions(
                validated_candidate_actions_for_semantic_owner(state, semantic_owner),
            ),
        ),
    }
}

// ---------------------------------------------------------------------------
// Rules-structural object & combat helpers (strictly public battlefield info)
// ---------------------------------------------------------------------------

#[inline]
fn is_creature(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Creature)
}

#[inline]
fn eff_power(obj: &GameObject) -> i32 {
    obj.power.unwrap_or(0).max(0)
}

#[inline]
fn eff_toughness(obj: &GameObject) -> i32 {
    obj.toughness.unwrap_or(0).max(0)
}

#[inline]
fn has_mana_ability(obj: &GameObject) -> bool {
    obj.abilities.iter().any(is_mana_ability)
}

#[inline]
fn is_mana_dork_or_utility(obj: &GameObject) -> bool {
    if has_mana_ability(obj) {
        return true;
    }
    let has_activated = obj
        .abilities
        .iter()
        .any(|a| a.kind == AbilityKind::Activated);
    has_activated && eff_power(obj) <= 1 && !obj.keywords.contains(&Keyword::Deathtouch)
}

#[inline]
fn has_evasion(state: &GameState, id: ObjectId, obj: &GameObject) -> bool {
    if has_cant_be_blocked_static(state, id) {
        return true;
    }
    obj.keywords.iter().any(|kw| {
        matches!(
            kw,
            Keyword::Flying
                | Keyword::Menace
                | Keyword::Trample
                | Keyword::TrampleOverPlaneswalkers
                | Keyword::Shadow
                | Keyword::Fear
                | Keyword::Intimidate
                | Keyword::Skulk
                | Keyword::Horsemanship
        )
    })
}

#[inline]
fn has_first_or_double_strike(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::FirstStrike) || obj.keywords.contains(&Keyword::DoubleStrike)
}

#[inline]
fn has_double_strike(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::DoubleStrike)
}

#[inline]
fn has_deathtouch(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Deathtouch)
}

#[inline]
fn has_indestructible(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Indestructible)
}

#[inline]
fn has_vigilance(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Vigilance)
}

#[inline]
fn has_trample(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Trample)
        || obj.keywords.contains(&Keyword::TrampleOverPlaneswalkers)
}

#[inline]
fn has_lifelink(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Lifelink)
}

#[inline]
fn effective_combat_damage(obj: &GameObject) -> i32 {
    let p = eff_power(obj);
    if has_double_strike(obj) {
        p * 2
    } else {
        p
    }
}

/// Purely rules-structural creature board-value score for trade comparisons.
fn creature_value(state: &GameState, id: ObjectId, obj: &GameObject) -> i32 {
    let p = eff_power(obj);
    let t = eff_toughness(obj);
    let mv = obj.effective_mana_value().min(10) as i32;
    let mut score = p * 2 + t + mv;
    if has_evasion(state, id, obj) {
        score += 2;
    }
    if has_deathtouch(obj) {
        score += 3;
    }
    if has_first_or_double_strike(obj) {
        score += if has_double_strike(obj) { 4 } else { 2 };
    }
    if has_indestructible(obj) {
        score += 4;
    }
    if has_lifelink(obj) {
        score += 2;
    }
    if has_mana_ability(obj) {
        score += 2;
    }
    if obj.is_commander {
        score += 5;
    }
    score
}

/// Purely rules-structural defensive value for choosing which creatures to leave back as blockers.
fn defender_holdback_score(obj: &GameObject) -> i32 {
    let p = eff_power(obj);
    let t = eff_toughness(obj);
    let mut score = t * 2 + p;
    if has_deathtouch(obj) {
        score += 6;
    }
    if has_first_or_double_strike(obj) {
        score += 4;
    }
    if obj.keywords.contains(&Keyword::Flying) || obj.keywords.contains(&Keyword::Reach) {
        score += 3;
    }
    if has_lifelink(obj) {
        score += 2;
    }
    if has_indestructible(obj) {
        score += 3;
    }
    if has_mana_ability(obj) {
        // Mana dorks prefer to stay untapped for mana / blocking rather than attacking for 0-1.
        score += 2;
    }
    score
}

fn attacker_threat_score(state: &GameState, aid: ObjectId, aobj: &GameObject) -> i32 {
    let dmg = effective_combat_damage(aobj);
    let mut score = dmg * 10;
    if has_trample(aobj) {
        score += 5;
    }
    if has_lifelink(aobj) {
        score += 4;
    }
    if has_evasion(state, aid, aobj) {
        score += 3;
    }
    if has_deathtouch(aobj) {
        score += 3;
    }
    if aobj.is_commander {
        score += 6;
    }
    score
}

#[derive(Debug, Clone, Copy)]
struct SingleBlockOutcome {
    kills_attacker: bool,
    blocker_survives: bool,
    dmg_prevented: i32,
    profitable: bool,
}

fn eval_single_block(
    state: &GameState,
    bid: ObjectId,
    bobj: &GameObject,
    aid: ObjectId,
    aobj: &GameObject,
) -> SingleBlockOutcome {
    let ap = eff_power(aobj);
    let at = eff_toughness(aobj);
    let bp = eff_power(bobj);
    let bt = eff_toughness(bobj);

    let a_fs = has_first_or_double_strike(aobj);
    let b_fs = has_first_or_double_strike(bobj);
    let a_dt = has_deathtouch(aobj);
    let b_dt = has_deathtouch(bobj);
    let a_ind = has_indestructible(aobj);
    let b_ind = has_indestructible(bobj);

    let attacker_first_kills_blocker =
        a_fs && !b_fs && !b_ind && ((ap >= bt && bt > 0) || (ap > 0 && a_dt));
    let blocker_first_kills_attacker =
        b_fs && !a_fs && !a_ind && ((bp >= at && at > 0) || (bp > 0 && b_dt));

    let kills_attacker = !attacker_first_kills_blocker
        && !a_ind
        && ((bp >= at && at > 0) || (bp > 0 && b_dt));
    let blocker_survives = blocker_first_kills_attacker
        || b_ind
        || (ap < bt && !(ap > 0 && a_dt));

    let eff_ap = effective_combat_damage(aobj);
    let dmg_prevented = if !has_trample(aobj) || blocker_first_kills_attacker {
        eff_ap
    } else {
        bt.min(eff_ap)
    };

    let profitable = (blocker_survives && (kills_attacker || dmg_prevented > 0))
        || (kills_attacker && creature_value(state, aid, aobj) >= creature_value(state, bid, bobj));

    SingleBlockOutcome {
        kills_attacker,
        blocker_survives,
        dmg_prevented,
        profitable,
    }
}

#[derive(Debug, Clone, Copy)]
struct GangBlockOutcome {
    kills_attacker: bool,
    blockers_lost: usize,
    value_lost: i32,
    dmg_prevented: i32,
}

fn eval_gang_block(
    state: &GameState,
    blocker_ids: &[ObjectId],
    _aid: ObjectId,
    aobj: &GameObject,
) -> GangBlockOutcome {
    let ap = eff_power(aobj);
    let at = eff_toughness(aobj);
    let a_fs = has_first_or_double_strike(aobj);
    let a_dt = has_deathtouch(aobj);
    let a_ind = has_indestructible(aobj);

    let mut fs_pow = 0i32;
    let mut fs_dt = false;
    let mut total_pow = 0i32;
    let mut any_dt = false;
    let mut total_tough = 0i32;
    let mut non_ind_blockers: Vec<(i32, i32, i32, bool)> = Vec::with_capacity(blocker_ids.len());

    for &bid in blocker_ids {
        let Some(bobj) = state.objects.get(&bid) else {
            continue;
        };
        let bp = eff_power(bobj);
        let bt = eff_toughness(bobj);
        let b_fs = has_first_or_double_strike(bobj);
        let b_dt = has_deathtouch(bobj);
        let b_ind = has_indestructible(bobj);

        total_pow += bp;
        total_tough += bt;
        if bp > 0 && b_dt {
            any_dt = true;
        }
        if b_fs {
            fs_pow += bp;
            if bp > 0 && b_dt {
                fs_dt = true;
            }
        }
        if !b_ind {
            non_ind_blockers.push((creature_value(state, bid, bobj), bt, bp, b_fs));
        }
    }

    let blocker_first_kills_attacker =
        !a_ind && !a_fs && ((fs_pow >= at && at > 0) || fs_dt);

    // Worst-case attacker damage order: attacker kills highest-value blockers it can kill.
    non_ind_blockers.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut blockers_lost = 0usize;
    let mut value_lost = 0i32;
    let mut dead_normal_pow = 0i32;

    if !blocker_first_kills_attacker && ap > 0 {
        let mut rem = ap;
        for &(val, bt, bp, b_fs) in &non_ind_blockers {
            let lethal = if a_dt { 1 } else { bt.max(1) };
            if rem >= lethal {
                rem -= lethal;
                blockers_lost += 1;
                value_lost += val;
                if a_fs && !b_fs {
                    dead_normal_pow += bp;
                }
            }
        }
    }

    let eff_pow_dealt = (total_pow - dead_normal_pow).max(0);
    let kills_attacker = !a_ind
        && (blocker_first_kills_attacker
            || (eff_pow_dealt >= at && at > 0)
            || (any_dt && (!a_fs || eff_pow_dealt > 0 || fs_dt)));

    let eff_ap = effective_combat_damage(aobj);
    let dmg_prevented = if !has_trample(aobj) || blocker_first_kills_attacker {
        eff_ap
    } else {
        total_tough.min(eff_ap)
    };

    GangBlockOutcome {
        kills_attacker,
        blockers_lost,
        value_lost,
        dmg_prevented,
    }
}

fn make_combat_candidate(
    state: &GameState,
    player: PlayerId,
    tactical_class: TacticalClass,
    action: GameAction,
) -> CandidateAction {
    let authorized = turn_control::authorized_submitter_for_player(state, player);
    CandidateAction {
        action,
        metadata: ActionMetadata {
            semantic_owner: Some(player),
            actor: Some(authorized),
            tactical_class,
        },
    }
}

// ---------------------------------------------------------------------------
// DeclareAttackers candidate expansion
// ---------------------------------------------------------------------------

fn primary_opponent_target(
    state: &GameState,
    targets: &[AttackTarget],
    attackers: &[ObjectId],
    legal_for: &dyn Fn(ObjectId) -> Vec<AttackTarget>,
) -> Option<AttackTarget> {
    let mut player_targets: Vec<(i32, u8, AttackTarget)> = Vec::new();
    for &t in targets {
        if let AttackTarget::Player(pid) = t {
            let reachable = attackers.iter().any(|&aid| legal_for(aid).contains(&t));
            if reachable {
                let life = state
                    .players
                    .get(pid.0 as usize)
                    .map(|p| p.life)
                    .unwrap_or(i32::MAX);
                player_targets.push((life, pid.0, t));
            }
        }
    }
    player_targets.sort_by_key(|&(life, seat, _)| (life, seat));
    player_targets.first().map(|&(_, _, t)| t).or_else(|| {
        targets
            .iter()
            .copied()
            .find(|t| matches!(t, AttackTarget::Player(_)))
    })
}

fn max_opp_untapped_blocker_toughness(state: &GameState, defender: Option<PlayerId>) -> i32 {
    let Some(def_pid) = defender else {
        return 0;
    };
    let mut max_t = 0i32;
    for &id in &state.battlefield {
        let Some(obj) = state.objects.get(&id) else {
            continue;
        };
        if obj.controller == def_pid && !obj.tapped && (obj.face_down || is_creature(obj)) {
            let t = if obj.face_down {
                obj.toughness.unwrap_or(2).max(0)
            } else {
                eff_toughness(obj)
            };
            max_t = max_t.max(t);
        }
    }
    max_t
}

fn required_damage_for_non_player_target(state: &GameState, target: AttackTarget) -> Option<i32> {
    match target {
        AttackTarget::Planeswalker(pwid) => {
            let loyalty = state
                .objects
                .get(&pwid)
                .and_then(|o| o.loyalty)
                .unwrap_or(1)
                .max(1);
            Some(loyalty as i32)
        }
        AttackTarget::Battle(bid) => {
            let def = state
                .objects
                .get(&bid)
                .and_then(|o| o.defense)
                .unwrap_or(1)
                .max(1);
            Some(def as i32)
        }
        AttackTarget::Player(_) => None,
    }
}

fn push_pw_battle_lethal_proposals(
    state: &GameState,
    attackers: &[ObjectId],
    targets: &[AttackTarget],
    primary_opp: Option<AttackTarget>,
    legal_for: &dyn Fn(ObjectId) -> Vec<AttackTarget>,
    proposals: &mut Vec<Vec<(ObjectId, AttackTarget)>>,
) {
    for &target in targets {
        let Some(req_dmg) = required_damage_for_non_player_target(state, target) else {
            continue;
        };
        let mut elig: Vec<(i32, bool, ObjectId)> = attackers
            .iter()
            .copied()
            .filter(|&aid| legal_for(aid).contains(&target))
            .filter_map(|aid| {
                let obj = state.objects.get(&aid)?;
                let dmg = effective_combat_damage(obj);
                if dmg > 0 {
                    Some((dmg, has_evasion(state, aid, obj), aid))
                } else {
                    None
                }
            })
            .collect();
        if elig.is_empty() {
            continue;
        }

        // Minimal-power lethal subset: prefer smallest overkill (sort by dmg ascending for exact,
        // or greedy from largest down then trim). Here: find minimal subset with sum >= req_dmg
        // by sorting descending (fewest creatures needed) and also try evasive-only lethal.
        elig.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

        // 1) Fewest-creatures lethal subset (preferring smallest single lethal creature if one exists).
        let single_exact = elig
            .iter()
            .filter(|&&(d, _, _)| d >= req_dmg)
            .min_by_key(|&&(d, _, aid)| (d, aid));

        let lethal_subset: Vec<ObjectId> = if let Some(&(_, _, aid)) = single_exact {
            vec![aid]
        } else {
            let mut acc = 0i32;
            let mut chosen = Vec::new();
            for &(d, _, aid) in &elig {
                chosen.push(aid);
                acc += d;
                if acc >= req_dmg {
                    break;
                }
            }
            if acc >= req_dmg {
                chosen
            } else {
                Vec::new()
            }
        };

        if !lethal_subset.is_empty() {
            let mut only_target: Vec<(ObjectId, AttackTarget)> =
                lethal_subset.iter().map(|&aid| (aid, target)).collect();
            only_target.sort_unstable();
            proposals.push(only_target);

            // Split attack: send exact lethal at PW/Battle and remaining attackers at primary_opp!
            if let Some(opp_t) = primary_opp {
                let chosen_set: HashSet<ObjectId> = lethal_subset.iter().copied().collect();
                let mut split: Vec<(ObjectId, AttackTarget)> =
                    lethal_subset.iter().map(|&aid| (aid, target)).collect();
                for &aid in attackers {
                    if !chosen_set.contains(&aid) && legal_for(aid).contains(&opp_t) {
                        split.push((aid, opp_t));
                    }
                }
                if split.len() > lethal_subset.len() {
                    split.sort_unstable();
                    proposals.push(split);
                }
            }
        }

        // 2) Evasive-only lethal subset if distinct.
        let evasive_elig: Vec<(i32, ObjectId)> = elig
            .iter()
            .filter(|&&(_, ev, _)| ev)
            .map(|&(d, _, aid)| (d, aid))
            .collect();
        if !evasive_elig.is_empty() {
            let mut acc = 0i32;
            let mut ev_chosen = Vec::new();
            for &(d, aid) in &evasive_elig {
                ev_chosen.push(aid);
                acc += d;
                if acc >= req_dmg {
                    break;
                }
            }
            if acc >= req_dmg && ev_chosen != lethal_subset {
                let mut only_ev: Vec<(ObjectId, AttackTarget)> =
                    ev_chosen.iter().map(|&aid| (aid, target)).collect();
                only_ev.sort_unstable();
                proposals.push(only_ev);

                if let Some(opp_t) = primary_opp {
                    let ev_set: HashSet<ObjectId> = ev_chosen.iter().copied().collect();
                    let mut split_ev: Vec<(ObjectId, AttackTarget)> =
                        ev_chosen.iter().map(|&aid| (aid, target)).collect();
                    for &aid in attackers {
                        if !ev_set.contains(&aid) && legal_for(aid).contains(&opp_t) {
                            split_ev.push((aid, opp_t));
                        }
                    }
                    if split_ev.len() > ev_chosen.len() {
                        split_ev.sort_unstable();
                        proposals.push(split_ev);
                    }
                }
            }
        }
    }
}

fn enhanced_attacker_candidates(
    state: &GameState,
    player: PlayerId,
    valid_attacker_ids: &[ObjectId],
    valid_attack_targets: &[AttackTarget],
    targets_by_attacker: Option<&HashMap<ObjectId, Vec<AttackTarget>>>,
) -> Vec<CandidateAction> {
    let mut attackers: Vec<ObjectId> = valid_attacker_ids.to_vec();
    attackers.sort_unstable();
    attackers.dedup();

    let mut targets: Vec<AttackTarget> = valid_attack_targets.to_vec();
    targets.sort_unstable();
    targets.dedup();

    let legal_for = |id: ObjectId| -> Vec<AttackTarget> {
        let mut ts = match targets_by_attacker {
            Some(map) => map.get(&id).cloned().unwrap_or_default(),
            None => targets.clone(),
        };
        ts.sort_unstable();
        ts.dedup();
        ts
    };

    let primary_opp = primary_opponent_target(state, &targets, &attackers, &legal_for);
    let mut proposals: Vec<Vec<(ObjectId, AttackTarget)>> = Vec::new();
    proposals.push(Vec::new());

    let candidate_cap = if attackers.len() <= 4 {
        MAX_SMALL_ATTACKER_CANDIDATES
    } else {
        MAX_LARGE_ATTACKER_CANDIDATES
    };

    if attackers.len() <= 4 {
        // Full 2^n powerset attacking primary opponent (includes empty, all singles to primary,
        // all 2-of-3, 2-of-4, 3-of-4 partial subsets, and full alpha-strike).
        if let Some(opp_t) = primary_opp {
            let primary_elig: Vec<ObjectId> = attackers
                .iter()
                .copied()
                .filter(|&aid| legal_for(aid).contains(&opp_t))
                .collect();
            let num_masks = 1usize << primary_elig.len();
            for mask in 1..num_masks {
                let mut subset = Vec::with_capacity(primary_elig.len());
                for (bit, &aid) in primary_elig.iter().enumerate() {
                    if (mask & (1usize << bit)) != 0 {
                        subset.push((aid, opp_t));
                    }
                }
                proposals.push(subset);
            }
        }

        // Base singletons and per-target alpha-strikes across ALL targets (handles multiplayer,
        // planeswalkers, battles, and goad redirects).
        for &aid in &attackers {
            for target in legal_for(aid) {
                proposals.push(vec![(aid, target)]);
            }
        }
        if attackers.len() > 1 {
            for &target in &targets {
                let alpha: Vec<(ObjectId, AttackTarget)> = attackers
                    .iter()
                    .copied()
                    .filter(|&aid| legal_for(aid).contains(&target))
                    .map(|aid| (aid, target))
                    .collect();
                if alpha.len() > 1 {
                    proposals.push(alpha);
                }
            }
        }

        // Planeswalker / Battle lethal-kill subsets (+ split attacks with primary opponent).
        push_pw_battle_lethal_proposals(
            state,
            &attackers,
            &targets,
            primary_opp,
            &legal_for,
            &mut proposals,
        );
    } else {
        // > 4 attackers: priority-ordered rules-structural subsets capped at 24 legal proposals.
        let mandatory_ids: Vec<ObjectId> = attackers
            .iter()
            .copied()
            .filter(|&aid| creature_must_attack(state, aid))
            .collect();

        let push_subset_for_primary = |ids: Vec<ObjectId>,
                                       opp_t: AttackTarget,
                                       proposals: &mut Vec<Vec<(ObjectId, AttackTarget)>>| {
            if ids.is_empty() {
                return;
            }
            let mut attacks: Vec<(ObjectId, AttackTarget)> =
                ids.iter().map(|&aid| (aid, opp_t)).collect();
            attacks.sort_unstable();
            proposals.push(attacks);

            // Also ensure mandatory attackers are included if any were omitted, so partial subsets
            // stay legal under goad / "attacks each combat if able" effects.
            if !mandatory_ids.is_empty() {
                let mut with_mand = ids;
                let mut added = false;
                for &mid in &mandatory_ids {
                    if !with_mand.contains(&mid) && legal_for(mid).contains(&opp_t) {
                        with_mand.push(mid);
                        added = true;
                    }
                }
                if added {
                    let mut m_attacks: Vec<(ObjectId, AttackTarget)> =
                        with_mand.into_iter().map(|aid| (aid, opp_t)).collect();
                    m_attacks.sort_unstable();
                    proposals.push(m_attacks);
                }
            }
        };

        // 1) Alpha-strike on primary opponent, then on any other target.
        if let Some(opp_t) = primary_opp {
            let primary_elig: Vec<ObjectId> = attackers
                .iter()
                .copied()
                .filter(|&aid| legal_for(aid).contains(&opp_t))
                .collect();

            let def_pid = match opp_t {
                AttackTarget::Player(pid) => Some(pid),
                _ => None,
            };
            let max_opp_t = max_opp_untapped_blocker_toughness(state, def_pid);

            // Full alpha-strike
            push_subset_for_primary(primary_elig.clone(), opp_t, &mut proposals);

            // All-evasive
            let evasive: Vec<ObjectId> = primary_elig
                .iter()
                .copied()
                .filter(|&aid| {
                    state
                        .objects
                        .get(&aid)
                        .is_some_and(|obj| has_evasion(state, aid, obj))
                })
                .collect();
            push_subset_for_primary(evasive, opp_t, &mut proposals);

            // All non-mana-dorks
            let non_dorks: Vec<ObjectId> = primary_elig
                .iter()
                .copied()
                .filter(|&aid| {
                    state
                        .objects
                        .get(&aid)
                        .is_some_and(|obj| !has_mana_ability(obj))
                })
                .collect();
            push_subset_for_primary(non_dorks.clone(), opp_t, &mut proposals);

            // Safe / profitable attackers:
            // power > max opp untapped blocker toughness OR evasive OR indestructible/first-strike/deathtouch
            let safe: Vec<ObjectId> = primary_elig
                .iter()
                .copied()
                .filter(|&aid| {
                    state.objects.get(&aid).is_some_and(|obj| {
                        let p = eff_power(obj);
                        (p > max_opp_t && p > 0)
                            || has_evasion(state, aid, obj)
                            || has_indestructible(obj)
                            || has_first_or_double_strike(obj)
                            || has_deathtouch(obj)
                    })
                })
                .collect();
            push_subset_for_primary(safe.clone(), opp_t, &mut proposals);

            // Safe non-mana-dorks
            let safe_non_dorks: Vec<ObjectId> = safe
                .iter()
                .copied()
                .filter(|&aid| {
                    state
                        .objects
                        .get(&aid)
                        .is_some_and(|obj| !has_mana_ability(obj))
                })
                .collect();
            push_subset_for_primary(safe_non_dorks, opp_t, &mut proposals);

            // Leave-1-best-blocker & leave-2-best-blockers (prefer holding back non-vigilance defenders)
            let mut by_defense: Vec<(bool, i32, ObjectId)> = primary_elig
                .iter()
                .copied()
                .map(|aid| {
                    let obj = state.objects.get(&aid);
                    let vig = obj.is_some_and(has_vigilance);
                    let dscore = obj.map_or(0, defender_holdback_score);
                    (vig, dscore, aid)
                })
                .collect();
            // Non-vigilance (`false`) first, then highest defensive score descending, then id asc.
            by_defense.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for hold_back in [1usize, 2usize] {
                if primary_elig.len() > hold_back {
                    let held: HashSet<ObjectId> = by_defense
                        .iter()
                        .take(hold_back)
                        .map(|&(_, _, aid)| aid)
                        .collect();
                    let subset: Vec<ObjectId> = primary_elig
                        .iter()
                        .copied()
                        .filter(|aid| !held.contains(aid))
                        .collect();
                    push_subset_for_primary(subset, opp_t, &mut proposals);
                }
            }

            // Top-k by power (k = 2, 3, n - 1)
            let mut by_power: Vec<(i32, ObjectId)> = primary_elig
                .iter()
                .copied()
                .map(|aid| {
                    let dmg = state
                        .objects
                        .get(&aid)
                        .map_or(0, effective_combat_damage);
                    (dmg, aid)
                })
                .collect();
            by_power.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let n = primary_elig.len();
            for k in [2usize, 3usize, n.saturating_sub(1)] {
                if k > 0 && k < n {
                    let subset: Vec<ObjectId> =
                        by_power.iter().take(k).map(|&(_, aid)| aid).collect();
                    push_subset_for_primary(subset, opp_t, &mut proposals);
                }
            }

            // Vigilance-only free attackers
            let vig_only: Vec<ObjectId> = primary_elig
                .iter()
                .copied()
                .filter(|&aid| state.objects.get(&aid).is_some_and(has_vigilance))
                .collect();
            push_subset_for_primary(vig_only, opp_t, &mut proposals);

            // Planeswalker / Battle focus attacks
            push_pw_battle_lethal_proposals(
                state,
                &attackers,
                &targets,
                primary_opp,
                &legal_for,
                &mut proposals,
            );

            // Alpha-strikes on non-primary targets (e.g. other opponents or PWs)
            for &target in &targets {
                if Some(target) == primary_opp {
                    continue;
                }
                let alpha: Vec<(ObjectId, AttackTarget)> = attackers
                    .iter()
                    .copied()
                    .filter(|&aid| legal_for(aid).contains(&target))
                    .map(|aid| (aid, target))
                    .collect();
                if alpha.len() > 1 {
                    proposals.push(alpha);
                }
            }

            // Singletons ranked by power descending on primary opponent, then remaining targets.
            for &(_, aid) in &by_power {
                proposals.push(vec![(aid, opp_t)]);
            }
            for &aid in &attackers {
                for target in legal_for(aid) {
                    if target != opp_t {
                        proposals.push(vec![(aid, target)]);
                    }
                }
            }
        } else {
            // No player target (e.g. only PW/Battle targets): alpha-strikes + lethal + singletons.
            for &target in &targets {
                let alpha: Vec<(ObjectId, AttackTarget)> = attackers
                    .iter()
                    .copied()
                    .filter(|&aid| legal_for(aid).contains(&target))
                    .map(|aid| (aid, target))
                    .collect();
                if alpha.len() > 1 {
                    proposals.push(alpha);
                }
            }
            push_pw_battle_lethal_proposals(
                state,
                &attackers,
                &targets,
                None,
                &legal_for,
                &mut proposals,
            );
            for &aid in &attackers {
                for target in legal_for(aid) {
                    proposals.push(vec![(aid, target)]);
                }
            }
        }
    }

    // Complete ALL proposals in a single engine pass using the authoritative CR 508.1 solver.
    let completed = complete_attacker_proposals(state, &proposals, CombatTaxPosture::Refuse);
    let mut seen: HashSet<Vec<(ObjectId, AttackTarget)>> = HashSet::new();
    let mut actions: Vec<CandidateAction> = Vec::new();

    for action in completed {
        if let GameAction::DeclareAttackers { attacks, bands } = action {
            let mut key = attacks;
            key.sort_unstable();
            if seen.insert(key.clone()) {
                actions.push(make_combat_candidate(
                    state,
                    player,
                    TacticalClass::Attack,
                    GameAction::DeclareAttackers {
                        attacks: key,
                        bands,
                    },
                ));
                if actions.len() >= candidate_cap {
                    break;
                }
            }
        }
    }

    actions.sort_by(|a, b| a.action.cmp_stable(&b.action));
    actions
}

// ---------------------------------------------------------------------------
// DeclareBlockers candidate expansion
// ---------------------------------------------------------------------------

fn generate_combinations_capped(
    pool: &[ObjectId],
    k: usize,
    cap: usize,
    out: &mut Vec<Vec<ObjectId>>,
) {
    if k == 0 || k > pool.len() || out.len() >= cap {
        return;
    }
    fn rec(
        pool: &[ObjectId],
        k: usize,
        start: usize,
        cur: &mut Vec<ObjectId>,
        cap: usize,
        out: &mut Vec<Vec<ObjectId>>,
    ) {
        if out.len() >= cap {
            return;
        }
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let need = k - cur.len();
        if pool.len() - start < need {
            return;
        }
        for i in start..=(pool.len() - need) {
            cur.push(pool[i]);
            rec(pool, k, i + 1, cur, cap, out);
            cur.pop();
            if out.len() >= cap {
                return;
            }
        }
    }
    let mut cur = Vec::with_capacity(k);
    rec(pool, k, 0, &mut cur, cap, out);
}

/// Strategy (a): Max-damage-prevention greedy multi-block (preferring favorable kills/trades first).
fn greedy_max_prevention_multi_block(
    state: &GameState,
    attackers_by_threat: &[ObjectId],
    eligible_for_attacker: &BTreeMap<ObjectId, Vec<ObjectId>>,
    block_requirements: &HashMap<ObjectId, BlockRequirement>,
    allowed_blockers: Option<&HashSet<ObjectId>>,
) -> Vec<(ObjectId, ObjectId)> {
    let mut used: HashSet<ObjectId> = HashSet::new();
    let mut assignment: Vec<(ObjectId, ObjectId)> = Vec::new();

    for &aid in attackers_by_threat {
        let Some(aobj) = state.objects.get(&aid) else {
            continue;
        };
        let min_req = block_requirements
            .get(&aid)
            .map_or(1, |r| r.count.max(1) as usize);
        let avail: Vec<ObjectId> = eligible_for_attacker
            .get(&aid)
            .into_iter()
            .flatten()
            .copied()
            .filter(|bid| {
                !used.contains(bid) && allowed_blockers.is_none_or(|set| set.contains(bid))
            })
            .collect();
        if avail.len() < min_req {
            continue;
        }

        if min_req == 1 {
            // Rank available blockers:
            // Tier 3: survives & kills attacker (prefer lowest value / smallest sufficient)
            // Tier 2: survives & prevents damage (prefer max damage prevented, then lowest value)
            // Tier 1: kills attacker (prefer lowest blocker value)
            // Tier 0: chump prevents max damage (prefer max damage prevented, then lowest blocker value)
            let best = avail.iter().copied().max_by_key(|&bid| {
                let Some(bobj) = state.objects.get(&bid) else {
                    return (-1i32, 0i32, 0i32, std::cmp::Reverse(bid));
                };
                let out = eval_single_block(state, bid, bobj, aid, aobj);
                let bval = creature_value(state, bid, bobj);
                let tier = if out.blocker_survives && out.kills_attacker {
                    3
                } else if out.blocker_survives && out.dmg_prevented > 0 {
                    2
                } else if out.kills_attacker {
                    1
                } else {
                    0
                };
                (tier, out.dmg_prevented, -bval, std::cmp::Reverse(bid))
            });
            if let Some(bid) = best {
                used.insert(bid);
                assignment.push((bid, aid));
            }
        } else {
            // Menace / min_req > 1: choose best `min_req`-combo among available blockers.
            let mut combos = Vec::new();
            let capped_pool: Vec<ObjectId> = avail.into_iter().take(8).collect();
            generate_combinations_capped(&capped_pool, min_req, 24, &mut combos);
            let best_combo = combos.into_iter().max_by_key(|combo| {
                let out = eval_gang_block(state, combo, aid, aobj);
                (
                    i32::from(out.kills_attacker),
                    out.dmg_prevented,
                    -out.value_lost,
                )
            });
            if let Some(combo) = best_combo {
                for bid in combo {
                    used.insert(bid);
                    assignment.push((bid, aid));
                }
            }
        }
    }

    assignment.sort_unstable();
    assignment
}

/// Strategy (b): Profitable-trades-only multi-block (zero unnecessary chumps!).
fn profitable_trades_only_multi_block(
    state: &GameState,
    attackers_by_threat: &[ObjectId],
    eligible_for_attacker: &BTreeMap<ObjectId, Vec<ObjectId>>,
    block_requirements: &HashMap<ObjectId, BlockRequirement>,
) -> Vec<(ObjectId, ObjectId)> {
    let mut used: HashSet<ObjectId> = HashSet::new();
    let mut assignment: Vec<(ObjectId, ObjectId)> = Vec::new();

    for &aid in attackers_by_threat {
        let Some(aobj) = state.objects.get(&aid) else {
            continue;
        };
        let min_req = block_requirements
            .get(&aid)
            .map_or(1, |r| r.count.max(1) as usize);
        let avail: Vec<ObjectId> = eligible_for_attacker
            .get(&aid)
            .into_iter()
            .flatten()
            .copied()
            .filter(|bid| !used.contains(bid))
            .collect();
        if avail.len() < min_req {
            continue;
        }

        if min_req == 1 {
            let best_single = avail
                .iter()
                .copied()
                .filter_map(|bid| {
                    let bobj = state.objects.get(&bid)?;
                    let out = eval_single_block(state, bid, bobj, aid, aobj);
                    if !out.profitable {
                        return None;
                    }
                    let bval = creature_value(state, bid, bobj);
                    let tier = if out.blocker_survives && out.kills_attacker {
                        3
                    } else if out.blocker_survives {
                        2
                    } else {
                        1
                    };
                    Some((tier, out.dmg_prevented, -bval, std::cmp::Reverse(bid), bid))
                })
                .max_by_key(|&(tier, dmg, neg_v, rev_id, _)| (tier, dmg, neg_v, rev_id));

            if let Some((_, _, _, _, bid)) = best_single {
                used.insert(bid);
                assignment.push((bid, aid));
                continue;
            }
        }

        // Check if a profitable gang-block (size = max(2, min_req)) kills `aid` with net positive value!
        let gang_size = min_req.max(2);
        if avail.len() >= gang_size && gang_size <= 3 {
            let aval = creature_value(state, aid, aobj);
            let mut combos = Vec::new();
            let capped_pool: Vec<ObjectId> = avail.into_iter().take(7).collect();
            generate_combinations_capped(&capped_pool, gang_size, 20, &mut combos);
            let best_gang = combos
                .into_iter()
                .filter_map(|combo| {
                    let out = eval_gang_block(state, &combo, aid, aobj);
                    if out.kills_attacker && (out.blockers_lost == 0 || out.value_lost <= aval) {
                        Some((
                            -(out.blockers_lost as i32),
                            aval - out.value_lost,
                            out.dmg_prevented,
                            combo,
                        ))
                    } else {
                        None
                    }
                })
                .max_by_key(|&(neg_lost, margin, dmg, _)| (neg_lost, margin, dmg));
            if let Some((_, _, _, combo)) = best_gang {
                for bid in combo {
                    used.insert(bid);
                    assignment.push((bid, aid));
                }
            }
        }
    }

    assignment.sort_unstable();
    assignment
}

/// Strategy (c): Chump-biggest-threats multi-block (maximize incoming face damage prevented,
/// using cheapest expendable blockers for non-trample threats and highest toughness for trample).
fn chump_biggest_threats_multi_block(
    state: &GameState,
    attackers: &[ObjectId],
    eligible_for_attacker: &BTreeMap<ObjectId, Vec<ObjectId>>,
    block_requirements: &HashMap<ObjectId, BlockRequirement>,
) -> Vec<(ObjectId, ObjectId)> {
    let mut by_damage: Vec<(i32, bool, ObjectId)> = attackers
        .iter()
        .copied()
        .map(|aid| {
            let obj = state.objects.get(&aid);
            let dmg = obj.map_or(0, effective_combat_damage);
            let trample = obj.is_some_and(has_trample);
            (dmg, trample, aid)
        })
        .collect();
    // Highest incoming damage first; prefer non-trample on ties (a 1/1 chump stops 100% of damage!).
    by_damage.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut used: HashSet<ObjectId> = HashSet::new();
    let mut assignment: Vec<(ObjectId, ObjectId)> = Vec::new();

    for &(dmg, trample, aid) in &by_damage {
        if dmg <= 0 {
            continue;
        }
        let min_req = block_requirements
            .get(&aid)
            .map_or(1, |r| r.count.max(1) as usize);
        let mut avail: Vec<ObjectId> = eligible_for_attacker
            .get(&aid)
            .into_iter()
            .flatten()
            .copied()
            .filter(|bid| !used.contains(bid))
            .collect();
        if avail.len() < min_req {
            continue;
        }
        if trample {
            // Against trample, maximize toughness absorbed while breaking ties by cheapest value.
            avail.sort_by_key(|&bid| {
                let obj = state.objects.get(&bid);
                let t = obj.map_or(0, eff_toughness);
                let val = obj.map_or(0, |o| creature_value(state, bid, o));
                (std::cmp::Reverse(t), val, bid)
            });
        } else {
            // Against non-trample, use cheapest expendable blocker first to stop all damage.
            avail.sort_by_key(|&bid| {
                let val = state
                    .objects
                    .get(&bid)
                    .map_or(0, |o| creature_value(state, bid, o));
                (val, bid)
            });
        }
        for bid in avail.into_iter().take(min_req) {
            used.insert(bid);
            assignment.push((bid, aid));
        }
    }

    assignment.sort_unstable();
    assignment
}

/// Strategy (d): Gang-block the biggest threat + single-block remaining attackers.
fn gang_biggest_plus_single_remaining(
    state: &GameState,
    attackers_by_threat: &[ObjectId],
    eligible_for_attacker: &BTreeMap<ObjectId, Vec<ObjectId>>,
    block_requirements: &HashMap<ObjectId, BlockRequirement>,
) -> Vec<(ObjectId, ObjectId)> {
    // Pick the biggest threat that has >= 2 eligible blockers (preferring one that no single
    // blocker cleanly eats, otherwise the #1 threat overall).
    let target_aid = attackers_by_threat
        .iter()
        .copied()
        .find(|&aid| {
            let elig = eligible_for_attacker.get(&aid).map_or(0, Vec::len);
            if elig < 2 {
                return false;
            }
            let Some(aobj) = state.objects.get(&aid) else {
                return false;
            };
            let single_clean_eat = eligible_for_attacker[&aid].iter().any(|&bid| {
                state.objects.get(&bid).is_some_and(|bobj| {
                    let o = eval_single_block(state, bid, bobj, aid, aobj);
                    o.kills_attacker && o.blocker_survives
                })
            });
            !single_clean_eat
        })
        .or_else(|| {
            attackers_by_threat
                .iter()
                .copied()
                .find(|aid| eligible_for_attacker.get(aid).map_or(0, Vec::len) >= 2)
        });

    let Some(big_aid) = target_aid else {
        return Vec::new();
    };
    let Some(big_aobj) = state.objects.get(&big_aid) else {
        return Vec::new();
    };
    let min_req = block_requirements
        .get(&big_aid)
        .map_or(1, |r| r.count.max(1) as usize);
    let gang_k = min_req.max(2);
    let elig = &eligible_for_attacker[&big_aid];
    if elig.len() < gang_k {
        return Vec::new();
    }

    let capped_pool: Vec<ObjectId> = elig.iter().copied().take(8).collect();
    let mut combos = Vec::new();
    generate_combinations_capped(&capped_pool, gang_k, 24, &mut combos);
    // If no 2-blocker combo kills `big_aid`, also consider 3-blocker combos when available.
    let any_k_kills = combos
        .iter()
        .any(|c| eval_gang_block(state, c, big_aid, big_aobj).kills_attacker);
    if !any_k_kills && gang_k == 2 && capped_pool.len() >= 3 {
        generate_combinations_capped(&capped_pool, 3, 24, &mut combos);
    }

    let best_gang = combos.into_iter().max_by_key(|combo| {
        let out = eval_gang_block(state, combo, big_aid, big_aobj);
        (
            i32::from(out.kills_attacker),
            -(out.blockers_lost as i32),
            -out.value_lost,
            out.dmg_prevented,
            std::cmp::Reverse(combo.len()),
        )
    });

    let Some(gang) = best_gang else {
        return Vec::new();
    };

    let mut used: HashSet<ObjectId> = HashSet::new();
    let mut assignment: Vec<(ObjectId, ObjectId)> = Vec::new();
    for bid in gang {
        used.insert(bid);
        assignment.push((bid, big_aid));
    }

    // Greedily block remaining attackers with remaining unused blockers.
    for &aid in attackers_by_threat {
        if aid == big_aid {
            continue;
        }
        let Some(aobj) = state.objects.get(&aid) else {
            continue;
        };
        let req = block_requirements
            .get(&aid)
            .map_or(1, |r| r.count.max(1) as usize);
        let avail: Vec<ObjectId> = eligible_for_attacker
            .get(&aid)
            .into_iter()
            .flatten()
            .copied()
            .filter(|bid| !used.contains(bid))
            .collect();
        if avail.len() < req {
            continue;
        }
        if req == 1 {
            if let Some(bid) = avail.into_iter().max_by_key(|&bid| {
                let Some(bobj) = state.objects.get(&bid) else {
                    return (-1, 0, 0, std::cmp::Reverse(bid));
                };
                let out = eval_single_block(state, bid, bobj, aid, aobj);
                let bval = creature_value(state, bid, bobj);
                let tier = if out.blocker_survives && out.kills_attacker {
                    3
                } else if out.blocker_survives {
                    2
                } else if out.kills_attacker {
                    1
                } else {
                    0
                };
                (tier, out.dmg_prevented, -bval, std::cmp::Reverse(bid))
            }) {
                used.insert(bid);
                assignment.push((bid, aid));
            }
        } else {
            for bid in avail.into_iter().take(req) {
                used.insert(bid);
                assignment.push((bid, aid));
            }
        }
    }

    assignment.sort_unstable();
    assignment
}

/// Score a multi-blocker proposal for ranking bounded small-board combinatorial expansions.
fn score_blocker_assignment(
    state: &GameState,
    assignment: &[(ObjectId, ObjectId)],
) -> (i32, i32, i32) {
    let mut by_attacker: BTreeMap<ObjectId, Vec<ObjectId>> = BTreeMap::new();
    for &(bid, aid) in assignment {
        by_attacker.entry(aid).or_default().push(bid);
    }
    let mut total_kills = 0i32;
    let mut total_dmg_prevented = 0i32;
    let mut total_value_lost = 0i32;
    for (aid, blist) in by_attacker {
        let Some(aobj) = state.objects.get(&aid) else {
            continue;
        };
        if blist.len() == 1 {
            let bid = blist[0];
            if let Some(bobj) = state.objects.get(&bid) {
                let out = eval_single_block(state, bid, bobj, aid, aobj);
                if out.kills_attacker {
                    total_kills += 1;
                }
                total_dmg_prevented += out.dmg_prevented;
                if !out.blocker_survives {
                    total_value_lost += creature_value(state, bid, bobj);
                }
            }
        } else {
            let out = eval_gang_block(state, &blist, aid, aobj);
            if out.kills_attacker {
                total_kills += 1;
            }
            total_dmg_prevented += out.dmg_prevented;
            total_value_lost += out.value_lost;
        }
    }
    (total_kills, total_dmg_prevented, -total_value_lost)
}

fn enhanced_blocker_candidates(
    state: &GameState,
    player: PlayerId,
    valid_blocker_ids: &[ObjectId],
    valid_block_targets: &HashMap<ObjectId, Vec<ObjectId>>,
    block_requirements: &HashMap<ObjectId, BlockRequirement>,
) -> Vec<CandidateAction> {
    let mut blockers: Vec<ObjectId> = valid_blocker_ids.to_vec();
    blockers.sort_unstable();
    blockers.dedup();

    let mut targets_for_blocker: BTreeMap<ObjectId, Vec<ObjectId>> = BTreeMap::new();
    let mut eligible_for_attacker: BTreeMap<ObjectId, Vec<ObjectId>> = BTreeMap::new();

    for &bid in &blockers {
        if let Some(targets) = valid_block_targets.get(&bid) {
            let mut ts = targets.clone();
            ts.sort_unstable();
            ts.dedup();
            for &aid in &ts {
                eligible_for_attacker.entry(aid).or_default().push(bid);
            }
            if !ts.is_empty() {
                targets_for_blocker.insert(bid, ts);
            }
        }
    }
    for blist in eligible_for_attacker.values_mut() {
        blist.sort_unstable();
        blist.dedup();
    }

    let attackers: Vec<ObjectId> = eligible_for_attacker.keys().copied().collect();
    let mut attackers_by_threat: Vec<ObjectId> = attackers.clone();
    attackers_by_threat.sort_by(|&a, &b| {
        let sa = state
            .objects
            .get(&a)
            .map_or(0, |o| attacker_threat_score(state, a, o));
        let sb = state
            .objects
            .get(&b)
            .map_or(0, |o| attacker_threat_score(state, b, o));
        sb.cmp(&sa).then_with(|| a.cmp(&b))
    });

    let mut proposals: Vec<Vec<(ObjectId, ObjectId)>> = Vec::new();
    // 1) Empty (no blocks) always first.
    proposals.push(Vec::new());

    // 2) Strategic simultaneous multi-attacker blocking assignments (a)-(e).
    if blockers.len() >= 2 && !attackers.is_empty() {
        // (a) Max-damage-prevention greedy multi-block
        let strat_a = greedy_max_prevention_multi_block(
            state,
            &attackers_by_threat,
            &eligible_for_attacker,
            block_requirements,
            None,
        );
        if !strat_a.is_empty() {
            proposals.push(strat_a);
        }

        // (b) Profitable-trades-only multi-block
        let strat_b = profitable_trades_only_multi_block(
            state,
            &attackers_by_threat,
            &eligible_for_attacker,
            block_requirements,
        );
        if !strat_b.is_empty() {
            proposals.push(strat_b);
        }

        // (c) Chump-biggest-threats multi-block
        let strat_c = chump_biggest_threats_multi_block(
            state,
            &attackers,
            &eligible_for_attacker,
            block_requirements,
        );
        if !strat_c.is_empty() {
            proposals.push(strat_c);
        }

        // (d) Gang-block biggest threat + single-block remaining attackers
        let strat_d = gang_biggest_plus_single_remaining(
            state,
            &attackers_by_threat,
            &eligible_for_attacker,
            block_requirements,
        );
        if !strat_d.is_empty() {
            proposals.push(strat_d);
        }

        // (e) Non-mana-dork / non-utility multi-block
        let combat_bodies: HashSet<ObjectId> = blockers
            .iter()
            .copied()
            .filter(|&bid| {
                state
                    .objects
                    .get(&bid)
                    .is_some_and(|obj| !is_mana_dork_or_utility(obj))
            })
            .collect();
        if !combat_bodies.is_empty() && combat_bodies.len() < blockers.len() {
            let strat_e = greedy_max_prevention_multi_block(
                state,
                &attackers_by_threat,
                &eligible_for_attacker,
                block_requirements,
                Some(&combat_bodies),
            );
            if !strat_e.is_empty() {
                proposals.push(strat_e);
            }
        }
    }

    // 3) Menace / `block_requirements` (`count > 1`) gang-blocks (deterministic sorted order).
    let mut menace_attackers: Vec<(ObjectId, usize)> = block_requirements
        .iter()
        .filter(|(_, req)| req.count > 1)
        .map(|(&aid, req)| (aid, req.count as usize))
        .collect();
    menace_attackers.sort_unstable();
    for (aid, needed) in menace_attackers {
        let Some(elig) = eligible_for_attacker.get(&aid) else {
            continue;
        };
        if elig.len() < needed {
            continue;
        }
        let capped: Vec<ObjectId> = elig.iter().copied().take(8).collect();
        let mut combos = Vec::new();
        generate_combinations_capped(&capped, needed, 24, &mut combos);
        if let Some(aobj) = state.objects.get(&aid) {
            combos.sort_by(|c1, c2| {
                let o1 = eval_gang_block(state, c1, aid, aobj);
                let o2 = eval_gang_block(state, c2, aid, aobj);
                o2.kills_attacker
                    .cmp(&o1.kills_attacker)
                    .then_with(|| o1.blockers_lost.cmp(&o2.blockers_lost))
                    .then_with(|| o1.value_lost.cmp(&o2.value_lost))
                    .then_with(|| c1.cmp(c2))
            });
        }
        for combo in combos.into_iter().take(MAX_MENACE_COMBOS_PER_ATTACKER) {
            let mut prop: Vec<(ObjectId, ObjectId)> =
                combo.into_iter().map(|b| (b, aid)).collect();
            prop.sort_unstable();
            proposals.push(prop);
        }
    }

    // 4) Non-menace double-blocks & triple-blocks on big / evasive / killable attackers.
    for &aid in &attackers_by_threat {
        let min_req = block_requirements
            .get(&aid)
            .map_or(1, |r| r.count.max(1) as usize);
        if min_req > 1 {
            continue;
        }
        let Some(aobj) = state.objects.get(&aid) else {
            continue;
        };
        let Some(elig) = eligible_for_attacker.get(&aid) else {
            continue;
        };
        if elig.len() < 2 {
            continue;
        }

        let capped: Vec<ObjectId> = elig.iter().copied().take(8).collect();
        let is_big_or_evasive = eff_power(aobj) >= 3
            || eff_toughness(aobj) >= 3
            || has_evasion(state, aid, aobj)
            || has_double_strike(aobj)
            || has_lifelink(aobj)
            || aobj.is_commander;

        // 2-blocker gang-blocks
        let mut pairs = Vec::new();
        generate_combinations_capped(&capped, 2, 28, &mut pairs);
        let mut ranked_pairs: Vec<(bool, i32, i32, i32, Vec<ObjectId>)> = Vec::new();
        let mut any_pair_kills = false;
        for pair in pairs {
            let out = eval_gang_block(state, &pair, aid, aobj);
            if out.kills_attacker {
                any_pair_kills = true;
            }
            if out.kills_attacker
                || is_big_or_evasive
                || (blockers.len() <= 3 && attackers.len() == 1)
            {
                ranked_pairs.push((
                    out.kills_attacker,
                    -(out.blockers_lost as i32),
                    -out.value_lost,
                    out.dmg_prevented,
                    pair,
                ));
            }
        }
        ranked_pairs.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.4.cmp(&b.4))
        });
        let pair_limit = if blockers.len() <= 4 && attackers.len() <= 2 {
            6
        } else {
            MAX_NON_MENACE_GANG_PER_ATTACKER
        };
        for (_, _, _, _, pair) in ranked_pairs.into_iter().take(pair_limit) {
            let mut prop: Vec<(ObjectId, ObjectId)> =
                pair.into_iter().map(|b| (b, aid)).collect();
            prop.sort_unstable();
            proposals.push(prop);
        }

        // 3-blocker gang-blocks when no 2-blocker pair kills `aid` (or small 1-attacker board).
        if capped.len() >= 3 && (!any_pair_kills || (blockers.len() <= 3 && attackers.len() == 1)) {
            let mut triples = Vec::new();
            generate_combinations_capped(&capped, 3, 28, &mut triples);
            let mut ranked_triples: Vec<(bool, i32, i32, i32, Vec<ObjectId>)> = Vec::new();
            for triple in triples {
                let out = eval_gang_block(state, &triple, aid, aobj);
                if out.kills_attacker || (blockers.len() <= 3 && attackers.len() == 1) {
                    ranked_triples.push((
                        out.kills_attacker,
                        -(out.blockers_lost as i32),
                        -out.value_lost,
                        out.dmg_prevented,
                        triple,
                    ));
                }
            }
            ranked_triples.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| a.4.cmp(&b.4))
            });
            for (_, _, _, _, triple) in ranked_triples.into_iter().take(2) {
                let mut prop: Vec<(ObjectId, ObjectId)> =
                    triple.into_iter().map(|b| (b, aid)).collect();
                prop.sort_unstable();
                proposals.push(prop);
            }
        }
    }

    // 5) Base singletons ranked by tactical value (so even on huge boards the most relevant
    // single blocks survive the 28-candidate cap, while on <= 4x4 boards ALL singletons fit).
    let mut singletons: Vec<(i32, i32, i32, ObjectId, ObjectId)> = Vec::new();
    for (&bid, targets) in &targets_for_blocker {
        for &aid in targets {
            let score = match (state.objects.get(&bid), state.objects.get(&aid)) {
                (Some(bobj), Some(aobj)) => {
                    let out = eval_single_block(state, bid, bobj, aid, aobj);
                    let tier = if out.blocker_survives && out.kills_attacker {
                        3
                    } else if out.profitable {
                        2
                    } else if out.kills_attacker {
                        1
                    } else {
                        0
                    };
                    (tier, attacker_threat_score(state, aid, aobj), out.dmg_prevented)
                }
                _ => (0, 0, 0),
            };
            singletons.push((score.0, score.1, score.2, bid, aid));
        }
    }
    singletons.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });
    for (_, _, _, bid, aid) in singletons {
        proposals.push(vec![(bid, aid)]);
    }

    // 6) Strategy (f): When `valid_blocker_ids.len() <= 4 && num_attackers <= 4`, enumerate
    // bounded 2-blocker & 3-blocker distinct-attacker matchings + gang-block combos up to cap 28.
    if blockers.len() <= 4 && attackers.len() <= 4 && blockers.len() >= 2 && attackers.len() >= 2 {
        let mut combo_proposals: Vec<Vec<(ObjectId, ObjectId)>> = Vec::new();

        // Single-blocker-eligible targets per blocker (for distinct-attacker matchings, exclude
        // menace attackers that require >= 2 blockers on a single slot).
        let single_targets_for = |bid: ObjectId| -> Vec<ObjectId> {
            targets_for_blocker
                .get(&bid)
                .into_iter()
                .flatten()
                .copied()
                .filter(|aid| block_requirements.get(aid).map_or(1, |r| r.count) <= 1)
                .collect()
        };

        // 2-blocker distinct-attacker matchings
        for i in 0..blockers.len() {
            let b1 = blockers[i];
            let t1 = single_targets_for(b1);
            for j in (i + 1)..blockers.len() {
                let b2 = blockers[j];
                let t2 = single_targets_for(b2);
                for &a1 in &t1 {
                    for &a2 in &t2 {
                        if a1 == a2 {
                            continue;
                        }
                        if combo_proposals.len() >= MAX_COMBINATORIAL_SEEDS {
                            break;
                        }
                        let mut p = vec![(b1, a1), (b2, a2)];
                        p.sort_unstable();
                        combo_proposals.push(p);
                    }
                }
            }
        }

        // 3-blocker distinct-attacker matchings
        if blockers.len() >= 3 && attackers.len() >= 3 {
            'triple_match: for i in 0..blockers.len() {
                let b1 = blockers[i];
                let t1 = single_targets_for(b1);
                for j in (i + 1)..blockers.len() {
                    let b2 = blockers[j];
                    let t2 = single_targets_for(b2);
                    for k in (j + 1)..blockers.len() {
                        let b3 = blockers[k];
                        let t3 = single_targets_for(b3);
                        for &a1 in &t1 {
                            for &a2 in &t2 {
                                if a2 == a1 {
                                    continue;
                                }
                                for &a3 in &t3 {
                                    if a3 == a1 || a3 == a2 {
                                        continue;
                                    }
                                    if combo_proposals.len() >= MAX_COMBINATORIAL_SEEDS {
                                        break 'triple_match;
                                    }
                                    let mut p = vec![(b1, a1), (b2, a2), (b3, a3)];
                                    p.sort_unstable();
                                    combo_proposals.push(p);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Gang-block (2 blockers on a1) + single-block (1 blocker on a2) combos
        if blockers.len() >= 3 {
            'gang_plus_one: for &a1 in &attackers_by_threat {
                let min_req1 = block_requirements
                    .get(&a1)
                    .map_or(1, |r| r.count.max(1) as usize);
                if min_req1 > 2 {
                    continue;
                }
                let Some(elig1) = eligible_for_attacker.get(&a1) else {
                    continue;
                };
                if elig1.len() < 2 {
                    continue;
                }
                for p_i in 0..elig1.len() {
                    for p_j in (p_i + 1)..elig1.len() {
                        let b1 = elig1[p_i];
                        let b2 = elig1[p_j];
                        for &b3 in &blockers {
                            if b3 == b1 || b3 == b2 {
                                continue;
                            }
                            for a2 in single_targets_for(b3) {
                                if a2 == a1 {
                                    continue;
                                }
                                if combo_proposals.len() >= MAX_COMBINATORIAL_SEEDS {
                                    break 'gang_plus_one;
                                }
                                let mut p = vec![(b1, a1), (b2, a1), (b3, a2)];
                                p.sort_unstable();
                                combo_proposals.push(p);
                            }
                        }
                    }
                }
            }
        }

        // Rank small-board combinatorial proposals by (kills, damage prevented, -value lost).
        combo_proposals.sort_by(|p1, p2| {
            let s1 = score_blocker_assignment(state, p1);
            let s2 = score_blocker_assignment(state, p2);
            s2.cmp(&s1).then_with(|| p1.cmp(p2))
        });
        proposals.extend(combo_proposals);
    }

    // Complete ALL proposals in one pass through the single engine legality authority.
    let completed =
        complete_blocker_proposals(state, player, &proposals, CombatTaxPosture::Refuse);
    let mut seen: HashSet<Vec<(ObjectId, ObjectId)>> = HashSet::new();
    let mut actions: Vec<CandidateAction> = Vec::new();

    for action in completed {
        if let GameAction::DeclareBlockers { assignments } = action {
            let mut key = assignments;
            key.sort_unstable();
            if seen.insert(key.clone()) {
                actions.push(make_combat_candidate(
                    state,
                    player,
                    TacticalClass::Block,
                    GameAction::DeclareBlockers { assignments: key },
                ));
                if actions.len() >= MAX_BLOCKER_CANDIDATES {
                    break;
                }
            }
        }
    }

    actions.sort_by(|a, b| a.action.cmp_stable(&b.action));
    actions
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use engine::game::combat::{validate_attack_declaration, validate_blockers_for_player};
    use engine::game::engine::apply_interaction_for_simulation;
    use engine::types::ability::{
        AbilityCost, AbilityDefinition, Effect, ManaContribution, ManaProduction,
    };
    use engine::types::identifiers::CardId;
    use engine::types::mana::ManaColor;
    use engine::types::phase::Phase;
    use engine::types::zones::Zone;

    fn add_creature(
        state: &mut GameState,
        card_id: u64,
        owner: PlayerId,
        name: &str,
        power: i32,
        toughness: i32,
        keywords: Vec<Keyword>,
    ) -> ObjectId {
        let id = ObjectId(card_id);
        let mut obj = GameObject::new(id, CardId(card_id), owner, name.to_string(), Zone::Battlefield);
        obj.card_types.core_types.push(CoreType::Creature);
        obj.power = Some(power);
        obj.toughness = Some(toughness);
        obj.summoning_sick = false;
        obj.keywords = keywords;
        state.objects.insert(id, obj);
        state.battlefield.push_back(id);
        id
    }

    fn add_mana_dork(
        state: &mut GameState,
        card_id: u64,
        owner: PlayerId,
        name: &str,
    ) -> ObjectId {
        let id = add_creature(state, card_id, owner, name, 1, 1, vec![]);
        let mut ab = AbilityDefinition::new(
            AbilityKind::Activated,
            Effect::Mana {
                produced: ManaProduction::Fixed {
                    colors: vec![ManaColor::Green],
                    contribution: ManaContribution::Base,
                },
                restrictions: vec![],
                grants: vec![],
                expiry: None,
                target: None,
            },
        );
        ab.cost = Some(AbilityCost::Tap);
        state.objects.get_mut(&id).unwrap().abilities = vec![ab].into();
        id
    }

    fn with_large_stack<F: FnOnce() + Send + 'static>(f: F) {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    fn advance_to_declare_blockers(
        state: &mut GameState,
        attacks: Vec<(ObjectId, AttackTarget)>,
    ) {
        apply_interaction_for_simulation(
            state,
            PlayerId(0),
            PlayerId(0),
            GameAction::DeclareAttackers {
                attacks,
                bands: vec![],
            },
        )
        .expect("declare attackers succeeded");
        // CR 508.2: Both players pass priority in DeclareAttackers before DeclareBlockers opens.
        for _ in 0..4 {
            match state.waiting_for {
                WaitingFor::DeclareBlockers { .. } => break,
                WaitingFor::Priority { player } => {
                    apply_interaction_for_simulation(
                        state,
                        player,
                        player,
                        GameAction::PassPriority,
                    )
                    .expect("priority pass after attackers");
                }
                _ => break,
            }
        }
    }

    #[test]
    fn small_board_attackers_enumerate_full_powerset_and_all_are_engine_legal() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(42);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            let a1 = add_creature(&mut state, 1, PlayerId(0), "Bear A", 2, 2, vec![]);
            let a2 = add_creature(&mut state, 2, PlayerId(0), "Bear B", 3, 2, vec![]);
            let a3 = add_creature(
                &mut state,
                3,
                PlayerId(0),
                "Flyer",
                2,
                2,
                vec![Keyword::Flying],
            );

            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![a1, a2, a3],
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            let cands = enhanced_candidate_actions(&state, PlayerId(0));
            // 3 attackers -> full 2^3 = 8 subsets!
            assert_eq!(
                cands.len(),
                8,
                "expected all 2^3 = 8 attacker subsets, got {}",
                cands.len()
            );

            // Specifically verify partial 2-of-3 subsets exist (missing from base engine generator!).
            let has_pair = |x: ObjectId, y: ObjectId| {
                let mut expected = vec![(x, opp), (y, opp)];
                expected.sort_unstable();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareAttackers { attacks, .. } if *attacks == expected
                    )
                })
            };
            assert!(has_pair(a1, a2), "missing 2-of-3 subset {{a1, a2}}");
            assert!(has_pair(a1, a3), "missing 2-of-3 subset {{a1, a3}}");
            assert!(has_pair(a2, a3), "missing 2-of-3 subset {{a2, a3}}");

            // Every generated candidate must pass engine legality AND simulate cleanly.
            for c in &cands {
                let GameAction::DeclareAttackers { attacks, bands } = &c.action else {
                    panic!("expected DeclareAttackers");
                };
                validate_attack_declaration(&state, attacks, bands)
                    .expect("every generated attacker declaration must be engine-legal");
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(0),
                    PlayerId(0),
                    c.action.clone(),
                )
                .expect("simulation must accept every enhanced attacker candidate");
            }
        });
    }

    #[test]
    fn four_attackers_enumerate_all_sixteen_subsets() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(99);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            let ids: Vec<ObjectId> = (1..=4)
                .map(|i| add_creature(&mut state, i, PlayerId(0), &format!("C{i}"), 2, 2, vec![]))
                .collect();
            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: ids,
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            let cands = enhanced_candidate_actions(&state, PlayerId(0));
            assert_eq!(cands.len(), 16, "expected full 2^4 = 16 attacker subsets");
            for c in &cands {
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(0),
                    PlayerId(0),
                    c.action.clone(),
                )
                .expect("all 16 subsets must be accepted by engine");
            }
        });
    }

    #[test]
    fn large_board_attackers_bounded_and_includes_tactical_subsets() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(77);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            let dork = add_mana_dork(&mut state, 1, PlayerId(0), "Mana Elf");
            let flyer = add_creature(
                &mut state,
                2,
                PlayerId(0),
                "Wind Drake",
                2,
                2,
                vec![Keyword::Flying],
            );
            let big = add_creature(&mut state, 3, PlayerId(0), "Giant", 5, 5, vec![]);
            let deathtouch = add_creature(
                &mut state,
                4,
                PlayerId(0),
                "Viper",
                1,
                2,
                vec![Keyword::Deathtouch],
            );
            let bear1 = add_creature(&mut state, 5, PlayerId(0), "Bear1", 2, 2, vec![]);
            let bear2 = add_creature(&mut state, 6, PlayerId(0), "Bear2", 3, 3, vec![]);
            // Opponent untapped 3/3 blocker
            let _opp_blocker = add_creature(&mut state, 7, PlayerId(1), "Opp Wall", 3, 3, vec![]);

            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![dork, flyer, big, deathtouch, bear1, bear2],
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            let cands = enhanced_candidate_actions(&state, PlayerId(0));
            assert!(
                cands.len() <= MAX_LARGE_ATTACKER_CANDIDATES,
                "expected <= 24 candidates, got {}",
                cands.len()
            );
            assert!(
                cands.len() >= 8,
                "expected rich tactical subsets on 6-attacker board, got {}",
                cands.len()
            );

            let has_subset = |mut subset: Vec<ObjectId>| {
                subset.sort_unstable();
                let expected: Vec<(ObjectId, AttackTarget)> =
                    subset.into_iter().map(|id| (id, opp)).collect();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareAttackers { attacks, .. } if *attacks == expected
                    )
                })
            };

            // Empty, alpha-strike, all-non-mana-dorks, all-evasive, safe/profitable all present.
            assert!(has_subset(vec![]), "missing empty attack");
            assert!(
                has_subset(vec![dork, flyer, big, deathtouch, bear1, bear2]),
                "missing alpha strike"
            );
            assert!(
                has_subset(vec![flyer, big, deathtouch, bear1, bear2]),
                "missing all-non-mana-dorks subset"
            );
            assert!(has_subset(vec![flyer]), "missing all-evasive subset");
            assert!(
                has_subset(vec![flyer, big, deathtouch]),
                "missing safe/profitable attackers subset"
            );

            for c in &cands {
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(0),
                    PlayerId(0),
                    c.action.clone(),
                )
                .expect("every large-board attacker candidate must be engine-legal");
            }
        });
    }

    #[test]
    fn blockers_include_simultaneous_multi_attacker_block_and_non_menace_double_block() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(123);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            // P0 attacks with a big 4/4 (non-menace) and a 2/2.
            let big_atk = add_creature(&mut state, 10, PlayerId(0), "Big Beast", 4, 4, vec![]);
            let small_atk = add_creature(&mut state, 11, PlayerId(0), "Small Bear", 2, 2, vec![]);
            // P1 defends with two 2/2 creatures (together they can double-block and kill the 4/4,
            // OR simultaneously block BOTH attackers!).
            let b1 = add_creature(&mut state, 20, PlayerId(1), "Defender A", 2, 2, vec![]);
            let b2 = add_creature(&mut state, 21, PlayerId(1), "Defender B", 2, 2, vec![]);

            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![big_atk, small_atk],
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            // Drive real engine DeclareAttackers -> Priority -> DeclareBlockers transition!
            advance_to_declare_blockers(&mut state, vec![(big_atk, opp), (small_atk, opp)]);

            assert!(
                matches!(state.waiting_for, WaitingFor::DeclareBlockers { player, .. } if player == PlayerId(1)),
                "expected WaitingFor::DeclareBlockers for P1, got {:?}",
                state.waiting_for
            );

            let cands = enhanced_candidate_actions(&state, PlayerId(1));
            assert!(
                cands.len() <= MAX_BLOCKER_CANDIDATES,
                "blocker candidates must be bounded <= 28"
            );

            let has_block = |mut pairs: Vec<(ObjectId, ObjectId)>| {
                pairs.sort_unstable();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareBlockers { assignments } if *assignments == pairs
                    )
                })
            };

            // 1) Empty & singles preserved
            assert!(has_block(vec![]), "missing empty block");
            assert!(has_block(vec![(b1, big_atk)]), "missing single b1->big");
            assert!(has_block(vec![(b2, small_atk)]), "missing single b2->small");

            // 2) Simultaneous 2-blocker multi-attacker blocking (blocking BOTH attackers at once!)
            assert!(
                has_block(vec![(b1, big_atk), (b2, small_atk)]),
                "missing simultaneous multi-attacker block (b1->big, b2->small)"
            );
            assert!(
                has_block(vec![(b1, small_atk), (b2, big_atk)]),
                "missing simultaneous multi-attacker block (b1->small, b2->big)"
            );

            // 3) 2-on-1 double-block on the non-menace 4/4 big creature!
            assert!(
                has_block(vec![(b1, big_atk), (b2, big_atk)]),
                "missing 2-on-1 double-block on non-menace 4/4 creature"
            );

            // 4) Every single returned candidate is 100% engine-legal!
            for c in &cands {
                let GameAction::DeclareBlockers { assignments } = &c.action else {
                    panic!("expected DeclareBlockers");
                };
                validate_blockers_for_player(&state, PlayerId(1), assignments)
                    .expect("every generated blocker declaration must be engine-legal");
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(1),
                    PlayerId(1),
                    c.action.clone(),
                )
                .expect("simulation must accept every enhanced blocker candidate");
            }
        });
    }

    #[test]
    fn blockers_include_profitable_only_and_non_mana_dork_multi_blocks() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(321);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            // P0 attacks with a 5/5 (cannot be profitably blocked by 1/1 or 3/3 alone) and a 2/2.
            let big_atk = add_creature(&mut state, 30, PlayerId(0), "Wurm", 5, 5, vec![]);
            let small_atk = add_creature(&mut state, 31, PlayerId(0), "Grizzly", 2, 2, vec![]);

            // P1 defends with a 3/3 combat body (profitably eats the 2/2!) and a 1/1 mana dork.
            let body = add_creature(&mut state, 40, PlayerId(1), "Centaur", 3, 3, vec![]);
            let dork = add_mana_dork(&mut state, 41, PlayerId(1), "Elf Dork");

            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![big_atk, small_atk],
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            advance_to_declare_blockers(&mut state, vec![(big_atk, opp), (small_atk, opp)]);
            assert!(matches!(
                state.waiting_for,
                WaitingFor::DeclareBlockers { player, .. } if player == PlayerId(1)
            ));

            let cands = enhanced_candidate_actions(&state, PlayerId(1));
            let has_block = |mut pairs: Vec<(ObjectId, ObjectId)>| {
                pairs.sort_unstable();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareBlockers { assignments } if *assignments == pairs
                    )
                })
            };

            // Profitable eat (3/3 eats 2/2 without chumping dork)
            assert!(has_block(vec![(body, small_atk)]));
            // Full multi-block (chump 5/5 with dork + eat 2/2 with 3/3)
            assert!(has_block(vec![(dork, big_atk), (body, small_atk)]));

            for c in &cands {
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(1),
                    PlayerId(1),
                    c.action.clone(),
                )
                .expect("every blocker candidate must be engine-legal");
            }
        });
    }

    #[test]
    fn non_owner_returns_empty_on_combat_prompts() {
        let mut state = GameState::new_two_player(55);
        state.active_player = PlayerId(0);
        state.phase = Phase::DeclareAttackers;
        let a1 = add_creature(&mut state, 1, PlayerId(0), "Bear", 2, 2, vec![]);
        state.waiting_for = WaitingFor::DeclareAttackers {
            player: PlayerId(0),
            valid_attacker_ids: vec![a1],
            valid_attack_targets: vec![AttackTarget::Player(PlayerId(1))],
            valid_attack_targets_by_attacker: None,
            attacker_constraints: Default::default(),
        };

        assert!(enhanced_candidate_actions(&state, PlayerId(1)).is_empty());
        assert_eq!(enhanced_candidate_actions(&state, PlayerId(0)).len(), 2);
    }

    #[test]
    fn attackers_include_planeswalker_lethal_kill_and_split_attack() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(2026);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            let a1 = add_creature(&mut state, 1, PlayerId(0), "Bear 1", 2, 2, vec![]);
            let a2 = add_creature(&mut state, 2, PlayerId(0), "Bear 2", 2, 2, vec![]);
            let a3 = add_creature(&mut state, 3, PlayerId(0), "Knight", 3, 3, vec![]);

            // Opponent planeswalker with loyalty 3
            let pw_id = ObjectId(50);
            let mut pw = GameObject::new(
                pw_id,
                CardId(50),
                PlayerId(1),
                "Enemy Walker".to_string(),
                Zone::Battlefield,
            );
            pw.card_types.core_types.push(CoreType::Planeswalker);
            pw.loyalty = Some(3);
            state.objects.insert(pw_id, pw);
            state.battlefield.push_back(pw_id);

            let opp = AttackTarget::Player(PlayerId(1));
            let pw_t = AttackTarget::Planeswalker(pw_id);
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![a1, a2, a3],
                valid_attack_targets: vec![opp, pw_t],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            let cands = enhanced_candidate_actions(&state, PlayerId(0));
            let has_plan = |mut expected: Vec<(ObjectId, AttackTarget)>| {
                expected.sort_unstable();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareAttackers { attacks, .. } if *attacks == expected
                    )
                })
            };

            // Exact lethal kill on PW with 3/3 alone, AND split attack (3/3 -> PW, Bears -> Player)!
            assert!(
                has_plan(vec![(a3, pw_t)]),
                "missing exact lethal planeswalker attack"
            );
            assert!(
                has_plan(vec![(a1, opp), (a2, opp), (a3, pw_t)]),
                "missing split attack (lethal at PW + remaining at opponent)"
            );

            for c in &cands {
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(0),
                    PlayerId(0),
                    c.action.clone(),
                )
                .expect("every planeswalker split attack must be engine-legal");
            }
        });
    }

    #[test]
    fn blockers_include_triple_block_menace_gang_and_gang_plus_single_combo() {
        with_large_stack(|| {
            let mut state = GameState::new_two_player(2027);
            state.active_player = PlayerId(0);
            state.phase = Phase::DeclareAttackers;

            // P0 attacks with a 6/6 non-menace Giant AND a 3/3 Menace creature.
            let giant = add_creature(&mut state, 10, PlayerId(0), "Giant", 6, 6, vec![]);
            let menace = add_creature(
                &mut state,
                11,
                PlayerId(0),
                "Menace Stalker",
                3,
                3,
                vec![Keyword::Menace],
            );

            // P1 defends with three 2/2 creatures:
            // - All 3 can triple-block & kill the 6/6!
            // - 2 can gang-block the Menace 3/3 AND the 3rd can chump the 6/6 simultaneously!
            let b1 = add_creature(&mut state, 20, PlayerId(1), "Guard 1", 2, 2, vec![]);
            let b2 = add_creature(&mut state, 21, PlayerId(1), "Guard 2", 2, 2, vec![]);
            let b3 = add_creature(&mut state, 22, PlayerId(1), "Guard 3", 2, 2, vec![]);

            let opp = AttackTarget::Player(PlayerId(1));
            state.waiting_for = WaitingFor::DeclareAttackers {
                player: PlayerId(0),
                valid_attacker_ids: vec![giant, menace],
                valid_attack_targets: vec![opp],
                valid_attack_targets_by_attacker: None,
                attacker_constraints: Default::default(),
            };

            advance_to_declare_blockers(&mut state, vec![(giant, opp), (menace, opp)]);
            assert!(matches!(
                state.waiting_for,
                WaitingFor::DeclareBlockers { player, .. } if player == PlayerId(1)
            ));

            let cands = enhanced_candidate_actions(&state, PlayerId(1));
            assert!(cands.len() <= MAX_BLOCKER_CANDIDATES);

            let has_block = |mut pairs: Vec<(ObjectId, ObjectId)>| {
                pairs.sort_unstable();
                cands.iter().any(|c| {
                    matches!(
                        &c.action,
                        GameAction::DeclareBlockers { assignments } if *assignments == pairs
                    )
                })
            };

            // 1) Triple-block killing the 6/6 non-menace Giant!
            assert!(
                has_block(vec![(b1, giant), (b2, giant), (b3, giant)]),
                "missing 3-on-1 triple-block killing the 6/6 Giant"
            );
            // 2) Menace 2-on-1 gang-block on the 3/3 Menace creature!
            assert!(
                has_block(vec![(b1, menace), (b2, menace)]),
                "missing 2-on-1 menace gang-block"
            );
            // 3) Gang-block (2 on one attacker) + single-block (1 on the other attacker)!
            let has_gang_plus_single = cands.iter().any(|c| {
                let GameAction::DeclareBlockers { assignments } = &c.action else {
                    return false;
                };
                assignments.len() == 3
                    && assignments.iter().any(|&(_, a)| a == giant)
                    && assignments.iter().any(|&(_, a)| a == menace)
            });
            assert!(
                has_gang_plus_single,
                "missing gang-block + single-block simultaneous combo"
            );

            // 4) ZERO illegal single-blocks on the menace creature, and 100% engine legality!
            for c in &cands {
                let GameAction::DeclareBlockers { assignments } = &c.action else {
                    panic!("expected DeclareBlockers");
                };
                validate_blockers_for_player(&state, PlayerId(1), assignments)
                    .expect("every blocker candidate must pass validate_blockers_for_player");
                let mut sim = state.clone();
                apply_interaction_for_simulation(
                    &mut sim,
                    PlayerId(1),
                    PlayerId(1),
                    c.action.clone(),
                )
                .expect("simulation must accept every blocker candidate");
            }
        });
    }

    fn make_raw_candidate(player: PlayerId, action: GameAction) -> CandidateAction {
        CandidateAction {
            action,
            metadata: ActionMetadata {
                semantic_owner: Some(player),
                actor: Some(player),
                tactical_class: TacticalClass::Pass,
            },
        }
    }

    fn add_hand_sorcery(
        state: &mut GameState,
        card_id: u64,
        owner: PlayerId,
        name: &str,
        effect: Effect,
    ) -> ObjectId {
        let id = ObjectId(card_id);
        let mut obj = GameObject::new(id, CardId(card_id), owner, name.to_string(), Zone::Hand);
        obj.card_types.core_types.push(CoreType::Sorcery);
        obj.mana_cost = engine::types::mana::ManaCost::zero();
        obj.abilities = vec![AbilityDefinition::new(AbilityKind::Spell, effect)].into();
        state.objects.insert(id, obj);
        state.players[owner.0 as usize].hand.push_back(id);
        id
    }

    #[test]
    fn prune_redundant_ui_undo_actions_drops_ui_undo_when_forward_move_exists() {
        use engine::types::ability::TargetRef;

        let p0 = PlayerId(0);
        let input = vec![
            make_raw_candidate(p0, GameAction::CancelCast),
            make_raw_candidate(
                p0,
                GameAction::ChooseTarget {
                    target: Some(TargetRef::Object(ObjectId(10))),
                },
            ),
            make_raw_candidate(p0, GameAction::BackToManaPayment),
            make_raw_candidate(p0, GameAction::ChooseTarget { target: None }),
            make_raw_candidate(p0, GameAction::DecideOptionalCost { index: 1 }),
            make_raw_candidate(p0, GameAction::DecideOptionalEffect { accept: false }),
            make_raw_candidate(p0, GameAction::PayUnlessCost { pay: false }),
            make_raw_candidate(p0, GameAction::PayCombatTax { accept: false }),
            make_raw_candidate(p0, GameAction::RespondToSpliceOffer { card: None }),
            make_raw_candidate(p0, GameAction::CancelAutoPass),
            make_raw_candidate(p0, GameAction::PassPriority),
        ];

        let pruned = prune_redundant_ui_undo_actions(input);
        let actions: Vec<GameAction> = pruned.into_iter().map(|c| c.action).collect();
        assert_eq!(
            actions,
            vec![
                GameAction::ChooseTarget {
                    target: Some(TargetRef::Object(ObjectId(10))),
                },
                GameAction::ChooseTarget { target: None },
                GameAction::DecideOptionalCost { index: 1 },
                GameAction::DecideOptionalEffect { accept: false },
                GameAction::PayUnlessCost { pay: false },
                GameAction::PayCombatTax { accept: false },
                GameAction::RespondToSpliceOffer { card: None },
                GameAction::PassPriority,
            ],
            "must prune only UI-undo actions while preserving genuine declines and exact order"
        );
    }

    #[test]
    fn prune_redundant_ui_undo_actions_preserves_sole_undo_fallback_and_empty() {
        let p0 = PlayerId(0);

        assert!(prune_redundant_ui_undo_actions(Vec::new()).is_empty());

        for solo in [
            GameAction::CancelCast,
            GameAction::BackToManaPayment,
            GameAction::CancelAutoPass,
        ] {
            let out = prune_redundant_ui_undo_actions(vec![make_raw_candidate(p0, solo.clone())]);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].action, solo);
        }

        // If every candidate is a UI-undo action, preserve them untouched rather than returning empty.
        let undo_only = vec![
            make_raw_candidate(p0, GameAction::BackToManaPayment),
            make_raw_candidate(p0, GameAction::CancelCast),
        ];
        let out = prune_redundant_ui_undo_actions(undo_only);
        assert_eq!(
            out.into_iter().map(|c| c.action).collect::<Vec<_>>(),
            vec![GameAction::BackToManaPayment, GameAction::CancelCast]
        );
    }

    #[test]
    fn enhanced_candidate_actions_prunes_redundant_cancel_and_preserves_dead_end_fallback() {
        use engine::game::mana_sources::activatable_mana_source_selections;
        use engine::types::ability::{
            AdditionalCost, AdditionalCostRepeatability, QuantityExpr, TargetFilter, TargetRef,
            TypedFilter,
        };
        use engine::types::game_state::CastPaymentMode;
        use engine::types::mana::{ManaCost, ManaCostShard};

        with_large_stack(|| {
            // (a) Real cast -> WaitingFor::TargetSelection with 2 legal targets prunes CancelCast.
            let mut state = GameState::new_two_player(7001);
            state.active_player = PlayerId(0);
            state.phase = Phase::PreCombatMain;
            state.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };
            let t1 = add_creature(&mut state, 101, PlayerId(1), "Bear A", 2, 2, vec![]);
            let t2 = add_creature(&mut state, 102, PlayerId(1), "Bear B", 3, 3, vec![]);
            let destroy_creature = Effect::Destroy {
                target: TargetFilter::Typed(TypedFilter::creature()),
                cant_regenerate: false,
            };
            let spell_id = add_hand_sorcery(
                &mut state,
                100,
                PlayerId(0),
                "Test Removal",
                destroy_creature.clone(),
            );
            apply_interaction_for_simulation(
                &mut state,
                PlayerId(0),
                PlayerId(0),
                GameAction::CastSpell {
                    object_id: spell_id,
                    card_id: CardId(100),
                    targets: Vec::new(),
                    payment_mode: CastPaymentMode::Auto,
                },
            )
            .expect("casting targeted sorcery should enter TargetSelection");
            assert!(
                matches!(state.waiting_for, WaitingFor::TargetSelection { .. }),
                "expected TargetSelection, got {:?}",
                state.waiting_for
            );

            let raw_target = validated_candidate_actions_for_semantic_owner(&state, PlayerId(0));
            assert!(
                raw_target
                    .iter()
                    .any(|c| matches!(c.action, GameAction::CancelCast)),
                "sanity: raw engine target selection emits CancelCast"
            );
            let enhanced_target = enhanced_candidate_actions(&state, PlayerId(0));
            assert_eq!(
                enhanced_target.len(),
                2,
                "expected 2 legal targets without CancelCast, got {:?}",
                enhanced_target
                    .iter()
                    .map(|c| &c.action)
                    .collect::<Vec<_>>()
            );
            assert!(
                enhanced_target
                    .iter()
                    .all(|c| !is_redundant_ui_undo_action(&c.action)),
                "enhanced_candidate_actions must prune CancelCast when legal targets exist"
            );
            assert!(enhanced_target.iter().any(|c| {
                c.action
                    == GameAction::ChooseTarget {
                        target: Some(TargetRef::Object(t1)),
                    }
            }));
            assert!(enhanced_target.iter().any(|c| {
                c.action
                    == GameAction::ChooseTarget {
                        target: Some(TargetRef::Object(t2)),
                    }
            }));

            // Optional target slot: must keep ChooseTarget { target: None } while pruning CancelCast.
            let mut opt_state = GameState::new_two_player(7011);
            opt_state.active_player = PlayerId(0);
            opt_state.phase = Phase::PreCombatMain;
            opt_state.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };
            let ot1 = add_creature(&mut opt_state, 111, PlayerId(1), "Bear Opt", 2, 2, vec![]);
            let opt_spell_id = add_hand_sorcery(
                &mut opt_state,
                110,
                PlayerId(0),
                "Optional Removal",
                destroy_creature,
            );
            {
                let mut ab =
                    AbilityDefinition::new(AbilityKind::Spell, (*opt_state.objects[&opt_spell_id].abilities[0].effect).clone());
                ab.optional_targeting = true;
                opt_state.objects.get_mut(&opt_spell_id).unwrap().abilities = vec![ab].into();
            }
            apply_interaction_for_simulation(
                &mut opt_state,
                PlayerId(0),
                PlayerId(0),
                GameAction::CastSpell {
                    object_id: opt_spell_id,
                    card_id: CardId(110),
                    targets: Vec::new(),
                    payment_mode: CastPaymentMode::Auto,
                },
            )
            .expect("casting optional-target sorcery should enter TargetSelection");
            assert!(matches!(
                opt_state.waiting_for,
                WaitingFor::TargetSelection { .. }
            ));
            let opt_cands = enhanced_candidate_actions(&opt_state, PlayerId(0));
            assert!(
                opt_cands
                    .iter()
                    .all(|c| !matches!(c.action, GameAction::CancelCast)),
                "optional TargetSelection must prune CancelCast"
            );
            assert!(
                opt_cands
                    .iter()
                    .any(|c| c.action == GameAction::ChooseTarget { target: None }),
                "optional TargetSelection must preserve ChooseTarget {{ target: None }}"
            );
            assert!(opt_cands.iter().any(|c| {
                c.action
                    == GameAction::ChooseTarget {
                        target: Some(TargetRef::Object(ot1)),
                    }
            }));

            // (b) TargetSelection with 0 legal targets (non-optional) preserves sole CancelCast fallback.
            let mut empty_target_state = state.clone();
            if let WaitingFor::TargetSelection {
                target_slots,
                selection,
                ..
            } = &mut empty_target_state.waiting_for
            {
                target_slots[0].legal_targets.clear();
                target_slots[0].optional = false;
                selection.current_legal_targets.clear();
            }
            let dead_end_cands = enhanced_candidate_actions(&empty_target_state, PlayerId(0));
            assert_eq!(
                dead_end_cands
                    .iter()
                    .map(|c| &c.action)
                    .collect::<Vec<_>>(),
                vec![&GameAction::CancelCast],
                "0-target dead-end must preserve sole CancelCast exit"
            );

            // (c) Real cast -> WaitingFor::OptionalCostChoice preserves pay (index 0) and
            //     decline (index 1) without CancelCast.
            let mut opt_cost_state = GameState::new_two_player(7002);
            opt_cost_state.active_player = PlayerId(0);
            opt_cost_state.phase = Phase::PreCombatMain;
            opt_cost_state.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };
            let opt_spell = add_hand_sorcery(
                &mut opt_cost_state,
                200,
                PlayerId(0),
                "Optional Cost Spell",
                Effect::NoOp,
            );
            opt_cost_state
                .objects
                .get_mut(&opt_spell)
                .unwrap()
                .additional_cost = Some(AdditionalCost::Optional {
                cost: AbilityCost::PayLife {
                    amount: QuantityExpr::Fixed { value: 2 },
                },
                printed_additional_cost_ordinal: None,
                repeatability: AdditionalCostRepeatability::Once,
            });
            apply_interaction_for_simulation(
                &mut opt_cost_state,
                PlayerId(0),
                PlayerId(0),
                GameAction::CastSpell {
                    object_id: opt_spell,
                    card_id: CardId(200),
                    targets: Vec::new(),
                    payment_mode: CastPaymentMode::Auto,
                },
            )
            .expect("casting optional-cost sorcery should enter OptionalCostChoice");
            assert!(
                matches!(
                    opt_cost_state.waiting_for,
                    WaitingFor::OptionalCostChoice { .. }
                ),
                "expected OptionalCostChoice, got {:?}",
                opt_cost_state.waiting_for
            );
            let raw_opt_cost =
                validated_candidate_actions_for_semantic_owner(&opt_cost_state, PlayerId(0));
            assert!(
                raw_opt_cost
                    .iter()
                    .any(|c| matches!(c.action, GameAction::CancelCast)),
                "sanity: raw engine OptionalCostChoice emits CancelCast"
            );
            let enhanced_opt_cost = enhanced_candidate_actions(&opt_cost_state, PlayerId(0));
            assert_eq!(
                enhanced_opt_cost
                    .iter()
                    .map(|c| &c.action)
                    .collect::<Vec<_>>(),
                vec![
                    &GameAction::DecideOptionalCost { index: 0 },
                    &GameAction::DecideOptionalCost { index: 1 },
                ],
                "OptionalCostChoice must retain pay/decline options and prune CancelCast"
            );

            // (d) ManaSourceSelection prunes BackToManaPayment when ActivateManaSource exists
            //     and preserves sole BackToManaPayment when options is empty.
            let mut mana_state = GameState::new_two_player(7003);
            mana_state.active_player = PlayerId(0);
            mana_state.phase = Phase::PreCombatMain;
            mana_state.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };
            let _dork = add_mana_dork(&mut mana_state, 301, PlayerId(0), "Mana Elf");
            let mana_spell = add_hand_sorcery(
                &mut mana_state,
                300,
                PlayerId(0),
                "Mana Prompt Spell",
                Effect::NoOp,
            );
            mana_state
                .objects
                .get_mut(&mana_spell)
                .unwrap()
                .mana_cost = ManaCost::Cost {
                shards: vec![ManaCostShard::Green],
                generic: 0,
            };
            apply_interaction_for_simulation(
                &mut mana_state,
                PlayerId(0),
                PlayerId(0),
                GameAction::CastSpell {
                    object_id: mana_spell,
                    card_id: CardId(300),
                    targets: Vec::new(),
                    payment_mode: CastPaymentMode::Manual,
                },
            )
            .expect("manual-payment cast should enter ManaPayment");
            assert!(
                matches!(mana_state.waiting_for, WaitingFor::ManaPayment { .. }),
                "expected ManaPayment, got {:?}",
                mana_state.waiting_for
            );
            let live_opts = activatable_mana_source_selections(&mana_state, PlayerId(0));
            assert!(!live_opts.is_empty(), "mana dork must expose live selection");

            mana_state.waiting_for = WaitingFor::ManaSourceSelection {
                player: PlayerId(0),
                options: live_opts,
                convoke_mode: None,
            };
            let raw_mana = validated_candidate_actions_for_semantic_owner(&mana_state, PlayerId(0));
            assert!(
                raw_mana
                    .iter()
                    .any(|c| matches!(c.action, GameAction::BackToManaPayment)),
                "sanity: raw engine ManaSourceSelection emits BackToManaPayment"
            );
            let enhanced_mana = enhanced_candidate_actions(&mana_state, PlayerId(0));
            assert!(!enhanced_mana.is_empty());
            assert!(
                enhanced_mana
                    .iter()
                    .all(|c| matches!(c.action, GameAction::ActivateManaSource { .. })),
                "ManaSourceSelection with live options must prune BackToManaPayment"
            );

            let mut empty_mana_state = mana_state.clone();
            empty_mana_state.waiting_for = WaitingFor::ManaSourceSelection {
                player: PlayerId(0),
                options: Vec::new(),
                convoke_mode: None,
            };
            let empty_mana_cands = enhanced_candidate_actions(&empty_mana_state, PlayerId(0));
            assert_eq!(
                empty_mana_cands
                    .iter()
                    .map(|c| &c.action)
                    .collect::<Vec<_>>(),
                vec![&GameAction::BackToManaPayment],
                "empty ManaSourceSelection must preserve sole BackToManaPayment exit"
            );
        });
    }

    #[test]
    fn pruned_multi_action_and_sole_cancel_fallback_are_loop_guard_safe() {
        use crate::selfplay::{
            sample_stochastic_with_loop_guard, select_greedy_with_loop_guard, GreedyLoopGuard,
            DEFAULT_LOOP_GUARD_MAX_REPEATS,
        };
        use engine::types::ability::{TargetFilter, TypedFilter};
        use engine::types::game_state::CastPaymentMode;
        use rand::SeedableRng;
        use rand_chacha::ChaCha20Rng;

        with_large_stack(|| {
            let mut state = GameState::new_two_player(7004);
            state.active_player = PlayerId(0);
            state.phase = Phase::PreCombatMain;
            state.waiting_for = WaitingFor::Priority {
                player: PlayerId(0),
            };
            let _t1 = add_creature(&mut state, 401, PlayerId(1), "Target 1", 2, 2, vec![]);
            let _t2 = add_creature(&mut state, 402, PlayerId(1), "Target 2", 3, 3, vec![]);
            let destroy_creature = Effect::Destroy {
                target: TargetFilter::Typed(TypedFilter::creature()),
                cant_regenerate: false,
            };
            let spell_id = add_hand_sorcery(
                &mut state,
                400,
                PlayerId(0),
                "Loop Test Spell",
                destroy_creature,
            );
            apply_interaction_for_simulation(
                &mut state,
                PlayerId(0),
                PlayerId(0),
                GameAction::CastSpell {
                    object_id: spell_id,
                    card_id: CardId(400),
                    targets: Vec::new(),
                    payment_mode: CastPaymentMode::Auto,
                },
            )
            .expect("casting targeted sorcery should enter TargetSelection");
            assert!(matches!(state.waiting_for, WaitingFor::TargetSelection { .. }));

            let cands = enhanced_candidate_actions(&state, PlayerId(0));
            assert_eq!(cands.len(), 2);
            assert!(cands
                .iter()
                .all(|c| !matches!(c.action, GameAction::CancelCast)));

            // GreedyLoopGuard still masks a repeatedly selected target and escapes cleanly to the other.
            let mut guard = GreedyLoopGuard::new();
            let logits = [5.0f32, 1.0];
            for _ in 0..DEFAULT_LOOP_GUARD_MAX_REPEATS {
                let (idx, masked) = select_greedy_with_loop_guard(
                    &logits,
                    &cands,
                    &state,
                    &guard,
                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                );
                assert_eq!(idx, 0);
                assert!(!masked);
                guard.record_action(&state, &cands[idx].action);
            }
            let (esc_idx, esc_masked) = select_greedy_with_loop_guard(
                &logits,
                &cands,
                &state,
                &guard,
                DEFAULT_LOOP_GUARD_MAX_REPEATS,
            );
            assert_eq!(
                esc_idx, 1,
                "loop guard must escape to second non-cancel target"
            );
            assert!(esc_masked);

            // Sole CancelCast dead-end fallback also stays safe under repeated GreedyLoopGuard visits.
            let mut dead_end = state.clone();
            if let WaitingFor::TargetSelection {
                target_slots,
                selection,
                ..
            } = &mut dead_end.waiting_for
            {
                target_slots[0].legal_targets.clear();
                target_slots[0].optional = false;
                selection.current_legal_targets.clear();
            }
            let solo_cands = enhanced_candidate_actions(&dead_end, PlayerId(0));
            assert_eq!(solo_cands.len(), 1);
            assert_eq!(solo_cands[0].action, GameAction::CancelCast);

            let mut solo_guard = GreedyLoopGuard::new();
            let mut rng = ChaCha20Rng::seed_from_u64(99);
            for _ in 0..(DEFAULT_LOOP_GUARD_MAX_REPEATS + 2) {
                let (g_idx, _) = select_greedy_with_loop_guard(
                    &[0.0],
                    &solo_cands,
                    &dead_end,
                    &solo_guard,
                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                );
                assert_eq!(g_idx, 0);
                let (s_idx, probs, _) = sample_stochastic_with_loop_guard(
                    &[0.0],
                    0.5,
                    0.15,
                    &solo_cands,
                    &dead_end,
                    &solo_guard,
                    DEFAULT_LOOP_GUARD_MAX_REPEATS,
                    &mut rng,
                );
                assert_eq!(s_idx, 0);
                assert!((probs[0] - 1.0).abs() < 1e-6);
                solo_guard.record_action(&dead_end, &solo_cands[0].action);
            }
        });
    }

    #[test]
    fn cap_oversized_choice_candidates_preserves_endpoints_and_never_caps_priority() {
        let mk = |n: usize| -> Vec<CandidateAction> {
            (0..n)
                .map(|i| {
                    make_raw_candidate(
                        PlayerId(0),
                        GameAction::SelectCards {
                            cards: vec![ObjectId(i as u64)],
                        },
                    )
                })
                .collect()
        };

        // 1. Oversized non-priority choice (e.g. 2048 SearchChoice subsets) -> capped to 64 keeping 0 and 2047
        let choice_wf = WaitingFor::DiscardToHandSize {
            player: PlayerId(0),
            count: 1,
            cards: vec![],
        };
        let capped = cap_oversized_choice_candidates(&choice_wf, mk(2048));
        assert_eq!(capped.len(), MAX_NON_PRIORITY_CHOICE_CANDIDATES);
        assert_eq!(
            capped.first().unwrap().action,
            GameAction::SelectCards { cards: vec![ObjectId(0)] }
        );
        assert_eq!(
            capped.last().unwrap().action,
            GameAction::SelectCards { cards: vec![ObjectId(2047)] }
        );

        // 2. Normal <= 64 choice -> exact no-op
        let small = cap_oversized_choice_candidates(&choice_wf, mk(64));
        assert_eq!(small.len(), 64);

        // 3. Priority -> NEVER capped even if > 64
        let pri_wf = WaitingFor::Priority { player: PlayerId(0) };
        let pri = cap_oversized_choice_candidates(&pri_wf, mk(100));
        assert_eq!(pri.len(), 100);
    }
}
