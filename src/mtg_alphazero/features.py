"""Shared state, per-opponent, and action feature definitions aligned with EdhFeatures.java & rust/phase_az/src/features.rs.

V10.1 Full Objective Observability (same tensor dimensions: GLOBAL=52, OPP=30, ENTITY=82, DECK=56, ACTION=62):
- Strictly zero hidden-information leakage: `WaitingFor` revealed prompt/library cards enter `entities[]`
  ONLY when the acting decision-maker equals `perspective` (marked with `e[19]=1.0`, `e[23]=1.0`).
- Pure objective rules-AST/keyword signals ONLY (zero subjective heuristics, zero hardcoded card-name checks).
"""

from __future__ import annotations

# Indices 0..23 remain identical to V1 for backward compatibility with alphazero_mlp_v1 checkpoints
STATE_FEATURES: tuple[str, ...] = (
    "turn_norm",
    "is_own_turn",
    "phase_main1",
    "phase_combat",
    "phase_main2",
    "stack_size",
    "own_life",
    "min_opp_life",
    "max_opp_life",
    "alive_opponents",
    "own_hand_size",
    "own_lands_total",
    "own_lands_untapped",
    "own_land_played",
    "own_creatures_cnt",
    "own_power_total",
    "own_toughness_total",
    "own_nonland_noncreature",
    "opp_creatures_total",
    "opp_power_total",
    "max_opp_power",
    "commander_on_board",
    "commander_in_command",
    "own_graveyard_size",
)

# V3 extended global/self state (28 dims): V1 0..23 + 4 EDH resource/commander/surface globals
GLOBAL_FEATURES: tuple[str, ...] = STATE_FEATURES + (
    "own_nonland_mana_untapped",
    "own_commander_tax_norm",
    "own_max_cmd_dmg_taken",
    "surface_code",
)

# V3 per-opponent visible slot features (3 slots x 16 dims, relative turn order: next, across, prev)
OPP_FEATURES: tuple[str, ...] = (
    "is_alive",
    "rel_seat_pos",
    "is_active_turn",
    "opp_life_norm",
    "opp_hand_size_norm",
    "opp_lands_total_norm",
    "opp_lands_untapped_norm",
    "opp_nonland_mana_untapped",
    "opp_creatures_cnt_norm",
    "opp_power_total_norm",
    "opp_toughness_total_norm",
    "opp_nonland_noncreature_norm",
    "opp_commander_on_board",
    "opp_cmd_dmg_to_me_norm",
    "my_cmd_dmg_to_opp_norm",
    "opp_graveyard_size_norm",
)

ACTION_FEATURES: tuple[str, ...] = (
    # Indices 0..24 match the legacy 25-param StudyDriver + StudyCombat contract
    "native",
    "pass",
    "land",
    "creature",
    "other_permanent",
    "mana_value",
    "commander",
    "equip",
    "draw",
    "opponent_turn",
    "stack",
    "harm_enemy",
    "help_own",
    "threat",
    "kills",
    "low_life",
    "native_combat",
    "empty_combat",
    "attacking_power",
    "attacker_exposure",
    "unblockable_power",
    "defender_low_life",
    "unblockable_lethal",
    "blocked_power",
    "blocker_exposure",
    # Indices 25..31: V1 enriched land color/tapped & spell category features
    "land_enters_tapped",
    "land_color_count",
    "land_fixes_missing_color",
    "land_matches_hand_pips",
    "spell_is_instant_or_sorcery",
    "spell_is_ramp_or_mana",
    "surface_is_combat",
    # Indices 32..39: V3 activated/sacrifice/mass/counterspell/threat/de-delegation features
    "is_activated_ability",
    "has_sacrifice_cost",
    "sac_is_token_or_dying_blocker",
    "is_board_wipe_or_mass_effect",
    "is_counterspell",
    "land_enters_tapped_conditional",  # V10.1 (phase_az): deterministic non-zero candidate tie-breaker for fallback/collisions
    "target_owner_is_threat_leader",
    "avoidable_delegate",  # V10.1 (phase_az): `action_is_instant_speed` (1.0 for Instant/Flash/instant-speed abilities & special actions)
    # Indices 40..43: V4 extensions (combat: tactical plan/lethal; priority: stack high-threat / targets-self-or-wipe)
    "target_is_graveyard_or_exile",
    "x_cost_norm",  # V10.1 (phase_az): also carries planeswalker loyalty delta norm `delta / 5.0` on ActivateAbility
    "is_tactical_combat_plan",
    "combat_kills_or_lethal_bonus",
)

# V4+Text visible card entity features (up to MAX_ENTITIES=24 player-visible entities x 52 dims; zero card IDs):
#   0..19: core card/zone/combat attributes
#  20..35: Forge live rule-AST ability semantics (static, triggers, effects)
#  36..51: frozen universal MTG Oracle-text SVD-16 semantic embedding
ENTITY_FEATURES: tuple[str, ...] = (
    # 0..19: core attributes
    "ent_owner_self",
    "ent_owner_opp1",
    "ent_owner_opp2",
    "ent_owner_opp3",
    "ent_zone_battlefield",
    "ent_zone_own_hand",
    "ent_zone_stack",
    "ent_zone_other",
    "ent_is_commander",
    "ent_cmc_norm",
    "ent_power_norm",
    "ent_toughness_norm",
    "ent_is_creature",
    "ent_is_noncreature_perm",
    "ent_is_tapped_or_sick",
    "ent_has_evasion",
    "ent_has_combat_keyword",
    "ent_is_mana_or_activated",
    "ent_is_in_combat",
    "ent_is_graveyard_or_library",
    # 20..35: Forge live rule-AST ability semantics
    "ast_static_lord_or_buff",
    "ast_static_tax_or_cost",
    "ast_extra_combat_or_turn",
    "ast_trig_etb",
    "ast_trig_death_or_sac",
    "ast_trig_attack_or_dmg",
    "ast_trig_cast_or_land",
    "ast_eff_draw_or_filter",
    "ast_eff_tutor",
    "ast_eff_removal_or_wipe",
    "ast_eff_ramp_or_mana",
    "ast_eff_token_or_copy",
    "ast_eff_reanimate_or_gy",
    "ast_eff_pump_or_equip",
    "ast_eff_counter_or_protect",
    "ast_eff_drain_or_haste_flash",
    # 36..51: frozen universal Oracle-text SVD-16 embedding
    *(f"oracle_svd_{i}" for i in range(16)),
)

STATE_DIM = len(STATE_FEATURES)
GLOBAL_DIM = len(GLOBAL_FEATURES)
OPP_SLOTS = 3
OPP_DIM = len(OPP_FEATURES)
MAX_ENTITIES = 24
ENTITY_DIM = len(ENTITY_FEATURES)
TEXT_EMB_DIM = 16
ACTION_DIM = len(ACTION_FEATURES)
V3_ACTION_DIM = 40
V1_ACTION_DIM = 32
LEGACY_ACTION_DIM = 25

assert STATE_DIM == 24
assert GLOBAL_DIM == 28
assert OPP_DIM == 16
assert ENTITY_DIM == 52
assert ACTION_DIM == 44

# ---- V5 Schema: Entity Transformer (64x80) + AlphaStar Autoregressive Pointer (56) + Cardsformer Aux (8) ----
# Strictly player-visible state ONLY (zero opponent hidden-hand or unknown library order leakage).

V5_GLOBAL_FEATURES: tuple[str, ...] = GLOBAL_FEATURES + (
    # 28..31: Dungeon / Initiative public tracking
    "own_dungeons_completed_norm",
    "own_in_last_room",
    "own_ventured_this_turn",
    "own_has_initiative",
    # 32..35: Monarch / Poison / Storm / Alternate-Win cast tracking
    "own_is_monarch",
    "own_poison_norm",
    "turn_spells_cast_norm",
    "own_approach_cast_before",  # V10.1 (phase_az): `phase_is_end_step` (1.0 iff Phase::End)
    # 36..39: True mana availability / floating mana / free-counter readiness / Room unlocked doors
    "own_true_avail_mana_norm",
    "own_floating_mana_norm",
    "own_free_counter_ready",
    "own_unlocked_rooms_norm",
    # 40..43: Known top-of-library count & Autoregressive pointer step context
    # V10.1 (phase_az) populates these four previously-zero slots with pure objective state signals:
    #   40: `phase_is_upkeep_or_draw` (1.0 iff Phase::Untap | Phase::Upkeep | Phase::Draw)
    #   41: `waiting_prompt_polarity` (+1.0 acquire/keep/cast, -1.0 discard/exile/sac/bottom, +0.5 filter/reorder/split, 0.0 else)
    #   42: `own_gy_instant_sorcery_ratio` (fraction of instants+sorceries in own public graveyard)
    #   43: `own_gy_castable_or_return_norm` (`min(count, 4) / 4.0` for GY-active keywords or GY-zone AST abilities/triggers/statics)
    "own_known_top_cards_norm",
    "ar_step_norm",
    "ar_remaining_slots_norm",
    "ar_budget_remaining_norm",
)

V5_OPP_FEATURES: tuple[str, ...] = OPP_FEATURES + (
    "opp_has_initiative",
    "opp_is_monarch",
    "opp_poison_norm",
    "opp_dungeons_completed_norm",
)

V5_TEXT_EMB_DIM = 32
V5_MAX_ENTITIES = 64

V5_ENTITY_FEATURES: tuple[str, ...] = (
    # 0..19: core attributes (identical index layout to V4)
    *ENTITY_FEATURES[:20],
    # 20..23: V5 Battle/Room/Autoregressive-selection/Known-top-library core attributes
    "ent_is_battle_or_room",
    "ent_defense_or_unlocked_norm",
    "ent_is_selected_in_ar",
    "ent_is_known_top_lib",  # V10.1 (phase_az): 1.0 for legally revealed WaitingFor prompt/library cards (paired with e[19]=1.0)
    # 24..39: original 16 Forge live rule-AST ability channels
    #   V10.1 (phase_az): e[36] also marks GY-active keywords/GY-zone AST triggers/abilities;
    #                     e[39] also marks Instant / Flash / Haste speed cards.
    *ENTITY_FEATURES[20:36],
    # 40..47: 8 new V5 Forge rule-AST mechanic channels
    "ast_cost_reduction_or_alt_free",
    "ast_stax_rule_of_law_or_hate",
    "ast_redirect_or_copy_spell",
    "ast_blink_or_flicker",
    "ast_venture_or_initiative",
    "ast_miracle_or_topdeck",
    "ast_extra_turn_lose_risk",
    "ast_combo_untap_or_mana_mult",
    # 48..79: 32-dim Hybrid Oracle-text semantic embedding (MiniLM/BGE PCA-32 int8 + TF-IDF SVD-32 fallback)
    *(f"oracle_v5_{i}" for i in range(V5_TEXT_EMB_DIM)),
)

V5_ACTION_FEATURES: tuple[str, ...] = ACTION_FEATURES + (
    # 44..55: V5 alt-cost, free-cast, costly-mana, multi-target/mode, battle, hold-priority, pointer & extra costs
    "is_alt_cost",
    "is_free_cast",
    "is_costly_mana_ability",
    "is_multi_target_or_x_target",
    "is_multi_mode_or_spree",
    "is_battle_attack",
    "is_hold_priority_own_stack",
    "pointer_is_stop_or_confirm",
    "pointer_step_norm",  # V10.1 (phase_az): normalized option/ability/face/door/branch/color/seat index disambiguator
    "extra_cost_exile_hand",
    "extra_cost_discard_or_gy",
    "extra_cost_life_norm",
)

V5_AUX_DELTA_FEATURES: tuple[str, ...] = (
    "delta_own_life",
    "delta_opp_life_sum",
    "delta_own_power",
    "delta_opp_power",
    "delta_own_hand",
    "delta_own_gy",
    "delta_own_mana",
    "delta_stack_size",
)

V5_GLOBAL_DIM = len(V5_GLOBAL_FEATURES)
V5_OPP_DIM = len(V5_OPP_FEATURES)
V5_ENTITY_DIM = len(V5_ENTITY_FEATURES)
V5_ACTION_DIM = len(V5_ACTION_FEATURES)
V5_AUX_DELTA_DIM = len(V5_AUX_DELTA_FEATURES)

assert V5_GLOBAL_DIM == 44
assert V5_OPP_DIM == 20
assert V5_ENTITY_DIM == 80
assert V5_ACTION_DIM == 56
assert V5_AUX_DELTA_DIM == 8

# ---- V8 Schema: +6 Pure-Public Opponent Behavioral History Features (20 -> 26) & 6-Dim Exported Tactical Belief ----
# Strictly player-visible public clues ONLY (zero opponent hidden-hand or unknown library order leakage).

V8_OPP_PUBLIC_HISTORY_FEATURES: tuple[str, ...] = (
    "opp_consecutive_open_mana_passes",
    "opp_open_blue_mana_norm",
    "opp_open_bw_mana_norm",
    "opp_last_turn_spells_cast_norm",
    "opp_gy_instant_sorcery_ratio",
    "opp_targeted_me_recently",
)

V8_OPP_FEATURES: tuple[str, ...] = V5_OPP_FEATURES + V8_OPP_PUBLIC_HISTORY_FEATURES

# Preserve V7 belief slot indices 0..2 identically so V7 -> V8 warm-start keeps 84%+ calibrated weights intact!
V7_BELIEF_FEATURES: tuple[str, ...] = (
    "has_counter_or_protect",
    "has_board_wipe",
    "has_instant_removal",
)

V8_BELIEF_FEATURES: tuple[str, ...] = V7_BELIEF_FEATURES + (
    "has_combat_trick_or_flash",
    "has_combo_or_wincon",
    "is_flood_or_screw",
)

V8_OPP_DIM = len(V8_OPP_FEATURES)
V7_BELIEF_DIM = len(V7_BELIEF_FEATURES)
V8_BELIEF_DIM = len(V8_BELIEF_FEATURES)

assert V8_OPP_DIM == 26
assert V7_BELIEF_DIM == 3
assert V8_BELIEF_DIM == 6

# ---- V9 Schema: Own-Deck Self-Awareness ([SELF_DECK] 56d) + Dual-Layer Opp Belief + Revealed Hand + Combat & Hold-Up ----
# All inference inputs remain 100% player-visible (zero opponent hidden-hand or unknown library order leakage).
#
# V10.1 Full Objective Observability notes for `V9_GLOBAL_FEATURES` (52d, `rust/phase_az/src/features.rs`):
#   - 35 (`own_approach_cast_before`): `phase_is_end_step` (1.0 iff `Phase::End`)
#   - 40 (`own_known_top_cards_norm`): `phase_is_upkeep_or_draw` (1.0 iff `Phase::Untap | Phase::Upkeep | Phase::Draw`)
#   - 41 (`ar_step_norm`):             `waiting_prompt_polarity` (+1.0 acquire/keep/cast, -1.0 discard/exile/sac/bottom, +0.5 filter/reorder/split, 0.0 else)
#   - 42 (`ar_remaining_slots_norm`):  `own_gy_instant_sorcery_ratio` (instant+sorcery fraction in own public graveyard)
#   - 43 (`ar_budget_remaining_norm`): `own_gy_castable_or_return_norm` (`min(count, 4) / 4.0` via pure AST/keyword checks)
#   - 48 (`own_gy_has_reanimate_payoff`): purified objective rules check (`own_gy_castable_or_return > 0` OR any GY creature/vehicle with `cmc >= 5`; zero hardcoded card names)

V9_GLOBAL_EXTRA_FEATURES: tuple[str, ...] = (
    "is_on_the_play",
    "mulligans_taken_self",
    "instants_sorceries_cast_this_turn",
    "own_gy_creature_vehicle_ratio",
    "own_gy_has_reanimate_payoff",  # V10.1: pure rules-AST/keyword GY-active or CMC>=5 creature/vehicle (zero card-name checks)
    "self_missed_land_drop",
    "crackback_survival_ratio",
    "num_players_norm",
)
V9_GLOBAL_FEATURES: tuple[str, ...] = V5_GLOBAL_FEATURES + V9_GLOBAL_EXTRA_FEATURES

V9_OPP_EXTRA_FEATURES: tuple[str, ...] = (
    "opp_missed_land_drop",
    "opp_cards_drawn_this_turn",
    "opp_cast_on_my_turn_recently",
    "opp_mulligans_taken",
)
V9_OPP_FEATURES: tuple[str, ...] = V8_OPP_FEATURES + V9_OPP_EXTRA_FEATURES

V9_ENTITY_EXTRA_FEATURES: tuple[str, ...] = (
    "ent_is_opp_revealed_hand",
    "ent_is_sac_or_death_value",  # V10.1: pure rules-AST/keyword token/death-keyword/GY-active/LTB-trigger check (zero card-name checks)
)
V9_ENTITY_FEATURES: tuple[str, ...] = V5_ENTITY_FEATURES + V9_ENTITY_EXTRA_FEATURES

# Order-invariant remaining-library profile (registered_deck - public/own visible zones; NEVER reads library order!).
# Shared identically by [SELF_DECK] input token AND [OPP_DECK_BELIEF] neural prediction head.
V9_DECK_STRUCT_FEATURES: tuple[str, ...] = (
    "rem_cards_norm",
    "rem_land_ratio",
    "rem_color_w",
    "rem_color_u",
    "rem_color_b",
    "rem_color_r",
    "rem_color_g",
    "rem_avg_cmc_norm",
    "rem_low_cmc_ratio",
    "rem_creature_ratio",
    "rem_instant_sorcery_ratio",
    "rem_enchantment_aura_ratio",
    "rem_artifact_vehicle_ratio",
    "rem_planeswalker_ratio",
    "rem_ramp_mana_density",
    "rem_draw_filter_density",
    "rem_spot_removal_density",
    "rem_board_wipe_density",
    "rem_counterspell_density",
    "rem_discard_disrupt_density",
    "rem_burn_reach_density",
    "rem_tutor_dig_density",
    "rem_gy_synergy_density",
    "rem_topend_finisher_density",
)
V9_DECK_STRUCT_DIM = len(V9_DECK_STRUCT_FEATURES)
V9_DECK_SEM_DIM = V5_TEXT_EMB_DIM
V9_DECK_FEATURES: tuple[str, ...] = V9_DECK_STRUCT_FEATURES + tuple(
    f"rem_oracle_sem_{i}" for i in range(V9_DECK_SEM_DIM)
)

# V10.1 Full Objective Observability notes for `V9_ACTION_FEATURES` (62d, `rust/phase_az/src/features.rs`):
#   - 37 (`land_enters_tapped_conditional`): deterministic non-zero candidate tie-breaker `((idx + 1) / (n + 1))` on fallback/multi-option collisions
#   - 39 (`avoidable_delegate`):             `action_is_instant_speed` (1.0 for Instant/Flash spells, instant-speed abilities & special actions, or instant-speed card fraction in SelectCards)
#   - 52 (`pointer_step_norm`):              normalized option/ability/face/door/branch/color/seat index disambiguator (e.g. ActivateAbility `(ability_index + 1)/8`, ChooseOption, ChooseRoomDoor, ChooseAdventureFace, ChooseTopOrBottom)
#   - 56 (`deck_synergy_hit_density`):       normalized selection/target/crew/mode/counter count (`min(count, 8) / 8.0`) on SelectCards, Crew/Saddle/Station, SelectTargets, DistributeAmong, etc.
#   - 57 (`preserves_hold_up_mana`):         pure objective remaining-mana ratio `((own_avail_mana - mv) / max(own_avail_mana, 1)).clamp(0, 1)` when `mv > 0`, else `1.0` (no subjective own-turn instant bias)
V9_ACTION_EXTRA_FEATURES: tuple[str, ...] = (
    "deck_synergy_hit_density",  # V10.1 (phase_az): normalized card/target/crew/counter selection count (`min(len, 8) / 8.0`)
    "preserves_hold_up_mana",  # V10.1 (phase_az): pure objective remaining-mana ratio after paying `mv` (`1.0` if `mv == 0`)
    "post_attack_crackback_safe",
    "attack_kills_planeswalker",
    "block_uses_sac_or_death_fodder",
    "combat_into_opp_open_trap",
)
V9_ACTION_FEATURES: tuple[str, ...] = V5_ACTION_FEATURES + V9_ACTION_EXTRA_FEATURES

# Preserve V7/V8 belief indices 0..5 identically; add 4 Pioneer/1v1/Constructed tactical threat channels (6..9).
V9_HAND_BELIEF_EXTRA_FEATURES: tuple[str, ...] = (
    "has_hand_disruption",
    "has_direct_burn_or_reach",
    "has_castable_instant_now",
    "has_pw_or_sweeper_next_turn",
)
V9_BELIEF_FEATURES: tuple[str, ...] = V8_BELIEF_FEATURES + V9_HAND_BELIEF_EXTRA_FEATURES
V9_HAND_SEM_DIM = V5_TEXT_EMB_DIM

# Training-only Entity-Level Suphx Privileged Oracle features per opponent slot (NEVER exported to ONNX!).
V9_ORACLE_PRIV_STATS_FEATURES: tuple[str, ...] = (
    "priv_hidden_hand_norm",
    "priv_hidden_land_ratio",
    "priv_hidden_avg_cmc_norm",
    "priv_hidden_castable_now_norm",
    "priv_hidden_castable_instant_norm",
    "priv_hidden_creatures_norm",
    "priv_hidden_removal_norm",
    "priv_hidden_wipes_norm",
    "priv_hidden_counters_norm",
    "priv_hidden_discard_norm",
    "priv_hidden_burn_dmg_norm",
    "priv_hidden_planeswalkers_norm",
    "priv_hidden_draw_tutor_norm",
    "priv_hidden_max_cmc_norm",
    "priv_hidden_color_castable_ratio",
    "priv_hidden_lethal_burn_flag",
)
V9_ORACLE_PRIV_TOP3_FEATURES: tuple[str, ...] = (
    "priv_opp_top3_land_ratio",
    "priv_opp_top3_avg_cmc_norm",
    "priv_self_top3_land_ratio",
    "priv_self_top3_avg_cmc_norm",
)
V9_ORACLE_PRIV_FEATURES: tuple[str, ...] = (
    V9_ORACLE_PRIV_STATS_FEATURES
    + tuple(f"priv_hidden_hand_sem_{i}" for i in range(V9_HAND_SEM_DIM))
    + V9_ORACLE_PRIV_TOP3_FEATURES
)

V9_GLOBAL_DIM = len(V9_GLOBAL_FEATURES)
V9_OPP_DIM = len(V9_OPP_FEATURES)
V9_ENTITY_DIM = len(V9_ENTITY_FEATURES)
V9_DECK_DIM = len(V9_DECK_FEATURES)
V9_ACTION_DIM = len(V9_ACTION_FEATURES)
V9_BELIEF_DIM = len(V9_BELIEF_FEATURES)
V9_DECK_BELIEF_DIM = V9_DECK_DIM
V9_ORACLE_PRIV_DIM = len(V9_ORACLE_PRIV_FEATURES)

assert V9_GLOBAL_DIM == 52
assert V9_OPP_DIM == 30
assert V9_ENTITY_DIM == 82
assert V9_DECK_STRUCT_DIM == 24
assert V9_DECK_DIM == 56
assert V9_ACTION_DIM == 62
assert V9_BELIEF_DIM == 10
assert V9_HAND_SEM_DIM == 32
assert V9_ORACLE_PRIV_DIM == 52

# ---- V11 Schema: Universal Public MTG Action-History Event Tokens (8 x 16d; zero hidden info) ----
# Captures recent player-visible public actions (lands played, spells cast, abilities activated,
# combat/subchoices, mana left open, stack depth) without any card IDs, deck IDs, or hidden info.

V11_HISTORY_LEN: int = 8

V11_HISTORY_FEATURES: tuple[str, ...] = (
    "actor_is_self",
    "turns_ago_norm",
    "phase_norm",
    "is_own_turn",
    "is_play_land",
    "is_cast_spell",
    "is_activate_ability",
    "is_combat_action",
    "is_subchoice_or_discard",
    "spell_cmc_norm",
    "is_instant_speed",
    "is_creature_card",
    "is_noncreature_spell",
    "card_to_graveyard",
    "actor_open_mana_after_norm",
    "stack_depth_norm",
)

V11_HISTORY_DIM: int = len(V11_HISTORY_FEATURES)

assert V11_HISTORY_LEN == 8
assert V11_HISTORY_DIM == 16
