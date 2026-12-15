//! `.dck` deck loader, 56-dim V9 `deck_profile` builder, and deterministic `phase.rs` match initializer.

use std::fs;
use std::path::Path;

use engine::database::{CardDatabase, ComboTable};
use engine::game::deck_loading::{
    load_and_hydrate_decks, resolve_deck_list, DeckList, PlayerDeckList,
};
use engine::types::card::CardFace;
use engine::types::card_type::CoreType;
use engine::types::format::FormatConfig;
use engine::types::game_state::GameState;

use crate::features::{l2_normalize_in_place, mana_cost_color_mask, OracleTextTable};
use crate::types::DECK_DIM;

/// Parsed decklist with its precomputed 56-dim V9 order-invariant `[SELF_DECK]` profile.
#[derive(Debug, Clone)]
pub struct LoadedDeck {
    pub name: String,
    pub mainboard: Vec<(String, u32)>,
    pub sideboard: Vec<(String, u32)>,
    pub deck_profile: [f32; DECK_DIM],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    Metadata,
    Commander,
    Main,
    Sideboard,
}

/// Parse a Forge/MTG `.dck` file, validate every mainboard card against `CardDatabase`,
/// and compute the 56-dim V9 `deck_profile` (24 structural stats + 32d L2-normalized Oracle centroid).
pub fn load_dck_file(
    path: &Path,
    db: &CardDatabase,
    oracle_table: Option<&OracleTextTable>,
) -> Result<LoadedDeck, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read deck file {}: {e}", path.display()))?;

    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("UnknownDeck")
        .to_string();

    let mut name = default_name;
    let mut section = Section::None;
    let mut commanders: Vec<(String, u32)> = Vec::new();
    let mut main_cards: Vec<(String, u32)> = Vec::new();
    let mut sideboard: Vec<(String, u32)> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let hdr = trimmed[1..trimmed.len() - 1].trim().to_ascii_lowercase();
            section = match hdr.as_str() {
                "metadata" => Section::Metadata,
                "commander" => Section::Commander,
                "main" | "mainboard" => Section::Main,
                "sideboard" | "sb" => Section::Sideboard,
                _ => Section::None,
            };
            continue;
        }

        match section {
            Section::Metadata => {
                if let Some((k, v)) = trimmed.split_once('=') {
                    if k.trim().eq_ignore_ascii_case("name") {
                        let parsed = v.trim();
                        if !parsed.is_empty() {
                            name = parsed.to_string();
                        }
                    }
                }
            }
            Section::Commander | Section::Main | Section::Sideboard => {
                let Some((count, card_name)) = parse_deck_line(trimmed) else {
                    continue;
                };
                if count == 0 || card_name.is_empty() {
                    continue;
                }
                match section {
                    Section::Commander => commanders.push((card_name, count)),
                    Section::Main => main_cards.push((card_name, count)),
                    Section::Sideboard => sideboard.push((card_name, count)),
                    _ => {}
                }
            }
            Section::None => {
                // Allow headerless plain-text decklists as mainboard
                if let Some((count, card_name)) = parse_deck_line(trimmed) {
                    if count > 0 && !card_name.is_empty() {
                        main_cards.push((card_name, count));
                    }
                }
            }
        }
    }

    // Place any `[Commander]` entries at the front of `mainboard` so Commander decks keep
    // all 100 cards in `mainboard` while preserving `LoadedDeck`'s exact 4-field schema.
    let mut mainboard = Vec::with_capacity(commanders.len() + main_cards.len());
    mainboard.extend(commanders);
    mainboard.extend(main_cards);

    if mainboard.is_empty() {
        return Err(format!("Deck {} has an empty mainboard", path.display()));
    }

    // Resolve every mainboard card against CardDatabase & compute V9 56-dim deck profile
    let mut resolved_faces: Vec<(&CardFace, u32)> = Vec::with_capacity(mainboard.len());
    for (card_name, count) in &mainboard {
        let face = resolve_face(db, card_name).ok_or_else(|| {
            format!(
                "Deck '{name}' ({}): card '{card_name}' not found in CardDatabase",
                path.display()
            )
        })?;
        resolved_faces.push((face, *count));
    }

    // Also pre-warm oracle cache for sideboard cards if present
    if let Some(table) = oracle_table {
        for (card_name, _) in &sideboard {
            if let Some(face) = resolve_face(db, card_name) {
                let _ = table.encode_face(face);
            }
        }
    }

    let deck_profile = compute_deck_profile(&resolved_faces, oracle_table);

    Ok(LoadedDeck {
        name,
        mainboard,
        sideboard,
        deck_profile,
    })
}

/// Resolve a card name in `CardDatabase`, supporting split/DFC names with `//`.
fn resolve_face<'a>(db: &'a CardDatabase, name: &str) -> Option<&'a CardFace> {
    if let Some(face) = db.get_face_by_name(name) {
        return Some(face);
    }
    if let Some((front, _)) = name.split_once("//") {
        let front = front.trim();
        if !front.is_empty() {
            if let Some(face) = db.get_face_by_name(front) {
                return Some(face);
            }
        }
    }
    None
}

/// Parse a `.dck` card line such as `4 Fable of the Mirror-Breaker|NEO|1` or `4x Thoughtseize`.
fn parse_deck_line(line: &str) -> Option<(u32, String)> {
    let mut parts = line.splitn(2, char::is_whitespace);
    let count_raw = parts.next()?.trim().trim_end_matches(['x', 'X']);
    let count: u32 = count_raw.parse().ok()?;
    let rest = parts.next()?.trim();
    // Strip Forge `|SET|NUM` suffix if present
    let card_name = rest.split('|').next().unwrap_or("").trim();
    if card_name.is_empty() {
        return None;
    }
    Some((count, card_name.to_string()))
}

/// Compute the 56-dim V9 `deck_profile`:
/// - `0..24`: exact `V9_DECK_STRUCT_FEATURES` alignment (`rem_cards_norm`, `rem_land_ratio`,
///   5 color ratios WUBRG, avg CMC, low CMC ratio, type ratios, ramp/draw/removal/wipe/counter/
///   discard/burn/tutor/gy/topend densities).
/// - `24..56`: L2-normalized mean 32-dim dense Oracle embedding of nonland mainboard cards.
fn compute_deck_profile(
    cards: &[(&CardFace, u32)],
    oracle_table: Option<&OracleTextTable>,
) -> [f32; DECK_DIM] {
    let mut out = [0.0f32; DECK_DIM];
    let mut total: u32 = 0;
    let mut lands: u32 = 0;
    let mut nonlands: u32 = 0;
    let mut color_cnt = [0u32; 5];
    let mut cmc_sum = 0.0f32;
    let mut low_cmc: u32 = 0;
    let mut creatures: u32 = 0;
    let mut inst_sorc: u32 = 0;
    let mut ench_aura: u32 = 0;
    let mut art_veh: u32 = 0;
    let mut planeswalkers: u32 = 0;
    let mut ramp: u32 = 0;
    let mut draw_filter: u32 = 0;
    let mut spot_removal: u32 = 0;
    let mut board_wipe: u32 = 0;
    let mut counterspell: u32 = 0;
    let mut discard_disrupt: u32 = 0;
    let mut burn_reach: u32 = 0;
    let mut tutor_dig: u32 = 0;
    let mut gy_synergy: u32 = 0;
    let mut topend: u32 = 0;
    let mut sem_sum = [0.0f32; 32];

    for &(face, cnt) in cards {
        if cnt == 0 {
            continue;
        }
        // Populate OracleTextTable cache for EVERY card (including lands) so `encode_state` gets O(1) hits
        let emb_opt = oracle_table.map(|t| t.encode_face(face));

        total += cnt;
        let ct = &face.card_type;
        let is_land = ct.core_types.contains(&CoreType::Land);
        if is_land {
            lands += cnt;
            continue;
        }
        nonlands += cnt;

        let cmc = face.mana_cost.mana_value();
        let colors = face.color_override.as_deref().unwrap_or(&face.color_identity);
        let pip_mask = mana_cost_color_mask(&face.mana_cost, colors);
        for c in 0..5 {
            if (pip_mask & (1 << c)) != 0 {
                color_cnt[c] += cnt;
            }
        }
        cmc_sum += (cmc as f32) * (cnt as f32);
        if cmc <= 2 {
            low_cmc += cnt;
        }

        let is_creature = ct.core_types.contains(&CoreType::Creature);
        let is_inst_sorc = ct.core_types.contains(&CoreType::Instant)
            || ct.core_types.contains(&CoreType::Sorcery);
        let is_ench_aura = ct.core_types.contains(&CoreType::Enchantment)
            || ct.subtypes.iter().any(|s| s.eq_ignore_ascii_case("Aura"));
        let is_art_veh = ct.core_types.contains(&CoreType::Artifact)
            || ct.subtypes.iter().any(|s| s.eq_ignore_ascii_case("Vehicle"));
        let is_pw = ct.core_types.contains(&CoreType::Planeswalker);

        if is_creature {
            creatures += cnt;
        }
        if is_inst_sorc {
            inst_sorc += cnt;
        }
        if is_ench_aura {
            ench_aura += cnt;
        }
        if is_art_veh {
            art_veh += cnt;
        }
        if is_pw {
            planeswalkers += cnt;
        }

        let oracle_low = face
            .oracle_text
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();

        let is_ramp = oracle_low.contains("add {")
            || oracle_low.contains("add one mana")
            || oracle_low.contains("add two mana")
            || (oracle_low.contains("search your library for") && oracle_low.contains("land"))
            || oracle_low.contains("treasure token")
            || oracle_low.contains("additional land");
        let is_draw = oracle_low.contains("draw a card")
            || oracle_low.contains("draw two")
            || oracle_low.contains("draw three")
            || oracle_low.contains("draw cards")
            || oracle_low.contains("scry ")
            || oracle_low.contains("surveil ")
            || oracle_low.contains("connive");
        let is_wipe = oracle_low.contains("destroy all")
            || oracle_low.contains("exile all")
            || oracle_low.contains("all creatures get -")
            || oracle_low.contains("each creature gets -")
            || (oracle_low.contains("deals ") && oracle_low.contains("damage to each creature"));
        let is_spot = !is_wipe
            && (oracle_low.contains("destroy target")
                || oracle_low.contains("exile target")
                || (oracle_low.contains("deals ") && oracle_low.contains("damage to target"))
                || oracle_low.contains("target creature gets -")
                || oracle_low.contains("fights target")
                || (oracle_low.contains("return target")
                    && oracle_low.contains("to its owner's hand")));
        let is_counter = oracle_low.contains("counter target");
        let is_discard = oracle_low.contains("discards")
            || (oracle_low.contains("discard") && oracle_low.contains("opponent"))
            || (oracle_low.contains("reveals their hand") && oracle_low.contains("choose"));
        let is_burn = (oracle_low.contains("deals ")
            && (oracle_low.contains("any target")
                || oracle_low.contains("target player")
                || oracle_low.contains("target opponent")
                || oracle_low.contains("each opponent")))
            || oracle_low.contains("each opponent loses")
            || oracle_low.contains("target opponent loses");
        let is_tutor = oracle_low.contains("search your library")
            || oracle_low.contains("look at the top");
        let is_gy = oracle_low.contains("from your graveyard")
            || oracle_low.contains("in your graveyard")
            || oracle_low.contains("delve")
            || oracle_low.contains("escape")
            || oracle_low.contains("flashback")
            || oracle_low.contains("mill ")
            || oracle_low.contains("unearth")
            || oracle_low.contains("reanimate");
        let is_topend = cmc >= 4 || is_pw;

        if is_ramp {
            ramp += cnt;
        }
        if is_draw {
            draw_filter += cnt;
        }
        if is_spot {
            spot_removal += cnt;
        }
        if is_wipe {
            board_wipe += cnt;
        }
        if is_counter {
            counterspell += cnt;
        }
        if is_discard {
            discard_disrupt += cnt;
        }
        if is_burn {
            burn_reach += cnt;
        }
        if is_tutor {
            tutor_dig += cnt;
        }
        if is_gy {
            gy_synergy += cnt;
        }
        if is_topend {
            topend += cnt;
        }

        if let Some(emb) = emb_opt {
            let w = cnt as f32;
            for k in 0..32 {
                sem_sum[k] += emb[k] * w;
            }
        }
    }

    let denom_all = total.max(1) as f32;
    let denom_nl = nonlands.max(1) as f32;

    out[0] = 1.0; // full deck at game start
    out[1] = (lands as f32) / denom_all;
    for c in 0..5 {
        out[2 + c] = (color_cnt[c] as f32) / denom_nl;
    }
    out[7] = ((cmc_sum / denom_nl) / 6.0).min(1.0);
    out[8] = (low_cmc as f32) / denom_nl;
    out[9] = (creatures as f32) / denom_all;
    out[10] = (inst_sorc as f32) / denom_all;
    out[11] = (ench_aura as f32) / denom_all;
    out[12] = (art_veh as f32) / denom_all;
    out[13] = (planeswalkers as f32) / denom_all;
    out[14] = (ramp as f32) / denom_nl;
    out[15] = (draw_filter as f32) / denom_nl;
    out[16] = (spot_removal as f32) / denom_nl;
    out[17] = (board_wipe as f32) / denom_nl;
    out[18] = (counterspell as f32) / denom_nl;
    out[19] = (discard_disrupt as f32) / denom_nl;
    out[20] = (burn_reach as f32) / denom_nl;
    out[21] = (tutor_dig as f32) / denom_nl;
    out[22] = (gy_synergy as f32) / denom_nl;
    out[23] = (topend as f32) / denom_nl;

    l2_normalize_in_place(&mut sem_sum);
    out[24..56].copy_from_slice(&sem_sum);
    out
}

fn expand_player_deck(db: &CardDatabase, deck: &LoadedDeck, is_commander: bool) -> PlayerDeckList {
    let total_cards: u32 = deck.mainboard.iter().map(|(_, c)| *c).sum();
    let mut commander = Vec::new();
    let mut main_deck = Vec::with_capacity(total_cards as usize);

    let mut took_commander = false;
    for (card_name, count) in &deck.mainboard {
        if is_commander
            && !took_commander
            && *count == 1
            && total_cards >= 100
            && resolve_face(db, card_name).is_some_and(|f| f.is_commander)
        {
            commander.push(card_name.clone());
            took_commander = true;
            continue;
        }
        for _ in 0..*count {
            main_deck.push(card_name.clone());
        }
    }

    let mut sideboard = Vec::new();
    for (card_name, count) in &deck.sideboard {
        for _ in 0..*count {
            sideboard.push(card_name.clone());
        }
    }

    PlayerDeckList {
        main_deck,
        sideboard,
        commander,
        ..Default::default()
    }
}

/// Initialize a clean deterministic `phase.rs` match from 2..=4 `LoadedDeck`s and a `seed`.
///
/// Uses `FormatConfig::commander()` when `is_commander == true` or `FormatConfig::pioneer()`
/// otherwise, hydrates DFCs and `all_card_names` via `load_and_hydrate_decks`, and starts the
/// game deterministically via `start_game_winner_plays_first` so all seats have shuffled
/// libraries and 7-card opening hands ready for `WaitingFor::MulliganDecision`.
pub fn build_match_state(
    db: &CardDatabase,
    decks: &[&LoadedDeck],
    seed: u64,
    is_commander: bool,
) -> Result<GameState, String> {
    if decks.len() < 2 || decks.len() > 4 {
        return Err(format!(
            "build_match_state requires 2..=4 decks, got {}",
            decks.len()
        ));
    }

    let player = expand_player_deck(db, decks[0], is_commander);
    let opponent = expand_player_deck(db, decks[1], is_commander);
    let ai_decks: Vec<PlayerDeckList> = decks[2..]
        .iter()
        .map(|d| expand_player_deck(db, d, is_commander))
        .collect();

    let deck_list = DeckList {
        player,
        opponent,
        ai_decks,
        ..Default::default()
    };

    let payload = resolve_deck_list(db, &ComboTable::default(), &deck_list);
    let format = if is_commander {
        FormatConfig::commander()
    } else {
        FormatConfig::pioneer()
    };

    let mut state = GameState::new(format, decks.len() as u8, seed);
    load_and_hydrate_decks(&mut state, &payload, Some(db));
    let _ = engine::game::engine::start_game_winner_plays_first(&mut state);
    Ok(state)
}
