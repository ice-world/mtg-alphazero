//! Strictly player-visible V9 state, entity, and action feature encoding for `phase.rs`,
//! aligned 1-to-1 with `src/mtg_alphazero/features.py` and `java/EdhFeatures.java`.
//!
//! HARD RULE (Zero Hidden Information Leakage):
//! `encode_state` and `encode_actions` MUST ONLY read player-visible zones
//! (own hand, public battlefield, stack, graveyards, face-up exile, command zone,
//! legally revealed opponent hand cards, public life/mana/phase/turn, opponent hand COUNT).
//! NEVER inspect opponents' hidden hands or any player's library order!
//!
//! Training-only privileged labels (`encode_privileged_labels`) are strictly separate
//! and used ONLY offline when writing trajectory logs for Oracle Critic / Belief training.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::RwLock;

use engine::ai_support::{CandidateAction, TacticalClass};
use engine::database::CardDatabase;
use engine::game::combat::{has_cant_be_blocked_static, AttackTarget, CombatState};
use engine::game::dungeon::DungeonId;
use engine::game::game_object::{GameObject, RoomDoor};
use engine::game::merge::MergeSide;
use engine::game::room::live_face_door;
use engine::game::turn_control;
use engine::types::ability::{
    is_mana_ability, AbilityCost, AbilityDefinition, AbilityKind, ActivationRestriction,
    AdditionalCost, DoorLockOp, Effect, QuantityExpr, TargetFilter, TargetRef,
};
use engine::types::actions::{
    AlternativeCastDecision, CastChoice, GameAction, LearnOption, MulliganChoice,
    OutsideGameSelection, ResolutionOptionalPaymentChoice, UnlessCostBranch,
};
use engine::types::card::CardFace;
use engine::types::card_type::{CardType, CoreType, Supertype};
use engine::types::game_state::{
    CastOfferKind, CastingVariant, CombatDamageAssignmentMode, CompanionDeclaration, GameState,
    ManaChoice, ManaChoiceContext, MulliganDecisionPhase, PayCostKind, PileSide, ShardChoice,
    WaitingFor,
};
use engine::types::identifiers::ObjectId;
use engine::types::keywords::Keyword;
use engine::types::mana::{ManaColor, ManaCost, ManaCostShard, ManaSourcePenalty, ManaType};
use engine::types::phase::Phase;
use engine::types::player::{Player, PlayerId};
use engine::types::statics::StaticMode;
use engine::types::triggers::TriggerMode;
use engine::types::zones::Zone;
use phase_ai::cast_facts;

use crate::types::{
    EncodedActions, EncodedState, PrivilegedLabels, ACTION_DIM, AUX_DELTA_DIM, BELIEF_DIM,
    DECK_BELIEF_DIM, DECK_DIM, ENTITY_DIM, GLOBAL_DIM, HAND_SEM_DIM, HISTORY_DIM, MAX_HISTORY_LEN,
    MAX_ENTITIES, OPP_DIM, OPP_HAND_MAX_TOKENS, OPP_HAND_TOKEN_DIM, OPP_SLOTS, ORACLE_PRIV_DIM,
};

const DENSE_MAGIC: &[u8; 8] = b"MTGD32V1";
const TEXT_DIM: usize = 32;

const ZONE_BATTLEFIELD: u8 = 0;
const ZONE_OWN_HAND: u8 = 1;
const ZONE_STACK: u8 = 2;
const ZONE_COMMAND: u8 = 3;
const ZONE_GRAVEYARD: u8 = 4;
const ZONE_EXILE: u8 = 5;
const ZONE_OPP_REVEALED_HAND: u8 = 7;
const ZONE_PROMPT_REVEALED: u8 = 8;

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "at", "by", "for", "with", "as", "is",
    "are", "be", "this", "that", "it", "its", "if", "then", "from", "into", "their", "your",
    "you", "may", "can", "have", "has", "was",
];

/// Frozen universal 32-dim MTG Oracle-text semantic encoder (`MTGD32V1` int8 dense table
/// + optional sibling `oracle_text_svd32.json` with Ridge alignment fallback).
///
/// Thread-safe (`Send + Sync`) with an interior memoization cache keyed by lowercased card name
/// populated whenever `encode_face` / `populate_from_db` is invoked.
pub struct OracleTextTable {
    dense_hashes: Vec<i64>,
    dense_vecs: Vec<i8>,
    ridge_align: Option<[[f32; TEXT_DIM]; TEXT_DIM]>,
    svd_weights: HashMap<String, [f32; TEXT_DIM]>,
    name_cache: RwLock<HashMap<String, [f32; TEXT_DIM]>>,
}

impl std::fmt::Debug for OracleTextTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OracleTextTable")
            .field("dense_rows", &self.dense_hashes.len())
            .field("has_ridge", &self.ridge_align.is_some())
            .field("svd_vocab", &self.svd_weights.len())
            .finish()
    }
}

impl OracleTextTable {
    /// Load `checkpoints/oracle_text_dense32_int8.bin` (big-endian `MTGD32V1` format)
    /// and automatically load sibling `oracle_text_svd32.json` if present for OOV Ridge fallback.
    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open oracle dense table {}: {e}", path.display()))?;
        let mut reader = BufReader::new(file);

        let mut magic = [0u8; 8];
        reader
            .read_exact(&mut magic)
            .map_err(|e| format!("Failed to read MTGD32V1 magic: {e}"))?;
        if &magic != DENSE_MAGIC {
            return Err(format!(
                "Invalid oracle dense table magic in {}: expected MTGD32V1",
                path.display()
            ));
        }

        let dim = read_be_i32(&mut reader)?;
        let n_rows = read_be_i32(&mut reader)?;
        let has_ridge = read_be_i32(&mut reader)?;
        if dim as usize != TEXT_DIM || n_rows < 0 {
            return Err(format!(
                "Unexpected oracle table header: dim={dim}, n_rows={n_rows}"
            ));
        }

        let ridge_align = if has_ridge != 0 {
            let mut mat = [[0.0f32; TEXT_DIM]; TEXT_DIM];
            for row in &mut mat {
                for val in row.iter_mut() {
                    *val = read_be_f32(&mut reader)?;
                }
            }
            Some(mat)
        } else {
            None
        };

        let n = n_rows as usize;
        let mut dense_hashes = Vec::with_capacity(n);
        let mut dense_vecs = vec![0i8; n * TEXT_DIM];
        let mut raw_vec = [0u8; TEXT_DIM];
        for i in 0..n {
            let h = read_be_i64(&mut reader)?;
            reader
                .read_exact(&mut raw_vec)
                .map_err(|e| format!("Truncated dense row {i}: {e}"))?;
            dense_hashes.push(h);
            let dst = &mut dense_vecs[i * TEXT_DIM..(i + 1) * TEXT_DIM];
            for (d, &b) in raw_vec.iter().enumerate() {
                dst[d] = b as i8;
            }
        }

        // Auto-load sibling `oracle_text_svd32.json` for Ridge-aligned fallback on text misses.
        let mut svd_weights = HashMap::new();
        if let Some(parent) = path.parent() {
            let svd_path = parent.join("oracle_text_svd32.json");
            if svd_path.is_file() {
                if let Ok(loaded) = load_svd32_json(&svd_path) {
                    svd_weights = loaded;
                }
            }
        }

        Ok(Self {
            dense_hashes,
            dense_vecs,
            ridge_align,
            svd_weights,
            name_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Number of dense int8 rows loaded from `oracle_text_dense32_int8.bin`.
    pub fn len(&self) -> usize {
        self.dense_hashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dense_hashes.is_empty() && self.svd_weights.is_empty()
    }

    /// Lookup cached or fallback 32-dim dense embedding by card name.
    pub fn lookup(&self, card_name: &str) -> [f32; 32] {
        if card_name.is_empty() {
            return [0.0; TEXT_DIM];
        }
        let key = card_name.to_lowercase();
        if let Ok(guard) = self.name_cache.read() {
            if let Some(&emb) = guard.get(&key) {
                return emb;
            }
        }
        // Check direct hash match against dense table (in case caller passed normalized text)
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            if let Some(emb) = self.lookup_dense_hash(fnv1a_64_signed(trimmed)) {
                return emb;
            }
        }
        // Fallback: SVD-32 + Ridge alignment over the card name tokens if loaded
        if !self.svd_weights.is_empty() {
            return self.encode_svd_ridge(trimmed);
        }
        [0.0; TEXT_DIM]
    }

    /// Encode a `CardFace` into its exact V5/V9 32-dim dense Oracle embedding (matching Java/Python
    /// `OracleTextEncoder.encodeV5`) and memoize it under `face.name` for fast O(1) `lookup`.
    pub fn encode_face(&self, face: &CardFace) -> [f32; 32] {
        let key = face.name.to_lowercase();
        if let Ok(guard) = self.name_cache.read() {
            if let Some(&emb) = guard.get(&key) {
                return emb;
            }
        }
        let type_line = format_card_type(&face.card_type);
        let oracle = face.oracle_text.as_deref().unwrap_or("");
        let emb = self.encode_text(&face.name, &type_line, oracle);
        if let Ok(mut guard) = self.name_cache.write() {
            guard.insert(key, emb);
        }
        emb
    }

    /// Pre-populate the name cache for specific card names resolved from `CardDatabase`.
    pub fn populate_names_from_db<'a>(&self, db: &CardDatabase, names: impl IntoIterator<Item = &'a str>) {
        for name in names {
            if let Some(face) = db.get_face_by_name(name) {
                let _ = self.encode_face(face);
                // Also alias raw name if different (e.g. split card full name vs front face)
                let raw_key = name.to_lowercase();
                let face_key = face.name.to_lowercase();
                if raw_key != face_key {
                    if let Ok(mut guard) = self.name_cache.write() {
                        if let Some(&emb) = guard.get(&face_key) {
                            guard.insert(raw_key, emb);
                        }
                    }
                }
            }
        }
    }

    /// Exact Rust mirror of `OracleTextEncoder.encodeV5` (Java) & `OracleTextEncoderV5.encode` (Python).
    pub fn encode_text(&self, card_name: &str, type_line: &str, oracle_text: &str) -> [f32; 32] {
        let norm = normalize_oracle_text(card_name, type_line, oracle_text);
        let trimmed = norm.trim();
        if !trimmed.is_empty() {
            if let Some(emb) = self.lookup_dense_hash(fnv1a_64_signed(trimmed)) {
                return emb;
            }
        }
        if !self.svd_weights.is_empty() {
            return self.encode_svd_ridge(&norm);
        }
        [0.0; TEXT_DIM]
    }

    fn lookup_dense_hash(&self, h: i64) -> Option<[f32; TEXT_DIM]> {
        let idx = self.dense_hashes.binary_search(&h).ok()?;
        let base = idx * TEXT_DIM;
        let mut out = [0.0f32; TEXT_DIM];
        for d in 0..TEXT_DIM {
            out[d] = (self.dense_vecs[base + d] as f32) / 127.0;
        }
        l2_normalize_in_place(&mut out);
        Some(out)
    }

    fn encode_svd_ridge(&self, norm: &str) -> [f32; TEXT_DIM] {
        let unigrams = tokenize_unigrams(norm);
        if unigrams.is_empty() {
            return [0.0; TEXT_DIM];
        }
        let mut counts: HashMap<String, u32> = HashMap::with_capacity(unigrams.len() * 2);
        for t in &unigrams {
            *counts.entry(t.clone()).or_insert(0) += 1;
        }
        for pair in unigrams.windows(2) {
            let bigram = format!("{}_{}", pair[0], pair[1]);
            *counts.entry(bigram).or_insert(0) += 1;
        }

        let mut base = [0.0f64; TEXT_DIM];
        for (tok, c) in counts {
            if let Some(w) = self.svd_weights.get(&tok) {
                let tf = 1.0 + (c as f64).ln();
                for d in 0..TEXT_DIM {
                    base[d] += tf * (w[d] as f64);
                }
            }
        }
        l2_normalize_f64(&mut base);

        let mut out = [0.0f32; TEXT_DIM];
        if let Some(ridge) = &self.ridge_align {
            let mut aligned = [0.0f64; TEXT_DIM];
            for r in 0..TEXT_DIM {
                let mut acc = 0.0f64;
                for c in 0..TEXT_DIM {
                    acc += (ridge[r][c] as f64) * base[c];
                }
                aligned[r] = acc;
            }
            l2_normalize_f64(&mut aligned);
            for d in 0..TEXT_DIM {
                out[d] = aligned[d] as f32;
            }
        } else {
            for d in 0..TEXT_DIM {
                out[d] = base[d] as f32;
            }
        }
        out
    }
}

fn read_be_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("Failed to read i32: {e}"))?;
    Ok(i32::from_be_bytes(buf))
}

fn read_be_i64<R: Read>(r: &mut R) -> Result<i64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)
        .map_err(|e| format!("Failed to read i64: {e}"))?;
    Ok(i64::from_be_bytes(buf))
}

fn read_be_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|e| format!("Failed to read f32: {e}"))?;
    Ok(f32::from_be_bytes(buf))
}

fn load_svd32_json(path: &Path) -> Result<HashMap<String, [f32; TEXT_DIM]>, String> {
    #[derive(serde::Deserialize)]
    struct SvdJson {
        weights: HashMap<String, Vec<f32>>,
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let parsed: SvdJson = serde_json::from_str(&text)
        .map_err(|e| format!("Failed to parse {}: {e}", path.display()))?;
    let mut out = HashMap::with_capacity(parsed.weights.len());
    for (k, v) in parsed.weights {
        let mut arr = [0.0f32; TEXT_DIM];
        for (dst, &src) in arr.iter_mut().zip(v.iter()) {
            *dst = src;
        }
        out.insert(k, arr);
    }
    Ok(out)
}

/// Deterministic 64-bit signed FNV-1a hash over UTF-8 bytes (matches Python & Java `OracleTextEncoder`).
pub fn fnv1a_64_signed(text: &str) -> i64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in text.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h as i64
}

/// Normalize MTG type line + Oracle text with proper card names masked to `~`
/// (matches `src/mtg_alphazero/text_encoder.py::normalize_oracle_text` and `OracleTextEncoder.java`).
pub fn normalize_oracle_text(card_name: &str, type_line: &str, oracle_text: &str) -> String {
    let mut text = oracle_text
        .replace("\\n", " ")
        .replace(['\n', '\r'], " ");

    // Strip reminder text in parentheses `(...)`
    text = strip_parentheses(&text);

    // Mask proper card name (and comma-separated legendary nickname) to ` ~ `
    if !card_name.is_empty() {
        text = replace_case_insensitive(&text, card_name, " ~ ", false);
        if let Some((nick, _)) = card_name.split_once(',') {
            let nick = nick.trim();
            if nick.len() >= 3 {
                text = replace_case_insensitive(&text, nick, " ~ ", true);
            }
        }
    }

    // Replace `{...}` mana/tap symbols
    let text = replace_mana_braces(&text);
    format!("{type_line} {text}").to_lowercase()
}

fn strip_parentheses(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_paren = false;
    for ch in s.chars() {
        if ch == '(' {
            in_paren = true;
            out.push(' ');
        } else if ch == ')' && in_paren {
            in_paren = false;
        } else if !in_paren {
            out.push(ch);
        }
    }
    out
}

fn replace_case_insensitive(text: &str, needle: &str, replacement: &str, word_bounded: bool) -> String {
    if needle.is_empty() {
        return text.to_string();
    }
    let text_low = text.to_lowercase();
    let needle_low = needle.to_lowercase();
    if text_low.len() != text.len() {
        // Rare Unicode case-length change: operate on lowercased string directly
        return replace_ascii_or_lower(&text_low, &needle_low, replacement, word_bounded);
    }
    let mut out = String::with_capacity(text.len());
    let bytes = text_low.as_bytes();
    let n_len = needle_low.len();
    let mut i = 0;
    while i < text_low.len() {
        if text_low[i..].starts_with(&needle_low) {
            let ok_bounds = if word_bounded {
                let left_ok = i == 0 || !is_word_byte(bytes[i - 1]);
                let right_ok = i + n_len >= bytes.len() || !is_word_byte(bytes[i + n_len]);
                left_ok && right_ok
            } else {
                true
            };
            if ok_bounds {
                out.push_str(replacement);
                i += n_len;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn replace_ascii_or_lower(text_low: &str, needle_low: &str, replacement: &str, word_bounded: bool) -> String {
    if !word_bounded {
        return text_low.replace(needle_low, replacement);
    }
    let bytes = text_low.as_bytes();
    let n_len = needle_low.len();
    let mut out = String::with_capacity(text_low.len());
    let mut i = 0;
    while i < text_low.len() {
        if text_low[i..].starts_with(needle_low) {
            let left_ok = i == 0 || !is_word_byte(bytes[i - 1]);
            let right_ok = i + n_len >= bytes.len() || !is_word_byte(bytes[i + n_len]);
            if left_ok && right_ok {
                out.push_str(replacement);
                i += n_len;
                continue;
            }
        }
        let ch = text_low[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn replace_mana_braces(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '{' {
            let mut inner = String::new();
            let mut closed = false;
            for c2 in chars.by_ref() {
                if c2 == '}' {
                    closed = true;
                    break;
                }
                inner.push(c2);
            }
            if !closed {
                out.push('{');
                out.push_str(&inner);
                break;
            }
            let raw = inner.trim().to_ascii_uppercase();
            match raw.as_str() {
                "T" => out.push_str(" sym_tap "),
                "Q" => out.push_str(" sym_untap "),
                "X" => out.push_str(" mana_x "),
                "W" => out.push_str(" mana_w "),
                "U" => out.push_str(" mana_u "),
                "B" => out.push_str(" mana_b "),
                "R" => out.push_str(" mana_r "),
                "G" => out.push_str(" mana_g "),
                "C" => out.push_str(" mana_c "),
                other if !other.is_empty() && other.chars().all(|c| c.is_ascii_digit()) => {
                    out.push_str(" mana_num ");
                }
                _ => out.push_str(" mana_hybrid "),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn tokenize_unigrams(norm: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '~' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if !STOPWORDS.contains(&cur.as_str()) {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && !STOPWORDS.contains(&cur.as_str()) {
        out.push(cur);
    }
    out
}

pub(crate) fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

fn l2_normalize_f64(vec: &mut [f64]) {
    let norm_sq: f64 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

pub(crate) fn format_card_type(ct: &CardType) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(
        ct.supertypes.len() + ct.core_types.len() + ct.subtypes.len(),
    );
    for st in &ct.supertypes {
        parts.push(st.to_string());
    }
    for core in &ct.core_types {
        parts.push(core.to_string());
    }
    for sub in &ct.subtypes {
        parts.push(sub.clone());
    }
    parts.join(" ")
}

// ============================================================================
// Core Card / Object Helper Predicates
// ============================================================================

#[inline]
fn is_land(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Land)
}

#[inline]
fn is_basic_land(obj: &GameObject) -> bool {
    is_land(obj) && obj.card_types.supertypes.contains(&Supertype::Basic)
}

#[inline]
fn is_creature(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Creature)
}

#[inline]
fn is_planeswalker(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Planeswalker)
}

#[inline]
fn is_artifact(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Artifact)
}

#[inline]
fn is_enchantment(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Enchantment)
}

#[inline]
fn is_battle(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Battle)
}

#[inline]
fn is_room(obj: &GameObject) -> bool {
    obj.card_types.subtypes.iter().any(|s| s.eq_ignore_ascii_case("Room"))
}

#[inline]
fn is_vehicle(obj: &GameObject) -> bool {
    obj.card_types.subtypes.iter().any(|s| s.eq_ignore_ascii_case("Vehicle"))
}

#[inline]
fn is_instant(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Instant)
}

#[inline]
fn is_instant_or_sorcery(obj: &GameObject) -> bool {
    obj.card_types.core_types.contains(&CoreType::Instant)
        || obj.card_types.core_types.contains(&CoreType::Sorcery)
}

#[inline]
fn is_permanent_card(obj: &GameObject) -> bool {
    obj.card_types.core_types.iter().any(|c| c.is_permanent_type())
}

#[inline]
fn has_mana_ability(obj: &GameObject) -> bool {
    obj.abilities.iter().any(is_mana_ability)
}

#[inline]
fn has_activated_ability(obj: &GameObject) -> bool {
    obj.abilities
        .iter()
        .any(|a| a.kind == AbilityKind::Activated)
}

#[inline]
fn has_flash(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Flash)
}

#[inline]
fn has_haste(obj: &GameObject) -> bool {
    obj.keywords.contains(&Keyword::Haste)
}

fn has_evasion(obj: &GameObject) -> bool {
    obj.keywords.iter().any(|kw| {
        matches!(
            kw,
            Keyword::Flying
                | Keyword::Trample
                | Keyword::TrampleOverPlaneswalkers
                | Keyword::Menace
                | Keyword::Fear
                | Keyword::Shadow
                | Keyword::Intimidate
                | Keyword::Skulk
                | Keyword::Horsemanship
        )
    })
}

fn has_combat_keyword(obj: &GameObject) -> bool {
    obj.keywords.iter().any(|kw| {
        matches!(
            kw,
            Keyword::Deathtouch
                | Keyword::FirstStrike
                | Keyword::DoubleStrike
                | Keyword::Lifelink
                | Keyword::Vigilance
                | Keyword::Indestructible
                | Keyword::Hexproof
                | Keyword::HexproofFrom(_)
                | Keyword::Ward(_)
                | Keyword::Shroud
        )
    })
}

#[inline]
fn starting_life(state: &GameState) -> i32 {
    state.format_config.starting_life.max(1)
}

#[inline]
fn life_cap(start_life: i32) -> i32 {
    ((start_life * 3) / 2).max(30)
}

#[inline]
fn player_alive(p: &Player) -> bool {
    !p.is_eliminated
}

fn rel_seat(state: &GameState, perspective: PlayerId, other: PlayerId) -> i64 {
    if other == perspective {
        return 0;
    }
    let n = state.players.len();
    if n < 2 || n > 4 {
        return -1;
    }
    let my_idx = perspective.0 as usize;
    let o_idx = other.0 as usize;
    if my_idx >= n || o_idx >= n {
        return -1;
    }
    ((o_idx + n - my_idx) % n) as i64
}

fn ordered_opponents(state: &GameState, perspective: PlayerId) -> [Option<PlayerId>; OPP_SLOTS] {
    let mut out = [None; OPP_SLOTS];
    let n = state.players.len();
    if n < 2 {
        return out;
    }
    let my_idx = perspective.0 as usize;
    let opp_count = (n - 1).min(OPP_SLOTS);
    for slot in 0..opp_count {
        let abs_idx = (my_idx + slot + 1) % n;
        if let Some(p) = state.players.get(abs_idx) {
            out[slot] = Some(p.id);
        }
    }
    out
}

/// Publicly visible mana color mask produced by an untapped permanent (bit 0=W, 1=U, 2=B, 3=R, 4=G).
fn public_produced_color_mask(obj: &GameObject) -> u8 {
    let mut mask = 0u8;
    for sub in &obj.card_types.subtypes {
        match sub.as_str() {
            "Plains" => mask |= 1 << 0,
            "Island" => mask |= 1 << 1,
            "Swamp" => mask |= 1 << 2,
            "Mountain" => mask |= 1 << 3,
            "Forest" => mask |= 1 << 4,
            _ => {}
        }
    }
    for ab in obj.abilities.iter() {
        if let Effect::Mana { produced, .. } = ab.effect.as_ref() {
            let dbg = format!("{produced:?}");
            if dbg.contains("White") || dbg.contains("AnyColor") {
                mask |= 1 << 0;
            }
            if dbg.contains("Blue") || dbg.contains("AnyColor") {
                mask |= 1 << 1;
            }
            if dbg.contains("Black") || dbg.contains("AnyColor") {
                mask |= 1 << 2;
            }
            if dbg.contains("Red") || dbg.contains("AnyColor") {
                mask |= 1 << 3;
            }
            if dbg.contains("Green") || dbg.contains("AnyColor") {
                mask |= 1 << 4;
            }
        }
    }
    mask
}

/// Count mana-pip color presence (bit 0=W, 1=U, 2=B, 3=R, 4=G) on a `ManaCost` + color list.
pub(crate) fn mana_cost_color_mask(cost: &ManaCost, colors: &[ManaColor]) -> u8 {
    let mut mask = 0u8;
    for c in colors {
        mask |= color_bit(*c);
    }
    if let ManaCost::Cost { shards, .. } = cost {
        for s in shards {
            mask |= shard_color_mask(*s);
        }
    }
    mask
}

#[inline]
fn color_bit(c: ManaColor) -> u8 {
    match c {
        ManaColor::White => 1 << 0,
        ManaColor::Blue => 1 << 1,
        ManaColor::Black => 1 << 2,
        ManaColor::Red => 1 << 3,
        ManaColor::Green => 1 << 4,
    }
}

fn shard_color_mask(s: ManaCostShard) -> u8 {
    use ManaCostShard::*;
    match s {
        White | TwoWhite | PhyrexianWhite | ColorlessWhite => 1 << 0,
        Blue | TwoBlue | PhyrexianBlue | ColorlessBlue => 1 << 1,
        Black | TwoBlack | PhyrexianBlack | ColorlessBlack => 1 << 2,
        Red | TwoRed | PhyrexianRed | ColorlessRed => 1 << 3,
        Green | TwoGreen | PhyrexianGreen | ColorlessGreen => 1 << 4,
        WhiteBlue | PhyrexianWhiteBlue => (1 << 0) | (1 << 1),
        WhiteBlack | PhyrexianWhiteBlack => (1 << 0) | (1 << 2),
        BlueBlack | PhyrexianBlueBlack => (1 << 1) | (1 << 2),
        BlueRed | PhyrexianBlueRed => (1 << 1) | (1 << 3),
        BlackRed | PhyrexianBlackRed => (1 << 2) | (1 << 3),
        BlackGreen | PhyrexianBlackGreen => (1 << 2) | (1 << 4),
        RedGreen | PhyrexianRedGreen => (1 << 3) | (1 << 4),
        RedWhite | PhyrexianRedWhite => (1 << 3) | (1 << 0),
        GreenWhite | PhyrexianGreenWhite => (1 << 4) | (1 << 0),
        GreenBlue | PhyrexianGreenBlue => (1 << 4) | (1 << 1),
        Colorless | Snow | X | TwoOrMoreColorSource => 0,
    }
}

fn count_wubrg_pips(cost: &ManaCost) -> [u32; 5] {
    let mut pips = [0u32; 5];
    if let ManaCost::Cost { shards, .. } = cost {
        for &s in shards {
            let m = shard_color_mask(s);
            for ci in 0..5 {
                if (m & (1 << ci)) != 0 {
                    pips[ci] += 1;
                }
            }
        }
    }
    pips
}

fn public_open_mana_by_color(state: &GameState, player: PlayerId) -> [u32; 5] {
    let mut counts = [0u32; 5];
    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        if obj.controller != player || obj.tapped || obj.face_down {
            continue;
        }
        if is_creature(obj) && obj.summoning_sick && !has_haste(obj) {
            continue;
        }
        if !is_land(obj) && !has_mana_ability(obj) {
            continue;
        }
        let m = public_produced_color_mask(obj);
        for ci in 0..5 {
            if (m & (1 << ci)) != 0 {
                counts[ci] += 1;
            }
        }
    }
    counts
}

fn public_available_mana(state: &GameState, player: PlayerId) -> u32 {
    let mut avail = state
        .players
        .get(player.0 as usize)
        .map(|p| p.mana_pool.total() as u32)
        .unwrap_or(0);
    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        if obj.controller != player || obj.tapped || obj.face_down {
            continue;
        }
        if is_creature(obj) && obj.summoning_sick && !has_haste(obj) {
            continue;
        }
        if is_land(obj) || has_mana_ability(obj) {
            avail += 1;
        }
    }
    avail
}

fn object_in_combat(combat: Option<&CombatState>, id: ObjectId) -> bool {
    let Some(c) = combat else {
        return false;
    };
    c.attackers.iter().any(|a| a.object_id == id) || c.blocker_to_attacker.contains_key(&id)
}

fn is_counterspell_obj(obj: &GameObject) -> bool {
    if is_land(obj) {
        return false;
    }
    let profile = cast_facts::cast_facts_for_object(obj).profile;
    profile.has_counter_spell
}

fn is_board_wipe_obj(obj: &GameObject) -> bool {
    if is_land(obj) {
        return false;
    }
    let facts = cast_facts::cast_facts_for_object(obj);
    if facts.profile.has_mass_damage_or_mass_shrink_text {
        return true;
    }
    facts.immediate_effects().iter().any(|e| {
        matches!(
            e,
            Effect::DestroyAll { .. }
                | Effect::DamageAll { .. }
                | Effect::BounceAll { .. }
                | Effect::ChangeZoneAll { .. }
        )
    })
}

fn is_instant_removal_obj(obj: &GameObject) -> bool {
    if is_land(obj) || (!is_instant(obj) && !has_flash(obj)) {
        return false;
    }
    let profile = cast_facts::cast_facts_for_object(obj).profile;
    profile.has_direct_removal_text
}

fn is_combat_trick_or_flash_obj(obj: &GameObject) -> bool {
    if is_land(obj) || (!is_instant(obj) && !has_flash(obj)) {
        return false;
    }
    if is_creature(obj) && has_flash(obj) {
        return true;
    }
    let facts = cast_facts::cast_facts_for_object(obj);
    facts.immediate_effects().iter().any(|e| {
        matches!(
            e,
            Effect::Pump { .. }
                | Effect::PumpAll { .. }
                | Effect::PreventDamage { .. }
                | Effect::Regenerate { .. }
                | Effect::PhaseOut { .. }
        )
    })
}

fn is_combo_or_wincon_obj(obj: &GameObject) -> bool {
    if is_land(obj) {
        return false;
    }
    if obj.effective_mana_value() >= 7 {
        return true;
    }
    let facts = cast_facts::cast_facts_for_object(obj);
    if facts.profile.has_search_library {
        return true;
    }
    facts.immediate_effects().iter().any(|e| {
        matches!(
            e,
            Effect::ExtraTurn { .. }
                | Effect::AdditionalPhase { .. }
                | Effect::WinTheGame { .. }
                | Effect::CopyTokenOf { .. }
                | Effect::BecomeCopy { .. }
        )
    })
}

fn is_hand_disruption_obj(obj: &GameObject) -> bool {
    if is_land(obj) {
        return false;
    }
    let facts = cast_facts::cast_facts_for_object(obj);
    facts.profile.has_reveal_hand_or_discard
        || facts
            .immediate_effects()
            .iter()
            .any(|e| matches!(e, Effect::Discard { .. } | Effect::DiscardCard { .. } | Effect::RevealHand { .. }))
}

fn is_burn_reach_obj(obj: &GameObject) -> bool {
    if is_land(obj) {
        return false;
    }
    let facts = cast_facts::cast_facts_for_object(obj);
    facts.immediate_effects().iter().any(|e| {
        matches!(
            e,
            Effect::DealDamage { .. } | Effect::DamageEachPlayer { .. } | Effect::LoseLife { .. }
        )
    })
}

fn has_gy_active_keyword(obj: &GameObject) -> bool {
    obj.keywords.iter().any(|k| {
        matches!(
            k,
            Keyword::Flashback(_)
                | Keyword::Unearth(_)
                | Keyword::Escape(_)
                | Keyword::JumpStart
                | Keyword::Retrace
                | Keyword::Disturb(_)
                | Keyword::Embalm(_)
                | Keyword::Eternalize(_)
                | Keyword::Encore(_)
                | Keyword::Aftermath
                | Keyword::Dredge(_)
                | Keyword::Scavenge(_)
                | Keyword::Recover(_)
                | Keyword::Harmonize(_)
                | Keyword::Mayhem(_)
        )
    })
}

fn ability_returns_self_from_gy(ab: &AbilityDefinition, depth: u8) -> bool {
    if depth >= 6 {
        return false;
    }
    if matches!(
        ab.effect.as_ref(),
        Effect::ChangeZone {
            origin: Some(Zone::Graveyard),
            target: TargetFilter::SelfRef,
            ..
        }
    ) {
        return true;
    }
    ab.sub_ability
        .as_deref()
        .is_some_and(|sub| ability_returns_self_from_gy(sub, depth + 1))
        || ab
            .else_ability
            .as_deref()
            .is_some_and(|els| ability_returns_self_from_gy(els, depth + 1))
}

/// Pure rules-AST/keyword detection of cards that are castable, activatable, triggered,
/// or returnable from the graveyard (ZERO hardcoded card-name string checks).
fn is_gy_castable_or_return_obj(obj: &GameObject) -> bool {
    if has_gy_active_keyword(obj) {
        return true;
    }
    for ab in obj.abilities.iter() {
        if ab.activation_zone == Some(Zone::Graveyard) || ability_returns_self_from_gy(ab, 0) {
            return true;
        }
    }
    for tr_entry in obj.trigger_definitions.iter_unchecked() {
        let tr = tr_entry.definition();
        if tr.trigger_zones.contains(&Zone::Graveyard) {
            return true;
        }
        if tr
            .execute
            .as_deref()
            .is_some_and(|exec| ability_returns_self_from_gy(exec, 0))
        {
            return true;
        }
    }
    for st in obj.static_definitions.iter_unchecked() {
        if st.active_zones.contains(&Zone::Graveyard) {
            return true;
        }
        if matches!(st.mode, StaticMode::GraveyardCastPermission { .. })
            && matches!(st.affected, Some(TargetFilter::SelfRef))
        {
            return true;
        }
    }
    false
}

fn is_sac_or_death_value_obj(obj: &GameObject) -> bool {
    if obj.is_token {
        return true;
    }
    if obj.keywords.iter().any(|k| {
        matches!(
            k,
            Keyword::Undying
                | Keyword::Persist
                | Keyword::Afterlife(_)
                | Keyword::Modular(_)
                | Keyword::Soulshift(_)
                | Keyword::Haunt
        )
    }) {
        return true;
    }
    if is_gy_castable_or_return_obj(obj) {
        return true;
    }
    for tr in obj.trigger_definitions.iter_unchecked() {
        let def = tr.definition();
        if def.mode == TriggerMode::LeavesBattlefield {
            return true;
        }
        if def.mode == TriggerMode::ChangesZone
            && def.origin == Some(Zone::Battlefield)
            && matches!(def.destination, Some(Zone::Graveyard) | None)
        {
            return true;
        }
    }
    false
}

fn surface_for_waiting_for(wf: &WaitingFor) -> (&'static str, f32) {
    match wf {
        WaitingFor::Priority { .. } => ("priority", 0.0),
        WaitingFor::DeclareAttackers { .. }
        | WaitingFor::ExertChoice { .. }
        | WaitingFor::EnlistChoice { .. }
        | WaitingFor::MeldAttackTargetChoice { .. }
        | WaitingFor::EntryAttackTargetChoice { .. } => ("attack", 0.25),
        WaitingFor::DeclareBlockers { .. } => ("block", 0.5),
        WaitingFor::MulliganDecision { .. } | WaitingFor::OpeningHandBottomCards { .. } => {
            ("mulligan", 1.0)
        }
        WaitingFor::TargetSelection { .. }
        | WaitingFor::TriggerTargetSelection { .. }
        | WaitingFor::MultiTargetSelection { .. }
        | WaitingFor::CopyTargetChoice { .. }
        | WaitingFor::CopyRetarget { .. }
        | WaitingFor::RetargetChoice { .. }
        | WaitingFor::EquipTarget { .. }
        | WaitingFor::ReturnAsAuraTarget { .. }
        | WaitingFor::ChooseTokenHost { .. } => ("target", 0.75),
        WaitingFor::ModeChoice { .. }
        | WaitingFor::AbilityModeChoice { .. }
        | WaitingFor::ModalFaceChoice { .. }
        | WaitingFor::ChooseRoomDoor { .. }
        | WaitingFor::ChooseOneOfBranch { .. } => ("mode", 0.75),
        WaitingFor::ScryChoice { .. } => ("scry", 0.75),
        WaitingFor::SurveilChoice { .. } => ("surveil", 0.75),
        WaitingFor::OrderTriggers { .. }
        | WaitingFor::OrderCostReductions { .. }
        | WaitingFor::LibraryTopArrangement { .. }
        | WaitingFor::ReplacementDecisionOrder { .. }
        | WaitingFor::MemberOrderChoice { .. }
        | WaitingFor::DigBottomOrder { .. }
        | WaitingFor::RippleBottomOrder { .. }
        | WaitingFor::RevealUntilBottomOrder { .. }
        | WaitingFor::ArrangePlanarDeckTopChoice { .. } => ("order", 0.75),
        WaitingFor::CombatTaxPayment { .. }
        | WaitingFor::UnlessPayment { .. }
        | WaitingFor::UnlessPaymentChooseCost { .. }
        | WaitingFor::WardDiscardChoice { .. }
        | WaitingFor::WardSacrificeChoice { .. }
        | WaitingFor::UnlessBlightChoice { .. }
        | WaitingFor::UnlessBounceChoice { .. }
        | WaitingFor::PayCost { .. }
        | WaitingFor::ManaPayment { .. }
        | WaitingFor::ManaSourceSelection { .. }
        | WaitingFor::PayManaAbilityMana { .. }
        | WaitingFor::ManaAbilityManaPayment { .. }
        | WaitingFor::DefilerPayment { .. }
        | WaitingFor::AssistPayment { .. } => ("tax", 0.75),
        WaitingFor::OptionalEffectChoice { .. }
        | WaitingFor::OptionalCostChoice { .. }
        | WaitingFor::ResolutionOptionalPaymentChoice { .. }
        | WaitingFor::MiracleReveal { .. }
        | WaitingFor::CastOffer { .. }
        | WaitingFor::UntapChoice { .. }
        | WaitingFor::ResolveAllConsent { .. }
        | WaitingFor::OpponentMayChoice { .. }
        | WaitingFor::ExploreChoice { .. }
        | WaitingFor::RepeatDecision { .. }
        | WaitingFor::SpliceOffer { .. } => ("confirm", 0.75),
        _ => ("choice", 0.75),
    }
}

/// Pure objective polarity of the active `WaitingFor` prompt for `perspective`:
/// - `+1.0`: acquire / keep / cast / put-into-hand-or-battlefield prompts
/// - `-1.0`: discard / exile / sacrifice / bottom / remove prompts
/// - `+0.5`: filter / reorder / split prompts
/// - `0.0`: neutral / other
pub(crate) fn waiting_prompt_polarity(state: &GameState, perspective: PlayerId) -> f32 {
    match &state.waiting_for {
        WaitingFor::MulliganDecision { pending, .. } => {
            if pending.iter().any(|e| {
                e.player == perspective
                    && matches!(e.phase, MulliganDecisionPhase::BottomCards { .. })
            }) {
                -1.0
            } else {
                1.0
            }
        }
        WaitingFor::DigChoice { .. }
        | WaitingFor::SearchChoice { .. }
        | WaitingFor::SearchPartitionChoice { .. }
        | WaitingFor::CastOffer { .. }
        | WaitingFor::MiracleReveal { .. }
        | WaitingFor::KeepWithinTotalPowerChoice { .. }
        | WaitingFor::KeepExactPermanentsChoice { .. }
        | WaitingFor::CategoryChoice { .. }
        | WaitingFor::LearnChoice { .. }
        | WaitingFor::RevealUntilKeptChoice { .. }
        | WaitingFor::ManifestDreadChoice { .. }
        | WaitingFor::ChooseFromZoneChoice { .. }
        | WaitingFor::OutsideGameChoice { .. }
        | WaitingFor::CompanionReveal { .. }
        | WaitingFor::ChooseLegend { .. }
        | WaitingFor::ChooseUntapSubset { .. }
        | WaitingFor::PopulateChoice { .. } => 1.0,

        WaitingFor::DiscardChoice { .. }
        | WaitingFor::ConniveDiscard { .. }
        | WaitingFor::DiscardToHandSize { .. }
        | WaitingFor::WardDiscardChoice { .. }
        | WaitingFor::WardSacrificeChoice { .. }
        | WaitingFor::OpeningHandBottomCards { .. }
        | WaitingFor::CollectEvidenceChoice { .. }
        | WaitingFor::RemoveCountersChoice { .. }
        | WaitingFor::UnlessBlightChoice { .. }
        | WaitingFor::BlightChoice { .. }
        | WaitingFor::UnlessBounceChoice { .. } => -1.0,

        WaitingFor::PayCost { kind, .. } => match kind {
            PayCostKind::Discard
            | PayCostKind::Sacrifice
            | PayCostKind::ReturnToHand
            | PayCostKind::ExileFromZone { .. }
            | PayCostKind::ExileMaterials { .. }
            | PayCostKind::ExilePermanent { .. }
            | PayCostKind::ExileFromManaZone { .. }
            | PayCostKind::ExileAggregate { .. }
            | PayCostKind::RemoveCounter { .. }
            | PayCostKind::UnattachFrom { .. } => -1.0,
            PayCostKind::Reveal { .. }
            | PayCostKind::TapCreatures { .. }
            | PayCostKind::Behold { .. } => 0.0,
        },

        WaitingFor::EffectZoneChoice { destination, .. } => match destination {
            Some(Zone::Battlefield | Zone::Hand) => 1.0,
            None | Some(Zone::Graveyard | Zone::Exile | Zone::Library) => -1.0,
            _ => 0.0,
        },

        WaitingFor::ScryChoice { .. }
        | WaitingFor::SurveilChoice { .. }
        | WaitingFor::LibraryTopArrangement { .. }
        | WaitingFor::DigBottomOrder { .. }
        | WaitingFor::DigRestSplitChoice { .. }
        | WaitingFor::TopOrBottomChoice { .. }
        | WaitingFor::SeparatePilesPartition { .. }
        | WaitingFor::SeparatePilesChoice { .. }
        | WaitingFor::ExploreChoice { .. }
        | WaitingFor::RippleBottomOrder { .. }
        | WaitingFor::RevealUntilBottomOrder { .. }
        | WaitingFor::ClashCardPlacement { .. }
        | WaitingFor::ArrangePlanarDeckTopChoice { .. }
        | WaitingFor::DrawnThisTurnTopdeckChoice { .. }
        | WaitingFor::OrderTriggers { .. }
        | WaitingFor::OrderCostReductions { .. }
        | WaitingFor::ReplacementDecisionOrder { .. }
        | WaitingFor::MemberOrderChoice { .. } => 0.5,

        _ => 0.0,
    }
}

/// Strictly gated extraction of legally visible `WaitingFor` prompt card `ObjectId`s.
///
/// HARD ZERO-LEAKAGE INVARIANT:
/// Returns cards ONLY when `perspective` is the acting player / decision owner of
/// `state.waiting_for`. Never leaks an opponent's private scry/dig/search/discard cards.
pub(crate) fn visible_prompt_card_ids(state: &GameState, perspective: PlayerId) -> Vec<ObjectId> {
    let bindings = turn_control::pending_decision_bindings(state);
    let is_acting = if !bindings.is_empty() {
        bindings.iter().any(|b| b.authorized_actor == perspective)
    } else {
        state.waiting_for.acting_player() == Some(perspective)
    };
    if !is_acting {
        return Vec::new();
    }

    struct CardCollector {
        out: Vec<ObjectId>,
        seen: HashSet<ObjectId>,
    }
    impl CardCollector {
        fn push(&mut self, id: ObjectId) {
            if id.0 != 0 && self.seen.insert(id) {
                self.out.push(id);
            }
        }
        fn push_slice(&mut self, ids: &[ObjectId]) {
            for &id in ids {
                self.push(id);
            }
        }
        fn push_targets(&mut self, refs: &[TargetRef]) {
            for tr in refs {
                if let TargetRef::Object(id) = tr {
                    self.push(*id);
                }
            }
        }
    }
    let mut c = CardCollector {
        out: Vec::new(),
        seen: HashSet::new(),
    };

    match &state.waiting_for {
        WaitingFor::ScryChoice { cards, .. }
        | WaitingFor::SurveilChoice { cards, .. }
        | WaitingFor::DigRestSplitChoice { cards, .. }
        | WaitingFor::SearchChoice { cards, .. }
        | WaitingFor::SearchPartitionChoice { cards, .. }
        | WaitingFor::ChooseFromZoneChoice { cards, .. }
        | WaitingFor::RevealChoice { cards, .. }
        | WaitingFor::ManifestDreadChoice { cards, .. }
        | WaitingFor::DigBottomOrder { cards, .. }
        | WaitingFor::RippleBottomOrder { cards, .. }
        | WaitingFor::RevealUntilBottomOrder { cards, .. }
        | WaitingFor::ArrangePlanarDeckTopChoice { cards, .. }
        | WaitingFor::ConniveDiscard { cards, .. }
        | WaitingFor::DiscardChoice { cards, .. }
        | WaitingFor::DiscardToHandSize { cards, .. }
        | WaitingFor::WardDiscardChoice { cards, .. }
        | WaitingFor::DrawnThisTurnTopdeckChoice { cards, .. }
        | WaitingFor::CollectEvidenceChoice { cards, .. }
        | WaitingFor::EffectZoneChoice { cards, .. }
        | WaitingFor::HeroEventChoice { cards, .. } => {
            c.push_slice(cards);
        }
        WaitingFor::DigChoice {
            cards,
            selectable_cards,
            prior_kept,
            ..
        } => {
            c.push_slice(cards);
            c.push_slice(selectable_cards);
            c.push_slice(prior_kept);
        }
        WaitingFor::RevealUntilKeptChoice {
            hit_card,
            revealed_misses,
            ..
        } => {
            c.push(*hit_card);
            c.push_slice(revealed_misses);
        }
        WaitingFor::ExploreChoice {
            source_id,
            choosable,
            ..
        } => {
            c.push(*source_id);
            c.push_slice(choosable);
        }
        WaitingFor::TopOrBottomChoice { object_id, .. }
        | WaitingFor::MiracleReveal { object_id, .. }
        | WaitingFor::ModalFaceChoice { object_id, .. }
        | WaitingFor::AlternativeCastChoice { object_id, .. }
        | WaitingFor::CastingVariantChoice { object_id, .. }
        | WaitingFor::ChoosePermanentTypeSlot { object_id, .. }
        | WaitingFor::ChooseRoomDoor { object_id, .. }
        | WaitingFor::SpecializeColor { object_id, .. }
        | WaitingFor::EntryAttackTargetChoice { object_id, .. } => {
            c.push(*object_id);
        }
        WaitingFor::ClashCardPlacement {
            card, remaining, ..
        } => {
            c.push(*card);
            for &(_, oid) in remaining {
                if state.revealed_cards.contains(&oid) || state.public_revealed_cards.contains(&oid)
                {
                    c.push(oid);
                }
            }
        }
        WaitingFor::LibraryTopArrangement { sets, .. } => {
            for set in sets {
                c.push_slice(&set.cards);
            }
        }
        WaitingFor::BeholdChoice { choices, .. }
        | WaitingFor::EmpowerJaceChoice { choices, .. }
        | WaitingFor::MemberOrderChoice { choices, .. }
        | WaitingFor::PayCost { choices, .. } => {
            c.push_slice(choices);
        }
        WaitingFor::LearnChoice { hand_cards, .. } => {
            c.push_slice(hand_cards);
        }
        WaitingFor::SpliceOffer { eligible, .. } => {
            c.push_slice(eligible);
        }
        WaitingFor::ChooseObjectsSelection { eligible, .. }
        | WaitingFor::ProliferateChoice { eligible, .. }
        | WaitingFor::TimeTravelChoice { eligible, .. }
        | WaitingFor::EachPlayerCopyChosenSelection { eligible, .. } => {
            c.push_targets(eligible);
        }
        WaitingFor::CastOffer { kind, .. } => match kind {
            CastOfferKind::Adventure { object_id, .. }
            | CastOfferKind::Miracle { object_id, .. }
            | CastOfferKind::Madness { object_id, .. } => c.push(*object_id),
            CastOfferKind::Paradigm { offers } => c.push_slice(offers),
            CastOfferKind::Cascade {
                hit_card,
                exiled_misses,
                ..
            }
            | CastOfferKind::Discover {
                hit_card,
                exiled_misses,
                ..
            } => {
                c.push(*hit_card);
                c.push_slice(exiled_misses);
            }
            CastOfferKind::Ripple {
                hit_card,
                remaining_hits,
                revealed_misses,
                ..
            } => {
                c.push(*hit_card);
                c.push_slice(remaining_hits);
                c.push_slice(revealed_misses);
            }
            CastOfferKind::FreeCastWindow { candidates, .. } => c.push_slice(candidates),
            CastOfferKind::GraveyardPaidCast { hit_card, .. } => c.push(*hit_card),
        },
        WaitingFor::SeparatePilesChooseOpponent { eligible, .. }
        | WaitingFor::SeparatePilesPartition { eligible, .. } => {
            for &id in eligible {
                c.push(id);
            }
        }
        WaitingFor::SeparatePilesChoice { current, .. } => {
            for &id in &current.pile_a {
                c.push(id);
            }
            for &id in &current.pile_b {
                c.push(id);
            }
        }
        WaitingFor::WardSacrificeChoice { permanents, .. }
        | WaitingFor::UnlessBounceChoice { permanents, .. } => {
            c.push_slice(permanents);
        }
        WaitingFor::UnlessBlightChoice { creatures, .. }
        | WaitingFor::BlightChoice { creatures, .. } => {
            c.push_slice(creatures);
        }
        WaitingFor::CrewVehicle {
            vehicle_id,
            eligible_creatures,
            ..
        } => {
            c.push(*vehicle_id);
            c.push_slice(eligible_creatures);
        }
        WaitingFor::SaddleMount {
            mount_id,
            eligible_creatures,
            ..
        } => {
            c.push(*mount_id);
            c.push_slice(eligible_creatures);
        }
        WaitingFor::StationTarget {
            spacecraft_id,
            eligible_creatures,
            ..
        } => {
            c.push(*spacecraft_id);
            c.push_slice(eligible_creatures);
        }
        WaitingFor::HarmonizeTapChoice {
            eligible_creatures, ..
        } => {
            c.push_slice(eligible_creatures);
        }
        WaitingFor::EquipTarget {
            equipment_id,
            valid_targets,
            ..
        } => {
            c.push(*equipment_id);
            c.push_slice(valid_targets);
        }
        WaitingFor::CopyTargetChoice {
            source_id,
            valid_targets,
            ..
        } => {
            c.push(*source_id);
            c.push_slice(valid_targets);
        }
        WaitingFor::ReturnAsAuraTarget {
            returned_id,
            legal_targets,
            ..
        } => {
            c.push(*returned_id);
            c.push_targets(legal_targets);
        }
        WaitingFor::ChooseTokenHost {
            source_id,
            legal_targets,
            ..
        } => {
            c.push(*source_id);
            c.push_targets(legal_targets);
        }
        WaitingFor::MultiTargetSelection { legal_targets, .. } => {
            c.push_slice(legal_targets);
        }
        WaitingFor::ChooseLegend { candidates, .. }
        | WaitingFor::ChooseRingBearer { candidates, .. }
        | WaitingFor::UntapChoice { candidates, .. } => {
            c.push_slice(candidates);
        }
        WaitingFor::ChooseUntapSubset { group, .. } => {
            c.push_slice(group);
        }
        WaitingFor::PairChoice {
            source_id, choices, ..
        } => {
            c.push(*source_id);
            c.push_slice(choices);
        }
        WaitingFor::DamageSourceChoice { options, .. } => {
            c.push_slice(options);
        }
        WaitingFor::PopulateChoice { valid_tokens, .. } => {
            c.push_slice(valid_tokens);
        }
        WaitingFor::MutateMergeChoice {
            merging_id,
            target_id,
            ..
        } => {
            c.push(*merging_id);
            c.push(*target_id);
        }
        WaitingFor::CipherEncodeChoice {
            card_id, creatures, ..
        } => {
            c.push(*card_id);
            c.push_slice(creatures);
        }
        WaitingFor::CommanderZoneChoice { commander_id, .. } => {
            c.push(*commander_id);
        }
        WaitingFor::BattleProtectorChoice { battle_id, .. } => {
            c.push(*battle_id);
        }
        WaitingFor::ReplacementDecisionOrder { objects, .. } => {
            c.push_slice(objects);
        }
        WaitingFor::KeepWithinTotalPowerChoice { eligible, .. }
        | WaitingFor::KeepExactPermanentsChoice { eligible, .. } => {
            c.push_slice(eligible);
        }
        WaitingFor::CategoryChoice {
            eligible_per_category,
            ..
        } => {
            for cat in eligible_per_category {
                c.push_slice(cat);
            }
        }
        WaitingFor::VoteChoice {
            candidate_objects, ..
        } => {
            for &id in candidate_objects {
                c.push(id);
            }
        }
        WaitingFor::UnlessPayment {
            affected_object, ..
        }
        | WaitingFor::UnlessPaymentChooseCost {
            affected_object, ..
        } => {
            if let Some(id) = affected_object {
                c.push(*id);
            }
        }
        WaitingFor::ExertChoice { attacker, .. } => {
            c.push(*attacker);
        }
        WaitingFor::EnlistChoice {
            attacker, eligible, ..
        } => {
            c.push(*attacker);
            c.push_slice(eligible);
        }
        WaitingFor::TributeChoice { source_id, .. } => {
            c.push(*source_id);
        }
        _ => {}
    }

    c.out
}

// ============================================================================
// Entity AST Feature Extraction (24 channels: 24..39 V4 AST + 40..47 V5 AST)
// ============================================================================

fn fill_effect_ast_channels(effect: &Effect, e: &mut [f32; ENTITY_DIM]) {
    match effect {
        Effect::AdditionalPhase { .. } | Effect::ExtraTurn { .. } => {
            e[26] = 1.0; // ast_extra_combat_or_turn (V4 idx 22 -> V5/V9 idx 26)
        }
        Effect::Draw { .. }
        | Effect::Dig { .. }
        | Effect::Connive { .. }
        | Effect::Explore { .. }
        | Effect::ExploreAll { .. } => {
            e[31] = 1.0; // ast_eff_draw_or_filter (idx 27 -> 31)
        }
        Effect::Scry { .. } | Effect::Surveil { .. } | Effect::ArrangeLibraryTop { .. } => {
            e[31] = 1.0;
            e[45] = 1.0; // ast_miracle_or_topdeck
        }
        Effect::SearchLibrary { .. } | Effect::Seek { .. } => {
            e[32] = 1.0; // ast_eff_tutor (idx 28 -> 32)
        }
        Effect::Destroy { .. }
        | Effect::DestroyAll { .. }
        | Effect::DealDamage { .. }
        | Effect::DamageAll { .. }
        | Effect::DamageEachPlayer { .. }
        | Effect::Sacrifice { .. }
        | Effect::Fight { .. }
        | Effect::Bounce { .. }
        | Effect::BounceAll { .. }
        | Effect::GainControl { .. }
        | Effect::GainControlAll { .. } => {
            e[33] = 1.0; // ast_eff_removal_or_wipe (idx 29 -> 33)
        }
        Effect::Mana { .. } => {
            e[34] = 1.0; // ast_eff_ramp_or_mana (idx 30 -> 34)
        }
        Effect::SetTapState { .. } => {
            e[34] = 1.0;
            e[47] = 1.0; // ast_combo_untap_or_mana_mult / tap control
        }
        Effect::ReduceNextSpellCost { .. } => {
            e[40] = 1.0; // ast_cost_reduction_or_alt_free
        }
        Effect::Token { .. }
        | Effect::Amass { .. }
        | Effect::Populate { .. }
        | Effect::Investigate { .. } => {
            e[35] = 1.0; // ast_eff_token_or_copy (idx 31 -> 35)
        }
        Effect::CopyTokenOf { .. } | Effect::BecomeCopy { .. } => {
            e[35] = 1.0;
            e[26] = 1.0;
        }
        Effect::CopySpell { .. } | Effect::ChangeTargets { .. } => {
            e[42] = 1.0; // ast_redirect_or_copy_spell
        }
        Effect::Mill { .. } => {
            e[36] = 1.0; // ast_eff_reanimate_or_gy (idx 32 -> 36)
        }
        Effect::ChangeZone {
            origin,
            destination,
            ..
        }
        | Effect::ChangeZoneAll {
            origin,
            destination,
            ..
        } => {
            if matches!(origin, Some(Zone::Library)) {
                e[32] = 1.0;
            }
            if matches!(origin, Some(Zone::Graveyard)) {
                e[36] = 1.0;
            }
            if matches!(destination, Zone::Exile | Zone::Graveyard) {
                e[33] = 1.0;
            }
            if matches!(origin, Some(Zone::Battlefield)) && matches!(destination, Zone::Exile) {
                e[43] = 1.0; // ast_blink_or_flicker
            }
        }
        Effect::Pump { .. }
        | Effect::PumpAll { .. }
        | Effect::PutCounter { .. }
        | Effect::PutCounterAll { .. }
        | Effect::Attach { .. }
        | Effect::Proliferate { .. }
        | Effect::ProliferateTarget { .. } => {
            e[37] = 1.0; // ast_eff_pump_or_equip (idx 33 -> 37)
        }
        Effect::Counter { .. }
        | Effect::CounterAll { .. }
        | Effect::PreventDamage { .. }
        | Effect::Regenerate { .. }
        | Effect::PhaseOut { .. } => {
            e[38] = 1.0; // ast_eff_counter_or_protect (idx 34 -> 38)
        }
        Effect::LoseLife { .. } | Effect::GainLife { .. } => {
            e[39] = 1.0; // ast_eff_drain_or_haste_flash (idx 35 -> 39)
        }
        Effect::VentureInto { .. }
        | Effect::VentureIntoDungeon { .. }
        | Effect::TakeTheInitiative { .. } => {
            e[44] = 1.0; // ast_venture_or_initiative
        }
        Effect::LoseTheGame { .. } => {
            e[46] = 1.0; // ast_extra_turn_lose_risk
        }
        _ => {}
    }
}

fn walk_ability_def_ast(ab: &AbilityDefinition, e: &mut [f32; ENTITY_DIM], depth: u8) {
    if depth >= 6 {
        return;
    }
    fill_effect_ast_channels(ab.effect.as_ref(), e);
    if let Some(sub) = ab.sub_ability.as_deref() {
        walk_ability_def_ast(sub, e, depth + 1);
    }
    if let Some(els) = ab.else_ability.as_deref() {
        walk_ability_def_ast(els, e, depth + 1);
    }
}

fn fill_object_ast_features(obj: &GameObject, e: &mut [f32; ENTITY_DIM]) {
    // Static abilities: 24 (lord/buff), 25 (tax/cost/cant), 40 (cost reduction), 41 (stax/hate)
    for st in obj.static_definitions.iter_unchecked() {
        match st.mode {
            StaticMode::Continuous => {
                if !st.modifications.is_empty() {
                    e[24] = 1.0;
                }
            }
            StaticMode::ModifyCost { .. }
            | StaticMode::DefilerCostReduction { .. }
            | StaticMode::AlternativeKeywordCost { .. } => {
                e[25] = 1.0;
                e[40] = 1.0;
            }
            StaticMode::CantAttack
            | StaticMode::CantBlock
            | StaticMode::CantAttackOrBlock => {
                e[25] = 1.0;
                e[41] = 1.0;
            }
            _ => {
                let dbg = format!("{:?}", st.mode);
                if dbg.starts_with("Cant") || dbg.contains("Cost") || dbg.contains("Limit") {
                    e[25] = 1.0;
                    e[41] = 1.0;
                }
            }
        }
    }

    // Triggers: 27 (ETB), 28 (death/sac), 29 (attack/dmg), 30 (cast/land/draw/phase)
    for tr_entry in obj.trigger_definitions.iter_unchecked() {
        let tr = tr_entry.definition();
        match tr.mode {
            TriggerMode::ChangesZone | TriggerMode::ChangesZoneAll => {
                if tr.destination == Some(Zone::Battlefield) {
                    e[27] = 1.0;
                }
                if tr.origin == Some(Zone::Battlefield)
                    && matches!(tr.destination, Some(Zone::Graveyard) | None)
                {
                    e[28] = 1.0;
                }
            }
            TriggerMode::LeavesBattlefield => {
                e[28] = 1.0;
            }
            TriggerMode::Attacks
            | TriggerMode::AttackersDeclared
            | TriggerMode::AttacksOrBlocks
            | TriggerMode::EntersOrAttacks
            | TriggerMode::YouAttack
            | TriggerMode::DamageDone
            | TriggerMode::DamageDoneOnce
            | TriggerMode::DamageAll
            | TriggerMode::DamageDealtOnce
            | TriggerMode::DamageDoneOnceByController => {
                e[29] = 1.0;
            }
            TriggerMode::SpellCast
            | TriggerMode::SpellCastOrCopy
            | TriggerMode::SpellAbilityCast
            | TriggerMode::Drawn
            | TriggerMode::Phase
            | TriggerMode::PlayCard => {
                e[30] = 1.0;
            }
            _ => {}
        }
        if let Some(exec) = tr.execute.as_deref() {
            walk_ability_def_ast(exec, e, 0);
        }
    }

    // Spell & activated abilities
    for ab in obj.abilities.iter() {
        walk_ability_def_ast(ab, e, 0);
    }

    // Instant / Haste / Flash speed signal
    if is_instant(obj) || has_haste(obj) || has_flash(obj) {
        e[39] = 1.0;
    }

    // Graveyard-active keywords or graveyard-zone triggers/abilities/statics
    if is_gy_castable_or_return_obj(obj) {
        e[36] = 1.0;
    }
}

fn encode_entity(
    state: &GameState,
    perspective: PlayerId,
    obj: &GameObject,
    zone_code: u8,
    oracle: Option<&OracleTextTable>,
) -> [f32; ENTITY_DIM] {
    let mut e = [0.0f32; ENTITY_DIM];

    let owner_seat = rel_seat(state, perspective, obj.controller);
    if (0..4).contains(&owner_seat) {
        e[owner_seat as usize] = 1.0;
    }

    let on_battlefield = zone_code == ZONE_BATTLEFIELD
        || (zone_code == ZONE_PROMPT_REVEALED && obj.zone == Zone::Battlefield);

    match zone_code {
        ZONE_BATTLEFIELD => e[4] = 1.0,
        ZONE_OWN_HAND => e[5] = 1.0,
        ZONE_STACK => e[6] = 1.0,
        ZONE_PROMPT_REVEALED => match obj.zone {
            Zone::Battlefield => e[4] = 1.0,
            Zone::Hand if obj.owner == perspective => e[5] = 1.0,
            Zone::Stack => e[6] = 1.0,
            _ => e[7] = 1.0,
        },
        _ => e[7] = 1.0,
    }

    // HARD ZERO-LEAKAGE GUARD: For an opponent's face-down permanent on the battlefield,
    // NEVER read printed card identity, cost, abilities, or oracle text!
    if obj.face_down && obj.controller != perspective {
        e[10] = (obj.power.unwrap_or(2).clamp(0, 16) as f32) / 8.0;
        e[11] = (obj.toughness.unwrap_or(2).clamp(0, 16) as f32) / 8.0;
        e[12] = 1.0; // face-down 2/2 creature
        if on_battlefield && (obj.tapped || obj.summoning_sick) {
            e[14] = 1.0;
        }
        if object_in_combat(state.combat.as_ref(), obj.id) {
            e[18] = 1.0;
        }
        return e;
    }

    e[8] = if obj.is_commander { 1.0 } else { 0.0 };
    e[9] = (obj.effective_mana_value().min(10) as f32) / 5.0;
    if is_creature(obj) {
        e[10] = (obj.power.unwrap_or(0).clamp(0, 16) as f32) / 8.0;
        e[11] = (obj.toughness.unwrap_or(0).clamp(0, 16) as f32) / 8.0;
        e[12] = 1.0;
    }
    e[13] = if !is_creature(obj)
        && !is_land(obj)
        && (is_artifact(obj) || is_enchantment(obj) || is_planeswalker(obj) || is_battle(obj))
    {
        1.0
    } else {
        0.0
    };
    e[14] = if on_battlefield
        && (obj.tapped || (is_creature(obj) && obj.summoning_sick && !has_haste(obj)))
    {
        1.0
    } else {
        0.0
    };
    e[15] = if has_evasion(obj) { 1.0 } else { 0.0 };
    e[16] = if has_combat_keyword(obj) { 1.0 } else { 0.0 };
    e[17] = if has_mana_ability(obj) || has_activated_ability(obj) {
        1.0
    } else {
        0.0
    };
    e[18] = if object_in_combat(state.combat.as_ref(), obj.id) {
        1.0
    } else {
        0.0
    };
    e[19] = if zone_code == ZONE_GRAVEYARD || zone_code == ZONE_PROMPT_REVEALED {
        1.0
    } else {
        0.0
    };

    // 20..23: V5 Battle / Room / AR / KnownTop (V10.1: e[23]=1.0 for legally revealed prompt cards)
    let battle = is_battle(obj);
    let room = is_room(obj);
    e[20] = if battle || room { 1.0 } else { 0.0 };
    if battle {
        e[21] = (obj.defense.unwrap_or(0).min(10) as f32) / 10.0;
    }
    e[23] = if zone_code == ZONE_PROMPT_REVEALED {
        1.0
    } else {
        0.0
    };

    // 24..47: Structured AST ability channels
    fill_object_ast_features(obj, &mut e);

    // 48..79: 32-dim Oracle embedding
    if let Some(table) = oracle {
        let emb = table.lookup(&obj.name);
        e[48..80].copy_from_slice(&emb);
    }

    // 80..81: V9 revealed opponent hand & sac/death-value flags
    e[80] = if zone_code == ZONE_OPP_REVEALED_HAND
        || (zone_code == ZONE_PROMPT_REVEALED && obj.zone == Zone::Hand && obj.owner != perspective)
    {
        1.0
    } else {
        0.0
    };
    e[81] = if is_sac_or_death_value_obj(obj) {
        1.0
    } else {
        0.0
    };

    e
}

// ============================================================================
// V11 Universal Public Action-History Ring Buffer (HISTORY_LEN=8, HISTORY_DIM=16)
// ============================================================================

#[inline]
fn phase_to_norm(phase: Phase) -> f32 {
    let idx = match phase {
        Phase::Untap => 0.0,
        Phase::Upkeep => 1.0,
        Phase::Draw => 2.0,
        Phase::PreCombatMain => 3.0,
        Phase::BeginCombat => 4.0,
        Phase::DeclareAttackers => 5.0,
        Phase::DeclareBlockers => 6.0,
        Phase::CombatDamage => 7.0,
        Phase::EndCombat => 8.0,
        Phase::PostCombatMain => 9.0,
        Phase::End => 10.0,
        Phase::Cleanup => 11.0,
    };
    idx / 11.0
}

#[inline]
fn is_public_faceup_object(obj: &GameObject) -> bool {
    match obj.zone {
        Zone::Battlefield | Zone::Exile => !obj.face_down,
        Zone::Stack | Zone::Graveyard | Zone::Command => true,
        _ => false,
    }
}

/// One publicly visible, observer-independent non-pass game action stored in the V11 ring buffer.
///
/// HARD RULE: Every field here is derived strictly from publicly visible game events/zones;
/// opponents' hidden hands and library order are NEVER inspected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PublicHistoryEvent {
    pub actor: PlayerId,
    pub turn: u32,
    pub phase_norm: f32,
    pub active_player: PlayerId,
    pub is_play_land: bool,
    pub is_cast_spell: bool,
    pub is_activate_ability: bool,
    pub is_combat_action: bool,
    pub is_subchoice_or_discard: bool,
    pub cmc: f32,
    pub is_instant_speed: bool,
    pub is_creature_card: bool,
    pub is_noncreature_spell: bool,
    pub card_to_graveyard: bool,
    pub actor_open_mana_after: u32,
    pub stack_depth: usize,
}

/// Lightweight pre-action handle produced by [`PublicHistoryTracker::prepare_action`] before
/// `apply_interaction` mutates `GameState`, then finalized via [`PublicHistoryTracker::finish_action`]
/// without requiring any `GameState::clone()`.
#[derive(Debug, Clone)]
pub struct PendingHistoryEvent {
    event: PublicHistoryEvent,
    gy_lens: [usize; 4],
    inspect_post_ids: Vec<ObjectId>,
    ability_index: Option<usize>,
    needs_public_card_props: bool,
}

/// Cloneable ring buffer tracking up to `max_len` (default `MAX_HISTORY_LEN = 32`) publicly visible
/// non-pass game actions.
///
/// Stored newest-first (`events[0]` = most recent public event). Encoded dynamically per observer
/// via [`PublicHistoryTracker::encode_for_observer`] so `actor_is_self`, `is_own_turn`, and
/// `turns_ago_norm` are always relative to the querying player.
#[derive(Debug, Clone)]
pub struct PublicHistoryTracker {
    events: VecDeque<PublicHistoryEvent>,
    max_len: usize,
}

impl Default for PublicHistoryTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicHistoryTracker {
    pub fn new() -> Self {
        Self::with_max_len(MAX_HISTORY_LEN)
    }

    pub fn with_max_len(max_len: usize) -> Self {
        let cap = max_len.clamp(1, MAX_HISTORY_LEN);
        Self {
            events: VecDeque::with_capacity(cap),
            max_len: cap,
        }
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Push a pre-constructed [`PublicHistoryEvent`] as the newest event (index `0`), evicting the
    /// oldest entry once capacity exceeds `self.max_len`.
    pub fn push_event(&mut self, event: PublicHistoryEvent) {
        let cap = self.max_len.clamp(1, MAX_HISTORY_LEN);
        while self.events.len() >= cap {
            self.events.pop_back();
        }
        self.events.push_front(event);
    }

    /// Slice-like view of stored events (newest-first: index `0` = most recent).
    pub fn events(&self) -> &VecDeque<PublicHistoryEvent> {
        &self.events
    }

    /// Capture strictly public pre-action metadata before `apply_interaction` mutates `state`.
    /// Returns `None` for trivial `PassPriority`, empty combat declarations, manual mana-tapping,
    /// pre-game mulligan/play-draw setup, and UI/meta commands.
    pub fn prepare_action(
        state_before: &GameState,
        actor: PlayerId,
        action: &GameAction,
    ) -> Option<PendingHistoryEvent> {
        // Never log pre-game mulligan / play-draw / opening-hand bottoming (bottomed cards are hidden).
        if matches!(
            state_before.waiting_for,
            WaitingFor::MulliganDecision { .. }
                | WaitingFor::OpeningHandBottomCards { .. }
                | WaitingFor::BetweenGamesChoosePlayDraw { .. }
                | WaitingFor::ChooseStartingPlayer { .. }
        ) {
            return None;
        }

        // Skip trivial PassPriority, empty combat declarations, manual mana tapping, and meta actions.
        match action {
            GameAction::PassPriority
            | GameAction::MulliganDecision { .. }
            | GameAction::ChoosePlayDraw { .. }
            | GameAction::ChooseStartingPlayer { .. }
            | GameAction::ChooseDrawStepPlayer { .. }
            | GameAction::SubmitSideboard { .. }
            | GameAction::ReorderHand { .. }
            | GameAction::TapLandForMana { .. }
            | GameAction::ActivateManaSource { .. }
            | GameAction::UntapLandForMana { .. }
            | GameAction::SpendPoolMana { .. }
            | GameAction::UnspendPoolMana { .. }
            | GameAction::TapForConvoke { .. }
            | GameAction::HarmonizeTap { .. }
            | GameAction::BackToManaPayment
            | GameAction::CancelCast
            | GameAction::SetAutoPass { .. }
            | GameAction::CancelAutoPass
            | GameAction::SetPhaseStops { .. }
            | GameAction::SetPriorityPassingMode { .. }
            | GameAction::SetPriorityYield { .. }
            | GameAction::SetMayTriggerAutoChoice { .. }
            | GameAction::SetTriggerOrderTemplate { .. }
            | GameAction::SetReplacementAutoChoice { .. }
            | GameAction::Concede { .. }
            | GameAction::UnAction { .. } => return None,
            GameAction::DeclareAttackers { attacks, .. } if attacks.is_empty() => return None,
            GameAction::DeclareBlockers { assignments } if assignments.is_empty() => return None,
            _ => {}
        }

        let mut gy_lens = [0usize; 4];
        for s in 0..state_before.players.len().min(4) {
            gy_lens[s] = state_before.players[s].graveyard.len();
        }

        let mut event = PublicHistoryEvent {
            actor,
            turn: state_before.turn_number,
            phase_norm: phase_to_norm(state_before.phase),
            active_player: state_before.active_player,
            is_play_land: false,
            is_cast_spell: false,
            is_activate_ability: false,
            is_combat_action: false,
            is_subchoice_or_discard: false,
            cmc: 0.0,
            is_instant_speed: false,
            is_creature_card: false,
            is_noncreature_spell: false,
            card_to_graveyard: false,
            actor_open_mana_after: 0,
            stack_depth: 0,
        };

        let mut inspect_post_ids = Vec::new();
        let mut ability_index = None;
        let mut needs_public_card_props = false;

        match action {
            GameAction::PlayLand { .. } => {
                event.is_play_land = true;
            }
            GameAction::CastSpell { .. }
            | GameAction::CastSpellForFree { .. }
            | GameAction::CastSpellAsMiracle { .. }
            | GameAction::CastSpellAsMadness { .. }
            | GameAction::CastSpellAsSneak { .. }
            | GameAction::CastSpellAsWebSlinging { .. }
            | GameAction::CastPreparedCopy { .. }
            | GameAction::CastParadigmCopy { .. } => {
                event.is_cast_spell = true;
                let is_prepared = matches!(action, GameAction::CastPreparedCopy { .. });
                if let Some(oid) = action.source_object() {
                    if let Some(obj) = state_before.objects.get(&oid) {
                        if !obj.face_down {
                            if is_prepared {
                                if let Some(bf) = obj
                                    .double_faced_token_alternative
                                    .as_ref()
                                    .or(obj.back_face.as_ref())
                                {
                                    let b_creat =
                                        bf.card_types.core_types.contains(&CoreType::Creature);
                                    let b_land = bf.card_types.core_types.contains(&CoreType::Land);
                                    let b_inst =
                                        bf.card_types.core_types.contains(&CoreType::Instant);
                                    let b_flash = bf.keywords.contains(&Keyword::Flash);
                                    event.cmc = bf.mana_cost.mana_value() as f32;
                                    event.is_instant_speed = b_inst || b_flash;
                                    event.is_creature_card = b_creat;
                                    event.is_noncreature_spell = !b_creat && !b_land;
                                } else {
                                    event.cmc = obj.effective_mana_value() as f32;
                                    event.is_instant_speed = is_instant(obj) || has_flash(obj);
                                    event.is_creature_card = is_creature(obj);
                                    event.is_noncreature_spell = !is_creature(obj) && !is_land(obj);
                                }
                            } else {
                                event.cmc = obj.effective_mana_value() as f32;
                                event.is_instant_speed = is_instant(obj) || has_flash(obj);
                                event.is_creature_card = is_creature(obj);
                                event.is_noncreature_spell = !is_creature(obj) && !is_land(obj);
                            }
                        }
                    }
                }
            }
            GameAction::PlayFaceDown { .. } => {
                // Face-down morph/disguise spell on the stack is publicly a 2/2 creature for {3};
                // NEVER inspect hidden printed card properties.
                event.is_cast_spell = true;
                event.cmc = 3.0;
                event.is_creature_card = true;
            }
            GameAction::Foretell { .. } => {
                // Foretell exiles a card face-down for {2}; NEVER inspect hidden card properties.
                event.is_subchoice_or_discard = true;
                event.cmc = 2.0;
            }
            GameAction::ActivateAbility {
                source_id,
                ability_index: ab_idx,
                ..
            } => {
                event.is_activate_ability = true;
                ability_index = Some(*ab_idx);
                if let Some(obj) = state_before.objects.get(source_id) {
                    if is_public_faceup_object(obj) {
                        event.cmc = obj.effective_mana_value() as f32;
                        event.is_creature_card = is_creature(obj);
                        event.is_instant_speed = obj.abilities.get(*ab_idx).is_some_and(|ab| {
                            let is_loyalty =
                                ab.cost.as_ref().and_then(ability_cost_loyalty_delta).is_some();
                            let as_sorcery = ab
                                .activation_restrictions
                                .iter()
                                .any(|r| matches!(r, ActivationRestriction::AsSorcery));
                            !is_loyalty && !as_sorcery
                        });
                    } else {
                        // Hidden-zone activation (e.g. cycling/channel from hand): inspect ONLY
                        // after the card moves to a public zone in `state_after`!
                        inspect_post_ids.push(*source_id);
                        needs_public_card_props = true;
                    }
                }
            }
            GameAction::Equip { .. }
            | GameAction::CrewVehicle { .. }
            | GameAction::SaddleMount { .. }
            | GameAction::ActivateStation { .. }
            | GameAction::UnlockRoomDoor { .. }
            | GameAction::TurnFaceUp { .. }
            | GameAction::ActivateNinjutsu { .. }
            | GameAction::CompanionToHand
            | GameAction::RollPlanarDie => {
                event.is_activate_ability = true;
                event.is_instant_speed = matches!(
                    action,
                    GameAction::CrewVehicle { .. }
                        | GameAction::TurnFaceUp { .. }
                        | GameAction::ActivateNinjutsu { .. }
                );
                if let Some(sid) = action.source_object() {
                    if let Some(obj) = state_before.objects.get(&sid) {
                        if is_public_faceup_object(obj) {
                            event.cmc = obj.effective_mana_value() as f32;
                            event.is_creature_card = is_creature(obj);
                        } else {
                            inspect_post_ids.push(sid);
                            needs_public_card_props = true;
                        }
                    }
                }
            }
            GameAction::DeclareAttackers { attacks, .. } => {
                event.is_combat_action = true;
                event.is_creature_card = true;
                let mut max_cmc = 0.0f32;
                for (oid, _) in attacks {
                    if let Some(obj) = state_before.objects.get(oid) {
                        if is_public_faceup_object(obj) {
                            max_cmc = max_cmc.max(obj.effective_mana_value() as f32);
                        }
                    }
                }
                event.cmc = max_cmc;
            }
            GameAction::DeclareBlockers { assignments } => {
                event.is_combat_action = true;
                event.is_creature_card = true;
                let mut max_cmc = 0.0f32;
                for (blocker_id, _) in assignments {
                    if let Some(obj) = state_before.objects.get(blocker_id) {
                        if is_public_faceup_object(obj) {
                            max_cmc = max_cmc.max(obj.effective_mana_value() as f32);
                        }
                    }
                }
                event.cmc = max_cmc;
            }
            _ => {
                event.is_subchoice_or_discard = true;
                needs_public_card_props = true;
                match action {
                    GameAction::SelectCards { cards } => {
                        for &oid in cards.iter().take(4) {
                            inspect_post_ids.push(oid);
                        }
                    }
                    GameAction::ChooseTarget {
                        target: Some(TargetRef::Object(oid)),
                    } => {
                        inspect_post_ids.push(*oid);
                    }
                    GameAction::SelectTargets { targets } => {
                        for t in targets.iter().take(4) {
                            if let TargetRef::Object(oid) = t {
                                inspect_post_ids.push(*oid);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        Some(PendingHistoryEvent {
            event,
            gy_lens,
            inspect_post_ids,
            ability_index,
            needs_public_card_props,
        })
    }

    /// Finalize a [`PendingHistoryEvent`] using strictly public post-action board/graveyard/stack
    /// state and push it onto the newest-first ring buffer.
    pub fn finish_action(&mut self, mut pending: PendingHistoryEvent, state_after: &GameState) {
        let mut gy_grew = false;
        let mut newly_in_gy: Option<ObjectId> = None;
        for s in 0..state_after.players.len().min(4) {
            let new_len = state_after.players[s].graveyard.len();
            if new_len > pending.gy_lens[s] {
                gy_grew = true;
                if newly_in_gy.is_none() {
                    newly_in_gy = state_after.players[s].graveyard.iter().next_back().copied();
                }
            }
        }
        pending.event.card_to_graveyard = gy_grew;

        if pending.needs_public_card_props {
            // ONLY inspect objects that are publicly face-up in `state_after` (Battlefield/Stack/
            // Graveyard/Command/face-up Exile). Cards kept in Hand or Library (e.g. Scry/Dig/
            // Surveil-to-top) are NEVER inspected!
            let mut public_obj: Option<&GameObject> = None;
            for oid in &pending.inspect_post_ids {
                if let Some(obj) = state_after.objects.get(oid) {
                    if is_public_faceup_object(obj) {
                        public_obj = Some(obj);
                        break;
                    }
                }
            }
            if public_obj.is_none() {
                if let Some(gy_oid) = newly_in_gy {
                    if let Some(obj) = state_after.objects.get(&gy_oid) {
                        if is_public_faceup_object(obj) {
                            public_obj = Some(obj);
                        }
                    }
                }
            }
            if let Some(obj) = public_obj {
                pending.event.cmc = obj.effective_mana_value() as f32;
                pending.event.is_creature_card = is_creature(obj);
                if pending.event.is_activate_ability {
                    if let Some(ab_idx) = pending.ability_index {
                        pending.event.is_instant_speed =
                            obj.abilities.get(ab_idx).is_some_and(|ab| {
                                let is_loyalty = ab
                                    .cost
                                    .as_ref()
                                    .and_then(ability_cost_loyalty_delta)
                                    .is_some();
                                let as_sorcery = ab
                                    .activation_restrictions
                                    .iter()
                                    .any(|r| matches!(r, ActivationRestriction::AsSorcery));
                                !is_loyalty && !as_sorcery
                            });
                    }
                } else {
                    pending.event.is_instant_speed = is_instant(obj) || has_flash(obj);
                    pending.event.is_noncreature_spell = !is_creature(obj) && !is_land(obj);
                }
            }
        }

        pending.event.actor_open_mana_after =
            public_available_mana(state_after, pending.event.actor);
        pending.event.stack_depth = state_after.stack.len();
        self.push_event(pending.event);
    }

    /// Convenience helper combining [`Self::prepare_action`] and [`Self::finish_action`] when both
    /// pre-action and post-action `GameState`s are available.
    pub fn record_action(
        &mut self,
        state_before: &GameState,
        state_after: &GameState,
        actor: PlayerId,
        action: &GameAction,
    ) {
        if let Some(pending) = Self::prepare_action(state_before, actor, action) {
            self.finish_action(pending, state_after);
        }
    }

    /// Encode the public action-history ring buffer relative to `observer` and `cur_turn`.
    ///
    /// Always returns `>= 1` row (a single zero dummy row with mask `0.0` when empty),
    /// ordered **newest-first** (index `0` = most recent public event).
    pub fn encode_for_observer(
        &self,
        observer: PlayerId,
        cur_turn: u32,
    ) -> (Vec<[f32; HISTORY_DIM]>, Vec<f32>) {
        self.encode_for_observer_capped(observer, cur_turn, self.max_len)
    }

    /// Encode up to `max_len` newest public history events relative to `observer` and `cur_turn`.
    pub fn encode_for_observer_capped(
        &self,
        observer: PlayerId,
        cur_turn: u32,
        max_len: usize,
    ) -> (Vec<[f32; HISTORY_DIM]>, Vec<f32>) {
        if self.events.is_empty() {
            return (vec![[0.0; HISTORY_DIM]], vec![0.0]);
        }
        let cap = max_len.min(self.max_len).clamp(1, MAX_HISTORY_LEN);
        let n = self.events.len().min(cap);
        let mut rows = Vec::with_capacity(n);
        let mut mask = Vec::with_capacity(n);
        for ev in self.events.iter().take(n) {
            let mut f = [0.0f32; HISTORY_DIM];
            f[0] = if ev.actor == observer { 1.0 } else { 0.0 };
            f[1] = ((cur_turn.saturating_sub(ev.turn)) as f32 / 4.0).clamp(0.0, 1.0);
            f[2] = ev.phase_norm.clamp(0.0, 1.0);
            f[3] = if ev.active_player == observer { 1.0 } else { 0.0 };
            f[4] = if ev.is_play_land { 1.0 } else { 0.0 };
            f[5] = if ev.is_cast_spell { 1.0 } else { 0.0 };
            f[6] = if ev.is_activate_ability { 1.0 } else { 0.0 };
            f[7] = if ev.is_combat_action { 1.0 } else { 0.0 };
            f[8] = if ev.is_subchoice_or_discard { 1.0 } else { 0.0 };
            f[9] = (ev.cmc / 8.0).clamp(0.0, 1.0);
            f[10] = if ev.is_instant_speed { 1.0 } else { 0.0 };
            f[11] = if ev.is_creature_card { 1.0 } else { 0.0 };
            f[12] = if ev.is_noncreature_spell { 1.0 } else { 0.0 };
            f[13] = if ev.card_to_graveyard { 1.0 } else { 0.0 };
            f[14] = ((ev.actor_open_mana_after as f32) / 8.0).clamp(0.0, 1.0);
            f[15] = ((ev.stack_depth as f32) / 4.0).clamp(0.0, 1.0);
            rows.push(f);
            mask.push(1.0);
        }
        (rows, mask)
    }
}

// ============================================================================
// Public Exported API
// ============================================================================

/// Strictly player-visible V9/V11 state encoding (`GLOBAL_DIM=52`, `OPP_SLOTS=3 x 30`,
/// `SELF_DECK=56`, `MAX_ENTITIES=64 x 82`, empty dummy `HISTORY=1 x 16`).
///
/// Backward-compatible wrapper around [`encode_state_with_history`] passing `history = None`.
/// NEVER reads opponents' hidden hands or any library order!
pub fn encode_state(
    state: &GameState,
    perspective: PlayerId,
    self_deck_profile: &[f32; DECK_DIM],
    oracle: Option<&OracleTextTable>,
) -> EncodedState {
    encode_state_with_history(state, perspective, self_deck_profile, oracle, None)
}

/// Strictly player-visible V11 state encoding with optional [`PublicHistoryTracker`]
/// (`GLOBAL_DIM=52`, `OPP_SLOTS=3 x 30`, `SELF_DECK=56`, `MAX_ENTITIES=64 x 82`,
/// `HISTORY=1..=8 x 16`).
///
/// NEVER reads opponents' hidden hands or any library order!
pub fn encode_state_with_history(
    state: &GameState,
    perspective: PlayerId,
    self_deck_profile: &[f32; DECK_DIM],
    oracle: Option<&OracleTextTable>,
    history_tracker: Option<&PublicHistoryTracker>,
) -> EncodedState {
    let mut global = [0.0f32; GLOBAL_DIM];
    let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
    let mut seat_alive = [0.0f32; 4];

    let (history, history_mask) = match history_tracker {
        Some(tracker) => tracker.encode_for_observer(perspective, state.turn_number),
        None => (vec![[0.0; HISTORY_DIM]], vec![0.0]),
    };

    let Some(own) = state.players.get(perspective.0 as usize) else {
        return EncodedState {
            global,
            opponents,
            seat_alive,
            self_deck: *self_deck_profile,
            entities: vec![[0.0; ENTITY_DIM]],
            entity_mask: vec![0.0],
            entity_object_ids: vec![0],
            history,
            history_mask,
        };
    };

    let start_life = starting_life(state);
    let l_cap = life_cap(start_life);
    let life_div = start_life as f32;
    let n_players = state.players.len().max(2);

    seat_alive[0] = if player_alive(own) { 1.0 } else { 0.0 };

    // Global 0..6
    global[0] = (state.turn_number.min(40) as f32) / 20.0;
    global[1] = if state.active_player == perspective {
        1.0
    } else {
        0.0
    };
    global[2] = if state.phase == Phase::PreCombatMain {
        1.0
    } else {
        0.0
    };
    global[3] = if state.phase.is_combat() { 1.0 } else { 0.0 };
    global[4] = if state.phase == Phase::PostCombatMain {
        1.0
    } else {
        0.0
    };
    global[5] = (state.stack.len().min(5) as f32) / 5.0;
    global[6] = (own.life.clamp(0, l_cap) as f32) / life_div;

    // Pre-aggregate public battlefield stats per player in one single pass (O(|BF|), zero hidden reads)
    let mut lands_total = [0u32; 4];
    let mut lands_untapped = [0u32; 4];
    let mut nonland_mana_untapped = [0u32; 4];
    let mut creatures_cnt = [0u32; 4];
    let mut power_total = [0u32; 4];
    let mut untapped_power = [0u32; 4];
    let mut tough_total = [0u32; 4];
    let mut other_perms = [0u32; 4];
    let mut cmd_on_board = [false; 4];
    let mut open_blue = [0u32; 4];
    let mut open_bw = [0u32; 4];
    let mut own_unlocked_rooms = 0u32;

    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        let seat = obj.controller.0 as usize;
        if seat >= 4 {
            continue;
        }
        let hidden_fd = obj.face_down && obj.controller != perspective;
        if !hidden_fd && obj.is_commander {
            cmd_on_board[seat] = true;
        }
        if !hidden_fd && is_land(obj) {
            lands_total[seat] += 1;
            if !obj.tapped {
                lands_untapped[seat] += 1;
                let cm = public_produced_color_mask(obj);
                if (cm & (1 << 1)) != 0 {
                    open_blue[seat] += 1;
                }
                if (cm & ((1 << 0) | (1 << 2))) != 0 {
                    open_bw[seat] += 1;
                }
            }
        } else {
            if !hidden_fd && !obj.tapped && has_mana_ability(obj) {
                if !is_creature(obj) || !obj.summoning_sick || has_haste(obj) {
                    nonland_mana_untapped[seat] += 1;
                    let cm = public_produced_color_mask(obj);
                    if (cm & (1 << 1)) != 0 {
                        open_blue[seat] += 1;
                    }
                    if (cm & ((1 << 0) | (1 << 2))) != 0 {
                        open_bw[seat] += 1;
                    }
                }
            }
            if hidden_fd || is_creature(obj) {
                let p = if hidden_fd {
                    obj.power.unwrap_or(2).max(0) as u32
                } else {
                    obj.power.unwrap_or(0).max(0) as u32
                };
                let t = if hidden_fd {
                    obj.toughness.unwrap_or(2).max(0) as u32
                } else {
                    obj.toughness.unwrap_or(0).max(0) as u32
                };
                creatures_cnt[seat] += 1;
                power_total[seat] += p;
                tough_total[seat] += t;
                if !obj.tapped {
                    untapped_power[seat] += p;
                }
            } else {
                other_perms[seat] += 1;
                if obj.controller == perspective && is_room(obj) {
                    own_unlocked_rooms += 1;
                }
            }
        }
    }

    // Public commander-in-command-zone check
    let mut own_cmd_in_command = false;
    for id in &state.command_zone {
        if let Some(obj) = state.objects.get(id) {
            if obj.owner == perspective && obj.is_commander {
                own_cmd_in_command = true;
            }
        }
    }

    // Commander damage tracking (public)
    let mut max_cmd_dmg_to_me = 0u32;
    let mut opp_cmd_dmg_to_me = [0u32; 4];
    let mut my_cmd_dmg_to_opp = [0u32; 4];
    for entry in &state.commander_damage {
        let cmd_owner = state
            .objects
            .get(&entry.commander)
            .map(|o| o.owner)
            .or_else(|| state.commander_cast_owners.get(&entry.commander).copied());
        if entry.player == perspective {
            max_cmd_dmg_to_me = max_cmd_dmg_to_me.max(entry.damage);
            if let Some(owner) = cmd_owner {
                let oi = owner.0 as usize;
                if oi < 4 {
                    opp_cmd_dmg_to_me[oi] = opp_cmd_dmg_to_me[oi].max(entry.damage);
                }
            }
        } else if cmd_owner == Some(perspective) {
            let vi = entry.player.0 as usize;
            if vi < 4 {
                my_cmd_dmg_to_opp[vi] = my_cmd_dmg_to_opp[vi].max(entry.damage);
            }
        }
    }

    // Public hostile targeting (current combat or stack)
    let mut attacked_or_targeted_me = [false; 4];
    if let Some(combat) = &state.combat {
        for atk in &combat.attackers {
            if atk.defending_player == perspective {
                if let Some(a_obj) = state.objects.get(&atk.object_id) {
                    let s = a_obj.controller.0 as usize;
                    if s < 4 {
                        attacked_or_targeted_me[s] = true;
                    }
                }
            }
        }
    }
    for se in &state.stack {
        let cs = se.controller.0 as usize;
        if cs < 4 && se.controller != perspective {
            if let Some(ab) = se.ability() {
                for t in &ab.targets {
                    let hits_me = match t {
                        TargetRef::Player(pid) => *pid == perspective,
                        TargetRef::Object(oid) => state
                            .objects
                            .get(oid)
                            .is_some_and(|o| o.controller == perspective),
                    };
                    if hits_me {
                        attacked_or_targeted_me[cs] = true;
                    }
                }
            }
        }
    }

    // Mulligan counts (public if in MulliganDecision, else 0)
    let mut mull_counts = [0u32; 4];
    if let WaitingFor::MulliganDecision { pending, .. } = &state.waiting_for {
        for entry in pending {
            let s = entry.player.0 as usize;
            if s < 4 {
                mull_counts[s] = entry.mulligan_count as u32;
            }
        }
    }

    // Populate opponent slots (strictly public!)
    let ordered_opps = ordered_opponents(state, perspective);
    let mut min_opp_life = l_cap;
    let mut max_opp_life = 0i32;
    let mut alive_opps = 0u32;
    let mut opp_creatures_total = 0u32;
    let mut opp_power_total = 0u32;
    let mut max_opp_power = 0u32;
    let mut opp_untapped_power_sum = 0u32;

    for (slot, opp_opt) in ordered_opps.iter().enumerate() {
        let Some(opp_id) = *opp_opt else { continue };
        let Some(opp) = state.players.get(opp_id.0 as usize) else {
            continue;
        };
        if !player_alive(opp) {
            continue;
        }
        let oi = opp_id.0 as usize;
        alive_opps += 1;
        seat_alive[slot + 1] = 1.0;

        let life = opp.life.clamp(0, l_cap);
        min_opp_life = min_opp_life.min(life);
        max_opp_life = max_opp_life.max(life);

        opp_creatures_total += creatures_cnt[oi];
        opp_power_total += power_total[oi];
        max_opp_power = max_opp_power.max(power_total[oi]);
        opp_untapped_power_sum += untapped_power[oi];

        // Opponent public graveyard instant/sorcery ratio
        let mut o_gy_inst_sorc = 0u32;
        for gid in &opp.graveyard {
            if let Some(gobj) = state.objects.get(gid) {
                if is_instant_or_sorcery(gobj) {
                    o_gy_inst_sorc += 1;
                }
            }
        }
        let o_gy_ratio = if !opp.graveyard.is_empty() {
            (o_gy_inst_sorc as f32) / (opp.graveyard.len() as f32)
        } else {
            0.0
        };

        let opp_dungeons = state
            .dungeon_progress
            .get(&opp_id)
            .map(|d| d.completed.len() as u32)
            .unwrap_or(0);

        let f = &mut opponents[slot];
        f[0] = 1.0;
        f[1] = ((slot + 1) as f32) / 3.0;
        f[2] = if state.active_player == opp_id { 1.0 } else { 0.0 };
        f[3] = (life as f32) / life_div;
        // STRICT PUBLIC COUNT ONLY — NEVER reads opponent hand contents!
        f[4] = (opp.hand.len().min(10) as f32) / 7.0;
        f[5] = (lands_total[oi].min(15) as f32) / 10.0;
        f[6] = (lands_untapped[oi].min(15) as f32) / 10.0;
        f[7] = (nonland_mana_untapped[oi].min(8) as f32) / 4.0;
        f[8] = (creatures_cnt[oi].min(12) as f32) / 6.0;
        f[9] = (power_total[oi].min(40) as f32) / 20.0;
        f[10] = (tough_total[oi].min(40) as f32) / 20.0;
        f[11] = (other_perms[oi].min(10) as f32) / 6.0;
        f[12] = if cmd_on_board[oi] { 1.0 } else { 0.0 };
        f[13] = (opp_cmd_dmg_to_me[oi].min(21) as f32) / 21.0;
        f[14] = (my_cmd_dmg_to_opp[oi].min(21) as f32) / 21.0;
        f[15] = (opp.graveyard.len().min(30) as f32) / 15.0;
        // V5 opponent dims 16..19
        f[16] = if state.initiative == Some(opp_id) { 1.0 } else { 0.0 };
        f[17] = if state.monarch == Some(opp_id) { 1.0 } else { 0.0 };
        f[18] = (opp.poison_counters.min(10) as f32) / 10.0;
        f[19] = (opp_dungeons.min(4) as f32) / 4.0;
        // V8 public history dims 20..25
        let open_mana_opp = lands_untapped[oi] + nonland_mana_untapped[oi];
        f[20] = if opp.spells_cast_last_turn <= 1 && open_mana_opp >= 2 {
            0.5
        } else {
            0.0
        };
        f[21] = (open_blue[oi].min(6) as f32) / 6.0;
        f[22] = (open_bw[oi].min(6) as f32) / 6.0;
        f[23] = (opp.spells_cast_last_turn.min(6) as f32) / 6.0;
        f[24] = o_gy_ratio;
        f[25] = if attacked_or_targeted_me[oi] { 1.0 } else { 0.0 };
        // V9 opponent dims 26..29
        f[26] = if opp.turns_taken >= 2 && lands_total[oi] < opp.turns_taken {
            1.0
        } else {
            0.0
        };
        f[27] = (opp.cards_drawn_this_turn.min(4) as f32) / 4.0;
        f[28] = if own.opponent_spells_cast_since_own_last_turn > 0 {
            1.0
        } else {
            0.0
        };
        f[29] = (mull_counts[oi].min(4) as f32) / 4.0;
    }

    if alive_opps == 0 {
        min_opp_life = 0;
        max_opp_life = 0;
    }

    let me = perspective.0 as usize;
    global[7] = (min_opp_life as f32) / life_div;
    global[8] = (max_opp_life as f32) / life_div;
    global[9] = (alive_opps as f32) / 3.0;
    global[10] = (own.hand.len().min(10) as f32) / 7.0;
    global[11] = (lands_total[me].min(15) as f32) / 10.0;
    global[12] = (lands_untapped[me].min(15) as f32) / 10.0;
    global[13] = ((own.lands_played_this_turn as u32).min(2) as f32) / 2.0;
    global[14] = (creatures_cnt[me].min(12) as f32) / 6.0;
    global[15] = (power_total[me].min(40) as f32) / 20.0;
    global[16] = (tough_total[me].min(40) as f32) / 20.0;
    global[17] = (other_perms[me].min(10) as f32) / 6.0;
    global[18] = (opp_creatures_total.min(24) as f32) / 12.0;
    global[19] = (opp_power_total.min(80) as f32) / 30.0;
    global[20] = (max_opp_power.min(40) as f32) / 20.0;
    global[21] = if cmd_on_board[me] { 1.0 } else { 0.0 };
    global[22] = if own_cmd_in_command { 1.0 } else { 0.0 };
    global[23] = (own.graveyard.len().min(30) as f32) / 15.0;

    let own_cmd_casts: u32 = state
        .commander_cast_count
        .iter()
        .filter(|(oid, _)| state.commander_cast_owners.get(oid) == Some(&perspective))
        .map(|(_, &cnt)| cnt)
        .sum();
    let (_, surface_code) = surface_for_waiting_for(&state.waiting_for);
    global[24] = (nonland_mana_untapped[me].min(8) as f32) / 4.0;
    global[25] = (own_cmd_casts.min(5) as f32) / 5.0;
    global[26] = (max_cmd_dmg_to_me.min(21) as f32) / 21.0;
    global[27] = surface_code;

    // V5 Global 28..43
    let (own_dungeons_done, own_in_last_room) = state
        .dungeon_progress
        .get(&perspective)
        .map(|dp| {
            let in_last = dp.current_dungeon.is_some() && dp.current_room >= 5;
            (dp.completed.len() as u32, in_last)
        })
        .unwrap_or((0, false));
    global[28] = (own_dungeons_done.min(4) as f32) / 4.0;
    global[29] = if own_in_last_room { 1.0 } else { 0.0 };
    global[30] = 0.0;
    global[31] = if state.initiative == Some(perspective) {
        1.0
    } else {
        0.0
    };
    global[32] = if state.monarch == Some(perspective) {
        1.0
    } else {
        0.0
    };
    global[33] = (own.poison_counters.min(10) as f32) / 10.0;
    global[34] = ((state.spells_cast_this_turn as u32).min(10) as f32) / 10.0;
    // V10.1: exact phase granularity — End step
    global[35] = if state.phase == Phase::End { 1.0 } else { 0.0 };

    let floating = own.mana_pool.total() as u32;
    let true_avail = lands_untapped[me] + nonland_mana_untapped[me] + floating;
    // Own hand ONLY: check for free counterspell readiness
    let own_free_counter = own.hand.iter().any(|id| {
        state.objects.get(id).is_some_and(|obj| {
            is_counterspell_obj(obj) && obj.effective_mana_value() == 0
        })
    });
    global[36] = (true_avail.min(20) as f32) / 10.0;
    global[37] = (floating.min(12) as f32) / 6.0;
    global[38] = if own_free_counter { 1.0 } else { 0.0 };
    global[39] = (own_unlocked_rooms.min(6) as f32) / 6.0;

    // Own public graveyard objective metrics (pure rules-AST/keyword checks, ZERO card-name checks)
    let mut own_gy_creat_veh = 0u32;
    let mut own_gy_inst_sorc = 0u32;
    let mut own_gy_castable_or_return = 0u32;
    let mut own_gy_big_creat_or_veh = false;
    for gid in &own.graveyard {
        if let Some(gobj) = state.objects.get(gid) {
            if is_creature(gobj) || is_vehicle(gobj) {
                own_gy_creat_veh += 1;
                if gobj.effective_mana_value() >= 5 {
                    own_gy_big_creat_or_veh = true;
                }
            }
            if is_instant_or_sorcery(gobj) {
                own_gy_inst_sorc += 1;
            }
            if !is_land(gobj) && is_gy_castable_or_return_obj(gobj) {
                own_gy_castable_or_return += 1;
            }
        }
    }
    let own_gy_cv_ratio = if !own.graveyard.is_empty() {
        (own_gy_creat_veh as f32) / (own.graveyard.len() as f32)
    } else {
        0.0
    };
    let own_gy_inst_sorc_ratio = if !own.graveyard.is_empty() {
        (own_gy_inst_sorc as f32) / (own.graveyard.len() as f32)
    } else {
        0.0
    };

    // V10.1 objective globals 40..43
    global[40] = if matches!(state.phase, Phase::Untap | Phase::Upkeep | Phase::Draw) {
        1.0
    } else {
        0.0
    };
    global[41] = waiting_prompt_polarity(state, perspective);
    global[42] = own_gy_inst_sorc_ratio;
    global[43] = (own_gy_castable_or_return.min(4) as f32) / 4.0;

    // V9 Global 44..51
    let own_inst_sorc_cast = state
        .spells_cast_this_turn_by_player
        .get(&perspective)
        .map(|recs| {
            recs.iter()
                .filter(|r| {
                    r.core_types.contains(&CoreType::Instant)
                        || r.core_types.contains(&CoreType::Sorcery)
                })
                .count() as u32
        })
        .unwrap_or(0);
    let on_the_play = state
        .seat_order
        .first()
        .map(|&first| first == perspective)
        .unwrap_or(perspective == PlayerId(0));
    global[44] = if on_the_play { 1.0 } else { 0.0 };
    global[45] = (mull_counts[me].min(4) as f32) / 4.0;
    global[46] = (own_inst_sorc_cast.min(4) as f32) / 4.0;
    global[47] = own_gy_cv_ratio;
    // V10.1 purified objective GY payoff check (ZERO hardcoded card names)
    global[48] = if own_gy_castable_or_return > 0 || own_gy_big_creat_or_veh {
        1.0
    } else {
        0.0
    };
    global[49] = if own.turns_taken >= 2
        && lands_total[me] < own.turns_taken
        && own.lands_played_this_turn == 0
    {
        1.0
    } else {
        0.0
    };
    let own_life_denom = own.life.max(1) as f32;
    global[50] = (((own.life as f32) - (opp_untapped_power_sum as f32)) / own_life_denom)
        .clamp(-1.0, 1.0);
    global[51] = (((n_players as f32) - 2.0) / 2.0).clamp(0.0, 1.0);

    // Self-deck profile: keep order-invariant deck profile, update slot 0 with public library count ratio
    let mut self_deck = *self_deck_profile;
    let init_deck_size = own.starting_deck_size.max(60) as f32;
    self_deck[0] = ((own.library.len() as f32) / init_deck_size).clamp(0.0, 1.0);

    // Collect strictly player-visible entities (Top MAX_ENTITIES=64)
    fn insert_cand<'a>(
        map: &mut HashMap<u64, (&'a GameObject, u8, i32)>,
        obj: &'a GameObject,
        zc: u8,
        prio: i32,
    ) {
        let key = obj.id.0;
        match map.get(&key) {
            Some(&(_, _, old_p)) if old_p >= prio => {}
            _ => {
                map.insert(key, (obj, zc, prio));
            }
        }
    }

    let mut best_by_id: HashMap<u64, (&GameObject, u8, i32)> = HashMap::with_capacity(64);

    // 1. Public Stack
    for se in &state.stack {
        if let Some(obj) = state.objects.get(&se.source_id) {
            let prio = 980 + (obj.effective_mana_value().min(12) as i32) * 5;
            insert_cand(&mut best_by_id, obj, ZONE_STACK, prio);
        }
    }

    // 2. Public Command Zone
    for id in &state.command_zone {
        if let Some(obj) = state.objects.get(id) {
            let prio = 900 + (obj.effective_mana_value().min(12) as i32) * 3;
            insert_cand(&mut best_by_id, obj, ZONE_COMMAND, prio);
        }
    }

    // 3. Public Battlefield
    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        let hidden_fd = obj.face_down && obj.controller != perspective;
        if !hidden_fd && is_basic_land(obj) && !is_creature(obj) {
            continue;
        }
        let in_combat = object_in_combat(state.combat.as_ref(), obj.id);
        let mut prio = if in_combat {
            840
        } else if !hidden_fd && is_land(obj) {
            220
        } else {
            520
        };
        if !hidden_fd {
            if obj.is_commander {
                prio += 400;
            }
            if is_planeswalker(obj) || is_battle(obj) || is_room(obj) {
                prio += 110;
            }
            prio += (obj.effective_mana_value().min(12) as i32) * 10;
            if is_creature(obj) {
                prio += obj.power.unwrap_or(0).max(0) * 8 + obj.toughness.unwrap_or(0).max(0) * 3;
            }
            if has_evasion(obj) {
                prio += 20;
            }
            if has_combat_keyword(obj) {
                prio += 20;
            }
            if !obj.static_definitions.iter_unchecked().next().is_none()
                || !obj.trigger_definitions.iter_unchecked().next().is_none()
            {
                prio += 30;
            }
        }
        insert_cand(&mut best_by_id, obj, ZONE_BATTLEFIELD, prio);
    }

    // 4. Public Graveyards + Legally Revealed Opponent Hand Cards ONLY
    for pl in &state.players {
        if !player_alive(pl) {
            continue;
        }
        for gid in &pl.graveyard {
            let Some(obj) = state.objects.get(gid) else {
                continue;
            };
            if is_land(obj) {
                continue;
            }
            let base = if pl.id == perspective { 190 } else { 140 };
            let prio = base
                + (obj.effective_mana_value().min(10) as i32) * 6
                + if is_creature(obj) {
                    obj.power.unwrap_or(0).max(0) * 4
                } else {
                    0
                };
            insert_cand(&mut best_by_id, obj, ZONE_GRAVEYARD, prio);
        }
        // Strictly gated: ONLY opponent hand cards explicitly in `revealed_cards` / `public_revealed_cards`!
        if pl.id != perspective {
            for hid in &pl.hand {
                if !state.revealed_cards.contains(hid) && !state.public_revealed_cards.contains(hid) {
                    continue;
                }
                if let Some(obj) = state.objects.get(hid) {
                    let prio = 460
                        + (obj.effective_mana_value().min(10) as i32) * 8
                        + if is_land(obj) { -120 } else { 20 };
                    insert_cand(&mut best_by_id, obj, ZONE_OPP_REVEALED_HAND, prio);
                }
            }
        }
    }

    // 5. Public face-up Exile (skip face-down exile cards!)
    for eid in &state.exile {
        let Some(obj) = state.objects.get(eid) else {
            continue;
        };
        if obj.face_down || is_land(obj) {
            continue;
        }
        let prio = 130 + (obj.effective_mana_value().min(10) as i32) * 5;
        insert_cand(&mut best_by_id, obj, ZONE_EXILE, prio);
    }

    // 6. OWN Hand ONLY (never opponents' hidden hand!)
    for hid in &own.hand {
        let Some(obj) = state.objects.get(hid) else {
            continue;
        };
        let prio = if is_basic_land(obj) {
            100
        } else if is_land(obj) {
            260
        } else {
            380 + (obj.effective_mana_value().min(10) as i32) * 8
                + if is_creature(obj) {
                    obj.power.unwrap_or(0).max(0) * 3
                } else {
                    12
                }
        };
        insert_cand(&mut best_by_id, obj, ZONE_OWN_HAND, prio);
    }

    // 7. V10.1 Legally revealed WaitingFor prompt/library cards for `perspective` ONLY (zero hidden leakage)
    for pid in visible_prompt_card_ids(state, perspective) {
        if let Some(obj) = state.objects.get(&pid) {
            insert_cand(&mut best_by_id, obj, ZONE_PROMPT_REVEALED, 960);
        }
    }

    let mut ranked: Vec<(&GameObject, u8, i32)> = best_by_id.into_values().collect();
    ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.id.0.cmp(&b.0.id.0)));
    ranked.truncate(MAX_ENTITIES);

    let (entities, entity_mask, entity_object_ids) = if ranked.is_empty() {
        (vec![[0.0; ENTITY_DIM]], vec![0.0], vec![0])
    } else {
        let mut ents = Vec::with_capacity(ranked.len());
        let mut mask = Vec::with_capacity(ranked.len());
        let mut ids = Vec::with_capacity(ranked.len());
        for (obj, zc, _) in ranked {
            ents.push(encode_entity(state, perspective, obj, zc, oracle));
            mask.push(1.0);
            ids.push(obj.id.0);
        }
        (ents, mask, ids)
    };

    EncodedState {
        global,
        opponents,
        seat_alive,
        self_deck,
        entities,
        entity_mask,
        entity_object_ids,
        history,
        history_mask,
    }
}

/// Encode legal `CandidateAction`s into V9 `ACTION_DIM=62` vectors with entity & seat pointer links.
pub fn encode_actions(
    state: &GameState,
    perspective: PlayerId,
    encoded_state: &EncodedState,
    candidates: &[CandidateAction],
) -> EncodedActions {
    let (surface, _) = surface_for_waiting_for(&state.waiting_for);
    let n = candidates.len();

    let mut entity_index: HashMap<u64, i64> =
        HashMap::with_capacity(encoded_state.entity_object_ids.len());
    for (idx, &oid) in encoded_state.entity_object_ids.iter().enumerate() {
        if oid != 0 && encoded_state.entity_mask.get(idx).copied().unwrap_or(0.0) > 0.5 {
            entity_index.insert(oid, idx as i64);
        }
    }

    let own_turn = state.active_player == perspective;
    let stack_non_empty = !state.stack.is_empty();
    let own_top_stack = state
        .stack
        .back()
        .is_some_and(|se| se.controller == perspective);

    // Own hand color pips & current board color coverage (for land-drop features 25..28)
    let mut own_board_colors = 0u8;
    let mut opp_max_power = 0u32;
    let mut opp_powers = [0u32; 4];
    let mut opp_untapped_power = 0u32;
    let mut opp_max_untapped_blocker_power = [0u32; 4];
    let mut own_untapped_creature_toughness = 0u32;
    let mut own_untapped_creature_count = 0u32;
    let mut opp_open_mana = 0u32;
    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        if obj.controller == perspective {
            if is_land(obj) || has_mana_ability(obj) {
                own_board_colors |= public_produced_color_mask(obj);
            }
            if !obj.tapped && (obj.face_down || is_creature(obj)) {
                own_untapped_creature_count += 1;
                let t = if obj.face_down {
                    obj.toughness.unwrap_or(2).max(0) as u32
                } else {
                    obj.toughness.unwrap_or(0).max(0) as u32
                };
                own_untapped_creature_toughness += t;
            }
        } else {
            let s = obj.controller.0 as usize;
            let hidden_fd = obj.face_down;
            if hidden_fd || is_creature(obj) {
                let p = if hidden_fd {
                    obj.power.unwrap_or(2).max(0) as u32
                } else {
                    obj.power.unwrap_or(0).max(0) as u32
                };
                if s < 4 {
                    opp_powers[s] += p;
                    opp_max_power = opp_max_power.max(opp_powers[s]);
                }
                if !obj.tapped {
                    opp_untapped_power += p;
                    if s < 4 {
                        opp_max_untapped_blocker_power[s] =
                            opp_max_untapped_blocker_power[s].max(p);
                    }
                }
            }
            if !hidden_fd && !obj.tapped && (is_land(obj) || has_mana_ability(obj)) {
                opp_open_mana += 1;
            }
        }
    }

    let mut own_hand_colors = 0u8;
    if let Some(own) = state.players.get(perspective.0 as usize) {
        for hid in &own.hand {
            if let Some(obj) = state.objects.get(hid) {
                if !is_land(obj) {
                    own_hand_colors |= mana_cost_color_mask(&obj.mana_cost, &obj.color);
                }
            }
        }
    }
    let own_avail_mana = public_available_mana(state, perspective);
    let own_life = state
        .players
        .get(perspective.0 as usize)
        .map(|p| p.life)
        .unwrap_or(20);
    let start_life = starting_life(state) as f32;
    let prompt_polarity = waiting_prompt_polarity(state, perspective);

    let mut actions = Vec::with_capacity(n);
    let offsets = vec![0.0f32; n];
    let mut target_seats = Vec::with_capacity(n);
    let mut target_entities = Vec::with_capacity(n);
    let mut group_ids = Vec::with_capacity(n);

    // Group identical (kind, source_object) multi-target expansions cleanly
    let mut group_map: HashMap<(u8, u64), i64> = HashMap::with_capacity(n);
    let mut next_group_id: i64 = 0;

    for (idx, cand) in candidates.iter().enumerate() {
        let mut f = [0.0f32; ACTION_DIM];
        let mut tgt_seat: i64 = -1;
        let mut tgt_ent: i64 = -1;

        f[9] = if own_turn { 0.0 } else { 1.0 };
        f[10] = if stack_non_empty { 1.0 } else { 0.0 };
        f[50] = if own_top_stack { 1.0 } else { 0.0 };

        let action = &cand.action;
        let is_combat_surface = matches!(surface, "attack" | "block");
        f[31] = if is_combat_surface { 1.0 } else { 0.0 };

        let group_key: Option<(u8, u64)> = match action {
            GameAction::PassPriority => {
                f[1] = 1.0; // pass
                None
            }
            GameAction::PlayLand { object_id, .. } => {
                f[2] = 1.0; // land
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(object_id) {
                    let prod = public_produced_color_mask(obj);
                    let color_cnt = prod.count_ones();
                    f[26] = (color_cnt.min(5) as f32) / 5.0;
                    let fixes_missing = (prod & own_hand_colors & !own_board_colors) != 0;
                    f[27] = if fixes_missing { 1.0 } else { 0.0 };
                    f[28] = if (prod & own_hand_colors) != 0 { 1.0 } else { 0.0 };
                    // Enters tapped heuristic via replacement definitions
                    let enters_tapped = !obj.replacement_definitions.iter_unchecked().next().is_none()
                        && !is_basic_land(obj);
                    f[25] = if enters_tapped { 0.5 } else { 0.0 };
                }
                None
            }
            GameAction::CastSpell { .. }
            | GameAction::CastSpellForFree { .. }
            | GameAction::CastSpellAsMiracle { .. }
            | GameAction::CastSpellAsMadness { .. }
            | GameAction::CastSpellAsSneak { .. }
            | GameAction::CastSpellAsWebSlinging { .. }
            | GameAction::Foretell { .. }
            | GameAction::CastPreparedCopy { .. }
            | GameAction::CastParadigmCopy { .. } => {
                let is_free = matches!(
                    action,
                    GameAction::CastSpellForFree { .. } | GameAction::CastParadigmCopy { .. }
                );
                let is_foretell = matches!(action, GameAction::Foretell { .. });
                let is_prepared = matches!(action, GameAction::CastPreparedCopy { .. });
                let is_alt = !matches!(action, GameAction::CastSpell { .. });
                let src_oid = action.source_object();
                if let Some(object_id) = src_oid {
                    if let Some(obj) = state.objects.get(&object_id) {
                        let (mv, is_creat, is_other_perm, is_inst_sorc, is_inst_spd) =
                            if is_foretell {
                                (
                                    2u32,
                                    is_creature(obj),
                                    is_permanent_card(obj) && !is_creature(obj) && !is_land(obj),
                                    is_instant_or_sorcery(obj),
                                    is_instant(obj) || has_flash(obj),
                                )
                            } else if is_prepared {
                                if let Some(bf) = obj
                                    .double_faced_token_alternative
                                    .as_ref()
                                    .or(obj.back_face.as_ref())
                                {
                                    let b_creat =
                                        bf.card_types.core_types.contains(&CoreType::Creature);
                                    let b_land = bf.card_types.core_types.contains(&CoreType::Land);
                                    let b_perm = bf
                                        .card_types
                                        .core_types
                                        .iter()
                                        .any(|c| c.is_permanent_type());
                                    let b_inst =
                                        bf.card_types.core_types.contains(&CoreType::Instant);
                                    let b_sorc =
                                        bf.card_types.core_types.contains(&CoreType::Sorcery);
                                    let b_flash = bf.keywords.contains(&Keyword::Flash);
                                    (
                                        bf.mana_cost.mana_value(),
                                        b_creat,
                                        b_perm && !b_creat && !b_land,
                                        b_inst || b_sorc,
                                        b_inst || b_flash,
                                    )
                                } else {
                                    (
                                        obj.effective_mana_value(),
                                        is_creature(obj),
                                        is_permanent_card(obj) && !is_creature(obj) && !is_land(obj),
                                        is_instant_or_sorcery(obj),
                                        is_instant(obj) || has_flash(obj),
                                    )
                                }
                            } else {
                                (
                                    if is_free { 0 } else { obj.effective_mana_value() },
                                    is_creature(obj),
                                    is_permanent_card(obj) && !is_creature(obj) && !is_land(obj),
                                    is_instant_or_sorcery(obj),
                                    is_instant(obj) || has_flash(obj),
                                )
                            };

                        f[3] = if is_creat { 1.0 } else { 0.0 };
                        f[4] = if is_other_perm { 1.0 } else { 0.0 };
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[6] = if obj.is_commander { 1.0 } else { 0.0 };
                        f[29] = if is_inst_sorc { 1.0 } else { 0.0 };
                        // V10.1 action_is_instant_speed
                        f[39] = if is_inst_spd { 1.0 } else { 0.0 };

                        let facts = cast_facts::cast_facts_for_object(obj);
                        f[8] = if facts.profile.has_draw { 1.0 } else { 0.0 };
                        f[30] = if has_mana_ability(obj) || facts.profile.has_search_library {
                            1.0
                        } else {
                            0.0
                        };
                        f[35] = if is_board_wipe_obj(obj) { 1.0 } else { 0.0 };
                        f[36] = if facts.profile.has_counter_spell {
                            1.0
                        } else {
                            0.0
                        };
                        f[44] = if is_alt { 1.0 } else { 0.0 };
                        f[45] = if is_free { 1.0 } else { 0.0 };
                        if is_foretell {
                            f[53] = 1.0; // exiles from hand
                            f[52] = 0.5;
                        }
                        if is_prepared {
                            f[52] = 0.75;
                        }

                        // Extra costs inspection
                        fill_extra_cost_features(&obj.abilities, &mut f);

                        // V10.1 pure objective remaining-mana ratio
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);

                        // Returned-creature cost signals for Sneak / Web-slinging
                        if let GameAction::CastSpellAsSneak {
                            creature_to_return, ..
                        }
                        | GameAction::CastSpellAsWebSlinging {
                            creature_to_return, ..
                        } = action
                        {
                            f[33] = 1.0;
                            if let Some(robj) = state.objects.get(creature_to_return) {
                                f[18] = (robj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                                f[13] = (robj.effective_mana_value().min(10) as f32) / 5.0;
                            }
                        }

                        // Target linking
                        let primary_target = match action {
                            GameAction::CastSpell { targets, .. } => targets.first().copied(),
                            _ => None,
                        };
                        if let Some(tid) = primary_target {
                            tgt_ent = entity_index.get(&tid.0).copied().unwrap_or(-1);
                            if let Some(tobj) = state.objects.get(&tid) {
                                tgt_seat = rel_seat(state, perspective, tobj.controller);
                                let side = if tobj.controller == perspective {
                                    -1.0
                                } else {
                                    1.0
                                };
                                let harm = facts.profile.has_direct_removal_text
                                    || facts.profile.has_counter_spell
                                    || is_burn_reach_obj(obj);
                                f[11] = if harm { side } else { 0.0 };
                                f[12] = if !harm { -side } else { 0.0 };
                                let t_val = tobj
                                    .effective_mana_value()
                                    .max(if is_creature(tobj) {
                                        tobj.power.unwrap_or(0).max(0) as u32
                                    } else {
                                        0
                                    })
                                    .min(10) as f32
                                    / 5.0;
                                f[13] = if harm { side * t_val } else { 0.0 };
                                f[38] = if tobj.controller != perspective
                                    && opp_max_power > 0
                                    && opp_powers
                                        .get(tobj.controller.0 as usize)
                                        .copied()
                                        .unwrap_or(0)
                                        >= opp_max_power
                                {
                                    1.0
                                } else {
                                    0.0
                                };
                                f[40] = if matches!(tobj.zone, Zone::Graveyard | Zone::Exile) {
                                    1.0
                                } else {
                                    0.0
                                };
                            }
                        } else {
                            tgt_seat = 0;
                            tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                        }
                        if matches!(action, GameAction::CastSpell { targets, .. } if targets.len() > 1)
                        {
                            f[47] = 1.0;
                        }
                    }
                }
                if is_foretell || is_prepared {
                    None
                } else {
                    src_oid.map(|oid| (1, oid.0))
                }
            }
            GameAction::ChooseAdventureFace { creature } => {
                let obj_id = match &state.waiting_for {
                    WaitingFor::CastOffer {
                        kind: CastOfferKind::Adventure { object_id, .. },
                        ..
                    } => Some(*object_id),
                    _ => state.waiting_for.pending_cast_ref().map(|pc| pc.object_id),
                };
                tgt_seat = 0;
                if let Some(oid) = obj_id {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                }
                if *creature {
                    f[44] = 0.0;
                    f[51] = 1.0;
                    f[52] = 0.25;
                    if let Some(obj) = obj_id.and_then(|id| state.objects.get(&id)) {
                        f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                        f[4] = if is_permanent_card(obj) && !is_creature(obj) && !is_land(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        f[29] = if is_instant_or_sorcery(obj) { 1.0 } else { 0.0 };
                        f[39] = if is_instant(obj) || has_flash(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        let mv = obj.mana_cost.mana_value();
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                    } else {
                        f[3] = 1.0;
                    }
                } else {
                    f[44] = 1.0;
                    f[52] = 0.75;
                    f[29] = 1.0;
                    if let Some(bf) = obj_id
                        .and_then(|id| state.objects.get(&id))
                        .and_then(|o| o.back_face.as_ref())
                    {
                        f[3] = if bf.card_types.core_types.contains(&CoreType::Creature) {
                            1.0
                        } else {
                            0.0
                        };
                        f[29] = if bf.card_types.core_types.contains(&CoreType::Instant)
                            || bf.card_types.core_types.contains(&CoreType::Sorcery)
                        {
                            1.0
                        } else {
                            0.0
                        };
                        f[39] = if bf.card_types.core_types.contains(&CoreType::Instant)
                            || bf.keywords.contains(&Keyword::Flash)
                        {
                            1.0
                        } else {
                            0.0
                        };
                        let mv = bf.mana_cost.mana_value();
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                    }
                }
                None
            }
            GameAction::ChooseModalFace { back_face } => {
                let obj_id = match &state.waiting_for {
                    WaitingFor::ModalFaceChoice { object_id, .. } => Some(*object_id),
                    _ => state.waiting_for.pending_cast_ref().map(|pc| pc.object_id),
                };
                tgt_seat = 0;
                if let Some(oid) = obj_id {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                }
                f[44] = if *back_face { 1.0 } else { 0.0 };
                f[51] = if *back_face { 0.0 } else { 1.0 };
                f[52] = if *back_face { 0.75 } else { 0.25 };
                if let Some(obj) = obj_id.and_then(|id| state.objects.get(&id)) {
                    if !*back_face {
                        f[2] = if is_land(obj) { 1.0 } else { 0.0 };
                        f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                        f[4] = if is_permanent_card(obj) && !is_creature(obj) && !is_land(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        f[29] = if is_instant_or_sorcery(obj) { 1.0 } else { 0.0 };
                        f[39] = if is_instant(obj) || has_flash(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        let mv = obj.mana_cost.mana_value();
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                    } else if let Some(bf) = obj.back_face.as_ref() {
                        let b_land = bf.card_types.core_types.contains(&CoreType::Land);
                        let b_creat = bf.card_types.core_types.contains(&CoreType::Creature);
                        let b_perm = bf
                            .card_types
                            .core_types
                            .iter()
                            .any(|c| c.is_permanent_type());
                        let b_inst = bf.card_types.core_types.contains(&CoreType::Instant);
                        let b_sorc = bf.card_types.core_types.contains(&CoreType::Sorcery);
                        f[2] = if b_land { 1.0 } else { 0.0 };
                        f[3] = if b_creat { 1.0 } else { 0.0 };
                        f[4] = if b_perm && !b_creat && !b_land {
                            1.0
                        } else {
                            0.0
                        };
                        f[29] = if b_inst || b_sorc { 1.0 } else { 0.0 };
                        f[39] = if b_inst || bf.keywords.contains(&Keyword::Flash) {
                            1.0
                        } else {
                            0.0
                        };
                        let mv = bf.mana_cost.mana_value();
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                    }
                }
                None
            }
            GameAction::UnlockRoomDoor { object_id, door } => {
                f[32] = 1.0;
                f[51] = 1.0;
                f[52] = match door {
                    RoomDoor::Left => 0.25,
                    RoomDoor::Right => 0.75,
                };
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                tgt_seat = 0;
                if let Some(obj) = state.objects.get(object_id) {
                    tgt_seat = rel_seat(state, perspective, obj.controller);
                    let door_mv = fill_room_door_features(obj, *door, &mut f);
                    f[57] = remaining_mana_ratio(own_avail_mana, door_mv);
                }
                None
            }
            GameAction::ChooseRoomDoor {
                object_id,
                op,
                door,
            } => {
                f[32] = 1.0;
                f[51] = if matches!(op, DoorLockOp::Unlock) {
                    1.0
                } else {
                    0.0
                };
                f[1] = if matches!(op, DoorLockOp::Lock) {
                    1.0
                } else {
                    0.0
                };
                f[52] = match (op, door) {
                    (DoorLockOp::Unlock, RoomDoor::Left) => 0.2,
                    (DoorLockOp::Unlock, RoomDoor::Right) => 0.4,
                    (DoorLockOp::Lock, RoomDoor::Left) => 0.6,
                    (DoorLockOp::Lock, RoomDoor::Right) => 0.8,
                    (DoorLockOp::LockOrUnlock, RoomDoor::Left) => 0.25,
                    (DoorLockOp::LockOrUnlock, RoomDoor::Right) => 0.75,
                };
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                tgt_seat = 0;
                if let Some(obj) = state.objects.get(object_id) {
                    tgt_seat = rel_seat(state, perspective, obj.controller);
                    let _ = fill_room_door_features(obj, *door, &mut f);
                }
                None
            }
            GameAction::ChooseCastingVariant { index } => {
                f[52] = ((*index + 1).min(8) as f32) / 8.0;
                f[44] = if *index > 0 { 1.0 } else { 0.0 };
                f[51] = if *index == 0 { 1.0 } else { 0.0 };
                tgt_seat = 0;
                if let WaitingFor::CastingVariantChoice {
                    object_id, options, ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                    if !options.is_empty() {
                        f[52] = ((*index + 1) as f32) / ((options.len() + 1) as f32);
                    }
                    if let Some(opt) = options.get(*index) {
                        let mv = opt.mana_cost.mana_value();
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[44] = if opt.variant != CastingVariant::Normal {
                            1.0
                        } else {
                            0.0
                        };
                        f[45] = if mv == 0 && opt.additional_cost.is_none() {
                            1.0
                        } else {
                            0.0
                        };
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                        if let Some(ac) = opt.additional_cost.as_ref() {
                            fill_cost_features(ac, &mut f);
                        }
                    }
                }
                None
            }
            GameAction::ChooseAlternativeCast { choice } => {
                tgt_seat = 0;
                match choice {
                    AlternativeCastDecision::Normal => {
                        f[51] = 1.0;
                        f[44] = 0.0;
                        f[52] = 0.25;
                    }
                    AlternativeCastDecision::Alternative => {
                        f[44] = 1.0;
                        f[52] = 0.75;
                    }
                }
                if let WaitingFor::AlternativeCastChoice {
                    object_id,
                    normal_cost,
                    alternative_cost,
                    alternative_additional_cost,
                    ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                    match choice {
                        AlternativeCastDecision::Normal => {
                            let mv = normal_cost.mana_value();
                            f[5] = (mv.min(10) as f32) / 5.0;
                            f[57] = remaining_mana_ratio(own_avail_mana, mv);
                        }
                        AlternativeCastDecision::Alternative => {
                            let mv = alternative_cost
                                .as_ref()
                                .map(|c| c.mana_value())
                                .unwrap_or(0);
                            f[5] = (mv.min(10) as f32) / 5.0;
                            f[45] = if mv == 0 && alternative_additional_cost.is_none() {
                                1.0
                            } else {
                                0.0
                            };
                            f[57] = remaining_mana_ratio(own_avail_mana, mv);
                            if let Some(ac) = alternative_additional_cost.as_ref() {
                                fill_cost_features(ac, &mut f);
                            }
                        }
                    }
                }
                None
            }
            GameAction::DecideOptionalCost { index } => {
                tgt_seat = 0;
                f[52] = ((*index + 1).min(8) as f32) / 8.0;
                if let WaitingFor::OptionalCostChoice {
                    cost, pending_cast, ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&pending_cast.object_id.0).copied().unwrap_or(-1);
                    match cost {
                        AdditionalCost::Optional { cost: ac, .. } => {
                            if *index == 0 {
                                f[51] = 1.0;
                                f[44] = 1.0;
                                let mv = ability_cost_mana_value(ac);
                                f[5] = (mv.min(10) as f32) / 5.0;
                                f[57] = remaining_mana_ratio(own_avail_mana, mv);
                                fill_cost_features(ac, &mut f);
                            } else {
                                f[1] = 1.0;
                                f[44] = 0.0;
                            }
                        }
                        AdditionalCost::Kicker { costs, .. } => {
                            if let Some(ac) = costs.get(*index) {
                                f[51] = 1.0;
                                f[44] = 1.0;
                                let mv = ability_cost_mana_value(ac);
                                f[5] = (mv.min(10) as f32) / 5.0;
                                f[57] = remaining_mana_ratio(own_avail_mana, mv);
                                fill_cost_features(ac, &mut f);
                            } else {
                                f[1] = 1.0;
                                f[44] = 0.0;
                            }
                        }
                        AdditionalCost::Choice(costs) => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            if !costs.is_empty() {
                                f[52] = ((*index + 1) as f32) / ((costs.len() + 1) as f32);
                            }
                            if let Some(ac) = costs.get(*index) {
                                let mv = ability_cost_mana_value(ac);
                                f[5] = (mv.min(10) as f32) / 5.0;
                                f[57] = remaining_mana_ratio(own_avail_mana, mv);
                                fill_cost_features(ac, &mut f);
                            }
                        }
                        AdditionalCost::Required(ac) => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            let mv = ability_cost_mana_value(ac);
                            f[5] = (mv.min(10) as f32) / 5.0;
                            f[57] = remaining_mana_ratio(own_avail_mana, mv);
                            fill_cost_features(ac, &mut f);
                        }
                    }
                } else if *index == 0 {
                    f[51] = 1.0;
                    f[44] = 1.0;
                } else {
                    f[1] = 1.0;
                    f[44] = 0.0;
                }
                None
            }
            GameAction::ChooseActivationCostBranch { index } => {
                f[32] = 1.0;
                f[44] = 1.0;
                f[51] = 1.0;
                f[52] = ((*index + 1).min(8) as f32) / 8.0;
                tgt_seat = 0;
                if let WaitingFor::ActivationCostOneOfChoice {
                    costs,
                    pending_cast,
                    ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&pending_cast.object_id.0).copied().unwrap_or(-1);
                    if !costs.is_empty() {
                        f[52] = ((*index + 1) as f32) / ((costs.len() + 1) as f32);
                    }
                    if let Some(ac) = costs.get(*index) {
                        let mv = ability_cost_mana_value(ac);
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                        fill_cost_features(ac, &mut f);
                    }
                }
                None
            }
            GameAction::ChooseUnlessCostBranch { choice } => {
                if let WaitingFor::UnlessPaymentChooseCost {
                    costs,
                    affected_object,
                    ..
                } = &state.waiting_for
                {
                    if let Some(oid) = affected_object {
                        tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    }
                    match choice {
                        UnlessCostBranch::Decline => {
                            f[1] = 1.0;
                            f[52] = 0.0;
                        }
                        UnlessCostBranch::Pay { index } => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            f[52] = if !costs.is_empty() {
                                ((*index + 1) as f32) / ((costs.len() + 1) as f32)
                            } else {
                                ((*index + 1).min(8) as f32) / 8.0
                            };
                            if let Some(ac) = costs.get(*index) {
                                let mv = ability_cost_mana_value(ac);
                                f[5] = (mv.min(10) as f32) / 5.0;
                                f[57] = remaining_mana_ratio(own_avail_mana, mv);
                                fill_cost_features(ac, &mut f);
                            }
                        }
                    }
                } else {
                    match choice {
                        UnlessCostBranch::Decline => {
                            f[1] = 1.0;
                            f[52] = 0.0;
                        }
                        UnlessCostBranch::Pay { index } => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            f[52] = ((*index + 1).min(8) as f32) / 8.0;
                        }
                    }
                }
                None
            }
            GameAction::ChooseResolutionOptionalPaymentBranch { choice } => {
                if let WaitingFor::ResolutionOptionalPaymentChoice {
                    source_id, costs, ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&source_id.0).copied().unwrap_or(-1);
                    match choice {
                        ResolutionOptionalPaymentChoice::Decline => {
                            f[1] = 1.0;
                            f[52] = 0.0;
                        }
                        ResolutionOptionalPaymentChoice::Pay { index } => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            f[52] = if !costs.is_empty() {
                                ((*index + 1) as f32) / ((costs.len() + 1) as f32)
                            } else {
                                ((*index + 1).min(8) as f32) / 8.0
                            };
                            if let Some(opt) = costs
                                .iter()
                                .find(|o| o.index == *index)
                                .or_else(|| costs.get(*index))
                            {
                                let mv = ability_cost_mana_value(&opt.cost);
                                f[5] = (mv.min(10) as f32) / 5.0;
                                f[57] = remaining_mana_ratio(own_avail_mana, mv);
                                fill_cost_features(&opt.cost, &mut f);
                            }
                        }
                    }
                } else {
                    match choice {
                        ResolutionOptionalPaymentChoice::Decline => {
                            f[1] = 1.0;
                            f[52] = 0.0;
                        }
                        ResolutionOptionalPaymentChoice::Pay { index } => {
                            f[51] = 1.0;
                            f[44] = 1.0;
                            f[52] = ((*index + 1).min(8) as f32) / 8.0;
                        }
                    }
                }
                None
            }
            GameAction::RespondToSpliceOffer { card } => {
                tgt_seat = 0;
                if let Some(cid) = card {
                    f[51] = 1.0;
                    f[44] = 1.0;
                    f[52] = 0.5;
                    tgt_ent = entity_index.get(&cid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(cid) {
                        f[29] = if is_instant_or_sorcery(obj) { 1.0 } else { 0.0 };
                        f[39] = if is_instant(obj) || has_flash(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        let mv = obj
                            .keywords
                            .iter()
                            .find_map(|k| match k {
                                Keyword::Splice { cost, .. } => Some(cost.mana_value()),
                                _ => None,
                            })
                            .unwrap_or_else(|| obj.effective_mana_value());
                        f[5] = (mv.min(10) as f32) / 5.0;
                        f[57] = remaining_mana_ratio(own_avail_mana, mv);
                    }
                } else {
                    f[1] = 1.0;
                    f[52] = 0.0;
                }
                None
            }
            GameAction::DiscoverChoice { choice }
            | GameAction::CascadeChoice { choice }
            | GameAction::RippleChoice { choice }
            | GameAction::GraveyardPaidCastChoice { choice } => {
                let is_paid = matches!(action, GameAction::GraveyardPaidCastChoice { .. });
                let (offer_oid, alt_cost, extra_mana) = match &state.waiting_for {
                    WaitingFor::CastOffer { kind, .. } => match kind {
                        CastOfferKind::Discover { hit_card, .. }
                        | CastOfferKind::Cascade { hit_card, .. }
                        | CastOfferKind::Ripple { hit_card, .. } => (Some(*hit_card), None, 0u32),
                        CastOfferKind::GraveyardPaidCast {
                            hit_card,
                            additional_cost,
                            alternative_cost,
                            ..
                        } => (
                            Some(*hit_card),
                            alternative_cost.as_ref(),
                            additional_cost.as_ref().map(|c| c.mana_value()).unwrap_or(0),
                        ),
                        _ => (None, None, 0u32),
                    },
                    WaitingFor::RippleRevealChoice { source_id, .. } => {
                        (Some(*source_id), None, 0u32)
                    }
                    _ => (None, None, 0u32),
                };
                tgt_seat = 0;
                if let Some(oid) = offer_oid {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                }
                match choice {
                    CastChoice::Cast => {
                        f[51] = 1.0;
                        f[44] = 1.0;
                        f[45] = if is_paid { 0.0 } else { 1.0 };
                        f[52] = 0.25;
                        if let Some(obj) = offer_oid.and_then(|id| state.objects.get(&id)) {
                            f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                            f[4] = if is_permanent_card(obj) && !is_creature(obj) && !is_land(obj) {
                                1.0
                            } else {
                                0.0
                            };
                            f[29] = if is_instant_or_sorcery(obj) { 1.0 } else { 0.0 };
                            f[39] = if is_instant(obj) || has_flash(obj) {
                                1.0
                            } else {
                                0.0
                            };
                            f[40] = if matches!(obj.zone, Zone::Graveyard | Zone::Exile) {
                                1.0
                            } else {
                                0.0
                            };
                            let mv = if is_paid {
                                if let Some(ac) = alt_cost {
                                    fill_cost_features(ac, &mut f);
                                    ability_cost_mana_value(ac)
                                } else {
                                    obj.effective_mana_value() + extra_mana
                                }
                            } else {
                                0
                            };
                            f[5] = (mv.min(10) as f32) / 5.0;
                            f[57] = remaining_mana_ratio(own_avail_mana, mv);
                        }
                    }
                    CastChoice::Decline => {
                        f[1] = 1.0;
                        f[52] = 0.75;
                    }
                }
                None
            }
            GameAction::FreeCastWindowChoice { selection } => {
                tgt_seat = 0;
                if let Some(oid) = selection {
                    f[51] = 1.0;
                    f[44] = 1.0;
                    f[45] = 1.0;
                    f[52] = 0.25;
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(oid) {
                        f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                        f[4] = if is_permanent_card(obj) && !is_creature(obj) && !is_land(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                        f[29] = if is_instant_or_sorcery(obj) { 1.0 } else { 0.0 };
                        f[39] = if is_instant(obj) || has_flash(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        f[40] = if matches!(obj.zone, Zone::Graveyard | Zone::Exile) {
                            1.0
                        } else {
                            0.0
                        };
                    }
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::PassParadigmOffer => {
                f[1] = 1.0;
                f[44] = 1.0;
                f[52] = 0.75;
                tgt_seat = 0;
                None
            }
            GameAction::LearnDecision { choice } => {
                tgt_seat = 0;
                match choice {
                    LearnOption::Rummage { card_id } => {
                        f[51] = 1.0;
                        f[44] = 1.0;
                        f[8] = 1.0;
                        f[54] = 1.0;
                        f[52] = 0.25;
                        tgt_ent = entity_index.get(&card_id.0).copied().unwrap_or(-1);
                        if let Some(obj) = state.objects.get(card_id) {
                            f[2] = if is_land(obj) { 1.0 } else { 0.0 };
                            f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                            f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                        }
                    }
                    LearnOption::Skip => {
                        f[1] = 1.0;
                        f[52] = 0.75;
                    }
                }
                None
            }
            GameAction::ActivateAbility {
                source_id,
                ability_index,
                ..
            } => {
                f[32] = 1.0; // is_activated_ability
                // V10.1: disambiguate multiple abilities on the same permanent
                f[52] = ((*ability_index + 1).min(8) as f32) / 8.0;
                tgt_seat = 0;
                tgt_ent = entity_index.get(&source_id.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(source_id) {
                    f[6] = if obj.is_commander { 1.0 } else { 0.0 };
                    if let Some(ab) = obj.abilities.get(*ability_index) {
                        let loyalty_delta = ab.cost.as_ref().and_then(ability_cost_loyalty_delta);
                        let is_sorcery_only = ab
                            .activation_restrictions
                            .iter()
                            .any(|r| matches!(r, ActivationRestriction::AsSorcery))
                            || loyalty_delta.is_some();
                        f[39] = if is_sorcery_only { 0.0 } else { 1.0 };
                        if is_mana_ability(ab) {
                            f[30] = 1.0;
                        }
                        if matches!(ab.activation_zone, Some(Zone::Graveyard | Zone::Exile)) {
                            f[40] = 1.0;
                        }
                        fill_ability_effect_action_signals(ab, &mut f, 0);
                        if let Some(loy) = loyalty_delta {
                            f[41] = (loy as f32 / 5.0).clamp(-1.0, 1.0);
                        }
                        if let Some(cost) = ab.cost.as_ref() {
                            fill_cost_features(cost, &mut f);
                            let act_mv = ability_cost_mana_value(cost);
                            f[5] = (act_mv.min(10) as f32) / 5.0;
                            f[57] = remaining_mana_ratio(own_avail_mana, act_mv);
                        } else {
                            f[57] = 1.0;
                        }
                    }
                }
                Some((2, source_id.0))
            }
            GameAction::Equip {
                equipment_id,
                target_id,
            } => {
                f[7] = 1.0; // equip
                f[12] = 1.0; // help_own
                tgt_seat = 0;
                tgt_ent = entity_index
                    .get(&target_id.0)
                    .or_else(|| entity_index.get(&equipment_id.0))
                    .copied()
                    .unwrap_or(-1);
                Some((3, equipment_id.0))
            }
            GameAction::CrewVehicle {
                vehicle_id,
                creature_ids,
            } => {
                f[32] = 1.0;
                f[42] = 1.0;
                f[39] = 1.0; // Crew is instant speed
                tgt_seat = 0;
                tgt_ent = creature_ids
                    .first()
                    .and_then(|cid| entity_index.get(&cid.0).copied())
                    .or_else(|| entity_index.get(&vehicle_id.0).copied())
                    .unwrap_or(-1);
                fill_crew_action_features(state, *vehicle_id, creature_ids, &mut f);
                None
            }
            GameAction::SaddleMount {
                mount_id,
                creature_ids,
            } => {
                f[32] = 1.0;
                f[42] = 1.0;
                f[39] = 0.0; // Saddle is sorcery speed
                tgt_seat = 0;
                tgt_ent = creature_ids
                    .first()
                    .and_then(|cid| entity_index.get(&cid.0).copied())
                    .or_else(|| entity_index.get(&mount_id.0).copied())
                    .unwrap_or(-1);
                fill_crew_action_features(state, *mount_id, creature_ids, &mut f);
                None
            }
            GameAction::ActivateStation {
                spacecraft_id,
                creature_id,
            } => {
                f[32] = 1.0;
                f[42] = 1.0;
                f[39] = 0.0; // Station is sorcery speed
                tgt_seat = 0;
                tgt_ent = creature_id
                    .and_then(|cid| entity_index.get(&cid.0).copied())
                    .or_else(|| entity_index.get(&spacecraft_id.0).copied())
                    .unwrap_or(-1);
                let slice_buf: [ObjectId; 1];
                let slice: &[ObjectId] = if let Some(cid) = creature_id {
                    slice_buf = [*cid];
                    &slice_buf
                } else {
                    &[]
                };
                fill_crew_action_features(state, *spacecraft_id, slice, &mut f);
                None
            }
            GameAction::TapForConvoke {
                object_id,
                mana_type,
            } => {
                f[30] = 1.0;
                f[44] = 1.0;
                f[52] = mana_type_norm(*mana_type);
                fill_mana_type_color_bits(*mana_type, &mut f);
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(object_id) {
                    f[5] = (obj.power.unwrap_or(0).clamp(0, 10) as f32) / 5.0;
                    f[19] = if obj.summoning_sick && !has_haste(obj) {
                        1.0
                    } else {
                        0.0
                    };
                    f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                    f[40] = if matches!(obj.zone, Zone::Graveyard) {
                        1.0
                    } else {
                        0.0
                    };
                }
                None
            }
            GameAction::HarmonizeTap { creature_id } => {
                tgt_seat = 0;
                if let Some(cid) = creature_id {
                    f[30] = 1.0;
                    f[44] = 1.0;
                    f[51] = 1.0;
                    f[52] = 0.25;
                    tgt_ent = entity_index.get(&cid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(cid) {
                        f[5] = (obj.power.unwrap_or(0).clamp(0, 10) as f32) / 5.0;
                        f[19] = if obj.summoning_sick && !has_haste(obj) {
                            1.0
                        } else {
                            0.0
                        };
                        f[3] = 1.0;
                    }
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::DeclareAttackers { attacks, .. } => {
                if attacks.is_empty() {
                    f[17] = 1.0; // empty_combat
                } else {
                    f[42] = 1.0; // is_tactical_combat_plan
                    let valid_atk_total = match &state.waiting_for {
                        WaitingFor::DeclareAttackers {
                            valid_attacker_ids, ..
                        } => valid_attacker_ids.len().max(attacks.len()),
                        _ => attacks.len(),
                    };
                    let mut atk_pow = 0u32;
                    let mut atk_tough = 0u32;
                    let mut atk_mv_sum = 0u32;
                    let mut unblockable_pow = 0u32;
                    let mut exposed_pow = 0u32;
                    let mut tapped_out_tough = 0u32;
                    let mut non_vigilance_cnt = 0u32;
                    let mut has_mana_dork_atk = false;
                    let mut has_commander_atk = false;
                    let mut def_min_life = i32::MAX;
                    let mut hits_battle = false;
                    let mut best_ent_pow: i32 = -1;
                    let mut distinct_targets: HashSet<AttackTarget> = HashSet::new();
                    let mut pw_dmg: HashMap<ObjectId, u32> = HashMap::new();

                    for &(aid, target) in attacks {
                        distinct_targets.insert(target);
                        let def_seat_opt = match target {
                            AttackTarget::Player(pid) => Some(pid),
                            AttackTarget::Planeswalker(pwid) => {
                                state.objects.get(&pwid).map(|o| o.controller)
                            }
                            AttackTarget::Battle(bid) => {
                                state.objects.get(&bid).map(|o| o.controller)
                            }
                        };
                        let max_def_blocker_pow = def_seat_opt
                            .and_then(|pid| opp_max_untapped_blocker_power.get(pid.0 as usize))
                            .copied()
                            .unwrap_or(0);

                        let mut this_eff_dmg = 0u32;
                        if let Some(aobj) = state.objects.get(&aid) {
                            let p = aobj.power.unwrap_or(0).max(0) as u32;
                            let t = aobj.toughness.unwrap_or(0).max(0) as u32;
                            let ds = aobj.keywords.contains(&Keyword::DoubleStrike);
                            let fs = ds || aobj.keywords.contains(&Keyword::FirstStrike);
                            let ind = aobj.keywords.contains(&Keyword::Indestructible);
                            let ev = has_evasion(aobj) || has_cant_be_blocked_static(state, aid);
                            this_eff_dmg = if ds { p.saturating_mul(2) } else { p };

                            atk_pow += p;
                            atk_tough += t;
                            atk_mv_sum += aobj.effective_mana_value().min(10);
                            if ev {
                                unblockable_pow += p;
                            }
                            if !ev && !ind && !fs && max_def_blocker_pow >= t && max_def_blocker_pow > 0 {
                                exposed_pow += p.max(1);
                            }
                            if !aobj.keywords.contains(&Keyword::Vigilance) {
                                tapped_out_tough += t;
                                non_vigilance_cnt += 1;
                            }
                            if has_mana_ability(aobj) {
                                has_mana_dork_atk = true;
                            }
                            if aobj.is_commander {
                                has_commander_atk = true;
                            }
                            if (p as i32) > best_ent_pow {
                                if let Some(&eidx) = entity_index.get(&aid.0) {
                                    tgt_ent = eidx;
                                    best_ent_pow = p as i32;
                                }
                            }
                        }

                        match target {
                            AttackTarget::Player(pid) => {
                                if tgt_seat < 0 {
                                    tgt_seat = rel_seat(state, perspective, pid);
                                }
                                if let Some(dp) = state.players.get(pid.0 as usize) {
                                    def_min_life = def_min_life.min(dp.life);
                                }
                            }
                            AttackTarget::Planeswalker(pwid) => {
                                *pw_dmg.entry(pwid).or_insert(0) += this_eff_dmg;
                                if let Some(pw) = state.objects.get(&pwid) {
                                    if tgt_seat < 0 {
                                        tgt_seat = rel_seat(state, perspective, pw.controller);
                                    }
                                }
                            }
                            AttackTarget::Battle(_) => {
                                hits_battle = true;
                            }
                        }
                    }

                    let kills_pw = pw_dmg.iter().any(|(pwid, &dmg)| {
                        state
                            .objects
                            .get(pwid)
                            .is_some_and(|pw| dmg >= pw.loyalty.unwrap_or(1).max(1))
                    });

                    f[3] = ((attacks.len() as f32) / (valid_atk_total.max(1) as f32)).clamp(0.0, 1.0);
                    f[5] = (atk_tough.min(30) as f32) / 15.0;
                    f[6] = if has_commander_atk { 1.0 } else { 0.0 };
                    f[18] = (atk_pow.min(30) as f32) / 15.0;
                    f[19] = (exposed_pow.min(20) as f32) / 10.0;
                    f[20] = (unblockable_pow.min(30) as f32) / 15.0;
                    if def_min_life < i32::MAX {
                        let low = (1.0 - (def_min_life.max(0) as f32) / start_life).clamp(0.0, 1.0);
                        f[21] = low;
                        if (unblockable_pow as i32) >= def_min_life && def_min_life > 0 {
                            f[22] = 1.0; // unblockable_lethal
                            f[43] = 1.0; // combat_kills_or_lethal_bonus
                        } else if (atk_pow as i32) >= def_min_life && def_min_life > 0 {
                            f[43] = 0.5;
                        }
                    }
                    f[30] = if has_mana_dork_atk { 1.0 } else { 0.0 };
                    f[47] = if attacks.len() > 1 { 1.0 } else { 0.0 };
                    f[48] = if distinct_targets.len() > 1 { 1.0 } else { 0.0 };
                    f[49] = if hits_battle { 1.0 } else { 0.0 };
                    f[52] = (atk_mv_sum.min(16) as f32) / 16.0;
                    f[56] = (attacks.len().min(8) as f32) / 8.0;
                    f[57] = if own_untapped_creature_count > 0 {
                        (own_untapped_creature_count.saturating_sub(non_vigilance_cnt) as f32
                            / own_untapped_creature_count as f32)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let rem_def_tough =
                        own_untapped_creature_toughness.saturating_sub(tapped_out_tough);
                    let est_crackback = opp_untapped_power.saturating_sub(rem_def_tough);
                    f[58] = if (own_life as i32) > (est_crackback as i32) {
                        1.0
                    } else {
                        -1.0
                    };
                    f[59] = if kills_pw { 1.0 } else { 0.0 };
                    f[61] = if opp_open_mana >= 2 { 1.0 } else { 0.0 };
                }
                None
            }
            GameAction::DeclareBlockers { assignments } => {
                if assignments.is_empty() {
                    f[17] = 1.0; // empty_combat
                } else {
                    f[42] = 1.0;
                    let mut blocked_pow = 0u32;
                    let mut total_dmg_prevented = 0u32;
                    let mut total_blocker_pow = 0u32;
                    let mut total_blocker_tough = 0u32;
                    let mut total_blocker_mv = 0u32;
                    let mut blocker_exp = 0u32;
                    let mut attackers_killed = 0u32;
                    let mut favorable_trades = 0u32;
                    let mut uses_sac_fodder = false;
                    let mut uses_mana_dork_blocker = false;
                    let mut uses_commander_blocker = false;
                    let mut best_ent_pow: i32 = -1;
                    let mut by_attacker: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
                    let mut distinct_blockers: HashSet<ObjectId> = HashSet::new();

                    for &(bid, aid) in assignments {
                        by_attacker.entry(aid).or_default().push(bid);
                        if distinct_blockers.insert(bid) {
                            if let Some(bobj) = state.objects.get(&bid) {
                                let bp = bobj.power.unwrap_or(0).max(0) as u32;
                                let bt = bobj.toughness.unwrap_or(0).max(0) as u32;
                                total_blocker_pow += bp;
                                total_blocker_tough += bt;
                                total_blocker_mv += bobj.effective_mana_value().min(10);
                                if is_sac_or_death_value_obj(bobj) {
                                    uses_sac_fodder = true;
                                }
                                if has_mana_ability(bobj) {
                                    uses_mana_dork_blocker = true;
                                }
                                if bobj.is_commander {
                                    uses_commander_blocker = true;
                                }
                                if (bp as i32) > best_ent_pow {
                                    if let Some(&eidx) = entity_index.get(&bid.0) {
                                        tgt_ent = eidx;
                                        best_ent_pow = bp as i32;
                                    }
                                }
                            }
                        }
                    }

                    let distinct_attackers_blocked = by_attacker.len();
                    let has_gang_block = by_attacker.values().any(|bs| bs.len() >= 2);

                    for (aid, blist) in &by_attacker {
                        let Some(aobj) = state.objects.get(aid) else {
                            continue;
                        };
                        if tgt_seat < 0 {
                            tgt_seat = rel_seat(state, perspective, aobj.controller);
                        }
                        let ap = aobj.power.unwrap_or(0).max(0) as u32;
                        let at = aobj.toughness.unwrap_or(0).max(0) as u32;
                        let a_ds = aobj.keywords.contains(&Keyword::DoubleStrike);
                        let a_fs = a_ds || aobj.keywords.contains(&Keyword::FirstStrike);
                        let a_dt = aobj.keywords.contains(&Keyword::Deathtouch);
                        let a_trample = aobj.keywords.contains(&Keyword::Trample)
                            || aobj
                                .keywords
                                .contains(&Keyword::TrampleOverPlaneswalkers);
                        let a_ind = aobj.keywords.contains(&Keyword::Indestructible);
                        let eff_ap = if a_ds { ap.saturating_mul(2) } else { ap };
                        blocked_pow += ap;

                        let mut sum_bp = 0u32;
                        let mut sum_bt = 0u32;
                        let mut fs_bp = 0u32;
                        let mut any_b_dt = false;
                        let mut fs_b_dt = false;
                        let mut non_ind_blockers: Vec<(u32, u32, u32, bool)> = Vec::new();

                        for &bid in blist {
                            let Some(bobj) = state.objects.get(&bid) else {
                                continue;
                            };
                            let bp = bobj.power.unwrap_or(0).max(0) as u32;
                            let bt = bobj.toughness.unwrap_or(0).max(0) as u32;
                            let b_fs = bobj.keywords.contains(&Keyword::FirstStrike)
                                || bobj.keywords.contains(&Keyword::DoubleStrike);
                            let b_dt = bobj.keywords.contains(&Keyword::Deathtouch);
                            let b_ind = bobj.keywords.contains(&Keyword::Indestructible);
                            sum_bp += bp;
                            sum_bt += bt;
                            if bp > 0 && b_dt {
                                any_b_dt = true;
                            }
                            if b_fs {
                                fs_bp += bp;
                                if bp > 0 && b_dt {
                                    fs_b_dt = true;
                                }
                            }
                            if !b_ind {
                                let bval = bp * 2 + bt + bobj.effective_mana_value().min(10);
                                non_ind_blockers.push((bval, bt, bp, b_fs));
                            }
                        }

                        let blocker_first_kills =
                            !a_ind && !a_fs && ((fs_bp >= at && at > 0) || fs_b_dt);
                        let dmg_prev = if !a_trample || blocker_first_kills {
                            eff_ap
                        } else {
                            sum_bt.min(eff_ap)
                        };
                        total_dmg_prevented += dmg_prev;

                        non_ind_blockers.sort_by(|a, b| b.0.cmp(&a.0));
                        let mut dead_blockers = 0u32;
                        let mut dead_val = 0u32;
                        let mut dead_normal_pow = 0u32;
                        if !blocker_first_kills && ap > 0 {
                            let mut rem_dmg = ap;
                            for &(bval, bt, bp, b_fs) in &non_ind_blockers {
                                let lethal = if a_dt { 1 } else { bt.max(1) };
                                if rem_dmg >= lethal {
                                    rem_dmg -= lethal;
                                    dead_blockers += 1;
                                    dead_val += bval;
                                    blocker_exp += bp + 1;
                                    if a_fs && !b_fs {
                                        dead_normal_pow += bp;
                                    }
                                }
                            }
                        }

                        let eff_bp = sum_bp.saturating_sub(dead_normal_pow);
                        let kills_attacker = !a_ind
                            && (blocker_first_kills
                                || (eff_bp >= at && at > 0)
                                || (any_b_dt && (!a_fs || eff_bp > 0 || fs_b_dt)));
                        if kills_attacker {
                            attackers_killed += 1;
                        }
                        let a_val = ap * 2 + at + aobj.effective_mana_value().min(10);
                        if (dead_blockers == 0 && (kills_attacker || dmg_prev > 0))
                            || (kills_attacker && dead_val <= a_val)
                        {
                            favorable_trades += 1;
                        }
                    }

                    f[3] = (total_blocker_tough.min(30) as f32) / 15.0;
                    f[5] = (total_blocker_pow.min(30) as f32) / 15.0;
                    f[6] = if uses_commander_blocker { 1.0 } else { 0.0 };
                    f[14] = (attackers_killed.min(4) as f32) / 4.0;
                    f[18] = (total_dmg_prevented.min(30) as f32) / 15.0;
                    f[23] = (blocked_pow.min(30) as f32) / 15.0;
                    f[24] = (blocker_exp.min(20) as f32) / 10.0;
                    f[30] = if uses_mana_dork_blocker { 1.0 } else { 0.0 };
                    f[43] = ((favorable_trades as f32)
                        / (distinct_attackers_blocked.max(1) as f32))
                        .clamp(0.0, 1.0);
                    f[47] = if distinct_attackers_blocked > 1 {
                        1.0
                    } else {
                        0.0
                    };
                    f[48] = if has_gang_block { 1.0 } else { 0.0 };
                    f[52] = (distinct_attackers_blocked.min(8) as f32) / 8.0;
                    f[56] = (distinct_blockers.len().min(8) as f32) / 8.0;
                    f[57] = (total_blocker_mv.min(24) as f32) / 24.0;
                    f[60] = if uses_sac_fodder { 1.0 } else { 0.0 };
                    f[61] = if opp_open_mana >= 2 { 1.0 } else { 0.0 };
                }
                None
            }
            GameAction::ChooseTarget { target } => {
                if let Some(tr) = target {
                    link_target_ref(
                        state,
                        perspective,
                        tr,
                        &entity_index,
                        &mut tgt_seat,
                        &mut tgt_ent,
                        &mut f,
                    );
                } else {
                    f[51] = 1.0; // stop/confirm/decline
                }
                None
            }
            GameAction::SelectTargets { targets } => {
                if let Some(tr) = targets.first() {
                    link_target_ref(
                        state,
                        perspective,
                        tr,
                        &entity_index,
                        &mut tgt_seat,
                        &mut tgt_ent,
                        &mut f,
                    );
                } else {
                    f[51] = 1.0;
                }
                f[56] = (targets.len().min(8) as f32) / 8.0;
                if targets.len() > 1 {
                    f[47] = 1.0;
                }
                None
            }
            GameAction::SelectCards { cards } => {
                f[12] = prompt_polarity;
                if cards.is_empty() {
                    f[51] = 1.0;
                    f[56] = 0.0;
                } else {
                    let first = cards[0];
                    tgt_ent = entity_index.get(&first.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(&first) {
                        tgt_seat = rel_seat(state, perspective, obj.controller);
                    }
                    fill_card_set_aggregates(state, cards, &mut f);
                }
                None
            }
            GameAction::ChooseTopOrBottom { top } => {
                let obj_id = match &state.waiting_for {
                    WaitingFor::TopOrBottomChoice { object_id, .. } => Some(*object_id),
                    WaitingFor::ClashCardPlacement { card, .. } => Some(*card),
                    _ => None,
                };
                tgt_seat = 0;
                if let Some(oid) = obj_id {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(&oid) {
                        f[2] = if is_land(obj) { 1.0 } else { 0.0 };
                        f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                    }
                }
                if *top {
                    f[51] = 1.0;
                    f[52] = 0.25;
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::ArrangeLibraryTop { arrangements } => {
                let top_card = arrangements
                    .iter()
                    .flat_map(|a| a.top.iter())
                    .next()
                    .copied()
                    .or_else(|| {
                        arrangements
                            .iter()
                            .flat_map(|a| a.bottom.iter())
                            .next()
                            .copied()
                    });
                let top_count: usize = arrangements.iter().map(|a| a.top.len()).sum();
                let bottom_count: usize = arrangements.iter().map(|a| a.bottom.len()).sum();
                tgt_seat = 0;
                if let Some(oid) = top_card {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(&oid) {
                        f[2] = if is_land(obj) { 1.0 } else { 0.0 };
                        f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                    }
                }
                f[56] = (top_count.min(8) as f32) / 8.0;
                f[51] = if top_count > 0 { 1.0 } else { 0.0 };
                f[1] = if top_count == 0 && bottom_count > 0 {
                    1.0
                } else {
                    0.0
                };
                f[12] = 0.5;
                let total = (top_count + bottom_count).max(1);
                let top_pos_norm = if let (
                    Some(tc),
                    WaitingFor::LibraryTopArrangement { sets, .. },
                ) = (top_card, &state.waiting_for)
                {
                    sets.iter()
                        .flat_map(|s| s.cards.iter())
                        .position(|&id| id == tc)
                        .map(|p| ((p + 1) as f32) / ((total + 1) as f32))
                } else {
                    None
                };
                f[52] = top_pos_norm.unwrap_or_else(|| (top_count as f32) / (total as f32));
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::SelectModes { indices } => {
                f[48] = if indices.len() > 1 { 1.0 } else { 0.0 };
                f[56] = (indices.len().min(8) as f32) / 8.0;
                if let Some(&first) = indices.first() {
                    f[52] = ((first + 1).min(8) as f32) / 8.0;
                }
                if indices.len() > 1 {
                    f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                }
                None
            }
            GameAction::ChooseX { value } => {
                f[41] = ((*value).min(10) as f32) / 5.0;
                f[52] = ((*value).min(8) as f32) / 8.0;
                None
            }
            GameAction::ChooseOption { choice } => {
                let (opt_pos, opt_len, subject_oid) = match &state.waiting_for {
                    WaitingFor::NamedChoice {
                        options,
                        decision_subject_id,
                        ..
                    } => (
                        options.iter().position(|o| o == choice),
                        options.len(),
                        *decision_subject_id,
                    ),
                    WaitingFor::OpponentGuess { options, .. } => {
                        (options.iter().position(|o| o == choice), options.len(), None)
                    }
                    WaitingFor::VoteChoice {
                        options, source_id, ..
                    } => (
                        options.iter().position(|o| o == choice),
                        options.len(),
                        Some(*source_id),
                    ),
                    WaitingFor::CostTypeChoice {
                        options,
                        pending_cast,
                        ..
                    } => (
                        options.iter().position(|o| o == choice),
                        options.len(),
                        Some(pending_cast.object_id),
                    ),
                    _ => (None, 0, None),
                };
                if let Some(oid) = subject_oid {
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                }
                let color_norm = fill_color_name_bits(choice, &mut f);
                f[52] = if let Some(pos) = opt_pos {
                    ((pos + 1) as f32) / ((opt_len + 1) as f32)
                } else if let Some(cn) = color_norm {
                    cn
                } else {
                    (((fnv1a_64_signed(choice) as u64) % 997) + 1) as f32 / 1000.0
                };
                f[51] = if opt_pos == Some(0) { 1.0 } else { 0.0 };
                None
            }
            GameAction::ChooseBranch { index } => {
                f[51] = if *index == 0 { 1.0 } else { 0.0 };
                f[52] = ((*index + 1).min(8) as f32) / 8.0;
                if let WaitingFor::ChooseOneOfBranch {
                    source_id,
                    branches,
                    ..
                } = &state.waiting_for
                {
                    tgt_ent = entity_index.get(&source_id.0).copied().unwrap_or(-1);
                    if !branches.is_empty() {
                        f[52] = ((*index + 1) as f32) / ((branches.len() + 1) as f32);
                    }
                    if let Some(br) = branches.get(*index) {
                        fill_ability_effect_action_signals(br, &mut f, 0);
                        if let Some(cost) = br.cost.as_ref() {
                            fill_cost_features(cost, &mut f);
                        }
                    }
                }
                None
            }
            GameAction::ChooseManaColor { choice, count } => {
                f[30] = 1.0;
                f[56] = ((*count).min(8) as f32) / 8.0;
                tgt_seat = 0;
                if let WaitingFor::ChooseManaColor { context, .. } = &state.waiting_for {
                    let src_id = match context {
                        ManaChoiceContext::ManaAbility(pma) => pma.source_id,
                        ManaChoiceContext::ResolvingEffect(ra) => ra.source_id,
                    };
                    tgt_ent = entity_index.get(&src_id.0).copied().unwrap_or(-1);
                }
                match choice {
                    ManaChoice::SingleColor(mt) => {
                        f[52] = mana_type_norm(*mt);
                        fill_mana_type_color_bits(*mt, &mut f);
                        let bit = mana_type_color_mask(*mt);
                        f[12] = if (bit & own_hand_colors) != 0 {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    ManaChoice::Combination(mts) => {
                        let mut mask = 0u8;
                        let mut code = 0u64;
                        for &mt in mts {
                            fill_mana_type_color_bits(mt, &mut f);
                            mask |= mana_type_color_mask(mt);
                            code = code
                                .wrapping_mul(7)
                                .wrapping_add(mana_type_ordinal(mt) as u64 + 1);
                        }
                        f[47] = if mts.len() > 1 { 1.0 } else { 0.0 };
                        f[12] = if (mask & own_hand_colors) != 0 {
                            1.0
                        } else {
                            0.0
                        };
                        f[52] = ((code % 997) + 1) as f32 / 1000.0;
                    }
                }
                None
            }
            GameAction::ChooseSpecializeColor { color } => {
                let mt = ManaType::from(*color);
                f[44] = 1.0;
                f[52] = mana_color_norm(*color);
                fill_mana_type_color_bits(mt, &mut f);
                tgt_seat = 0;
                if let WaitingFor::SpecializeColor { object_id, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                }
                None
            }
            GameAction::ChooseLegend { keep } => {
                f[51] = 1.0;
                f[12] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index.get(&keep.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(keep) {
                    f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                    f[4] = if is_permanent_card(obj) && !is_creature(obj) && !is_land(obj) {
                        1.0
                    } else {
                        0.0
                    };
                    f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                    f[6] = if obj.is_commander { 1.0 } else { 0.0 };
                    f[18] = (obj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                    f[19] = if obj.tapped || obj.summoning_sick {
                        1.0
                    } else {
                        0.0
                    };
                }
                if let WaitingFor::ChooseLegend { candidates, .. } = &state.waiting_for {
                    if let Some(pos) = candidates.iter().position(|id| id == keep) {
                        f[52] = ((pos + 1) as f32) / ((candidates.len() + 1) as f32);
                    }
                }
                None
            }
            GameAction::ChoosePermanentTypeSlot { slot } => {
                f[40] = 1.0;
                f[44] = 1.0;
                tgt_seat = 0;
                if let WaitingFor::ChoosePermanentTypeSlot { object_id, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                }
                f[2] = if *slot == CoreType::Land { 1.0 } else { 0.0 };
                f[3] = if *slot == CoreType::Creature { 1.0 } else { 0.0 };
                f[4] = if matches!(
                    slot,
                    CoreType::Artifact
                        | CoreType::Enchantment
                        | CoreType::Planeswalker
                        | CoreType::Battle
                ) {
                    1.0
                } else {
                    0.0
                };
                f[52] = match slot {
                    CoreType::Land => 1.0 / 8.0,
                    CoreType::Creature => 2.0 / 8.0,
                    CoreType::Artifact => 3.0 / 8.0,
                    CoreType::Enchantment => 4.0 / 8.0,
                    CoreType::Planeswalker => 5.0 / 8.0,
                    CoreType::Battle => 6.0 / 8.0,
                    CoreType::Instant => 7.0 / 8.0,
                    _ => 1.0,
                };
                None
            }
            GameAction::ChoosePile { pile } => {
                match pile {
                    PileSide::A => {
                        f[51] = 1.0;
                        f[52] = 0.25;
                    }
                    PileSide::B => {
                        f[52] = 0.75;
                    }
                }
                f[12] = 0.5;
                if let WaitingFor::SeparatePilesChoice { current, .. } = &state.waiting_for {
                    let pile_cards: Vec<ObjectId> = match pile {
                        PileSide::A => current.pile_a.iter().copied().collect(),
                        PileSide::B => current.pile_b.iter().copied().collect(),
                    };
                    if let Some(first) = pile_cards.first() {
                        tgt_ent = entity_index.get(&first.0).copied().unwrap_or(-1);
                    }
                    fill_card_set_aggregates(state, &pile_cards, &mut f);
                }
                None
            }
            GameAction::SubmitPilePartition { pile_a } => {
                f[12] = 0.5;
                if let Some(first) = pile_a.first() {
                    tgt_ent = entity_index.get(&first.0).copied().unwrap_or(-1);
                } else {
                    f[51] = 1.0;
                }
                fill_card_set_aggregates(state, pile_a, &mut f);
                if let WaitingFor::SeparatePilesPartition { eligible, .. } = &state.waiting_for {
                    let tot = eligible.len().max(1);
                    f[52] = (pile_a.len() as f32) / (tot as f32);
                } else {
                    f[52] = (pile_a.len().min(8) as f32) / 8.0;
                }
                None
            }
            GameAction::ChooseReplacement { index } => {
                f[51] = if *index == 0 { 1.0 } else { 0.0 };
                if let WaitingFor::ReplacementChoice {
                    candidate_count,
                    candidates,
                    ..
                } = &state.waiting_for
                {
                    let total = (*candidate_count).max(candidates.len()).max(1);
                    f[52] = ((*index + 1) as f32) / ((total + 1) as f32);
                    if let Some(c) = candidates.get(*index) {
                        tgt_ent = entity_index.get(&c.source_id.0).copied().unwrap_or(-1);
                    }
                } else {
                    f[52] = ((*index + 1).min(8) as f32) / 8.0;
                }
                None
            }
            GameAction::ChooseEntryController { opponent }
            | GameAction::ChooseGiftRecipient { opponent }
            | GameAction::ChooseBattleProtector {
                protector: opponent,
            }
            | GameAction::ChooseStartingPlayer { player: opponent }
            | GameAction::ChooseDrawStepPlayer { player: opponent }
            | GameAction::ChooseClashOpponent { opponent }
            | GameAction::ChooseZoneOpponentChooser { opponent }
            | GameAction::ChoosePileOpponent { opponent }
            | GameAction::ChooseAnnouncingOpponent { opponent } => {
                tgt_seat = rel_seat(state, perspective, *opponent);
                f[52] = ((tgt_seat.max(0) + 1) as f32) / 5.0;
                f[51] = if *opponent == perspective { 1.0 } else { 0.0 };
                f[11] = if *opponent == perspective { -1.0 } else { 1.0 };
                if let Some(pl) = state.players.get(opponent.0 as usize) {
                    f[15] = (1.0 - (pl.life.max(0) as f32 / start_life).min(1.0)).clamp(0.0, 1.0);
                }
                if let WaitingFor::BattleProtectorChoice { battle_id, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&battle_id.0).copied().unwrap_or(-1);
                }
                None
            }
            GameAction::ChooseAssistPlayer { player } => {
                if let Some(pid) = player {
                    tgt_seat = rel_seat(state, perspective, *pid);
                    f[51] = 1.0;
                    f[52] = ((tgt_seat.max(0) + 1) as f32) / 5.0;
                } else {
                    f[1] = 1.0;
                    f[52] = 0.0;
                }
                None
            }
            GameAction::CommitAssistPayment { generic } => {
                f[41] = ((*generic).min(10) as f32) / 5.0;
                f[51] = if *generic > 0 { 1.0 } else { 0.0 };
                f[1] = if *generic == 0 { 1.0 } else { 0.0 };
                f[52] = ((*generic).min(8) as f32) / 8.0;
                None
            }
            GameAction::ChooseRingBearer { target } => {
                f[51] = 1.0;
                f[12] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index.get(&target.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(target) {
                    f[3] = 1.0;
                    f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                    f[18] = (obj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                }
                None
            }
            GameAction::ChoosePair { partner } => {
                tgt_seat = 0;
                if let Some(oid) = partner {
                    f[51] = 1.0;
                    f[12] = 1.0;
                    f[52] = 0.25;
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(oid) {
                        f[3] = 1.0;
                        f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                        f[18] = (obj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                    }
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::ChooseDamageSource { source } => {
                f[51] = 1.0;
                f[52] = 0.5;
                tgt_ent = entity_index.get(&source.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(source) {
                    tgt_seat = rel_seat(state, perspective, obj.controller);
                    f[11] = if obj.controller == perspective {
                        -1.0
                    } else {
                        1.0
                    };
                    f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                    f[18] = (obj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                }
                None
            }
            GameAction::ChooseDungeon { dungeon } => {
                f[51] = 1.0;
                tgt_seat = 0;
                f[52] = match dungeon {
                    DungeonId::LostMineOfPhandelver => 1.0 / 6.0,
                    DungeonId::DungeonOfTheMadMage => 2.0 / 6.0,
                    DungeonId::TombOfAnnihilation => 3.0 / 6.0,
                    DungeonId::Undercity => 4.0 / 6.0,
                    DungeonId::BaldursGateWilderness => 5.0 / 6.0,
                };
                None
            }
            GameAction::ChooseDungeonRoom { room_index } => {
                f[51] = 1.0;
                tgt_seat = 0;
                f[52] = ((*room_index as usize + 1).min(8) as f32) / 8.0;
                None
            }
            GameAction::ChoosePlayDraw { play_first } => {
                tgt_seat = 0;
                if *play_first {
                    f[51] = 1.0;
                    f[52] = 0.25;
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::ChooseUntap { object_id, untap } => {
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                if *untap {
                    f[51] = 1.0;
                    f[12] = 1.0;
                    f[52] = 0.25;
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::ChooseExert { exert } => {
                tgt_seat = 0;
                f[42] = 1.0;
                if let WaitingFor::ExertChoice { attacker, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&attacker.0).copied().unwrap_or(-1);
                }
                if *exert {
                    f[51] = 1.0;
                    f[52] = 0.25;
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::ChooseEnlist { target } => {
                tgt_seat = 0;
                f[42] = 1.0;
                if let Some(oid) = target {
                    f[51] = 1.0;
                    f[52] = 0.25;
                    tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(oid) {
                        f[18] = (obj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                    }
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::DistributeAmong { distribution } => {
                if let Some((tr, _)) = distribution
                    .iter()
                    .find(|(_, a)| *a > 0)
                    .or_else(|| distribution.first())
                {
                    link_target_ref(
                        state,
                        perspective,
                        tr,
                        &entity_index,
                        &mut tgt_seat,
                        &mut tgt_ent,
                        &mut f,
                    );
                }
                let total_amt: u32 = distribution.iter().map(|(_, a)| *a).sum();
                let non_zero = distribution.iter().filter(|(_, a)| *a > 0).count();
                let max_amt: u32 = distribution.iter().map(|(_, a)| *a).max().unwrap_or(0);
                f[56] = (non_zero.min(8) as f32) / 8.0;
                f[47] = if non_zero > 1 { 1.0 } else { 0.0 };
                f[41] = (total_amt.min(10) as f32) / 5.0;
                f[52] = if total_amt > 0 {
                    (max_amt as f32) / (total_amt as f32)
                } else {
                    0.0
                };
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::AssignCombatDamage {
                mode,
                assignments,
                trample_damage,
                controller_damage,
            } => {
                f[42] = 1.0;
                let total_blockers: u32 = assignments.iter().map(|(_, d)| *d).sum();
                let spill = *trample_damage + *controller_damage;
                let total = total_blockers + spill;
                f[18] = (total_blockers.min(30) as f32) / 15.0;
                f[20] = (spill.min(30) as f32) / 15.0;
                f[56] = (assignments.iter().filter(|(_, d)| *d > 0).count().min(8) as f32) / 8.0;
                f[52] = if matches!(mode, CombatDamageAssignmentMode::AsThoughUnblocked) {
                    0.75
                } else if total > 0 {
                    (spill as f32) / (total as f32)
                } else {
                    0.25
                };
                if let Some((bid, _)) = assignments
                    .iter()
                    .find(|(_, d)| *d > 0)
                    .or_else(|| assignments.first())
                {
                    tgt_ent = entity_index.get(&bid.0).copied().unwrap_or(-1);
                } else if let WaitingFor::AssignCombatDamage { attacker_id, .. } =
                    &state.waiting_for
                {
                    tgt_ent = entity_index.get(&attacker_id.0).copied().unwrap_or(-1);
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::AssignBlockerDamage { assignments } => {
                f[42] = 1.0;
                let total_dmg: u32 = assignments.iter().map(|(_, d)| *d).sum();
                f[23] = (total_dmg.min(30) as f32) / 15.0;
                f[56] = (assignments.iter().filter(|(_, d)| *d > 0).count().min(8) as f32) / 8.0;
                if let Some((aid, _)) = assignments
                    .iter()
                    .find(|(_, d)| *d > 0)
                    .or_else(|| assignments.first())
                {
                    tgt_ent = entity_index.get(&aid.0).copied().unwrap_or(-1);
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::ChooseCountersToRemove { selections } => {
                let total: u32 = selections.iter().map(|s| s.count).sum();
                f[56] = (total.min(8) as f32) / 8.0;
                f[41] = (total.min(10) as f32) / 5.0;
                f[51] = if total == 0 { 1.0 } else { 0.0 };
                f[52] = (selections.len().min(8) as f32) / 8.0;
                if let WaitingFor::RemoveCountersChoice { source_id, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&source_id.0).copied().unwrap_or(-1);
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::ChooseCounterMoveDistribution { selections } => {
                let total: u32 = selections.iter().map(|s| s.count).sum();
                f[56] = (total.min(8) as f32) / 8.0;
                f[41] = (total.min(10) as f32) / 5.0;
                f[51] = if total == 0 { 1.0 } else { 0.0 };
                if let Some(first) = selections
                    .iter()
                    .find(|s| s.count > 0)
                    .or_else(|| selections.first())
                {
                    tgt_ent = entity_index
                        .get(&first.destination_id.0)
                        .copied()
                        .unwrap_or(-1);
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::SubmitPayAmount { amount } => {
                f[41] = ((*amount).min(10) as f32) / 5.0;
                f[51] = if *amount > 0 { 1.0 } else { 0.0 };
                f[1] = if *amount == 0 { 1.0 } else { 0.0 };
                if let WaitingFor::PayAmountChoice { max, source_id, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&source_id.0).copied().unwrap_or(-1);
                    f[52] = if *max > 0 {
                        (*amount as f32) / (*max as f32)
                    } else {
                        0.0
                    };
                } else {
                    f[52] = ((*amount).min(8) as f32) / 8.0;
                }
                None
            }
            GameAction::SubmitPhyrexianChoices { choices } => {
                let life_cnt = choices
                    .iter()
                    .filter(|c| matches!(c, ShardChoice::PayLife))
                    .count();
                let mana_cnt = choices.len().saturating_sub(life_cnt);
                f[55] = ((life_cnt * 2).min(10) as f32) / 10.0;
                f[5] = (mana_cnt.min(10) as f32) / 5.0;
                f[51] = 1.0;
                f[52] = if !choices.is_empty() {
                    (life_cnt as f32) / (choices.len() as f32)
                } else {
                    0.0
                };
                if let WaitingFor::PhyrexianPayment { spell_object, .. } = &state.waiting_for {
                    tgt_ent = entity_index.get(&spell_object.0).copied().unwrap_or(-1);
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::OrderTriggers { order } => {
                f[56] = (order.len().min(8) as f32) / 8.0;
                f[52] = order
                    .first()
                    .map(|&first| ((first + 1).min(8) as f32) / 8.0)
                    .unwrap_or(0.0);
                if let WaitingFor::OrderTriggers { triggers, .. } = &state.waiting_for {
                    if let Some(&first_i) = order.first() {
                        if let Some(tr) = triggers.get(first_i) {
                            tgt_ent = entity_index.get(&tr.source_id.0).copied().unwrap_or(-1);
                        }
                    }
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::OrderCostReductions {
                order,
                hybrid_announcement,
            } => {
                f[56] = (order.len().min(8) as f32) / 8.0;
                f[52] = order
                    .first()
                    .map(|&first| ((first + 1).min(8) as f32) / 8.0)
                    .unwrap_or(0.0);
                f[44] = if !hybrid_announcement.is_empty() {
                    1.0
                } else {
                    0.0
                };
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::TapLandForMana { selection }
            | GameAction::ActivateManaSource { selection } => {
                f[30] = 1.0;
                f[32] = 1.0;
                f[39] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index
                    .get(&selection.source.object_id.0)
                    .copied()
                    .unwrap_or(-1);
                f[52] = mana_type_norm(selection.mana_type);
                fill_mana_type_color_bits(selection.mana_type, &mut f);
                if let Some(combo) = selection.atomic_combination.as_ref() {
                    for &mt in combo {
                        fill_mana_type_color_bits(mt, &mut f);
                    }
                    f[56] = (combo.len().min(8) as f32) / 8.0;
                }
                match selection.penalty {
                    ManaSourcePenalty::None => {}
                    ManaSourcePenalty::Sacrifices => {
                        f[33] = 1.0;
                        f[46] = 1.0;
                    }
                    ManaSourcePenalty::PaysLifeOnActivation { fixed_amount }
                    | ManaSourcePenalty::DealsDamageOnResolution { fixed_amount } => {
                        f[46] = 1.0;
                        f[55] = (fixed_amount.unwrap_or(1).min(10) as f32) / 10.0;
                    }
                    ManaSourcePenalty::HasIrreversibleContinuation => {
                        f[46] = 1.0;
                    }
                }
                None
            }
            GameAction::Transform { object_id } => {
                f[32] = 1.0;
                f[44] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(object_id) {
                    f[3] = if is_creature(obj) { 1.0 } else { 0.0 };
                    f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                }
                None
            }
            GameAction::PlayFaceDown { object_id, .. } => {
                f[3] = 1.0;
                f[44] = 1.0;
                f[5] = 3.0 / 5.0;
                f[57] = remaining_mana_ratio(own_avail_mana, 3);
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                None
            }
            GameAction::TurnFaceUp { object_id, x } => {
                f[32] = 1.0;
                f[39] = 1.0; // CR 116.2b special action at instant speed
                f[44] = 1.0;
                f[41] = ((*x).min(10) as f32) / 5.0;
                tgt_seat = 0;
                tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                if let Some(obj) = state.objects.get(object_id) {
                    f[5] = (obj.effective_mana_value().min(10) as f32) / 5.0;
                }
                None
            }
            GameAction::ActivateNinjutsu {
                ninjutsu_object_id,
                creature_to_return,
            } => {
                f[32] = 1.0;
                f[39] = 1.0;
                f[42] = 1.0;
                f[44] = 1.0;
                f[3] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index
                    .get(&ninjutsu_object_id.0)
                    .copied()
                    .unwrap_or(-1);
                if let Some(nobj) = state.objects.get(ninjutsu_object_id) {
                    f[6] = if nobj.is_commander { 1.0 } else { 0.0 };
                    let mv = nobj
                        .keywords
                        .iter()
                        .find_map(|k| match k {
                            Keyword::Ninjutsu(c) | Keyword::CommanderNinjutsu(c) => {
                                Some(c.mana_value())
                            }
                            _ => None,
                        })
                        .unwrap_or_else(|| nobj.effective_mana_value());
                    f[5] = (mv.min(10) as f32) / 5.0;
                    f[57] = remaining_mana_ratio(own_avail_mana, mv);
                }
                if let Some(robj) = state.objects.get(creature_to_return) {
                    f[18] = (robj.power.unwrap_or(0).clamp(0, 30) as f32) / 15.0;
                    f[13] = (robj.effective_mana_value().min(10) as f32) / 5.0;
                }
                None
            }
            GameAction::RetargetSpell { new_targets } => {
                if let Some(tr) = new_targets.iter().flatten().next() {
                    link_target_ref(
                        state,
                        perspective,
                        tr,
                        &entity_index,
                        &mut tgt_seat,
                        &mut tgt_ent,
                        &mut f,
                    );
                }
                let changed = new_targets.iter().filter(|t| t.is_some()).count();
                f[56] = (changed.min(8) as f32) / 8.0;
                f[47] = if changed > 1 { 1.0 } else { 0.0 };
                f[51] = if changed == 0 { 1.0 } else { 0.0 };
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::ChooseKeptCreatures { kept }
            | GameAction::ChooseKeptPermanents { kept } => {
                f[12] = 1.0;
                tgt_seat = 0;
                if let Some(first) = kept.first() {
                    tgt_ent = entity_index.get(&first.0).copied().unwrap_or(-1);
                    fill_card_set_aggregates(state, kept, &mut f);
                } else {
                    f[51] = 1.0;
                }
                None
            }
            GameAction::SelectCategoryPermanents { choices } => {
                f[12] = 1.0;
                tgt_seat = 0;
                let kept: Vec<ObjectId> = choices.iter().flatten().copied().collect();
                if let Some(first) = kept.first() {
                    tgt_ent = entity_index.get(&first.0).copied().unwrap_or(-1);
                    fill_card_set_aggregates(state, &kept, &mut f);
                } else {
                    f[51] = 1.0;
                }
                None
            }
            GameAction::ChooseOutsideGameCards { selections } => {
                f[12] = 1.0;
                f[56] = (selections.len().min(8) as f32) / 8.0;
                f[47] = if selections.len() > 1 { 1.0 } else { 0.0 };
                if selections.is_empty() {
                    f[51] = 1.0;
                } else if let Some(first) = selections.first() {
                    match first {
                        OutsideGameSelection::FaceUpExile { object_id } => {
                            tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                            f[40] = 1.0;
                        }
                        OutsideGameSelection::Sideboard { sideboard_index } => {
                            f[52] = ((*sideboard_index + 1).min(16) as f32) / 16.0;
                        }
                        OutsideGameSelection::BoosterPack { pack_slot } => {
                            f[52] = ((*pack_slot + 1).min(16) as f32) / 16.0;
                        }
                        OutsideGameSelection::Companion => {
                            f[52] = 1.0;
                        }
                    }
                }
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::DeclareCompanion { choice } => {
                tgt_seat = 0;
                match choice {
                    CompanionDeclaration::Reveal(_) => {
                        f[51] = 1.0;
                        f[12] = 1.0;
                        f[52] = 0.25;
                    }
                    CompanionDeclaration::Decline => {
                        f[1] = 1.0;
                        f[52] = 0.75;
                    }
                }
                None
            }
            GameAction::CompanionToHand => {
                f[32] = 1.0;
                f[44] = 1.0;
                f[5] = 3.0 / 5.0;
                f[57] = remaining_mana_ratio(own_avail_mana, 3);
                tgt_seat = 0;
                None
            }
            GameAction::ChooseMutateMergeSide { side } => {
                tgt_seat = 0;
                if let WaitingFor::MutateMergeChoice {
                    merging_id,
                    target_id,
                    ..
                } = &state.waiting_for
                {
                    let anchor = match side {
                        MergeSide::Top => *merging_id,
                        MergeSide::Bottom => *target_id,
                    };
                    tgt_ent = entity_index.get(&anchor.0).copied().unwrap_or(-1);
                }
                match side {
                    MergeSide::Top => {
                        f[51] = 1.0;
                        f[52] = 0.25;
                    }
                    MergeSide::Bottom => {
                        f[52] = 0.75;
                    }
                }
                None
            }
            GameAction::CipherEncode { creature } => {
                tgt_seat = 0;
                if let Some(cid) = creature {
                    f[51] = 1.0;
                    f[12] = 1.0;
                    f[52] = 0.25;
                    tgt_ent = entity_index.get(&cid.0).copied().unwrap_or(-1);
                } else {
                    f[1] = 1.0;
                    f[52] = 0.75;
                }
                None
            }
            GameAction::KeepAllCopyTargets => {
                f[51] = 1.0;
                f[52] = 0.0;
                None
            }
            GameAction::SubmitVoteCandidate { candidate_index } => {
                f[52] = ((*candidate_index as usize + 1).min(16) as f32) / 16.0;
                if let WaitingFor::VoteChoice {
                    candidate_objects, ..
                } = &state.waiting_for
                {
                    if let Some(oid) = candidate_objects.get(*candidate_index as usize) {
                        tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
                    }
                }
                None
            }
            GameAction::ChooseMeldPair {
                source_id,
                partner_id,
            } => {
                f[51] = 1.0;
                tgt_seat = 0;
                tgt_ent = entity_index
                    .get(&source_id.0)
                    .or_else(|| entity_index.get(&partner_id.0))
                    .copied()
                    .unwrap_or(-1);
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
            GameAction::ChooseEntryAttackTarget { target } => {
                f[42] = 1.0;
                match target {
                    AttackTarget::Player(pid) => {
                        tgt_seat = rel_seat(state, perspective, *pid);
                        f[52] = ((tgt_seat.max(0) + 1) as f32) / 5.0;
                    }
                    AttackTarget::Planeswalker(pwid) => {
                        tgt_ent = entity_index.get(&pwid.0).copied().unwrap_or(-1);
                        f[59] = 1.0;
                    }
                    AttackTarget::Battle(bid) => {
                        tgt_ent = entity_index.get(&bid.0).copied().unwrap_or(-1);
                        f[49] = 1.0;
                    }
                }
                None
            }
            GameAction::MulliganDecision { choice } => {
                match choice {
                    MulliganChoice::Keep => {
                        f[51] = 1.0; // confirm/keep
                        f[12] = 1.0;
                    }
                    MulliganChoice::Mulligan => {
                        f[1] = 1.0; // mulligan/decline hand
                    }
                    MulliganChoice::UseSerumPowder { object_id } => {
                        tgt_ent = entity_index.get(&object_id.0).copied().unwrap_or(-1);
                    }
                    MulliganChoice::FreeReveal => {
                        f[12] = 0.5;
                    }
                }
                tgt_seat = 0;
                None
            }
            GameAction::DecideOptionalEffect { accept }
            | GameAction::PayCombatTax { accept } => {
                if *accept {
                    f[51] = 1.0;
                    f[12] = 0.5;
                } else {
                    f[1] = 1.0;
                }
                None
            }
            GameAction::PayUnlessCost { pay } => {
                if *pay {
                    f[51] = 1.0;
                    f[12] = 0.5;
                } else {
                    f[1] = 1.0;
                }
                None
            }
            GameAction::CancelCast => {
                f[1] = 1.0;
                None
            }
            other => {
                if cand.metadata.tactical_class == TacticalClass::Pass {
                    f[1] = 1.0;
                }
                if cand.metadata.tactical_class == TacticalClass::Mana {
                    f[30] = 1.0;
                    f[32] = 1.0;
                }
                if let Some(src) = other.source_object() {
                    tgt_ent = entity_index.get(&src.0).copied().unwrap_or(-1);
                    if let Some(obj) = state.objects.get(&src) {
                        tgt_seat = rel_seat(state, perspective, obj.controller);
                    }
                }
                // V10.1 deterministic non-zero tie-breaker so distinct fallback options never collide
                f[37] = ((idx + 1) as f32) / ((n + 1) as f32);
                None
            }
        };

        let gid = match group_key {
            Some(k) => *group_map.entry(k).or_insert_with(|| {
                let g = next_group_id;
                next_group_id += 1;
                g
            }),
            None => {
                let g = next_group_id;
                next_group_id += 1;
                g
            }
        };

        actions.push(f);
        target_seats.push(tgt_seat);
        target_entities.push(tgt_ent);
        group_ids.push(gid);
    }

    // V10.1 Collision Guard: guarantee NO two distinct legal candidates share identical
    // `(action_features, target_entity, target_seat)` by setting deterministic `f[37]` on collisions.
    if n > 1 {
        let mut collided = vec![false; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if target_entities[i] == target_entities[j]
                    && target_seats[i] == target_seats[j]
                    && actions[i] == actions[j]
                {
                    collided[i] = true;
                    collided[j] = true;
                }
            }
        }
        for k in 0..n {
            if collided[k] {
                actions[k][37] = ((k + 1) as f32) / ((n + 1) as f32);
            }
        }
    }

    EncodedActions {
        actions,
        offsets,
        target_seats,
        target_entities,
        group_ids,
        surface,
    }
}

#[inline]
fn remaining_mana_ratio(own_avail_mana: u32, mv: u32) -> f32 {
    if mv == 0 {
        1.0
    } else {
        ((own_avail_mana.saturating_sub(mv)) as f32 / (own_avail_mana.max(1) as f32))
            .clamp(0.0, 1.0)
    }
}

#[inline]
fn mana_type_ordinal(mt: ManaType) -> u8 {
    match mt {
        ManaType::White => 0,
        ManaType::Blue => 1,
        ManaType::Black => 2,
        ManaType::Red => 3,
        ManaType::Green => 4,
        ManaType::Colorless => 5,
    }
}

#[inline]
fn mana_type_norm(mt: ManaType) -> f32 {
    (mana_type_ordinal(mt) as f32 + 1.0) / 7.0
}

#[inline]
fn mana_color_norm(c: ManaColor) -> f32 {
    match c {
        ManaColor::White => 1.0 / 6.0,
        ManaColor::Blue => 2.0 / 6.0,
        ManaColor::Black => 3.0 / 6.0,
        ManaColor::Red => 4.0 / 6.0,
        ManaColor::Green => 5.0 / 6.0,
    }
}

#[inline]
fn mana_type_color_mask(mt: ManaType) -> u8 {
    match mt {
        ManaType::White => 1 << 0,
        ManaType::Blue => 1 << 1,
        ManaType::Black => 1 << 2,
        ManaType::Red => 1 << 3,
        ManaType::Green => 1 << 4,
        ManaType::Colorless => 0,
    }
}

#[inline]
fn fill_mana_type_color_bits(mt: ManaType, f: &mut [f32; ACTION_DIM]) {
    match mt {
        ManaType::White => f[25] = 1.0,
        ManaType::Blue => f[26] = 1.0,
        ManaType::Black => f[27] = 1.0,
        ManaType::Red => f[28] = 1.0,
        ManaType::Green => f[29] = 1.0,
        ManaType::Colorless => {}
    }
}

fn fill_color_name_bits(choice: &str, f: &mut [f32; ACTION_DIM]) -> Option<f32> {
    let mt = match choice.trim().to_ascii_lowercase().as_str() {
        "white" | "w" => Some(ManaType::White),
        "blue" | "u" => Some(ManaType::Blue),
        "black" | "b" => Some(ManaType::Black),
        "red" | "r" => Some(ManaType::Red),
        "green" | "g" => Some(ManaType::Green),
        "colorless" | "c" => Some(ManaType::Colorless),
        _ => None,
    }?;
    fill_mana_type_color_bits(mt, f);
    Some(mana_type_norm(mt))
}

fn fill_card_set_aggregates(
    state: &GameState,
    cards: &[ObjectId],
    f: &mut [f32; ACTION_DIM],
) {
    f[56] = (cards.len().min(8) as f32) / 8.0;
    f[47] = if cards.len() > 1 { 1.0 } else { 0.0 };
    let mut found = 0u32;
    let mut mv_sum = 0.0f32;
    let mut land_cnt = 0u32;
    let mut creat_cnt = 0u32;
    let mut inst_sorc_cnt = 0u32;
    let mut inst_speed_cnt = 0u32;
    let mut gy_exile_cnt = 0u32;
    for cid in cards {
        if let Some(obj) = state.objects.get(cid) {
            found += 1;
            mv_sum += obj.effective_mana_value() as f32;
            if is_land(obj) {
                land_cnt += 1;
            }
            if is_creature(obj) {
                creat_cnt += 1;
            }
            if is_instant_or_sorcery(obj) {
                inst_sorc_cnt += 1;
            }
            if is_instant(obj) || has_flash(obj) {
                inst_speed_cnt += 1;
            }
            if matches!(obj.zone, Zone::Graveyard | Zone::Exile) {
                gy_exile_cnt += 1;
            }
        }
    }
    if found > 0 {
        let denom = found as f32;
        f[5] = ((mv_sum / denom).min(10.0)) / 5.0;
        f[2] = (land_cnt as f32) / denom;
        f[3] = (creat_cnt as f32) / denom;
        f[29] = (inst_sorc_cnt as f32) / denom;
        f[39] = (inst_speed_cnt as f32) / denom;
        f[40] = (gy_exile_cnt as f32) / denom;
    }
}

fn fill_crew_action_features(
    state: &GameState,
    anchor_id: ObjectId,
    crew_ids: &[ObjectId],
    f: &mut [f32; ACTION_DIM],
) {
    if let Some(vobj) = state.objects.get(&anchor_id) {
        f[3] = 1.0;
        f[5] = (vobj.effective_mana_value().min(10) as f32) / 5.0;
        f[6] = if vobj.is_commander { 1.0 } else { 0.0 };
    }
    let crew_cnt = crew_ids.len();
    let mut total_pow = 0u32;
    let mut non_sick = 0u32;
    for cid in crew_ids {
        if let Some(cobj) = state.objects.get(cid) {
            total_pow += cobj.power.unwrap_or(0).max(0) as u32;
            if !cobj.summoning_sick || has_haste(cobj) {
                non_sick += 1;
            }
        }
    }
    f[18] = (total_pow.min(30) as f32) / 15.0;
    f[56] = (crew_cnt.min(8) as f32) / 8.0;
    f[24] = if crew_cnt > 0 {
        (non_sick as f32) / (crew_cnt as f32)
    } else {
        0.0
    };
}

fn fill_ability_effect_action_signals(
    ab: &AbilityDefinition,
    f: &mut [f32; ACTION_DIM],
    depth: u8,
) {
    if depth >= 6 {
        return;
    }
    match ab.effect.as_ref() {
        Effect::Draw { .. }
        | Effect::Dig { .. }
        | Effect::Scry { .. }
        | Effect::Surveil { .. }
        | Effect::Explore { .. }
        | Effect::ExploreAll { .. }
        | Effect::Connive { .. } => {
            f[8] = 1.0;
        }
        Effect::Token { .. }
        | Effect::CopyTokenOf { .. }
        | Effect::CreateTokenCopyFromPool { .. }
        | Effect::Populate { .. }
        | Effect::Amass { .. }
        | Effect::Animate { .. } => {
            f[3] = 1.0;
        }
        Effect::Destroy { .. }
        | Effect::DealDamage { .. }
        | Effect::DamageEachPlayer { .. }
        | Effect::Sacrifice { .. }
        | Effect::Bounce { .. }
        | Effect::Fight { .. }
        | Effect::GainControl { .. }
        | Effect::GainControlAll { .. }
        | Effect::LoseLife { .. } => {
            f[11] = 1.0;
        }
        Effect::DestroyAll { .. } | Effect::DamageAll { .. } | Effect::BounceAll { .. } => {
            f[11] = 1.0;
            f[35] = 1.0;
        }
        Effect::ChangeZone { destination, .. } => {
            if matches!(destination, Zone::Exile | Zone::Graveyard) {
                f[11] = 1.0;
            }
        }
        Effect::ChangeZoneAll { destination, .. } => {
            if matches!(destination, Zone::Exile | Zone::Graveyard) {
                f[11] = 1.0;
            }
            f[35] = 1.0;
        }
        Effect::Counter { .. } | Effect::CounterAll { .. } => {
            f[36] = 1.0;
        }
        Effect::Mana { .. } | Effect::SearchLibrary { .. } => {
            f[30] = 1.0;
        }
        _ => {}
    }
    if let Some(sub) = ab.sub_ability.as_deref() {
        fill_ability_effect_action_signals(sub, f, depth + 1);
    }
    if let Some(els) = ab.else_ability.as_deref() {
        fill_ability_effect_action_signals(els, f, depth + 1);
    }
}

fn fill_room_door_features(
    obj: &GameObject,
    door: RoomDoor,
    f: &mut [f32; ACTION_DIM],
) -> u32 {
    let live_door = live_face_door(obj);
    let other_face = obj
        .double_faced_token_alternative
        .as_ref()
        .or(obj.back_face.as_ref());

    let door_mv = if door == live_door {
        let base_mv = obj.base_mana_cost.mana_value();
        if base_mv > 0 {
            base_mv
        } else {
            obj.mana_cost.mana_value()
        }
    } else {
        other_face.map(|bf| bf.mana_cost.mana_value()).unwrap_or(0)
    };
    f[5] = (door_mv.min(10) as f32) / 5.0;

    if door == live_door {
        for ab in obj.abilities.iter() {
            fill_ability_effect_action_signals(ab, f, 0);
        }
        for tr_entry in obj.trigger_definitions.iter_unchecked() {
            let tr = tr_entry.definition();
            if tr.room_door.is_none() || tr.room_door == Some(door) {
                if let Some(exec) = tr.execute.as_deref() {
                    fill_ability_effect_action_signals(exec, f, 0);
                }
            }
        }
    } else {
        if let Some(bf) = other_face {
            for ab in &bf.abilities {
                fill_ability_effect_action_signals(ab, f, 0);
            }
            for tr in bf.trigger_definitions.iter_all() {
                if let Some(exec) = tr.execute.as_deref() {
                    fill_ability_effect_action_signals(exec, f, 0);
                }
            }
        }
        for tr_entry in obj.trigger_definitions.iter_unchecked() {
            let tr = tr_entry.definition();
            if tr.room_door == Some(door) {
                if let Some(exec) = tr.execute.as_deref() {
                    fill_ability_effect_action_signals(exec, f, 0);
                }
            }
        }
    }
    door_mv
}

fn ability_cost_mana_value(cost: &AbilityCost) -> u32 {
    match cost {
        AbilityCost::Mana { cost }
        | AbilityCost::Waterbend { cost }
        | AbilityCost::NinjutsuFamily {
            mana_cost: cost, ..
        } => cost.mana_value(),
        AbilityCost::ManaDynamic {
            printed: Some(cost),
            ..
        } => cost.mana_value(),
        AbilityCost::Composite { costs } => costs.iter().map(ability_cost_mana_value).sum(),
        AbilityCost::OneOf { costs } => costs
            .iter()
            .map(ability_cost_mana_value)
            .min()
            .unwrap_or(0),
        AbilityCost::PerCounter { base, .. } => ability_cost_mana_value(base),
        _ => 0,
    }
}

fn ability_cost_loyalty_delta(cost: &AbilityCost) -> Option<i32> {
    match cost {
        AbilityCost::Loyalty { amount } => Some(*amount),
        AbilityCost::Composite { costs } => costs.iter().find_map(ability_cost_loyalty_delta),
        _ => None,
    }
}

fn link_target_ref(
    state: &GameState,
    perspective: PlayerId,
    tr: &TargetRef,
    entity_index: &HashMap<u64, i64>,
    tgt_seat: &mut i64,
    tgt_ent: &mut i64,
    f: &mut [f32; ACTION_DIM],
) {
    match tr {
        TargetRef::Player(pid) => {
            *tgt_seat = rel_seat(state, perspective, *pid);
            let side = if *pid == perspective { -1.0 } else { 1.0 };
            f[11] = side;
            if let Some(pl) = state.players.get(pid.0 as usize) {
                let sl = starting_life(state) as f32;
                f[15] = side * (1.0 - (pl.life.max(0) as f32 / sl).min(1.0));
            }
        }
        TargetRef::Object(oid) => {
            *tgt_ent = entity_index.get(&oid.0).copied().unwrap_or(-1);
            if let Some(obj) = state.objects.get(oid) {
                *tgt_seat = rel_seat(state, perspective, obj.controller);
                let side = if obj.controller == perspective {
                    -1.0
                } else {
                    1.0
                };
                f[11] = side;
                let threat = obj
                    .effective_mana_value()
                    .max(if is_creature(obj) {
                        obj.power.unwrap_or(0).max(0) as u32
                    } else {
                        0
                    })
                    .min(10) as f32
                    / 5.0;
                f[13] = side * threat;
                f[40] = if matches!(obj.zone, Zone::Graveyard | Zone::Exile) {
                    1.0
                } else {
                    0.0
                };
            }
        }
    }
}

fn fill_extra_cost_features(abilities: &[AbilityDefinition], f: &mut [f32; ACTION_DIM]) {
    for ab in abilities {
        if let Some(cost) = ab.cost.as_ref() {
            fill_cost_features(cost, f);
        }
    }
}

fn fill_cost_features(cost: &AbilityCost, f: &mut [f32; ACTION_DIM]) {
    match cost {
        AbilityCost::Sacrifice(_) => {
            f[33] = 1.0;
        }
        AbilityCost::Discard { .. } => {
            // Covers both normal discard costs and Channel/Cycling discard-self costs
            f[54] = 1.0;
        }
        AbilityCost::Exile { zone, .. } => {
            f[53] = 1.0;
            if *zone == Some(Zone::Graveyard) {
                f[54] = 1.0;
            }
        }
        AbilityCost::ExileWithAggregate { zone, .. } => {
            f[53] = 1.0;
            if *zone == Zone::Graveyard {
                f[54] = 1.0;
            }
        }
        AbilityCost::ExileMaterials { .. } => {
            f[53] = 1.0;
        }
        AbilityCost::CollectEvidence { .. } => {
            f[53] = 1.0;
            f[54] = 1.0;
        }
        AbilityCost::PayLife { amount } => {
            let norm = match amount {
                QuantityExpr::Fixed { value } => ((*value).max(1) as f32 / 10.0).min(1.0),
                _ => 0.2,
            };
            f[55] = f[55].max(norm);
        }
        AbilityCost::Composite { costs } | AbilityCost::OneOf { costs } => {
            for c in costs {
                fill_cost_features(c, f);
            }
        }
        AbilityCost::PerCounter { base, .. } => {
            fill_cost_features(base, f);
        }
        _ => {}
    }
}

struct OppHandBeliefStats {
    belief: [f32; BELIEF_DIM],
    hand_sem: [f32; HAND_SEM_DIM],
    hand_sz: u32,
    lands: u32,
    nonlands: u32,
    max_cmc: u32,
    cmc_sum: f32,
    castable_now: u32,
    castable_inst_now: u32,
    color_castable: u32,
    creatures: u32,
    removal: u32,
    wipes: u32,
    counters: u32,
    discards: u32,
    pws: u32,
    draw_tutor: u32,
    burn_cnt: u32,
}

fn compute_single_opp_hand_belief_stats(
    state: &GameState,
    opp_id: PlayerId,
    opp: &Player,
    oracle: Option<&OracleTextTable>,
) -> OppHandBeliefStats {
    let opp_avail = public_available_mana(state, opp_id);
    let opp_open_colors = public_open_mana_by_color(state, opp_id);
    let opp_lands_in_play = state
        .battlefield
        .iter()
        .filter(|id| {
            state
                .objects
                .get(id)
                .is_some_and(|o| o.controller == opp_id && is_land(o))
        })
        .count() as u32;
    let opp_next_turn_mana = opp_lands_in_play + 1;

    let mut bel = [0.0f32; BELIEF_DIM];
    let mut sem_sum = [0.0f32; HAND_SEM_DIM];
    let mut hand_sz = 0u32;
    let mut lands = 0u32;
    let mut nonlands = 0u32;
    let mut min_nl_cmc = u32::MAX;
    let mut max_cmc = 0u32;
    let mut cmc_sum = 0.0f32;
    let mut castable_now = 0u32;
    let mut castable_inst_now = 0u32;
    let mut color_castable = 0u32;
    let mut creatures = 0u32;
    let mut removal = 0u32;
    let mut wipes = 0u32;
    let mut counters = 0u32;
    let mut discards = 0u32;
    let mut pws = 0u32;
    let mut draw_tutor = 0u32;
    let mut burn_cnt = 0u32;

    for hid in &opp.hand {
        let Some(obj) = state.objects.get(hid) else {
            continue;
        };
        hand_sz += 1;
        if is_land(obj) {
            lands += 1;
            continue;
        }
        nonlands += 1;
        let cmc = obj.effective_mana_value();
        cmc_sum += cmc as f32;
        min_nl_cmc = min_nl_cmc.min(cmc);
        max_cmc = max_cmc.max(cmc);

        let pips = count_wubrg_pips(&obj.mana_cost);
        let color_ok = (0..5).all(|ci| opp_open_colors[ci] >= pips[ci]);
        if color_ok {
            color_castable += 1;
        }
        if cmc <= opp_avail && color_ok {
            castable_now += 1;
            if is_instant(obj) || has_flash(obj) {
                castable_inst_now += 1;
            }
        }

        let is_cnt = is_counterspell_obj(obj);
        let is_wp = is_board_wipe_obj(obj);
        let is_rem = is_instant_removal_obj(obj);
        let is_trick = is_combat_trick_or_flash_obj(obj);
        let is_win = is_combo_or_wincon_obj(obj);
        let is_disc = is_hand_disruption_obj(obj);
        let is_burn = is_burn_reach_obj(obj);
        let is_pw = is_planeswalker(obj);

        if is_cnt {
            bel[0] = 1.0;
            counters += 1;
        }
        if is_wp {
            bel[1] = 1.0;
            wipes += 1;
        }
        if is_rem {
            bel[2] = 1.0;
            removal += 1;
        }
        if is_trick {
            bel[3] = 1.0;
        }
        if is_win {
            bel[4] = 1.0;
        }
        if is_disc {
            bel[6] = 1.0;
            discards += 1;
        }
        if is_burn {
            bel[7] = 1.0;
            burn_cnt += 1;
        }
        if (is_instant(obj) || has_flash(obj)) && cmc <= opp_avail {
            bel[8] = 1.0;
        }
        if (is_pw || is_wp) && cmc <= opp_next_turn_mana {
            bel[9] = 1.0;
        }

        if is_creature(obj) {
            creatures += 1;
        }
        if is_pw {
            pws += 1;
        }
        let facts = cast_facts::cast_facts_for_object(obj);
        if facts.profile.has_draw || facts.profile.has_search_library {
            draw_tutor += 1;
        }

        if let Some(table) = oracle {
            let emb = table.lookup(&obj.name);
            for k in 0..HAND_SEM_DIM {
                sem_sum[k] += emb[k];
            }
        }
    }

    // Flood or screw flag (belief[5])
    if hand_sz >= 2 {
        let flood = lands == hand_sz || (lands * 4 >= hand_sz * 3 && opp_lands_in_play >= 5);
        let screw = lands == 0
            && opp_lands_in_play <= 3
            && min_nl_cmc < u32::MAX
            && min_nl_cmc > opp_lands_in_play + 1;
        if flood || screw {
            bel[5] = 1.0;
        }
    }

    l2_normalize_in_place(&mut sem_sum);

    OppHandBeliefStats {
        belief: bel,
        hand_sem: sem_sum,
        hand_sz,
        lands,
        nonlands,
        max_cmc,
        cmc_sum,
        castable_now,
        castable_inst_now,
        color_castable,
        creatures,
        removal,
        wipes,
        counters,
        discards,
        pws,
        draw_tutor,
        burn_cnt,
    }
}

/// Compute each alive opponent slot's 10d tactical hand belief vector and L2-normalized 32d hand
/// semantic centroid using the exact same feature definition as [`encode_privileged_labels`].
///
/// Returns `(opp_belief, opp_hand_sem, slot_has_cards)`.
///
/// HARD RULE (ZERO HIDDEN-INFO LEAKAGE):
/// - During MCTS belief-weighted determinization, callers MUST ONLY pass a **public-only
///   determinized** candidate world returned by `determinize_opponents(root_state, perspective, rng)`
///   — NEVER the authoritative `root_state`!
pub fn compute_opponent_hand_belief_features(
    determinized_state: &GameState,
    perspective: PlayerId,
    oracle: Option<&OracleTextTable>,
) -> (
    [[f32; BELIEF_DIM]; OPP_SLOTS],
    [[f32; HAND_SEM_DIM]; OPP_SLOTS],
    [bool; OPP_SLOTS],
) {
    let mut opp_belief = [[0.0f32; BELIEF_DIM]; OPP_SLOTS];
    let mut opp_hand_sem = [[0.0f32; HAND_SEM_DIM]; OPP_SLOTS];
    let mut slot_has_cards = [false; OPP_SLOTS];

    let ordered_opps = ordered_opponents(determinized_state, perspective);
    for (slot, opp_opt) in ordered_opps.iter().enumerate() {
        let Some(opp_id) = *opp_opt else { continue };
        let Some(opp) = determinized_state.players.get(opp_id.0 as usize) else {
            continue;
        };
        if !player_alive(opp) {
            continue;
        }
        let stats = compute_single_opp_hand_belief_stats(determinized_state, opp_id, opp, oracle);
        opp_belief[slot] = stats.belief;
        opp_hand_sem[slot] = stats.hand_sem;
        slot_has_cards[slot] = stats.hand_sz > 0;
    }

    (opp_belief, opp_hand_sem, slot_has_cards)
}

/// TRAINING-ONLY privileged opponent labels (reads opponents' hidden hand + deck profile + top-3
/// library strictly for offline Belief / Suphx Oracle Critic supervision).
///
/// NEVER called during inference or MCTS!
pub fn encode_privileged_labels(
    state: &GameState,
    perspective: PlayerId,
    seat_deck_profiles: &[[f32; DECK_DIM]],
    oracle: Option<&OracleTextTable>,
) -> PrivilegedLabels {
    let mut labels = PrivilegedLabels::default();
    let Some(own) = state.players.get(perspective.0 as usize) else {
        return labels;
    };

    let self_top3 = top3_library_stats(state, own);
    let ordered_opps = ordered_opponents(state, perspective);

    for (slot, opp_opt) in ordered_opps.iter().enumerate() {
        let Some(opp_id) = *opp_opt else { continue };
        let Some(opp) = state.players.get(opp_id.0 as usize) else {
            continue;
        };
        if !player_alive(opp) {
            continue;
        }

        // 1. Opponent deck profile target (56d)
        if let Some(prof) = seat_deck_profiles.get(opp_id.0 as usize) {
            let mut target = *prof;
            let init_sz = opp.starting_deck_size.max(60) as f32;
            target[0] = ((opp.library.len() as f32) / init_sz).clamp(0.0, 1.0);
            labels.opp_deck_target[slot] = target;
        }

        // 2. Opponent 10-dim tactical hand belief + 32-dim hand semantic centroid + 52-dim Oracle priv
        let stats = compute_single_opp_hand_belief_stats(state, opp_id, opp, oracle);
        labels.opp_belief[slot] = stats.belief;
        labels.opp_hand_sem_target[slot] = stats.hand_sem;

        // 52-dim Oracle privileged vector: 0..15 stats + 16..47 hand_sem + 48..51 top3
        let priv_row = &mut labels.opp_oracle_priv[slot];
        let est_burn_dmg = stats.burn_cnt * 3;
        priv_row[0] = (stats.hand_sz.min(7) as f32) / 7.0;
        priv_row[1] = if stats.hand_sz > 0 {
            (stats.lands as f32) / (stats.hand_sz as f32)
        } else {
            0.0
        };
        priv_row[2] = if stats.nonlands > 0 {
            ((stats.cmc_sum / (stats.nonlands as f32)) / 6.0).min(1.0)
        } else {
            0.0
        };
        priv_row[3] = (stats.castable_now.min(4) as f32) / 4.0;
        priv_row[4] = (stats.castable_inst_now.min(3) as f32) / 3.0;
        priv_row[5] = (stats.creatures.min(4) as f32) / 4.0;
        priv_row[6] = (stats.removal.min(3) as f32) / 3.0;
        priv_row[7] = (stats.wipes.min(2) as f32) / 2.0;
        priv_row[8] = (stats.counters.min(3) as f32) / 3.0;
        priv_row[9] = (stats.discards.min(2) as f32) / 2.0;
        priv_row[10] = (est_burn_dmg.min(10) as f32) / 10.0;
        priv_row[11] = (stats.pws.min(2) as f32) / 2.0;
        priv_row[12] = (stats.draw_tutor.min(3) as f32) / 3.0;
        priv_row[13] = (stats.max_cmc.min(7) as f32) / 7.0;
        priv_row[14] = if stats.nonlands > 0 {
            (stats.color_castable as f32) / (stats.nonlands as f32)
        } else {
            0.0
        };
        priv_row[15] = if (est_burn_dmg as i32) >= own.life.max(1) {
            1.0
        } else {
            0.0
        };
        priv_row[16..48].copy_from_slice(&stats.hand_sem);

        let opp_top3 = top3_library_stats(state, opp);
        priv_row[48] = opp_top3[0];
        priv_row[49] = opp_top3[1];
        priv_row[50] = self_top3[0];
        priv_row[51] = self_top3[1];

        // 3. V13 TRAIN-ONLY token-level privileged opponent hidden hand encoding:
        // up to OPP_HAND_MAX_TOKENS (7) cards, each [32d Dense32 BGE oracle emb, cmc/10, is_inst_or_flash, is_land, (power+toughness)/20].
        let mut slot_tokens: Vec<[f32; OPP_HAND_TOKEN_DIM]> =
            Vec::with_capacity(opp.hand.len().min(OPP_HAND_MAX_TOKENS));
        for hid in &opp.hand {
            if slot_tokens.len() >= OPP_HAND_MAX_TOKENS {
                break;
            }
            let Some(obj) = state.objects.get(hid) else {
                continue;
            };
            let mut tok = [0.0f32; OPP_HAND_TOKEN_DIM];
            if let Some(table) = oracle {
                let emb = table.lookup(&obj.name);
                tok[0..HAND_SEM_DIM].copy_from_slice(&emb[..HAND_SEM_DIM]);
            }
            tok[32] = ((obj.effective_mana_value() as f32) / 10.0).clamp(0.0, 2.0);
            tok[33] = if is_instant(obj) || has_flash(obj) {
                1.0
            } else {
                0.0
            };
            tok[34] = if is_land(obj) { 1.0 } else { 0.0 };
            let p = obj.power.unwrap_or(0).max(0) as f32;
            let t = obj.toughness.unwrap_or(0).max(0) as f32;
            tok[35] = ((p + t) / 20.0).clamp(0.0, 2.0);
            slot_tokens.push(tok);
        }
        if slot < labels.opp_hand_tokens.len() {
            labels.opp_hand_tokens[slot] = slot_tokens;
        }
    }

    let _ = (BELIEF_DIM, DECK_BELIEF_DIM, ORACLE_PRIV_DIM);
    labels
}

fn top3_library_stats(state: &GameState, pl: &Player) -> [f32; 2] {
    if pl.library.is_empty() {
        return [0.0, 0.0];
    }
    let n = pl.library.len().min(3);
    let mut lands = 0u32;
    let mut cmc_sum = 0.0f32;
    for id in pl.library.iter().take(n) {
        if let Some(obj) = state.objects.get(id) {
            if is_land(obj) {
                lands += 1;
            } else {
                cmc_sum += obj.effective_mana_value() as f32;
            }
        }
    }
    let land_ratio = (lands as f32) / (n as f32);
    let nl = (n as u32).saturating_sub(lands).max(1) as f32;
    let avg_cmc = ((cmc_sum / nl) / 6.0).min(1.0);
    [land_ratio, avg_cmc]
}

/// 8-dim Cardsformer player-visible state snapshot:
/// `[own_life/20, opp_life_sum/20, own_power/10, opp_power/10, own_hand/7, own_gy/10, own_untapped_lands/10, stack_size/5]`.
pub fn compute_state_snapshot(state: &GameState, perspective: PlayerId) -> [f32; AUX_DELTA_DIM] {
    let mut snap = [0.0f32; AUX_DELTA_DIM];
    let Some(own) = state.players.get(perspective.0 as usize) else {
        return snap;
    };

    let mut opp_life_sum = 0i32;
    for pl in &state.players {
        if pl.id != perspective && player_alive(pl) {
            opp_life_sum += pl.life.max(0);
        }
    }

    let mut own_power = 0u32;
    let mut opp_power = 0u32;
    let mut own_untapped_lands = 0u32;
    for id in &state.battlefield {
        let Some(obj) = state.objects.get(id) else {
            continue;
        };
        if obj.controller == perspective {
            if is_land(obj) && !obj.tapped {
                own_untapped_lands += 1;
            }
            if is_creature(obj) {
                own_power += obj.power.unwrap_or(0).max(0) as u32;
            }
        } else if obj.face_down || is_creature(obj) {
            let p = if obj.face_down {
                obj.power.unwrap_or(2).max(0) as u32
            } else {
                obj.power.unwrap_or(0).max(0) as u32
            };
            opp_power += p;
        }
    }

    snap[0] = (own.life.max(0) as f32) / 20.0;
    snap[1] = (opp_life_sum as f32) / 20.0;
    snap[2] = (own_power as f32) / 10.0;
    snap[3] = (opp_power as f32) / 10.0;
    snap[4] = (own.hand.len() as f32) / 7.0;
    snap[5] = (own.graveyard.len() as f32) / 10.0;
    snap[6] = (own_untapped_lands as f32) / 10.0;
    snap[7] = (state.stack.len() as f32) / 5.0;
    snap
}

/// 1v1 Mulligan T3 health label: `1.0` if `perspective` has >= 2 lands on battlefield + hand
/// AND at least one castable spell (CMC <= max(3, total_lands)) or permanent on board by turn 3, else `0.0`.
pub fn evaluate_mulligan_t3_health(state: &GameState, perspective: PlayerId) -> f32 {
    let Some(own) = state.players.get(perspective.0 as usize) else {
        return 0.0;
    };

    let mut bf_lands = 0u32;
    let mut bf_nonlands = 0u32;
    for id in &state.battlefield {
        if let Some(obj) = state.objects.get(id) {
            if obj.controller == perspective {
                if is_land(obj) {
                    bf_lands += 1;
                } else {
                    bf_nonlands += 1;
                }
            }
        }
    }

    let mut hand_lands = 0u32;
    let mut min_spell_cmc = u32::MAX;
    for id in &own.hand {
        if let Some(obj) = state.objects.get(id) {
            if is_land(obj) {
                hand_lands += 1;
            } else {
                min_spell_cmc = min_spell_cmc.min(obj.effective_mana_value());
            }
        }
    }

    let total_lands = bf_lands + hand_lands;
    let has_castable_spell =
        bf_nonlands > 0 || (min_spell_cmc <= total_lands.max(3) && min_spell_cmc <= 3);
    if total_lands >= 2 && has_castable_spell {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HISTORY_LEN;
    use engine::ai_support::{ActionMetadata, CandidateAction, TacticalClass};
    use engine::game::game_object::{BackFaceData, GameObject};
    use engine::types::ability::{
        AbilityCost, AbilityDefinition, AbilityKind, AdditionalCost, AdditionalCostOrigin,
        AdditionalCostRepeatability, CardSelectionMode, DigRestOrder, DigRestRemainder,
        DiscardSelfScope, DoorLockOp, Effect, EffectKind, LibraryPosition, QuantityExpr,
        ResolvedAbility, TargetFilter, TriggerDefinition, TriggerEntry,
    };
    use engine::types::actions::GameAction;
    use engine::types::card_type::{CardType, CoreType};
    use engine::types::game_state::{
        CastOfferKind, CastPaymentMode, GameState, PendingCast, WaitingFor,
    };
    use engine::types::identifiers::{CardId, ObjectId};
    use engine::types::keywords::{FlashbackCost, Keyword};
    use engine::types::mana::{ManaCost, ManaType};
    use engine::types::phase::Phase;
    use engine::types::player::PlayerId;
    use engine::types::triggers::TriggerMode;
    use engine::types::zones::Zone;

    fn make_card(
        id: u64,
        owner: PlayerId,
        name: &str,
        zone: Zone,
        core_types: Vec<CoreType>,
        cmc: u32,
    ) -> GameObject {
        let mut obj = GameObject::new(
            ObjectId(id),
            CardId(id),
            owner,
            name.to_string(),
            zone,
        );
        obj.card_types = CardType {
            supertypes: Vec::new(),
            core_types,
            subtypes: Vec::new(),
        };
        obj.mana_cost = if cmc == 0 {
            ManaCost::zero()
        } else {
            ManaCost::generic(cmc)
        };
        obj.base_mana_cost = obj.mana_cost.clone();
        obj
    }

    fn add_object(state: &mut GameState, obj: GameObject) -> ObjectId {
        let id = obj.id;
        let owner = obj.owner;
        let zone = obj.zone;
        state.objects.insert(id, obj);
        match zone {
            Zone::Battlefield => state.battlefield.push_back(id),
            Zone::Hand => state.players[owner.0 as usize].hand.push_back(id),
            Zone::Library => state.players[owner.0 as usize].library.push_back(id),
            Zone::Graveyard => state.players[owner.0 as usize].graveyard.push_back(id),
            Zone::Exile => state.exile.push_back(id),
            Zone::Command => state.command_zone.push_back(id),
            _ => {}
        }
        id
    }

    fn cand(actor: PlayerId, action: GameAction) -> CandidateAction {
        CandidateAction {
            action,
            metadata: ActionMetadata::for_actor(Some(actor), TacticalClass::Selection),
        }
    }

    #[test]
    fn test_v10_1_scry_surveil_dig_visible_prompt_cards_and_zero_leakage() {
        let mut state = GameState::new_two_player(42);
        let p0 = PlayerId(0);
        let p1 = PlayerId(1);
        let deck_prof = [0.0f32; DECK_DIM];

        // P0 library: top 2 cards revealed by prompt, 2 deeper unrevealed cards
        let scry_a = add_object(
            &mut state,
            make_card(10, p0, "Top Spell", Zone::Library, vec![CoreType::Instant], 2),
        );
        let scry_b = add_object(
            &mut state,
            make_card(11, p0, "Top Land", Zone::Library, vec![CoreType::Land], 0),
        );
        let hidden_lib_1 = add_object(
            &mut state,
            make_card(12, p0, "Hidden Lib 1", Zone::Library, vec![CoreType::Creature], 6),
        );
        let hidden_lib_2 = add_object(
            &mut state,
            make_card(13, p0, "Hidden Lib 2", Zone::Library, vec![CoreType::Sorcery], 1),
        );
        // P1 hidden hand card (unrevealed)
        let opp_hidden = add_object(
            &mut state,
            make_card(20, p1, "Opp Secret", Zone::Hand, vec![CoreType::Instant], 2),
        );
        // P1 library cards
        let _opp_lib = add_object(
            &mut state,
            make_card(21, p1, "Opp Lib", Zone::Library, vec![CoreType::Creature], 4),
        );

        // 1) ScryChoice for P0
        state.waiting_for = WaitingFor::ScryChoice {
            player: p0,
            cards: vec![scry_a, scry_b],
        };
        let enc_p0 = encode_state(&state, p0, &deck_prof, None);
        assert!(enc_p0.entity_object_ids.contains(&scry_a.0));
        assert!(enc_p0.entity_object_ids.contains(&scry_b.0));
        assert!(!enc_p0.entity_object_ids.contains(&hidden_lib_1.0));
        assert!(!enc_p0.entity_object_ids.contains(&hidden_lib_2.0));
        assert!(!enc_p0.entity_object_ids.contains(&opp_hidden.0));

        let idx_a = enc_p0
            .entity_object_ids
            .iter()
            .position(|&id| id == scry_a.0)
            .unwrap();
        assert_eq!(enc_p0.entities[idx_a][19], 1.0);
        assert_eq!(enc_p0.entities[idx_a][23], 1.0);
        assert_eq!(enc_p0.entities[idx_a][39], 1.0); // Instant
        assert_eq!(enc_p0.global[41], 0.5); // filter polarity

        // SelectCards targeting scry_a resolves tgt_ent >= 0
        let acts = encode_actions(
            &state,
            p0,
            &enc_p0,
            &[
                cand(p0, GameAction::SelectCards { cards: vec![scry_a] }),
                cand(p0, GameAction::SelectCards { cards: vec![scry_b] }),
                cand(p0, GameAction::SelectCards { cards: vec![] }),
            ],
        );
        assert_eq!(acts.target_entities[0], idx_a as i64);
        assert!(acts.target_entities[1] >= 0);
        assert_ne!(acts.target_entities[0], acts.target_entities[1]);
        assert_eq!(acts.actions[0][12], 0.5);
        assert_eq!(acts.actions[2][51], 1.0);
        assert_eq!(acts.actions[2][56], 0.0);

        // ZERO-LEAKAGE CHECK A: P1 must NOT see P0's ScryChoice library cards
        assert!(visible_prompt_card_ids(&state, p1).is_empty());
        let enc_p1 = encode_state(&state, p1, &deck_prof, None);
        assert!(!enc_p1.entity_object_ids.contains(&scry_a.0));
        assert!(!enc_p1.entity_object_ids.contains(&scry_b.0));

        // ZERO-LEAKAGE CHECK B: Mutating unrevealed library order AND opponent's hidden hand
        // must produce a BIT-IDENTICAL encoded state for P0!
        let mut mutated = state.clone();
        let lib_a = mutated.players[0].library[2];
        let lib_b = mutated.players[0].library[3];
        mutated.players[0].library.set(2, lib_b);
        mutated.players[0].library.set(3, lib_a);
        if let Some(o) = mutated.objects.get_mut(&opp_hidden) {
            o.name = "Completely Different Mythic".to_string();
            o.mana_cost = ManaCost::generic(9);
            o.card_types.core_types = vec![CoreType::Creature];
            o.power = Some(12);
            o.toughness = Some(12);
            o.keywords.push(Keyword::Flying);
        }
        let enc_p0_mut = encode_state(&mutated, p0, &deck_prof, None);
        assert_eq!(enc_p0.global, enc_p0_mut.global);
        assert_eq!(enc_p0.opponents, enc_p0_mut.opponents);
        assert_eq!(enc_p0.self_deck, enc_p0_mut.self_deck);
        assert_eq!(enc_p0.entities, enc_p0_mut.entities);
        assert_eq!(enc_p0.entity_mask, enc_p0_mut.entity_mask);
        assert_eq!(enc_p0.entity_object_ids, enc_p0_mut.entity_object_ids);

        // 2) SurveilChoice & DigChoice also reveal their cards to acting player ONLY
        state.waiting_for = WaitingFor::SurveilChoice {
            player: p0,
            cards: vec![scry_a],
        };
        let enc_surv = encode_state(&state, p0, &deck_prof, None);
        assert!(enc_surv.entity_object_ids.contains(&scry_a.0));
        assert_eq!(enc_surv.global[41], 0.5);
        assert!(visible_prompt_card_ids(&state, p1).is_empty());

        state.waiting_for = WaitingFor::DigChoice {
            player: p0,
            library_owner: p0,
            cards: vec![scry_a, scry_b],
            keep_count: 1,
            public_keep_count: Some(1),
            up_to: false,
            selectable_cards: vec![scry_a, scry_b],
            kept_destination: Some(Zone::Hand),
            rest_destination: Some(Zone::Library),
            rest_remainder: DigRestRemainder::Route,
            rest_split_top_count: None,
            rest_order: DigRestOrder::default(),
            source_id: None,
            enter_tapped: false,
            enters_attacking: false,
            enter_with_counters: Vec::new(),
            second_keep: None,
            prior_kept: Vec::new(),
            constraint: None,
        };
        let enc_dig = encode_state(&state, p0, &deck_prof, None);
        assert!(enc_dig.entity_object_ids.contains(&scry_a.0));
        assert!(enc_dig.entity_object_ids.contains(&scry_b.0));
        assert_eq!(enc_dig.global[41], 1.0); // acquire polarity
        assert!(visible_prompt_card_ids(&state, p1).is_empty());
    }

    #[test]
    fn test_v10_1_phase_granularity_and_objective_gy_globals() {
        let mut state = GameState::new_two_player(7);
        let p0 = PlayerId(0);
        let deck_prof = [0.0f32; DECK_DIM];

        state.phase = Phase::PreCombatMain;
        let g_main = encode_state(&state, p0, &deck_prof, None).global;
        state.phase = Phase::Upkeep;
        let g_upkeep = encode_state(&state, p0, &deck_prof, None).global;
        state.phase = Phase::End;
        let g_end = encode_state(&state, p0, &deck_prof, None).global;

        assert_eq!(g_main[2], 1.0);
        assert_eq!(g_main[35], 0.0);
        assert_eq!(g_main[40], 0.0);

        assert_eq!(g_upkeep[2], 0.0);
        assert_eq!(g_upkeep[35], 0.0);
        assert_eq!(g_upkeep[40], 1.0);

        assert_eq!(g_end[2], 0.0);
        assert_eq!(g_end[35], 1.0);
        assert_eq!(g_end[40], 0.0);

        assert_ne!(g_main, g_upkeep);
        assert_ne!(g_main, g_end);
        assert_ne!(g_upkeep, g_end);

        // Verify ZERO hardcoded card-name check: vanilla 2-CMC creature literally named
        // "Arclight Phoenix" with NO keywords/abilities/triggers MUST NOT trigger global[43] or global[48]!
        let fake_phoenix = add_object(
            &mut state,
            make_card(100, p0, "Arclight Phoenix", Zone::Graveyard, vec![CoreType::Creature], 2),
        );
        let enc_no_rules = encode_state(&state, p0, &deck_prof, None);
        assert_eq!(enc_no_rules.global[42], 0.0);
        assert_eq!(enc_no_rules.global[43], 0.0);
        assert_eq!(enc_no_rules.global[48], 0.0);
        let fp_idx = enc_no_rules
            .entity_object_ids
            .iter()
            .position(|&id| id == fake_phoenix.0)
            .unwrap();
        assert_eq!(enc_no_rules.entities[fp_idx][36], 0.0);

        // Add a vanilla 6-CMC creature -> global[48] becomes 1.0 (pure CMC >= 5 reanimate target),
        // while global[43] remains 0.0 (not self-castable/returnable).
        add_object(
            &mut state,
            make_card(101, p0, "Big Wurm", Zone::Graveyard, vec![CoreType::Creature], 6),
        );
        let enc_big = encode_state(&state, p0, &deck_prof, None);
        assert_eq!(enc_big.global[43], 0.0);
        assert_eq!(enc_big.global[48], 1.0);

        // Add an Instant with Keyword::Flashback -> updates global[42] (1/4), global[43] (1/4), e[36]=1.0
        let mut fb_spell = make_card(
            102,
            p0,
            "Flashback Bolt",
            Zone::Graveyard,
            vec![CoreType::Instant],
            1,
        );
        fb_spell
            .keywords
            .push(Keyword::Flashback(FlashbackCost::Mana(ManaCost::generic(3))));
        let fb_id = add_object(&mut state, fb_spell);

        // Add a creature with a Graveyard-zone trigger -> increments global[43] to 2/4
        let mut gy_trig_creat = make_card(
            103,
            p0,
            "Recursive Bird",
            Zone::Graveyard,
            vec![CoreType::Creature],
            4,
        );
        let mut trig = TriggerDefinition::new(TriggerMode::Phase);
        trig.trigger_zones = vec![Zone::Graveyard];
        gy_trig_creat
            .trigger_definitions
            .push(TriggerEntry::unmaterialized_legacy(trig));
        let gy_trig_id = add_object(&mut state, gy_trig_creat);

        let enc_gy = encode_state(&state, p0, &deck_prof, None);
        assert!((enc_gy.global[42] - 0.25).abs() < 1e-5); // 1 instant out of 4 GY cards
        assert!((enc_gy.global[43] - 0.5).abs() < 1e-5); // 2 GY-active cards / 4.0
        assert_eq!(enc_gy.global[48], 1.0);
        let fb_idx = enc_gy
            .entity_object_ids
            .iter()
            .position(|&id| id == fb_id.0)
            .unwrap();
        let tr_idx = enc_gy
            .entity_object_ids
            .iter()
            .position(|&id| id == gy_trig_id.0)
            .unwrap();
        assert_eq!(enc_gy.entities[fb_idx][36], 1.0);
        assert_eq!(enc_gy.entities[tr_idx][36], 1.0);
    }

    #[test]
    fn test_v10_1_instant_vs_sorcery_and_objective_remaining_mana() {
        let mut state = GameState::new_two_player(11);
        let p0 = PlayerId(0);
        let deck_prof = [0.0f32; DECK_DIM];
        state.active_player = p0;
        state.phase = Phase::PreCombatMain;

        // 5 untapped lands for P0
        for i in 0..5 {
            add_object(
                &mut state,
                make_card(200 + i, p0, "Island", Zone::Battlefield, vec![CoreType::Land], 0),
            );
        }

        let inst = add_object(
            &mut state,
            make_card(210, p0, "Opt Spell", Zone::Hand, vec![CoreType::Instant], 2),
        );
        let sorc = add_object(
            &mut state,
            make_card(211, p0, "Divination Spell", Zone::Hand, vec![CoreType::Sorcery], 2),
        );
        let mut flash_c = make_card(212, p0, "Flash Wolf", Zone::Hand, vec![CoreType::Creature], 2);
        flash_c.keywords.push(Keyword::Flash);
        let flash_id = add_object(&mut state, flash_c);
        let zero_inst = add_object(
            &mut state,
            make_card(213, p0, "Free Pact", Zone::Hand, vec![CoreType::Instant], 0),
        );

        let enc_state = encode_state(&state, p0, &deck_prof, None);
        let idx_of = |oid: ObjectId| {
            enc_state
                .entity_object_ids
                .iter()
                .position(|&id| id == oid.0)
                .unwrap()
        };
        assert_eq!(enc_state.entities[idx_of(inst)][39], 1.0);
        assert_eq!(enc_state.entities[idx_of(flash_id)][39], 1.0);
        assert_eq!(enc_state.entities[idx_of(sorc)][39], 0.0);

        let acts = encode_actions(
            &state,
            p0,
            &enc_state,
            &[
                cand(
                    p0,
                    GameAction::CastSpell {
                        object_id: inst,
                        card_id: CardId(inst.0),
                        targets: vec![],
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
                cand(
                    p0,
                    GameAction::CastSpell {
                        object_id: sorc,
                        card_id: CardId(sorc.0),
                        targets: vec![],
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
                cand(
                    p0,
                    GameAction::CastSpell {
                        object_id: flash_id,
                        card_id: CardId(flash_id.0),
                        targets: vec![],
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
                cand(
                    p0,
                    GameAction::CastSpell {
                        object_id: zero_inst,
                        card_id: CardId(zero_inst.0),
                        targets: vec![],
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
            ],
        );

        assert_eq!(acts.actions[0][39], 1.0); // Instant
        assert_eq!(acts.actions[1][39], 0.0); // Sorcery
        assert_eq!(acts.actions[2][39], 1.0); // Flash creature
        // Pure objective remaining-mana ratio: (5 - 2) / 5 = 0.6 for both Instant and Sorcery; 1.0 for 0-CMC
        assert!((acts.actions[0][57] - 0.6).abs() < 1e-5);
        assert!((acts.actions[1][57] - 0.6).abs() < 1e-5);
        assert!((acts.actions[2][57] - 0.6).abs() < 1e-5);
        assert_eq!(acts.actions[3][57], 1.0);
    }

    #[test]
    fn test_v10_1_adventure_room_optional_and_option_disambiguation() {
        let mut state = GameState::new_two_player(99);
        let p0 = PlayerId(0);
        let deck_prof = [0.0f32; DECK_DIM];

        // 1) ChooseAdventureFace
        let mut adv = make_card(300, p0, "Bonecrusher", Zone::Hand, vec![CoreType::Creature], 3);
        adv.back_face = Some(BackFaceData {
            name: "Stomp".to_string(),
            mana_cost: ManaCost::generic(2),
            card_types: CardType {
                supertypes: Vec::new(),
                core_types: vec![CoreType::Instant],
                subtypes: Vec::new(),
            },
            ..Default::default()
        });
        let adv_id = add_object(&mut state, adv);
        state.waiting_for = WaitingFor::CastOffer {
            player: p0,
            kind: CastOfferKind::Adventure {
                object_id: adv_id,
                card_id: CardId(adv_id.0),
                payment_mode: CastPaymentMode::Auto,
            },
        };
        let enc_adv = encode_state(&state, p0, &deck_prof, None);
        let acts_adv = encode_actions(
            &state,
            p0,
            &enc_adv,
            &[
                cand(p0, GameAction::ChooseAdventureFace { creature: true }),
                cand(p0, GameAction::ChooseAdventureFace { creature: false }),
            ],
        );
        assert!(acts_adv.target_entities[0] >= 0);
        assert_eq!(acts_adv.target_entities[0], acts_adv.target_entities[1]);
        assert_ne!(acts_adv.actions[0], acts_adv.actions[1]);
        assert_eq!(acts_adv.actions[0][3], 1.0); // creature
        assert_eq!(acts_adv.actions[0][44], 0.0);
        assert_eq!(acts_adv.actions[1][29], 1.0); // instant/sorcery adventure
        assert_eq!(acts_adv.actions[1][39], 1.0); // instant speed
        assert_eq!(acts_adv.actions[1][44], 1.0);
        assert_ne!(acts_adv.actions[0][5], acts_adv.actions[1][5]); // 3/5 vs 2/5

        // 2) ChooseRoomDoor & UnlockRoomDoor
        let mut room = make_card(
            310,
            p0,
            "Mirror Room",
            Zone::Battlefield,
            vec![CoreType::Enchantment],
            3,
        );
        room.card_types.subtypes.push("Room".to_string());
        room.abilities = vec![AbilityDefinition::new(
            AbilityKind::Spell,
            Effect::Draw {
                count: QuantityExpr::Fixed { value: 2 },
                target: TargetFilter::Controller,
            },
        )]
        .into();
        room.back_face = Some(BackFaceData {
            name: "Fractured Realm".to_string(),
            mana_cost: ManaCost::generic(7),
            abilities: vec![AbilityDefinition::new(
                AbilityKind::Spell,
                Effect::Destroy {
                    target: TargetFilter::Any,
                    cant_regenerate: false,
                },
            )],
            ..Default::default()
        });
        let room_id = add_object(&mut state, room);
        state.waiting_for = WaitingFor::ChooseRoomDoor {
            player: p0,
            object_id: room_id,
            options: vec![
                (DoorLockOp::Unlock, RoomDoor::Left),
                (DoorLockOp::Unlock, RoomDoor::Right),
            ],
        };
        let enc_room = encode_state(&state, p0, &deck_prof, None);
        let acts_room = encode_actions(
            &state,
            p0,
            &enc_room,
            &[
                cand(
                    p0,
                    GameAction::ChooseRoomDoor {
                        object_id: room_id,
                        op: DoorLockOp::Unlock,
                        door: RoomDoor::Left,
                    },
                ),
                cand(
                    p0,
                    GameAction::ChooseRoomDoor {
                        object_id: room_id,
                        op: DoorLockOp::Unlock,
                        door: RoomDoor::Right,
                    },
                ),
            ],
        );
        assert!(acts_room.target_entities[0] >= 0);
        assert_ne!(acts_room.actions[0], acts_room.actions[1]);
        assert_ne!(acts_room.actions[0][52], acts_room.actions[1][52]);
        assert_ne!(acts_room.actions[0][5], acts_room.actions[1][5]);
        assert_eq!(acts_room.actions[0][8], 1.0); // Left door draws
        assert_eq!(acts_room.actions[1][11], 1.0); // Right door destroys

        // 3) DecideOptionalCost
        let pending = PendingCast::new(
            adv_id,
            CardId(adv_id.0),
            ResolvedAbility::new(
                Effect::Draw {
                    count: QuantityExpr::Fixed { value: 1 },
                    target: TargetFilter::Controller,
                },
                Vec::new(),
                adv_id,
                p0,
            ),
            ManaCost::generic(2),
        );
        state.waiting_for = WaitingFor::OptionalCostChoice {
            player: p0,
            cost: AdditionalCost::Optional {
                cost: AbilityCost::Mana {
                    cost: ManaCost::generic(3),
                },
                printed_additional_cost_ordinal: None,
                repeatability: AdditionalCostRepeatability::Once,
            },
            times_kicked: 0,
            origin: AdditionalCostOrigin::Kicker,
            gift_kind: None,
            pending_cast: Box::new(pending),
        };
        let enc_opt = encode_state(&state, p0, &deck_prof, None);
        let acts_opt = encode_actions(
            &state,
            p0,
            &enc_opt,
            &[
                cand(p0, GameAction::DecideOptionalCost { index: 0 }),
                cand(p0, GameAction::DecideOptionalCost { index: 1 }),
            ],
        );
        assert_ne!(acts_opt.actions[0], acts_opt.actions[1]);
        assert_eq!(acts_opt.actions[0][51], 1.0);
        assert_eq!(acts_opt.actions[0][44], 1.0);
        assert!((acts_opt.actions[0][5] - 0.6).abs() < 1e-5);
        assert_eq!(acts_opt.actions[1][1], 1.0);
        assert_eq!(acts_opt.actions[1][44], 0.0);

        // 4) ChooseOption (colors and arbitrary names)
        let acts_color = encode_actions(
            &state,
            p0,
            &enc_opt,
            &[
                cand(p0, GameAction::ChooseOption { choice: "Blue".to_string() }),
                cand(p0, GameAction::ChooseOption { choice: "Red".to_string() }),
                cand(p0, GameAction::ChooseOption { choice: "Goblin".to_string() }),
                cand(p0, GameAction::ChooseOption { choice: "Elf".to_string() }),
            ],
        );
        assert_eq!(acts_color.actions[0][26], 1.0); // Blue bit
        assert_eq!(acts_color.actions[1][28], 1.0); // Red bit
        for i in 0..4 {
            assert!(acts_color.actions[i][52] > 0.0);
            for j in (i + 1)..4 {
                assert_ne!(acts_color.actions[i], acts_color.actions[j]);
            }
        }
    }

    #[test]
    fn test_v10_1_activate_ability_select_cards_polarity_and_special_actions() {
        let mut state = GameState::new_two_player(123);
        let p0 = PlayerId(0);
        let deck_prof = [0.0f32; DECK_DIM];

        // Planeswalker with ability 0 (+1 draw) and ability 1 (-3 destroy) + instant Channel ability 2
        let mut pw = make_card(
            400,
            p0,
            "Test Walker",
            Zone::Battlefield,
            vec![CoreType::Planeswalker],
            4,
        );
        pw.loyalty = Some(4);
        let mut ab0 = AbilityDefinition::new(
            AbilityKind::Activated,
            Effect::Draw {
                count: QuantityExpr::Fixed { value: 1 },
                target: TargetFilter::Controller,
            },
        );
        ab0.cost = Some(AbilityCost::Loyalty { amount: 1 });
        let mut ab1 = AbilityDefinition::new(
            AbilityKind::Activated,
            Effect::Destroy {
                target: TargetFilter::Any,
                cant_regenerate: false,
            },
        );
        ab1.cost = Some(AbilityCost::Loyalty { amount: -3 });
        let mut ab2 = AbilityDefinition::new(
            AbilityKind::Activated,
            Effect::Destroy {
                target: TargetFilter::Any,
                cant_regenerate: false,
            },
        );
        ab2.cost = Some(AbilityCost::Composite {
            costs: vec![
                AbilityCost::Mana {
                    cost: ManaCost::generic(2),
                },
                AbilityCost::Discard {
                    count: QuantityExpr::Fixed { value: 1 },
                    filter: None,
                    selection: CardSelectionMode::Chosen,
                    self_scope: DiscardSelfScope::SourceCard,
                },
            ],
        });
        pw.abilities = vec![ab0, ab1, ab2].into();
        let pw_id = add_object(&mut state, pw);

        let h1 = add_object(
            &mut state,
            make_card(401, p0, "Hand Creature", Zone::Hand, vec![CoreType::Creature], 3),
        );
        let h2 = add_object(
            &mut state,
            make_card(402, p0, "Hand Instant", Zone::Hand, vec![CoreType::Instant], 1),
        );
        let mut veh = make_card(403, p0, "Test Vehicle", Zone::Battlefield, vec![CoreType::Artifact], 2);
        veh.card_types.subtypes.push("Vehicle".to_string());
        let veh_id = add_object(&mut state, veh);
        let mut pilot = make_card(404, p0, "Pilot", Zone::Battlefield, vec![CoreType::Creature], 1);
        pilot.power = Some(3);
        pilot.toughness = Some(1);
        pilot.summoning_sick = false;
        let pilot_id = add_object(&mut state, pilot);

        // 1) ActivateAbility 0 vs 1 vs 2
        let enc_pw = encode_state(&state, p0, &deck_prof, None);
        let acts_ab = encode_actions(
            &state,
            p0,
            &enc_pw,
            &[
                cand(
                    p0,
                    GameAction::ActivateAbility {
                        source_id: pw_id,
                        ability_index: 0,
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
                cand(
                    p0,
                    GameAction::ActivateAbility {
                        source_id: pw_id,
                        ability_index: 1,
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
                cand(
                    p0,
                    GameAction::ActivateAbility {
                        source_id: pw_id,
                        ability_index: 2,
                        payment_mode: CastPaymentMode::Auto,
                    },
                ),
            ],
        );
        assert_ne!(acts_ab.actions[0], acts_ab.actions[1]);
        assert_ne!(acts_ab.actions[1], acts_ab.actions[2]);
        assert!(acts_ab.actions[0][41] > 0.0); // +1 loyalty
        assert!(acts_ab.actions[1][41] < 0.0); // -3 loyalty
        assert_eq!(acts_ab.actions[0][8], 1.0); // draw
        assert_eq!(acts_ab.actions[1][11], 1.0); // destroy
        assert_eq!(acts_ab.actions[0][39], 0.0); // loyalty = sorcery speed
        assert_eq!(acts_ab.actions[2][39], 1.0); // instant-speed channel
        assert_eq!(acts_ab.actions[2][54], 1.0); // discard-self cost
        assert_ne!(acts_ab.actions[0][52], acts_ab.actions[1][52]);

        // 2) SelectCards: single vs multi & DiscardChoice (-1.0) vs DigChoice (+1.0) polarity
        state.waiting_for = WaitingFor::DiscardChoice {
            player: p0,
            count: 1,
            cards: vec![h1, h2],
            source_id: pw_id,
            effect_kind: EffectKind::Discard,
            up_to: false,
            unless_filter: None,
            discard_frame: None,
            occurrence_owner: None,
        };
        let enc_disc = encode_state(&state, p0, &deck_prof, None);
        assert_eq!(enc_disc.global[41], -1.0);
        let acts_disc = encode_actions(
            &state,
            p0,
            &enc_disc,
            &[
                cand(p0, GameAction::SelectCards { cards: vec![h1] }),
                cand(p0, GameAction::SelectCards { cards: vec![h1, h2] }),
            ],
        );
        assert_eq!(acts_disc.actions[0][12], -1.0);
        assert_eq!(acts_disc.actions[1][12], -1.0);
        assert_eq!(acts_disc.actions[0][47], 0.0);
        assert_eq!(acts_disc.actions[1][47], 1.0);
        assert!(acts_disc.actions[1][56] > acts_disc.actions[0][56]);
        assert_ne!(acts_disc.actions[0], acts_disc.actions[1]);

        // 3) ChooseTopOrBottom, CrewVehicle, TapForConvoke
        state.waiting_for = WaitingFor::TopOrBottomChoice {
            player: p0,
            object_id: h2,
            top_position: LibraryPosition::Top,
        };
        let enc_tb = encode_state(&state, p0, &deck_prof, None);
        let acts_tb = encode_actions(
            &state,
            p0,
            &enc_tb,
            &[
                cand(p0, GameAction::ChooseTopOrBottom { top: true }),
                cand(p0, GameAction::ChooseTopOrBottom { top: false }),
            ],
        );
        assert!(acts_tb.target_entities[0] >= 0);
        assert_eq!(acts_tb.actions[0][51], 1.0);
        assert_eq!(acts_tb.actions[1][1], 1.0);
        assert_ne!(acts_tb.actions[0][52], acts_tb.actions[1][52]);

        let acts_special = encode_actions(
            &state,
            p0,
            &enc_tb,
            &[
                cand(
                    p0,
                    GameAction::CrewVehicle {
                        vehicle_id: veh_id,
                        creature_ids: vec![pilot_id],
                    },
                ),
                cand(
                    p0,
                    GameAction::TapForConvoke {
                        object_id: pilot_id,
                        mana_type: ManaType::White,
                    },
                ),
            ],
        );
        assert!(acts_special.target_entities[0] >= 0);
        assert_eq!(acts_special.actions[0][32], 1.0);
        assert_eq!(acts_special.actions[0][42], 1.0);
        assert!((acts_special.actions[0][18] - 3.0 / 15.0).abs() < 1e-5);
        assert_eq!(acts_special.actions[0][24], 1.0); // non-summoning-sick fraction
        assert_eq!(acts_special.actions[1][30], 1.0);
        assert_eq!(acts_special.actions[1][44], 1.0);
        assert_eq!(acts_special.actions[1][25], 1.0); // White bit
    }

    #[test]
    fn test_v10_2_multi_attacker_and_multi_blocker_action_features() {
        let mut state = GameState::new_two_player(777);
        let p0 = PlayerId(0);
        let p1 = PlayerId(1);
        let deck_prof = [0.0f32; DECK_DIM];

        let mut c1 = make_card(501, p0, "Bear", Zone::Battlefield, vec![CoreType::Creature], 2);
        c1.power = Some(2);
        c1.toughness = Some(2);
        c1.summoning_sick = false;
        let a1 = add_object(&mut state, c1);

        let mut c2 = make_card(502, p0, "Flyer", Zone::Battlefield, vec![CoreType::Creature], 3);
        c2.power = Some(3);
        c2.toughness = Some(2);
        c2.keywords.push(Keyword::Flying);
        c2.summoning_sick = false;
        let a2 = add_object(&mut state, c2);

        let mut c3 = make_card(503, p0, "Giant", Zone::Battlefield, vec![CoreType::Creature], 4);
        c3.power = Some(4);
        c3.toughness = Some(4);
        c3.summoning_sick = false;
        let a3 = add_object(&mut state, c3);

        let mut b1_obj = make_card(511, p1, "Guard A", Zone::Battlefield, vec![CoreType::Creature], 2);
        b1_obj.power = Some(2);
        b1_obj.toughness = Some(2);
        let b1 = add_object(&mut state, b1_obj);

        let mut b2_obj = make_card(512, p1, "Guard B", Zone::Battlefield, vec![CoreType::Creature], 2);
        b2_obj.power = Some(2);
        b2_obj.toughness = Some(3);
        let b2 = add_object(&mut state, b2_obj);

        let opp = AttackTarget::Player(p1);
        state.active_player = p0;
        state.phase = Phase::DeclareAttackers;
        state.waiting_for = WaitingFor::DeclareAttackers {
            player: p0,
            valid_attacker_ids: vec![a1, a2, a3],
            valid_attack_targets: vec![opp],
            valid_attack_targets_by_attacker: None,
            attacker_constraints: Default::default(),
        };

        let enc_atk = encode_state(&state, p0, &deck_prof, None);
        let acts_atk = encode_actions(
            &state,
            p0,
            &enc_atk,
            &[
                cand(p0, GameAction::DeclareAttackers { attacks: vec![], bands: vec![] }),
                cand(p0, GameAction::DeclareAttackers { attacks: vec![(a2, opp)], bands: vec![] }),
                cand(p0, GameAction::DeclareAttackers { attacks: vec![(a1, opp), (a2, opp)], bands: vec![] }),
                cand(p0, GameAction::DeclareAttackers { attacks: vec![(a1, opp), (a2, opp), (a3, opp)], bands: vec![] }),
            ],
        );
        // Empty vs single vs partial 2-of-3 vs full 3-of-3 must all be distinct and informative.
        assert_eq!(acts_atk.actions[0][17], 1.0);
        assert_eq!(acts_atk.actions[1][47], 0.0); // single
        assert_eq!(acts_atk.actions[2][47], 1.0); // multi
        assert!(acts_atk.actions[2][56] > acts_atk.actions[1][56]); // count 2 > 1
        assert!(acts_atk.actions[3][56] > acts_atk.actions[2][56]); // count 3 > 2
        assert!(acts_atk.actions[3][3] > acts_atk.actions[2][3]); // fraction 3/3 > 2/3
        assert!(acts_atk.actions[2][57] > acts_atk.actions[3][57]); // leaves more untapped defenders
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert_ne!(acts_atk.actions[i], acts_atk.actions[j]);
            }
        }

        // Now test DeclareBlockers: empty vs single vs simultaneous 2-attacker block vs 2-on-1 gang-block
        state.phase = Phase::DeclareBlockers;
        state.waiting_for = WaitingFor::DeclareBlockers {
            player: p1,
            valid_blocker_ids: vec![b1, b2],
            valid_block_targets: HashMap::from([
                (b1, vec![a1, a3]),
                (b2, vec![a1, a3]),
            ]),
            block_requirements: Default::default(),
            blocker_constraints: Default::default(),
            must_be_blocked_targets: Default::default(),
            block_capacities: Default::default(),
        };
        let enc_blk = encode_state(&state, p1, &deck_prof, None);
        let acts_blk = encode_actions(
            &state,
            p1,
            &enc_blk,
            &[
                cand(p1, GameAction::DeclareBlockers { assignments: vec![] }),
                cand(p1, GameAction::DeclareBlockers { assignments: vec![(b1, a3)] }),
                cand(p1, GameAction::DeclareBlockers { assignments: vec![(b1, a3), (b2, a1)] }),
                cand(p1, GameAction::DeclareBlockers { assignments: vec![(b1, a3), (b2, a3)] }),
            ],
        );
        // Simultaneous 2-attacker block has f[47] = 1.0, f[48] = 0.0, higher distinct attackers f[52]
        assert_eq!(acts_blk.actions[2][47], 1.0);
        assert_eq!(acts_blk.actions[2][48], 0.0);
        assert!(acts_blk.actions[2][52] > acts_blk.actions[1][52]);
        assert!(acts_blk.actions[2][18] > acts_blk.actions[1][18]); // more damage prevented
        // 2-on-1 gang-block on 4/4 has f[48] = 1.0, kills the 4/4 (f[14] > 0), f[56] = 2/8
        assert_eq!(acts_blk.actions[3][48], 1.0);
        assert_eq!(acts_blk.actions[3][47], 0.0);
        assert!(acts_blk.actions[3][14] > acts_blk.actions[1][14]); // double block kills 4/4, single doesn't!
        assert!(acts_blk.actions[3][56] > acts_blk.actions[1][56]); // 2 blockers vs 1
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert_ne!(acts_blk.actions[i], acts_blk.actions[j]);
            }
        }
    }

    #[test]
    fn test_v11_public_history_tracker_ring_order_observer_relativity_and_zero_leakage() {
        let p0 = PlayerId(0);
        let p1 = PlayerId(1);
        let deck_prof = [0.0f32; DECK_DIM];

        let mut state = GameState::new_two_player(777);
        state.turn_number = 1;
        state.active_player = p0;
        state.phase = Phase::PreCombatMain;
        state.waiting_for = WaitingFor::Priority { player: p0 };

        // 1. Empty tracker invariants: 1 zero dummy row with mask [0.0]
        let mut tracker = PublicHistoryTracker::new();
        let (empty_rows, empty_mask) = tracker.encode_for_observer(p0, 1);
        assert_eq!(empty_rows.len(), 1);
        assert_eq!(empty_mask, vec![0.0]);
        assert_eq!(empty_rows[0], [0.0; HISTORY_DIM]);

        let enc_empty = encode_state_with_history(&state, p0, &deck_prof, None, Some(&tracker));
        assert_eq!(enc_empty.history.len(), 1);
        assert_eq!(enc_empty.history_mask, vec![0.0]);

        // 2. PassPriority is ignored cleanly
        tracker.record_action(&state, &state, p0, &GameAction::PassPriority);
        assert!(tracker.is_empty());

        // 3. Zero hidden information leakage on Scry / hidden library choice and Foretell:
        // Put a secret 7-CMC instant creature in P1's library & hand; mutate all its properties
        // and verify recorded history is bit-for-bit identical!
        let mut s_hidden_a = state.clone();
        s_hidden_a.active_player = p1;
        s_hidden_a.turn_number = 2;
        s_hidden_a.waiting_for = WaitingFor::ScryChoice {
            player: p1,
            cards: vec![ObjectId(500)],
        };
        add_object(
            &mut s_hidden_a,
            make_card(
                500,
                p1,
                "Secret Topdeck",
                Zone::Library,
                vec![CoreType::Instant, CoreType::Creature],
                7,
            ),
        );
        let mut s_hidden_b = state.clone();
        s_hidden_b.active_player = p1;
        s_hidden_b.turn_number = 2;
        s_hidden_b.waiting_for = WaitingFor::ScryChoice {
            player: p1,
            cards: vec![ObjectId(500)],
        };
        add_object(
            &mut s_hidden_b,
            make_card(500, p1, "Basic Land", Zone::Library, vec![CoreType::Land], 0),
        );

        let scry_act = GameAction::SelectCards {
            cards: vec![ObjectId(500)],
        };
        let mut t_a = PublicHistoryTracker::new();
        let mut t_b = PublicHistoryTracker::new();
        // Card remains in Zone::Library in state_after -> strictly hidden!
        t_a.record_action(&s_hidden_a, &s_hidden_a, p1, &scry_act);
        t_b.record_action(&s_hidden_b, &s_hidden_b, p1, &scry_act);
        let (rows_a, mask_a) = t_a.encode_for_observer(p0, 2);
        let (rows_b, mask_b) = t_b.encode_for_observer(p0, 2);
        assert_eq!(mask_a, vec![1.0]);
        assert_eq!(mask_b, vec![1.0]);
        assert_eq!(
            rows_a[0].map(f32::to_bits),
            rows_b[0].map(f32::to_bits),
            "HIDDEN INFO LEAKAGE in PublicHistoryTracker on hidden Scry card!"
        );
        assert_eq!(rows_a[0][8], 1.0); // is_subchoice_or_discard
        assert_eq!(rows_a[0][9], 0.0); // cmc NOT leaked
        assert_eq!(rows_a[0][10], 0.0); // instant NOT leaked
        assert_eq!(rows_a[0][11], 0.0); // creature NOT leaked
        assert_eq!(rows_a[0][13], 0.0); // did not go to graveyard

        // Foretell also NEVER leaks hidden hand card metadata:
        let mut s_fore_a = state.clone();
        add_object(
            &mut s_fore_a,
            make_card(501, p1, "Big Instant", Zone::Hand, vec![CoreType::Instant], 6),
        );
        let mut s_fore_b = state.clone();
        add_object(
            &mut s_fore_b,
            make_card(501, p1, "Small Creature", Zone::Hand, vec![CoreType::Creature], 1),
        );
        let foretell_act = GameAction::Foretell {
            object_id: ObjectId(501),
            card_id: CardId(501),
        };
        let mut tf_a = PublicHistoryTracker::new();
        let mut tf_b = PublicHistoryTracker::new();
        tf_a.record_action(&s_fore_a, &s_fore_a, p1, &foretell_act);
        tf_b.record_action(&s_fore_b, &s_fore_b, p1, &foretell_act);
        assert_eq!(
            tf_a.encode_for_observer(p0, 1).0[0].map(f32::to_bits),
            tf_b.encode_for_observer(p0, 1).0[0].map(f32::to_bits),
            "HIDDEN INFO LEAKAGE in Foretell history!"
        );

        // 4. Public Discard -> moves card to Zone::Graveyard -> card_to_graveyard=1.0 & public CMC visible
        let mut s_disc_before = state.clone();
        s_disc_before.waiting_for = WaitingFor::DiscardChoice {
            player: p1,
            count: 1,
            cards: vec![ObjectId(600)],
            source_id: ObjectId(1),
            effect_kind: EffectKind::Discard,
            up_to: false,
            unless_filter: None,
            discard_frame: None,
            occurrence_owner: None,
        };
        add_object(
            &mut s_disc_before,
            make_card(600, p1, "Discarded Phoenix", Zone::Hand, vec![CoreType::Creature], 4),
        );
        let mut s_disc_after = s_disc_before.clone();
        s_disc_after.players[1].hand.clear();
        if let Some(o) = s_disc_after.objects.get_mut(&ObjectId(600)) {
            o.zone = Zone::Graveyard;
        }
        s_disc_after.players[1].graveyard.push_back(ObjectId(600));
        let mut t_disc = PublicHistoryTracker::new();
        t_disc.record_action(
            &s_disc_before,
            &s_disc_after,
            p1,
            &GameAction::SelectCards {
                cards: vec![ObjectId(600)],
            },
        );
        let (d_rows, _) = t_disc.encode_for_observer(p0, 1);
        assert_eq!(d_rows[0][8], 1.0); // is_subchoice_or_discard
        assert_eq!(d_rows[0][13], 1.0); // card_to_graveyard
        assert!((d_rows[0][9] - 0.5).abs() < 1e-6); // cmc 4/8 = 0.5
        assert_eq!(d_rows[0][11], 1.0); // is_creature_card

        // 5. Ring buffer overflow (> 8 events), newest-first order, and observer relativity
        for step in 1u32..=10 {
            let actor = if step % 2 == 1 { p0 } else { p1 };
            let mut sb = GameState::new_two_player(step as u64);
            sb.turn_number = step;
            sb.active_player = actor;
            sb.phase = if step % 2 == 1 {
                Phase::PreCombatMain
            } else {
                Phase::End
            };
            sb.waiting_for = WaitingFor::Priority { player: actor };
            // Give actor 2 untapped lands publicly on battlefield
            for l in 0..2 {
                add_object(
                    &mut sb,
                    make_card(
                        100 + l,
                        actor,
                        "Island",
                        Zone::Battlefield,
                        vec![CoreType::Land],
                        0,
                    ),
                );
            }
            let spell_oid = add_object(
                &mut sb,
                make_card(
                    200 + step as u64,
                    actor,
                    "Instant Spell",
                    Zone::Hand,
                    vec![CoreType::Instant],
                    step.min(8),
                ),
            );
            let mut sa = sb.clone();
            if let Some(o) = sa.objects.get_mut(&spell_oid) {
                o.zone = Zone::Stack;
            }
            let act = if step == 10 {
                GameAction::PlayLand {
                    object_id: ObjectId(100),
                    card_id: CardId(100),
                }
            } else {
                GameAction::CastSpell {
                    object_id: spell_oid,
                    card_id: CardId(200 + step as u64),
                    targets: Vec::new(),
                    payment_mode: Default::default(),
                }
            };
            tracker.record_action(&sb, &sa, actor, &act);
        }

        // V12 default tracker retains all 10 events (capacity MAX_HISTORY_LEN=32), while
        // capped encoding cleanly slices to V11 HISTORY_LEN (8) newest-first!
        assert_eq!(tracker.len(), 10);
        assert_eq!(tracker.max_len(), MAX_HISTORY_LEN);
        let (rows_p0, mask_p0) = tracker.encode_for_observer_capped(p0, 10, HISTORY_LEN);
        let (rows_p1, mask_p1) = tracker.encode_for_observer_capped(p1, 10, HISTORY_LEN);
        assert_eq!(rows_p0.len(), HISTORY_LEN);
        assert_eq!(mask_p0, vec![1.0; HISTORY_LEN]);
        assert_eq!(mask_p1, vec![1.0; HISTORY_LEN]);

        // Index 0 = most recent (step 10: P1 PlayLand at turn 10 -> turns_ago = 0.0)
        assert_eq!(rows_p0[0][0], 0.0); // actor P1 != observer P0
        assert_eq!(rows_p1[0][0], 1.0); // actor P1 == observer P1
        assert_eq!(rows_p0[0][3], 0.0); // active P1 != observer P0
        assert_eq!(rows_p1[0][3], 1.0); // active P1 == observer P1
        assert_eq!(rows_p0[0][1], 0.0); // turns_ago = (10 - 10)/4 = 0.0
        assert_eq!(rows_p0[0][4], 1.0); // is_play_land
        assert!((rows_p0[0][14] - 0.25).abs() < 1e-6); // 2 open mana / 8 = 0.25

        // Index 1 = step 9 (P0 CastSpell instant cmc=8 at turn 9 -> turns_ago = 0.25)
        assert_eq!(rows_p0[1][0], 1.0); // actor P0 == observer P0
        assert_eq!(rows_p1[1][0], 0.0); // actor P0 != observer P1
        assert!((rows_p0[1][1] - 0.25).abs() < 1e-6);
        assert_eq!(rows_p0[1][5], 1.0); // is_cast_spell
        assert_eq!(rows_p0[1][9], 1.0); // cmc 8/8 = 1.0
        assert_eq!(rows_p0[1][10], 1.0); // is_instant_speed
        assert_eq!(rows_p0[1][12], 1.0); // is_noncreature_spell

        // Newest-first monotonicity: turns_ago_norm is non-decreasing across indices 0..8
        for i in 1..HISTORY_LEN {
            assert!(
                rows_p0[i][1] >= rows_p0[i - 1][1],
                "expected newest-first order: idx {i} turns_ago={} < prev {}",
                rows_p0[i][1],
                rows_p0[i - 1][1]
            );
            // Observer relativity flips both actor_is_self and is_own_turn cleanly in 2P
            assert!((rows_p0[i][0] + rows_p1[i][0] - 1.0).abs() < 1e-6);
            assert!((rows_p0[i][3] + rows_p1[i][3] - 1.0).abs() < 1e-6);
        }

        // EncodedState shape invariants with populated tracker
        let mut s10 = GameState::new_two_player(10);
        s10.turn_number = 10;
        let enc_full = encode_state_with_history(&s10, p0, &deck_prof, None, Some(&tracker));
        assert_eq!(enc_full.history.len(), 10);
        assert_eq!(enc_full.history_mask.len(), 10);
        for row in &enc_full.history {
            for &v in row {
                assert!(v.is_finite() && (0.0..=1.0).contains(&v), "out-of-range history feature {v}");
            }
        }

        // Verify ring-buffer eviction at MAX_HISTORY_LEN (32) AND explicit V11 cap (8)
        let mut tracker32 = PublicHistoryTracker::new();
        let mut tracker8 = PublicHistoryTracker::with_max_len(HISTORY_LEN);
        for step in 1..=40u32 {
            let ev = PublicHistoryEvent {
                actor: if step % 2 == 0 { p1 } else { p0 },
                turn: step,
                phase_norm: 0.25,
                active_player: p0,
                is_play_land: false,
                is_cast_spell: true,
                is_activate_ability: false,
                is_combat_action: false,
                is_subchoice_or_discard: false,
                cmc: (step % 8) as f32,
                is_instant_speed: false,
                is_creature_card: true,
                is_noncreature_spell: false,
                card_to_graveyard: false,
                actor_open_mana_after: 1,
                stack_depth: 1,
            };
            tracker32.push_event(ev);
            tracker8.push_event(ev);
        }
        assert_eq!(tracker32.len(), MAX_HISTORY_LEN);
        assert_eq!(tracker8.len(), HISTORY_LEN);
        assert_eq!(tracker32.events()[0].turn, 40);
        assert_eq!(tracker32.events()[MAX_HISTORY_LEN - 1].turn, 40 - (MAX_HISTORY_LEN as u32) + 1);
        assert_eq!(tracker8.events()[0].turn, 40);
        assert_eq!(tracker8.events()[HISTORY_LEN - 1].turn, 40 - (HISTORY_LEN as u32) + 1);
        let (rows32, mask32) = tracker32.encode_for_observer(p0, 40);
        assert_eq!(rows32.len(), MAX_HISTORY_LEN);
        assert_eq!(mask32, vec![1.0; MAX_HISTORY_LEN]);
    }

    #[test]
    fn v13_privileged_opp_hand_tokens_and_zero_state_leakage() {
        use engine::types::card_type::CoreType;
        use engine::types::identifiers::{CardId, ObjectId};
        use engine::types::mana::{ManaCost, ManaCostShard};
        use engine::types::zones::Zone;

        let mut st_a = GameState::new_two_player(13001);
        let mut st_b = st_a.clone();
        let p0 = PlayerId(0);
        let p1 = PlayerId(1);

        // Populate P1 hidden hand in st_a with 9 cards (must cap at OPP_HAND_MAX_TOKENS = 7)
        // Card 1: Instant CMC 2
        let mut inst = GameObject::new(
            ObjectId(501),
            CardId(501),
            p1,
            "Test Instant".to_string(),
            Zone::Hand,
        );
        inst.card_types.core_types.push(CoreType::Instant);
        inst.mana_cost = ManaCost::Cost {
            shards: vec![ManaCostShard::Blue, ManaCostShard::Blue],
            generic: 0,
        };
        st_a.objects.insert(ObjectId(501), inst);
        st_a.players[1].hand.push_back(ObjectId(501));

        // Card 2: Land
        let mut land = GameObject::new(
            ObjectId(502),
            CardId(502),
            p1,
            "Test Island".to_string(),
            Zone::Hand,
        );
        land.card_types.core_types.push(CoreType::Land);
        st_a.objects.insert(ObjectId(502), land);
        st_a.players[1].hand.push_back(ObjectId(502));

        // Card 3: Creature 3/5 CMC 4
        let mut creat = GameObject::new(
            ObjectId(503),
            CardId(503),
            p1,
            "Test Beast".to_string(),
            Zone::Hand,
        );
        creat.card_types.core_types.push(CoreType::Creature);
        creat.mana_cost = ManaCost::Cost {
            shards: vec![ManaCostShard::Green],
            generic: 3,
        };
        creat.power = Some(3);
        creat.toughness = Some(5);
        st_a.objects.insert(ObjectId(503), creat);
        st_a.players[1].hand.push_back(ObjectId(503));

        // 6 additional hidden cards so total hand size = 9 (> 7 cap)
        for k in 0..6u64 {
            let oid = ObjectId(510 + k);
            let mut extra = GameObject::new(
                oid,
                CardId(510 + k),
                p1,
                format!("Extra Card {k}"),
                Zone::Hand,
            );
            extra.card_types.core_types.push(CoreType::Sorcery);
            st_a.objects.insert(oid, extra);
            st_a.players[1].hand.push_back(oid);
        }

        // In st_b, give P1 the exact same hand size (9) with completely different hidden cards!
        for k in 0..9u64 {
            let oid = ObjectId(600 + k);
            let mut other = GameObject::new(
                oid,
                CardId(600 + k),
                p1,
                format!("Different Land {k}"),
                Zone::Hand,
            );
            other.card_types.core_types.push(CoreType::Land);
            st_b.objects.insert(oid, other);
            st_b.players[1].hand.push_back(oid);
        }

        let deck_profs = vec![[0.0f32; DECK_DIM]; 2];
        let priv_a = encode_privileged_labels(&st_a, p0, &deck_profs, None);
        assert_eq!(priv_a.opp_hand_tokens.len(), OPP_SLOTS);
        assert_eq!(priv_a.opp_hand_tokens[0].len(), OPP_HAND_MAX_TOKENS);
        assert!(priv_a.opp_hand_tokens[1].is_empty());
        assert!(priv_a.opp_hand_tokens[2].is_empty());

        // Verify exact 4d trailing stats [cmc/10, is_instant_or_flash, is_land, (p+t)/20]
        let t_inst = priv_a.opp_hand_tokens[0][0];
        assert!((t_inst[32] - 0.2).abs() < 1e-6);
        assert_eq!(t_inst[33], 1.0);
        assert_eq!(t_inst[34], 0.0);
        assert_eq!(t_inst[35], 0.0);

        let t_land = priv_a.opp_hand_tokens[0][1];
        assert_eq!(t_land[32], 0.0);
        assert_eq!(t_land[33], 0.0);
        assert_eq!(t_land[34], 1.0);
        assert_eq!(t_land[35], 0.0);

        let t_creat = priv_a.opp_hand_tokens[0][2];
        assert!((t_creat[32] - 0.4).abs() < 1e-6);
        assert_eq!(t_creat[33], 0.0);
        assert_eq!(t_creat[34], 0.0);
        assert!((t_creat[35] - 0.4).abs() < 1e-6); // (3 + 5) / 20 = 0.4

        // HARD RULE: Player-visible encode_state_with_history MUST be 100% invariant to hidden hand cards!
        let enc_a = encode_state_with_history(&st_a, p0, &deck_profs[0], None, None);
        let enc_b = encode_state_with_history(&st_b, p0, &deck_profs[0], None, None);
        assert_eq!(enc_a.global, enc_b.global);
        assert_eq!(enc_a.opponents, enc_b.opponents);
        assert_eq!(enc_a.entities, enc_b.entities);
        assert_eq!(enc_a.entity_mask, enc_b.entity_mask);
    }
}


