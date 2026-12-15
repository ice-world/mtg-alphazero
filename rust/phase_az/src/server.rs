//! Native `phase-az serve`: Full-protocol `phase.rs` WebSocket & HTTP Arena server.
//!
//! Enables playing **Human-vs-AI** and spectating **AI-vs-AI** live inside the
//! unmodified official `phase.rs` React Web UI (`.runtime/phase/client/`) with:
//! - Byte-for-byte `phase.rs` v0.144.0 `/ws` protocol (`ServerHello` / `ClientHello`,
//!   `JoinGameWithPassword`, `SpectatorJoin`, `Action`, `Interaction`,
//!   `PreviewInteraction`, `PreviewManaPayment`, `Concede`, `RequestTakeback`, `Ping`).
//! - Strict information-set isolation for all AI engines (`encode_state` +
//!   `determinize_opponents`) alongside an optional spectator-only `open_hands`
//!   disclosure toggle that renders both AIs' hands face-up in the Arena UI without
//!   ever exposing hidden cards to either AI or unredacting libraries.
//! - Live AI Brain Telemetry (`V(s)`, per-seat win probabilities, MCTS simulations,
//!   and top-K actions with prior/MCTS probabilities & Q-values) streamed over SSE
//!   (`GET /az/api/events`) and queryable via `GET /az/api/telemetry`.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::fs;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::sse::{Event as SseFrame, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine::ai_support::{
    activation_block_reasons_for_viewer, auto_pass_recommended_for_viewer,
    end_continuous_effect_offers, legal_actions_full, mana_payment_shortcut_actions,
    with_viewer_actions, AiDecisionContract, CandidateAction,
};
use engine::database::CardDatabase;
use engine::game::derived_views::derive_filtered_views;
use engine::game::engine::{
    apply_interaction, apply_verified_ai_priority_pass, apply_with_rejection,
    verified_ai_stack_pass_player,
};
use engine::game::install_card_db;
use engine::game::interaction::{
    bind_interaction_authority, derive_viewer_interaction, object_action_payloads,
    preview_interaction, submit_interaction_with_rejection,
};
use engine::game::players::opponents;
use engine::game::preview::preview_auto_payment_sources_with_rejection;
use engine::types::actions::{GameAction, MulliganChoice};
use engine::types::events::GameEvent;
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::identifiers::ObjectId;
use engine::types::interaction::InteractionSessionId;
use engine::types::log::GameLogEntry;
use engine::types::match_config::MatchConfig;
use engine::types::player::PlayerId;
use engine::types::zones::Zone;
use flate2::read::GzDecoder;
use futures_util::stream::{self, Stream};
use futures_util::{SinkExt, StreamExt};
use phase_ai::config::{create_config_for_players, AiDifficulty, Platform};
use phase_ai::contest::settle_headless_contest;
use phase_ai::eval::{evaluate_state, EvalWeightSet};
use phase_ai::search::{choose_action_with_issued_contract, fallback_action};
use phase_ai::session::AiSession;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use server_core::protocol::{
    build_commit, ClientMessage, CommandCorrelation, CommandId, HeartbeatContract, ServerMessage,
    ServerMode, LOBBY_PROTOCOL_VERSION, PROTOCOL_VERSION,
};
use server_core::session::{generate_game_code, generate_player_token, FullSessionKey};
use server_core::takeback::{RewindOption, TakebackLedger, TakebackOutcome, TakebackResolution};
use tokio::sync::{broadcast, mpsc, watch, Mutex, Notify, RwLock};

use crate::combat_candidates::enhanced_candidate_actions;
use crate::decks::{build_match_state, load_dck_file, LoadedDeck};
#[cfg(test)]
use crate::features::encode_state;
use crate::features::{
    encode_actions, encode_state_with_history, OracleTextTable, PublicHistoryTracker,
};
use crate::mcts::{
    next_decision_binding, run_gumbel_mcts_with_history, should_search_surface_for_state,
    MctsConfig,
};
use crate::onnx_eval::{softmax_with_temp, OnnxV9Evaluator, UniformEvaluator};
use crate::selfplay::parse_difficulty;
use crate::types::{PolicyEvaluator, DECK_DIM};

/// Non-seat spectator sentinel matching `phase-server`'s `SPECTATOR_PLAYER_ID`.
pub const SPECTATOR_PLAYER_ID: PlayerId = PlayerId(u8::MAX);

const MAX_TELEMETRY_HISTORY: usize = 500;
const MAX_WS_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;
const FORMAT_RAW: u8 = 0x00;
const FORMAT_GZIP: u8 = 0x01;

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Public configuration & API schemas
// ---------------------------------------------------------------------------

/// Configuration passed from `phase-az serve` CLI flags into [`run_server`].
#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub card_data: PathBuf,
    pub decks_dir: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub client_dist: Option<PathBuf>,
    pub shell_html: Option<PathBuf>,
    pub oracle_table: Option<PathBuf>,
    pub ort_dylib: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub mode: String,
    pub deck_a: Option<String>,
    pub deck_b: Option<String>,
    pub model_a: Option<String>,
    pub model_b: Option<String>,
    pub mcts_sims: usize,
    pub mcts_depth: usize,
    pub nn_value_weight: f32,
    pub step_delay_ms: u64,
    pub open_hands: bool,
    pub commander: bool,
    pub seed: Option<u64>,
}

/// Discovered deck entry surfaced by `GET /az/api/info`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckInfo {
    pub name: String,
    pub path: String,
    pub format: String,
}

/// Discovered ONNX manifest (or built-in `uniform`) surfaced by `GET /az/api/info`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub path: String,
}

/// Default settings surfaced by `GET /az/api/info`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServeDefaults {
    pub mode: String,
    pub deck_a: Option<String>,
    pub deck_b: Option<String>,
    pub model_a: Option<String>,
    pub model_b: Option<String>,
    pub mcts_sims: usize,
    pub mcts_depth: usize,
    pub nn_value_weight: f32,
    pub step_delay_ms: u64,
    pub open_hands: bool,
    pub commander: bool,
}

/// Single ranked candidate action in [`AiDecisionTelemetry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionTelemetry {
    pub desc: String,
    pub prior_prob: f32,
    pub mcts_prob: f32,
    pub q_value: f32,
    pub chosen: bool,
}

/// Live AI Brain Telemetry emitted on every AI decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiDecisionTelemetry {
    pub seq: u64,
    pub game_code: String,
    pub turn: u32,
    pub phase: String,
    pub seat: usize,
    pub player_name: String,
    pub driver: String,
    pub surface: String,
    pub value: f32,
    pub seat_win_probs: [f32; 4],
    pub sims_done: usize,
    pub elapsed_ms: u64,
    pub chosen_desc: String,
    pub top_actions: Vec<ActionTelemetry>,
}

/// Public summary of a live match room.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchStatus {
    pub game_code: String,
    pub mode: String,
    pub seat0_kind: String,
    pub seat1_kind: String,
    pub seat0_deck: String,
    pub seat1_deck: String,
    pub seat0_model: Option<String>,
    pub seat1_model: Option<String>,
    pub seat0_name: String,
    pub seat1_name: String,
    pub seat0_life: i32,
    pub seat1_life: i32,
    pub turn: u32,
    pub phase: String,
    pub active_player: usize,
    pub waiting_for: String,
    pub mcts_sims: usize,
    pub mcts_depth: usize,
    pub nn_value_weight: f32,
    pub step_delay_ms: u64,
    pub paused: bool,
    pub open_hands: bool,
    pub stopped: bool,
    pub game_over: bool,
    pub winner: Option<usize>,
    pub winner_name: Option<String>,
    pub game_over_reason: Option<String>,
    pub actions_taken: usize,
    pub state_revision: u64,
    pub seed: u64,
    pub commander: bool,
}

/// Request payload for `POST /az/api/match`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateMatchRequest {
    pub mode: Option<String>,
    pub seat0_kind: Option<String>,
    pub seat1_kind: Option<String>,
    pub seat0_deck: Option<String>,
    pub seat1_deck: Option<String>,
    pub seat0_model: Option<String>,
    pub seat1_model: Option<String>,
    pub mcts_sims: Option<usize>,
    pub mcts_depth: Option<usize>,
    pub nn_value_weight: Option<f32>,
    pub step_delay_ms: Option<u64>,
    pub open_hands: Option<bool>,
    pub paused: Option<bool>,
    pub commander: Option<bool>,
    pub seed: Option<u64>,
}

/// Response payload for `POST /az/api/match`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateMatchResponse {
    pub game_code: String,
    pub iframe_url: String,
    pub status: MatchStatus,
}

/// Request payload for `POST /az/api/control`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlRequest {
    pub action: String,
    pub game_code: Option<String>,
    pub step_delay_ms: Option<u64>,
    pub open_hands: Option<bool>,
}

/// Response payload for `POST /az/api/control`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub game_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iframe_url: Option<String>,
    pub status: MatchStatus,
}

/// Response payload for `GET /az/api/info`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfoResponse {
    pub decks: Vec<DeckInfo>,
    pub models: Vec<ModelInfo>,
    pub defaults: ServeDefaults,
    pub active_match: Option<MatchStatus>,
    pub active_iframe_url: Option<String>,
    pub client_dist_available: bool,
    pub protocol_version: u32,
    pub build_commit: String,
}

/// Response payload for `GET /az/api/telemetry`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryResponse {
    pub game_code: Option<String>,
    pub status: Option<MatchStatus>,
    pub latest: Option<AiDecisionTelemetry>,
    pub history: Vec<AiDecisionTelemetry>,
}

#[derive(Debug, Deserialize)]
struct TelemetryQuery {
    game_code: Option<String>,
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct WsQuery {
    code: Option<String>,
}

// ---------------------------------------------------------------------------
// Wire envelopes matching phase.rs v0.144.0
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ClientEnvelope {
    #[serde(flatten)]
    message: ClientMessage,
    #[serde(default)]
    command_id: Option<CommandId>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerEnvelope {
    #[serde(flatten)]
    pub message: ServerMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_id: Option<CommandId>,
}

impl ServerEnvelope {
    pub fn plain(message: ServerMessage) -> Self {
        Self {
            message,
            command_id: None,
        }
    }

    pub fn correlated(message: ServerMessage, command_id: Option<CommandId>) -> Self {
        Self {
            message,
            command_id,
        }
    }
}

/// Build the initial `ServerHello` frame sent immediately upon `/ws` accept.
///
/// Advertises `ServerMode::Full`, exact `PROTOCOL_VERSION` & `build_commit()`,
/// `CommandIdV1`, empty `wire_formats` (plain UTF-8 JSON frames), and empty
/// `state_codecs` (plain JSON snapshots).
pub fn build_server_hello() -> ServerMessage {
    ServerMessage::ServerHello {
        server_version: env!("CARGO_PKG_VERSION").to_string(),
        build_commit: build_commit().to_string(),
        protocol_version: PROTOCOL_VERSION,
        mode: ServerMode::Full,
        lobby_protocol_version: Some(LOBBY_PROTOCOL_VERSION),
        public_url: None,
        wire_formats: Vec::new(),
        heartbeat: Some(HeartbeatContract {
            ping_interval_ms: 5_000,
            silence_budget_ms: 45_000,
        }),
        command_correlation: Some(CommandCorrelation::CommandIdV1),
        state_codecs: Vec::new(),
        selected_state_codec: None,
    }
}

// ---------------------------------------------------------------------------
// Internal SSE & room state types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SseEvent {
    Telemetry(AiDecisionTelemetry),
    Status(MatchStatus),
    MatchCreated {
        game_code: String,
        iframe_url: String,
        status: MatchStatus,
    },
    GameOver {
        game_code: String,
        winner: Option<usize>,
        winner_name: Option<String>,
        reason: String,
    },
}

impl SseEvent {
    fn event_name(&self) -> &'static str {
        match self {
            SseEvent::Telemetry(_) => "telemetry",
            SseEvent::Status(_) => "status",
            SseEvent::MatchCreated { .. } => "match_created",
            SseEvent::GameOver { .. } => "game_over",
        }
    }

    fn to_json(&self) -> String {
        match self {
            SseEvent::Telemetry(t) => serde_json::to_string(t).unwrap_or_else(|_| "{}".to_string()),
            SseEvent::Status(s) => serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string()),
            SseEvent::MatchCreated {
                game_code,
                iframe_url,
                status,
            } => serde_json::json!({
                "game_code": game_code,
                "iframe_url": iframe_url,
                "status": status,
            })
            .to_string(),
            SseEvent::GameOver {
                game_code,
                winner,
                winner_name,
                reason,
            } => serde_json::json!({
                "game_code": game_code,
                "winner": winner,
                "winner_name": winner_name,
                "reason": reason,
            })
            .to_string(),
        }
    }
}

#[derive(Clone)]
pub enum SeatDriver {
    Human {
        label: String,
    },
    V10Mcts {
        evaluator: Arc<dyn PolicyEvaluator>,
        mcts_config: MctsConfig,
        label: String,
    },
    V10Searchless {
        evaluator: Arc<dyn PolicyEvaluator>,
        temp: f32,
        greedy: bool,
        label: String,
    },
    PhaseAi {
        difficulty: AiDifficulty,
        label: String,
    },
}

impl SeatDriver {
    fn is_human(&self) -> bool {
        matches!(self, SeatDriver::Human { .. })
    }

    fn label(&self) -> &str {
        match self {
            SeatDriver::Human { label }
            | SeatDriver::V10Mcts { label, .. }
            | SeatDriver::V10Searchless { label, .. }
            | SeatDriver::PhaseAi { label, .. } => label,
        }
    }
}

#[derive(Debug, Clone)]
struct MatchSpec {
    mode: String,
    seat0_kind: String,
    seat1_kind: String,
    seat0_deck: String,
    seat1_deck: String,
    seat0_model: Option<String>,
    seat1_model: Option<String>,
    mcts_sims: usize,
    mcts_depth: usize,
    nn_value_weight: f32,
    seed: u64,
    commander: bool,
}

#[derive(Clone)]
struct WsClientHandle {
    client_id: u64,
    tx: mpsc::UnboundedSender<ServerEnvelope>,
}

#[derive(Clone)]
struct SpectatorHandle {
    client_id: u64,
    /// When the browser client connected via `GameProvider.tsx` `mode=spectate`
    /// (which drops `joinGameCode` and sends empty `SpectatorJoin`), omitting
    /// `full_key` keeps `ws-adapter.ts::acceptFollowUpFullSessionKey` happy.
    /// When the client sent an explicit `game_code`, we include `Some(full_key)`.
    include_full_key: bool,
    tx: mpsc::UnboundedSender<ServerEnvelope>,
}

struct RoomInner {
    state: GameState,
    history: PublicHistoryTracker,
    state_revision: u64,
    takeback: TakebackLedger,
    ai_session: Arc<AiSession>,
    rng: ChaCha20Rng,
    step_delay_ms: u64,
    paused: bool,
    open_hands: bool,
    stopped: bool,
    game_over: bool,
    winner: Option<PlayerId>,
    game_over_reason: Option<String>,
    actions_taken: usize,
    telemetry_history: Vec<AiDecisionTelemetry>,
    telemetry_seq: u64,
    seat_senders: HashMap<PlayerId, Vec<WsClientHandle>>,
    spectator_senders: Vec<SpectatorHandle>,
}

/// Live match room holding authoritative `GameState`, AI drivers, and connected sockets.
pub struct MatchRoom {
    pub game_code: String,
    pub full_key: FullSessionKey,
    spec: MatchSpec,
    seat_drivers: [SeatDriver; 2],
    seat_decks: [Arc<LoadedDeck>; 2],
    display_names: [String; 2],
    human_tokens: [String; 2],
    inner: Mutex<RoomInner>,
    ai_wake: Notify,
    step_budget: AtomicUsize,
    cancel_tx: watch::Sender<bool>,
}

impl MatchRoom {
    fn stop_ai_loop(&self) {
        let _ = self.cancel_tx.send(true);
        self.ai_wake.notify_waiters();
    }

    fn ai_seat_ids(&self) -> Vec<PlayerId> {
        self.seat_drivers
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (!d.is_human()).then_some(PlayerId(i as u8)))
            .collect()
    }

    fn status_from_inner(&self, inner: &RoomInner) -> MatchStatus {
        let seat0_life = inner.state.players.first().map(|p| p.life).unwrap_or(0);
        let seat1_life = inner.state.players.get(1).map(|p| p.life).unwrap_or(0);
        let winner_idx = inner.winner.map(|w| w.0 as usize);
        let winner_name = winner_idx.and_then(|i| self.display_names.get(i).cloned());
        MatchStatus {
            game_code: self.game_code.clone(),
            mode: self.spec.mode.clone(),
            seat0_kind: self.spec.seat0_kind.clone(),
            seat1_kind: self.spec.seat1_kind.clone(),
            seat0_deck: self.spec.seat0_deck.clone(),
            seat1_deck: self.spec.seat1_deck.clone(),
            seat0_model: self.spec.seat0_model.clone(),
            seat1_model: self.spec.seat1_model.clone(),
            seat0_name: self.display_names[0].clone(),
            seat1_name: self.display_names[1].clone(),
            seat0_life,
            seat1_life,
            turn: inner.state.turn_number,
            phase: format!("{:?}", inner.state.phase),
            active_player: inner.state.active_player.0 as usize,
            waiting_for: waiting_for_tag(&inner.state.waiting_for).to_string(),
            mcts_sims: self.spec.mcts_sims,
            mcts_depth: self.spec.mcts_depth,
            nn_value_weight: self.spec.nn_value_weight,
            step_delay_ms: inner.step_delay_ms,
            paused: inner.paused,
            open_hands: inner.open_hands,
            stopped: inner.stopped,
            game_over: inner.game_over,
            winner: winner_idx,
            winner_name,
            game_over_reason: inner.game_over_reason.clone(),
            actions_taken: inner.actions_taken,
            state_revision: inner.state_revision,
            seed: self.spec.seed,
            commander: self.spec.commander,
        }
    }

    pub async fn status(&self) -> MatchStatus {
        let inner = self.inner.lock().await;
        self.status_from_inner(&inner)
    }

    pub async fn telemetry(&self, limit: usize) -> Vec<AiDecisionTelemetry> {
        let inner = self.inner.lock().await;
        let len = inner.telemetry_history.len();
        let start = len.saturating_sub(limit);
        inner.telemetry_history[start..].to_vec()
    }
}

/// Shared application state for the HTTP & WebSocket server.
pub struct AppState {
    pub db: Arc<CardDatabase>,
    pub oracle: Arc<Option<OracleTextTable>>,
    pub ort_dylib: Option<PathBuf>,
    pub decks_dir: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub client_dist: Option<PathBuf>,
    pub shell_html: Option<PathBuf>,
    pub extra_models: Vec<PathBuf>,
    pub defaults: ServeDefaults,
    pub bind_addr: String,
    deck_cache: Mutex<HashMap<String, Arc<LoadedDeck>>>,
    model_cache: Mutex<HashMap<String, Arc<dyn PolicyEvaluator>>>,
    rooms: RwLock<HashMap<String, Arc<MatchRoom>>>,
    active_game_code: RwLock<Option<String>>,
    sse_tx: broadcast::Sender<SseEvent>,
}

impl AppState {
    pub fn new(
        db: Arc<CardDatabase>,
        oracle: Arc<Option<OracleTextTable>>,
        cfg: &ServeConfig,
    ) -> Arc<Self> {
        let mut extra_models = Vec::new();
        for m in [&cfg.model_a, &cfg.model_b].into_iter().flatten() {
            let trimmed = m.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("uniform") {
                let p = PathBuf::from(trimmed);
                if !extra_models.contains(&p) {
                    extra_models.push(p);
                }
            }
        }
        let defaults = ServeDefaults {
            mode: cfg.mode.clone(),
            deck_a: cfg.deck_a.clone(),
            deck_b: cfg.deck_b.clone(),
            model_a: cfg.model_a.clone(),
            model_b: cfg.model_b.clone(),
            mcts_sims: cfg.mcts_sims,
            mcts_depth: cfg.mcts_depth,
            nn_value_weight: cfg.nn_value_weight,
            step_delay_ms: cfg.step_delay_ms,
            open_hands: cfg.open_hands,
            commander: cfg.commander,
        };
        let (sse_tx, _) = broadcast::channel(512);
        Arc::new(Self {
            db,
            oracle,
            ort_dylib: cfg.ort_dylib.clone(),
            decks_dir: cfg.decks_dir.clone(),
            models_dir: cfg.models_dir.clone(),
            client_dist: cfg.client_dist.clone(),
            shell_html: cfg.shell_html.clone(),
            extra_models,
            defaults,
            bind_addr: format!("{}:{}", cfg.host, cfg.port),
            deck_cache: Mutex::new(HashMap::new()),
            model_cache: Mutex::new(HashMap::new()),
            rooms: RwLock::new(HashMap::new()),
            active_game_code: RwLock::new(None),
            sse_tx,
        })
    }

    /// Discover `.dck` files in `decks_dir` and immediate subdirectories (e.g. `pioneer/`).
    pub fn discover_decks(&self) -> Vec<DeckInfo> {
        let mut out = Vec::new();
        collect_decks_in_dir(&self.decks_dir, "root", &mut out);
        if let Ok(entries) = fs::read_dir(&self.decks_dir) {
            let mut subdirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                let fmt = sub
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sub")
                    .to_string();
                collect_decks_in_dir(&sub, &fmt, &mut out);
            }
        }
        out.sort_by(|a, b| a.format.cmp(&b.format).then_with(|| a.name.cmp(&b.name)));
        out
    }

    /// Discover ONNX model manifest `.json` files under `models_dir` plus CLI `--model-a`/`--model-b`.
    pub fn discover_models(&self) -> Vec<ModelInfo> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut out = Vec::new();

        for p in &self.extra_models {
            if is_onnx_manifest_file(p) {
                let canon = canonical_or_display(p);
                if seen.insert(canon.clone()) {
                    let name = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model")
                        .to_string();
                    out.push(ModelInfo { name, path: canon });
                }
            }
        }

        if let Some(dir) = self.models_dir.as_deref() {
            let mut found = Vec::new();
            collect_model_manifests(dir, 0, 3, &mut found);
            found.sort();
            for p in found {
                let canon = canonical_or_display(&p);
                if seen.insert(canon.clone()) {
                    let name = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model")
                        .to_string();
                    out.push(ModelInfo { name, path: canon });
                }
            }
        }

        out.push(ModelInfo {
            name: "uniform (untrained baseline)".to_string(),
            path: "uniform".to_string(),
        });
        out
    }

    /// Load & cache a `.dck` deck by name or path.
    pub async fn load_deck_cached(&self, spec: &str) -> Result<Arc<LoadedDeck>, String> {
        let resolved = resolve_deck_path(&self.decks_dir, spec)?;
        let key = canonical_or_display(&resolved);
        {
            let guard = self.deck_cache.lock().await;
            if let Some(deck) = guard.get(&key) {
                return Ok(Arc::clone(deck));
            }
        }
        let db = Arc::clone(&self.db);
        let oracle = Arc::clone(&self.oracle);
        let path_for_load = resolved.clone();
        let loaded = tokio::task::spawn_blocking(move || {
            load_dck_file(&path_for_load, &db, oracle.as_ref().as_ref())
        })
        .await
        .map_err(|e| format!("deck load task failed: {e}"))??;
        let arc = Arc::new(loaded);
        let mut guard = self.deck_cache.lock().await;
        guard.insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    /// Load & cache an ONNX manifest evaluator (or `"uniform"`).
    pub async fn load_model_cached(&self, spec: &str) -> Result<Arc<dyn PolicyEvaluator>, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("uniform") {
            let mut guard = self.model_cache.lock().await;
            return Ok(Arc::clone(
                guard
                    .entry("uniform".to_string())
                    .or_insert_with(|| Arc::new(UniformEvaluator::new())),
            ));
        }

        let path = PathBuf::from(trimmed);
        let key = canonical_or_display(&path);
        {
            let guard = self.model_cache.lock().await;
            if let Some(ev) = guard.get(&key) {
                return Ok(Arc::clone(ev));
            }
        }

        let ort_dylib = self.ort_dylib.clone();
        let path_for_load = path.clone();
        let ev = tokio::task::spawn_blocking(move || {
            OnnxV9Evaluator::load(&path_for_load, ort_dylib.as_deref())
        })
        .await
        .map_err(|e| format!("model load task failed: {e}"))??;
        let arc: Arc<dyn PolicyEvaluator> = Arc::new(ev);
        let mut guard = self.model_cache.lock().await;
        guard.insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    async fn resolve_seat_driver(
        &self,
        kind_spec: &str,
        model_spec: Option<&str>,
        mcts_sims: usize,
        mcts_depth: usize,
        nn_value_weight: f32,
    ) -> Result<SeatDriver, String> {
        let raw = kind_spec.trim();
        let lower = raw.to_ascii_lowercase();
        if lower == "human" {
            return Ok(SeatDriver::Human {
                label: "Human".to_string(),
            });
        }
        if lower == "phase_ai" || lower == "phase-ai" {
            let diff = AiDifficulty::VeryHard;
            return Ok(SeatDriver::PhaseAi {
                difficulty: diff,
                label: format!("PhaseAI ({diff:?})"),
            });
        }
        if let Some(rest) = lower
            .strip_prefix("phase_ai:")
            .or_else(|| lower.strip_prefix("phase-ai:"))
        {
            let diff = parse_difficulty(rest);
            return Ok(SeatDriver::PhaseAi {
                difficulty: diff,
                label: format!("PhaseAI ({diff:?})"),
            });
        }
        if matches!(
            lower.as_str(),
            "v10_searchless" | "searchless" | "az_searchless"
        ) {
            let mspec = model_spec.unwrap_or("uniform");
            let ev = self.load_model_cached(mspec).await?;
            let label = format!("V10 Searchless ({})", short_model_label(mspec, ev.name()));
            return Ok(SeatDriver::V10Searchless {
                evaluator: ev,
                temp: 0.25,
                greedy: true,
                label,
            });
        }
        if matches!(lower.as_str(), "v10_mcts" | "mcts" | "az_mcts" | "v10") {
            let mspec = model_spec.unwrap_or("uniform");
            let ev = self.load_model_cached(mspec).await?;
            let mcts_config = MctsConfig {
                num_sims: mcts_sims,
                max_depth: mcts_depth,
                max_considered_actions: 12,
                nn_value_weight,
                time_budget_ms: 4000,
                determinize_every: 4,
                eval_mode: true,
                ..MctsConfig::default()
            };
            let label = format!(
                "V10 MCTS-{} ({})",
                mcts_sims,
                short_model_label(mspec, ev.name())
            );
            return Ok(SeatDriver::V10Mcts {
                evaluator: ev,
                mcts_config,
                label,
            });
        }
        Err(format!(
            "unsupported seat kind '{raw}' (expected human, v10_mcts, v10_searchless, or phase_ai:<difficulty>)"
        ))
    }

    /// Create a new live [`MatchRoom`], stop the previous active match's AI loop,
    /// register it as active, and optionally spawn its background AI loop task.
    pub async fn create_match_room(
        self: &Arc<Self>,
        req: CreateMatchRequest,
        spawn_ai_task: bool,
    ) -> Result<Arc<MatchRoom>, String> {
        let mode_raw = req
            .mode
            .as_deref()
            .unwrap_or(&self.defaults.mode)
            .trim()
            .to_ascii_lowercase();
        let is_ai_vs_ai = matches!(mode_raw.as_str(), "ai-vs-ai" | "ai_vs_ai" | "spectate");
        let mode = if is_ai_vs_ai {
            "ai-vs-ai".to_string()
        } else {
            "human-vs-ai".to_string()
        };

        let seat0_kind = req.seat0_kind.unwrap_or_else(|| {
            if is_ai_vs_ai {
                "v10_mcts".to_string()
            } else {
                "human".to_string()
            }
        });
        let seat1_kind = req.seat1_kind.unwrap_or_else(|| {
            if self.defaults.model_b.is_some() || self.defaults.model_a.is_some() {
                "v10_mcts".to_string()
            } else {
                "phase_ai:very_hard".to_string()
            }
        });

        let discovered_decks = self.discover_decks();
        let default_deck0 = self
            .defaults
            .deck_a
            .clone()
            .or_else(|| discovered_decks.first().map(|d| d.name.clone()))
            .ok_or_else(|| format!("no decks found under {}", self.decks_dir.display()))?;
        let default_deck1 = self
            .defaults
            .deck_b
            .clone()
            .or_else(|| {
                discovered_decks
                    .get(1)
                    .or_else(|| discovered_decks.first())
                    .map(|d| d.name.clone())
            })
            .unwrap_or_else(|| default_deck0.clone());

        let seat0_deck_spec = req
            .seat0_deck
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_deck0);
        let seat1_deck_spec = req
            .seat1_deck
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_deck1);

        let seat0_model = req
            .seat0_model
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.defaults.model_a.clone());
        let seat1_model = req
            .seat1_model
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.defaults.model_b.clone())
            .or_else(|| self.defaults.model_a.clone());

        let mcts_sims = req.mcts_sims.unwrap_or(self.defaults.mcts_sims);
        let mcts_depth = req.mcts_depth.unwrap_or(self.defaults.mcts_depth);
        let nn_value_weight = req
            .nn_value_weight
            .unwrap_or(self.defaults.nn_value_weight)
            .clamp(0.0, 1.0);
        let step_delay_ms = req.step_delay_ms.unwrap_or(self.defaults.step_delay_ms);
        let open_hands = req.open_hands.unwrap_or(self.defaults.open_hands);
        let paused = req.paused.unwrap_or(false);
        let commander = req.commander.unwrap_or(self.defaults.commander);
        let seed = req.seed.unwrap_or_else(|| rand::rng().random());

        let deck0 = self.load_deck_cached(&seat0_deck_spec).await?;
        let deck1 = self.load_deck_cached(&seat1_deck_spec).await?;

        let driver0 = self
            .resolve_seat_driver(
                &seat0_kind,
                seat0_model.as_deref(),
                mcts_sims,
                mcts_depth,
                nn_value_weight,
            )
            .await?;
        let driver1 = self
            .resolve_seat_driver(
                &seat1_kind,
                seat1_model.as_deref(),
                mcts_sims,
                mcts_depth,
                nn_value_weight,
            )
            .await?;

        let game_code = generate_game_code();
        let display_names = [
            if driver0.is_human() {
                format!("You ({})", deck0.name)
            } else {
                format!("{} [{}]", driver0.label(), deck0.name)
            },
            if driver1.is_human() {
                format!("Player 2 ({})", deck1.name)
            } else {
                format!("{} [{}]", driver1.label(), deck1.name)
            },
        ];

        // Build authoritative phase.rs GameState on a blocking thread (safe stack size).
        let db = Arc::clone(&self.db);
        let d0 = Arc::clone(&deck0);
        let d1 = Arc::clone(&deck1);
        let gc_clone = game_code.clone();
        let names_clone = display_names.clone();
        let (state, ai_session) = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let mut state = build_match_state(&db, &[d0.as_ref(), d1.as_ref()], seed, commander)?;
            install_card_db(&mut state, Arc::clone(&db));
            state.log_player_names = names_clone.to_vec();
            let _ = bind_interaction_authority(&mut state, InteractionSessionId(gc_clone));
            let ai_session = AiSession::arc_from_game(&state);
            Ok((state, ai_session))
        })
        .await
        .map_err(|e| format!("match init task failed: {e}"))??;

        let full_key = FullSessionKey {
            game_code: game_code.clone(),
            generation: 1,
        };
        let human_tokens = [generate_player_token(), generate_player_token()];
        let (cancel_tx, cancel_rx) = watch::channel(false);

        let room = Arc::new(MatchRoom {
            game_code: game_code.clone(),
            full_key,
            spec: MatchSpec {
                mode,
                seat0_kind,
                seat1_kind,
                seat0_deck: deck0.name.clone(),
                seat1_deck: deck1.name.clone(),
                seat0_model,
                seat1_model,
                mcts_sims,
                mcts_depth,
                nn_value_weight,
                seed,
                commander,
            },
            seat_drivers: [driver0, driver1],
            seat_decks: [deck0, deck1],
            display_names,
            human_tokens,
            inner: Mutex::new(RoomInner {
                state,
                history: PublicHistoryTracker::new(),
                state_revision: 1,
                takeback: TakebackLedger::with_turn_rewind(1),
                ai_session,
                rng: ChaCha20Rng::seed_from_u64(seed ^ 0x517C_C1B7_2722_0A95),
                step_delay_ms,
                paused,
                open_hands,
                stopped: false,
                game_over: false,
                winner: None,
                game_over_reason: None,
                actions_taken: 0,
                telemetry_history: Vec::new(),
                telemetry_seq: 0,
                seat_senders: HashMap::new(),
                spectator_senders: Vec::new(),
            }),
            ai_wake: Notify::new(),
            step_budget: AtomicUsize::new(0),
            cancel_tx,
        });

        // Cleanly stop previous active room's AI task so CPU/ONNX isn't wasted.
        let prev_code = self.active_game_code.read().await.clone();
        if let Some(prev) = prev_code {
            if let Some(old_room) = self.rooms.read().await.get(&prev).cloned() {
                old_room.stop_ai_loop();
                let mut old_inner = old_room.inner.lock().await;
                old_inner.stopped = true;
            }
        }

        {
            let mut rooms = self.rooms.write().await;
            // Keep at most the 8 most recent rooms in memory.
            if rooms.len() >= 8 {
                if let Some(oldest_key) = rooms
                    .keys()
                    .find(|k| k.as_str() != game_code.as_str())
                    .cloned()
                {
                    if let Some(removed) = rooms.remove(&oldest_key) {
                        removed.stop_ai_loop();
                    }
                }
            }
            rooms.insert(game_code.clone(), Arc::clone(&room));
        }
        *self.active_game_code.write().await = Some(game_code.clone());

        if spawn_ai_task {
            let app_clone = Arc::clone(self);
            let room_clone = Arc::clone(&room);
            tokio::spawn(async move {
                run_room_ai_loop(app_clone, room_clone, cancel_rx).await;
            });
        }

        Ok(room)
    }

    pub async fn get_room(&self, code: Option<&str>) -> Option<Arc<MatchRoom>> {
        let rooms = self.rooms.read().await;
        if let Some(raw) = code {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Some(r) = rooms.get(trimmed) {
                    return Some(Arc::clone(r));
                }
                let upper = trimmed.to_ascii_uppercase();
                if let Some(r) = rooms.get(&upper) {
                    return Some(Arc::clone(r));
                }
            }
        }
        let active = self.active_game_code.read().await.clone()?;
        rooms.get(&active).cloned()
    }

    pub async fn active_room(&self) -> Option<Arc<MatchRoom>> {
        let active = self.active_game_code.read().await.clone()?;
        self.rooms.read().await.get(&active).cloned()
    }
}

// ---------------------------------------------------------------------------
// Phase.rs Protocol Snapshot Builders (100% parity with phase-server)
// ---------------------------------------------------------------------------

/// Disclose all hand cards for a spectator projection when `open_hands == true`.
///
/// Mirrors `engine::game::visibility::disclose_hidden_hand_identities` strictly on
/// the already-filtered spectator copy:
/// - Restores canonical `Zone::Hand` objects with `display_visible_to_viewer = true`.
/// - Leaves ALL libraries, face-down battlefield objects, and internal resolution
///   frames strictly redacted.
/// - NEVER mutates the authoritative `GameState`.
pub fn disclose_all_hands_for_spectator(raw_state: &GameState, filtered: &mut GameState) {
    let hand_ids: Vec<ObjectId> = filtered
        .players
        .iter()
        .flat_map(|p| p.hand.iter().copied())
        .collect();
    for id in hand_ids {
        let Some(canonical) = raw_state
            .objects
            .get(&id)
            .filter(|obj| obj.zone == Zone::Hand)
        else {
            continue;
        };
        let mut disclosed = canonical.clone();
        disclosed.display_visible_to_viewer = true;
        filtered.objects.insert(id, disclosed);
    }
}

/// Build `ServerMessage::GameStarted` for a seated human player (`PlayerId(0)`).
pub fn build_player_game_started(
    raw_state: &GameState,
    state_revision: u64,
    full_key: &FullSessionKey,
    display_names: &[String],
    player: PlayerId,
    player_token: Option<String>,
    rewind_targets: Vec<RewindOption>,
) -> ServerMessage {
    let (legal_actions, spell_costs, by_object) = legal_actions_full(raw_state);
    let is_actor = server_core::is_acting(raw_state, player);
    let filtered = server_core::filter_state_for_player(raw_state, player);
    let derived = derive_filtered_views(raw_state, &filtered, Some(player));
    let viewer_interaction = derive_viewer_interaction(raw_state, &filtered, player);

    let player_legals = if is_actor {
        with_viewer_actions(raw_state, player, legal_actions.clone())
    } else {
        Vec::new()
    };
    let auto_pass = auto_pass_recommended_for_viewer(raw_state, player, &legal_actions);
    let end_continuous_effect_offers = if is_actor {
        end_continuous_effect_offers(&player_legals)
    } else {
        Vec::new()
    };
    let mana_payment_shortcut_actions = if is_actor {
        mana_payment_shortcut_actions(raw_state, &by_object)
    } else {
        Vec::new()
    };
    let activation_block_reasons = if is_actor {
        activation_block_reasons_for_viewer(raw_state, player)
    } else {
        HashMap::new()
    };
    let opponent_name = opponents(raw_state, player)
        .first()
        .and_then(|opp| display_names.get(opp.0 as usize))
        .filter(|n| !n.is_empty())
        .cloned();

    ServerMessage::GameStarted {
        state_revision,
        state: filtered,
        your_player: player,
        opponent_name,
        player_names: display_names.to_vec(),
        legal_actions: player_legals,
        auto_pass_recommended: auto_pass,
        end_continuous_effect_offers,
        mana_payment_shortcut_actions,
        spell_costs: if is_actor {
            spell_costs
        } else {
            HashMap::new()
        },
        legal_actions_by_object: if is_actor {
            object_action_payloads(&by_object)
        } else {
            HashMap::new()
        },
        activation_block_reasons,
        derived,
        viewer_interaction,
        player_token,
        full_key: Some(full_key.clone()),
        events: Vec::new(),
        rewind_targets,
    }
}

/// Build `ServerMessage::StateUpdate` for a seated human player (`PlayerId(0)`).
#[allow(clippy::too_many_arguments)]
pub fn build_player_state_update(
    raw_state: &GameState,
    state_revision: u64,
    full_key: &FullSessionKey,
    player: PlayerId,
    events: &[GameEvent],
    log_entries: &[GameLogEntry],
    rewind_targets: Vec<RewindOption>,
) -> ServerMessage {
    let (legal_actions, spell_costs, by_object) = legal_actions_full(raw_state);
    let is_actor = server_core::is_acting(raw_state, player);
    let filtered = server_core::filter_state_for_player(raw_state, player);
    let derived = derive_filtered_views(raw_state, &filtered, Some(player));
    let viewer_interaction = derive_viewer_interaction(raw_state, &filtered, player);

    let player_legals = if is_actor {
        with_viewer_actions(raw_state, player, legal_actions.clone())
    } else {
        Vec::new()
    };
    let auto_pass = auto_pass_recommended_for_viewer(raw_state, player, &legal_actions);
    let end_continuous_effect_offers = if is_actor {
        end_continuous_effect_offers(&player_legals)
    } else {
        Vec::new()
    };
    let mana_payment_shortcut_actions = if is_actor {
        mana_payment_shortcut_actions(raw_state, &by_object)
    } else {
        Vec::new()
    };
    let activation_block_reasons = if is_actor {
        activation_block_reasons_for_viewer(raw_state, player)
    } else {
        HashMap::new()
    };

    ServerMessage::StateUpdate {
        full_key: Some(full_key.clone()),
        state_revision,
        state: filtered,
        events: server_core::filter_events_for_player(events, raw_state, player),
        legal_actions: player_legals,
        auto_pass_recommended: auto_pass,
        end_continuous_effect_offers,
        mana_payment_shortcut_actions,
        eliminated_players: raw_state.eliminated_players.clone(),
        log_entries: log_entries.to_vec(),
        spell_costs: if is_actor {
            spell_costs
        } else {
            HashMap::new()
        },
        legal_actions_by_object: if is_actor {
            object_action_payloads(&by_object)
        } else {
            HashMap::new()
        },
        activation_block_reasons,
        derived,
        viewer_interaction,
        rewind_targets,
    }
}

/// Build `ServerMessage::GameStarted` for a read-only spectator (`PlayerId(u8::MAX)`).
///
/// When `open_hands == true`, reveals all players' hands face-up (`display_visible_to_viewer = true`)
/// while keeping all libraries redacted.
pub fn build_spectator_game_started(
    raw_state: &GameState,
    state_revision: u64,
    full_key: Option<&FullSessionKey>,
    display_names: &[String],
    open_hands: bool,
) -> ServerMessage {
    let mut filtered = server_core::filter_state_for_player(raw_state, SPECTATOR_PLAYER_ID);
    if open_hands {
        disclose_all_hands_for_spectator(raw_state, &mut filtered);
    }
    let derived = derive_filtered_views(raw_state, &filtered, None);
    let viewer_interaction = derive_viewer_interaction(raw_state, &filtered, SPECTATOR_PLAYER_ID);

    ServerMessage::GameStarted {
        state_revision,
        state: filtered,
        your_player: SPECTATOR_PLAYER_ID,
        opponent_name: None,
        player_names: display_names.to_vec(),
        legal_actions: Vec::new(),
        auto_pass_recommended: false,
        end_continuous_effect_offers: Vec::new(),
        mana_payment_shortcut_actions: Vec::new(),
        spell_costs: HashMap::new(),
        legal_actions_by_object: HashMap::new(),
        activation_block_reasons: HashMap::new(),
        derived,
        viewer_interaction,
        player_token: None,
        full_key: full_key.cloned(),
        events: Vec::new(),
        rewind_targets: Vec::new(),
    }
}

/// Build `ServerMessage::StateUpdate` for a read-only spectator (`PlayerId(u8::MAX)`).
pub fn build_spectator_state_update(
    raw_state: &GameState,
    state_revision: u64,
    full_key: Option<&FullSessionKey>,
    events: &[GameEvent],
    log_entries: &[GameLogEntry],
    open_hands: bool,
) -> ServerMessage {
    let mut filtered = server_core::filter_state_for_player(raw_state, SPECTATOR_PLAYER_ID);
    if open_hands {
        disclose_all_hands_for_spectator(raw_state, &mut filtered);
    }
    let derived = derive_filtered_views(raw_state, &filtered, None);
    let viewer_interaction = derive_viewer_interaction(raw_state, &filtered, SPECTATOR_PLAYER_ID);

    ServerMessage::StateUpdate {
        full_key: full_key.cloned(),
        state_revision,
        state: filtered,
        events: server_core::filter_events_for_player(events, raw_state, SPECTATOR_PLAYER_ID),
        legal_actions: Vec::new(),
        auto_pass_recommended: false,
        end_continuous_effect_offers: Vec::new(),
        mana_payment_shortcut_actions: Vec::new(),
        eliminated_players: raw_state.eliminated_players.clone(),
        log_entries: log_entries.to_vec(),
        spell_costs: HashMap::new(),
        legal_actions_by_object: HashMap::new(),
        activation_block_reasons: HashMap::new(),
        derived,
        viewer_interaction,
        rewind_targets: Vec::new(),
    }
}

/// Broadcast a fresh `StateUpdate` to every connected human seat and spectator.
fn broadcast_state_update_locked(
    room: &MatchRoom,
    inner: &mut RoomInner,
    events: &[GameEvent],
    log_entries: &[GameLogEntry],
    correlated_target: Option<(u64, CommandId)>,
) {
    let rewind_targets = inner.takeback.rewind_options();

    for (&seat, handles) in &mut inner.seat_senders {
        handles.retain(|h| !h.tx.is_closed());
        if handles.is_empty() {
            continue;
        }
        let msg = build_player_state_update(
            &inner.state,
            inner.state_revision,
            &room.full_key,
            seat,
            events,
            log_entries,
            rewind_targets.clone(),
        );
        for h in handles.iter() {
            let cid = correlated_target.and_then(|(id, c)| (id == h.client_id).then_some(c));
            let _ = h.tx.send(ServerEnvelope::correlated(msg.clone(), cid));
        }
    }

    inner.spectator_senders.retain(|h| !h.tx.is_closed());
    if !inner.spectator_senders.is_empty() {
        let mut msg_with_key: Option<ServerMessage> = None;
        let mut msg_without_key: Option<ServerMessage> = None;
        for spec in &inner.spectator_senders {
            let msg = if spec.include_full_key {
                msg_with_key
                    .get_or_insert_with(|| {
                        build_spectator_state_update(
                            &inner.state,
                            inner.state_revision,
                            Some(&room.full_key),
                            events,
                            log_entries,
                            inner.open_hands,
                        )
                    })
                    .clone()
            } else {
                msg_without_key
                    .get_or_insert_with(|| {
                        build_spectator_state_update(
                            &inner.state,
                            inner.state_revision,
                            None,
                            events,
                            log_entries,
                            inner.open_hands,
                        )
                    })
                    .clone()
            };
            let _ = spec.tx.send(ServerEnvelope::plain(msg));
        }
    }
}

fn broadcast_message_all_locked(inner: &mut RoomInner, msg: ServerMessage) {
    for handles in inner.seat_senders.values_mut() {
        handles.retain(|h| !h.tx.is_closed());
        for h in handles.iter() {
            let _ = h.tx.send(ServerEnvelope::plain(msg.clone()));
        }
    }
    inner.spectator_senders.retain(|h| !h.tx.is_closed());
    for spec in &inner.spectator_senders {
        let _ = spec.tx.send(ServerEnvelope::plain(msg.clone()));
    }
}

// ---------------------------------------------------------------------------
// AI Decision Execution (strictly player-visible observation + live telemetry)
// ---------------------------------------------------------------------------

struct ComputedAiMove {
    action: GameAction,
    candidates: Vec<CandidateAction>,
    chosen_idx: Option<usize>,
    scores: Vec<f32>,
    contract: Option<AiDecisionContract>,
    telemetry: AiDecisionTelemetry,
}

#[allow(clippy::too_many_arguments)]
fn compute_ai_decision(
    state: &GameState,
    history: &PublicHistoryTracker,
    semantic_owner: PlayerId,
    actor: PlayerId,
    driver: &SeatDriver,
    seat_deck_profiles: &[[f32; DECK_DIM]; 2],
    oracle: Option<&OracleTextTable>,
    ai_session: &Arc<AiSession>,
    game_code: &str,
    player_name: &str,
    seq: u64,
    rng_seed: u64,
) -> Option<ComputedAiMove> {
    let t0 = Instant::now();
    let owner_seat = (semantic_owner.0 as usize).min(1);
    let actor_seat = (actor.0 as usize).min(1);
    let mut rng = ChaCha20Rng::seed_from_u64(rng_seed);

    match driver {
        SeatDriver::Human { .. } => None,

        SeatDriver::PhaseAi { difficulty, label } => {
            let num_players = state.players.len().max(2) as u8;
            let ai_cfg = create_config_for_players(*difficulty, Platform::Native, num_players);
            let contract = AiDecisionContract::issue(state, semantic_owner);
            let chosen_action = choose_action_with_issued_contract(
                state,
                &ai_cfg,
                &mut rng,
                ai_session,
                &contract,
            )
            .or_else(|| fallback_action(state, &ai_cfg, &contract))?;

            let weights = EvalWeightSet::learned();
            let w = weights.for_turn(state.turn_number);
            let raw_self = evaluate_state(state, semantic_owner, w) as f32;
            let other_id = PlayerId(1 - (owner_seat as u8).min(1));
            let raw_opp = evaluate_state(state, other_id, w) as f32;
            // `phase_ai::eval::evaluate_state` adds non-zero-sum per-player offsets
            // (e.g. `mana_development_offset = +7.5 * min(own_sources, 12)` up to +90.0).
            // Symmetrizing `(raw_self - raw_opp) * 0.5` preserves all `(self - opp)` terms
            // identically while turning per-player offsets into true zero-sum differentials.
            let raw_eval = if raw_self.is_finite() && raw_opp.is_finite() {
                0.5 * (raw_self - raw_opp)
            } else if raw_self.is_finite() {
                raw_self
            } else {
                0.0
            };
            let value = if raw_eval.is_finite() {
                (raw_eval / 25.0).tanh().clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let seat_win_probs = abs_win_probs_2p(owner_seat, value, None);
            let chosen_desc = describe_action(state, &chosen_action);

            let mut top_actions = Vec::new();
            top_actions.push(ActionTelemetry {
                desc: chosen_desc.clone(),
                prior_prob: 1.0,
                mcts_prob: 1.0,
                q_value: value,
                chosen: true,
            });
            for cand in contract.candidates.iter().take(7) {
                if cand.action != chosen_action {
                    top_actions.push(ActionTelemetry {
                        desc: describe_action(state, &cand.action),
                        prior_prob: 0.0,
                        mcts_prob: 0.0,
                        q_value: value,
                        chosen: false,
                    });
                }
            }

            let telemetry = AiDecisionTelemetry {
                seq,
                game_code: game_code.to_string(),
                turn: state.turn_number,
                phase: format!("{:?}", state.phase),
                seat: actor_seat,
                player_name: player_name.to_string(),
                driver: label.clone(),
                surface: waiting_for_surface(&state.waiting_for).to_string(),
                value,
                seat_win_probs,
                sims_done: 0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                chosen_desc,
                top_actions,
            };

            Some(ComputedAiMove {
                action: chosen_action,
                candidates: contract.candidates.clone(),
                chosen_idx: None,
                scores: Vec::new(),
                contract: Some(contract),
                telemetry,
            })
        }

        SeatDriver::V10Searchless {
            evaluator,
            temp,
            greedy,
            label,
        } => {
            let candidates = enhanced_candidate_actions(state, semantic_owner);
            if candidates.is_empty() {
                let num_players = state.players.len().max(2) as u8;
                let ai_cfg =
                    create_config_for_players(AiDifficulty::Medium, Platform::Native, num_players);
                let contract = AiDecisionContract::issue(state, semantic_owner);
                let action = fallback_action(state, &ai_cfg, &contract)?;
                let desc = describe_action(state, &action);
                return Some(ComputedAiMove {
                    action,
                    candidates: contract.candidates.clone(),
                    chosen_idx: None,
                    scores: Vec::new(),
                    contract: Some(contract),
                    telemetry: AiDecisionTelemetry {
                        seq,
                        game_code: game_code.to_string(),
                        turn: state.turn_number,
                        phase: format!("{:?}", state.phase),
                        seat: actor_seat,
                        player_name: player_name.to_string(),
                        driver: label.clone(),
                        surface: waiting_for_surface(&state.waiting_for).to_string(),
                        value: 0.0,
                        seat_win_probs: [0.5, 0.5, 0.0, 0.0],
                        sims_done: 0,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        chosen_desc: desc.clone(),
                        top_actions: vec![ActionTelemetry {
                            desc,
                            prior_prob: 1.0,
                            mcts_prob: 1.0,
                            q_value: 0.0,
                            chosen: true,
                        }],
                    },
                });
            }

            // Strictly player-visible observation (NEVER leaks opponents' hidden hands/library).
            let enc_state = encode_state_with_history(
                state,
                semantic_owner,
                &seat_deck_profiles[owner_seat],
                oracle,
                Some(history),
            );
            let enc_actions = encode_actions(state, semantic_owner, &enc_state, &candidates);
            let eval_out = evaluator.evaluate(&enc_state, &enc_actions);
            let value = if eval_out.value.is_finite() {
                eval_out.value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let probs = if eval_out.probs.len() == candidates.len() {
                eval_out.probs.clone()
            } else {
                softmax_with_temp(&eval_out.logits, 1.0)
            };

            let chosen_idx = if candidates.len() == 1 {
                0
            } else if *greedy || *temp <= 1e-4 {
                argmax_f32(&eval_out.logits)
            } else {
                let sample_p = softmax_with_temp(&eval_out.logits, *temp);
                sample_categorical(&sample_p, &mut rng)
            };

            let q_vals = vec![value; candidates.len()];
            let top_actions = build_top_actions(state, &candidates, &probs, &probs, &q_vals, chosen_idx);
            let chosen_desc = describe_action(state, &candidates[chosen_idx].action);
            let seat_win_probs =
                abs_win_probs_2p(owner_seat, value, Some(&eval_out.seat_win_probs));

            let telemetry = AiDecisionTelemetry {
                seq,
                game_code: game_code.to_string(),
                turn: state.turn_number,
                phase: format!("{:?}", state.phase),
                seat: actor_seat,
                player_name: player_name.to_string(),
                driver: label.clone(),
                surface: enc_actions.surface.to_string(),
                value,
                seat_win_probs,
                sims_done: 0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                chosen_desc,
                top_actions,
            };

            Some(ComputedAiMove {
                action: candidates[chosen_idx].action.clone(),
                candidates,
                chosen_idx: Some(chosen_idx),
                scores: probs,
                contract: None,
                telemetry,
            })
        }

        SeatDriver::V10Mcts {
            evaluator,
            mcts_config,
            label,
        } => {
            let candidates = enhanced_candidate_actions(state, semantic_owner);
            if candidates.is_empty() {
                let num_players = state.players.len().max(2) as u8;
                let ai_cfg =
                    create_config_for_players(AiDifficulty::Medium, Platform::Native, num_players);
                let contract = AiDecisionContract::issue(state, semantic_owner);
                let action = fallback_action(state, &ai_cfg, &contract)?;
                let desc = describe_action(state, &action);
                return Some(ComputedAiMove {
                    action,
                    candidates: contract.candidates.clone(),
                    chosen_idx: None,
                    scores: Vec::new(),
                    contract: Some(contract),
                    telemetry: AiDecisionTelemetry {
                        seq,
                        game_code: game_code.to_string(),
                        turn: state.turn_number,
                        phase: format!("{:?}", state.phase),
                        seat: actor_seat,
                        player_name: player_name.to_string(),
                        driver: label.clone(),
                        surface: waiting_for_surface(&state.waiting_for).to_string(),
                        value: 0.0,
                        seat_win_probs: [0.5, 0.5, 0.0, 0.0],
                        sims_done: 0,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        chosen_desc: desc.clone(),
                        top_actions: vec![ActionTelemetry {
                            desc,
                            prior_prob: 1.0,
                            mcts_prob: 1.0,
                            q_value: 0.0,
                            chosen: true,
                        }],
                    },
                });
            }

            // Strictly player-visible root encoding; MCTS determinizes opponents inside `run_gumbel_mcts_with_history`.
            let enc_state = encode_state_with_history(
                state,
                semantic_owner,
                &seat_deck_profiles[owner_seat],
                oracle,
                Some(history),
            );
            let enc_actions = encode_actions(state, semantic_owner, &enc_state, &candidates);
            let surface = enc_actions.surface;
            let root_eval = evaluator.evaluate(&enc_state, &enc_actions);

            let (chosen_idx, prior_pi, mcts_pi, q_vals, value, seat_probs_raw, sims_done) =
                if candidates.len() >= 2
                    && mcts_config.num_sims > 0
                    && should_search_surface_for_state(surface, &state.waiting_for, candidates.len())
                {
                    let res = run_gumbel_mcts_with_history(
                        state,
                        semantic_owner,
                        actor,
                        &candidates,
                        seat_deck_profiles,
                        oracle,
                        Some(history),
                        evaluator.as_ref(),
                        mcts_config,
                        rng_seed,
                        Some(root_eval),
                    );
                    (
                        res.chosen,
                        res.prior_pi,
                        res.mcts_pi,
                        res.action_q_values,
                        res.root_value,
                        res.seat_win_probs,
                        res.sims_done,
                    )
                } else {
                    let v = if root_eval.value.is_finite() {
                        root_eval.value.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    let probs = if root_eval.probs.len() == candidates.len() {
                        root_eval.probs.clone()
                    } else {
                        softmax_with_temp(&root_eval.logits, 1.0)
                    };
                    let idx = if candidates.len() == 1 {
                        0
                    } else {
                        argmax_f32(&root_eval.logits)
                    };
                    let qv = vec![v; candidates.len()];
                    (
                        idx,
                        probs.clone(),
                        probs,
                        qv,
                        v,
                        root_eval.seat_win_probs,
                        0,
                    )
                };

            let top_actions =
                build_top_actions(state, &candidates, &prior_pi, &mcts_pi, &q_vals, chosen_idx);
            let chosen_desc = describe_action(state, &candidates[chosen_idx].action);
            let seat_win_probs = abs_win_probs_2p(owner_seat, value, Some(&seat_probs_raw));

            let telemetry = AiDecisionTelemetry {
                seq,
                game_code: game_code.to_string(),
                turn: state.turn_number,
                phase: format!("{:?}", state.phase),
                seat: actor_seat,
                player_name: player_name.to_string(),
                driver: label.clone(),
                surface: surface.to_string(),
                value,
                seat_win_probs,
                sims_done,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                chosen_desc,
                top_actions,
            };

            Some(ComputedAiMove {
                action: candidates[chosen_idx].action.clone(),
                candidates,
                chosen_idx: Some(chosen_idx),
                scores: mcts_pi,
                contract: None,
                telemetry,
            })
        }
    }
}

/// Execute exactly ONE AI step on `room` if an AI seat is currently eligible to act.
///
/// Returns `Ok(Some(telemetry))` when an AI action was applied, `Ok(None)` when the
/// room is waiting on a Human seat or is already finished.
pub async fn step_ai_once(
    app: &Arc<AppState>,
    room: &Arc<MatchRoom>,
) -> Result<Option<AiDecisionTelemetry>, String> {
    // Snapshot state + public history under short lock; drop lock before blocking AI inference / MCTS.
    let (
        state_snap,
        history_snap,
        rev_before,
        semantic_owner,
        actor,
        driver,
        ai_session,
        seq,
        rng_seed,
        player_name,
    ) = {
        let mut inner_guard = room.inner.lock().await;
        let inner = &mut *inner_guard;
        if inner.stopped || inner.game_over {
            return Ok(None);
        }

        // Settle physical contests headlessly if one occurs.
        if matches!(inner.state.waiting_for, WaitingFor::PhysicalContest { .. }) {
            let all_players: HashSet<PlayerId> = (0..inner.state.players.len())
                .map(|i| PlayerId(i as u8))
                .collect();
            let settled = settle_headless_contest(&mut inner.state, &all_players, &mut inner.rng);
            if settled {
                inner.state_revision += 1;
                broadcast_state_update_locked(room, inner, &[], &[], None);
            }
            return Ok(None);
        }

        if let WaitingFor::GameOver { winner } = inner.state.waiting_for {
            finalize_game_over_locked(app, room, inner, winner, "Game over".to_string());
            return Ok(None);
        }

        let Some((semantic_owner, actor)) = next_decision_binding(&inner.state) else {
            return Ok(None);
        };
        let actor_seat = actor.0 as usize;
        if actor_seat >= room.seat_drivers.len() || room.seat_drivers[actor_seat].is_human() {
            return Ok(None);
        }

        let rng_seed: u64 = inner.rng.random();
        let next_seq = inner.telemetry_seq + 1;
        let pname = room
            .display_names
            .get(actor_seat)
            .cloned()
            .unwrap_or_else(|| format!("Seat {actor_seat}"));

        (
            inner.state.clone(),
            inner.history.clone(),
            inner.state_revision,
            semantic_owner,
            actor,
            room.seat_drivers[actor_seat].clone(),
            Arc::clone(&inner.ai_session),
            next_seq,
            rng_seed,
            pname,
        )
    };

    let deck_profiles = [
        room.seat_decks[0].deck_profile,
        room.seat_decks[1].deck_profile,
    ];
    let oracle = Arc::clone(&app.oracle);
    let game_code = room.game_code.clone();

    let computed = tokio::task::spawn_blocking(move || {
        compute_ai_decision(
            &state_snap,
            &history_snap,
            semantic_owner,
            actor,
            &driver,
            &deck_profiles,
            oracle.as_ref().as_ref(),
            &ai_session,
            &game_code,
            &player_name,
            seq,
            rng_seed,
        )
    })
    .await
    .map_err(|e| format!("AI decision task panicked: {e}"))?;

    let Some(mut mv) = computed else {
        return Ok(None);
    };

    // Re-acquire lock, verify state revision hasn't shifted (e.g. takeback/stop), apply & broadcast.
    let (telemetry, status_after, game_over_info) = {
        let mut inner = room.inner.lock().await;
        if inner.stopped || inner.game_over || inner.state_revision != rev_before {
            return Ok(None);
        }

        inner.state.log_player_names = room.display_names.to_vec();
        let inner_ref = &mut *inner;
        let applied_res = apply_ai_move_with_fallback(
            &mut inner_ref.state,
            &mut inner_ref.history,
            actor,
            semantic_owner,
            &mv.action,
            &mv.candidates,
            mv.chosen_idx,
            &mv.scores,
            mv.contract.as_ref(),
        )?;

        let (applied_action_desc, events, log_entries) = applied_res;
        if let Some(desc) = applied_action_desc {
            mv.telemetry.chosen_desc = desc;
        }
        let post_state = inner.state.clone();
        inner.takeback.observe_transition(&events, &post_state);
        inner.actions_taken += 1;
        inner.state_revision += 1;
        inner.telemetry_seq = seq;

        if inner.telemetry_history.len() >= MAX_TELEMETRY_HISTORY {
            let drain = inner.telemetry_history.len() + 1 - MAX_TELEMETRY_HISTORY;
            inner.telemetry_history.drain(0..drain);
        }
        inner.telemetry_history.push(mv.telemetry.clone());

        broadcast_state_update_locked(room, &mut inner, &events, &log_entries, None);

        let mut over_info = None;
        if let WaitingFor::GameOver { winner } = inner.state.waiting_for {
            let reason = match winner {
                Some(w) => format!(
                    "{} wins!",
                    room.display_names
                        .get(w.0 as usize)
                        .map(String::as_str)
                        .unwrap_or("Player")
                ),
                None => "Draw".to_string(),
            };
            finalize_game_over_locked(app, room, &mut inner, winner, reason.clone());
            over_info = Some((winner, reason));
        }

        (mv.telemetry, room.status_from_inner(&inner), over_info)
    };

    let _ = app.sse_tx.send(SseEvent::Telemetry(telemetry.clone()));
    let _ = app.sse_tx.send(SseEvent::Status(status_after));
    if let Some((winner, reason)) = game_over_info {
        let winner_idx = winner.map(|w| w.0 as usize);
        let winner_name = winner_idx.and_then(|i| room.display_names.get(i).cloned());
        let _ = app.sse_tx.send(SseEvent::GameOver {
            game_code: room.game_code.clone(),
            winner: winner_idx,
            winner_name,
            reason,
        });
    }

    Ok(Some(telemetry))
}

#[allow(clippy::too_many_arguments)]
fn apply_ai_move_with_fallback(
    state: &mut GameState,
    history: &mut PublicHistoryTracker,
    actor: PlayerId,
    semantic_owner: PlayerId,
    action: &GameAction,
    candidates: &[CandidateAction],
    chosen_idx: Option<usize>,
    scores: &[f32],
    contract: Option<&AiDecisionContract>,
) -> Result<(Option<String>, Vec<GameEvent>, Vec<GameLogEntry>), String> {
    let pending_primary = PublicHistoryTracker::prepare_action(state, semantic_owner, action);
    if let Some(c) = contract {
        let is_stack_recheck_pass = verified_ai_stack_pass_player(state, action).is_some();
        let res = if is_stack_recheck_pass && c.permits(state, actor, action) {
            apply_verified_ai_priority_pass(state, actor, c, action.clone())
        } else {
            apply_interaction(state, actor, semantic_owner, action.clone())
        };
        if let Ok(ok) = res {
            if let Some(ph) = pending_primary {
                history.finish_action(ph, state);
            }
            return Ok((None, ok.events, ok.log_entries));
        }
    } else if let Ok(ok) = apply_interaction(state, actor, semantic_owner, action.clone()) {
        if let Some(ph) = pending_primary {
            history.finish_action(ph, state);
        }
        return Ok((None, ok.events, ok.log_entries));
    }

    // Ranked fallback across remaining legal candidates.
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| Some(i) != chosen_idx)
        .collect();
    order.sort_by(|&a, &b| {
        let sa = scores.get(a).copied().unwrap_or(f32::NEG_INFINITY);
        let sb = scores.get(b).copied().unwrap_or(f32::NEG_INFINITY);
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    for idx in order {
        let desc = describe_action(state, &candidates[idx].action);
        let pending_fb =
            PublicHistoryTracker::prepare_action(state, semantic_owner, &candidates[idx].action);
        if let Ok(ok) = apply_interaction(
            state,
            actor,
            semantic_owner,
            candidates[idx].action.clone(),
        ) {
            if let Some(ph) = pending_fb {
                history.finish_action(ph, state);
            }
            return Ok((Some(desc), ok.events, ok.log_entries));
        }
    }
    Err("all legal AI candidates rejected by engine".to_string())
}

fn finalize_game_over_locked(
    _app: &Arc<AppState>,
    room: &MatchRoom,
    inner: &mut RoomInner,
    winner: Option<PlayerId>,
    reason: String,
) {
    if inner.game_over {
        return;
    }
    inner.game_over = true;
    inner.winner = winner;
    inner.game_over_reason = Some(reason.clone());
    broadcast_message_all_locked(
        inner,
        ServerMessage::GameOver {
            winner,
            reason,
            ranked_result: None,
        },
    );
    room.stop_ai_loop();
}

/// Background AI driver loop per [`MatchRoom`]. Respects `paused`, `step_budget`,
/// `step_delay_ms`, and clean cancellation via `cancel_rx`.
async fn run_room_ai_loop(
    app: Arc<AppState>,
    room: Arc<MatchRoom>,
    mut cancel_rx: watch::Receiver<bool>,
) {
    loop {
        if *cancel_rx.borrow() {
            break;
        }

        let (should_wait, delay_ms, is_step_once) = {
            let inner = room.inner.lock().await;
            if inner.stopped || inner.game_over {
                break;
            }
            if matches!(inner.state.waiting_for, WaitingFor::GameOver { .. }) {
                (false, 0, false)
            } else if matches!(inner.state.waiting_for, WaitingFor::PhysicalContest { .. }) {
                (false, 0, false)
            } else if let Some((_, actor)) = next_decision_binding(&inner.state) {
                let actor_seat = actor.0 as usize;
                if actor_seat >= room.seat_drivers.len() || room.seat_drivers[actor_seat].is_human()
                {
                    (true, 0, false)
                } else if inner.paused {
                    let stepped = try_decrement_step_budget(&room.step_budget);
                    if stepped {
                        (false, 0, true)
                    } else {
                        (true, 0, false)
                    }
                } else {
                    (false, inner.step_delay_ms, false)
                }
            } else {
                (true, 0, false)
            }
        };

        if should_wait {
            tokio::select! {
                _ = room.ai_wake.notified() => continue,
                _ = cancel_rx.changed() => break,
            }
        }

        let step_start = Instant::now();
        match step_ai_once(&app, &room).await {
            Ok(Some(_)) => {
                if !is_step_once && delay_ms > 0 {
                    let spent = step_start.elapsed().as_millis() as u64;
                    let remain = delay_ms.saturating_sub(spent);
                    if remain > 0 {
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_millis(remain)) => {},
                            _ = cancel_rx.changed() => break,
                        }
                    }
                }
            }
            Ok(None) => {
                // Yield or wait for next wake signal.
                tokio::select! {
                    _ = room.ai_wake.notified() => {},
                    _ = tokio::time::sleep(Duration::from_millis(25)) => {},
                    _ = cancel_rx.changed() => break,
                }
            }
            Err(err) => {
                eprintln!("[phase-az serve] AI step error in {}: {err}", room.game_code);
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(250)) => {},
                    _ = cancel_rx.changed() => break,
                }
            }
        }
    }
}

fn try_decrement_step_budget(budget: &AtomicUsize) -> bool {
    let mut cur = budget.load(Ordering::Acquire);
    while cur > 0 {
        match budget.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
    false
}

// ---------------------------------------------------------------------------
// WebSocket Protocol Handler (`/ws`)
// ---------------------------------------------------------------------------

struct WsIdentity {
    client_id: u64,
    hello_received: bool,
    game_code: Option<String>,
    player_id: Option<PlayerId>,
    is_spectator: bool,
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    Query(query): Query<WsQuery>,
    State(app): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_connection(socket, app, query.code))
}

async fn handle_ws_connection(socket: WebSocket, app: Arc<AppState>, query_code: Option<String>) {
    let client_id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
    let (mut ws_sink, mut ws_stream) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ServerEnvelope>();

    // Writer task drains `out_rx` as plain UTF-8 JSON text frames.
    let writer_task = tokio::spawn(async move {
        while let Some(env) = out_rx.recv().await {
            let Ok(text) = serde_json::to_string(&env) else {
                continue;
            };
            if ws_sink.send(Message::Text(text.into())).await.is_err() {
                break;
            }
        }
    });

    // Immediately send unprompted ServerHello (required by `openPhaseSocket.ts`).
    let _ = out_tx.send(ServerEnvelope::plain(build_server_hello()));

    let mut identity = WsIdentity {
        client_id,
        hello_received: false,
        game_code: None,
        player_id: None,
        is_spectator: false,
    };

    while let Some(Ok(frame)) = ws_stream.next().await {
        let text = match frame {
            Message::Text(t) => t.to_string(),
            Message::Binary(b) => match decode_binary_envelope(&b, MAX_WS_PAYLOAD_BYTES) {
                Ok(t) => t,
                Err(err) => {
                    let _ = out_tx.send(ServerEnvelope::plain(ServerMessage::error(err)));
                    continue;
                }
            },
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => continue,
        };

        let fallback_code = app.active_game_code.read().await.clone();
        let (msg, command_id, spectator_had_explicit_code) = match decode_client_frame(
            &text,
            query_code.as_deref(),
            fallback_code.as_deref(),
        ) {
            Ok(parsed) => parsed,
            Err(err) => {
                let _ = out_tx.send(ServerEnvelope::plain(ServerMessage::error(format!(
                    "Invalid client message: {err}"
                ))));
                continue;
            }
        };

        dispatch_ws_message(
            &app,
            &mut identity,
            &out_tx,
            msg,
            command_id,
            spectator_had_explicit_code,
        )
        .await;
    }

    // Cleanup registered sender on disconnect.
    if let Some(code) = identity.game_code.as_deref() {
        if let Some(room) = app.get_room(Some(code)).await {
            let mut inner = room.inner.lock().await;
            if let Some(pid) = identity.player_id {
                if let Some(list) = inner.seat_senders.get_mut(&pid) {
                    list.retain(|h| h.client_id != client_id);
                }
            }
            if identity.is_spectator {
                inner
                    .spectator_senders
                    .retain(|h| h.client_id != client_id);
            }
        }
    }

    drop(out_tx);
    let _ = writer_task.await;
}

/// Decode a JSON client frame, with a targeted workaround for the upstream
/// `phase.rs` v0.144.0 `GameProvider.tsx` line 1661 bug where `mode=spectate`
/// omits `game_code` inside `SpectatorJoin`.
pub fn decode_client_frame(
    text: &str,
    query_code: Option<&str>,
    fallback_code: Option<&str>,
) -> Result<(ClientMessage, Option<CommandId>, bool), String> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(text) {
        if val.get("type").and_then(|v| v.as_str()) == Some("SpectatorJoin") {
            let explicit_code = val
                .get("data")
                .and_then(|d| d.get("game_code"))
                .and_then(|c| c.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if let Some(code) = explicit_code {
                return Ok((
                    ClientMessage::SpectatorJoin {
                        game_code: code.to_string(),
                    },
                    None,
                    true,
                ));
            }
            let resolved = query_code
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| fallback_code.map(str::trim).filter(|s| !s.is_empty()))
                .unwrap_or("")
                .to_string();
            return Ok((
                ClientMessage::SpectatorJoin {
                    game_code: resolved,
                },
                None,
                false,
            ));
        }
    }

    let env: ClientEnvelope =
        serde_json::from_str(text).map_err(|e| format!("JSON parse error: {e}"))?;
    let cid = match env.message {
        ClientMessage::Action { .. } | ClientMessage::Interaction { .. } => env.command_id,
        _ => None,
    };
    Ok((env.message, cid, true))
}

fn decode_binary_envelope(bytes: &[u8], max_json_bytes: usize) -> Result<String, String> {
    let (&fmt, payload) = bytes
        .split_first()
        .ok_or_else(|| "empty binary envelope".to_string())?;
    let decoded = match fmt {
        FORMAT_RAW => payload.to_vec(),
        FORMAT_GZIP => {
            let mut out = Vec::new();
            GzDecoder::new(payload)
                .take((max_json_bytes + 1) as u64)
                .read_to_end(&mut out)
                .map_err(|e| format!("invalid gzip envelope: {e}"))?;
            out
        }
        other => return Err(format!("unknown binary envelope format: {other:#04x}")),
    };
    if decoded.len() > max_json_bytes {
        return Err("decompressed WebSocket frame exceeds limit".to_string());
    }
    String::from_utf8(decoded).map_err(|e| format!("binary envelope is not UTF-8: {e}"))
}

async fn dispatch_ws_message(
    app: &Arc<AppState>,
    identity: &mut WsIdentity,
    tx: &mpsc::UnboundedSender<ServerEnvelope>,
    msg: ClientMessage,
    command_id: Option<CommandId>,
    spectator_had_explicit_code: bool,
) {
    match msg {
        ClientMessage::Ping { timestamp } => {
            let _ = tx.send(ServerEnvelope::plain(ServerMessage::Pong { timestamp }));
        }

        ClientMessage::ClientHello {
            protocol_version, ..
        } => {
            if protocol_version != PROTOCOL_VERSION {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::error(format!(
                    "Protocol version mismatch: client={protocol_version}, server={PROTOCOL_VERSION}"
                ))));
                return;
            }
            identity.hello_received = true;
        }

        ClientMessage::LookupJoinTarget { game_code, .. } => {
            let Some(room) = app.get_room(Some(&game_code)).await else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::error(format!(
                    "Game '{game_code}' not found"
                ))));
                return;
            };
            let inner = room.inner.lock().await;
            let _ = tx.send(ServerEnvelope::plain(ServerMessage::JoinTargetInfo {
                game_code: room.game_code.clone(),
                is_p2p: false,
                format_config: Some(inner.state.format_config.clone()),
                match_config: MatchConfig::default(),
                player_count: inner.state.players.len() as u8,
                filled_seats: 1,
                reservation_token: None,
                reservation_expires_at_ms: None,
                draft_metadata: None,
            }));
        }

        ClientMessage::JoinGameWithPassword { game_code, .. }
        | ClientMessage::JoinGame { game_code, .. } => {
            let Some(room) = app.get_room(Some(&game_code)).await else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::error(format!(
                    "Game '{game_code}' not found"
                ))));
                return;
            };

            // Determine seat to bind: if Seat 0 is Human, bind Seat 0; else if Seat 1 is Human, bind Seat 1;
            // else attach as spectator so opening a join link on an AI-vs-AI room still works cleanly.
            let human_seat = if room.seat_drivers[0].is_human() {
                Some(PlayerId(0))
            } else if room.seat_drivers[1].is_human() {
                Some(PlayerId(1))
            } else {
                None
            };

            if let Some(seat) = human_seat {
                let token = room.human_tokens[seat.0 as usize].clone();
                let mut inner = room.inner.lock().await;
                inner
                    .seat_senders
                    .entry(seat)
                    .or_default()
                    .push(WsClientHandle {
                        client_id: identity.client_id,
                        tx: tx.clone(),
                    });

                let attached = ServerMessage::SessionAttached {
                    game_code: room.game_code.clone(),
                    player_id: seat,
                    player_token: token.clone(),
                    full_key: Some(room.full_key.clone()),
                };
                let started = build_player_game_started(
                    &inner.state,
                    inner.state_revision,
                    &room.full_key,
                    &room.display_names,
                    seat,
                    Some(token),
                    inner.takeback.rewind_options(),
                );
                let _ = tx.send(ServerEnvelope::plain(attached));
                let _ = tx.send(ServerEnvelope::plain(started));
                if inner.game_over {
                    let _ = tx.send(ServerEnvelope::plain(ServerMessage::GameOver {
                        winner: inner.winner,
                        reason: inner
                            .game_over_reason
                            .clone()
                            .unwrap_or_else(|| "Game over".to_string()),
                        ranked_result: None,
                    }));
                }

                identity.game_code = Some(room.game_code.clone());
                identity.player_id = Some(seat);
                identity.is_spectator = false;
                room.ai_wake.notify_one();
            } else {
                attach_spectator(&room, identity, tx, true).await;
            }
        }

        ClientMessage::Reconnect {
            game_code,
            player_token,
            ..
        } => {
            let Some(room) = app.get_room(Some(&game_code)).await else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::error(format!(
                    "Game '{game_code}' not found"
                ))));
                return;
            };
            let seat = if room.human_tokens[0] == player_token {
                PlayerId(0)
            } else if room.human_tokens[1] == player_token {
                PlayerId(1)
            } else if room.seat_drivers[0].is_human() {
                PlayerId(0)
            } else {
                PlayerId(1)
            };

            let mut inner = room.inner.lock().await;
            inner
                .seat_senders
                .entry(seat)
                .or_default()
                .push(WsClientHandle {
                    client_id: identity.client_id,
                    tx: tx.clone(),
                });
            let started = build_player_game_started(
                &inner.state,
                inner.state_revision,
                &room.full_key,
                &room.display_names,
                seat,
                None,
                inner.takeback.rewind_options(),
            );
            let _ = tx.send(ServerEnvelope::plain(started));
            if inner.game_over {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::GameOver {
                    winner: inner.winner,
                    reason: inner
                        .game_over_reason
                        .clone()
                        .unwrap_or_else(|| "Game over".to_string()),
                    ranked_result: None,
                }));
            }
            identity.game_code = Some(room.game_code.clone());
            identity.player_id = Some(seat);
            identity.is_spectator = false;
            room.ai_wake.notify_one();
        }

        ClientMessage::SpectatorJoin { game_code } => {
            let code_opt = if game_code.trim().is_empty() {
                None
            } else {
                Some(game_code.as_str())
            };
            let Some(room) = app.get_room(code_opt).await else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::error(
                    "No active game to spectate".to_string(),
                )));
                return;
            };
            attach_spectator(&room, identity, tx, spectator_had_explicit_code).await;
        }

        ClientMessage::Action { action } => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::correlated(
                    ServerMessage::ActionFailed {
                        message: "Not seated in a game".to_string(),
                    },
                    command_id,
                ));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                let _ = tx.send(ServerEnvelope::correlated(
                    ServerMessage::ActionFailed {
                        message: "Game session is no longer active".to_string(),
                    },
                    command_id,
                ));
                return;
            };

            let (status_opt, over_info) = {
                let mut inner_guard = room.inner.lock().await;
                let inner = &mut *inner_guard;
                let capture = TakebackLedger::capture(&inner.state, Some(&action));
                let pending_h = PublicHistoryTracker::prepare_action(&inner.state, player, &action);
                inner.state.log_player_names = room.display_names.to_vec();
                match apply_with_rejection(&mut inner.state, player, action.clone()) {
                    Err(rejection) => {
                        let _ = tx.send(ServerEnvelope::correlated(
                            ServerMessage::ActionRejected { rejection },
                            command_id,
                        ));
                        (None, None)
                    }
                    Ok(result) => {
                        if let Some(ph) = pending_h {
                            inner.history.finish_action(ph, &inner.state);
                        }
                        let ai_seats = room.ai_seat_ids();
                        let _ = inner.takeback.record_human_action(
                            &mut inner.state,
                            player,
                            capture,
                            &action,
                            &result,
                            &ai_seats,
                        );
                        inner.actions_taken += 1;
                        inner.state_revision += 1;

                        broadcast_state_update_locked(
                            &room,
                            inner,
                            &result.events,
                            &result.log_entries,
                            command_id.map(|c| (identity.client_id, c)),
                        );

                        let mut over = None;
                        if let WaitingFor::GameOver { winner } = inner.state.waiting_for {
                            let reason = match winner {
                                Some(w) => format!(
                                    "{} wins!",
                                    room.display_names
                                        .get(w.0 as usize)
                                        .map(String::as_str)
                                        .unwrap_or("Player")
                                ),
                                None => "Draw".to_string(),
                            };
                            finalize_game_over_locked(app, &room, inner, winner, reason.clone());
                            over = Some((winner, reason));
                        }
                        (Some(room.status_from_inner(inner)), over)
                    }
                }
            };

            if let Some(status) = status_opt {
                let _ = app.sse_tx.send(SseEvent::Status(status));
                if let Some((winner, reason)) = over_info {
                    let winner_idx = winner.map(|w| w.0 as usize);
                    let winner_name = winner_idx.and_then(|i| room.display_names.get(i).cloned());
                    let _ = app.sse_tx.send(SseEvent::GameOver {
                        game_code: room.game_code.clone(),
                        winner: winner_idx,
                        winner_name,
                        reason,
                    });
                } else {
                    room.ai_wake.notify_one();
                }
            }
        }

        ClientMessage::Interaction { submission } => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::correlated(
                    ServerMessage::ActionFailed {
                        message: "Not seated in a game".to_string(),
                    },
                    command_id,
                ));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                let _ = tx.send(ServerEnvelope::correlated(
                    ServerMessage::ActionFailed {
                        message: "Game session is no longer active".to_string(),
                    },
                    command_id,
                ));
                return;
            };

            let (status_opt, over_info) = {
                let mut inner_guard = room.inner.lock().await;
                let inner = &mut *inner_guard;
                let capture = TakebackLedger::capture(&inner.state, None);
                inner.state.log_player_names = room.display_names.to_vec();
                match submit_interaction_with_rejection(&mut inner.state, player, submission) {
                    Err(rejection) => {
                        let _ = tx.send(ServerEnvelope::correlated(
                            ServerMessage::ActionRejected { rejection },
                            command_id,
                        ));
                        (None, None)
                    }
                    Ok(applied) => {
                        let ai_seats = room.ai_seat_ids();
                        let _ = inner.takeback.record_human_action(
                            &mut inner.state,
                            player,
                            capture,
                            &applied.action,
                            &applied.result,
                            &ai_seats,
                        );
                        inner.actions_taken += 1;
                        inner.state_revision += 1;

                        broadcast_state_update_locked(
                            &room,
                            inner,
                            &applied.result.events,
                            &applied.result.log_entries,
                            command_id.map(|c| (identity.client_id, c)),
                        );

                        let mut over = None;
                        if let WaitingFor::GameOver { winner } = inner.state.waiting_for {
                            let reason = match winner {
                                Some(w) => format!(
                                    "{} wins!",
                                    room.display_names
                                        .get(w.0 as usize)
                                        .map(String::as_str)
                                        .unwrap_or("Player")
                                ),
                                None => "Draw".to_string(),
                            };
                            finalize_game_over_locked(app, &room, inner, winner, reason.clone());
                            over = Some((winner, reason));
                        }
                        (Some(room.status_from_inner(inner)), over)
                    }
                }
            };

            if let Some(status) = status_opt {
                let _ = app.sse_tx.send(SseEvent::Status(status));
                if let Some((winner, reason)) = over_info {
                    let winner_idx = winner.map(|w| w.0 as usize);
                    let winner_name = winner_idx.and_then(|i| room.display_names.get(i).cloned());
                    let _ = app.sse_tx.send(SseEvent::GameOver {
                        game_code: room.game_code.clone(),
                        winner: winner_idx,
                        winner_name,
                        reason,
                    });
                } else {
                    room.ai_wake.notify_one();
                }
            }
        }

        ClientMessage::PreviewManaPayment { request_id, action } => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::plain(
                    ServerMessage::ManaPaymentPreviewFailed {
                        request_id,
                        message: "Not in a game".to_string(),
                    },
                ));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                let _ = tx.send(ServerEnvelope::plain(
                    ServerMessage::ManaPaymentPreviewFailed {
                        request_id,
                        message: "Game not found".to_string(),
                    },
                ));
                return;
            };
            let inner = room.inner.lock().await;
            let resp =
                match preview_auto_payment_sources_with_rejection(&inner.state, player, &action) {
                    Ok(source_ids) => ServerMessage::ManaPaymentPreview {
                        request_id,
                        source_ids,
                    },
                    Err(rejection) => ServerMessage::ManaPaymentPreviewRejected {
                        request_id,
                        rejection,
                    },
                };
            let _ = tx.send(ServerEnvelope::plain(resp));
        }

        ClientMessage::PreviewInteraction { request } => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::plain(
                    ServerMessage::InteractionPreviewFailed {
                        request_id: request.request_id,
                        message: "Not in a game".to_string(),
                    },
                ));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                let _ = tx.send(ServerEnvelope::plain(
                    ServerMessage::InteractionPreviewFailed {
                        request_id: request.request_id,
                        message: "Game not found".to_string(),
                    },
                ));
                return;
            };
            let inner = room.inner.lock().await;
            let preview = preview_interaction(&inner.state, player, &request);
            let _ = tx.send(ServerEnvelope::plain(ServerMessage::InteractionPreview {
                preview,
            }));
        }

        ClientMessage::Concede | ClientMessage::ConcedeMatch => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::ActionFailed {
                    message: "Not in a game".to_string(),
                }));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                return;
            };

            let (status, winner, reason) = {
                let mut inner = room.inner.lock().await;
                inner.state.log_player_names = room.display_names.to_vec();
                let res = apply_with_rejection(
                    &mut inner.state,
                    player,
                    GameAction::Concede { player_id: player },
                );
                inner.state_revision += 1;
                broadcast_message_all_locked(&mut inner, ServerMessage::Conceded { player });
                if let Ok(ok) = res {
                    broadcast_state_update_locked(
                        &room,
                        &mut inner,
                        &ok.events,
                        &ok.log_entries,
                        None,
                    );
                } else {
                    broadcast_state_update_locked(&room, &mut inner, &[], &[], None);
                }
                let winner = match inner.state.waiting_for {
                    WaitingFor::GameOver { winner } => winner,
                    _ => Some(PlayerId(1 - player.0.min(1))),
                };
                let reason = "Player conceded".to_string();
                finalize_game_over_locked(app, &room, &mut inner, winner, reason.clone());
                (room.status_from_inner(&inner), winner, reason)
            };

            let winner_idx = winner.map(|w| w.0 as usize);
            let winner_name = winner_idx.and_then(|i| room.display_names.get(i).cloned());
            let _ = app.sse_tx.send(SseEvent::Status(status));
            let _ = app.sse_tx.send(SseEvent::GameOver {
                game_code: room.game_code.clone(),
                winner: winner_idx,
                winner_name,
                reason,
            });
        }

        ClientMessage::RequestTakeback(target) => {
            let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id)
            else {
                let _ = tx.send(ServerEnvelope::plain(ServerMessage::RequestRejected {
                    reason: "Not in a game".to_string(),
                }));
                return;
            };
            let Some(room) = app.get_room(Some(&code)).await else {
                return;
            };

            let status_opt = {
                let mut inner_guard = room.inner.lock().await;
                let inner = &mut *inner_guard;
                let ai_seats = room.ai_seat_ids();
                match inner
                    .takeback
                    .request(&mut inner.state, player, target.unwrap_or_default(), &ai_seats)
                {
                    Ok(TakebackOutcome::Resolved(TakebackResolution::Approved)) => {
                        let fresh_id: u64 = inner.rng.random();
                        let _ = bind_interaction_authority(
                            &mut inner.state,
                            InteractionSessionId(format!("rewind-{fresh_id:016x}")),
                        );
                        inner.ai_session = AiSession::arc_from_game(&inner.state);
                        inner.history.clear();
                        inner.game_over = false;
                        inner.winner = None;
                        inner.game_over_reason = None;
                        inner.state_revision += 1;

                        // Per phase.rs protocol: StateUpdate MUST precede TakebackResolved.
                        broadcast_state_update_locked(&room, inner, &[], &[], None);
                        broadcast_message_all_locked(
                            inner,
                            ServerMessage::TakebackResolved {
                                resolution: TakebackResolution::Approved,
                                resolved_by: None,
                            },
                        );
                        Some(room.status_from_inner(inner))
                    }
                    Ok(TakebackOutcome::Pending) => {
                        let _ = tx.send(ServerEnvelope::plain(ServerMessage::RequestRejected {
                            reason: "Takeback vote pending".to_string(),
                        }));
                        None
                    }
                    Ok(TakebackOutcome::Resolved(other)) => {
                        broadcast_message_all_locked(
                            inner,
                            ServerMessage::TakebackResolved {
                                resolution: other,
                                resolved_by: Some(player),
                            },
                        );
                        None
                    }
                    Err(reason) => {
                        let _ = tx.send(ServerEnvelope::plain(ServerMessage::RequestRejected {
                            reason,
                        }));
                        None
                    }
                }
            };

            if let Some(status) = status_opt {
                let _ = app.sse_tx.send(SseEvent::Status(status));
                room.ai_wake.notify_one();
            }
        }

        ClientMessage::Emote { emote } => {
            if let (Some(code), Some(player)) = (identity.game_code.clone(), identity.player_id) {
                if let Some(room) = app.get_room(Some(&code)).await {
                    let mut inner = room.inner.lock().await;
                    broadcast_message_all_locked(
                        &mut inner,
                        ServerMessage::Emote {
                            from_player: player,
                            emote,
                        },
                    );
                }
            }
        }

        _ => {
            // Unhandled lobby/draft/tournament variants are gracefully ignored with RequestRejected.
            let _ = tx.send(ServerEnvelope::plain(ServerMessage::RequestRejected {
                reason: "Unsupported message on phase-az Arena server".to_string(),
            }));
        }
    }
}

async fn attach_spectator(
    room: &Arc<MatchRoom>,
    identity: &mut WsIdentity,
    tx: &mpsc::UnboundedSender<ServerEnvelope>,
    include_full_key: bool,
) {
    let mut inner = room.inner.lock().await;
    inner.spectator_senders.push(SpectatorHandle {
        client_id: identity.client_id,
        include_full_key,
        tx: tx.clone(),
    });
    let full_key_opt = include_full_key.then_some(&room.full_key);
    let started = build_spectator_game_started(
        &inner.state,
        inner.state_revision,
        full_key_opt,
        &room.display_names,
        inner.open_hands,
    );
    let _ = tx.send(ServerEnvelope::plain(started));
    if inner.game_over {
        let _ = tx.send(ServerEnvelope::plain(ServerMessage::GameOver {
            winner: inner.winner,
            reason: inner
                .game_over_reason
                .clone()
                .unwrap_or_else(|| "Game over".to_string()),
            ranked_result: None,
        }));
    }
    identity.game_code = Some(room.game_code.clone());
    identity.player_id = None;
    identity.is_spectator = true;
}

// ---------------------------------------------------------------------------
// HTTP Route Handlers
// ---------------------------------------------------------------------------

fn ws_scheme_and_host(headers: &HeaderMap, fallback_host: &str) -> (&'static str, String) {
    let is_https = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|p| p.eq_ignore_ascii_case("https"));
    let scheme = if is_https { "wss" } else { "ws" };
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_host)
        .to_string();
    (scheme, host)
}

fn build_iframe_url(room: &MatchRoom, headers: &HeaderMap, fallback_host: &str) -> String {
    let (scheme, host) = ws_scheme_and_host(headers, fallback_host);
    let has_human = room.seat_drivers.iter().any(SeatDriver::is_human);
    if has_human {
        let ws_url = format!("{scheme}://{host}/ws");
        format!(
            "/game/{code}?mode=join&code={code}&server={srv}",
            code = room.game_code,
            srv = percent_encode_query(&ws_url)
        )
    } else {
        // Carry `?code=` on the WS URL as well so unmodified phase.rs client
        // `GameProvider.tsx:1661` (which omits `joinGameCode` in spectate mode)
        // still binds cleanly to this exact room.
        let ws_url = format!("{scheme}://{host}/ws?code={}", room.game_code);
        format!(
            "/game/{code}?mode=spectate&code={code}&server={srv}",
            code = room.game_code,
            srv = percent_encode_query(&ws_url)
        )
    }
}

async fn config_js_handler(
    headers: HeaderMap,
    State(app): State<Arc<AppState>>,
) -> Response {
    let (scheme, host) = ws_scheme_and_host(&headers, &app.bind_addr);
    let body = format!(
        "window.__PHASE_CONFIG__ = {{ multiplayerServerUrl: \"{scheme}://{host}/ws\" }};\n"
    );
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/javascript; charset=utf-8"),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        body,
    )
        .into_response()
}

async fn shell_html_handler(State(app): State<Arc<AppState>>) -> Response {
    if let Some(path) = app.shell_html.as_deref() {
        if let Ok(contents) = tokio::fs::read_to_string(path).await {
            return Html(contents).into_response();
        }
    }
    Html(FALLBACK_SHELL_HTML).into_response()
}

async fn api_info_handler(
    headers: HeaderMap,
    State(app): State<Arc<AppState>>,
) -> Json<InfoResponse> {
    let decks = app.discover_decks();
    let models = app.discover_models();
    let (active_match, active_iframe_url) = match app.active_room().await {
        Some(room) => {
            let st = room.status().await;
            let url = build_iframe_url(&room, &headers, &app.bind_addr);
            (Some(st), Some(url))
        }
        None => (None, None),
    };
    let client_dist_available = app
        .client_dist
        .as_deref()
        .is_some_and(|p| p.join("index.html").is_file());

    Json(InfoResponse {
        decks,
        models,
        defaults: app.defaults.clone(),
        active_match,
        active_iframe_url,
        client_dist_available,
        protocol_version: PROTOCOL_VERSION,
        build_commit: build_commit().to_string(),
    })
}

async fn api_create_match_handler(
    headers: HeaderMap,
    State(app): State<Arc<AppState>>,
    Json(req): Json<CreateMatchRequest>,
) -> Result<Json<CreateMatchResponse>, (StatusCode, Json<serde_json::Value>)> {
    let room = app.create_match_room(req, true).await.map_err(|err| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        )
    })?;
    let status = room.status().await;
    let iframe_url = build_iframe_url(&room, &headers, &app.bind_addr);
    let _ = app.sse_tx.send(SseEvent::MatchCreated {
        game_code: room.game_code.clone(),
        iframe_url: iframe_url.clone(),
        status: status.clone(),
    });
    Ok(Json(CreateMatchResponse {
        game_code: room.game_code.clone(),
        iframe_url,
        status,
    }))
}

async fn api_control_handler(
    headers: HeaderMap,
    State(app): State<Arc<AppState>>,
    Json(req): Json<ControlRequest>,
) -> Result<Json<ControlResponse>, (StatusCode, Json<serde_json::Value>)> {
    let room = app
        .get_room(req.game_code.as_deref())
        .await
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": "No active match found" })),
            )
        })?;

    let action = req.action.trim().to_ascii_lowercase();
    match action.as_str() {
        "pause" => {
            let status = {
                let mut inner = room.inner.lock().await;
                inner.paused = true;
                room.status_from_inner(&inner)
            };
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "resume" => {
            let status = {
                let mut inner = room.inner.lock().await;
                inner.paused = false;
                room.status_from_inner(&inner)
            };
            room.ai_wake.notify_one();
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "step" => {
            let status = {
                let mut inner = room.inner.lock().await;
                inner.paused = true;
                room.step_budget.fetch_add(1, Ordering::AcqRel);
                room.status_from_inner(&inner)
            };
            room.ai_wake.notify_one();
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "speed" => {
            let Some(ms) = req.step_delay_ms else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": "step_delay_ms required for action=speed" })),
                ));
            };
            let status = {
                let mut inner = room.inner.lock().await;
                inner.step_delay_ms = ms;
                room.status_from_inner(&inner)
            };
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "open_hands" => {
            let status = {
                let mut inner = room.inner.lock().await;
                inner.open_hands = req.open_hands.unwrap_or(!inner.open_hands);
                // Immediately refresh spectators so cards flip face-up/down even while paused.
                inner.state_revision += 1;
                broadcast_state_update_locked(&room, &mut inner, &[], &[], None);
                room.status_from_inner(&inner)
            };
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "stop" => {
            room.stop_ai_loop();
            let status = {
                let mut inner = room.inner.lock().await;
                inner.stopped = true;
                inner.paused = true;
                room.status_from_inner(&inner)
            };
            let _ = app.sse_tx.send(SseEvent::Status(status.clone()));
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(room.game_code.clone()),
                iframe_url: None,
                status,
            }))
        }

        "rematch" | "swap_rematch" => {
            let swap = action == "swap_rematch";
            let (cur_delay, cur_open) = {
                let inner = room.inner.lock().await;
                (inner.step_delay_ms, inner.open_hands)
            };
            let sp = &room.spec;
            let new_req = if swap {
                if sp.mode == "human-vs-ai" {
                    // Keep Human on Seat 0 while swapping the decks between Human and AI.
                    CreateMatchRequest {
                        mode: Some(sp.mode.clone()),
                        seat0_kind: Some(sp.seat0_kind.clone()),
                        seat1_kind: Some(sp.seat1_kind.clone()),
                        seat0_deck: Some(sp.seat1_deck.clone()),
                        seat1_deck: Some(sp.seat0_deck.clone()),
                        seat0_model: sp.seat0_model.clone(),
                        seat1_model: sp.seat1_model.clone(),
                        mcts_sims: Some(sp.mcts_sims),
                        mcts_depth: Some(sp.mcts_depth),
                        nn_value_weight: Some(sp.nn_value_weight),
                        step_delay_ms: Some(req.step_delay_ms.unwrap_or(cur_delay)),
                        open_hands: Some(req.open_hands.unwrap_or(cur_open)),
                        paused: Some(false),
                        commander: Some(sp.commander),
                        seed: Some(sp.seed),
                    }
                } else {
                    // Duplicate bridge swap-sides: swap drivers, decks, and models on same seed.
                    CreateMatchRequest {
                        mode: Some(sp.mode.clone()),
                        seat0_kind: Some(sp.seat1_kind.clone()),
                        seat1_kind: Some(sp.seat0_kind.clone()),
                        seat0_deck: Some(sp.seat1_deck.clone()),
                        seat1_deck: Some(sp.seat0_deck.clone()),
                        seat0_model: sp.seat1_model.clone(),
                        seat1_model: sp.seat0_model.clone(),
                        mcts_sims: Some(sp.mcts_sims),
                        mcts_depth: Some(sp.mcts_depth),
                        nn_value_weight: Some(sp.nn_value_weight),
                        step_delay_ms: Some(req.step_delay_ms.unwrap_or(cur_delay)),
                        open_hands: Some(req.open_hands.unwrap_or(cur_open)),
                        paused: Some(false),
                        commander: Some(sp.commander),
                        seed: Some(sp.seed),
                    }
                }
            } else {
                CreateMatchRequest {
                    mode: Some(sp.mode.clone()),
                    seat0_kind: Some(sp.seat0_kind.clone()),
                    seat1_kind: Some(sp.seat1_kind.clone()),
                    seat0_deck: Some(sp.seat0_deck.clone()),
                    seat1_deck: Some(sp.seat1_deck.clone()),
                    seat0_model: sp.seat0_model.clone(),
                    seat1_model: sp.seat1_model.clone(),
                    mcts_sims: Some(sp.mcts_sims),
                    mcts_depth: Some(sp.mcts_depth),
                    nn_value_weight: Some(sp.nn_value_weight),
                    step_delay_ms: Some(req.step_delay_ms.unwrap_or(cur_delay)),
                    open_hands: Some(req.open_hands.unwrap_or(cur_open)),
                    paused: Some(false),
                    commander: Some(sp.commander),
                    seed: Some(sp.seed.wrapping_add(1)),
                }
            };

            let new_room = app.create_match_room(new_req, true).await.map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": err })),
                )
            })?;
            let status = new_room.status().await;
            let iframe_url = build_iframe_url(&new_room, &headers, &app.bind_addr);
            let _ = app.sse_tx.send(SseEvent::MatchCreated {
                game_code: new_room.game_code.clone(),
                iframe_url: iframe_url.clone(),
                status: status.clone(),
            });
            Ok(Json(ControlResponse {
                ok: true,
                game_code: Some(new_room.game_code.clone()),
                iframe_url: Some(iframe_url),
                status,
            }))
        }

        other => Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!(
                    "unknown control action '{other}' (expected pause, resume, step, speed, open_hands, rematch, swap_rematch, stop)"
                )
            })),
        )),
    }
}

async fn api_telemetry_handler(
    Query(query): Query<TelemetryQuery>,
    State(app): State<Arc<AppState>>,
) -> Json<TelemetryResponse> {
    let limit = query.limit.unwrap_or(50).clamp(1, MAX_TELEMETRY_HISTORY);
    match app.get_room(query.game_code.as_deref()).await {
        Some(room) => {
            let status = room.status().await;
            let history = room.telemetry(limit).await;
            let latest = history.last().cloned();
            Json(TelemetryResponse {
                game_code: Some(room.game_code.clone()),
                status: Some(status),
                latest,
                history,
            })
        }
        None => Json(TelemetryResponse {
            game_code: None,
            status: None,
            latest: None,
            history: Vec::new(),
        }),
    }
}

async fn api_events_handler(
    State(app): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<SseFrame, Infallible>>> {
    let rx = app.sse_tx.subscribe();
    let initial_snapshot = match app.active_room().await {
        Some(room) => {
            let status = room.status().await;
            let history = room.telemetry(40).await;
            Some(
                serde_json::json!({
                    "status": status,
                    "history": history,
                })
                .to_string(),
            )
        }
        None => Some(serde_json::json!({ "status": null, "history": [] }).to_string()),
    };

    let init_stream = stream::iter(initial_snapshot.into_iter().map(|data| {
        Ok::<SseFrame, Infallible>(SseFrame::default().event("snapshot").data(data))
    }));

    let live_stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let frame = SseFrame::default().event(ev.event_name()).data(ev.to_json());
                    return Some((Ok::<SseFrame, Infallible>(frame), rx));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });

    Sse::new(init_stream.chain(live_stream)).keep_alive(KeepAlive::default())
}

async fn static_fallback_handler(uri: Uri, State(app): State<Arc<AppState>>) -> Response {
    let raw_path = uri.path();
    if raw_path.starts_with("/az/api/") {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "API endpoint not found" })),
        )
            .into_response();
    }

    let Some(dist_dir) = app.client_dist.as_deref() else {
        if raw_path == "/" {
            return shell_html_handler(State(app)).await;
        }
        return (
            StatusCode::NOT_FOUND,
            "Static phase.rs client not configured (pass --client-dist <DIR>, or open /az)",
        )
            .into_response();
    };

    let rel = raw_path.trim_start_matches('/');
    let rel_path = Path::new(rel);
    // Reject path traversal attempts (`..`, root prefixes).
    for comp in rel_path.components() {
        if matches!(comp, Component::ParentDir | Component::Prefix(_) | Component::RootDir) {
            return (StatusCode::BAD_REQUEST, "Invalid path").into_response();
        }
    }

    let candidate = if rel.is_empty() {
        dist_dir.join("index.html")
    } else {
        dist_dir.join(rel_path)
    };

    if candidate.is_file() {
        return serve_file_response(&candidate).await;
    }

    // Do not serve SPA index.html for missing static assets with explicit extensions.
    let has_asset_ext = rel_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "js" | "mjs"
                    | "css"
                    | "map"
                    | "json"
                    | "png"
                    | "jpg"
                    | "jpeg"
                    | "webp"
                    | "gif"
                    | "svg"
                    | "ico"
                    | "wasm"
                    | "woff"
                    | "woff2"
                    | "ttf"
                    | "mp3"
                    | "ogg"
                    | "wav"
            )
        });
    if has_asset_ext {
        return (StatusCode::NOT_FOUND, "Asset not found").into_response();
    }

    let index_html = dist_dir.join("index.html");
    if index_html.is_file() {
        return serve_file_response(&index_html).await;
    }

    (StatusCode::NOT_FOUND, "index.html not found in --client-dist").into_response()
}

async fn serve_file_response(path: &Path) -> Response {
    match tokio::fs::read(path).await {
        Ok(bytes) => {
            let mime = mime_for_path(path);
            let cache = if path.extension().and_then(|e| e.to_str()) == Some("html") {
                "no-cache"
            } else {
                "public, max-age=300"
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, mime)
                .header(header::CACHE_CONTROL, cache)
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(_) => (StatusCode::NOT_FOUND, "File not found").into_response(),
    }
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json" | "webmanifest") => "application/json; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("ttf") => "font/ttf",
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("wav") => "audio/wav",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Build the complete Axum router for `phase-az serve`.
pub fn build_router(app: Arc<AppState>) -> Router {
    Router::new()
        .route("/ws", get(ws_handler))
        .route("/config.js", get(config_js_handler))
        .route("/az", get(shell_html_handler))
        .route("/az/", get(shell_html_handler))
        .route("/az/api/info", get(api_info_handler))
        .route("/az/api/match", post(api_create_match_handler))
        .route("/az/api/control", post(api_control_handler))
        .route("/az/api/telemetry", get(api_telemetry_handler))
        .route("/az/api/events", get(api_events_handler))
        .fallback(get(static_fallback_handler))
        .with_state(app)
}

/// Entrypoint called by `phase-az serve`. Builds a 16 MiB-stack Tokio runtime and
/// serves both the official `phase.rs` `/ws` protocol and `/az` Arena shell/APIs.
pub fn run_server(cfg: ServeConfig) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(16 * 1024 * 1024)
        .build()
        .map_err(|e| format!("failed to build Tokio runtime: {e}"))?;

    rt.block_on(async move {
        let export_path = if cfg.card_data.is_dir() {
            cfg.card_data.join("card-data.json")
        } else {
            cfg.card_data.clone()
        };
        let t0 = Instant::now();
        let db = CardDatabase::from_export(&export_path).map_err(|e| {
            format!(
                "failed to load card database {}: {e}",
                export_path.display()
            )
        })?;
        println!(
            "[phase-az serve] loaded card database from {} in {:.2}s",
            export_path.display(),
            t0.elapsed().as_secs_f64()
        );
        let oracle = match cfg.oracle_table.as_deref() {
            Some(p) => {
                let tbl = OracleTextTable::load(p)?;
                println!("[phase-az serve] loaded OracleTextTable from {}", p.display());
                Some(tbl)
            }
            None => None,
        };

        let app = AppState::new(Arc::new(db), Arc::new(oracle), &cfg);
        let decks = app.discover_decks();
        let models = app.discover_models();
        println!(
            "[phase-az serve] discovered {} decks, {} models (protocol v{}, commit {})",
            decks.len(),
            models.len(),
            PROTOCOL_VERSION,
            build_commit(),
        );

        // Pre-create initial match if default decks are available.
        if !decks.is_empty() {
            let boot_req = CreateMatchRequest {
                mode: Some(cfg.mode.clone()),
                seat0_deck: cfg.deck_a.clone(),
                seat1_deck: cfg.deck_b.clone(),
                seat0_model: cfg.model_a.clone(),
                seat1_model: cfg.model_b.clone(),
                mcts_sims: Some(cfg.mcts_sims),
                mcts_depth: Some(cfg.mcts_depth),
                nn_value_weight: Some(cfg.nn_value_weight),
                step_delay_ms: Some(cfg.step_delay_ms),
                open_hands: Some(cfg.open_hands),
                paused: Some(cfg.mode.eq_ignore_ascii_case("ai-vs-ai")),
                commander: Some(cfg.commander),
                seed: cfg.seed,
                ..Default::default()
            };
            match app.create_match_room(boot_req, true).await {
                Ok(room) => {
                    println!(
                        "[phase-az serve] initialized match room {} ({} vs {})",
                        room.game_code, room.display_names[0], room.display_names[1]
                    );
                }
                Err(err) => {
                    eprintln!("[phase-az serve] initial room skipped: {err}");
                }
            }
        }

        let router = build_router(Arc::clone(&app));
        let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
            .parse()
            .map_err(|e| format!("invalid bind address {}:{}: {e}", cfg.host, cfg.port))?;
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| format!("failed to bind {addr}: {e}"))?;

        println!("[phase-az serve] listening on http://{addr}");
        println!("[phase-az serve] Arena Shell:   http://{addr}/az");
        println!("[phase-az serve] Phase.rs WS:   ws://{addr}/ws");
        if let Some(dist) = cfg.client_dist.as_deref() {
            println!("[phase-az serve] Static Client: {}", dist.display());
        }

        axum::serve(listener, router)
            .await
            .map_err(|e| format!("server exited with error: {e}"))
    })
}

// ---------------------------------------------------------------------------
// Helpers: Discovery, Formatting, Probabilities
// ---------------------------------------------------------------------------

fn collect_decks_in_dir(dir: &Path, format_label: &str, out: &mut Vec<DeckInfo>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dck"))
        {
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Deck")
                .to_string();
            out.push(DeckInfo {
                name,
                path: canonical_or_display(&p),
                format: format_label.to_string(),
            });
        }
    }
}

fn collect_model_manifests(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_model_manifests(&p, depth + 1, max_depth, out);
        } else if p.is_file() && is_onnx_manifest_file(&p) {
            out.push(p);
        }
    }
}

fn is_onnx_manifest_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        return false;
    }
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() > 256 * 1024 {
        return false;
    }
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    val.get("encoder_onnx").and_then(|v| v.as_str()).is_some()
        && val.get("pointer_onnx").and_then(|v| v.as_str()).is_some()
}

fn resolve_deck_path(decks_dir: &Path, spec: &str) -> Result<PathBuf, String> {
    let trimmed = spec.trim();
    let direct = PathBuf::from(trimmed);
    if direct.is_file() {
        return Ok(direct);
    }
    let in_dir = decks_dir.join(trimmed);
    if in_dir.is_file() {
        return Ok(in_dir);
    }
    let with_ext = decks_dir.join(format!("{trimmed}.dck"));
    if with_ext.is_file() {
        return Ok(with_ext);
    }
    let in_pioneer = decks_dir.join("pioneer").join(format!("{trimmed}.dck"));
    if in_pioneer.is_file() {
        return Ok(in_pioneer);
    }
    // Search immediate subdirectories by stem match (case-insensitive).
    if let Ok(entries) = fs::read_dir(decks_dir) {
        for ent in entries.flatten() {
            let sub = ent.path();
            if sub.is_dir() {
                let candidate = sub.join(format!("{trimmed}.dck"));
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Err(format!(
        "deck '{trimmed}' not found in {}",
        decks_dir.display()
    ))
}

fn canonical_or_display(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn short_model_label(spec: &str, fallback: &str) -> String {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("uniform") {
        return "uniform".to_string();
    }
    Path::new(trimmed)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback)
        .to_string()
}

fn percent_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

fn waiting_for_tag(wf: &WaitingFor) -> &'static str {
    match wf {
        WaitingFor::Priority { .. } => "Priority",
        WaitingFor::MulliganDecision { .. } => "MulliganDecision",
        WaitingFor::OpeningHandBottomCards { .. } => "OpeningHandBottomCards",
        WaitingFor::DeclareAttackers { .. } => "DeclareAttackers",
        WaitingFor::DeclareBlockers { .. } => "DeclareBlockers",
        WaitingFor::TargetSelection { .. } => "TargetSelection",
        WaitingFor::GameOver { .. } => "GameOver",
        _ => "Choice",
    }
}

fn waiting_for_surface(wf: &WaitingFor) -> &'static str {
    match wf {
        WaitingFor::Priority { .. } => "priority",
        WaitingFor::DeclareAttackers { .. } => "attack",
        WaitingFor::DeclareBlockers { .. } => "block",
        WaitingFor::MulliganDecision { .. } | WaitingFor::OpeningHandBottomCards { .. } => {
            "mulligan"
        }
        WaitingFor::TargetSelection { .. } => "target",
        _ => "choice",
    }
}

fn obj_name(state: &GameState, id: ObjectId) -> String {
    state
        .objects
        .get(&id)
        .map(|o| o.name.clone())
        .unwrap_or_else(|| format!("#{}", id.0))
}

/// Produce a readable single-line label for an MTG `GameAction`.
pub fn describe_action(state: &GameState, action: &GameAction) -> String {
    match action {
        GameAction::PassPriority => "Pass Priority".to_string(),
        GameAction::PlayLand { object_id, .. } => format!("Play {}", obj_name(state, *object_id)),
        GameAction::CastSpell {
            object_id, targets, ..
        } => {
            let card = obj_name(state, *object_id);
            if targets.is_empty() {
                format!("Cast {card}")
            } else {
                let ts: Vec<String> = targets.iter().map(|&t| obj_name(state, t)).collect();
                format!("Cast {card} -> {}", ts.join(", "))
            }
        }
        GameAction::ActivateAbility {
            source_id,
            ability_index,
            ..
        } => format!("Activate {} [{}]", obj_name(state, *source_id), ability_index),
        GameAction::DeclareAttackers { attacks, .. } => {
            if attacks.is_empty() {
                "No Attacks".to_string()
            } else {
                let names: Vec<String> = attacks
                    .iter()
                    .map(|(oid, _)| obj_name(state, *oid))
                    .collect();
                format!("Attack: {}", names.join(", "))
            }
        }
        GameAction::DeclareBlockers { assignments } => {
            if assignments.is_empty() {
                "No Blocks".to_string()
            } else {
                let pairs: Vec<String> = assignments
                    .iter()
                    .map(|(b, a)| format!("{} blocks {}", obj_name(state, *b), obj_name(state, *a)))
                    .collect();
                format!("Block: {}", pairs.join("; "))
            }
        }
        GameAction::MulliganDecision { choice } => match choice {
            MulliganChoice::Keep => "Keep Hand".to_string(),
            MulliganChoice::Mulligan => "Mulligan".to_string(),
            MulliganChoice::UseSerumPowder { .. } => "Serum Powder Mulligan".to_string(),
            MulliganChoice::FreeReveal => "Free Reveal Mulligan".to_string(),
        },
        GameAction::TapLandForMana { .. } | GameAction::ActivateManaSource { .. } => {
            "Tap for Mana".to_string()
        }
        GameAction::Concede { .. } => "Concede".to_string(),
        other => {
            let s = format!("{other:?}");
            if s.len() > 72 {
                format!("{}...", &s[..69])
            } else {
                s
            }
        }
    }
}

fn abs_win_probs_2p(
    actor_seat: usize,
    actor_value: f32,
    rel_probs: Option<&[f32; 4]>,
) -> [f32; 4] {
    let mut abs = [0.0f32; 4];
    let s0_is_actor = actor_seat == 0;
    if let Some(rp) = rel_probs {
        let p_self = rp[0].clamp(0.0, 1.0);
        let p_opp = rp[1].clamp(0.0, 1.0);
        let sum = p_self + p_opp;
        if sum > 0.01 {
            let ns = p_self / sum;
            let no = p_opp / sum;
            if s0_is_actor {
                abs[0] = ns;
                abs[1] = no;
            } else {
                abs[0] = no;
                abs[1] = ns;
            }
            return abs;
        }
    }
    let p_self = (0.5 * (actor_value.clamp(-1.0, 1.0) + 1.0)).clamp(0.0, 1.0);
    let p_opp = 1.0 - p_self;
    if s0_is_actor {
        abs[0] = p_self;
        abs[1] = p_opp;
    } else {
        abs[0] = p_opp;
        abs[1] = p_self;
    }
    abs
}

fn build_top_actions(
    state: &GameState,
    candidates: &[CandidateAction],
    prior_pi: &[f32],
    mcts_pi: &[f32],
    q_values: &[f32],
    chosen: usize,
) -> Vec<ActionTelemetry> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = mcts_pi.get(a).copied().unwrap_or(0.0);
        let mb = mcts_pi.get(b).copied().unwrap_or(0.0);
        let pa = prior_pi.get(a).copied().unwrap_or(0.0);
        let pb = prior_pi.get(b).copied().unwrap_or(0.0);
        mb.total_cmp(&ma)
            .then_with(|| pb.total_cmp(&pa))
            .then_with(|| a.cmp(&b))
    });
    let mut top: Vec<usize> = order.into_iter().take(8).collect();
    if chosen < candidates.len() && !top.contains(&chosen) {
        if top.len() >= 8 {
            top.pop();
        }
        top.push(chosen);
    }
    top.into_iter()
        .map(|idx| ActionTelemetry {
            desc: describe_action(state, &candidates[idx].action),
            prior_prob: prior_pi.get(idx).copied().unwrap_or(0.0),
            mcts_prob: mcts_pi.get(idx).copied().unwrap_or(0.0),
            q_value: q_values.get(idx).copied().unwrap_or(0.0),
            chosen: idx == chosen,
        })
        .collect()
}

fn argmax_f32(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        let vf = if v.is_finite() { v } else { f32::NEG_INFINITY };
        if vf > best_v {
            best_v = vf;
            best_i = i;
        }
    }
    best_i
}

fn sample_categorical(probs: &[f32], rng: &mut impl Rng) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let total: f32 = probs
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 0.0)
        .sum();
    if total <= 0.0 {
        return rng.random_range(0..probs.len());
    }
    let mut target = rng.random::<f32>() * total;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            target -= p;
            if target <= 0.0 {
                return i;
            }
        }
    }
    probs.len() - 1
}

// ---------------------------------------------------------------------------
// Built-in minimal Arena Companion Shell HTML fallback (`GET /az`)
// ---------------------------------------------------------------------------

const FALLBACK_SHELL_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>phase-az Arena</title>
<style>
  :root { color-scheme: dark; --bg: #0b0f17; --panel: #131a26; --border: #253047; --accent: #38bdf8; --good: #22c55e; --text: #e2e8f0; --muted: #94a3b8; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border); font-size: 13px; }
  select, input, button { background: #1e293b; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }
  button { cursor: pointer; font-weight: 600; }
  button.primary { background: #0284c7; border-color: #38bdf8; }
  button:hover { filter: brightness(1.15); }
  main { flex: 1; display: grid; grid-template-columns: 1fr 340px; min-height: 0; }
  iframe { width: 100%; height: 100%; border: 0; background: #05070c; }
  aside { background: var(--panel); border-left: 1px solid var(--border); padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; font-size: 12px; }
  .card { background: #0f1520; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .bar { height: 10px; border-radius: 999px; background: #ef4444; overflow: hidden; margin-top: 6px; }
  .bar > div { height: 100%; background: var(--good); transition: width 0.25s; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }
  th, td { text-align: left; padding: 3px 4px; border-bottom: 1px solid #1e293b; }
  tr.chosen { color: var(--accent); font-weight: 700; }
  .controls { display: flex; flex-wrap: wrap; gap: 6px; }
</style>
</head>
<body>
<header>
  <strong>phase-az Arena</strong>
  <select id="mode"><option value="human-vs-ai">Human vs AI</option><option value="ai-vs-ai">AI vs AI</option></select>
  <select id="seat0Kind"><option value="human">S0: Human</option><option value="v10_mcts">S0: V10 MCTS</option><option value="v10_searchless">S0: V10 Searchless</option><option value="phase_ai:very_hard">S0: PhaseAI VeryHard</option><option value="phase_ai:medium">S0: PhaseAI Medium</option></select>
  <select id="seat0Deck"></select>
  <select id="seat0Model"></select>
  <span>vs</span>
  <select id="seat1Kind"><option value="v10_mcts">S1: V10 MCTS</option><option value="v10_searchless">S1: V10 Searchless</option><option value="phase_ai:very_hard">S1: PhaseAI VeryHard</option><option value="phase_ai:medium">S1: PhaseAI Medium</option></select>
  <select id="seat1Deck"></select>
  <select id="seat1Model"></select>
  <label>Sims <input id="sims" type="number" value="96" min="0" max="512" style="width:60px" /></label>
  <label><input id="openHands" type="checkbox" checked /> Open Hands</label>
  <button class="primary" id="startBtn">Start Match</button>
</header>
<main>
  <iframe id="arenaFrame" title="phase.rs Arena"></iframe>
  <aside>
    <div class="card">
      <div style="display:flex;justify-content:space-between"><strong>Playback &amp; Match</strong><span id="codeTag" style="color:var(--muted)">—</span></div>
      <div id="statusLine" style="margin:6px 0;color:var(--muted)">Ready</div>
      <div class="controls">
        <button onclick="ctrl('resume')">Play</button>
        <button onclick="ctrl('pause')">Pause</button>
        <button onclick="ctrl('step')">Step</button>
        <button onclick="ctrl('open_hands')">Toggle Hands</button>
        <button onclick="ctrl('rematch')">Rematch</button>
        <button onclick="ctrl('swap_rematch')">Swap</button>
        <button onclick="ctrl('stop')">Stop</button>
      </div>
      <div style="margin-top:8px">Delay: <input id="speed" type="range" min="0" max="2500" step="100" value="700" oninput="setSpeed(this.value)" /> <span id="speedLbl">700ms</span></div>
    </div>
    <div class="card">
      <strong>AI Brain Telemetry</strong>
      <div id="winProbLabel" style="margin-top:6px;color:var(--muted)">Win Prob: 50% / 50%</div>
      <div class="bar"><div id="winBar" style="width:50%"></div></div>
      <div id="telemMeta" style="margin-top:6px;color:var(--muted)">Waiting for AI decision…</div>
      <table><thead><tr><th>Action</th><th>Prior</th><th>MCTS</th><th>Q</th></tr></thead><tbody id="actionsBody"></tbody></table>
    </div>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
function fillSelect(el, items, getVal, getLabel) {
  el.innerHTML = items.map(x => `<option value="${getVal(x)}">${getLabel(x)}</option>`).join('');
}
async function boot() {
  const info = await fetch('/az/api/info').then(r => r.json());
  fillSelect($('seat0Deck'), info.decks, d => d.name, d => `${d.name} (${d.format})`);
  fillSelect($('seat1Deck'), info.decks, d => d.name, d => `${d.name} (${d.format})`);
  if (info.decks.length > 1) $('seat1Deck').selectedIndex = 1;
  fillSelect($('seat0Model'), info.models, m => m.path, m => m.name);
  fillSelect($('seat1Model'), info.models, m => m.path, m => m.name);
  $('mode').value = info.defaults.mode || 'human-vs-ai';
  $('sims').value = info.defaults.mcts_sims ?? 96;
  $('speed').value = info.defaults.step_delay_ms ?? 700;
  $('speedLbl').textContent = `${$('speed').value}ms`;
  $('openHands').checked = !!info.defaults.open_hands;
  if (info.active_match && info.active_iframe_url) {
    renderStatus(info.active_match);
    $('arenaFrame').src = info.active_iframe_url;
  }
  const es = new EventSource('/az/api/events');
  es.addEventListener('snapshot', e => {
    const d = JSON.parse(e.data);
    if (d.status) renderStatus(d.status);
    if (d.history && d.history.length) renderTelemetry(d.history[d.history.length - 1]);
  });
  es.addEventListener('status', e => renderStatus(JSON.parse(e.data)));
  es.addEventListener('telemetry', e => renderTelemetry(JSON.parse(e.data)));
  es.addEventListener('match_created', e => {
    const d = JSON.parse(e.data);
    renderStatus(d.status);
    $('arenaFrame').src = d.iframe_url;
  });
}
function renderStatus(s) {
  $('codeTag').textContent = s.game_code;
  $('statusLine').textContent = `T${s.turn} ${s.phase} | ${s.seat0_name}: ${s.seat0_life} vs ${s.seat1_name}: ${s.seat1_life}${s.paused ? ' [PAUSED]' : ''}${s.game_over ? ' [OVER]' : ''}`;
}
function renderTelemetry(t) {
  const p0 = Math.round((t.seat_win_probs[0] ?? 0.5) * 100);
  const p1 = 100 - p0;
  $('winProbLabel').textContent = `Seat 0: ${p0}% | Seat 1: ${p1}% (V=${t.value.toFixed(2)}, sims=${t.sims_done})`;
  $('winBar').style.width = `${p0}%`;
  $('telemMeta').textContent = `T${t.turn} ${t.player_name} [${t.surface}] -> ${t.chosen_desc}`;
  $('actionsBody').innerHTML = (t.top_actions || []).map(a =>
    `<tr class="${a.chosen ? 'chosen' : ''}"><td>${a.desc}</td><td>${(a.prior_prob*100).toFixed(0)}%</td><td>${(a.mcts_prob*100).toFixed(0)}%</td><td>${a.q_value.toFixed(2)}</td></tr>`
  ).join('');
}
$('mode').addEventListener('change', () => {
  $('seat0Kind').value = $('mode').value === 'human-vs-ai' ? 'human' : 'v10_mcts';
});
$('startBtn').addEventListener('click', async () => {
  const body = {
    mode: $('mode').value,
    seat0_kind: $('seat0Kind').value,
    seat1_kind: $('seat1Kind').value,
    seat0_deck: $('seat0Deck').value,
    seat1_deck: $('seat1Deck').value,
    seat0_model: $('seat0Model').value,
    seat1_model: $('seat1Model').value,
    mcts_sims: Number($('sims').value),
    step_delay_ms: Number($('speed').value),
    open_hands: $('openHands').checked,
  };
  const res = await fetch('/az/api/match', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) }).then(r => r.json());
  if (res.iframe_url) $('arenaFrame').src = res.iframe_url;
  if (res.status) renderStatus(res.status);
});
async function ctrl(action) {
  const res = await fetch('/az/api/control', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ action }) }).then(r => r.json());
  if (res.iframe_url) $('arenaFrame').src = res.iframe_url;
  if (res.status) renderStatus(res.status);
}
async function setSpeed(ms) {
  $('speedLbl').textContent = `${ms}ms`;
  await fetch('/az/api/control', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ action: 'speed', step_delay_ms: Number(ms) }) });
}
boot();
</script>
</body>
</html>
"#;

// ---------------------------------------------------------------------------
// Unit & Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn shared_test_db() -> Option<Arc<CardDatabase>> {
        static DB: OnceLock<Option<Arc<CardDatabase>>> = OnceLock::new();
        DB.get_or_init(|| {
            let card_data = repo_root().join(".runtime/phase/client/public/card-data.json");
            if !card_data.is_file() {
                return None;
            }
            CardDatabase::from_export(&card_data).ok().map(Arc::new)
        })
        .clone()
    }

    fn test_app_state() -> Option<Arc<AppState>> {
        let root = repo_root();
        let card_data = root.join(".runtime/phase/client/public/card-data.json");
        let decks_dir = root.join("decks");
        if !decks_dir.join("pioneer/RedDeckWins.dck").is_file() {
            return None;
        }
        let db = shared_test_db()?;
        let cfg = ServeConfig {
            card_data,
            decks_dir,
            models_dir: None,
            client_dist: None,
            shell_html: None,
            oracle_table: None,
            ort_dylib: None,
            host: "127.0.0.1".to_string(),
            port: 9374,
            mode: "human-vs-ai".to_string(),
            deck_a: Some("RedDeckWins".to_string()),
            deck_b: Some("AzoriusControl".to_string()),
            model_a: Some("uniform".to_string()),
            model_b: Some("uniform".to_string()),
            mcts_sims: 8,
            mcts_depth: 4,
            nn_value_weight: 0.85,
            step_delay_ms: 0,
            open_hands: true,
            commander: false,
            seed: Some(42),
        };
        Some(AppState::new(db, Arc::new(None), &cfg))
    }

    /// Run an async test inside a 16 MiB-stack Tokio worker so debug-mode `phase-engine`
    /// frames never overflow default 2 MiB OS test stacks.
    fn run_async_16mb<F: std::future::Future<Output = ()> + Send + 'static>(fut: F) {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_stack_size(16 * 1024 * 1024)
            .enable_all()
            .build()
            .expect("build test runtime");
        rt.block_on(async move {
            tokio::spawn(fut).await.expect("test task panicked");
        });
    }

    #[test]
    fn server_hello_and_client_hello_wire_roundtrip() {
        let hello = build_server_hello();
        let json = serde_json::to_string(&ServerEnvelope::plain(hello)).expect("serialize hello");
        let parsed: ServerMessage = serde_json::from_str(&json).expect("deserialize ServerHello");
        match parsed {
            ServerMessage::ServerHello {
                protocol_version,
                build_commit: bc,
                mode,
                state_codecs,
                wire_formats,
                lobby_protocol_version,
                ..
            } => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert_eq!(bc, build_commit());
                assert_eq!(mode, ServerMode::Full);
                assert!(state_codecs.is_empty(), "plain JSON snapshots required");
                assert!(wire_formats.is_empty(), "plain JSON frames expected");
                assert_eq!(lobby_protocol_version, Some(LOBBY_PROTOCOL_VERSION));
            }
            other => panic!("expected ServerHello, got {other:?}"),
        }

        let client_hello = ClientMessage::ClientHello {
            client_version: "0.144.0".to_string(),
            build_commit: build_commit().to_string(),
            protocol_version: PROTOCOL_VERSION,
            lobby_protocol_version: Some(LOBBY_PROTOCOL_VERSION),
            wire_formats: Vec::new(),
            state_codecs: Vec::new(),
        };
        let ch_json = serde_json::to_string(&client_hello).expect("serialize ClientHello");
        let (decoded, cid, _) =
            decode_client_frame(&ch_json, None, None).expect("decode ClientHello");
        assert!(cid.is_none());
        match decoded {
            ClientMessage::ClientHello {
                protocol_version, ..
            } => assert_eq!(protocol_version, PROTOCOL_VERSION),
            other => panic!("expected ClientHello, got {other:?}"),
        }

        // Verify SpectatorJoin workaround when official GameProvider.tsx omits game_code.
        let empty_spec = r#"{"type":"SpectatorJoin","data":{}}"#;
        let (spec_msg, _, explicit) =
            decode_client_frame(empty_spec, Some("AZ1234"), Some("FALLBK"))
                .expect("decode empty SpectatorJoin");
        assert!(!explicit);
        match spec_msg {
            ClientMessage::SpectatorJoin { game_code } => assert_eq!(game_code, "AZ1234"),
            other => panic!("expected SpectatorJoin, got {other:?}"),
        }
    }

    #[test]
    fn human_vs_ai_room_join_action_takeback_concede_and_ai_step() {
        run_async_16mb(async {
            let Some(app) = test_app_state() else {
                eprintln!("skipping test: card-data.json or decks not present");
                return;
            };

            let room = app
                .create_match_room(
                    CreateMatchRequest {
                        mode: Some("human-vs-ai".to_string()),
                        seat0_kind: Some("human".to_string()),
                        seat1_kind: Some("v10_mcts".to_string()),
                        seat0_deck: Some("RedDeckWins".to_string()),
                        seat1_deck: Some("AzoriusControl".to_string()),
                        seat1_model: Some("uniform".to_string()),
                        mcts_sims: Some(4),
                        mcts_depth: Some(3),
                        step_delay_ms: Some(0),
                        seed: Some(12345),
                        ..Default::default()
                    },
                    false,
                )
                .await
                .expect("create human-vs-ai room");

            let (tx, mut rx) = mpsc::unbounded_channel();
            let mut identity = WsIdentity {
                client_id: 1,
                hello_received: true,
                game_code: None,
                player_id: None,
                is_spectator: false,
            };

            // Verify Ping -> Pong.
            dispatch_ws_message(
                &app,
                &mut identity,
                &tx,
                ClientMessage::Ping { timestamp: 999 },
                None,
                true,
            )
            .await;
            let pong = rx.recv().await.expect("Pong");
            assert!(matches!(pong.message, ServerMessage::Pong { timestamp: 999 }));

            // Join Seat 0 via JoinGameWithPassword.
            dispatch_ws_message(
                &app,
                &mut identity,
                &tx,
                ClientMessage::JoinGameWithPassword {
                    game_code: room.game_code.clone(),
                    deck: server_core::protocol::DeckData::default(),
                    display_name: "Tester".to_string(),
                    password: None,
                    reservation_token: None,
                },
                None,
                true,
            )
            .await;

            assert_eq!(identity.player_id, Some(PlayerId(0)));
            let first = rx.recv().await.expect("SessionAttached");
            assert!(matches!(first.message, ServerMessage::SessionAttached { .. }));
            let second = rx.recv().await.expect("GameStarted");
            match second.message {
                ServerMessage::GameStarted {
                    your_player,
                    state,
                    full_key,
                    ..
                } => {
                    assert_eq!(your_player, PlayerId(0));
                    assert_eq!(full_key, Some(room.full_key.clone()));
                    for id in &state.players[0].hand {
                        let obj = state.objects.get(id).unwrap();
                        assert_ne!(obj.name, "Hidden Card");
                        assert!(obj.display_visible_to_viewer);
                    }
                    for id in &state.players[1].hand {
                        let obj = state.objects.get(id).unwrap();
                        assert_eq!(obj.name, "Hidden Card");
                        assert!(!obj.display_visible_to_viewer);
                    }
                }
                other => panic!("expected GameStarted, got {other:?}"),
            }

            // Advance until AI takes a turn (with Human acting whenever Seat 0 is prompted).
            let mut ai_telem = None;
            let mut human_acted = false;
            for _ in 0..8 {
                let waiting_actor = {
                    let inner = room.inner.lock().await;
                    next_decision_binding(&inner.state).map(|(_, a)| a)
                };
                match waiting_actor {
                    Some(PlayerId(0)) => {
                        let action = {
                            let inner = room.inner.lock().await;
                            match &inner.state.waiting_for {
                                WaitingFor::MulliganDecision { .. } => GameAction::MulliganDecision {
                                    choice: MulliganChoice::Keep,
                                },
                                _ => GameAction::PassPriority,
                            }
                        };
                        dispatch_ws_message(
                            &app,
                            &mut identity,
                            &tx,
                            ClientMessage::Action { action },
                            Some(CommandId(7)),
                            true,
                        )
                        .await;
                        let reply = rx.recv().await.expect("StateUpdate after human action");
                        assert_eq!(reply.command_id, Some(CommandId(7)));
                        assert!(matches!(reply.message, ServerMessage::StateUpdate { .. }));
                        human_acted = true;
                    }
                    Some(PlayerId(1)) => {
                        ai_telem = step_ai_once(&app, &room).await.expect("step AI move");
                        let update = rx.recv().await.expect("StateUpdate after AI action");
                        assert!(matches!(update.message, ServerMessage::StateUpdate { .. }));
                        break;
                    }
                    _ => break,
                }
            }

            let telem = ai_telem.expect("AI should have made at least one decision");
            assert_eq!(telem.seat, 1);
            assert!(!telem.chosen_desc.is_empty());
            assert!(!telem.top_actions.is_empty());
            assert!(telem.top_actions.iter().any(|a| a.chosen));

            // Verify RequestTakeback succeeds when Human acted (or cleanly replies RequestRejected).
            if human_acted {
                dispatch_ws_message(
                    &app,
                    &mut identity,
                    &tx,
                    ClientMessage::RequestTakeback(None),
                    None,
                    true,
                )
                .await;
                let tb1 = rx.recv().await.expect("takeback response");
                match tb1.message {
                    ServerMessage::StateUpdate { .. } => {
                        let tb2 = rx.recv().await.expect("TakebackResolved");
                        assert!(matches!(
                            tb2.message,
                            ServerMessage::TakebackResolved {
                                resolution: TakebackResolution::Approved,
                                ..
                            }
                        ));
                    }
                    ServerMessage::RequestRejected { .. } => {}
                    other => panic!("unexpected takeback reply: {other:?}"),
                }
            }

            // Verify Concede emits Conceded + StateUpdate + GameOver.
            dispatch_ws_message(
                &app,
                &mut identity,
                &tx,
                ClientMessage::Concede,
                None,
                true,
            )
            .await;
            let c1 = rx.recv().await.expect("Conceded");
            assert!(matches!(c1.message, ServerMessage::Conceded { player: PlayerId(0) }));
            let c2 = rx.recv().await.expect("StateUpdate on concede");
            assert!(matches!(c2.message, ServerMessage::StateUpdate { .. }));
            let c3 = rx.recv().await.expect("GameOver on concede");
            assert!(matches!(
                c3.message,
                ServerMessage::GameOver {
                    winner: Some(PlayerId(1)),
                    ..
                }
            ));
        });
    }

    #[test]
    fn ai_vs_ai_spectator_open_hands_telemetry_and_no_leak() {
        run_async_16mb(async {
            let Some(app) = test_app_state() else {
                eprintln!("skipping test: card-data.json or decks not present");
                return;
            };

            let room = app
                .create_match_room(
                    CreateMatchRequest {
                        mode: Some("ai-vs-ai".to_string()),
                        seat0_kind: Some("v10_mcts".to_string()),
                        seat1_kind: Some("phase_ai:easy".to_string()),
                        seat0_deck: Some("RedDeckWins".to_string()),
                        seat1_deck: Some("AzoriusControl".to_string()),
                        seat0_model: Some("uniform".to_string()),
                        mcts_sims: Some(4),
                        mcts_depth: Some(3),
                        step_delay_ms: Some(0),
                        open_hands: Some(true),
                        seed: Some(99),
                        ..Default::default()
                    },
                    false,
                )
                .await
                .expect("create ai-vs-ai room");

            // Spectator joins with open_hands = true (using empty-code browser spectate path too).
            let (tx, mut rx) = mpsc::unbounded_channel();
            let mut spec_id = WsIdentity {
                client_id: 2,
                hello_received: true,
                game_code: None,
                player_id: None,
                is_spectator: false,
            };
            dispatch_ws_message(
                &app,
                &mut spec_id,
                &tx,
                ClientMessage::SpectatorJoin {
                    game_code: room.game_code.clone(),
                },
                None,
                false,
            )
            .await;

            let started = rx.recv().await.expect("spectator GameStarted");
            match started.message {
                ServerMessage::GameStarted {
                    your_player,
                    state,
                    legal_actions,
                    full_key,
                    ..
                } => {
                    assert_eq!(your_player, SPECTATOR_PLAYER_ID);
                    assert!(legal_actions.is_empty());
                    assert!(
                        full_key.is_none(),
                        "implicit spectator join omits full_key for GameProvider.tsx compatibility"
                    );
                    // Open-hands: BOTH AIs' hands MUST be visible face-up!
                    for seat in 0..2 {
                        assert!(!state.players[seat].hand.is_empty());
                        for id in &state.players[seat].hand {
                            let obj = state.objects.get(id).unwrap();
                            assert_ne!(obj.name, "Hidden Card");
                            assert!(obj.display_visible_to_viewer);
                        }
                        // Libraries MUST remain strictly redacted!
                        for id in &state.players[seat].library {
                            let obj = state.objects.get(id).unwrap();
                            assert_eq!(obj.name, "Hidden Card");
                            assert!(!obj.display_visible_to_viewer);
                        }
                    }
                }
                other => panic!("expected spectator GameStarted, got {other:?}"),
            }

            // Verify ZERO hidden-information leakage to AI `encode_state` even with open_hands = true:
            // Mutating opponent's hidden hand & library order must produce bit-identical `encode_state`.
            {
                let inner = room.inner.lock().await;
                let raw = &inner.state;
                let enc_orig = encode_state(
                    raw,
                    PlayerId(0),
                    &room.seat_decks[0].deck_profile,
                    app.oracle.as_ref().as_ref(),
                );
                let mut mutated = raw.clone();
                let opp_hand: Vec<ObjectId> =
                    mutated.players[1].hand.iter().copied().collect();
                for id in opp_hand {
                    if let Some(obj) = mutated.objects.get_mut(&id) {
                        obj.name = "Mutated Hidden Card".to_string();
                        obj.power = Some(99);
                        obj.toughness = Some(99);
                    }
                }
                let rev_lib: Vec<ObjectId> =
                    mutated.players[1].library.iter().copied().rev().collect();
                mutated.players[1].library = rev_lib.into_iter().collect();
                let enc_mut = encode_state(
                    &mutated,
                    PlayerId(0),
                    &room.seat_decks[0].deck_profile,
                    app.oracle.as_ref().as_ref(),
                );
                assert_eq!(enc_orig.global, enc_mut.global);
                assert_eq!(enc_orig.opponents, enc_mut.opponents);
                assert_eq!(enc_orig.entities, enc_mut.entities);
                assert_eq!(enc_orig.entity_object_ids, enc_mut.entity_object_ids);
            }

            // Step AI moves and verify spectator receives live StateUpdates & telemetry is emitted.
            let t1 = step_ai_once(&app, &room)
                .await
                .expect("step 1")
                .expect("telemetry 1");
            let u1 = rx.recv().await.expect("spectator StateUpdate 1");
            assert!(matches!(u1.message, ServerMessage::StateUpdate { .. }));
            assert!(!t1.chosen_desc.is_empty());

            let t2 = step_ai_once(&app, &room)
                .await
                .expect("step 2")
                .expect("telemetry 2");
            let u2 = rx.recv().await.expect("spectator StateUpdate 2");
            assert!(matches!(u2.message, ServerMessage::StateUpdate { .. }));
            assert_eq!(t2.seq, t1.seq + 1);

            // Verify toggling open_hands = false via API helper immediately re-hides both AIs' hands.
            {
                let mut inner = room.inner.lock().await;
                inner.open_hands = false;
                inner.state_revision += 1;
                broadcast_state_update_locked(&room, &mut inner, &[], &[], None);
            }
            let u_closed = rx.recv().await.expect("spectator closed-hands update");
            match u_closed.message {
                ServerMessage::StateUpdate { state, .. } => {
                    for seat in 0..2 {
                        for id in &state.players[seat].hand {
                            let obj = state.objects.get(id).unwrap();
                            assert_eq!(obj.name, "Hidden Card");
                            assert!(!obj.display_visible_to_viewer);
                        }
                    }
                }
                other => panic!("expected StateUpdate, got {other:?}"),
            }

            let history = room.telemetry(10).await;
            assert_eq!(history.len(), 2);
        });
    }

    #[test]
    fn http_routes_config_info_match_control_and_telemetry() {
        run_async_16mb(async {
            let Some(app) = test_app_state() else {
                eprintln!("skipping test: card-data.json or decks not present");
                return;
            };

            // 1. GET /config.js
            let mut hdrs = HeaderMap::new();
            hdrs.insert(header::HOST, HeaderValue::from_static("127.0.0.1:9374"));
            let cfg_resp = config_js_handler(hdrs.clone(), State(Arc::clone(&app))).await;
            assert_eq!(cfg_resp.status(), StatusCode::OK);
            let cfg_bytes = axum::body::to_bytes(cfg_resp.into_body(), 4096)
                .await
                .expect("read config.js body");
            let cfg_str = String::from_utf8(cfg_bytes.to_vec()).unwrap();
            assert!(cfg_str.contains("window.__PHASE_CONFIG__"));
            assert!(cfg_str.contains("ws://127.0.0.1:9374/ws"));

            // 2. GET /az fallback HTML
            let az_resp = shell_html_handler(State(Arc::clone(&app))).await;
            assert_eq!(az_resp.status(), StatusCode::OK);

            // 3. GET /az/api/info
            let info = api_info_handler(hdrs.clone(), State(Arc::clone(&app))).await.0;
            assert!(!info.decks.is_empty());
            assert!(info.models.iter().any(|m| m.path == "uniform"));
            assert_eq!(info.protocol_version, PROTOCOL_VERSION);

            // 4. POST /az/api/match (AI vs AI, paused so deterministic)
            let created = api_create_match_handler(
                hdrs.clone(),
                State(Arc::clone(&app)),
                Json(CreateMatchRequest {
                    mode: Some("ai-vs-ai".to_string()),
                    seat0_kind: Some("v10_searchless".to_string()),
                    seat1_kind: Some("phase_ai:easy".to_string()),
                    seat0_deck: Some("RedDeckWins".to_string()),
                    seat1_deck: Some("AzoriusControl".to_string()),
                    seat0_model: Some("uniform".to_string()),
                    step_delay_ms: Some(150),
                    open_hands: Some(true),
                    paused: Some(true),
                    seed: Some(777),
                    ..Default::default()
                }),
            )
            .await
            .expect("POST /az/api/match")
            .0;
            assert!(created.iframe_url.contains("mode=spectate"));
            assert!(created.status.paused);
            assert!(created.status.open_hands);

            // 5. POST /az/api/control: speed, open_hands, step, swap_rematch, stop
            let speed_res = api_control_handler(
                hdrs.clone(),
                State(Arc::clone(&app)),
                Json(ControlRequest {
                    action: "speed".to_string(),
                    game_code: Some(created.game_code.clone()),
                    step_delay_ms: Some(400),
                    open_hands: None,
                }),
            )
            .await
            .expect("speed control")
            .0;
            assert_eq!(speed_res.status.step_delay_ms, 400);

            let hands_res = api_control_handler(
                hdrs.clone(),
                State(Arc::clone(&app)),
                Json(ControlRequest {
                    action: "open_hands".to_string(),
                    game_code: Some(created.game_code.clone()),
                    step_delay_ms: None,
                    open_hands: Some(false),
                }),
            )
            .await
            .expect("open_hands control")
            .0;
            assert!(!hands_res.status.open_hands);

            let swap_res = api_control_handler(
                hdrs.clone(),
                State(Arc::clone(&app)),
                Json(ControlRequest {
                    action: "swap_rematch".to_string(),
                    game_code: Some(created.game_code.clone()),
                    step_delay_ms: Some(500),
                    open_hands: Some(true),
                }),
            )
            .await
            .expect("swap_rematch")
            .0;
            assert_ne!(swap_res.game_code.as_deref(), Some(created.game_code.as_str()));
            assert_eq!(swap_res.status.seat0_deck, created.status.seat1_deck);
            assert_eq!(swap_res.status.seat1_deck, created.status.seat0_deck);
            assert_eq!(swap_res.status.seat0_kind, created.status.seat1_kind);
            assert_eq!(swap_res.status.seat1_kind, created.status.seat0_kind);

            // Stop active room cleanly.
            let stop_res = api_control_handler(
                hdrs,
                State(Arc::clone(&app)),
                Json(ControlRequest {
                    action: "stop".to_string(),
                    game_code: swap_res.game_code.clone(),
                    step_delay_ms: None,
                    open_hands: None,
                }),
            )
            .await
            .expect("stop control")
            .0;
            assert!(stop_res.status.stopped);

            // 6. GET /az/api/telemetry
            let telem = api_telemetry_handler(
                Query(TelemetryQuery {
                    game_code: swap_res.game_code,
                    limit: Some(10),
                }),
                State(Arc::clone(&app)),
            )
            .await
            .0;
            assert!(telem.status.is_some());
        });
    }
}
