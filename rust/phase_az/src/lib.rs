//! `phase-az`: Native Rust AlphaZero engine bridge on top of `phase.rs`.
//!
//! Provides strictly player-visible V9 state/action encoding, `.dck` deck loading
//! and match initialization, thread-safe native ONNX Runtime dual-graph inference,
//! O(1)-fork Gumbel PUCT MCTS, trajectory serialization, hybrid self-play, and paired Arena.

#![recursion_limit = "512"]

pub mod arena;
pub mod combat_candidates;
pub mod decks;
pub mod features;
pub mod mcts;
pub mod onnx_eval;
pub mod reanalyze;
pub mod selfplay;
#[cfg(feature = "serve")]
pub mod server;
pub mod trajectory;
pub mod types;
