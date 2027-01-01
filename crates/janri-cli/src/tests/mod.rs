pub(super) use super::*;
use crate::bot::{LiveMjaiSession, handle_mjai_json_line, serve_mjai_stream};
use crate::cli_args::parse_ruleset_mix;
use crate::review::{
    BlunderSeverity, DetectedLogFormat, ReviewFormat, convert_log_to_mjai_events,
    decode_tenhou_16bit_meld, evaluate_game_review, read_log_file_text, render_review_report,
};
use crate::riichi_dev::{
    MatchLogRecord, RiichiDevConfig, build_riichi_dev_response_json, compute_hero_final_rank,
    decode_jwt_identity, decode_observation_events, run_riichi_dev_daemon,
};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use clap::CommandFactory;
use flate2::Compression;
use flate2::write::GzEncoder;
pub(super) use janri_core::{DecisionPhase, MjaiEvent, RankWeights};
pub(super) use janri_shanten::Tile34;
use serde_json::{Value, json};
pub(super) use std::io::{BufReader, BufWriter, Write};
pub(super) use std::net::TcpListener;
pub(super) use std::path::PathBuf;
pub(super) use std::thread;
use tungstenite::Message;
use tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};

pub(super) fn unique_cli_test_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("janri_cli_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn make_tiny_test_weights(seed: u64) -> JanriWeights {
    JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed)
}

pub(super) fn make_tiny_v2_ftt_weights(seed: u64) -> JanriWeights {
    JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed)
}

pub(super) fn ingest_mjai_lines(session: &mut bot::LiveMjaiSession, lines: &[&str]) {
    for line in lines {
        let ev: janri_core::MjaiEvent = serde_json::from_str(line).unwrap();
        session.ingest_event(&ev).unwrap();
    }
}

mod cli_and_board;
mod live_bot_and_riichi_dev;
mod review_and_parsers;
mod sanma;
