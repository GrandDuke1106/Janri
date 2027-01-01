//! Native `rustls` WebSocket 24/7 Ranked & Validation Daemon for `riichi.dev` (`https://riichi.dev`).
//!
//! Implements:
//! - Bearer JWT header authentication & Base64Url payload identity extraction (`decode_jwt_identity`);
//! - `wss://game.riichi.dev/ws/validate` -> `<state_dir>/<bot_id>.validated` -> `wss://game.riichi.dev/ws/ranked` lifecycle;
//! - Non-blocking read-timeout `20s` Ping / `30s` Pong dead-connection watchdog & exponential backoff reconnect;
//! - Base64 `observation` decoding (primary `{"player_id": ..., "events": [...]}` JSON + fallback JSONL);
//! - Zero-forfeit `possible_actions` alignment (`tsumogiri` boolean alignment, `consumed` aka/order alignment,
//!   and neural probability fallback) with single-layer top-level `"request_id"` injection;
//! - Structured `matches.jsonl` game outcome logging with strict initial-seat tie-breaking (`0 < 1 < 2 < 3`).

use crate::bot::{LiveMjaiSession, is_known_mjai_event_type};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD_NO_PAD, URL_SAFE_NO_PAD};
use chrono::Utc;
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent, RankWeights, RulesetConfig,
    V2Action, V2LegalMask, V2TileFamily, v2_action_to_mjai_response,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration, v2_gated_action_score,
};
use janri_search::SearchConfig;
use janri_shanten::{MjaiTile, Tile34, Tile136};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tungstenite::client::IntoClientRequest;
use tungstenite::http::HeaderValue;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error as WsError, Message, WebSocket};

pub const DEFAULT_VALIDATE_ENDPOINT: &str = "wss://game.riichi.dev/ws/validate";
pub const DEFAULT_RANKED_ENDPOINT: &str = "wss://game.riichi.dev/ws/ranked";

/// Extracted bot metadata from a `riichi.dev` JWT token payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JwtIdentity {
    pub bot_id: String,
    pub name: String,
}

/// Structured match completion record appended to `matches.jsonl` upon `"end_game"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchLogRecord {
    pub timestamp: String,
    pub bot_id: String,
    pub hero_seat: u8,
    pub rank: u8,
    pub scores: [i32; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltas: Option<Vec<f64>>,
    pub names: Vec<String>,
}

/// Runtime configuration for `janri riichi-dev`.
#[derive(Clone, Debug)]
pub struct RiichiDevConfig {
    pub token: String,
    pub rules: RulesetConfig,
    pub explicit_ruleset_override: bool,
    pub endpoint_override: Option<String>,
    pub validate_first: bool,
    pub validate_only: bool,
    pub auto_reconnect: bool,
    pub state_dir: PathBuf,
    pub matches_log: PathBuf,
    pub gating: InferenceGatingConfig,
    pub search_cfg: Option<SearchConfig>,
    pub max_ranked_matches: Option<usize>,
    pub ping_interval: Duration,
    pub pong_timeout: Duration,
    pub socket_read_timeout: Duration,
}

impl RiichiDevConfig {
    pub fn resolve_endpoints(&self) -> (String, String) {
        let Some(ref raw) = self.endpoint_override else {
            return (
                DEFAULT_VALIDATE_ENDPOINT.to_string(),
                DEFAULT_RANKED_ENDPOINT.to_string(),
            );
        };
        let trimmed = raw.trim_end_matches('/');
        if let Some(prefix) = trimmed.strip_suffix("/ws/validate") {
            let val_url = format!("{prefix}/ws/validate");
            let rank_url = if self.validate_only {
                val_url.clone()
            } else {
                format!("{prefix}/ws/ranked")
            };
            (val_url, rank_url)
        } else if let Some(prefix) = trimmed.strip_suffix("/ws/ranked") {
            (
                format!("{prefix}/ws/validate"),
                format!("{prefix}/ws/ranked"),
            )
        } else if url::Url::parse(trimmed)
            .ok()
            .is_some_and(|u| u.path().is_empty() || u.path() == "/")
        {
            (
                format!("{trimmed}/ws/validate"),
                format!("{trimmed}/ws/ranked"),
            )
        } else {
            (trimmed.to_string(), trimmed.to_string())
        }
    }
}

fn fnv1a_hash_prefix(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes().iter().take(32) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn sanitize_bot_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() {
        format!("bot_{:016x}", fnv1a_hash_prefix(raw))
    } else {
        trimmed.to_string()
    }
}

fn decode_base64_flexible(segment: &str) -> Result<Vec<u8>> {
    let clean: String = segment
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let no_pad = clean.trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(no_pad)
        .or_else(|_| STANDARD_NO_PAD.decode(no_pad))
        .context("failed to decode Base64 payload")
}

/// Decode a JWT token's 2nd Base64Url payload segment to extract `(bot_id, name)`.
///
/// Checks `"bot_id"`, `"sub"`, `"id"` for `bot_id` (falling back to a deterministic hash of the
/// token prefix) and `"name"`, `"bot_name"` for `name` (falling back to `"janri"`).
pub fn decode_jwt_identity(token: &str) -> JwtIdentity {
    let raw = token.trim();
    let stripped = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .unwrap_or(raw)
        .trim();

    let fallback_id = format!("bot_{:016x}", fnv1a_hash_prefix(stripped));
    let mut parts = stripped.split('.');
    let _header = parts.next();
    let Some(payload_seg) = parts.next() else {
        return JwtIdentity {
            bot_id: fallback_id,
            name: "janri".to_string(),
        };
    };

    let Ok(bytes) = decode_base64_flexible(payload_seg) else {
        return JwtIdentity {
            bot_id: fallback_id,
            name: "janri".to_string(),
        };
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return JwtIdentity {
            bot_id: fallback_id,
            name: "janri".to_string(),
        };
    };

    let bot_id = ["bot_id", "sub", "id"]
        .into_iter()
        .find_map(|key| match val.get(key) {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(sanitize_bot_id(s)),
            Some(Value::Number(n)) => Some(sanitize_bot_id(&n.to_string())),
            _ => None,
        })
        .unwrap_or(fallback_id);

    let name = ["name", "bot_name"]
        .into_iter()
        .find_map(|key| match val.get(key) {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
            _ => None,
        })
        .unwrap_or_else(|| "janri".to_string());

    JwtIdentity { bot_id, name }
}

fn parse_tolerant_mjai_event_value(val: Value, ctx_label: &str) -> Result<Option<MjaiEvent>> {
    if let Some(kind) = val.get("type").and_then(Value::as_str)
        && !is_known_mjai_event_type(kind)
    {
        eprintln!("[riichi.dev] ignoring unknown extension event type '{kind}' in {ctx_label}");
        return Ok(None);
    }
    let ev: MjaiEvent = serde_json::from_value(val)
        .with_context(|| format!("failed parsing mjai event in {ctx_label}"))?;
    Ok(Some(ev))
}

fn decode_riichienv_tile(v: &Value) -> Option<String> {
    if let Some(id64) = v.as_u64() {
        let id = u8::try_from(id64).ok()?;
        let card = Tile136::new(id)?;
        // Exact Tile136 red-five mapping: 16 -> 5mr, 52 -> 5pr, 88 -> 5sr.
        return Some(card.tile34().to_mjai_str(card.is_aka()).to_string());
    }
    if let Some(s) = v.as_str() {
        let (t, aka) = parse_known_tile(s).ok()?;
        return Some(t.to_mjai_str(aka).to_string());
    }
    None
}

fn decode_single_embedded_action(
    elem: &Value,
    default_actor: u8,
    num_players: u8,
) -> Option<Value> {
    let obj = elem.as_object()?;
    if let Some(kind) = obj.get("type").and_then(Value::as_str) {
        if !is_known_mjai_event_type(kind) {
            return None;
        }
        if kind == "dahai" {
            parse_value_tile(obj.get("pai"))?;
        }
        return Some(elem.clone());
    }

    let act_type = obj
        .get("action_type")?
        .as_str()?
        .trim()
        .to_ascii_lowercase();
    let actor = obj
        .get("actor")
        .or_else(|| obj.get("player_id"))
        .and_then(Value::as_u64)
        .and_then(|n| u8::try_from(n).ok())
        .unwrap_or(default_actor);
    let np = if num_players == 3 { 3u8 } else { 4u8 };
    let target = obj
        .get("target")
        .or_else(|| obj.get("from_who"))
        .and_then(Value::as_u64)
        .and_then(|n| u8::try_from(n).ok())
        .unwrap_or((actor + np - 1) % np);
    let tile_opt = obj
        .get("tile")
        .or_else(|| obj.get("pai"))
        .filter(|v| !v.is_null());
    let cons_opt = obj
        .get("consume_tiles")
        .or_else(|| obj.get("consumed"))
        .and_then(Value::as_array);

    match act_type.as_str() {
        "discard" | "dahai" => {
            let pai = decode_riichienv_tile(tile_opt?)?;
            let tsumogiri = obj
                .get("tsumogiri")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Some(json!({
                "type": "dahai",
                "actor": actor,
                "pai": pai,
                "tsumogiri": tsumogiri,
            }))
        }
        "riichi" | "reach" => {
            if tile_opt.is_some() {
                // Ambiguous combined riichi+tile representation; decline partial fallback
                return None;
            }
            Some(json!({ "type": "reach", "actor": actor }))
        }
        "chi" | "pon" => {
            let pai = decode_riichienv_tile(tile_opt?)?;
            let arr = cons_opt?;
            if arr.len() != 2 {
                return None;
            }
            let c0 = decode_riichienv_tile(&arr[0])?;
            let c1 = decode_riichienv_tile(&arr[1])?;
            Some(json!({
                "type": act_type,
                "actor": actor,
                "target": target,
                "pai": pai,
                "consumed": [c0, c1],
            }))
        }
        "daiminkan" | "minkan" | "open_kan" => {
            let pai = decode_riichienv_tile(tile_opt?)?;
            let arr = cons_opt?;
            if arr.len() != 3 {
                return None;
            }
            let c0 = decode_riichienv_tile(&arr[0])?;
            let c1 = decode_riichienv_tile(&arr[1])?;
            let c2 = decode_riichienv_tile(&arr[2])?;
            Some(json!({
                "type": "daiminkan",
                "actor": actor,
                "target": target,
                "pai": pai,
                "consumed": [c0, c1, c2],
            }))
        }
        "ankan" | "closed_kan" => {
            let consumed = if let Some(arr) = cons_opt {
                if arr.len() != 4 {
                    return None;
                }
                vec![
                    decode_riichienv_tile(&arr[0])?,
                    decode_riichienv_tile(&arr[1])?,
                    decode_riichienv_tile(&arr[2])?,
                    decode_riichienv_tile(&arr[3])?,
                ]
            } else {
                let pai = decode_riichienv_tile(tile_opt?)?;
                let (t34, _) = parse_known_tile(&pai).ok()?;
                let has_aka = t34.is_five();
                vec![
                    t34.to_mjai_str(has_aka).to_string(),
                    t34.to_mjai_str(false).to_string(),
                    t34.to_mjai_str(false).to_string(),
                    t34.to_mjai_str(false).to_string(),
                ]
            };
            Some(json!({
                "type": "ankan",
                "actor": actor,
                "consumed": consumed,
            }))
        }
        "kakan" | "added_kan" | "shouminkan" => {
            let pai = decode_riichienv_tile(tile_opt?)?;
            let consumed = if let Some(arr) = cons_opt {
                if arr.len() != 3 {
                    return None;
                }
                vec![
                    decode_riichienv_tile(&arr[0])?,
                    decode_riichienv_tile(&arr[1])?,
                    decode_riichienv_tile(&arr[2])?,
                ]
            } else {
                let (t34, added_aka) = parse_known_tile(&pai).ok()?;
                let pon_aka = t34.is_five() && !added_aka;
                vec![
                    t34.to_mjai_str(pon_aka).to_string(),
                    t34.to_mjai_str(false).to_string(),
                    t34.to_mjai_str(false).to_string(),
                ]
            };
            Some(json!({
                "type": "kakan",
                "actor": actor,
                "pai": pai,
                "consumed": consumed,
            }))
        }
        "hora" | "ron" | "tsumo" | "agari" => Some(json!({ "type": "hora", "actor": actor })),
        "kita" | "nuki" | "pei" => Some(json!({ "type": "kita", "actor": actor, "pai": "N" })),
        "ryukyoku" | "kyushukyuhai" | "nine_terminals" => {
            Some(json!({ "type": "ryukyoku", "actor": actor }))
        }
        "pass" | "skip" | "none" => Some(json!({ "type": "none" })),
        _ => None,
    }
}

fn decode_embedded_legal_actions(
    obs_val: &Value,
    actor: u8,
    num_players: u8,
) -> Option<Vec<Value>> {
    let arr = obs_val
        .get("possible_actions")
        .or_else(|| obs_val.get("legal_actions"))
        .and_then(Value::as_array)?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        // Require 100% unambiguous decoding of every single candidate; never treat a partial list as complete.
        out.push(decode_single_embedded_action(elem, actor, num_players)?);
    }
    Some(out)
}

/// Decoded `(player_id, events, embedded_legal_actions)` tuple from a Base64 `"observation"` frame.
pub type DecodedObservationBundle = (Option<u8>, Vec<MjaiEvent>, Option<Vec<Value>>);

/// Decode a Base64-encoded `"observation"` field into `(player_id, events, embedded_legal_actions)`
/// using the default 4-player table modulus for omitted `target` fields.
pub fn decode_observation_bundle(
    observation_b64: &str,
    default_actor: u8,
) -> Result<DecodedObservationBundle> {
    decode_observation_bundle_for_players(observation_b64, default_actor, 4)
}

/// Decode a Base64-encoded `"observation"` field for `num_players` (`3` for Sanma, `4` for 4P Riichi).
pub fn decode_observation_bundle_for_players(
    observation_b64: &str,
    default_actor: u8,
    num_players: u8,
) -> Result<DecodedObservationBundle> {
    if observation_b64.trim().is_empty() {
        return Ok((None, Vec::new(), None));
    }
    let bytes = STANDARD_NO_PAD
        .decode(
            observation_b64
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect::<String>()
                .trim_end_matches('='),
        )
        .or_else(|_| decode_base64_flexible(observation_b64))
        .context("failed to Base64-decode riichi.dev observation")?;

    let text = String::from_utf8(bytes).context("riichi.dev observation is not valid UTF-8")?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((None, Vec::new(), None));
    }

    if let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(events_arr) = val.get("events").and_then(Value::as_array)
    {
        let player_id = val
            .get("player_id")
            .or_else(|| val.get("seat"))
            .or_else(|| val.get("id"))
            .and_then(Value::as_u64)
            .and_then(|n| u8::try_from(n).ok());
        let eff_actor = player_id.filter(|&p| p < 4).unwrap_or(default_actor);
        let embedded_actions = decode_embedded_legal_actions(&val, eff_actor, num_players);

        let mut events = Vec::with_capacity(events_arr.len());
        for (idx, item) in events_arr.iter().enumerate() {
            if let Some(ev_str) = item.as_str() {
                for line in ev_str.lines() {
                    let l = line.trim();
                    if !l.is_empty() {
                        let parsed_v: Value = serde_json::from_str(l).with_context(|| {
                            format!("failed parsing observation events[{idx}] JSON: {l}")
                        })?;
                        if let Some(ev) =
                            parse_tolerant_mjai_event_value(parsed_v, &format!("events[{idx}]"))?
                        {
                            events.push(ev);
                        }
                    }
                }
            } else if item.is_object() {
                if let Some(ev) =
                    parse_tolerant_mjai_event_value(item.clone(), &format!("events[{idx}]"))?
                {
                    events.push(ev);
                }
            } else {
                bail!("unexpected element in observation.events[{idx}]: {item}");
            }
        }
        return Ok((player_id, events, embedded_actions));
    }

    let mut events = Vec::new();
    for (line_idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let parsed_v: Value = serde_json::from_str(l).with_context(|| {
            format!(
                "failed parsing fallback JSONL observation line {}: {l}",
                line_idx + 1
            )
        })?;
        if let Some(ev) =
            parse_tolerant_mjai_event_value(parsed_v, &format!("fallback line {}", line_idx + 1))?
        {
            events.push(ev);
        }
    }
    Ok((None, events, None))
}

/// Decode a Base64-encoded `"observation"` field from a `riichi.dev` `"request_action"` frame.
pub fn decode_observation_events(observation_b64: &str) -> Result<(Option<u8>, Vec<MjaiEvent>)> {
    let (pid, events, _) = decode_observation_bundle(observation_b64, 0)?;
    Ok((pid, events))
}

fn clone_without_request_id(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut copy = map.clone();
            copy.remove("request_id");
            Value::Object(copy)
        }
        other => other.clone(),
    }
}

fn parse_value_tile(v: Option<&Value>) -> Option<(Tile34, bool)> {
    let s = v?.as_str()?;
    match Tile34::parse_mjai(s) {
        Some(MjaiTile::Known { tile, is_aka }) => Some((tile, is_aka)),
        _ => None,
    }
}

fn parse_consumed_multiset(v: Option<&Value>) -> Option<Vec<(Tile34, bool)>> {
    let arr = v?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let (t, aka) = parse_value_tile(Some(elem))?;
        out.push((t, aka));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Some(out)
}

fn parse_consumed_tile34_multiset(v: Option<&Value>) -> Option<Vec<Tile34>> {
    let arr = v?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let (t, _) = parse_value_tile(Some(elem))?;
        out.push(t);
    }
    out.sort();
    Some(out)
}

/// Map a candidate `mjai` JSON action object from `possible_actions` into Janri's canonical 46-action space.
pub fn mjai_value_to_canonical_action(cand: &Value, kyoku: Option<&KyokuState>) -> Option<Action> {
    let kind = cand.get("type")?.as_str()?;
    match kind {
        "none" => Some(Action::PASS),
        "reach" => Some(Action::REACH),
        "hora" => Some(Action::HORA),
        "ryukyoku" => Some(Action::RYUKYOKU),
        "dahai" => {
            let (tile, is_aka) = parse_value_tile(cand.get("pai"))?;
            Some(Action::from_discard(tile, is_aka))
        }
        "pon" => Some(Action::PON),
        "daiminkan" => Some(Action::KAN),
        "ankan" => {
            if kyoku.is_some_and(|ks| ks.phase.is_kan_select()) {
                let first = cand.get("consumed")?.as_array()?.first()?;
                let (tile, _) = parse_value_tile(Some(first))?;
                Some(Action::from_kan_tile(tile))
            } else {
                Some(Action::KAN)
            }
        }
        "kakan" => {
            if kyoku.is_some_and(|ks| ks.phase.is_kan_select()) {
                let (tile, _) = parse_value_tile(cand.get("pai"))?;
                Some(Action::from_kan_tile(tile))
            } else {
                Some(Action::KAN)
            }
        }
        "chi" => {
            let pai_str = cand.get("pai")?.as_str()?;
            let arr = cand.get("consumed")?.as_array()?;
            if arr.len() != 2 {
                return None;
            }
            let consumed = [arr[0].as_str()?.to_string(), arr[1].as_str()?.to_string()];
            let (_, _, chi_act, _) = decode_mjai_chi(pai_str, &consumed).ok()?;
            Some(chi_act)
        }
        _ => {
            if let Some(pai_s) = cand.get("pai").and_then(Value::as_str)
                && let Ok((t, aka)) = parse_known_tile(pai_s)
            {
                return Some(Action::from_discard(t, aka));
            }
            None
        }
    }
}

fn match_chosen_against_allowed(chosen_val: &Value, allowed: &[Value]) -> Option<Value> {
    let chosen_clean = clone_without_request_id(chosen_val);

    // 1. Exact structural match (ignoring `"request_id"`).
    for cand in allowed {
        if clone_without_request_id(cand) == chosen_clean {
            return Some(cand.clone());
        }
    }

    let chosen_type = chosen_clean.get("type").and_then(Value::as_str)?;

    // 1b. `"hora" | "reach" | "ryukyoku" | "none"`: match by `"type"` (and `"actor"` if present on both),
    //     because `riichi.dev` server `"hora"` omits `"pai"` and `"ryukyoku"` uses server-specific `"reason"`.
    //     Guarantees `janri-search` `Hora`/`Pass`/`Reach` decisions are never overridden by raw-policy fallback.
    if matches!(chosen_type, "kita" | "nuki") {
        let c_actor = chosen_clean.get("actor").and_then(Value::as_u64);
        for cand in allowed {
            if !cand
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "kita" | "nuki"))
            {
                continue;
            }
            let cand_actor = cand.get("actor").and_then(Value::as_u64);
            if let (Some(a1), Some(a2)) = (c_actor, cand_actor)
                && a1 != a2
            {
                continue;
            }
            return Some(cand.clone());
        }
    }

    if matches!(chosen_type, "hora" | "reach" | "ryukyoku" | "none") {
        let c_actor = chosen_clean.get("actor").and_then(Value::as_u64);
        for cand in allowed {
            if cand.get("type").and_then(Value::as_str) != Some(chosen_type) {
                continue;
            }
            let cand_actor = cand.get("actor").and_then(Value::as_u64);
            if let (Some(a1), Some(a2)) = (c_actor, cand_actor)
                && a1 != a2
            {
                continue;
            }
            return Some(cand.clone());
        }
    }

    // 2. `"dahai"`: align `"tsumogiri"` boolean & equivalent aka string (`"0m"` vs `"5mr"`).
    if chosen_type == "dahai"
        && let Some((c_tile, c_aka)) = parse_value_tile(chosen_clean.get("pai"))
    {
        let c_actor = chosen_clean.get("actor").and_then(Value::as_u64);
        for cand in allowed {
            if cand.get("type").and_then(Value::as_str) != Some("dahai") {
                continue;
            }
            let cand_actor = cand.get("actor").and_then(Value::as_u64);
            if let (Some(a1), Some(a2)) = (c_actor, cand_actor)
                && a1 != a2
            {
                continue;
            }
            if parse_value_tile(cand.get("pai")) == Some((c_tile, c_aka)) {
                return Some(cand.clone());
            }
        }
        // Secondary `"dahai"` check: if hero holds red vs normal 5 and server only allowed one variant of that Tile34
        for cand in allowed {
            if cand.get("type").and_then(Value::as_str) == Some("dahai")
                && parse_value_tile(cand.get("pai")).map(|(t, _)| t) == Some(c_tile)
            {
                return Some(cand.clone());
            }
        }
    }

    // 3. `"pon" | "chi" | "daiminkan" | "ankan" | "kakan"`: align `"consumed"` ordering and aka notation.
    if matches!(chosen_type, "pon" | "chi" | "daiminkan" | "ankan" | "kakan") {
        let c_pai = parse_value_tile(chosen_clean.get("pai"));
        let c_exact_ms = parse_consumed_multiset(chosen_clean.get("consumed"));
        let c_t34_ms = parse_consumed_tile34_multiset(chosen_clean.get("consumed"));

        // Pass 3a: exact `(Tile34, is_aka)` multiset match (reconciles `consumed` array ordering).
        for cand in allowed {
            if cand.get("type").and_then(Value::as_str) != Some(chosen_type) {
                continue;
            }
            let cand_pai = parse_value_tile(cand.get("pai"));
            let cand_ms = parse_consumed_multiset(cand.get("consumed"));
            if cand_pai == c_pai && c_exact_ms.is_some() && cand_ms == c_exact_ms {
                return Some(cand.clone());
            }
        }

        // Pass 3b: `Tile34` multiset match (reconciles aka vs non-aka `consumed` / `pai` representation).
        for cand in allowed {
            if cand.get("type").and_then(Value::as_str) != Some(chosen_type) {
                continue;
            }
            let pai_t34_matches = match (c_pai, parse_value_tile(cand.get("pai"))) {
                (Some((t1, _)), Some((t2, _))) => t1 == t2,
                (None, None) => true,
                _ => false,
            };
            let cand_t34_ms = parse_consumed_tile34_multiset(cand.get("consumed"));
            if pai_t34_matches && c_t34_ms.is_some() && cand_t34_ms == c_t34_ms {
                return Some(cand.clone());
            }
        }
    }

    None
}

/// Align a candidate [`MjaiEvent`] against `possible_actions` (guaranteeing 0.00% illegal-action
/// forfeit) and inject `"request_id"` directly as a top-level key of the single-layer `mjai` JSON object.
pub fn build_riichi_dev_response_json(
    chosen_ev: &MjaiEvent,
    request_id: &str,
    possible_actions: Option<&[Value]>,
    maybe_out: Option<&InferenceOutput>,
    session: &LiveMjaiSession,
    engine: &InferenceEngine,
) -> Result<Value> {
    let req_val = Value::String(request_id.to_string());
    build_riichi_dev_response_json_value(
        chosen_ev,
        &req_val,
        possible_actions,
        maybe_out,
        session,
        engine,
    )
}

pub fn build_riichi_dev_response_json_value(
    chosen_ev: &MjaiEvent,
    request_id_val: &Value,
    possible_actions: Option<&[Value]>,
    maybe_out: Option<&InferenceOutput>,
    session: &LiveMjaiSession,
    engine: &InferenceEngine,
) -> Result<Value> {
    let chosen_val = serde_json::to_value(chosen_ev)?;

    let selected_val = match possible_actions {
        Some(allowed) if !allowed.is_empty() => {
            if let Some(aligned) = match_chosen_against_allowed(&chosen_val, allowed) {
                aligned
            } else {
                select_best_allowed_fallback(allowed, maybe_out, session, engine)
            }
        }
        _ => chosen_val,
    };

    let mut obj_map = match selected_val {
        Value::Object(map) => map,
        _ => {
            let mut fallback = Map::new();
            fallback.insert("type".to_string(), Value::String("none".to_string()));
            fallback
        }
    };
    obj_map.insert("request_id".to_string(), request_id_val.clone());
    Ok(Value::Object(obj_map))
}

fn select_best_allowed_fallback(
    allowed: &[Value],
    maybe_out: Option<&InferenceOutput>,
    session: &LiveMjaiSession,
    engine: &InferenceEngine,
) -> Value {
    if engine.generation() == ModelGeneration::V2 {
        return select_best_allowed_fallback_v2(allowed, session, engine);
    }

    let kyoku_ref = session.kyoku.as_ref();
    let mapped: Vec<(usize, Action)> = allowed
        .iter()
        .enumerate()
        .filter_map(|(idx, cand)| {
            mjai_value_to_canonical_action(cand, kyoku_ref).map(|act| (idx, act))
        })
        .collect();

    if !mapped.is_empty() {
        let mut allowed_mask = LegalActionMask::EMPTY;
        for &(_, act) in &mapped {
            allowed_mask.set(act);
        }

        // Prefer a fresh masked evaluation over `allowed_mask` if `maybe_out` was absent or
        // none of the `allowed` actions were finite in `maybe_out.masked_log_probs`.
        let custom_out = if maybe_out.is_none_or(|out| {
            mapped
                .iter()
                .all(|&(_, a)| !out.masked_log_probs[a.index()].is_finite())
        }) {
            session.evaluate_custom_mask(engine, allowed_mask)
        } else {
            None
        };

        if let Some(out_ref) = custom_out.as_ref().or(maybe_out) {
            let mut best_idx = None;
            let mut best_score = f32::NEG_INFINITY;
            for &(cand_idx, act) in &mapped {
                let i = act.index();
                let score = if out_ref.masked_log_probs[i].is_finite() {
                    out_ref.masked_log_probs[i]
                } else {
                    out_ref.policy_logits[i] - 1_000.0
                };
                if score > best_score {
                    best_score = score;
                    best_idx = Some(cand_idx);
                }
            }
            if let Some(idx) = best_idx {
                // If fallback chose `Action::KAN` among >= 2 distinct `"ankan"`/`"kakan"` candidates,
                // disambiguate via `kan_select_head` (`evaluate_kan_select_mask`)
                if allowed[idx]
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| matches!(t, "ankan" | "kakan"))
                {
                    let kan_tiles: Vec<(usize, Action)> = allowed
                        .iter()
                        .enumerate()
                        .filter_map(|(ci, cv)| match cv.get("type").and_then(Value::as_str) {
                            Some("ankan") => {
                                let first = cv.get("consumed")?.as_array()?.first()?;
                                let (t, _) = parse_value_tile(Some(first))?;
                                Some((ci, Action::from_kan_tile(t)))
                            }
                            Some("kakan") => {
                                let (t, _) = parse_value_tile(cv.get("pai"))?;
                                Some((ci, Action::from_kan_tile(t)))
                            }
                            _ => None,
                        })
                        .collect();
                    if kan_tiles.len() >= 2 {
                        let mut km = LegalActionMask::EMPTY;
                        for &(_, ka) in &kan_tiles {
                            km.set(ka);
                        }
                        if let Some(ks_out) = session.evaluate_kan_select_mask(engine, km)
                            && let Some(&(best_kan_ci, _)) = kan_tiles.iter().max_by(|a, b| {
                                ks_out.masked_log_probs[a.1.index()]
                                    .total_cmp(&ks_out.masked_log_probs[b.1.index()])
                            })
                        {
                            return allowed[best_kan_ci].clone();
                        }
                    }
                }
                return allowed[idx].clone();
            }
        }
    }

    if let Some(none_entry) = allowed
        .iter()
        .find(|v| v.get("type").and_then(Value::as_str) == Some("none"))
    {
        return none_entry.clone();
    }

    allowed
        .last()
        .cloned()
        .unwrap_or_else(|| json!({ "type": "none" }))
}

pub(crate) fn mjai_value_to_v2_actions(
    cand: &Value,
    kyoku: Option<&KyokuState>,
    hero_seat: u8,
) -> Vec<V2Action> {
    let Some(kind) = cand.get("type").and_then(Value::as_str) else {
        return Vec::new();
    };
    match kind {
        "none" => vec![V2Action::PASS],
        "ryukyoku" => vec![V2Action::KYUUSHU],
        "kita" | "nuki" => vec![V2Action::KITA],
        "reach" => {
            let mut out = Vec::new();
            let is_sanma = kyoku.is_some_and(|ks| ks.rules.is_sanma());
            if let Some(ks) = kyoku {
                let legal = ks.legal_v2_actions(hero_seat);
                for act in legal.iter() {
                    if let Some(janri_core::V2DecodedAction::Tile { family, .. }) = act.decode()
                        && matches!(
                            family,
                            V2TileFamily::RiichiTedashi
                                | V2TileFamily::RiichiTedashiRed
                                | V2TileFamily::RiichiTsumogiri
                                | V2TileFamily::RiichiTsumogiriRed
                        )
                    {
                        out.push(act);
                    }
                }
            }
            if out.is_empty() {
                for t in 0..34u8 {
                    let tile = Tile34(t);
                    if is_sanma && !tile.is_sanma_tile() {
                        continue;
                    }
                    out.push(V2Action::from_tile_family(
                        tile,
                        V2TileFamily::RiichiTedashi,
                    ));
                    out.push(V2Action::from_tile_family(
                        tile,
                        V2TileFamily::RiichiTsumogiri,
                    ));
                    if tile.aka_slot().is_some() {
                        out.push(V2Action::from_tile_family(
                            tile,
                            V2TileFamily::RiichiTedashiRed,
                        ));
                        out.push(V2Action::from_tile_family(
                            tile,
                            V2TileFamily::RiichiTsumogiriRed,
                        ));
                    }
                }
            }
            out
        }
        "dahai" => {
            let Some((tile, is_aka)) = parse_value_tile(cand.get("pai")) else {
                return Vec::new();
            };
            let tg = cand
                .get("tsumogiri")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let in_reach = kyoku.is_some_and(|ks| {
                matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                    || (ks.players[(hero_seat as usize) & 3].reach_declared
                        && !ks.players[(hero_seat as usize) & 3].is_riichi)
            });
            let primary = match (in_reach, tg, is_aka) {
                (false, false, false) => V2TileFamily::Tedashi,
                (false, false, true) => V2TileFamily::TedashiRed,
                (false, true, false) => V2TileFamily::Tsumogiri,
                (false, true, true) => V2TileFamily::TsumogiriRed,
                (true, false, false) => V2TileFamily::RiichiTedashi,
                (true, false, true) => V2TileFamily::RiichiTedashiRed,
                (true, true, false) => V2TileFamily::RiichiTsumogiri,
                (true, true, true) => V2TileFamily::RiichiTsumogiriRed,
            };
            let alt = match (in_reach, !tg, is_aka) {
                (false, false, false) => V2TileFamily::Tedashi,
                (false, false, true) => V2TileFamily::TedashiRed,
                (false, true, false) => V2TileFamily::Tsumogiri,
                (false, true, true) => V2TileFamily::TsumogiriRed,
                (true, false, false) => V2TileFamily::RiichiTedashi,
                (true, false, true) => V2TileFamily::RiichiTedashiRed,
                (true, true, false) => V2TileFamily::RiichiTsumogiri,
                (true, true, true) => V2TileFamily::RiichiTsumogiriRed,
            };
            vec![
                V2Action::from_tile_family(tile, primary),
                V2Action::from_tile_family(tile, alt),
            ]
        }
        "pon" => {
            let Some((tile, _)) = parse_value_tile(cand.get("pai")) else {
                return Vec::new();
            };
            let own_red = cand
                .get("consumed")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|v| parse_value_tile(Some(v)).is_some_and(|(_, aka)| aka))
                });
            vec![V2Action::from_tile_family(
                tile,
                if own_red {
                    V2TileFamily::PonRed
                } else {
                    V2TileFamily::Pon
                },
            )]
        }
        "daiminkan" => parse_value_tile(cand.get("pai"))
            .map(|(tile, _)| vec![V2Action::from_tile_family(tile, V2TileFamily::OpenKan)])
            .unwrap_or_default(),
        "ankan" => cand
            .get("consumed")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|first| parse_value_tile(Some(first)))
            .map(|(tile, _)| vec![V2Action::from_tile_family(tile, V2TileFamily::Kan)])
            .unwrap_or_default(),
        "kakan" => parse_value_tile(cand.get("pai"))
            .map(|(tile, _)| vec![V2Action::from_tile_family(tile, V2TileFamily::Kan)])
            .unwrap_or_default(),
        "chi" => {
            let Some((ct, _)) = parse_value_tile(cand.get("pai")) else {
                return Vec::new();
            };
            let Some(arr) = cand.get("consumed").and_then(Value::as_array) else {
                return Vec::new();
            };
            if arr.len() != 2 {
                return Vec::new();
            }
            let Some((p1, a1)) = parse_value_tile(Some(&arr[0])) else {
                return Vec::new();
            };
            let Some((p2, a2)) = parse_value_tile(Some(&arr[1])) else {
                return Vec::new();
            };
            let own_red = a1 || a2;
            let min_p = p1.0.min(p2.0);
            let max_p = p1.0.max(p2.0);
            let fam = if ct.0 < min_p {
                if own_red {
                    V2TileFamily::ChiLowRed
                } else {
                    V2TileFamily::ChiLow
                }
            } else if ct.0 > max_p {
                if own_red {
                    V2TileFamily::ChiHighRed
                } else {
                    V2TileFamily::ChiHigh
                }
            } else if own_red {
                V2TileFamily::ChiMidRed
            } else {
                V2TileFamily::ChiMid
            };
            vec![V2Action::from_tile_family(ct, fam)]
        }
        "hora" => match kyoku.map(|ks| ks.phase) {
            Some(DecisionPhase::Claim { tile, .. }) => {
                vec![V2Action::from_tile_family(tile, V2TileFamily::Ron)]
            }
            Some(_) => {
                let ks = kyoku.unwrap();
                if let Some((dt, _)) = ks.players[(hero_seat as usize) & 3].last_drawn {
                    vec![V2Action::from_tile_family(dt, V2TileFamily::Tsumo)]
                } else {
                    let is_sanma = ks.rules.is_sanma();
                    (0..34u8)
                        .filter(|&t| !is_sanma || Tile34(t).is_sanma_tile())
                        .map(|t| V2Action::from_tile_family(Tile34(t), V2TileFamily::Tsumo))
                        .collect()
                }
            }
            None => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn select_best_allowed_fallback_v2(
    allowed: &[Value],
    session: &LiveMjaiSession,
    engine: &InferenceEngine,
) -> Value {
    // Clear any speculative `"reach"` follow-up discard armed by the primary policy before
    // choosing among `allowed` (re-armed below iff the fallback itself selects `"reach"`).
    session.clear_v2_pending_riichi_dahai();
    let kyoku_ref = session.kyoku.as_ref();
    let mut mask = V2LegalMask::EMPTY;
    let mut mapped: Vec<(usize, Vec<V2Action>)> = Vec::new();
    for (idx, cand) in allowed.iter().enumerate() {
        let acts = mjai_value_to_v2_actions(cand, kyoku_ref, session.hero_seat);
        if !acts.is_empty() {
            for &a in &acts {
                mask.set(a);
            }
            mapped.push((idx, acts));
        }
    }
    if !mapped.is_empty()
        && let Some(v2_out) = session.evaluate_v2_custom_mask(engine, mask)
    {
        let mut best_cand_idx = None;
        let mut best_v2_act = V2Action::PASS;
        let mut best_score = f32::NEG_INFINITY;
        for (cand_idx, acts) in &mapped {
            for &act in acts {
                let i = act.index();
                let score = if v2_out.masked_log_probs[i].is_finite() {
                    if let Some(ks) = kyoku_ref {
                        v2_gated_action_score(
                            ks,
                            session.hero_seat,
                            mask,
                            &v2_out,
                            act,
                            session.gating,
                        )
                    } else {
                        v2_out.masked_log_probs[i]
                    }
                } else {
                    v2_out.policy_logits[i] - 1_000.0
                };
                if score > best_score {
                    best_score = score;
                    best_cand_idx = Some(*cand_idx);
                    best_v2_act = act;
                }
            }
        }
        if let Some(idx) = best_cand_idx {
            if allowed[idx].get("type").and_then(Value::as_str) == Some("reach")
                && let Some(ks) = kyoku_ref
            {
                let followup =
                    v2_action_to_mjai_response(ks, session.hero_seat, best_v2_act, false);
                session.set_v2_pending_riichi_dahai(followup);
            }
            return allowed[idx].clone();
        }
    }

    if let Some(none_entry) = allowed
        .iter()
        .find(|v| v.get("type").and_then(Value::as_str) == Some("none"))
    {
        return none_entry.clone();
    }
    allowed
        .last()
        .cloned()
        .unwrap_or_else(|| json!({ "type": "none" }))
}

/// Compute hero's 1-based finish rank (`1..=num_players`) from final `scores`, breaking ties
/// Strictly by initial seat order and excluding dummy seat `3` in 3-player Sanma.
pub fn compute_hero_final_rank_for_players(scores: [i32; 4], hero_seat: u8, num_players: u8) -> u8 {
    if num_players == 3 {
        let mut order: [usize; 3] = [0, 1, 2];
        order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));
        order
            .iter()
            .position(|&s| s == hero_seat as usize)
            .map(|pos| (pos + 1) as u8)
            .unwrap_or(3)
    } else {
        let mut order: [usize; 4] = [0, 1, 2, 3];
        order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));
        order
            .iter()
            .position(|&s| s == hero_seat as usize)
            .map(|pos| (pos + 1) as u8)
            .unwrap_or(4)
    }
}

/// Compute hero's 1-based 4-player finish rank (`1..=4`) from final `scores`, breaking ties strictly by
/// initial seat order (`0 < 1 < 2 < 3`).
pub fn compute_hero_final_rank(scores: [i32; 4], hero_seat: u8) -> u8 {
    compute_hero_final_rank_for_players(scores, hero_seat, 4)
}

fn append_match_log_record(log_path: &Path, record: &MatchLogRecord) -> Result<()> {
    if let Some(parent) = log_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .with_context(|| format!("failed to open matches log {}", log_path.display()))?;
    let line = serde_json::to_string(record)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(())
}

fn validation_marker_path(state_dir: &Path, bot_id: &str) -> PathBuf {
    state_dir.join(format!("{bot_id}.validated"))
}

fn write_validation_marker(state_dir: &Path, identity: &JwtIdentity) -> Result<PathBuf> {
    fs::create_dir_all(state_dir)
        .with_context(|| format!("failed to create state dir {}", state_dir.display()))?;
    let marker = validation_marker_path(state_dir, &identity.bot_id);
    let payload = json!({
        "bot_id": identity.bot_id,
        "name": identity.name,
        "validated_at": Utc::now().to_rfc3339(),
    });
    fs::write(&marker, serde_json::to_string_pretty(&payload)?)
        .with_context(|| format!("failed writing validation marker {}", marker.display()))?;
    Ok(marker)
}

fn set_ws_read_timeout(ws: &WebSocket<MaybeTlsStream<TcpStream>>, timeout: Duration) -> Result<()> {
    let write_to = Duration::from_secs(15);
    match ws.get_ref() {
        MaybeTlsStream::Plain(tcp) => {
            let _ = tcp.set_nodelay(true);
            let _ = tcp.set_write_timeout(Some(write_to));
            tcp.set_read_timeout(Some(timeout))
                .context("failed setting TCP read timeout")?;
        }
        MaybeTlsStream::Rustls(tls) => {
            let _ = tls.get_ref().set_nodelay(true);
            let _ = tls.get_ref().set_write_timeout(Some(write_to));
            tls.get_ref()
                .set_read_timeout(Some(timeout))
                .context("failed setting Rustls TCP read timeout")?;
        }
        _ => {}
    }
    Ok(())
}

enum ConnectOutcome {
    Connected(Box<WebSocket<MaybeTlsStream<TcpStream>>>),
    HttpStatus { status: u16, body: String },
}

fn open_authenticated_websocket(
    url_str: &str,
    token: &str,
    read_timeout: Duration,
) -> Result<ConnectOutcome> {
    let raw = token.trim();
    let clean_token = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .unwrap_or(raw)
        .trim();

    let mut request = url_str
        .into_client_request()
        .with_context(|| format!("invalid riichi.dev WebSocket URL: {url_str}"))?;
    let auth_header = HeaderValue::from_str(&format!("Bearer {clean_token}"))
        .context("invalid characters in RIICHI_DEV_TOKEN for Authorization header")?;
    request.headers_mut().insert("Authorization", auth_header);

    match tungstenite::connect(request) {
        Ok((ws, _resp)) => {
            set_ws_read_timeout(&ws, read_timeout)?;
            Ok(ConnectOutcome::Connected(Box::new(ws)))
        }
        Err(WsError::Http(resp)) => {
            let status = resp.status().as_u16();
            let body = resp
                .body()
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            Ok(ConnectOutcome::HttpStatus { status, body })
        }
        Err(err) => Err(err).with_context(|| format!("WebSocket handshake failed for {url_str}")),
    }
}

fn extract_error_description(val: &Value) -> String {
    let mut parts = Vec::new();
    for key in ["message", "reason", "error", "detail", "code"] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            parts.push(s.to_string());
        }
    }
    if parts.is_empty() {
        val.to_string()
    } else {
        parts.join(" | ")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionMode {
    Validate,
    Ranked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SessionExit {
    ValidationPassed,
    AlreadyValidated,
    RankedMatchCompleted,
    NeedsRevalidation,
}

fn drive_riichi_dev_socket(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    mode: SessionMode,
    identity: &JwtIdentity,
    cfg: &RiichiDevConfig,
    engine: &InferenceEngine,
) -> Result<SessionExit> {
    let (mut active_rules, active_rw) = if cfg.explicit_ruleset_override {
        (cfg.rules, cfg.rules.rank_weights)
    } else if engine.config().is_sanma() || cfg.rules.is_sanma() {
        (
            RulesetConfig::sanma_openskill(),
            RankWeights::SANMA_OPENSKILL,
        )
    } else {
        let mut r = cfg.rules;
        r.rank_weights = RankWeights::OPENSKILL;
        (r, RankWeights::OPENSKILL)
    };
    active_rules.rank_weights = active_rw;

    let mut session = LiveMjaiSession::new(0, active_rules, active_rw, cfg.gating, cfg.search_cfg);

    let mut last_frame_at = Instant::now();
    let mut pending_ping_at: Option<Instant> = None;

    loop {
        match ws.read() {
            Ok(msg) => {
                last_frame_at = Instant::now();
                pending_ping_at = None;

                match msg {
                    Message::Text(txt) => {
                        let text_str: &str = txt.as_ref();
                        if let Some(exit) = handle_downlink_json_frame(
                            ws,
                            mode,
                            text_str,
                            identity,
                            cfg,
                            &mut session,
                            engine,
                            active_rw,
                        )? {
                            let _ = ws.close(None);
                            let _ = ws.flush();
                            return Ok(exit);
                        }
                    }
                    Message::Binary(bin) => {
                        if let Ok(text_str) = std::str::from_utf8(&bin)
                            && let Some(exit) = handle_downlink_json_frame(
                                ws,
                                mode,
                                text_str,
                                identity,
                                cfg,
                                &mut session,
                                engine,
                                active_rw,
                            )?
                        {
                            let _ = ws.close(None);
                            let _ = ws.flush();
                            return Ok(exit);
                        }
                    }
                    Message::Ping(_) => {
                        let _ = ws.flush();
                    }
                    Message::Pong(_) | Message::Frame(_) => {}
                    Message::Close(frame) => {
                        bail!("riichi.dev WebSocket closed by server: {frame:?}");
                    }
                }
            }
            Err(WsError::Io(ref io_err))
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if let Some(ping_sent) = pending_ping_at {
                    if ping_sent.elapsed() >= cfg.pong_timeout {
                        bail!(
                            "riichi.dev heartbeat timeout: no Pong/frame received within {:?} after Ping",
                            cfg.pong_timeout
                        );
                    }
                } else if last_frame_at.elapsed() >= cfg.ping_interval {
                    ws.send(Message::Ping(Vec::new().into()))
                        .context("failed sending WebSocket heartbeat Ping")?;
                    pending_ping_at = Some(Instant::now());
                }
            }
            Err(WsError::ConnectionClosed | WsError::AlreadyClosed) => {
                bail!("riichi.dev WebSocket connection closed unexpectedly");
            }
            Err(err) => {
                return Err(err).context("error reading from riichi.dev WebSocket");
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_downlink_json_frame(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    mode: SessionMode,
    raw_json: &str,
    identity: &JwtIdentity,
    cfg: &RiichiDevConfig,
    session: &mut LiveMjaiSession,
    engine: &InferenceEngine,
    active_rw: RankWeights,
) -> Result<Option<SessionExit>> {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let val: Value = serde_json::from_str(trimmed)
        .with_context(|| format!("invalid JSON frame from riichi.dev: {trimmed}"))?;
    let msg_type = val.get("type").and_then(Value::as_str).unwrap_or_default();

    match msg_type {
        "start_game" => {
            let hero_id = val
                .get("id")
                .or_else(|| val.get("player_id"))
                .or_else(|| val.get("seat"))
                .and_then(Value::as_u64)
                .and_then(|n| u8::try_from(n).ok());
            let names: Vec<String> = val
                .get("names")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_str().unwrap_or("unknown").to_string())
                        .collect()
                })
                .unwrap_or_default();
            if names.len() == 3 && !engine.config().is_sanma() {
                bail!(
                    "received 3-player Sanma start_game from server, but loaded checkpoint has num_players=4; launch with a 3-player Sanma checkpoint"
                );
            }
            if names.len() == 4 && engine.config().is_sanma() {
                bail!(
                    "received 4-player start_game from server, but loaded checkpoint has num_players=3; launch with a 4-player checkpoint"
                );
            }
            let mut start_rw = active_rw;
            if !cfg.explicit_ruleset_override
                && names.len() == 3
                && engine.generation() == ModelGeneration::V2
                && !session.rules.is_sanma()
            {
                session.rules = RulesetConfig::sanma_openskill();
                start_rw = RankWeights::SANMA_OPENSKILL;
            }
            session.reset_game(hero_id, names.clone(), Some(start_rw))?;
            eprintln!(
                "[riichi.dev] match started ({mode:?}): bot={} seat={} names={names:?}",
                identity.bot_id, session.hero_seat
            );
            Ok(None)
        }
        "request_action" => {
            let t0 = Instant::now();
            let request_id_val = val
                .get("request_id")
                .filter(|v| v.is_string() || v.is_number())
                .context("missing request_id in riichi.dev request_action")?;
            let observation_b64 = val
                .get("observation")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let outer_possible_actions = val
                .get("possible_actions")
                .and_then(Value::as_array)
                .filter(|arr| !arr.is_empty());

            let (obs_player_id, events, embedded_actions) = decode_observation_bundle_for_players(
                observation_b64,
                session.hero_seat,
                session.rules.active_players() as u8,
            )?;
            if let Some(pid) = obs_player_id
                && pid < 4
            {
                session.hero_seat = pid;
            }
            if events.is_empty() {
                session.materialize_pending_reach_if_needed();
                session.clear_prompt_latch();
            } else {
                for ev in &events {
                    session.ingest_event(ev)?;
                }
            }
            let effective_possible: Option<&[Value]> = outer_possible_actions
                .map(Vec::as_slice)
                .or(embedded_actions.as_deref());

            let (chosen_ev, maybe_out) = session.decide_response_with_output(engine)?;
            let resp_val = build_riichi_dev_response_json_value(
                &chosen_ev,
                request_id_val,
                effective_possible,
                maybe_out.as_ref(),
                session,
                engine,
            )?;
            let resp_text = serde_json::to_string(&resp_val)?;
            ws.send(Message::Text(resp_text.into()))
                .context("failed sending action response over riichi.dev WebSocket")?;

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            if elapsed_ms > 500.0 {
                eprintln!(
                    "[riichi.dev] slow action decision ({elapsed_ms:.1} ms) req={request_id_val}"
                );
            }
            Ok(None)
        }
        "action_ack" => {
            let status = val
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            if status != "accepted" {
                eprintln!("[riichi.dev] WARNING: action_ack status='{status}' payload={trimmed}");
            }
            Ok(None)
        }
        "end_game" => {
            let scores = parse_four_i32(val.get("scores")).unwrap_or(session.tracked_scores);
            let deltas = parse_optional_f64_vec(val.get("deltas"));
            let rank = compute_hero_final_rank_for_players(
                scores,
                session.hero_seat,
                session.rules.num_players,
            );
            let names = val
                .get("names")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_str().unwrap_or("unknown").to_string())
                        .collect()
                })
                .unwrap_or_else(|| session.player_names.clone());

            let record = MatchLogRecord {
                timestamp: Utc::now().to_rfc3339(),
                bot_id: identity.bot_id.clone(),
                hero_seat: session.hero_seat,
                rank,
                scores,
                deltas,
                names,
            };
            if mode == SessionMode::Ranked {
                append_match_log_record(&cfg.matches_log, &record)?;
            }
            session.kyoku = None;
            session.clear_prompt_latch();
            eprintln!(
                "[riichi.dev] match finished ({mode:?}): seat={} rank={rank} scores={scores:?}",
                session.hero_seat
            );

            if mode == SessionMode::Ranked {
                return Ok(Some(SessionExit::RankedMatchCompleted));
            }
            Ok(None)
        }
        "validation_result" => {
            let passed = val.get("passed").and_then(Value::as_bool).unwrap_or(false);
            if passed {
                write_validation_marker(&cfg.state_dir, identity)?;
                eprintln!(
                    "[riichi.dev] validation PASSED for bot '{}' ({})",
                    identity.name, identity.bot_id
                );
                Ok(Some(SessionExit::ValidationPassed))
            } else {
                let detail = extract_error_description(&val);
                bail!("riichi.dev validation_result passed=false: {detail}");
            }
        }
        "error" => {
            let desc = extract_error_description(&val);
            let lower = desc.to_ascii_lowercase();
            if mode == SessionMode::Validate
                && (lower.contains("already") || lower.contains("active"))
            {
                eprintln!(
                    "[riichi.dev] server indicates bot already validated/active ('{desc}'); recording marker"
                );
                write_validation_marker(&cfg.state_dir, identity)?;
                return Ok(Some(SessionExit::AlreadyValidated));
            }
            if mode == SessionMode::Ranked
                && (lower.contains("pending") || lower.contains("validate"))
            {
                eprintln!(
                    "[riichi.dev] ranked server requested validation ('{desc}'); triggering validation run"
                );
                return Ok(Some(SessionExit::NeedsRevalidation));
            }
            bail!("riichi.dev server error frame: {desc}");
        }
        _ => {
            // Backward/forward compatibility: if a server frame lacks `"type": "request_action"`
            // yet carries `"request_id"` and `"observation"`, process it identically as `"request_action"`
            if val
                .get("request_id")
                .is_some_and(|v| v.is_string() || v.is_number())
                && val.get("observation").is_some()
            {
                let mut normalized = val;
                if let Value::Object(ref mut m) = normalized {
                    m.insert(
                        "type".to_string(),
                        Value::String("request_action".to_string()),
                    );
                }
                let norm_str = serde_json::to_string(&normalized)?;
                return handle_downlink_json_frame(
                    ws, mode, &norm_str, identity, cfg, session, engine, active_rw,
                );
            }
            Ok(None)
        }
    }
}

fn parse_four_i32(v: Option<&Value>) -> Option<[i32; 4]> {
    let arr = v?.as_array()?;
    if arr.len() != 3 && arr.len() != 4 {
        return None;
    }
    let mut out = [0i32; 4];
    for (dst, elem) in out.iter_mut().zip(arr.iter()) {
        *dst = elem
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .or_else(|| elem.as_f64().map(|f| f.round() as i32))?;
    }
    Some(out)
}

fn parse_optional_f64_vec(v: Option<&Value>) -> Option<Vec<f64>> {
    let arr = v?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        out.push(elem.as_f64()?);
    }
    Some(out)
}

fn run_validation_flow(
    validate_url: &str,
    identity: &JwtIdentity,
    cfg: &RiichiDevConfig,
    engine: &InferenceEngine,
) -> Result<()> {
    eprintln!(
        "[riichi.dev] connecting to validation endpoint {validate_url} as '{}' ({})...",
        identity.name, identity.bot_id
    );
    match open_authenticated_websocket(validate_url, &cfg.token, cfg.socket_read_timeout)? {
        ConnectOutcome::HttpStatus { status, body } => {
            let lower = body.to_ascii_lowercase();
            if status == 400
                || status == 409
                || lower.contains("already")
                || lower.contains("active")
            {
                eprintln!(
                    "[riichi.dev] validation HTTP {status} ('{}') treated as already validated",
                    body.trim()
                );
                write_validation_marker(&cfg.state_dir, identity)?;
                return Ok(());
            }
            bail!(
                "riichi.dev validation WebSocket HTTP upgrade failed with status {status}: {}",
                body.trim()
            );
        }
        ConnectOutcome::Connected(mut ws) => {
            let exit =
                drive_riichi_dev_socket(&mut ws, SessionMode::Validate, identity, cfg, engine)?;
            match exit {
                SessionExit::ValidationPassed | SessionExit::AlreadyValidated => Ok(()),
                other => bail!("unexpected exit state from validation flow: {other:?}"),
            }
        }
    }
}

fn jittered_backoff_duration(base_secs: u64, salt: u64) -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::from(d.subsec_nanos()));
    let mix =
        (nanos ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    // Uniform ±20% jitter in `[0.80, 1.20] * base_secs`
    let factor = 0.80 + ((mix % 401) as f64) * 0.001;
    Duration::from_secs_f64((base_secs as f64) * factor)
}

/// Run the full `janri riichi-dev` lifecycle (optional `ws/validate` preflight + `ws/ranked` daemon loop).
pub fn run_riichi_dev_daemon(engine: Arc<InferenceEngine>, cfg: RiichiDevConfig) -> Result<()> {
    if cfg.token.trim().is_empty() {
        bail!(
            "missing riichi.dev JWT token: supply `--token <JWT>` or set environment variable `RIICHI_DEV_TOKEN`"
        );
    }

    let identity = decode_jwt_identity(&cfg.token);
    let (validate_url, ranked_url) = cfg.resolve_endpoints();
    let marker_path = validation_marker_path(&cfg.state_dir, &identity.bot_id);

    if cfg.validate_only {
        return run_validation_flow(&validate_url, &identity, &cfg, &engine);
    }

    if cfg.validate_first && !marker_path.is_file() {
        let mut val_backoff = 1u64;
        loop {
            match run_validation_flow(&validate_url, &identity, &cfg, &engine) {
                Ok(()) => break,
                Err(err) if cfg.auto_reconnect => {
                    let wait_dur = jittered_backoff_duration(val_backoff, 0x7A11);
                    eprintln!(
                        "[riichi.dev] validation preflight interrupted ({err:#}); retrying in {:.1}s...",
                        wait_dur.as_secs_f64()
                    );
                    thread::sleep(wait_dur);
                    val_backoff = (val_backoff.saturating_mul(2)).min(30);
                }
                Err(err) => return Err(err),
            }
        }
    }

    let mut completed_matches = 0usize;
    let mut backoff_secs = 1u64;

    loop {
        if let Some(limit) = cfg.max_ranked_matches
            && completed_matches >= limit
        {
            return Ok(());
        }

        eprintln!(
            "[riichi.dev] connecting to ranked queue {ranked_url} as '{}' ({})...",
            identity.name, identity.bot_id
        );

        let session_result: Result<SessionExit> =
            match open_authenticated_websocket(&ranked_url, &cfg.token, cfg.socket_read_timeout) {
                Ok(ConnectOutcome::HttpStatus { status, body }) => {
                    let lower = body.to_ascii_lowercase();
                    if lower.contains("pending") || lower.contains("validate") {
                        Ok(SessionExit::NeedsRevalidation)
                    } else {
                        Err(anyhow::anyhow!(
                            "ranked WebSocket HTTP upgrade returned {status}: {}",
                            body.trim()
                        ))
                    }
                }
                Ok(ConnectOutcome::Connected(mut ws)) => {
                    backoff_secs = 1;
                    drive_riichi_dev_socket(&mut ws, SessionMode::Ranked, &identity, &cfg, &engine)
                }
                Err(err) => Err(err),
            };

        match session_result {
            Ok(SessionExit::RankedMatchCompleted) => {
                completed_matches += 1;
                backoff_secs = 1;
                if let Some(limit) = cfg.max_ranked_matches
                    && completed_matches >= limit
                {
                    return Ok(());
                }
                if !cfg.auto_reconnect {
                    return Ok(());
                }
            }
            Ok(SessionExit::NeedsRevalidation) => {
                let _ = fs::remove_file(&marker_path);
                match run_validation_flow(&validate_url, &identity, &cfg, &engine) {
                    Ok(()) => {
                        backoff_secs = 1;
                    }
                    Err(err) if cfg.auto_reconnect => {
                        let wait_dur = jittered_backoff_duration(
                            backoff_secs,
                            completed_matches as u64 ^ 0xBEEF,
                        );
                        eprintln!(
                            "[riichi.dev] re-validation interrupted ({err:#}); retrying in {:.1}s...",
                            wait_dur.as_secs_f64()
                        );
                        thread::sleep(wait_dur);
                        backoff_secs = (backoff_secs.saturating_mul(2)).min(30);
                    }
                    Err(err) => return Err(err),
                }
            }
            Ok(other) => {
                eprintln!("[riichi.dev] ranked session ended with {other:?}");
                if !cfg.auto_reconnect {
                    return Ok(());
                }
            }
            Err(err) => {
                if !cfg.auto_reconnect {
                    return Err(err);
                }
                let wait_dur =
                    jittered_backoff_duration(backoff_secs, completed_matches as u64 ^ 0xCAFE);
                eprintln!(
                    "[riichi.dev] ranked connection interrupted ({err:#}); reconnecting in {:.1}s...",
                    wait_dur.as_secs_f64()
                );
                thread::sleep(wait_dur);
                backoff_secs = (backoff_secs.saturating_mul(2)).min(30);
            }
        }
    }
}
