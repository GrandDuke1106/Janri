//! Multi-format Riichi Mahjong replay log converter (Tenhou `<mjloggm>` XML, `tenhou.net/6` JSON,
//! Mahjong Soul JSON, and `mjai` `.mjson`/`.jsonl` with automatic `0x1f 0x8b` gzip decompression)
//! and quantitative EV-loss / opponent-danger game reviewer (`text`, `json`, and self-contained `html`).

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use flate2::read::MultiGzDecoder;
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent, NUM_V2_ACTIONS, RulesetConfig,
    V2Action, V2DecodedAction, V2LegalMask, V2TileFamily, action_to_mjai_response,
    v2_action_to_mjai_response,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, ModelGeneration, V2_DEFAULT_EVAL_ALPHA, V2RingHistory,
    select_v2_greedy_with_gating,
};
use janri_obs::{NUM_TILE_TOKENS, PublicObs, V2EntityObs, V2OracleHandsView, V2OracleObs};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::{HandCounts, MeldInfo, MeldKind, Tile34, Tile136};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use smallvec::SmallVec;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::path::Path;

/// Output format for `janri review`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewFormat {
    Text,
    Json,
    Html,
}

/// Auto-detected source log format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedLogFormat {
    MjaiJsonl,
    TenhouXml,
    TenhouJson,
    MajsoulJson,
}

impl DetectedLogFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MjaiJsonl => "mjai-jsonl",
            Self::TenhouXml => "tenhou-xml",
            Self::TenhouJson => "tenhou-json",
            Self::MajsoulJson => "majsoul-json",
        }
    }
}

/// Decision EV-loss blunder severity classification (`ΔQ = max_a A(s, a) - A(s, a_human) >= 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BlunderSeverity {
    Optimal,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl BlunderSeverity {
    #[inline]
    pub fn from_ev_loss(ev_loss: f32) -> Self {
        if ev_loss > 0.18 {
            Self::Blunder
        } else if ev_loss > 0.08 {
            Self::Mistake
        } else if ev_loss > 0.03 {
            Self::Inaccuracy
        } else {
            Self::Optimal
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "Optimal",
            Self::Inaccuracy => "Inaccuracy",
            Self::Mistake => "Mistake",
            Self::Blunder => "Blunder",
        }
    }
}

/// Per-action policy, advantage, Q-value, and opponent deal-in danger evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateActionReview {
    pub action_id: u16,
    pub label: String,
    pub prob: f32,
    pub advantage: f32,
    pub q_value: f32,
    pub deal_in_risk: f32,
}

/// Complete diagnostic review for a single non-forced player decision (`legal_mask.count() >= 2`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionReview {
    pub decision_index: usize,
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub turn: u8,
    pub seat: u8,
    pub phase_kind: String,
    pub at_kan_select: bool,
    pub at_reach_discard: bool,
    pub hand_str: String,
    pub dora_indicators: Vec<String>,
    pub scores: [i32; 4],
    pub v_dp: [f32; 4],
    pub rank_probs: [f32; 4],
    pub expected_utility: f32,
    pub player_action_id: u16,
    pub player_action_label: String,
    pub player_prob: f32,
    pub player_q_value: f32,
    pub top_ai_action_id: u16,
    pub top_ai_action_label: String,
    pub top_ai_prob: f32,
    pub top_ai_q_value: f32,
    pub is_top1_match: bool,
    pub is_top2_match: bool,
    pub ev_loss: f32,
    pub severity: BlunderSeverity,
    pub candidates: Vec<CandidateActionReview>,
    /// Debiased `[Shimocha, Toimen, Kamicha] x 34` active tenpai wait probabilities in `[0, 1]`.
    pub opp_wait_probs: [Vec<f32>; 3],
    /// Number of 136-tile posterior worlds evaluated by `janri-search` on this decision (`0` if fast single-pass).
    #[serde(default)]
    pub search_worlds_evaluated: usize,
}

/// Per-kyoku aggregated review summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KyokuReviewSummary {
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub decisions: usize,
    pub top1_matches: usize,
    pub mean_ev_loss: f64,
    pub inaccuracies: usize,
    pub mistakes: usize,
    pub blunders: usize,
}

/// Overall match-level accuracy and rating summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewSummary {
    pub total_decisions: usize,
    pub top1_matches: usize,
    pub top2_matches: usize,
    pub top1_match_rate: f64,
    pub top2_match_rate: f64,
    pub mean_ev_loss: f64,
    pub optimal_count: usize,
    pub inaccuracy_count: usize,
    pub mistake_count: usize,
    pub blunder_count: usize,
    /// Estimated decision quality rating in `[0.0, 100.0]`.
    pub rating_score: f64,
}

/// Top-level structured review report emitted by `janri review`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewReport {
    pub source_format: DetectedLogFormat,
    pub ruleset_name: String,
    pub rank_weights: [f32; 4],
    pub reviewed_seat: Option<u8>,
    pub player_names: Vec<String>,
    pub total_kyokus: usize,
    pub summary: ReviewSummary,
    pub kyokus: Vec<KyokuReviewSummary>,
    pub decisions: Vec<DecisionReview>,
}

/// Read a log file from disk, transparently decompressing `0x1f 0x8b` gzip streams.
pub fn read_log_file_text(path: &Path) -> Result<String> {
    let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let text = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut decoder = MultiGzDecoder::new(&raw[..]);
        let mut out = String::new();
        decoder
            .read_to_string(&mut out)
            .with_context(|| format!("failed to gunzip {}", path.display()))?;
        out
    } else {
        String::from_utf8(raw)
            .with_context(|| format!("log file {} is not valid UTF-8", path.display()))?
    };
    Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_string())
}

/// Auto-detect input replay log format (`mjai` JSONL, Tenhou `<mjloggm>` XML, Tenhou JSON, or
/// Mahjong Soul JSON) and convert it into canonical [`MjaiEvent`]s.
pub fn convert_log_to_mjai_events(raw_text: &str) -> Result<(DetectedLogFormat, Vec<MjaiEvent>)> {
    let trimmed = raw_text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        bail!("input game log is empty");
    }

    // 1. Tenhou XML (`<mjloggm ...>` or `<?xml ...><mjloggm ...>`).
    if trimmed.starts_with('<') {
        let events = parse_tenhou_xml_to_mjai(trimmed)?;
        return Ok((DetectedLogFormat::TenhouXml, events));
    }

    // 2. `mjai` JSONL (`.mjson` / `.jsonl`): first non-whitespace line parses as `MjaiEvent`.
    if let Some(first_line) = trimmed.lines().map(str::trim).find(|l| !l.is_empty())
        && serde_json::from_str::<MjaiEvent>(first_line).is_ok()
    {
        let mut events = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let ev: MjaiEvent = serde_json::from_str(l)
                .with_context(|| format!("failed to parse mjai JSONL event at line {}", idx + 1))?;
            events.push(ev);
        }
        return Ok((DetectedLogFormat::MjaiJsonl, events));
    }

    // 3. Full JSON document: Tenhou `tenhou.net/6` JSON, Mahjong Soul simplified `{"title":...,"log":[...]}`,
    //    Mahjong Soul `RecordNewRound` JSON, or JSON array of `MjaiEvent`s.
    let val: Value = serde_json::from_str(trimmed)
        .context("unrecognized replay format (not mjai JSONL, Tenhou XML, or valid JSON)")?;

    if let Some(arr) = val.as_array() {
        let mut events = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let ev: MjaiEvent = serde_json::from_value(item.clone())
                .with_context(|| format!("failed parsing mjai JSON array item #{i}"))?;
            events.push(ev);
        }
        return Ok((DetectedLogFormat::MjaiJsonl, events));
    }

    if val.get("log").and_then(Value::as_array).is_some() {
        let is_majsoul = val.get("account_id").is_some()
            || val.get("ver").is_some()
            || val
                .get("title")
                .map(|t| t.to_string().to_ascii_lowercase())
                .is_some_and(|s| s.contains("soul") || s.contains("雀魂") || s.contains("jade"))
            || val
                .get("rule")
                .and_then(|r| r.get("disp"))
                .and_then(Value::as_str)
                .is_some_and(|d| d.contains("玉") || d.contains("王座") || d.contains("Soul"));
        let fmt = if is_majsoul {
            DetectedLogFormat::MajsoulJson
        } else {
            DetectedLogFormat::TenhouJson
        };
        let events = parse_tenhou_net6_json_to_mjai(&val)?;
        return Ok((fmt, events));
    }

    if val.get("records").and_then(Value::as_array).is_some()
        || val.get("actions").and_then(Value::as_array).is_some()
    {
        let events = parse_majsoul_records_json_to_mjai(&val)?;
        return Ok((DetectedLogFormat::MajsoulJson, events));
    }

    bail!(
        "unsupported JSON log schema: expected `mjai` JSONL, Tenhou `<mjloggm>` XML, Tenhou/Majsoul `\"log\"` JSON, or Majsoul `\"records\"` JSON"
    );
}

// ============================================================================
// 1. Tenhou `<mjloggm>` XML -> Canonical `Vec<MjaiEvent>` Converter
// ============================================================================

fn tile136_to_mjai(id136: u8, has_aka: bool) -> Result<String> {
    let card =
        Tile136::new(id136).with_context(|| format!("Tenhou tile136 out of 0..136: {id136}"))?;
    let is_aka = has_aka && card.is_aka();
    Ok(card.tile34().to_mjai_str(is_aka).to_string())
}

fn percent_decode_utf8(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(b) = u8::from_str_radix(hex_str, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_xml_attributes(attr_str: &str) -> Vec<(String, String)> {
    let mut attrs = Vec::new();
    let bytes = attr_str.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = attr_str[key_start..i].trim().to_string();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = attr_str[val_start..i].to_string();
            if i < bytes.len() {
                i += 1;
            }
            if !key.is_empty() {
                attrs.push((key, val));
            }
        }
    }
    attrs
}

fn get_xml_attr<'a>(attrs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn parse_csv_i32(s: &str) -> Result<Vec<i32>> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|part| {
            part.trim()
                .parse::<i32>()
                .with_context(|| format!("invalid integer '{part}' in '{s}'"))
        })
        .collect()
}

fn parse_tenhou_ten_scores(s: &str) -> Result<[i32; 4]> {
    let vals = parse_csv_i32(s)?;
    if vals.len() < 3 {
        bail!("expected 3 or 4 scores in ten='{s}'");
    }
    let n = vals.len().min(4);
    let abs_sum: i64 = vals[..n].iter().map(|&v| i64::from(v).abs()).sum();
    let scale = if abs_sum <= 4_000 { 100 } else { 1 };
    Ok([
        vals[0] * scale,
        vals[1] * scale,
        vals[2] * scale,
        vals.get(3).copied().unwrap_or(0) * scale,
    ])
}

fn parse_tenhou_sc_deltas_and_scores(s: &str) -> Result<([i32; 4], [i32; 4])> {
    let vals = parse_csv_i32(s)?;
    if vals.len() < 6 {
        bail!("expected 6 or 8 integers in Tenhou sc='{s}'");
    }
    let n_seats = (vals.len() / 2).min(4);
    let base_sum: i64 = (0..n_seats).map(|i| i64::from(vals[i * 2]).abs()).sum();
    let scale = if base_sum <= 4_000 { 100 } else { 1 };
    let mut deltas = [0i32; 4];
    let mut post_scores = [0i32; 4];
    for i in 0..n_seats {
        let before = vals[i * 2] * scale;
        let delta = vals[i * 2 + 1] * scale;
        deltas[i] = delta;
        post_scores[i] = before + delta;
    }
    Ok((deltas, post_scores))
}

/// Decode Tenhou's 16-bit `<N who="..." m="..."/>` meld bitfield into a canonical [`MjaiEvent`]
/// (`Chi`, `Pon`, `Daiminkan`, `Kakan`, `Ankan`, or `Kita`) plus the consumed 136-tile IDs removed from `who`'s hand.
pub fn decode_tenhou_16bit_meld(
    who: u8,
    m: u16,
    has_aka: bool,
) -> Result<(MjaiEvent, SmallVec<[u8; 4]>)> {
    decode_tenhou_16bit_meld_for_players(who, m, has_aka, 4, None)
}

/// Decode Tenhou's 16-bit `<N who="..." m="..."/>` meld bitfield for `num_players` (`4` or `3` Sanma),
/// using `last_discard_actor` when present or mapping 3P relative table sides (`1=Shimocha, 3=Kamicha`) into `0..3`.
pub fn decode_tenhou_16bit_meld_for_players(
    who: u8,
    m: u16,
    has_aka: bool,
    num_players: u8,
    last_discard_actor: Option<u8>,
) -> Result<(MjaiEvent, SmallVec<[u8; 4]>)> {
    let from_rel = (m & 0x0003) as u8;
    let target = if num_players == 3 {
        if let Some(da) = last_discard_actor
            && da < 3
            && da != who
        {
            da
        } else {
            match from_rel {
                1 => (who + 1) % 3,
                3 => (who + 2) % 3,
                2 => {
                    if who == 0 {
                        2
                    } else {
                        0
                    }
                }
                _ => who,
            }
        }
    } else {
        (who + from_rel) % 4
    };

    if (m & (1 << 2)) != 0 {
        // 1. Chi (`bit 2 = 1`)
        let t = (m >> 10) & 0x003F;
        let called_pos = (t % 3) as usize;
        let t_seq = t / 3;
        let suit = t_seq / 7;
        let base_rank0 = t_seq % 7;
        if suit >= 3 {
            bail!("invalid Tenhou Chi meld bitfield m={m:#06x}");
        }
        let base_tile34 = (suit * 9 + base_rank0) as u8;
        let c0 = ((m >> 3) & 0x03) as u8;
        let c1 = ((m >> 5) & 0x03) as u8;
        let c2 = ((m >> 7) & 0x03) as u8;
        let ids = [
            base_tile34 * 4 + c0,
            (base_tile34 + 1) * 4 + c1,
            (base_tile34 + 2) * 4 + c2,
        ];
        let called_id = ids[called_pos];
        let mut consumed_ids: SmallVec<[u8; 4]> = SmallVec::new();
        for (idx, &id) in ids.iter().enumerate() {
            if idx != called_pos {
                consumed_ids.push(id);
            }
        }
        let ev = MjaiEvent::Chi {
            actor: who,
            target,
            pai: tile136_to_mjai(called_id, has_aka)?,
            consumed: [
                tile136_to_mjai(consumed_ids[0], has_aka)?,
                tile136_to_mjai(consumed_ids[1], has_aka)?,
            ],
        };
        return Ok((ev, consumed_ids));
    }

    if (m & (1 << 3)) != 0 {
        // 2. Pon (`bit 3 = 1`)
        let t = (m >> 9) & 0x007F;
        let called_pos = (t % 3) as usize;
        let tile34 = (t / 3) as u8;
        if tile34 >= 34 {
            bail!("invalid Tenhou Pon tile34={tile34} in m={m:#06x}");
        }
        let unused_copy = ((m >> 5) & 0x03) as u8;
        let mut active_copies = [0u8; 3];
        let mut ptr = 0usize;
        for c in 0..4u8 {
            if c != unused_copy {
                active_copies[ptr] = tile34 * 4 + c;
                ptr += 1;
            }
        }
        let called_id = active_copies[called_pos];
        let mut consumed_ids: SmallVec<[u8; 4]> = SmallVec::new();
        for (idx, &id) in active_copies.iter().enumerate() {
            if idx != called_pos {
                consumed_ids.push(id);
            }
        }
        let ev = MjaiEvent::Pon {
            actor: who,
            target,
            pai: tile136_to_mjai(called_id, has_aka)?,
            consumed: [
                tile136_to_mjai(consumed_ids[0], has_aka)?,
                tile136_to_mjai(consumed_ids[1], has_aka)?,
            ],
        };
        return Ok((ev, consumed_ids));
    }

    if (m & (1 << 4)) != 0 {
        // 3. Kakan (`bit 4 = 1`)
        let t = (m >> 9) & 0x007F;
        let tile34 = (t / 3) as u8;
        if tile34 >= 34 {
            bail!("invalid Tenhou Kakan tile34={tile34} in m={m:#06x}");
        }
        let added_copy = ((m >> 5) & 0x03) as u8;
        let added_id = tile34 * 4 + added_copy;
        let mut pon_copies = Vec::with_capacity(3);
        for c in 0..4u8 {
            if c != added_copy {
                pon_copies.push(tile136_to_mjai(tile34 * 4 + c, has_aka)?);
            }
        }
        let mut consumed_ids: SmallVec<[u8; 4]> = SmallVec::new();
        consumed_ids.push(added_id);
        let ev = MjaiEvent::Kakan {
            actor: who,
            pai: tile136_to_mjai(added_id, has_aka)?,
            consumed: [
                pon_copies[0].clone(),
                pon_copies[1].clone(),
                pon_copies[2].clone(),
            ],
        };
        return Ok((ev, consumed_ids));
    }

    if (m & (1 << 5)) != 0 {
        let raw_id136 = ((m >> 8) & 0x00FF) as u8;
        let mut consumed_ids: SmallVec<[u8; 4]> = SmallVec::new();
        consumed_ids.push(raw_id136);
        let pai = if raw_id136 < 136 {
            tile136_to_mjai(raw_id136, has_aka)?
        } else {
            "N".to_string()
        };
        return Ok((MjaiEvent::Kita { actor: who, pai }, consumed_ids));
    }

    // 4. Ankan (`from_rel == 0`) or Daiminkan (`from_rel in 1..=3`)
    let raw_id136 = ((m >> 8) & 0x00FF) as u8;
    if raw_id136 >= 136 {
        bail!("invalid Tenhou Kan tile136={raw_id136} in m={m:#06x}");
    }
    let tile34 = raw_id136 / 4;
    if from_rel == 0 {
        let ids = [tile34 * 4, tile34 * 4 + 1, tile34 * 4 + 2, tile34 * 4 + 3];
        let consumed_ids: SmallVec<[u8; 4]> = SmallVec::from_slice(&ids);
        let ev = MjaiEvent::Ankan {
            actor: who,
            consumed: [
                tile136_to_mjai(ids[0], has_aka)?,
                tile136_to_mjai(ids[1], has_aka)?,
                tile136_to_mjai(ids[2], has_aka)?,
                tile136_to_mjai(ids[3], has_aka)?,
            ],
        };
        Ok((ev, consumed_ids))
    } else {
        let mut consumed_ids: SmallVec<[u8; 4]> = SmallVec::new();
        for c in 0..4u8 {
            let id = tile34 * 4 + c;
            if id != raw_id136 {
                consumed_ids.push(id);
            }
        }
        let ev = MjaiEvent::Daiminkan {
            actor: who,
            target,
            pai: tile136_to_mjai(raw_id136, has_aka)?,
            consumed: [
                tile136_to_mjai(consumed_ids[0], has_aka)?,
                tile136_to_mjai(consumed_ids[1], has_aka)?,
                tile136_to_mjai(consumed_ids[2], has_aka)?,
            ],
        };
        Ok((ev, consumed_ids))
    }
}

/// Convert a complete Tenhou `<mjloggm ...>` XML document into canonical [`MjaiEvent`]s.
pub fn parse_tenhou_xml_to_mjai(xml: &str) -> Result<Vec<MjaiEvent>> {
    let mut events: Vec<MjaiEvent> = Vec::with_capacity(256);
    let mut has_aka = true;
    let mut is_sanma_xml = false;
    let mut names = vec![
        "Player0".to_string(),
        "Player1".to_string(),
        "Player2".to_string(),
        "Player3".to_string(),
    ];
    let mut emitted_start_game = false;
    let mut kyoku_open = false;
    let mut last_drawn_136: [Option<u8>; 4] = [None; 4];
    let mut last_discard_actor: Option<u8> = None;

    let mut cursor = 0usize;
    while let Some(rel_lt) = xml[cursor..].find('<') {
        let tag_start = cursor + rel_lt + 1;
        let Some(rel_gt) = xml[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + rel_gt;
        cursor = tag_end + 1;

        let inner = xml[tag_start..tag_end].trim().trim_end_matches('/').trim();
        if inner.is_empty() || inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        if inner.starts_with('/') {
            continue;
        }

        let (tag_name, rest_attrs) = match inner.find(char::is_whitespace) {
            Some(ws_idx) => (&inner[..ws_idx], &inner[ws_idx..]),
            None => (inner, ""),
        };

        // Fast check for single-letter draw (`T/U/V/W`) and discard (`D/E/F/G`) tags followed strictly by digits!
        let tag_bytes = tag_name.as_bytes();
        if tag_bytes.len() >= 2
            && tag_bytes[1..].iter().all(u8::is_ascii_digit)
            && matches!(
                tag_bytes[0],
                b'T' | b'U' | b'V' | b'W' | b'D' | b'E' | b'F' | b'G'
            )
        {
            let tile_id: u8 = tag_name[1..]
                .parse()
                .with_context(|| format!("invalid tile136 in Tenhou XML tag <{tag_name}/>"))?;
            let pai = tile136_to_mjai(tile_id, has_aka)?;
            match tag_bytes[0] {
                b'T' | b'U' | b'V' | b'W' => {
                    let actor = tag_bytes[0] - b'T';
                    last_drawn_136[actor as usize] = Some(tile_id);
                    events.push(MjaiEvent::Tsumo { actor, pai });
                }
                b'D' | b'E' | b'F' | b'G' => {
                    let actor = tag_bytes[0] - b'D';
                    let tsumogiri = last_drawn_136[actor as usize] == Some(tile_id);
                    last_drawn_136[actor as usize] = None;
                    last_discard_actor = Some(actor);
                    events.push(MjaiEvent::Dahai {
                        actor,
                        pai,
                        tsumogiri,
                    });
                }
                _ => unreachable!(),
            }
            continue;
        }

        let attrs = parse_xml_attributes(rest_attrs);
        match tag_name {
            "GO" => {
                if let Some(t_str) = get_xml_attr(&attrs, "type")
                    && let Ok(flags) = t_str.parse::<u16>()
                {
                    is_sanma_xml = (flags & 0x0010) != 0;
                    has_aka = (flags & 0x0002) == 0;
                }
            }
            "UN" if !emitted_start_game => {
                if get_xml_attr(&attrs, "n0").is_some() {
                    let n3_raw = get_xml_attr(&attrs, "n3").unwrap_or_default();
                    if n3_raw.is_empty() {
                        is_sanma_xml = true;
                    }
                    let n_players = if is_sanma_xml { 3 } else { 4 };
                    names.truncate(n_players);
                    for (s, slot) in names.iter_mut().enumerate() {
                        let key = format!("n{s}");
                        if let Some(raw_n) = get_xml_attr(&attrs, &key) {
                            let decoded = percent_decode_utf8(raw_n);
                            if !decoded.is_empty() {
                                *slot = decoded;
                            }
                        }
                    }
                    events.push(MjaiEvent::StartGame {
                        names: names.clone(),
                        id: None,
                        kyoku_first: None,
                        aka_flag: Some(has_aka),
                    });
                    emitted_start_game = true;
                }
            }
            "INIT" => {
                let n_players = if is_sanma_xml
                    || get_xml_attr(&attrs, "hai3").is_none_or(|s| s.trim().is_empty())
                {
                    is_sanma_xml = true;
                    3usize
                } else {
                    4usize
                };
                if !emitted_start_game {
                    names.truncate(n_players);
                    events.push(MjaiEvent::StartGame {
                        names: names.clone(),
                        id: None,
                        kyoku_first: None,
                        aka_flag: Some(has_aka),
                    });
                    emitted_start_game = true;
                }
                if kyoku_open {
                    events.push(MjaiEvent::EndKyoku);
                }

                let seed_str =
                    get_xml_attr(&attrs, "seed").context("missing seed in Tenhou <INIT/>")?;
                let seed_vals = parse_csv_i32(seed_str)?;
                if seed_vals.len() < 6 {
                    bail!("expected 6 integers in Tenhou <INIT seed='{seed_str}'/>");
                }
                let round_num = seed_vals[0] as u8;
                let honba = seed_vals[1] as u8;
                let kyotaku = seed_vals[2] as u8;
                let dora_id = seed_vals[5] as u8;
                let bakaze = match round_num / 4 {
                    0 => "E",
                    1 => "S",
                    2 => "W",
                    _ => "N",
                }
                .to_string();
                let oya = get_xml_attr(&attrs, "oya")
                    .and_then(|s| s.parse::<u8>().ok())
                    .unwrap_or(round_num % (n_players as u8));
                let kyoku = if is_sanma_xml {
                    (oya % 3) + 1
                } else {
                    (round_num % 4) + 1
                };
                let scores = get_xml_attr(&attrs, "ten")
                    .map(parse_tenhou_ten_scores)
                    .transpose()?;

                let mut tehais: [[String; 13]; 4] =
                    std::array::from_fn(|_| std::array::from_fn(|_| String::new()));
                for (s, seat_tehai) in tehais.iter_mut().take(n_players).enumerate() {
                    let key = format!("hai{s}");
                    let hai_str = get_xml_attr(&attrs, &key)
                        .with_context(|| format!("missing {key} in Tenhou <INIT/>"))?;
                    let ids = parse_csv_i32(hai_str)?;
                    if ids.len() != 13 {
                        bail!("expected 13 initial tiles in {key}, got {}", ids.len());
                    }
                    for (i, &raw_id) in ids.iter().enumerate() {
                        seat_tehai[i] = tile136_to_mjai(raw_id as u8, has_aka)?;
                    }
                }

                last_drawn_136 = [None; 4];
                last_discard_actor = None;
                events.push(MjaiEvent::StartKyoku {
                    bakaze,
                    kyoku,
                    honba,
                    kyotaku,
                    oya,
                    dora_marker: tile136_to_mjai(dora_id, has_aka)?,
                    scores,
                    tehais,
                });
                kyoku_open = true;
            }
            "N" => {
                let who: u8 = get_xml_attr(&attrs, "who")
                    .context("missing who in <N/>")?
                    .parse()?;
                let m_raw: i32 = get_xml_attr(&attrs, "m")
                    .context("missing m in <N/>")?
                    .parse()?;
                let m = m_raw as u16;
                let n_p = if is_sanma_xml { 3 } else { 4 };
                let (meld_ev, _) =
                    decode_tenhou_16bit_meld_for_players(who, m, has_aka, n_p, last_discard_actor)?;
                last_drawn_136[who as usize] = None;
                last_discard_actor = None;
                events.push(meld_ev);
            }
            "REACH" => {
                let who: u8 = get_xml_attr(&attrs, "who")
                    .context("missing who in <REACH/>")?
                    .parse()?;
                let step: u8 = get_xml_attr(&attrs, "step")
                    .unwrap_or("1")
                    .parse()
                    .unwrap_or(1);
                if step == 1 {
                    events.push(MjaiEvent::Reach { actor: who });
                } else {
                    let scores = get_xml_attr(&attrs, "ten")
                        .map(parse_tenhou_ten_scores)
                        .transpose()?;
                    let mut deltas = [0i32; 4];
                    deltas[who as usize] = -1000;
                    events.push(MjaiEvent::ReachAccepted {
                        actor: who,
                        deltas: Some(deltas),
                        scores,
                    });
                }
            }
            "DORA" => {
                let hai: u8 = get_xml_attr(&attrs, "hai")
                    .context("missing hai in <DORA/>")?
                    .parse()?;
                events.push(MjaiEvent::Dora {
                    dora_marker: tile136_to_mjai(hai, has_aka)?,
                });
            }
            "AGARI" => {
                let actor: u8 = get_xml_attr(&attrs, "who")
                    .context("missing who in <AGARI/>")?
                    .parse()?;
                let target: u8 = get_xml_attr(&attrs, "fromWho")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(actor);
                let pai = get_xml_attr(&attrs, "machi")
                    .and_then(|s| s.parse::<u8>().ok())
                    .map(|id| tile136_to_mjai(id, has_aka))
                    .transpose()?;
                let mut ura_markers = Vec::new();
                if let Some(ura_str) = get_xml_attr(&attrs, "doraHaiUra") {
                    for id in parse_csv_i32(ura_str)? {
                        ura_markers.push(tile136_to_mjai(id as u8, has_aka)?);
                    }
                }
                let (deltas, scores) = match get_xml_attr(&attrs, "sc") {
                    Some(sc_str) => {
                        let (d, s) = parse_tenhou_sc_deltas_and_scores(sc_str)?;
                        (Some(d), Some(s))
                    }
                    None => (None, None),
                };
                events.push(MjaiEvent::Hora {
                    actor,
                    target,
                    pai,
                    ura_markers,
                    deltas,
                    scores,
                });
            }
            "RYUUKYOKU" => {
                let reason = match get_xml_attr(&attrs, "type") {
                    Some("yao9") => Some("kyushukyuhai".to_string()),
                    Some("reach4") => Some("suuchariichi".to_string()),
                    Some("ron3") => Some("sanchahou".to_string()),
                    Some("kan4") => Some("suukantsu".to_string()),
                    Some("kaze4") => Some("suufonrenda".to_string()),
                    Some("nm") => Some("nagashimangan".to_string()),
                    _ => None,
                };
                let (deltas, scores) = match get_xml_attr(&attrs, "sc") {
                    Some(sc_str) => {
                        let (d, s) = parse_tenhou_sc_deltas_and_scores(sc_str)?;
                        (Some(d), Some(s))
                    }
                    None => (None, None),
                };
                events.push(MjaiEvent::Ryukyoku {
                    reason,
                    deltas,
                    scores,
                });
            }
            _ => {}
        }
    }

    if kyoku_open {
        events.push(MjaiEvent::EndKyoku);
    }
    if emitted_start_game {
        events.push(MjaiEvent::EndGame);
    }
    if events.is_empty() {
        bail!("no valid Mahjong events found in Tenhou XML log");
    }
    Ok(events)
}

// ============================================================================
// 2. Tenhou `tenhou.net/6` JSON & Mahjong Soul JSON -> `Vec<MjaiEvent>`
// ============================================================================

fn tenhou_json_code_to_mjai(code: i64) -> Result<String> {
    let s = match code {
        11..=19 => format!("{}m", code - 10),
        51 => "5mr".to_string(),
        21..=29 => format!("{}p", code - 20),
        52 => "5pr".to_string(),
        31..=39 => format!("{}s", code - 30),
        53 => "5sr".to_string(),
        41 => "E".to_string(),
        42 => "S".to_string(),
        43 => "W".to_string(),
        44 => "N".to_string(),
        45 => "P".to_string(),
        46 => "F".to_string(),
        47 => "C".to_string(),
        _ => bail!("invalid Tenhou/Majsoul JSON tile code: {code}"),
    };
    Ok(s)
}

#[derive(Clone, Debug)]
enum ParsedNet6Call {
    Chi {
        pai: String,
        consumed: [String; 2],
    },
    Pon {
        from_rel: Option<u8>,
        pai: String,
        consumed: [String; 2],
    },
    Daiminkan {
        from_rel: Option<u8>,
        pai: String,
        consumed: [String; 3],
    },
    Kakan {
        pai: String,
        consumed: [String; 3],
    },
    Ankan {
        consumed: [String; 4],
    },
    Kita {
        pai: String,
    },
}

fn parse_two_digit_tiles(digits: &str) -> Result<Vec<String>> {
    if !digits.len().is_multiple_of(2) {
        bail!("expected pairs of tile digits, got '{digits}'");
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for chunk in digits.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(chunk)?;
        let code: i64 = s.parse()?;
        out.push(tenhou_json_code_to_mjai(code)?);
    }
    Ok(out)
}

fn parse_net6_meld_string(s: &str) -> Result<ParsedNet6Call> {
    let Some((letter_pos, kind)) = s
        .char_indices()
        .find(|&(_, ch)| matches!(ch, 'c' | 'p' | 'm' | 'k' | 'a' | 'n'))
    else {
        bail!("unrecognized Tenhou/Majsoul JSON meld token '{s}'");
    };
    let before = &s[..letter_pos];
    let after = &s[letter_pos + 1..];

    match kind {
        'n' => {
            let mut tiles = parse_two_digit_tiles(before)?;
            tiles.extend(parse_two_digit_tiles(after)?);
            let pai = tiles.into_iter().next().unwrap_or_else(|| "N".to_string());
            Ok(ParsedNet6Call::Kita { pai })
        }
        'a' => {
            let mut tiles = parse_two_digit_tiles(before)?;
            tiles.extend(parse_two_digit_tiles(after)?);
            if tiles.len() != 4 {
                bail!("expected 4 tiles in Ankan '{s}'");
            }
            Ok(ParsedNet6Call::Ankan {
                consumed: [
                    tiles[0].clone(),
                    tiles[1].clone(),
                    tiles[2].clone(),
                    tiles[3].clone(),
                ],
            })
        }
        'c' => {
            let before_tiles = parse_two_digit_tiles(before)?;
            let after_tiles = parse_two_digit_tiles(after)?;
            if before_tiles.len() + after_tiles.len() != 3 || after_tiles.is_empty() {
                bail!("expected 3 tiles in Chi '{s}'");
            }
            let pai = after_tiles[0].clone();
            let mut cons = Vec::with_capacity(2);
            cons.extend(before_tiles);
            cons.extend(after_tiles.into_iter().skip(1));
            Ok(ParsedNet6Call::Chi {
                pai,
                consumed: [cons[0].clone(), cons[1].clone()],
            })
        }
        'p' => {
            let before_tiles = parse_two_digit_tiles(before)?;
            let after_tiles = parse_two_digit_tiles(after)?;
            if before_tiles.len() + after_tiles.len() != 3 || after_tiles.is_empty() {
                bail!("expected 3 tiles in Pon '{s}'");
            }
            let from_rel = match letter_pos {
                0 => Some(3), // Kamicha
                2 => Some(2), // Toimen
                4 => Some(1), // Shimocha
                _ => None,
            };
            let pai = after_tiles[0].clone();
            let mut cons = Vec::with_capacity(2);
            cons.extend(before_tiles);
            cons.extend(after_tiles.into_iter().skip(1));
            Ok(ParsedNet6Call::Pon {
                from_rel,
                pai,
                consumed: [cons[0].clone(), cons[1].clone()],
            })
        }
        'm' => {
            let before_tiles = parse_two_digit_tiles(before)?;
            let after_tiles = parse_two_digit_tiles(after)?;
            if before_tiles.len() + after_tiles.len() != 4 || after_tiles.is_empty() {
                bail!("expected 4 tiles in Daiminkan '{s}'");
            }
            let from_rel = match letter_pos {
                0 => Some(3), // Kamicha
                2 => Some(2), // Toimen
                6 => Some(1), // Shimocha
                _ => None,
            };
            let pai = after_tiles[0].clone();
            let mut cons = Vec::with_capacity(3);
            cons.extend(before_tiles);
            cons.extend(after_tiles.into_iter().skip(1));
            Ok(ParsedNet6Call::Daiminkan {
                from_rel,
                pai,
                consumed: [cons[0].clone(), cons[1].clone(), cons[2].clone()],
            })
        }
        'k' => {
            let before_tiles = parse_two_digit_tiles(before)?;
            let after_tiles = parse_two_digit_tiles(after)?;
            if before_tiles.len() + after_tiles.len() != 4 || after_tiles.is_empty() {
                bail!("expected 4 tiles in Kakan '{s}'");
            }
            let pai = after_tiles[0].clone();
            let mut cons = Vec::with_capacity(3);
            cons.extend(before_tiles);
            cons.extend(after_tiles.into_iter().skip(1));
            Ok(ParsedNet6Call::Kakan {
                pai,
                consumed: [cons[0].clone(), cons[1].clone(), cons[2].clone()],
            })
        }
        _ => unreachable!(),
    }
}

#[inline]
fn net6_rel_matches_discarder(cand_seat: usize, rel: u8, cur_seat: usize, num_p: usize) -> bool {
    if num_p == 3 {
        let mapped = match rel {
            1 => (cand_seat + 1) % 3,
            3 => (cand_seat + 2) % 3,
            2 => {
                if cand_seat == 0 {
                    2
                } else {
                    0
                }
            }
            _ => return false,
        };
        mapped == cur_seat
    } else {
        ((cand_seat + rel as usize) % 4) == cur_seat
    }
}

fn parse_tenhou_net6_json_to_mjai(root: &Value) -> Result<Vec<MjaiEvent>> {
    let rounds = root
        .get("log")
        .and_then(Value::as_array)
        .context("missing 'log' array in Tenhou/Majsoul JSON")?;

    let first_r = rounds.first().and_then(Value::as_array);
    let is_sanma_net6 = root
        .get("name")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.len() == 3
                || (arr.len() >= 4
                    && arr
                        .get(3)
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.trim().is_empty())
                    && first_r.is_some_and(|r| {
                        r.len() < 16
                            || r.get(1)
                                .and_then(Value::as_array)
                                .is_some_and(|sc| sc.len() == 3)
                            || r.get(13)
                                .and_then(Value::as_array)
                                .is_some_and(Vec::is_empty)
                    }))
        })
        || first_r.is_some_and(|r| {
            (13..16).contains(&r.len())
                || r.get(1)
                    .and_then(Value::as_array)
                    .is_some_and(|sc| sc.len() == 3)
                || (r.len() >= 16
                    && r.get(13)
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty))
        });

    let num_p = if is_sanma_net6 { 3usize } else { 4usize };
    let default_start = if is_sanma_net6 { 35_000i32 } else { 25_000i32 };
    let compact_3p_round_nums = is_sanma_net6
        && rounds.iter().any(|rv| {
            rv.as_array()
                .and_then(|r| r.first())
                .and_then(Value::as_array)
                .and_then(|h| h.first())
                .and_then(Value::as_u64)
                == Some(3)
        });

    let names: Vec<String> = root
        .get("name")
        .and_then(Value::as_array)
        .map(|arr| {
            (0..num_p)
                .map(|i| {
                    arr.get(i)
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("Player")
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_else(|| (0..num_p).map(|i| format!("Player{i}")).collect());

    let mut events = Vec::with_capacity(rounds.len() * 80 + 4);
    events.push(MjaiEvent::StartGame {
        names,
        id: None,
        kyoku_first: None,
        aka_flag: Some(true),
    });

    let min_round_len = 4 + num_p * 3;
    for (r_idx, round_val) in rounds.iter().enumerate() {
        let r_arr = round_val
            .as_array()
            .with_context(|| format!("round #{r_idx} in 'log' is not an array"))?;
        if r_arr.len() < min_round_len {
            bail!(
                "round #{r_idx} in 'log' has {} < {min_round_len} elements",
                r_arr.len()
            );
        }

        let header = r_arr[0]
            .as_array()
            .context("round[0] must be [round, honba, kyotaku]")?;
        let round_num = header.first().and_then(Value::as_u64).unwrap_or(0) as u8;
        let honba = header.get(1).and_then(Value::as_u64).unwrap_or(0) as u8;
        let kyotaku = header.get(2).and_then(Value::as_u64).unwrap_or(0) as u8;
        let (wind_idx, oya) = if is_sanma_net6 {
            if compact_3p_round_nums {
                (round_num / 3, round_num % 3)
            } else {
                (round_num / 4, (round_num % 4).min(2))
            }
        } else {
            (round_num / 4, round_num % 4)
        };
        let bakaze = match wind_idx {
            0 => "E",
            1 => "S",
            2 => "W",
            _ => "N",
        }
        .to_string();

        let s_arr = r_arr[1]
            .as_array()
            .context("round[1] scores array missing")?;
        let mut cur_scores = [0i32; 4];
        for (s, dst) in cur_scores.iter_mut().take(num_p).enumerate() {
            *dst = s_arr
                .get(s)
                .and_then(Value::as_i64)
                .unwrap_or(i64::from(default_start)) as i32;
        }

        let doras: Vec<String> = r_arr[2]
            .as_array()
            .context("round[2] dora array missing")?
            .iter()
            .filter_map(Value::as_i64)
            .map(tenhou_json_code_to_mjai)
            .collect::<Result<Vec<_>>>()?;
        let uras: Vec<String> = r_arr[3]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_i64)
                    .map(tenhou_json_code_to_mjai)
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();

        let init_dora = doras.first().cloned().unwrap_or_else(|| "1m".to_string());

        let mut tehais: [[String; 13]; 4] =
            std::array::from_fn(|_| std::array::from_fn(|_| String::new()));
        let mut draws: [&[Value]; 4] = [&[]; 4];
        let mut discards: [&[Value]; 4] = [&[]; 4];
        for s in 0..num_p {
            let h_arr = r_arr[4 + s * 3]
                .as_array()
                .with_context(|| format!("round #{r_idx} seat {s} haipai missing"))?;
            if h_arr.len() != 13 {
                bail!("round #{r_idx} seat {s} haipai len {} != 13", h_arr.len());
            }
            for i in 0..13 {
                let code = h_arr[i].as_i64().context("haipai tile must be integer")?;
                tehais[s][i] = tenhou_json_code_to_mjai(code)?;
            }
            draws[s] = r_arr[5 + s * 3]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            discards[s] = r_arr[6 + s * 3]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
        }

        events.push(MjaiEvent::StartKyoku {
            bakaze,
            kyoku: oya + 1,
            honba,
            kyotaku,
            oya,
            dora_marker: init_dora,
            scores: Some(cur_scores),
            tehais,
        });

        let mut draw_idx = [0usize; 4];
        let mut disc_idx = [0usize; 4];
        let mut last_drawn_str: [Option<String>; 4] = [None, None, None, None];
        let mut dora_cursor = 1usize;
        let mut pending_kandora = 0usize;
        let mut cur_seat = oya as usize;
        let mut last_discard: Option<(u8, String)> = None;
        let mut safety = 0usize;

        while draw_idx[cur_seat] < draws[cur_seat].len() {
            safety += 1;
            if safety > 1_000 {
                bail!("infinite loop guard triggered in Tenhou/Majsoul JSON round #{r_idx}");
            }

            let draw_item = &draws[cur_seat][draw_idx[cur_seat]];
            draw_idx[cur_seat] += 1;

            if let Some(code) = draw_item.as_i64() {
                let pai = tenhou_json_code_to_mjai(code)?;
                last_drawn_str[cur_seat] = Some(pai.clone());
                events.push(MjaiEvent::Tsumo {
                    actor: cur_seat as u8,
                    pai,
                });
            } else if let Some(call_str) = draw_item.as_str() {
                let target = last_discard.as_ref().map(|(s, _)| *s).unwrap_or(0);
                match parse_net6_meld_string(call_str)? {
                    ParsedNet6Call::Chi { pai, consumed } => {
                        last_drawn_str[cur_seat] = None;
                        events.push(MjaiEvent::Chi {
                            actor: cur_seat as u8,
                            target,
                            pai,
                            consumed,
                        });
                    }
                    ParsedNet6Call::Pon { pai, consumed, .. } => {
                        last_drawn_str[cur_seat] = None;
                        events.push(MjaiEvent::Pon {
                            actor: cur_seat as u8,
                            target,
                            pai,
                            consumed,
                        });
                    }
                    ParsedNet6Call::Daiminkan { pai, consumed, .. } => {
                        last_drawn_str[cur_seat] = None;
                        events.push(MjaiEvent::Daiminkan {
                            actor: cur_seat as u8,
                            target,
                            pai,
                            consumed,
                        });
                        if discards[cur_seat]
                            .get(disc_idx[cur_seat])
                            .and_then(Value::as_i64)
                            == Some(0)
                        {
                            disc_idx[cur_seat] += 1;
                        }
                        pending_kandora += 1;
                        continue;
                    }
                    _ => bail!("unexpected draw-slot meld '{call_str}'"),
                }
            }

            let Some(disc_item) = discards[cur_seat].get(disc_idx[cur_seat]) else {
                break;
            };
            disc_idx[cur_seat] += 1;

            if disc_item.as_i64() == Some(0) {
                continue;
            }

            if let Some(s) = disc_item.as_str()
                && s.contains('a')
            {
                let ParsedNet6Call::Ankan { consumed } = parse_net6_meld_string(s)? else {
                    unreachable!()
                };
                last_drawn_str[cur_seat] = None;
                events.push(MjaiEvent::Ankan {
                    actor: cur_seat as u8,
                    consumed,
                });
                if dora_cursor < doras.len() {
                    events.push(MjaiEvent::Dora {
                        dora_marker: doras[dora_cursor].clone(),
                    });
                    dora_cursor += 1;
                }
                continue;
            }

            if let Some(s) = disc_item.as_str()
                && s.contains('n')
            {
                let ParsedNet6Call::Kita { pai } = parse_net6_meld_string(s)? else {
                    unreachable!()
                };
                last_drawn_str[cur_seat] = None;
                events.push(MjaiEvent::Kita {
                    actor: cur_seat as u8,
                    pai: pai.clone(),
                });
                last_discard = Some((cur_seat as u8, pai));
                if draw_idx[cur_seat] >= draws[cur_seat].len() {
                    break;
                }
                continue;
            }

            if let Some(s) = disc_item.as_str()
                && s.contains('k')
            {
                let ParsedNet6Call::Kakan { pai, consumed } = parse_net6_meld_string(s)? else {
                    unreachable!()
                };
                last_drawn_str[cur_seat] = None;
                events.push(MjaiEvent::Kakan {
                    actor: cur_seat as u8,
                    pai: pai.clone(),
                    consumed,
                });
                last_discard = Some((cur_seat as u8, pai));
                if draw_idx[cur_seat] >= draws[cur_seat].len() {
                    break;
                }
                pending_kandora += 1;
                continue;
            }

            // Normal or Reach discard
            let mut is_reach = false;
            let raw_code: i64 = if let Some(c) = disc_item.as_i64() {
                c
            } else if let Some(s) = disc_item.as_str() {
                if let Some(rest) = s.strip_prefix('r') {
                    is_reach = true;
                    rest.parse()?
                } else {
                    s.parse()?
                }
            } else {
                bail!("invalid discard item {disc_item}");
            };

            if is_reach {
                events.push(MjaiEvent::Reach {
                    actor: cur_seat as u8,
                });
            }
            let (pai, tsumogiri) = if raw_code == 60 {
                let drawn = last_drawn_str[cur_seat]
                    .clone()
                    .context("tsumogiri code 60 without prior drawn tile")?;
                (drawn, true)
            } else {
                let p = tenhou_json_code_to_mjai(raw_code)?;
                let tg = last_drawn_str[cur_seat].as_deref() == Some(p.as_str());
                (p, tg)
            };
            last_drawn_str[cur_seat] = None;
            events.push(MjaiEvent::Dahai {
                actor: cur_seat as u8,
                pai: pai.clone(),
                tsumogiri,
            });
            last_discard = Some((cur_seat as u8, pai.clone()));

            // If all draw streams are exhausted, the round ended immediately on this discard (Ron or Exhaustive Draw)!
            if (0..num_p).all(|s| draw_idx[s] >= draws[s].len()) {
                break;
            }

            if is_reach {
                cur_scores[cur_seat] -= 1000;
                let mut d = [0i32; 4];
                d[cur_seat] = -1000;
                events.push(MjaiEvent::ReachAccepted {
                    actor: cur_seat as u8,
                    deltas: Some(d),
                    scores: Some(cur_scores),
                });
            }
            while pending_kandora > 0 {
                pending_kandora -= 1;
                if dora_cursor < doras.len() {
                    events.push(MjaiEvent::Dora {
                        dora_marker: doras[dora_cursor].clone(),
                    });
                    dora_cursor += 1;
                }
            }

            // Check if any opponent's immediate next draw item calls `(cur_seat, pai)`.
            let mut next_caller: Option<usize> = None;
            for offset in 1..num_p {
                let cand_seat = (cur_seat + offset) % num_p;
                let Some(next_draw) = draws[cand_seat].get(draw_idx[cand_seat]) else {
                    continue;
                };
                let Some(call_s) = next_draw.as_str() else {
                    continue;
                };
                if let Ok(parsed_call) = parse_net6_meld_string(call_s) {
                    let matches_this = match parsed_call {
                        ParsedNet6Call::Pon {
                            from_rel,
                            pai: ref cp,
                            ..
                        }
                        | ParsedNet6Call::Daiminkan {
                            from_rel,
                            pai: ref cp,
                            ..
                        } => {
                            cp == &pai
                                && from_rel.is_none_or(|rel| {
                                    net6_rel_matches_discarder(cand_seat, rel, cur_seat, num_p)
                                })
                        }
                        ParsedNet6Call::Chi { pai: ref cp, .. } => {
                            !is_sanma_net6 && offset == 1 && cp == &pai
                        }
                        _ => false,
                    };
                    if matches_this {
                        // Prefer Pon/Daiminkan if ever ambiguous, though only the actual caller appears in the log!
                        next_caller = Some(cand_seat);
                        break;
                    }
                }
            }

            cur_seat = next_caller.unwrap_or((cur_seat + 1) % num_p);
        }

        // Parse terminal result array (`r_arr[13]` in 14-element 3P JSON or `r_arr[16]` in 17-element JSON).
        let res_idx = if r_arr.len() >= 17 { 16 } else { 4 + num_p * 3 };
        if let Some(res_arr) = r_arr.get(res_idx).and_then(Value::as_array)
            && let Some(tag) = res_arr.first().and_then(Value::as_str)
        {
            if tag == "和了" {
                let mut i = 1usize;
                while i + 1 < res_arr.len() {
                    let deltas = parse_json_deltas_4(&res_arr[i]);
                    let info = res_arr[i + 1].as_array();
                    let winner = info
                        .and_then(|a| a.first())
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as u8;
                    let target = info
                        .and_then(|a| a.get(1))
                        .and_then(Value::as_u64)
                        .unwrap_or(winner as u64) as u8;
                    if let Some(d) = deltas {
                        for s in 0..num_p {
                            cur_scores[s] += d[s];
                        }
                    }
                    let win_pai = if winner == target {
                        last_drawn_str[winner as usize].clone()
                    } else {
                        last_discard.as_ref().map(|(_, p)| p.clone())
                    };
                    events.push(MjaiEvent::Hora {
                        actor: winner,
                        target,
                        pai: win_pai,
                        ura_markers: uras.clone(),
                        deltas,
                        scores: Some(cur_scores),
                    });
                    i += 2;
                }
            } else {
                let deltas = res_arr.get(1).and_then(parse_json_deltas_4);
                if let Some(d) = deltas {
                    for s in 0..num_p {
                        cur_scores[s] += d[s];
                    }
                }
                let reason = match tag {
                    "九種九牌" => Some("kyushukyuhai".to_string()),
                    "四家立直" => Some("suuchariichi".to_string()),
                    "三家和了" | "三家和" => Some("sanchahou".to_string()),
                    "四槓散了" => Some("suukantsu".to_string()),
                    "四風連打" => Some("suufonrenda".to_string()),
                    "流し満貫" => Some("nagashimangan".to_string()),
                    _ => None,
                };
                events.push(MjaiEvent::Ryukyoku {
                    reason,
                    deltas,
                    scores: Some(cur_scores),
                });
            }
        }

        events.push(MjaiEvent::EndKyoku);
    }

    events.push(MjaiEvent::EndGame);
    Ok(events)
}

fn parse_json_deltas_4(v: &Value) -> Option<[i32; 4]> {
    let arr = v.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_i64()? as i32,
        arr[1].as_i64()? as i32,
        arr[2].as_i64()? as i32,
        arr.get(3).and_then(Value::as_i64).unwrap_or(0) as i32,
    ])
}

/// Parse Mahjong Soul `RecordNewRound` / `RecordDealTile` / `RecordDiscardTile` JSON records into `Vec<MjaiEvent>`.
fn parse_majsoul_records_json_to_mjai(root: &Value) -> Result<Vec<MjaiEvent>> {
    let records = root
        .get("records")
        .or_else(|| root.get("actions"))
        .and_then(Value::as_array)
        .context("missing 'records' or 'actions' array in Mahjong Soul JSON")?;

    let inferred_majsoul_players = root
        .get("accounts")
        .or_else(|| root.get("players"))
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .map_or_else(
            || {
                records
                    .iter()
                    .find_map(|rec| {
                        let name = rec
                            .get("name")
                            .or_else(|| rec.get("type"))
                            .and_then(Value::as_str)?;
                        if name.rsplit('.').next().unwrap_or(name) == "RecordNewRound" {
                            let d = rec.get("data").unwrap_or(rec);
                            let sc_len = d.get("scores")?.as_array()?.len();
                            Some(if sc_len == 3 { 3 } else { 4 })
                        } else {
                            None
                        }
                    })
                    .unwrap_or(4)
            },
            |arr| if arr.len() == 3 { 3 } else { 4 },
        );

    let names: Vec<String> = root
        .get("accounts")
        .or_else(|| root.get("players"))
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .map(|arr| {
            (0..inferred_majsoul_players)
                .map(|s| {
                    arr.iter()
                        .find(|p| p.get("seat").and_then(Value::as_u64).unwrap_or(0) == s as u64)
                        .or_else(|| arr.get(s))
                        .and_then(|p| p.get("nickname").or_else(|| p.get("name")))
                        .and_then(Value::as_str)
                        .unwrap_or("Player")
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_else(|| {
            (0..inferred_majsoul_players)
                .map(|i| format!("Player{i}"))
                .collect()
        });

    let mut events = Vec::new();
    events.push(MjaiEvent::StartGame {
        names,
        id: None,
        kyoku_first: None,
        aka_flag: Some(true),
    });

    let mut kyoku_open = false;
    let mut revealed_dora_count: usize = 0;
    let emit_incremental_majsoul_doras =
        |data: &Value, revealed_cnt: &mut usize, out_evs: &mut Vec<MjaiEvent>| -> Result<()> {
            if let Some(doras) = data.get("doras").and_then(Value::as_array) {
                let cap = doras.len().min(5);
                while *revealed_cnt < cap {
                    if let Some(d_str) = doras[*revealed_cnt].as_str() {
                        out_evs.push(MjaiEvent::Dora {
                            dora_marker: majsoul_tile_str_to_mjai(d_str)?,
                        });
                    }
                    *revealed_cnt += 1;
                }
            } else if let Some(d_str) = data.get("dora").and_then(Value::as_str)
                && *revealed_cnt < 5
            {
                out_evs.push(MjaiEvent::Dora {
                    dora_marker: majsoul_tile_str_to_mjai(d_str)?,
                });
                *revealed_cnt += 1;
            }
            Ok(())
        };
    let mut seat_hand_aka = [[false; 3]; 4];
    let mut seat_pon_aka = [[false; 3]; 4];
    let mut last_discard: Option<(u8, String)> = None;
    let mut pending_reach_seat: Option<u8> = None;
    let mut tracked_scores = [25_000i32; 4];

    for rec in records {
        let name = rec
            .get("name")
            .or_else(|| rec.get("type"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let data = rec.get("data").unwrap_or(rec);
        let short_name = name.rsplit('.').next().unwrap_or(name);

        match short_name {
            "RecordNewRound" => {
                if kyoku_open {
                    events.push(MjaiEvent::EndKyoku);
                }
                pending_reach_seat = None;
                seat_hand_aka = [[false; 3]; 4];
                seat_pon_aka = [[false; 3]; 4];
                let chang = data.get("chang").and_then(Value::as_u64).unwrap_or(0) as u8;
                let ju = data.get("ju").and_then(Value::as_u64).unwrap_or(0) as u8;
                let ben = data.get("ben").and_then(Value::as_u64).unwrap_or(0) as u8;
                let liqibang = data.get("liqibang").and_then(Value::as_u64).unwrap_or(0) as u8;
                let bakaze = match chang {
                    0 => "E",
                    1 => "S",
                    2 => "W",
                    _ => "N",
                }
                .to_string();
                if let Some(sc) = data.get("scores").and_then(parse_json_deltas_4) {
                    tracked_scores = sc;
                }
                let dora_raw = data
                    .get("doras")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .or_else(|| data.get("dora"))
                    .and_then(Value::as_str)
                    .unwrap_or("1m");
                let dora_marker = majsoul_tile_str_to_mjai(dora_raw)?;

                let mut tehais: [[String; 13]; 4] =
                    std::array::from_fn(|_| std::array::from_fn(|_| String::new()));
                let mut dealer_14th: Option<String> = None;
                for (s, seat_tehai) in tehais.iter_mut().enumerate() {
                    let key = format!("tiles{s}");
                    let Some(arr) = data.get(&key).and_then(Value::as_array) else {
                        if s == 3 {
                            break;
                        }
                        bail!("missing {key} in RecordNewRound");
                    };
                    if s == 3 && arr.is_empty() {
                        break;
                    }
                    if arr.len() < 13 {
                        bail!("{key} has {} < 13 tiles", arr.len());
                    }
                    for i in 0..13 {
                        let mj = majsoul_tile_str_to_mjai(
                            arr[i].as_str().context("tile string expected")?,
                        )?;
                        if let Ok((t34, is_aka)) = parse_known_tile(&mj)
                            && is_aka
                            && let Some(sl) = t34.aka_slot()
                        {
                            seat_hand_aka[s & 3][sl] = true;
                        }
                        seat_tehai[i] = mj;
                    }
                    if s == ju as usize && arr.len() >= 14 {
                        let mj14 = majsoul_tile_str_to_mjai(
                            arr[13].as_str().context("14th tile string expected")?,
                        )?;
                        if let Ok((t34, is_aka)) = parse_known_tile(&mj14)
                            && is_aka
                            && let Some(sl) = t34.aka_slot()
                        {
                            seat_hand_aka[s & 3][sl] = true;
                        }
                        dealer_14th = Some(mj14);
                    }
                }

                events.push(MjaiEvent::StartKyoku {
                    bakaze,
                    kyoku: ju + 1,
                    honba: ben,
                    kyotaku: liqibang,
                    oya: ju,
                    dora_marker,
                    scores: Some(tracked_scores),
                    tehais,
                });
                revealed_dora_count = 1;
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
                if let Some(first_draw) = dealer_14th {
                    events.push(MjaiEvent::Tsumo {
                        actor: ju,
                        pai: first_draw,
                    });
                }
                kyoku_open = true;
            }
            "RecordDealTile" => {
                flush_majsoul_pending_reach(
                    &mut pending_reach_seat,
                    &mut tracked_scores,
                    &mut events,
                );
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
                let actor = data.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                let pai = majsoul_tile_str_to_mjai(
                    data.get("tile").and_then(Value::as_str).unwrap_or("1m"),
                )?;
                if let Ok((t34, is_aka)) = parse_known_tile(&pai)
                    && is_aka
                    && let Some(sl) = t34.aka_slot()
                {
                    seat_hand_aka[(actor as usize) & 3][sl] = true;
                }
                events.push(MjaiEvent::Tsumo { actor, pai });
            }
            "RecordDora" => {
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
            }
            "RecordDiscardTile" => {
                let actor = data.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                let pai = majsoul_tile_str_to_mjai(
                    data.get("tile").and_then(Value::as_str).unwrap_or("1m"),
                )?;
                if let Ok((t34, is_aka)) = parse_known_tile(&pai)
                    && is_aka
                    && let Some(sl) = t34.aka_slot()
                {
                    seat_hand_aka[(actor as usize) & 3][sl] = false;
                }
                let is_liqi = data
                    .get("is_liqi")
                    .or_else(|| data.get("is_wliqi"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let moqie = data.get("moqie").and_then(Value::as_bool).unwrap_or(false);
                if is_liqi {
                    events.push(MjaiEvent::Reach { actor });
                    pending_reach_seat = Some(actor);
                }
                events.push(MjaiEvent::Dahai {
                    actor,
                    pai: pai.clone(),
                    tsumogiri: moqie,
                });
                last_discard = Some((actor, pai));
                // Delayed Daiminkan/Kakan Kan-dora in raw `liqi.proto` `RecordDiscardTile.doras` flips after `Dahai`:
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
            }
            "RecordChiPengGang" => {
                flush_majsoul_pending_reach(
                    &mut pending_reach_seat,
                    &mut tracked_scores,
                    &mut events,
                );
                let actor = data.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                let kind = data.get("type").and_then(Value::as_u64).unwrap_or(0);
                let tiles_arr = data
                    .get("tiles")
                    .and_then(Value::as_array)
                    .context("missing tiles in RecordChiPengGang")?;
                let froms_arr = data.get("froms").and_then(Value::as_array);
                let mut target = last_discard.as_ref().map(|(s, _)| *s).unwrap_or(0);
                let mut called_idx = tiles_arr.len().saturating_sub(1);
                if let Some(fs) = froms_arr {
                    for (idx, fv) in fs.iter().enumerate() {
                        if let Some(f_seat) = fv.as_u64()
                            && (f_seat as u8) != actor
                        {
                            target = f_seat as u8;
                            called_idx = idx;
                            break;
                        }
                    }
                }
                let mut parsed_tiles = Vec::with_capacity(tiles_arr.len());
                for tv in tiles_arr {
                    parsed_tiles.push(majsoul_tile_str_to_mjai(
                        tv.as_str().context("tile string expected")?,
                    )?);
                }
                let pai = parsed_tiles[called_idx].clone();
                let cons: Vec<String> = parsed_tiles
                    .into_iter()
                    .enumerate()
                    .filter_map(|(idx, t)| (idx != called_idx).then_some(t))
                    .collect();
                for c_mj in &cons {
                    if let Ok((ct34, c_aka)) = parse_known_tile(c_mj)
                        && c_aka
                        && let Some(sl) = ct34.aka_slot()
                    {
                        seat_hand_aka[(actor as usize) & 3][sl] = false;
                    }
                }
                if kind == 1
                    && let Ok((pt34, p_aka)) = parse_known_tile(&pai)
                    && let Some(sl) = pt34.aka_slot()
                {
                    let cons_aka = cons
                        .iter()
                        .any(|c_mj| parse_known_tile(c_mj).is_ok_and(|(_, a)| a));
                    seat_pon_aka[(actor as usize) & 3][sl] = p_aka || cons_aka;
                }
                match kind {
                    0 => events.push(MjaiEvent::Chi {
                        actor,
                        target,
                        pai,
                        consumed: [cons[0].clone(), cons[1].clone()],
                    }),
                    1 => events.push(MjaiEvent::Pon {
                        actor,
                        target,
                        pai,
                        consumed: [cons[0].clone(), cons[1].clone()],
                    }),
                    _ => events.push(MjaiEvent::Daiminkan {
                        actor,
                        target,
                        pai,
                        consumed: [cons[0].clone(), cons[1].clone(), cons[2].clone()],
                    }),
                }
            }
            "RecordAnGangAddGang" => {
                let actor = data.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                let kind = data.get("type").and_then(Value::as_u64).unwrap_or(3);
                let raw_t = data.get("tiles").and_then(Value::as_str).unwrap_or("1m");
                let pai = majsoul_tile_str_to_mjai(raw_t)?;
                let (t34, raw_is_aka) = parse_known_tile(&pai)?;
                let a_idx = (actor as usize) & 3;
                if kind == 2 {
                    // Kakan (`AddGang`): only include red five in `consumed` if the existing `Pon` actually held it!
                    let added_aka = raw_is_aka;
                    if added_aka && let Some(sl) = t34.aka_slot() {
                        seat_hand_aka[a_idx][sl] = false;
                    }
                    let pon_had_aka = t34.aka_slot().is_some_and(|sl| seat_pon_aka[a_idx][sl]);
                    events.push(MjaiEvent::Kakan {
                        actor,
                        pai: pai.clone(),
                        consumed: [
                            t34.to_mjai_str(pon_had_aka && !added_aka).to_string(),
                            t34.to_mjai_str(false).to_string(),
                            t34.to_mjai_str(false).to_string(),
                        ],
                    });
                } else {
                    // Ankan (`AnGang`): include red five iff `raw_t` was red or `actor`'s tracked hand held that red five!
                    let ankan_has_aka =
                        raw_is_aka || t34.aka_slot().is_some_and(|sl| seat_hand_aka[a_idx][sl]);
                    if let Some(sl) = t34.aka_slot() {
                        seat_hand_aka[a_idx][sl] = false;
                    }
                    events.push(MjaiEvent::Ankan {
                        actor,
                        consumed: [
                            t34.to_mjai_str(ankan_has_aka).to_string(),
                            t34.to_mjai_str(false).to_string(),
                            t34.to_mjai_str(false).to_string(),
                            t34.to_mjai_str(false).to_string(),
                        ],
                    });
                    // Immediate Ankan Kan-dora in raw `liqi.proto` `RecordAnGangAddGang.doras`:
                    emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
                }
                last_discard = Some((actor, pai));
            }
            "RecordBaBei" => {
                flush_majsoul_pending_reach(
                    &mut pending_reach_seat,
                    &mut tracked_scores,
                    &mut events,
                );
                let actor = data.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                events.push(MjaiEvent::Kita {
                    actor,
                    pai: "N".to_string(),
                });
                last_discard = Some((actor, "N".to_string()));
            }
            "RecordHule" => {
                pending_reach_seat = None;
                let deltas = data.get("delta_scores").and_then(parse_json_deltas_4);
                let post_sc = data.get("scores").and_then(parse_json_deltas_4);
                if let Some(sc) = post_sc {
                    tracked_scores = sc;
                } else if let Some(d) = deltas {
                    for s in 0..4 {
                        tracked_scores[s] += d[s];
                    }
                }
                if let Some(hules) = data.get("hules").and_then(Value::as_array) {
                    for h in hules {
                        let actor = h.get("seat").and_then(Value::as_u64).unwrap_or(0) as u8;
                        let zimo = h.get("zimo").and_then(Value::as_bool).unwrap_or(false);
                        let target = if zimo {
                            actor
                        } else {
                            last_discard.as_ref().map(|(s, _)| *s).unwrap_or(0)
                        };
                        let pai = h
                            .get("hu_tile")
                            .and_then(Value::as_str)
                            .map(majsoul_tile_str_to_mjai)
                            .transpose()?;
                        events.push(MjaiEvent::Hora {
                            actor,
                            target,
                            pai,
                            ura_markers: Vec::new(),
                            deltas,
                            scores: Some(tracked_scores),
                        });
                    }
                }
            }
            "RecordNoTile" | "RecordLiuJu" => {
                flush_majsoul_pending_reach(
                    &mut pending_reach_seat,
                    &mut tracked_scores,
                    &mut events,
                );
                let deltas = data
                    .get("scores")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|s| s.get("delta_scores"))
                    .and_then(parse_json_deltas_4);
                if let Some(d) = deltas {
                    for s in 0..4 {
                        tracked_scores[s] += d[s];
                    }
                }
                events.push(MjaiEvent::Ryukyoku {
                    reason: None,
                    deltas,
                    scores: Some(tracked_scores),
                });
            }
            _ => {}
        }
    }

    if kyoku_open {
        events.push(MjaiEvent::EndKyoku);
    }
    events.push(MjaiEvent::EndGame);
    Ok(events)
}

fn flush_majsoul_pending_reach(
    pending_reach_seat: &mut Option<u8>,
    tracked_scores: &mut [i32; 4],
    events: &mut Vec<MjaiEvent>,
) {
    if let Some(r_seat) = pending_reach_seat.take() {
        tracked_scores[r_seat as usize] -= 1000;
        let mut d = [0i32; 4];
        d[r_seat as usize] = -1000;
        events.push(MjaiEvent::ReachAccepted {
            actor: r_seat,
            deltas: Some(d),
            scores: Some(*tracked_scores),
        });
    }
}

fn majsoul_tile_str_to_mjai(s: &str) -> Result<String> {
    let trimmed = s.trim();
    let (tile, is_aka) = parse_known_tile(trimmed)?;
    Ok(tile.to_mjai_str(is_aka).to_string())
}

// ============================================================================
// 3. Game Replay & Neural Decision Evaluation Engine
// ============================================================================

struct CapturedDecision {
    kyoku_index: usize,
    kyoku_label: String,
    turn: u8,
    seat: u8,
    kyoku_snapshot: Box<KyokuState>,
    legal_mask: LegalActionMask,
    player_action: Action,
}

fn format_kyoku_label(round_wind: u8, kyoku_idx: u8, honba: u8) -> String {
    let wind_name = match round_wind {
        0 => "East",
        1 => "South",
        2 => "West",
        _ => "North",
    };
    format!("{wind_name} {} (Honba {honba})", kyoku_idx + 1)
}

fn format_hand_and_melds(hand: &HandCounts, melds: &[MeldInfo], kita_count: u8) -> String {
    let mut out = String::with_capacity(48);
    for (suit_idx, suffix) in [(0usize, 'm'), (9, 'p'), (18, 's'), (27, 'z')] {
        let len = if suffix == 'z' { 7 } else { 9 };
        let mut suit_buf = String::new();
        for r in 0..len {
            let t = Tile34((suit_idx + r) as u8);
            let cnt = hand.counts[t.index()];
            if cnt == 0 {
                continue;
            }
            let has_aka = t.aka_slot().is_some_and(|slot| hand.aka[slot]);
            if has_aka {
                suit_buf.push('0');
                for _ in 1..cnt {
                    suit_buf.push(char::from(b'1' + (r as u8)));
                }
            } else {
                for _ in 0..cnt {
                    suit_buf.push(char::from(b'1' + (r as u8)));
                }
            }
        }
        if !suit_buf.is_empty() {
            out.push_str(&suit_buf);
            out.push(suffix);
        }
    }
    if !melds.is_empty() || kita_count > 0 {
        out.push_str(" [");
        for (idx, m) in melds.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let tag = match m.kind {
                MeldKind::Chi => "Chi",
                MeldKind::Pon => "Pon",
                MeldKind::Daiminkan => "Minkan",
                MeldKind::Kakan => "Kakan",
                MeldKind::Ankan => "Ankan",
            };
            let _ = write!(out, "{tag}({})", m.base_tile);
        }
        if kita_count > 0 {
            if !melds.is_empty() {
                out.push(' ');
            }
            let _ = write!(out, "Kita(N)x{kita_count}");
        }
        out.push(']');
    }
    out
}

fn format_action_label(ks: &KyokuState, seat: u8, act: Action) -> String {
    if ks.phase.is_kan_select()
        && let Some(kt) = act.as_kan_tile()
    {
        return format!("Kan({})", kt.to_mjai_str(false));
    }
    match act {
        Action::PASS => "Pass".to_string(),
        Action::REACH => "Riichi".to_string(),
        Action::HORA => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Ron({})", tile.to_mjai_str(is_aka))
            }
            _ => "Tsumo".to_string(),
        },
        Action::RYUKYOKU => "KyushuKyuhai".to_string(),
        Action::PON => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Pon({})", tile.to_mjai_str(is_aka))
            }
            _ => "Pon".to_string(),
        },
        Action::KAN => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Daiminkan({})", tile.to_mjai_str(is_aka))
            }
            _ => {
                let m = ks.kan_candidates_mask(seat);
                if m.count_ones() == 1 {
                    let kt = Tile34(m.trailing_zeros() as u8);
                    format!("Kan({})", kt.to_mjai_str(false))
                } else {
                    "Kan".to_string()
                }
            }
        },
        Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH => {
            let ev = action_to_mjai_response(ks, seat, act, None);
            if let MjaiEvent::Chi { pai, consumed, .. } = ev {
                format!("Chi({pai} w/ {}{})", consumed[0], consumed[1])
            } else {
                format!("{act:?}")
            }
        }
        _ if act.is_discard() => {
            let (t, is_aka) = act.as_discard().unwrap();
            let tg = ks.players[seat as usize].last_drawn == Some((t, is_aka));
            if tg {
                format!("Cut {} (tsumogiri)", t.to_mjai_str(is_aka))
            } else {
                format!("Cut {}", t.to_mjai_str(is_aka))
            }
        }
        _ => format!("Action({})", act.0),
    }
}

fn phase_kind_name(phase: DecisionPhase) -> &'static str {
    match phase {
        DecisionPhase::SelfTurn { .. } => "self_turn",
        DecisionPhase::ReachDiscard { .. } => "reach_discard",
        DecisionPhase::MeldDiscard { .. } => "meld_discard",
        DecisionPhase::KanSelect { .. } => "kan_select",
        DecisionPhase::Claim { .. } => "claim",
        DecisionPhase::Finished => "finished",
    }
}

fn maybe_capture_decision(
    ks: &KyokuState,
    seat: u8,
    player_action: Action,
    reviewed_seat: Option<u8>,
    kyoku_index: usize,
    kyoku_label: &str,
    captured: &mut Vec<CapturedDecision>,
) {
    if let Some(target_seat) = reviewed_seat
        && seat != target_seat
    {
        return;
    }
    let legal = ks.legal_actions(seat);
    if legal.count() < 2 || !legal.contains(player_action) {
        return;
    }
    let turn = (ks.players[seat as usize].discards.len() as u8).saturating_add(1);
    captured.push(CapturedDecision {
        kyoku_index,
        kyoku_label: kyoku_label.to_string(),
        turn,
        seat,
        kyoku_snapshot: Box::new(ks.clone()),
        legal_mask: legal,
        player_action,
    });
}

fn capture_passed_open_claims(
    ks: &KyokuState,
    exclude_seat: Option<u8>,
    only_higher_priority_than: Option<Action>,
    reviewed_seat: Option<u8>,
    kyoku_index: usize,
    kyoku_label: &str,
    captured: &mut Vec<CapturedDecision>,
) {
    let DecisionPhase::Claim { discarder, .. } = ks.phase else {
        return;
    };
    for s in 0..4u8 {
        if s == discarder || Some(s) == exclude_seat || ks.claim_responses[s as usize].is_some() {
            continue;
        }
        let legal = ks.legal_actions(s);
        if legal.count() < 2 {
            continue;
        }
        let had_higher_priority = match only_higher_priority_than {
            None => true,
            Some(Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH) => {
                // Any player who could Hora, Pon, or Daiminkan had strict priority over Chi!
                legal.contains(Action::HORA)
                    || legal.contains(Action::PON)
                    || legal.contains(Action::KAN)
            }
            Some(Action::PON | Action::KAN) => {
                // Only a player who could Hora had strict priority over Pon/Daiminkan!
                legal.contains(Action::HORA)
            }
            _ => false,
        };
        if had_higher_priority {
            maybe_capture_decision(
                ks,
                s,
                Action::PASS,
                reviewed_seat,
                kyoku_index,
                kyoku_label,
                captured,
            );
        }
    }
}

/// Replay `events`, evaluate every non-forced decision for `reviewed_seat` (`None` = all known seats)
/// strictly from Hero's blind public+own-hand perspective (`omniscient_oracle = false`), optionally
/// refining critical turns with blind posterior search (`search_cfg`), and build a [`ReviewReport`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_game_review(
    source_format: DetectedLogFormat,
    events: &[MjaiEvent],
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    engine: &InferenceEngine,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<ReviewReport> {
    evaluate_game_review_with_oracle(
        source_format,
        events,
        rules,
        ruleset_name,
        reviewed_seat,
        engine,
        gating,
        search_cfg,
        false,
    )
}

/// Replay `events` and build a [`ReviewReport`], allowing optional opt-in to omniscient `Q_oracle`
/// advantages (`omniscient_oracle = true`) when `search_cfg` is `None` and the checkpoint retains `ftt.q_oracle.*`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_game_review_with_oracle(
    source_format: DetectedLogFormat,
    events: &[MjaiEvent],
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    engine: &InferenceEngine,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
    omniscient_oracle: bool,
) -> Result<ReviewReport> {
    let max_seats = rules.active_players() as u8;
    if let Some(s) = reviewed_seat
        && s >= max_seats
    {
        bail!("--seat must be 0..={}, got {s}", max_seats - 1);
    }
    if rules.is_sanma() && engine.generation() == ModelGeneration::V1 {
        bail!(
            "Janri v1 supports 4-player Riichi only; use a Janri v2 checkpoint for 3-player Sanma review"
        );
    }
    if engine.generation() == ModelGeneration::V2 {
        return evaluate_game_review_v2(
            source_format,
            events,
            rules,
            ruleset_name,
            reviewed_seat,
            engine,
            gating,
            search_cfg,
            omniscient_oracle,
        );
    }

    let mut player_names = vec![
        "Player0".to_string(),
        "Player1".to_string(),
        "Player2".to_string(),
        "Player3".to_string(),
    ];
    let mut tracked_scores = [rules.start_score; 4];
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_labels: Vec<String> = Vec::new();
    let mut captured: Vec<CapturedDecision> = Vec::new();

    let mut ev_idx = 0usize;
    while ev_idx < events.len() {
        let ev = &events[ev_idx];
        ev_idx += 1;
        match ev {
            MjaiEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                table_history = [janri_core::SeatGameHistory::default(); 4];
            }
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = current_kyoku.as_mut() {
                    prev.record_completed_into_history(&mut table_history);
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    tracked_scores,
                    tehais,
                )?;
                ks.table_history = table_history;
                tracked_scores = ks.scores;
                let label = format_kyoku_label(ks.round_wind, ks.kyoku_idx, ks.honba);
                kyoku_labels.push(label);
                current_kyoku = Some(ks);
            }
            MjaiEvent::Tsumo { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Reach { actor } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::REACH,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dahai { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (tile, is_aka) = parse_known_tile(pai)?;
                    let act = Action::from_discard(tile, is_aka);
                    maybe_capture_decision(
                        ks,
                        *actor,
                        act,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Chi {
                actor,
                pai,
                consumed,
                ..
            } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (_, _, chi_act, _) = decode_mjai_chi(pai, consumed)?;
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(chi_act),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        chi_act,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Pon { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(Action::PON),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::PON,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(Action::KAN),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    let (kt, _) = parse_known_tile(&consumed[0])?;
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    if ks.kan_candidates_mask(*actor).count_ones() >= 2 {
                        let mut ks_sel = ks.clone();
                        if ks_sel.apply_action(*actor, Action::KAN) {
                            maybe_capture_decision(
                                &ks_sel,
                                *actor,
                                Action::from_kan_tile(kt),
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    let (kt, _) = parse_known_tile(pai)?;
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    if ks.kan_candidates_mask(*actor).count_ones() >= 2 {
                        let mut ks_sel = ks.clone();
                        if ks_sel.apply_action(*actor, Action::KAN) {
                            maybe_capture_decision(
                                &ks_sel,
                                *actor,
                                Action::from_kan_tile(kt),
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dora { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(
                        ks.phase,
                        DecisionPhase::Claim { is_kakan: true, .. }
                            | DecisionPhase::Claim { is_ankan: true, .. }
                    ) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    ks.apply_live_mjai_event(ev)?;
                }
            }
            MjaiEvent::Hora { actor, target, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if actor == target {
                        maybe_capture_decision(
                            ks,
                            *actor,
                            Action::HORA,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                        ks.apply_live_mjai_event(ev)?;
                        tracked_scores = ks.scores;
                    } else {
                        // Collect all consecutive Ron `Hora` events (Double/Triple Ron) on the open Claim window
                        let mut ron_winners: SmallVec<[u8; 3]> = SmallVec::new();
                        ron_winners.push(*actor);
                        let mut extra_end = ev_idx;
                        while extra_end < events.len() {
                            if let MjaiEvent::Hora {
                                actor: w2,
                                target: t2,
                                ..
                            } = &events[extra_end]
                                && w2 != t2
                                && t2 == target
                            {
                                ron_winners.push(*w2);
                                extra_end += 1;
                            } else {
                                break;
                            }
                        }

                        // Capture both Ron winners (`Action::HORA`) and any eligible player who passed Ron (`Minogashi`!)
                        for s in 0..4u8 {
                            if s == *target {
                                continue;
                            }
                            if ron_winners.contains(&s) {
                                maybe_capture_decision(
                                    ks,
                                    s,
                                    Action::HORA,
                                    reviewed_seat,
                                    k_idx,
                                    k_lbl,
                                    &mut captured,
                                );
                            } else if ks.legal_actions(s).contains(Action::HORA) {
                                maybe_capture_decision(
                                    ks,
                                    s,
                                    Action::PASS,
                                    reviewed_seat,
                                    k_idx,
                                    k_lbl,
                                    &mut captured,
                                );
                            }
                        }

                        ks.apply_live_mjai_event(ev)?;
                        for extra_ev in &events[ev_idx..extra_end] {
                            ks.apply_live_mjai_event(extra_ev)?;
                        }
                        ev_idx = extra_end;
                        tracked_scores = ks.scores;
                    }
                }
            }
            MjaiEvent::Ryukyoku { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    match ks.phase {
                        DecisionPhase::SelfTurn { actor } => {
                            maybe_capture_decision(
                                ks,
                                actor,
                                Action::RYUKYOKU,
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                        DecisionPhase::Claim { .. } => {
                            capture_passed_open_claims(
                                ks,
                                None,
                                None,
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                        _ => {}
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Kita { .. } => {
                bail!("3-player Sanma Kita event requires a Janri v2 checkpoint and Sanma ruleset");
            }
            MjaiEvent::ReachAccepted { .. }
            | MjaiEvent::EndKyoku
            | MjaiEvent::EndGame
            | MjaiEvent::None => {
                if let Some(ks) = current_kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    if matches!(ev, MjaiEvent::EndKyoku | MjaiEvent::EndGame) {
                        ks.record_completed_into_history(&mut table_history);
                    }
                }
            }
        }
    }

    // Batch-evaluate all captured non-forced decisions through `InferenceEngine`!
    let n = captured.len();
    let mut pub_batch = Vec::with_capacity(n);
    let mut mask_batch = Vec::with_capacity(n);
    let rw_batch = vec![rules.rank_weights; n];
    for cap in &captured {
        pub_batch.push(PublicObs::encode(&cap.kyoku_snapshot, cap.seat));
        mask_batch.push(cap.legal_mask);
    }

    let outputs = if n > 0 {
        engine.forward_batch(&pub_batch, None, &mask_batch, &rw_batch, gating)
    } else {
        Vec::new()
    };

    let mut decisions = Vec::with_capacity(n);
    let mut top1_matches = 0usize;
    let mut top2_matches = 0usize;
    let mut sum_ev_loss = 0.0f64;
    let mut optimal_count = 0usize;
    let mut inaccuracy_count = 0usize;
    let mut mistake_count = 0usize;
    let mut blunder_count = 0usize;

    let mut kyoku_summaries: Vec<KyokuReviewSummary> = kyoku_labels
        .iter()
        .enumerate()
        .map(|(idx, lbl)| KyokuReviewSummary {
            kyoku_index: idx,
            kyoku_label: lbl.clone(),
            decisions: 0,
            top1_matches: 0,
            mean_ev_loss: 0.0,
            inaccuracies: 0,
            mistakes: 0,
            blunders: 0,
        })
        .collect();

    for (d_idx, ((cap, pub_obs), mut out)) in captured
        .into_iter()
        .zip(pub_batch.iter())
        .zip(outputs)
        .enumerate()
    {
        let ks = &cap.kyoku_snapshot;
        let legal = cap.legal_mask;
        let mut legal_acts: Vec<Action> = legal.iter().collect();

        // Fallback for SL checkpoints whose `AdvHead` (`adv.fc2`) is zero-initialized:
        // derive policy-centered Empirical-Bayes-shrunk Boltzmann advantages (`τ = 0.25`, `p_0 = 4e-4`)
        // so `ev_loss` and `BlunderSeverity` remain calibrated even before MPO/RL advantage training!
        if legal_acts.len() >= 2
            && legal_acts
                .iter()
                .all(|&a| out.advantages[a.index()].abs() < 1e-6)
        {
            let mean_lp: f32 = legal_acts
                .iter()
                .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
                .sum();
            let mut center = 0.0f32;
            for &a in &legal_acts {
                let p = out.probs[a.index()];
                let lp = out.masked_log_probs[a.index()].max(-16.0);
                let shrink = p / (p + 4e-4);
                let imp = ((lp - mean_lp) * 0.25) * shrink;
                out.advantages[a.index()] = imp;
                center += p * imp;
            }
            for &a in &legal_acts {
                out.advantages[a.index()] -= center;
            }
        }

        // Optional blind `PublicObs` posterior rollout search refinement on critical turns
        // (reusing batched root `out` via `search_with_base_output` to avoid duplicate forward passes!).
        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<Action> = None;
        if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_with_base_output(
                engine,
                out.clone(),
                ks,
                cap.seat,
                rules.rank_weights,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                // Align searched rollout scores onto the root `AdvHead` baseline so `top_ai_act` (`candidates[0]`)
                // strictly achieves the global maximum advantage across all legal actions (`is_top1 => ev_loss == 0.0`)
                // while preserving exact physical rollout utility differences `ce_a.score - ce_b.score`!
                let raw_max_adv = legal_acts
                    .iter()
                    .map(|&a| out.advantages[a.index()])
                    .fold(f32::NEG_INFINITY, f32::max);
                let best_score = s_res.candidates[0].score;
                let mut min_searched_adv = raw_max_adv;
                for ce in &s_res.candidates {
                    let aligned_adv = raw_max_adv + (ce.score - best_score);
                    out.advantages[ce.action.index()] = aligned_adv;
                    min_searched_adv = min_searched_adv.min(aligned_adv);
                }
                for &act in &legal_acts {
                    if !s_res.candidates.iter().any(|c| c.action == act) {
                        out.advantages[act.index()] =
                            out.advantages[act.index()].min(min_searched_adv - 1e-4);
                    }
                }
                legal_acts.sort_by(|&a, &b| {
                    let pos_a = s_res.candidates.iter().position(|c| c.action == a);
                    let pos_b = s_res.candidates.iter().position(|c| c.action == b);
                    match (pos_a, pos_b) {
                        (Some(ia), Some(ib)) => ia.cmp(&ib),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => out.probs[b.index()]
                            .total_cmp(&out.probs[a.index()])
                            .then_with(|| a.0.cmp(&b.0)),
                    }
                });
            }
        }
        if search_override_top.is_none() {
            // Rank legal actions by policy probability `π(a)` descending.
            legal_acts.sort_by(|&a, &b| {
                out.probs[b.index()]
                    .total_cmp(&out.probs[a.index()])
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(legal_acts[0]);
        let is_top1 = cap.player_action == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == cap.player_action);

        let max_adv = legal_acts
            .iter()
            .map(|&a| out.advantages[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = out.advantages[cap.player_action.index()];
        let ev_loss = (max_adv - player_adv).max(0.0);
        let severity = BlunderSeverity::from_ev_loss(ev_loss);

        if is_top1 {
            top1_matches += 1;
        }
        if is_top2 {
            top2_matches += 1;
        }
        sum_ev_loss += f64::from(ev_loss);
        match severity {
            BlunderSeverity::Optimal => optimal_count += 1,
            BlunderSeverity::Inaccuracy => inaccuracy_count += 1,
            BlunderSeverity::Mistake => mistake_count += 1,
            BlunderSeverity::Blunder => blunder_count += 1,
        }

        if let Some(ksum) = kyoku_summaries.get_mut(cap.kyoku_index) {
            ksum.decisions += 1;
            if is_top1 {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(ev_loss);
            match severity {
                BlunderSeverity::Optimal => {}
                BlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                BlunderSeverity::Mistake => ksum.mistakes += 1,
                BlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }

        let tile_combined_risk = |t_idx: usize| -> f32 {
            let mut p_safe = 1.0f32;
            for opp in 0..3usize {
                let is_genbutsu = pub_obs.spatial[(76 + opp) * NUM_TILE_TOKENS + t_idx] > 0.5;
                if !is_genbutsu {
                    p_safe *= 1.0 - out.opp_wait_probs[opp][t_idx].clamp(0.0, 1.0);
                }
            }
            (1.0 - p_safe).clamp(0.0, 1.0)
        };

        let candidates: Vec<CandidateActionReview> = legal_acts
            .iter()
            .map(|&act| {
                let deal_in_risk = if !ks.phase.is_kan_select() {
                    if let Some((tile, _)) = act.as_discard() {
                        tile_combined_risk(tile.index())
                    } else if act == Action::REACH {
                        let mut min_r = f32::INFINITY;
                        for t_idx in 0..NUM_TILE_TOKENS {
                            if pub_obs.spatial[95 * NUM_TILE_TOKENS + t_idx] > 0.5 {
                                min_r = min_r.min(tile_combined_risk(t_idx));
                            }
                        }
                        if min_r.is_finite() { min_r } else { 0.0 }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let adv = out.advantages[act.index()];
                CandidateActionReview {
                    action_id: u16::from(act.0),
                    label: format_action_label(ks, cap.seat, act),
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk,
                }
            })
            .collect();

        let p_state = &ks.players[cap.seat as usize];
        let hand_str = format_hand_and_melds(&p_state.hand, &p_state.melds, p_state.kita_count);
        let doras: Vec<String> = ks
            .dora_indicators
            .iter()
            .map(|&t| {
                let is_aka = t
                    .aka_slot()
                    .is_some_and(|slot| (ks.dora_indicator_aka_mask & (1u8 << slot)) != 0);
                t.to_mjai_str(is_aka).to_string()
            })
            .collect();

        let top_ai_adv = out.advantages[top_ai_act.index()];
        decisions.push(DecisionReview {
            decision_index: d_idx,
            kyoku_index: cap.kyoku_index,
            kyoku_label: cap.kyoku_label,
            turn: cap.turn,
            seat: cap.seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            at_kan_select: ks.phase.is_kan_select(),
            at_reach_discard: ks.phase.is_reach_discard(),
            hand_str,
            dora_indicators: doras,
            scores: ks.scores,
            v_dp: [out.v_dp[0], out.v_dp[1], out.v_dp[2], out.v_dp[3]],
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_id: u16::from(cap.player_action.0),
            player_action_label: format_action_label(ks, cap.seat, cap.player_action),
            player_prob: out.probs[cap.player_action.index()],
            player_q_value: out.expected_utility + player_adv,
            top_ai_action_id: u16::from(top_ai_act.0),
            top_ai_action_label: format_action_label(ks, cap.seat, top_ai_act),
            top_ai_prob: out.probs[top_ai_act.index()],
            top_ai_q_value: out.expected_utility + top_ai_adv,
            is_top1_match: is_top1,
            is_top2_match: is_top2,
            ev_loss,
            severity,
            candidates,
            opp_wait_probs: out.opp_wait_probs.map(|row| row.to_vec()),
            search_worlds_evaluated,
        });
    }

    for ksum in &mut kyoku_summaries {
        if ksum.decisions > 0 {
            ksum.mean_ev_loss /= ksum.decisions as f64;
        }
    }

    let total_decisions = decisions.len();
    let (top1_rate, top2_rate, mean_ev_loss, rating_score) = if total_decisions > 0 {
        let r1 = top1_matches as f64 / total_decisions as f64;
        let r2 = top2_matches as f64 / total_decisions as f64;
        let mean_loss = sum_ev_loss / total_decisions as f64;
        let rating = (100.0 * (-4.5 * mean_loss).exp()).clamp(0.0, 100.0);
        (r1, r2, mean_loss, rating)
    } else {
        (1.0, 1.0, 0.0, 100.0)
    };

    Ok(ReviewReport {
        source_format,
        ruleset_name: ruleset_name.to_string(),
        rank_weights: rules.rank_weights.0,
        reviewed_seat,
        player_names,
        total_kyokus: kyoku_summaries.len(),
        summary: ReviewSummary {
            total_decisions,
            top1_matches,
            top2_matches,
            top1_match_rate: top1_rate,
            top2_match_rate: top2_rate,
            mean_ev_loss,
            optimal_count,
            inaccuracy_count,
            mistake_count,
            blunder_count,
            rating_score,
        },
        kyokus: kyoku_summaries,
        decisions,
    })
}

fn format_v2_action_label(ks: &KyokuState, seat: u8, act: V2Action) -> String {
    match act.decode() {
        Some(V2DecodedAction::Pass) => "Pass".to_string(),
        Some(V2DecodedAction::Kyuushu) => "KyushuKyuhai".to_string(),
        Some(V2DecodedAction::Kita) => "Kita(N)".to_string(),
        Some(V2DecodedAction::Noop) | None => "Noop".to_string(),
        Some(V2DecodedAction::Tile { tile, family }) => match family {
            V2TileFamily::Tedashi => format!("Cut {}", tile.to_mjai_str(false)),
            V2TileFamily::TedashiRed => format!("Cut {}", tile.to_mjai_str(true)),
            V2TileFamily::Tsumogiri => format!("Cut {} (tsumogiri)", tile.to_mjai_str(false)),
            V2TileFamily::TsumogiriRed => format!("Cut {} (tsumogiri)", tile.to_mjai_str(true)),
            V2TileFamily::RiichiTedashi => format!("Riichi + Cut {}", tile.to_mjai_str(false)),
            V2TileFamily::RiichiTedashiRed => format!("Riichi + Cut {}", tile.to_mjai_str(true)),
            V2TileFamily::RiichiTsumogiri => {
                format!("Riichi + Cut {} (tsumogiri)", tile.to_mjai_str(false))
            }
            V2TileFamily::RiichiTsumogiriRed => {
                format!("Riichi + Cut {} (tsumogiri)", tile.to_mjai_str(true))
            }
            V2TileFamily::Kan => format!("Kan({})", tile.to_mjai_str(false)),
            V2TileFamily::Tsumo => format!("Tsumo({})", tile.to_mjai_str(false)),
            V2TileFamily::Ron => format!("Ron({})", tile.to_mjai_str(false)),
            V2TileFamily::Pon => format!("Pon({})", tile.to_mjai_str(false)),
            V2TileFamily::PonRed => format!("PonRed({})", tile.to_mjai_str(false)),
            V2TileFamily::OpenKan => format!("Daiminkan({})", tile.to_mjai_str(false)),
            V2TileFamily::ChiLow
            | V2TileFamily::ChiMid
            | V2TileFamily::ChiHigh
            | V2TileFamily::ChiLowRed
            | V2TileFamily::ChiMidRed
            | V2TileFamily::ChiHighRed => {
                if let MjaiEvent::Chi { pai, consumed, .. } =
                    v2_action_to_mjai_response(ks, seat, act, true)
                {
                    format!("Chi({pai} w/ {}{})", consumed[0], consumed[1])
                } else {
                    format!("{family:?}({})", tile.to_mjai_str(false))
                }
            }
        },
    }
}

fn match_v2_self_turn_action_in_log(
    tail: &[MjaiEvent],
    actor: u8,
    legal: V2LegalMask,
) -> Option<V2Action> {
    let mut non_none = tail.iter().filter(|ev| !matches!(ev, MjaiEvent::None));
    let first = non_none.next()?;
    match first {
        MjaiEvent::Reach { actor: a } if *a == actor => {
            if let Some(MjaiEvent::Dahai {
                actor: a2,
                pai,
                tsumogiri,
            }) = non_none.next()
                && *a2 == actor
            {
                let (t, is_aka) = parse_known_tile(pai).ok()?;
                let primary_fam = match (*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::RiichiTedashi,
                    (false, true) => V2TileFamily::RiichiTedashiRed,
                    (true, false) => V2TileFamily::RiichiTsumogiri,
                    (true, true) => V2TileFamily::RiichiTsumogiriRed,
                };
                let primary = V2Action::from_tile_family(t, primary_fam);
                if legal.contains(primary) {
                    return Some(primary);
                }
                let alt_fam = match (!*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::RiichiTedashi,
                    (false, true) => V2TileFamily::RiichiTedashiRed,
                    (true, false) => V2TileFamily::RiichiTsumogiri,
                    (true, true) => V2TileFamily::RiichiTsumogiriRed,
                };
                let alt = V2Action::from_tile_family(t, alt_fam);
                return Some(if legal.contains(alt) { alt } else { primary });
            }
            None
        }
        MjaiEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_tile(pai).ok()?;
            let primary_fam = match (*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let primary = V2Action::from_tile_family(t, primary_fam);
            if legal.contains(primary) {
                return Some(primary);
            }
            // Post-meld `Chi/Pon` discards logged with `tsumogiri: true` map legally to `Tedashi*` (`last_drawn == None`).
            let alt_fam = match (!*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let alt = V2Action::from_tile_family(t, alt_fam);
            Some(if legal.contains(alt) { alt } else { primary })
        }
        MjaiEvent::Ankan {
            actor: a, consumed, ..
        } if *a == actor => {
            let (t, _) = parse_known_tile(&consumed[0]).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        MjaiEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_tile(pai).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        MjaiEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = pai
                .as_deref()
                .and_then(|s| parse_known_tile(s).ok())
                .map(|(x, _)| x)?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Tsumo))
        }
        MjaiEvent::Kita { actor: a, .. } if *a == actor => Some(V2Action::KITA),
        MjaiEvent::Ryukyoku { .. } => Some(V2Action::KYUUSHU),
        _ => None,
    }
}

/// Match `seat`'s observed claim decision in an MJAI event log tail, returning `None` when
/// `seat`'s true click was right-censored by another player's higher-priority claim (`Ron > Pon/OpenKan > Chi`),
/// upstream `Atamahane` head-bump `Ron`, or post-discard abortive draw (`Sanchahou` / `Suukantsu` / etc.).
fn match_v2_claim_action_in_log(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    discarder: u8,
    seat: u8,
    ct: Tile34,
) -> Option<V2Action> {
    let mask = ks.legal_v2_actions(seat);
    if mask.is_forced() {
        return Some(mask.first_action().unwrap_or(V2Action::NOOP));
    }
    let p_u8 = ks.rules.active_players() as u8;
    let mut choices = [V2Action::PASS; 4];
    let mut post_discard_abort = false;

    let mut cur = 0usize;
    while cur < tail.len()
        && matches!(
            tail[cur],
            MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. } | MjaiEvent::None
        )
    {
        cur += 1;
    }

    if let Some(first_ev) = tail.get(cur) {
        match first_ev {
            MjaiEvent::Hora { target, .. } if *target == discarder => {
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        MjaiEvent::Hora { actor, target, .. }
                            if *target == discarder && *actor != *target =>
                        {
                            choices[(*actor as usize) & 3] =
                                V2Action::from_tile_family(ct, V2TileFamily::Ron);
                            scan += 1;
                        }
                        MjaiEvent::ReachAccepted { .. }
                        | MjaiEvent::Dora { .. }
                        | MjaiEvent::None => {
                            scan += 1;
                        }
                        _ => break,
                    }
                }
            }
            MjaiEvent::Ryukyoku { reason, .. } => {
                let ron_act = V2Action::from_tile_family(ct, V2TileFamily::Ron);
                let ron_capable: Vec<u8> = (0..p_u8)
                    .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_act))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        choices[s as usize] = ron_act;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            MjaiEvent::Pon {
                actor, consumed, ..
            } => {
                let own_red = consumed
                    .iter()
                    .any(|s| parse_known_tile(s).is_ok_and(|(_, aka)| aka));
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(
                    ct,
                    if own_red {
                        V2TileFamily::PonRed
                    } else {
                        V2TileFamily::Pon
                    },
                );
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                choices[(*actor as usize) & 3] =
                    V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            }
            MjaiEvent::Chi {
                actor, consumed, ..
            } => {
                let (p1, a1) = parse_known_tile(&consumed[0]).unwrap_or((ct, false));
                let (p2, a2) = parse_known_tile(&consumed[1]).unwrap_or((ct, false));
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
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(ct, fam);
            }
            _ => {}
        }
    }

    let mut seat_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_all = [V2Action::NOOP; 4];
    let mut chosen_prios = [0u8; 4];
    for s in 0..p_u8 {
        if s == discarder {
            continue;
        }
        let m = if s == seat {
            mask
        } else {
            ks.legal_v2_actions(s)
        };
        seat_masks[s as usize] = Some(m);
        let picked = choices[s as usize];
        // Note: in partial/hidden-hand replay logs where an opponent's hand has `unknown_tiles > 0`,
        // `m` for `s != seat` might not contain `picked`; trust the log's actual winning event `picked`
        // for `chosen_prios` when `picked != PASS`!
        let c_act = if m.is_forced() && picked == V2Action::PASS {
            m.first_action().unwrap_or(V2Action::NOOP)
        } else if picked != V2Action::PASS || m.contains(V2Action::PASS) {
            picked
        } else {
            m.first_action().unwrap_or(V2Action::NOOP)
        };
        chosen_all[s as usize] = c_act;
        chosen_prios[s as usize] = janri_core::v2_action_claim_priority(c_act);
    }

    let overridden = janri_core::compute_v2_claim_overridden_seats(
        ks,
        &seat_masks,
        &chosen_prios,
        post_discard_abort,
    );
    if overridden[seat as usize] {
        return None;
    }

    let my_picked = chosen_all[seat as usize];
    if mask.contains(my_picked) {
        Some(my_picked)
    } else if mask.contains(V2Action::PASS) {
        Some(V2Action::PASS)
    } else {
        Some(mask.first_action().unwrap_or(V2Action::NOOP))
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_game_review_v2(
    source_format: DetectedLogFormat,
    events: &[MjaiEvent],
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    engine: &InferenceEngine,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
    omniscient_oracle: bool,
) -> Result<ReviewReport> {
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let review_seats: [bool; 4] = std::array::from_fn(|s| {
        s < p_cnt
            && match reviewed_seat {
                Some(rs) => rs as usize == s,
                None => true,
            }
    });
    let track_rings: [bool; 4] = review_seats;
    let mut rings: [V2RingHistory; 4] = std::array::from_fn(|_| engine.v2_new_ring());

    let mut player_names: Vec<String> = (0..p_cnt).map(|s| format!("Player{s}")).collect();
    let mut tracked_scores = [rules.start_score; 4];
    if rules.is_sanma() {
        tracked_scores[3] = 0;
    }
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_labels: Vec<String> = Vec::new();
    let mut kyoku_summaries: Vec<KyokuReviewSummary> = Vec::new();
    let mut decisions: Vec<DecisionReview> = Vec::new();

    let mut top1_matches = 0usize;
    let mut top2_matches = 0usize;
    let mut sum_ev_loss = 0.0f64;
    let mut optimal_count = 0usize;
    let mut inaccuracy_count = 0usize;
    let mut mistake_count = 0usize;
    let mut blunder_count = 0usize;

    #[allow(clippy::too_many_arguments)]
    let mut eval_v2_seat_frame = |ks: &KyokuState,
                                  seat: u8,
                                  legal: V2LegalMask,
                                  awaiting_dmk: bool,
                                  player_action_opt: Option<V2Action>,
                                  kyoku_index: usize,
                                  kyoku_label: &str,
                                  rings: &mut [V2RingHistory; 4]| {
        if !track_rings[seat as usize] || ks.players[seat as usize].unknown_tiles > 0 {
            return;
        }
        let all_known = ks.players[..p_cnt].iter().all(|p| p.unknown_tiles == 0);
        // Strictly disable omniscient `Q_oracle` by default (and unconditionally when `--search` is enabled)
        // so `janri review` stays 100% blind to opponents' hidden hands and consistent with `top_ai_act`
        // unless the user explicitly passes `--omniscient-oracle`.
        let ora_opt = (omniscient_oracle
            && search_cfg.is_none()
            && all_known
            && engine.config().has_oracle_critic)
            .then(|| V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, seat)));

        let is_reviewable = review_seats[seat as usize]
            && !awaiting_dmk
            && legal.count() >= 2
            && player_action_opt.is_some_and(|pa| legal.contains(pa));

        let cond = janri_core::V2RewardCond::from_rules(&rules);
        let p_u8 = rules.active_players() as u8;
        if !is_reviewable {
            let obs = V2EntityObs::encode(
                ks,
                seat,
                cond,
                V2_DEFAULT_EVAL_ALPHA,
                awaiting_dmk,
            );
            let _ = engine.v2_forward_with_ring(
                &mut rings[seat as usize],
                &obs,
                ora_opt.as_ref(),
                legal,
                cond,
                true,
            );
            return;
        }

        let player_act = player_action_opt.unwrap();

        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<V2Action> = None;
        let mut search_cands = Vec::new();

        let out = if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_v2_with_gating(
                engine,
                &mut rings[seat as usize],
                ks,
                seat,
                legal,
                false,
                cond,
                V2_DEFAULT_EVAL_ALPHA,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                search_cands = s_res.candidates;
            }
            *s_res.base_output
        } else {
            let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
            engine.v2_forward_with_ring(
                &mut rings[seat as usize],
                &obs,
                ora_opt.as_ref(),
                legal,
                cond,
                true,
            )
        };

        let mut legal_acts: Vec<V2Action> = legal.iter().collect();
        let mut advs = vec![0.0f32; NUM_V2_ACTIONS];
        if let Some(ref oq) = out.oracle_q {
            // Center uniform-mean Dueling Q_u(a) around policy expectation sum_{a'} pi(a'|s) Q_u(a')
            let mut q_u = vec![0.0f32; NUM_V2_ACTIONS];
            let mut v_pi = 0.0f32;
            for &a in &legal_acts {
                let u = cond.utility_of_v5(&oq.q_actions[a.index()][0], p_u8);
                q_u[a.index()] = u;
                v_pi += out.probs[a.index()] * u;
            }
            for &a in &legal_acts {
                advs[a.index()] = q_u[a.index()] - v_pi;
            }
        } else {
            // Exact unshrunk QRE policy-implied utility advantage (no 0.02 floor or p/(p+4e-4) distortion)
            let mean_lp: f32 = legal_acts
                .iter()
                .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
                .sum();
            let s14 = 14.0_f32.sqrt();
            let mikiri_scale = if p_u8 == 3 {
                12.0 * s14 / 19.0
            } else {
                9.0 * s14 / 16.0
            };
            let temp_scale = cond.rms_total(p_u8) * V2_DEFAULT_EVAL_ALPHA / mikiri_scale;
            let mut center = 0.0f32;
            for &a in &legal_acts {
                let p = out.probs[a.index()];
                let lp = out.masked_log_probs[a.index()].max(-16.0);
                let imp = (lp - mean_lp) * temp_scale;
                advs[a.index()] = imp;
                center += p * imp;
            }
            for &a in &legal_acts {
                advs[a.index()] -= center;
            }
        }

        if !search_cands.is_empty() {
            let raw_max_adv = legal_acts
                .iter()
                .map(|&a| advs[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let best_score = search_cands[0].score;
            let mut min_searched_adv = raw_max_adv;
            for ce in &search_cands {
                let aligned = raw_max_adv + (ce.score - best_score);
                advs[ce.action.index()] = aligned;
                min_searched_adv = min_searched_adv.min(aligned);
            }
            for &act in &legal_acts {
                if !search_cands.iter().any(|c| c.action == act) {
                    advs[act.index()] = advs[act.index()].min(min_searched_adv - 1e-4);
                }
            }
            legal_acts.sort_by(|&a, &b| {
                let pos_a = search_cands.iter().position(|c| c.action == a);
                let pos_b = search_cands.iter().position(|c| c.action == b);
                match (pos_a, pos_b) {
                    (Some(ia), Some(ib)) => ia.cmp(&ib),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => out.probs[b.index()]
                        .total_cmp(&out.probs[a.index()])
                        .then_with(|| a.0.cmp(&b.0)),
                }
            });
        }
        let gated_top = select_v2_greedy_with_gating(ks, seat, legal, &out, gating);
        if search_cands.is_empty() {
            legal_acts.sort_by(|&a, &b| {
                let a_top = a == gated_top;
                let b_top = b == gated_top;
                b_top
                    .cmp(&a_top)
                    .then_with(|| out.probs[b.index()].total_cmp(&out.probs[a.index()]))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(gated_top);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = advs[player_act.index()];
        let ev_loss = (max_adv - player_adv).max(0.0);
        let severity = BlunderSeverity::from_ev_loss(ev_loss);

        if is_top1 {
            top1_matches += 1;
        }
        if is_top2 {
            top2_matches += 1;
        }
        sum_ev_loss += f64::from(ev_loss);
        match severity {
            BlunderSeverity::Optimal => optimal_count += 1,
            BlunderSeverity::Inaccuracy => inaccuracy_count += 1,
            BlunderSeverity::Mistake => mistake_count += 1,
            BlunderSeverity::Blunder => blunder_count += 1,
        }

        let tile_combined_risk = |t_idx: usize| -> f32 {
            let mut p_safe = 1.0f32;
            for opp_d in &out.opp_danger_probs[..p_cnt - 1] {
                p_safe *= 1.0 - opp_d[t_idx].clamp(0.0, 1.0);
            }
            (1.0 - p_safe).clamp(0.0, 1.0)
        };

        let candidates: Vec<CandidateActionReview> = legal_acts
            .iter()
            .map(|&act| {
                let deal_in_risk = match act.decode() {
                    Some(V2DecodedAction::Tile {
                        tile,
                        family:
                            V2TileFamily::Tedashi
                            | V2TileFamily::TedashiRed
                            | V2TileFamily::Tsumogiri
                            | V2TileFamily::TsumogiriRed
                            | V2TileFamily::RiichiTedashi
                            | V2TileFamily::RiichiTedashiRed
                            | V2TileFamily::RiichiTsumogiri
                            | V2TileFamily::RiichiTsumogiriRed,
                    }) => tile_combined_risk(tile.index()),
                    _ => 0.0,
                };
                let adv = advs[act.index()];
                CandidateActionReview {
                    action_id: act.0,
                    label: format_v2_action_label(ks, seat, act),
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk,
                }
            })
            .collect();

        let p_state = &ks.players[seat as usize];
        let hand_str = format_hand_and_melds(&p_state.hand, &p_state.melds, p_state.kita_count);
        let doras: Vec<String> = ks
            .dora_indicators
            .iter()
            .map(|&t| {
                let is_aka = t
                    .aka_slot()
                    .is_some_and(|slot| (ks.dora_indicator_aka_mask & (1u8 << slot)) != 0);
                t.to_mjai_str(is_aka).to_string()
            })
            .collect();
        let turn = (p_state.discards.len() as u8).saturating_add(1);
        let top_ai_adv = advs[top_ai_act.index()];
        let d_idx = decisions.len();
        decisions.push(DecisionReview {
            decision_index: d_idx,
            kyoku_index,
            kyoku_label: kyoku_label.to_string(),
            turn,
            seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            at_kan_select: false,
            at_reach_discard: false,
            hand_str,
            dora_indicators: doras,
            scores: ks.scores,
            v_dp: [out.v_dp[0], out.v_dp[1], out.v_dp[2], out.v_dp[3]],
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_id: player_act.0,
            player_action_label: format_v2_action_label(ks, seat, player_act),
            player_prob: out.probs[player_act.index()],
            player_q_value: out.expected_utility + player_adv,
            top_ai_action_id: top_ai_act.0,
            top_ai_action_label: format_v2_action_label(ks, seat, top_ai_act),
            top_ai_prob: out.probs[top_ai_act.index()],
            top_ai_q_value: out.expected_utility + top_ai_adv,
            is_top1_match: is_top1,
            is_top2_match: is_top2,
            ev_loss,
            severity,
            candidates,
            opp_wait_probs: out.opp_wait_probs.map(|row| row.to_vec()),
            search_worlds_evaluated,
        });
    };

    for (idx, ev) in events.iter().enumerate() {
        match ev {
            MjaiEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                table_history = [janri_core::SeatGameHistory::default(); 4];
                for r in &mut rings {
                    r.reset();
                }
            }
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = current_kyoku.as_mut() {
                    prev.record_completed_into_history(&mut table_history);
                }
                for (s, r) in rings.iter_mut().enumerate() {
                    if track_rings[s] {
                        r.reset();
                    }
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    tracked_scores,
                    tehais,
                )?;
                ks.table_history = table_history;
                tracked_scores = ks.scores;
                let label = format_kyoku_label(ks.round_wind, ks.kyoku_idx, ks.honba);
                let k_idx = kyoku_labels.len();
                kyoku_labels.push(label.clone());
                kyoku_summaries.push(KyokuReviewSummary {
                    kyoku_index: k_idx,
                    kyoku_label: label,
                    decisions: 0,
                    top1_matches: 0,
                    mean_ev_loss: 0.0,
                    inaccuracies: 0,
                    mistakes: 0,
                    blunders: 0,
                });
                current_kyoku = Some(ks);
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    if pai != "?" && track_rings[*actor as usize] {
                        let k_idx = kyoku_labels.len() - 1;
                        let k_lbl = &kyoku_labels[k_idx];
                        let legal = ks.legal_v2_actions(*actor);
                        let p_act =
                            match_v2_self_turn_action_in_log(&events[idx + 1..], *actor, legal);
                        eval_v2_seat_frame(
                            ks, *actor, legal, false, p_act, k_idx, k_lbl, &mut rings,
                        );
                    }
                }
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (tile, is_aka) = parse_known_tile(pai)?;
                    let is_reach_discard = matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                        || (ks.players[*actor as usize].reach_declared
                            && !ks.players[*actor as usize].is_riichi);
                    // Open transient Claim window BEFORE auto-resolve so all active non-discarders emit exact V2 claim/NOOP frames!
                    ks.resolve_pending_claims_as_all_pass();
                    ks.kuikae_forbidden = 0;
                    ks.execute_discard_without_auto_resolve(
                        *actor,
                        tile,
                        is_aka,
                        is_reach_discard,
                        Some(*tsumogiri),
                    );
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act = match_v2_claim_action_in_log(
                                ks,
                                &events[idx + 1..],
                                *actor,
                                s,
                                tile,
                            );
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Chi { actor, .. } | MjaiEvent::Pon { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            if s == *actor {
                                let mask = ks.legal_v2_actions(s);
                                let p_act =
                                    match_v2_self_turn_action_in_log(&events[idx + 1..], s, mask);
                                eval_v2_seat_frame(
                                    ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings,
                                );
                            } else {
                                eval_v2_seat_frame(
                                    ks,
                                    s,
                                    V2LegalMask::NOOP_ONLY,
                                    false,
                                    None,
                                    k_idx,
                                    k_lbl,
                                    &mut rings,
                                );
                            }
                        }
                    }
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    for s in 0..p_u8 {
                        if s != *actor && track_rings[s as usize] {
                            eval_v2_seat_frame(
                                ks,
                                s,
                                V2LegalMask::NOOP_ONLY,
                                true,
                                None,
                                k_idx,
                                k_lbl,
                                &mut rings,
                            );
                        }
                    }
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    let (kt, a0) = parse_known_tile(&consumed[0])?;
                    let (_, a1) = parse_known_tile(&consumed[1])?;
                    let (_, a2) = parse_known_tile(&consumed[2])?;
                    let (_, a3) = parse_known_tile(&consumed[3])?;
                    let has_aka = a0 || a1 || a2 || a3;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((true, has_aka)));
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act =
                                match_v2_claim_action_in_log(ks, &events[idx + 1..], *actor, s, kt);
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    let (kt, k_aka) = parse_known_tile(pai)?;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((false, k_aka)));
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act =
                                match_v2_claim_action_in_log(ks, &events[idx + 1..], *actor, s, kt);
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Kita { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    ks.execute_kita_without_auto_resolve(*actor);
                    tracked_scores = ks.scores;
                    let north = Tile34(30);
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act = match_v2_claim_action_in_log(
                                ks,
                                &events[idx + 1..],
                                *actor,
                                s,
                                north,
                            );
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Reach { .. }
            | MjaiEvent::ReachAccepted { .. }
            | MjaiEvent::Dora { .. }
            | MjaiEvent::Hora { .. }
            | MjaiEvent::Ryukyoku { .. }
            | MjaiEvent::EndKyoku
            | MjaiEvent::EndGame
            | MjaiEvent::None => {
                if let Some(ks) = current_kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    if matches!(ev, MjaiEvent::EndKyoku | MjaiEvent::EndGame) {
                        ks.record_completed_into_history(&mut table_history);
                    }
                }
            }
        }
    }

    for d in &decisions {
        if let Some(ksum) = kyoku_summaries.get_mut(d.kyoku_index) {
            ksum.decisions += 1;
            if d.is_top1_match {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(d.ev_loss);
            match d.severity {
                BlunderSeverity::Optimal => {}
                BlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                BlunderSeverity::Mistake => ksum.mistakes += 1,
                BlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }
    }
    for ksum in &mut kyoku_summaries {
        if ksum.decisions > 0 {
            ksum.mean_ev_loss /= ksum.decisions as f64;
        }
    }
    let total_decisions = decisions.len();
    let (top1_rate, top2_rate, mean_ev_loss, rating_score) = if total_decisions > 0 {
        let r1 = top1_matches as f64 / total_decisions as f64;
        let r2 = top2_matches as f64 / total_decisions as f64;
        let mean_loss = sum_ev_loss / total_decisions as f64;
        let rating = (100.0 * (-4.5 * mean_loss).exp()).clamp(0.0, 100.0);
        (r1, r2, mean_loss, rating)
    } else {
        (1.0, 1.0, 0.0, 100.0)
    };

    Ok(ReviewReport {
        source_format,
        ruleset_name: ruleset_name.to_string(),
        rank_weights: rules.rank_weights.0,
        reviewed_seat,
        player_names,
        total_kyokus: kyoku_summaries.len(),
        summary: ReviewSummary {
            total_decisions,
            top1_matches,
            top2_matches,
            top1_match_rate: top1_rate,
            top2_match_rate: top2_rate,
            mean_ev_loss,
            optimal_count,
            inaccuracy_count,
            mistake_count,
            blunder_count,
            rating_score,
        },
        kyokus: kyoku_summaries,
        decisions,
    })
}

// ============================================================================
// 4. Report Renderers (`text`, `json`, `html`)
// ============================================================================

pub fn render_review_report(report: &ReviewReport, format: ReviewFormat) -> Result<String> {
    match format {
        ReviewFormat::Text => Ok(render_review_text(report)),
        ReviewFormat::Json => Ok(serde_json::to_string_pretty(report)?),
        ReviewFormat::Html => Ok(render_review_html(report)),
    }
}

pub fn render_review_text(report: &ReviewReport) -> String {
    let mut out = String::with_capacity(4096);
    let seat_desc = match report.reviewed_seat {
        Some(s) => {
            let name = report
                .player_names
                .get(s as usize)
                .map(String::as_str)
                .unwrap_or("Hero");
            format!("Seat {s} ({name})")
        }
        None => format!("All Known Seats ({})", report.player_names.join(", ")),
    };

    let _ = writeln!(
        out,
        "========================================================================"
    );
    let _ = writeln!(out, "  Janri Game Review Report");
    let _ = writeln!(
        out,
        "========================================================================"
    );
    let _ = writeln!(out, "  Source Format   : {}", report.source_format.as_str());
    let _ = writeln!(
        out,
        "  Ruleset         : {} (w = {:?})",
        report.ruleset_name, report.rank_weights
    );
    let _ = writeln!(out, "  Reviewed Target : {seat_desc}");
    let _ = writeln!(out, "  Kyokus Replayed : {}", report.total_kyokus);
    let _ = writeln!(
        out,
        "  Decisions       : {}",
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "------------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "  Rating Score    : {:6.2} / 100.0",
        report.summary.rating_score
    );
    let _ = writeln!(
        out,
        "  Top-1 Match     : {:6.2}% ({}/{})",
        report.summary.top1_match_rate * 100.0,
        report.summary.top1_matches,
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "  Top-2 Match     : {:6.2}% ({}/{})",
        report.summary.top2_match_rate * 100.0,
        report.summary.top2_matches,
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "  Mean EV Loss    : {:8.4} pt-equiv",
        report.summary.mean_ev_loss
    );
    let _ = writeln!(
        out,
        "  Severity Counts : Optimal={} | Inaccuracy={} | Mistake={} | Blunder={}",
        report.summary.optimal_count,
        report.summary.inaccuracy_count,
        report.summary.mistake_count,
        report.summary.blunder_count
    );
    let _ = writeln!(
        out,
        "------------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "  {:<20} {:>9} {:>10} {:>12} {:>10}",
        "Kyoku", "Decisions", "Top-1 %", "Mean ΔEV", "Blunders"
    );
    for k in &report.kyokus {
        let rate = if k.decisions > 0 {
            (k.top1_matches as f64 / k.decisions as f64) * 100.0
        } else {
            100.0
        };
        let _ = writeln!(
            out,
            "  {:<20} {:>9} {:>9.1}% {:>12.4} {:>10}",
            k.kyoku_label, k.decisions, rate, k.mean_ev_loss, k.blunders
        );
    }

    let mut ranked_mistakes: Vec<&DecisionReview> = report.decisions.iter().collect();
    ranked_mistakes.sort_by(|a, b| b.ev_loss.total_cmp(&a.ev_loss));
    let top_n: Vec<&DecisionReview> = ranked_mistakes
        .into_iter()
        .filter(|d| !d.is_top1_match || d.ev_loss > 0.0)
        .take(10)
        .collect();

    if !top_n.is_empty() {
        let _ = writeln!(
            out,
            "------------------------------------------------------------------------"
        );
        let _ = writeln!(out, "  Top Key Divergences / Worst EV Losses:");
        for (rank_i, d) in top_n.iter().enumerate() {
            let max_wait = d
                .opp_wait_probs
                .iter()
                .flat_map(|row| row.iter().copied())
                .fold(0.0f32, f32::max);
            let _ = writeln!(
                out,
                "  #{:<2} [{}] {} T{} Seat {} | Hand: {} | Dora: {}",
                rank_i + 1,
                d.severity.as_str(),
                d.kyoku_label,
                d.turn,
                d.seat,
                d.hand_str,
                d.dora_indicators.join(",")
            );
            let _ = writeln!(
                out,
                "      Played : {:<22} (π={:5.1}%, Q={:+.4}) | ΔEV = {:.4}",
                d.player_action_label,
                d.player_prob * 100.0,
                d.player_q_value,
                d.ev_loss
            );
            let _ = writeln!(
                out,
                "      AI Top : {:<22} (π={:5.1}%, Q={:+.4}) | Peak Opp Wait = {:4.1}%",
                d.top_ai_action_label,
                d.top_ai_prob * 100.0,
                d.top_ai_q_value,
                max_wait * 100.0
            );
        }
    }
    let _ = writeln!(
        out,
        "========================================================================"
    );
    out
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render a self-contained dark-theme single-file interactive HTML review report.
pub fn render_review_html(report: &ReviewReport) -> String {
    const TILE_NAMES: [&str; 34] = [
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p",
        "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N",
        "P", "F", "C",
    ];
    const OPP_LABELS: [&str; 3] = ["Shimocha (+1)", "Toimen (+2)", "Kamicha (+3)"];

    let mut html = String::with_capacity(32 * 1024 + report.decisions.len() * 2048);
    let seat_title = match report.reviewed_seat {
        Some(s) => {
            let name = report
                .player_names
                .get(s as usize)
                .map(String::as_str)
                .unwrap_or("Hero");
            format!("Seat {s} ({})", escape_html(name))
        }
        None => "All Known Seats".to_string(),
    };

    html.push_str(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Janri Mahjong Review Report</title>
<style>
:root {
  --bg: #0d1117;
  --panel: #161b22;
  --panel-alt: #1c222b;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --opt: #2ea043;
  --inac: #d29922;
  --mist: #db6d28;
  --blun: #f85149;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
  line-height: 1.45;
}
.container { max-width: 1240px; margin: 0 auto; }
header {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 20px 24px;
  margin-bottom: 18px;
}
h1 { margin: 0 0 6px 0; font-size: 22px; color: var(--accent); }
.subtitle { color: var(--muted); font-size: 13px; }
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin-top: 16px;
}
.metric-card {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.metric-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
.metric-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
.nav-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px;
}
.nav-btn {
  background: var(--panel-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  cursor: pointer;
}
.nav-btn.active { border-color: var(--accent); background: #1f324d; color: #fff; }
.decision-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
  margin-bottom: 14px;
}
.dec-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 12px;
}
.badge {
  display: inline-block;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
}
.badge-Optimal { background: rgba(46,160,67,0.22); color: #56d364; border: 1px solid var(--opt); }
.badge-Inaccuracy { background: rgba(210,153,34,0.22); color: #e3b341; border: 1px solid var(--inac); }
.badge-Mistake { background: rgba(219,109,40,0.22); color: #ffa657; border: 1px solid var(--mist); }
.badge-Blunder { background: rgba(248,81,73,0.25); color: #ff7b72; border: 1px solid var(--blun); }
.hand-box {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 12px;
  font-size: 13px;
  margin-bottom: 12px;
}
.cand-row {
  display: grid;
  grid-template-columns: 185px 1fr 195px;
  align-items: center;
  gap: 10px;
  margin: 5px 0;
  font-size: 12px;
}
.bar-track {
  height: 16px;
  background: #0b0e14;
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
}
.bar-fill { height: 100%; background: var(--accent); }
.bar-fill.played { background: #a371f7; }
.bar-fill.top-ai { background: #3fb950; }
.heatmap-wrap { margin-top: 12px; overflow-x: auto; }
.heatmap-table {
  border-collapse: collapse;
  width: 100%;
  font-size: 10px;
  text-align: center;
}
.heatmap-table th, .heatmap-table td {
  border: 1px solid #262c36;
  padding: 3px 2px;
  min-width: 24px;
}
.heatmap-table th { background: var(--panel-alt); color: var(--muted); }
</style>
</head>
<body>
<div class="container">
"#,
    );

    let _ = write!(
        html,
        r#"<header>
  <h1>Janri Quantitative Game Review</h1>
  <div class="subtitle">Format: <b>{}</b> &bull; Ruleset: <b>{}</b> &bull; Target: <b>{}</b> &bull; Kyokus: <b>{}</b></div>
  <div class="metrics-grid">
    <div class="metric-card"><div class="metric-label">Rating Score</div><div class="metric-val">{:.1} / 100</div></div>
    <div class="metric-card"><div class="metric-label">Top-1 Match Rate</div><div class="metric-val">{:.1}%</div></div>
    <div class="metric-card"><div class="metric-label">Top-2 Match Rate</div><div class="metric-val">{:.1}%</div></div>
    <div class="metric-card"><div class="metric-label">Mean EV Loss (ΔQ)</div><div class="metric-val">{:.4}</div></div>
    <div class="metric-card"><div class="metric-label">Inacc / Mistake / Blunder</div><div class="metric-val">{} / {} / {}</div></div>
  </div>
</header>
"#,
        escape_html(report.source_format.as_str()),
        escape_html(&report.ruleset_name),
        seat_title,
        report.total_kyokus,
        report.summary.rating_score,
        report.summary.top1_match_rate * 100.0,
        report.summary.top2_match_rate * 100.0,
        report.summary.mean_ev_loss,
        report.summary.inaccuracy_count,
        report.summary.mistake_count,
        report.summary.blunder_count,
    );

    // Interactive Kyoku + Severity Navigation Controls
    html.push_str(r#"<div class="nav-bar" id="kyoku-nav">"#);
    html.push_str(
        r#"<button class="nav-btn active" onclick="filterKyoku('all', this)">All Kyokus</button>"#,
    );
    for k in &report.kyokus {
        let _ = write!(
            html,
            r#"<button class="nav-btn" onclick="filterKyoku('k{}', this)">{} ({})</button>"#,
            k.kyoku_index,
            escape_html(&k.kyoku_label),
            k.decisions
        );
    }
    html.push_str(
        r#"<span style="flex:1"></span>
<button class="nav-btn active" onclick="filterSev('all', this)">All Moves</button>
<button class="nav-btn" onclick="filterSev('nonopt', this)">Inaccuracy+</button>
<button class="nav-btn" onclick="filterSev('blunder', this)">Mistake &amp; Blunder</button>
</div>
<div id="decisions-list">
"#,
    );

    for d in &report.decisions {
        let sev_str = d.severity.as_str();
        let _ = write!(
            html,
            r#"<div class="decision-card" data-kyoku="k{}" data-sev="{}">
  <div class="dec-header">
    <div><b>#{} &bull; {} &bull; Turn {} &bull; Seat {}</b> <span style="color:var(--muted)">({})</span></div>
    <div>
      <span style="margin-right:10px;font-size:12px;">V(s) = <b>{:+.3}</b> &bull; Ranks: [{:.0}% / {:.0}% / {:.0}% / {:.0}%] &bull; ΔQ = <b>{:.4}</b></span>
      <span class="badge badge-{}">{}</span>
    </div>
  </div>
  <div class="hand-box">
    <b>Hand:</b> <code>{}</code> &nbsp;|&nbsp; <b>Dora Ind:</b> <code>{}</code> &nbsp;|&nbsp; <b>Scores:</b> <code>{:?}</code><br>
    <b>Played:</b> <code>{}</code> ({:.1}%) &nbsp;vs&nbsp; <b>AI Best:</b> <code>{}</code> ({:.1}%)
  </div>
  <div class="candidates">
"#,
            d.kyoku_index,
            sev_str,
            d.decision_index + 1,
            escape_html(&d.kyoku_label),
            d.turn,
            d.seat,
            escape_html(&d.phase_kind),
            d.expected_utility,
            d.rank_probs[0] * 100.0,
            d.rank_probs[1] * 100.0,
            d.rank_probs[2] * 100.0,
            d.rank_probs[3] * 100.0,
            d.ev_loss,
            sev_str,
            sev_str,
            escape_html(&d.hand_str),
            escape_html(&d.dora_indicators.join(", ")),
            d.scores,
            escape_html(&d.player_action_label),
            d.player_prob * 100.0,
            escape_html(&d.top_ai_action_label),
            d.top_ai_prob * 100.0,
        );

        // Show top-5 candidate actions + always include the played action if outside top 5
        for (c_idx, cand) in d.candidates.iter().enumerate() {
            let is_played = cand.action_id == d.player_action_id;
            let is_top = cand.action_id == d.top_ai_action_id;
            if c_idx >= 5 && !is_played {
                continue;
            }
            let bar_class = if is_top {
                "bar-fill top-ai"
            } else if is_played {
                "bar-fill played"
            } else {
                "bar-fill"
            };
            let tag = match (is_top, is_played) {
                (true, true) => " [AI + Played]",
                (true, false) => " [AI Best]",
                (false, true) => " [Played]",
                (false, false) => "",
            };
            let width_pct = (cand.prob * 100.0).clamp(0.5, 100.0);
            let _ = write!(
                html,
                r#"    <div class="cand-row">
      <div><code>{}{}</code></div>
      <div class="bar-track"><div class="{}" style="width:{:.1}%"></div></div>
      <div style="text-align:right;color:var(--muted)">π={:5.1}% | Q={:+.3} | Risk={:4.1}%</div>
    </div>
"#,
                escape_html(&cand.label),
                tag,
                bar_class,
                width_pct,
                cand.prob * 100.0,
                cand.q_value,
                cand.deal_in_risk * 100.0,
            );
        }
        html.push_str("  </div>\n");

        // 34-Tile Opponent Wait Danger Heatmap (`AuxHiddenHead` debiased probabilities)
        html.push_str(
            r#"  <div class="heatmap-wrap"><table class="heatmap-table"><thead><tr><th>Opponent Wait %</th>"#,
        );
        for tn in TILE_NAMES {
            let _ = write!(html, "<th>{tn}</th>");
        }
        html.push_str("</tr></thead><tbody>");
        for (opp_i, opp_name) in OPP_LABELS.iter().enumerate() {
            let _ = write!(
                html,
                "<tr><th style=\"text-align:left;padding-left:6px\">{opp_name}</th>"
            );
            if let Some(row) = d.opp_wait_probs.get(opp_i) {
                for &p in row.iter() {
                    let pct = (p.clamp(0.0, 1.0) * 100.0).round() as u32;
                    let alpha = (p.clamp(0.0, 1.0) * 0.85).min(0.85);
                    let _ = write!(
                        html,
                        "<td style=\"background:rgba(248,81,73,{alpha:.2})\">{pct}</td>"
                    );
                }
            }
            html.push_str("</tr>");
        }
        html.push_str("</tbody></table></div>\n</div>\n");
    }

    html.push_str(
        r#"</div>
</div>
<script>
let activeKyoku = 'all';
let activeSev = 'all';
function applyFilters() {
  document.querySelectorAll('.decision-card').forEach(card => {
    const kMatch = (activeKyoku === 'all') || (card.dataset.kyoku === activeKyoku);
    const sev = card.dataset.sev;
    let sMatch = true;
    if (activeSev === 'nonopt') sMatch = (sev !== 'Optimal');
    if (activeSev === 'blunder') sMatch = (sev === 'Mistake' || sev === 'Blunder');
    card.style.display = (kMatch && sMatch) ? '' : 'none';
  });
}
function filterKyoku(k, btn) {
  activeKyoku = k;
  btn.parentElement.querySelectorAll('button[onclick^="filterKyoku"]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}
function filterSev(s, btn) {
  activeSev = s;
  btn.parentElement.querySelectorAll('button[onclick^="filterSev"]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}
</script>
</body>
</html>
"#,
    );
    html
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use janri_core::{PlayerState, RulesetConfig};
    use janri_shanten::HandCounts;

    #[test]
    fn test_match_v2_claim_action_in_log_masks_right_censored_claims() {
        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("39m19p19s12345677z").unwrap();
        p0.last_drawn = Some((Tile34(2), false));
        let mut p1 = PlayerState::default();
        p1.hand = HandCounts::from_tenhou_str("45m124p458s22346z").unwrap(); // ChiLow 3m only (prio 1)
        let mut p2 = PlayerState::default();
        p2.hand = HandCounts::from_tenhou_str("33m235p568s33467z").unwrap(); // Pon 3m only (prio 2)
        let mut p3 = PlayerState::default();
        p3.hand = HandCounts::from_tenhou_str("12m789p789s55566z").unwrap(); // Ron 3m (prio 3)

        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 50;
        ks.execute_discard_without_auto_resolve(0, Tile34(2), false, false, Some(true));

        let pon_tail = [MjaiEvent::Pon {
            actor: 2,
            target: 0,
            pai: "3m".to_string(),
            consumed: ["3m".to_string(), "3m".to_string()],
        }];

        // Seat 1 (`Chi`-only) was preempted by Seat 2's `Pon`: right-censored -> `None` (NOT reviewable blunder)!
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 1, Tile34(2)),
            None
        );
        // Seat 2 (`Pon` caller) -> `Some(Pon 3m)`!
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 2, Tile34(2)),
            Some(V2Action::from_tile_family(Tile34(2), V2TileFamily::Pon))
        );
        // Seat 3 (`Ron`-capable, higher priority than `Pon`) genuinely chose `PASS` -> `Some(PASS)`!
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 3, Tile34(2)),
            Some(V2Action::PASS)
        );
    }
}
