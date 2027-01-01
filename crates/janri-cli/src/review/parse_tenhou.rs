use super::DetectedLogFormat;
use super::parse_majsoul::{parse_json_deltas_4, parse_majsoul_records_json_to_mjai};
use anyhow::{Context, Result, bail};
use flate2::read::MultiGzDecoder;
use janri_core::MjaiEvent;
use janri_shanten::Tile136;
use serde_json::Value;
use smallvec::SmallVec;
use std::fs;
use std::io::Read;
use std::path::Path;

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

        // Fast check for single-letter draw (`T/U/V/W`) and discard (`D/E/F/G`) tags followed strictly by digits.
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
                b'T'..=b'W' => {
                    let actor = tag_bytes[0] - b'T';
                    last_drawn_136[actor as usize] = Some(tile_id);
                    events.push(MjaiEvent::Tsumo { actor, pai });
                }
                b'D'..=b'G' => {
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
                    .unwrap_or((round_num % 4) % (n_players as u8));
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
                let ankan_pai = consumed[0].clone();
                events.push(MjaiEvent::Ankan {
                    actor: cur_seat as u8,
                    consumed,
                });
                last_discard = Some((cur_seat as u8, ankan_pai));
                // If robbed by Kokushi Musou Chankan, no further draws follow and no kan-dora flips.
                if draw_idx[cur_seat] >= draws[cur_seat].len() {
                    break;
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
                // Stop before flipping prior `pending_kandora` if this Kita was robbed into Ron.
                if draw_idx[cur_seat] >= draws[cur_seat].len() {
                    break;
                }
                // Emit prior `Daiminkan` / `Kakan` kan-dora AFTER `Kita` so self-turn matching sees
                // `[Tsumo("N"), Kita("N"), Dora(...)]` and Rob-Kita claim frames stay spoiler-free.
                while pending_kandora > 0 {
                    pending_kandora -= 1;
                    if dora_cursor < doras.len() {
                        events.push(MjaiEvent::Dora {
                            dora_marker: doras[dora_cursor].clone(),
                        });
                        dora_cursor += 1;
                    }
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
                while pending_kandora > 0 {
                    pending_kandora -= 1;
                    if dora_cursor < doras.len() {
                        events.push(MjaiEvent::Dora {
                            dora_marker: doras[dora_cursor].clone(),
                        });
                        dora_cursor += 1;
                    }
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

            // If all draw streams are exhausted, the round ended immediately on this discard (Ron or Exhaustive Draw).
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
                        // Prefer Pon/Daiminkan if ever ambiguous, though only the actual caller appears in the log.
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
