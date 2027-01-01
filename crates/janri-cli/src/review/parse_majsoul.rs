use anyhow::{Context, Result, bail};
use janri_core::MjaiEvent;
use janri_core::mjai::parse_known_tile;
use serde_json::Value;

pub(super) fn parse_json_deltas_4(v: &Value) -> Option<[i32; 4]> {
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
pub(super) fn parse_majsoul_records_json_to_mjai(root: &Value) -> Result<Vec<MjaiEvent>> {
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
    let mut tracked_scores = if inferred_majsoul_players == 3 {
        [35_000i32, 35_000, 35_000, 0]
    } else {
        [25_000i32; 4]
    };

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
                    // Kakan (`AddGang`): only include red five in `consumed` if the existing `Pon` actually held it.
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
                    // Ankan (`AnGang`): include red five iff `raw_t` was red or `actor`'s tracked hand held that red five.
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
                }
                // Emit immediate `Ankan` or chained-Kan `Kakan` kan-dora after the event itself.
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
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
                emit_incremental_majsoul_doras(data, &mut revealed_dora_count, &mut events)?;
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
