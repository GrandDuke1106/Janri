//! Pure-MIT Tenhou `.zip` / `.mjson(.gz)` replay cleaner, Empirical-Bayes player strength &
//! era recency weighter, compact `.jv2shard` binary replay packer (`Wall` + active `V2Action`
//! stream verified 100% through `KyokuState::new_with_wall` + `V2TableStepper`), and
//! bounded-memory multi-shard streaming `$S_3$` sequence sampler for `Janri v2` Foundation SL.

use crate::shard::collect_mjson_candidates;
use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crossbeam_channel::{Receiver, bounded};
use flate2::Compression;
use flate2::bufread::MultiGzDecoder;
use flate2::read::DeflateDecoder;
use flate2::write::GzEncoder;
use janri_arena::{
    V2FrameRecord, V2KyokuRecord, apply_stepper_tick_actions, classify_v2_kyoku_ending,
    extract_v2_aux_targets, permute_aux_tile3_s3, permute_v2_entity_obs_s3,
};
use janri_core::mjai::{parse_bakaze, parse_known_tile};
use janri_core::{
    DecisionPhase, GameState, KyokuState, MjaiEvent, RulesetConfig, SeatGameHistory, V2Action,
    V2TableStepper, V2TileFamily, Wall, open_mjai_reader, parse_tenhou_filename,
};
use janri_nn::V2_DEFAULT_EVAL_ALPHA;
use janri_obs::{
    V2EntityObs, V2OracleHandsView, V2OracleObs, compute_public_dead_counts, encode_table_obs,
    encode_v2_entity_obs_with_dp_into, permute_tile34, permute_v2_oracle_obs_s3,
    suit_permutations_for_players,
};
use janri_shanten::{Tile34, Tile136, compute_private_distances_public_capped};
use parking_lot::Mutex;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

/// 8-byte magic header for compact `Janri v2` binary replay shards (`JV2S` + version `1`).
pub const JV2SHARD_MAGIC: [u8; 8] = *b"JV2S\x00\x00\x00\x01";

/// Tenhou 4P 7-dan net placement points (`+90 / +45 / 0 / -135`) used for Empirical-Bayes player ranking.
const TENHOU_7DAN_PTS: [f64; 4] = [90.0, 45.0, 0.0, -135.0];

/// Tenhou 3P Sanma 7-dan zero-sum net placement points (`+90 / +22.5 / -112.5 / 0`) matching `RankWeights::TENHOU_SANMA`.
const TENHOU_SANMA_7DAN_PTS: [f64; 4] = [90.0, 22.5, -112.5, 0.0];

/// Empirical-Bayes shrinkage pseudo-count (`120` Phoenix Hanchans) towards `0.0 pt/game` 7-dan baseline.
pub const EB_PRIOR_GAMES: f64 = 120.0;

/// Single verified kyoku inside a [`V2CompactGame`], O(1) independently replayable via
/// `KyokuState::new_with_wall` + `V2TableStepper` with exact `pre_table_history`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2CompactKyoku {
    pub round_wind: u8,
    pub kyoku_idx: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub start_scores: [i32; 4],
    pub post_scores: [i32; 4],
    pub post_kyotaku: u8,
    pub pre_table_history: [SeatGameHistory; 4],
    /// Exact 136-card conserved physical wall (`0..136` permutation).
    pub wall_tiles: [u8; 136],
    /// Non-forced `V2Action` IDs (`0..684`) in exact `(tick, seat 0..4)` order.
    pub active_actions: Vec<u16>,
}

/// Complete verified 4-player Hanchan stored in a `.jv2shard` file (`~1.6 KB` compressed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2CompactGame {
    pub year: u16,
    /// Per-seat policy supervision weight `round(w_sl * 1000.0)` (`w_player * w_era`).
    pub seat_w_sl_milli: [u16; 4],
    /// Per-seat Empirical-Bayes Tenhou 7-dan point rate `round(eb_pt_7d * 100.0)`.
    pub seat_eb_pt_centi: [i16; 4],
    /// Bit `k` (`0..64`) is `1` iff seat `s` was active (non-AFK) during kyoku `k`.
    pub seat_valid_kyoku_mask: [u64; 4],
    pub final_scores: [i32; 4],
    pub final_kyotaku: u8,
    pub kyokus: Vec<V2CompactKyoku>,
}

impl V2CompactGame {
    #[inline]
    pub fn seat_w_sl(&self, seat: u8) -> f32 {
        (self.seat_w_sl_milli[(seat as usize) & 3] as f32) * 0.001
    }

    #[inline]
    pub fn seat_eb_pt(&self, seat: u8) -> f32 {
        (self.seat_eb_pt_centi[(seat as usize) & 3] as f32) * 0.01
    }

    #[inline]
    pub fn is_seat_kyoku_valid(&self, seat: u8, kyoku_idx: usize) -> bool {
        kyoku_idx < 64
            && (self.seat_valid_kyoku_mask[(seat as usize) & 3] & (1u64 << kyoku_idx)) != 0
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        w.write_u16::<LittleEndian>(self.year)?;
        for &wm in &self.seat_w_sl_milli {
            w.write_u16::<LittleEndian>(wm)?;
        }
        for &eb in &self.seat_eb_pt_centi {
            w.write_i16::<LittleEndian>(eb)?;
        }
        for &msk in &self.seat_valid_kyoku_mask {
            w.write_u64::<LittleEndian>(msk)?;
        }
        for &sc in &self.final_scores {
            w.write_i32::<LittleEndian>(sc)?;
        }
        w.write_u8(self.final_kyotaku)?;
        let n_ky = self.kyokus.len().min(u8::MAX as usize) as u8;
        w.write_u8(n_ky)?;
        for ky in self.kyokus.iter().take(n_ky as usize) {
            w.write_u8(ky.round_wind)?;
            w.write_u8(ky.kyoku_idx)?;
            w.write_u8(ky.honba)?;
            w.write_u8(ky.kyotaku)?;
            for &sc in &ky.start_scores {
                w.write_i32::<LittleEndian>(sc)?;
            }
            for &sc in &ky.post_scores {
                w.write_i32::<LittleEndian>(sc)?;
            }
            w.write_u8(ky.post_kyotaku)?;
            for h in &ky.pre_table_history {
                w.write_u16::<LittleEndian>(h.rounds_played)?;
                w.write_u16::<LittleEndian>(h.call_rounds)?;
                w.write_u16::<LittleEndian>(h.riichi_rounds)?;
                w.write_u16::<LittleEndian>(h.win_rounds)?;
                w.write_u16::<LittleEndian>(h.deal_in_rounds)?;
            }
            w.write_all(&ky.wall_tiles)?;
            let n_act = ky.active_actions.len().min(u16::MAX as usize) as u16;
            w.write_u16::<LittleEndian>(n_act)?;
            for &a in ky.active_actions.iter().take(n_act as usize) {
                w.write_u16::<LittleEndian>(a)?;
            }
        }
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Option<Self>> {
        let mut first = [0u8; 2];
        match r.read_exact(&mut first) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        let year = u16::from_le_bytes(first);
        let mut seat_w_sl_milli = [0u16; 4];
        for slot in &mut seat_w_sl_milli {
            *slot = r.read_u16::<LittleEndian>()?;
        }
        let mut seat_eb_pt_centi = [0i16; 4];
        for slot in &mut seat_eb_pt_centi {
            *slot = r.read_i16::<LittleEndian>()?;
        }
        let mut seat_valid_kyoku_mask = [0u64; 4];
        for slot in &mut seat_valid_kyoku_mask {
            *slot = r.read_u64::<LittleEndian>()?;
        }
        let mut final_scores = [0i32; 4];
        for slot in &mut final_scores {
            *slot = r.read_i32::<LittleEndian>()?;
        }
        let final_kyotaku = r.read_u8()?;
        let n_ky = r.read_u8()? as usize;
        let mut kyokus = Vec::with_capacity(n_ky);
        for _ in 0..n_ky {
            let round_wind = r.read_u8()?;
            let kyoku_idx = r.read_u8()?;
            let honba = r.read_u8()?;
            let kyotaku = r.read_u8()?;
            let mut start_scores = [0i32; 4];
            for slot in &mut start_scores {
                *slot = r.read_i32::<LittleEndian>()?;
            }
            let mut post_scores = [0i32; 4];
            for slot in &mut post_scores {
                *slot = r.read_i32::<LittleEndian>()?;
            }
            let post_kyotaku = r.read_u8()?;
            let mut pre_table_history = [SeatGameHistory::default(); 4];
            for h in &mut pre_table_history {
                h.rounds_played = r.read_u16::<LittleEndian>()?;
                h.call_rounds = r.read_u16::<LittleEndian>()?;
                h.riichi_rounds = r.read_u16::<LittleEndian>()?;
                h.win_rounds = r.read_u16::<LittleEndian>()?;
                h.deal_in_rounds = r.read_u16::<LittleEndian>()?;
            }
            let mut wall_tiles = [0u8; 136];
            r.read_exact(&mut wall_tiles)?;
            let n_act = r.read_u16::<LittleEndian>()? as usize;
            let mut active_actions = Vec::with_capacity(n_act);
            for _ in 0..n_act {
                active_actions.push(r.read_u16::<LittleEndian>()?);
            }
            kyokus.push(V2CompactKyoku {
                round_wind,
                kyoku_idx,
                honba,
                kyotaku,
                start_scores,
                post_scores,
                post_kyotaku,
                pre_table_history,
                wall_tiles,
                active_actions,
            });
        }
        Ok(Some(Self {
            year,
            seat_w_sl_milli,
            seat_eb_pt_centi,
            seat_valid_kyoku_mask,
            final_scores,
            final_kyotaku,
            kyokus,
        }))
    }
}

/// Write a slice of [`V2CompactGame`]s into a gzip-compressed `.jv2shard` file.
pub fn write_v2_shard_file(path: &Path, games: &[V2CompactGame]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let buf = BufWriter::with_capacity(256 * 1024, file);
    let mut gz = GzEncoder::new(buf, Compression::fast());
    gz.write_all(&JV2SHARD_MAGIC)?;
    gz.write_u64::<LittleEndian>(games.len() as u64)?;
    for g in games {
        g.write_to(&mut gz)?;
    }
    let mut inner = gz.finish()?;
    inner.flush()?;
    Ok(())
}

/// Read all [`V2CompactGame`]s from a `.jv2shard` file.
pub fn read_v2_shard_file(path: &Path) -> Result<Vec<V2CompactGame>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let magic_peek = reader.fill_buf()?;
    let mut stream: Box<dyn Read + Send> =
        if magic_peek.len() >= 2 && magic_peek[0] == 0x1f && magic_peek[1] == 0x8b {
            Box::new(BufReader::with_capacity(
                256 * 1024,
                MultiGzDecoder::new(reader),
            ))
        } else {
            Box::new(reader)
        };
    let mut hdr = [0u8; 8];
    stream
        .read_exact(&mut hdr)
        .with_context(|| format!("failed reading JV2S header in {}", path.display()))?;
    if hdr != JV2SHARD_MAGIC {
        bail!(
            "invalid .jv2shard magic in {}: got {:02x?}",
            path.display(),
            hdr
        );
    }
    let expected = stream.read_u64::<LittleEndian>()? as usize;
    let mut out = Vec::with_capacity(expected);
    for i in 0..expected {
        match V2CompactGame::read_from(&mut stream)? {
            Some(g) => out.push(g),
            None => bail!(
                "unexpected EOF in {} after {i}/{expected} games",
                path.display()
            ),
        }
    }
    Ok(out)
}

/// Discover `.jv2shard` files recursively across files/directories in deterministic sorted order.
pub fn discover_v2_shard_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() && p.join("train").is_dir() && p.join("val").is_dir() {
            bail!(
                "shard root '{}' contains both 'train/' and 'val/'; pass '{}/train' and '--val-shard-dir {}/val' explicitly",
                p.display(),
                p.display(),
                p.display()
            );
        }
        discover_v2_shards_rec(p, &mut out)?;
    }
    out.sort();
    Ok(out)
}

fn discover_v2_shards_rec(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        if path.extension().is_some_and(|e| e == "jv2shard") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("failed reading dir {}", path.display()))?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for e in entries {
            discover_v2_shards_rec(&e, out)?;
        }
    }
    Ok(())
}

// ============================================================================
// Pure-Rust Standard PKZIP + ZIP64 Archive Reader (Zero External Dependencies)
// ============================================================================

#[derive(Clone, Debug)]
struct ZipEntryMeta {
    name: String,
    year: u16,
    method: u16,
    comp_size: u64,
    uncomp_size: u64,
    local_header_offset: u64,
}

fn list_filtered_zip_entries(
    zip_path: &Path,
    is_sanma: bool,
    require_phoenix: bool,
    min_year: Option<u16>,
    max_year: Option<u16>,
    filtered_meta_counter: &AtomicUsize,
) -> Result<Vec<ZipEntryMeta>> {
    let mut f =
        File::open(zip_path).with_context(|| format!("failed opening {}", zip_path.display()))?;
    let file_len = f.metadata()?.len();
    if file_len < 22 {
        bail!("zip file too small: {}", zip_path.display());
    }

    let tail_len = file_len.min(65_558) as usize;
    f.seek(SeekFrom::End(-(tail_len as i64)))?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail)?;

    let mut eocd_pos = None;
    for i in (0..=tail_len - 22).rev() {
        if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd_idx =
        eocd_pos.with_context(|| format!("ZIP EOCD not found in {}", zip_path.display()))?;

    let mut cur = Cursor::new(&tail[eocd_idx..]);
    let _sig = cur.read_u32::<LittleEndian>()?;
    let _disk = cur.read_u16::<LittleEndian>()?;
    let _cd_disk = cur.read_u16::<LittleEndian>()?;
    let _disk_entries = cur.read_u16::<LittleEndian>()?;
    let mut total_entries = cur.read_u16::<LittleEndian>()? as u64;
    let mut cd_size = cur.read_u32::<LittleEndian>()? as u64;
    let mut cd_offset = cur.read_u32::<LittleEndian>()? as u64;

    // Check ZIP64 EOCD Locator (`0x07064b50`, 20 bytes immediately before EOCD) when > 65,535 entries or > 4 GiB.
    if (total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF)
        && eocd_idx >= 20
        && tail[eocd_idx - 20..eocd_idx - 16] == [0x50, 0x4b, 0x06, 0x07]
    {
        let mut loc = Cursor::new(&tail[eocd_idx - 20..eocd_idx]);
        let _lsig = loc.read_u32::<LittleEndian>()?;
        let _z64_disk = loc.read_u32::<LittleEndian>()?;
        let z64_eocd_offset = loc.read_u64::<LittleEndian>()?;
        f.seek(SeekFrom::Start(z64_eocd_offset))?;
        let mut z64_hdr = [0u8; 56];
        f.read_exact(&mut z64_hdr)?;
        let mut zc = Cursor::new(&z64_hdr[..]);
        let zsig = zc.read_u32::<LittleEndian>()?;
        if zsig != 0x0606_4b50 {
            bail!("invalid ZIP64 EOCD signature in {}", zip_path.display());
        }
        let _rec_sz = zc.read_u64::<LittleEndian>()?;
        let _ver_made = zc.read_u16::<LittleEndian>()?;
        let _ver_need = zc.read_u16::<LittleEndian>()?;
        let _d_num = zc.read_u32::<LittleEndian>()?;
        let _cd_d = zc.read_u32::<LittleEndian>()?;
        let _d_ent = zc.read_u64::<LittleEndian>()?;
        total_entries = zc.read_u64::<LittleEndian>()?;
        cd_size = zc.read_u64::<LittleEndian>()?;
        cd_offset = zc.read_u64::<LittleEndian>()?;
    }

    f.seek(SeekFrom::Start(cd_offset))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd_buf)?;

    let mut out = Vec::with_capacity(total_entries.min(250_000) as usize);
    let mut pos = 0usize;
    while pos + 46 <= cd_buf.len() {
        if cd_buf[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let method = u16::from_le_bytes([cd_buf[pos + 10], cd_buf[pos + 11]]);
        let mut comp_size = u32::from_le_bytes(cd_buf[pos + 20..pos + 24].try_into()?) as u64;
        let mut uncomp_size = u32::from_le_bytes(cd_buf[pos + 24..pos + 28].try_into()?) as u64;
        let name_len = u16::from_le_bytes([cd_buf[pos + 28], cd_buf[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd_buf[pos + 30], cd_buf[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd_buf[pos + 32], cd_buf[pos + 33]]) as usize;
        let mut local_off = u32::from_le_bytes(cd_buf[pos + 42..pos + 46].try_into()?) as u64;

        let name_end = pos + 46 + name_len;
        let extra_end = name_end + extra_len;
        let next_pos = extra_end + comment_len;
        if next_pos > cd_buf.len() {
            break;
        }
        let raw_name = String::from_utf8_lossy(&cd_buf[pos + 46..name_end]).into_owned();

        // Parse ZIP64 extra field (`0x0001`) if any 32-bit field overflowed
        if uncomp_size == 0xFFFF_FFFF || comp_size == 0xFFFF_FFFF || local_off == 0xFFFF_FFFF {
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let tag = u16::from_le_bytes([cd_buf[ep], cd_buf[ep + 1]]);
                let sz = u16::from_le_bytes([cd_buf[ep + 2], cd_buf[ep + 3]]) as usize;
                let data_start = ep + 4;
                let data_end = (data_start + sz).min(extra_end);
                if tag == 0x0001 {
                    let mut zc = Cursor::new(&cd_buf[data_start..data_end]);
                    if uncomp_size == 0xFFFF_FFFF && (zc.position() as usize) + 8 <= sz {
                        uncomp_size = zc.read_u64::<LittleEndian>()?;
                    }
                    if comp_size == 0xFFFF_FFFF && (zc.position() as usize) + 8 <= sz {
                        comp_size = zc.read_u64::<LittleEndian>()?;
                    }
                    if local_off == 0xFFFF_FFFF && (zc.position() as usize) + 8 <= sz {
                        local_off = zc.read_u64::<LittleEndian>()?;
                    }
                    break;
                }
                ep = data_end;
            }
        }

        pos = next_pos;
        if raw_name.ends_with('/') {
            continue;
        }
        let p = Path::new(&raw_name);
        if !is_mjson_entry_name(p) {
            continue;
        }
        let meta_opt = parse_tenhou_filename(p);
        let year = meta_opt.map_or(2020, |m| m.year);
        if let Some(min_y) = min_year
            && year < min_y
        {
            filtered_meta_counter.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(max_y) = max_year
            && year > max_y
        {
            filtered_meta_counter.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(m) = meta_opt
            && m.is_four_player != !is_sanma
        {
            filtered_meta_counter.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if require_phoenix {
            let ok = meta_opt.is_some_and(|m| {
                m.is_four_player == !is_sanma
                    && m.is_phoenix
                    && m.is_hanchan
                    && m.has_aka
                    && m.has_kuitan
            });
            if !ok {
                filtered_meta_counter.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        }

        out.push(ZipEntryMeta {
            name: raw_name,
            year,
            method,
            comp_size,
            uncomp_size,
            local_header_offset: local_off,
        });
    }
    Ok(out)
}

fn read_zip_entry_text(f: &mut File, entry: &ZipEntryMeta) -> Result<String> {
    f.seek(SeekFrom::Start(entry.local_header_offset))?;
    let mut lhdr = [0u8; 30];
    f.read_exact(&mut lhdr)?;
    if lhdr[0..4] != [0x50, 0x4b, 0x03, 0x04] {
        bail!("invalid ZIP local file header for {}", entry.name);
    }
    let name_len = u16::from_le_bytes([lhdr[26], lhdr[27]]) as u64;
    let extra_len = u16::from_le_bytes([lhdr[28], lhdr[29]]) as u64;
    f.seek(SeekFrom::Start(
        entry.local_header_offset + 30 + name_len + extra_len,
    ))?;

    let mut comp_buf = vec![0u8; entry.comp_size as usize];
    f.read_exact(&mut comp_buf)?;

    let raw_bytes = match entry.method {
        0 => comp_buf,
        8 => {
            let mut dec = DeflateDecoder::new(&comp_buf[..]);
            let mut out = Vec::with_capacity(entry.uncomp_size.min(512 * 1024) as usize);
            dec.read_to_end(&mut out)?;
            out
        }
        other => bail!(
            "unsupported ZIP compression method {other} on {}",
            entry.name
        ),
    };

    // Handle `.mjson.gz` stored inside a `.zip` automatically if magic bytes are `0x1f 0x8b`.
    if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b {
        let mut gz = MultiGzDecoder::new(&raw_bytes[..]);
        let mut s = String::new();
        gz.read_to_string(&mut s)?;
        Ok(s)
    } else {
        Ok(String::from_utf8(raw_bytes)?)
    }
}

fn is_mjson_entry_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.ends_with(".mjson")
        || name.ends_with(".mjson.gz")
        || name.ends_with(".jsonl")
        || name.ends_with(".jsonl.gz")
        || name.ends_with(".json.gz")
}

fn discover_zip_archives(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut zips = Vec::new();
    for p in inputs {
        if p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
            zips.push(p.clone());
        } else if p.is_dir() {
            // Check top-level `.zip` archives first.
            for entry in std::fs::read_dir(p)
                .with_context(|| format!("failed listing {}", p.display()))?
                .flatten()
            {
                let ep = entry.path();
                if ep.is_file()
                    && ep
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
                {
                    zips.push(ep);
                }
            }
        }
    }
    zips.sort();
    Ok(zips)
}

// ============================================================================
// Exact State-Machine Verification & `.mjson` -> `V2CompactGame` Converter
// ============================================================================

struct Card136Pool {
    used: [bool; 136],
    aka_fives: [bool; 3],
}

impl Card136Pool {
    fn new_for_rules(rules: &RulesetConfig) -> Self {
        let mut used = [false; 136];
        if rules.is_sanma() {
            // Exclude `2m..8m` (`Tile34(1..=7)` -> `Tile136(4..32)`) from the 108-card Sanma pool.
            used[4..32].fill(true);
        }
        Self {
            used,
            aka_fives: rules.aka_fives,
        }
    }

    fn alloc(&mut self, tile: Tile34, is_aka: bool) -> Option<Tile136> {
        let base = (tile.0 as usize) * 4;
        if base + 4 > 136 {
            return None;
        }
        if let Some(slot) = tile.aka_slot()
            && self.aka_fives[slot]
        {
            if is_aka {
                if self.used[base] {
                    return None;
                }
                self.used[base] = true;
                Some(Tile136(base as u8))
            } else {
                for off in 1..4 {
                    if !self.used[base + off] {
                        self.used[base + off] = true;
                        return Some(Tile136((base + off) as u8));
                    }
                }
                None
            }
        } else {
            if is_aka {
                return None;
            }
            for off in 0..4 {
                if !self.used[base + off] {
                    self.used[base + off] = true;
                    return Some(Tile136((base + off) as u8));
                }
            }
            None
        }
    }

    fn take_next_unused(&mut self, cursor: &mut usize) -> Tile136 {
        while *cursor < 136 && self.used[*cursor] {
            *cursor += 1;
        }
        let c = (*cursor).min(135);
        self.used[c] = true;
        *cursor += 1;
        Tile136(c as u8)
    }
}

/// Raw verified game prior to global Empirical-Bayes player weight assignment.
pub struct UnweightedCleanGame {
    pub player_names: [String; 4],
    pub afk_kyokus_masked: usize,
    pub game: V2CompactGame,
}

type ExpectedNextKyoku = Option<(u8, u8, u8, [i32; 4])>;

/// Parse, replay-verify, AFK-screen, and compress a single `.mjson` game string into an
/// [`UnweightedCleanGame`] verified 100% through `KyokuState::new_with_wall` + `V2TableStepper`.
pub fn parse_and_verify_mjson_for_v2(
    raw_jsonl: &str,
    year: u16,
    rules: RulesetConfig,
) -> Result<Option<UnweightedCleanGame>> {
    let mut events = Vec::with_capacity(768);
    for line in raw_jsonl.lines() {
        let tr = line.trim();
        if tr.is_empty() {
            continue;
        }
        let ev: MjaiEvent = serde_json::from_str(tr)?;
        events.push(ev);
    }

    let mut saw_start_game = false;
    let mut saw_end_game = false;
    let mut player_names: [String; 4] = Default::default();
    let mut kyoku_ranges: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;

    for (i, ev) in events.iter().enumerate() {
        match ev {
            MjaiEvent::StartGame { names, .. } => {
                saw_start_game = true;
                for (slot, n) in player_names.iter_mut().zip(names.iter()) {
                    *slot = n.trim().to_string();
                }
            }
            MjaiEvent::StartKyoku { .. } => {
                if cur_start.is_some() {
                    // Unclosed kyoku (server abort mid-hand)
                    return Ok(None);
                }
                cur_start = Some(i);
            }
            MjaiEvent::EndKyoku => {
                let Some(st) = cur_start.take() else {
                    return Ok(None);
                };
                kyoku_ranges.push((st, i));
            }
            MjaiEvent::EndGame => {
                saw_end_game = true;
            }
            _ => {}
        }
    }

    if !saw_start_game || !saw_end_game || cur_start.is_some() || kyoku_ranges.is_empty() {
        return Ok(None);
    }
    if kyoku_ranges.len() > 64 {
        return Ok(None);
    }

    let is_sanma = rules.is_sanma();
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;

    let mut table_history = [SeatGameHistory::default(); 4];
    let mut tracked_scores = [rules.start_score; 4];
    if is_sanma {
        tracked_scores[3] = 0;
    }
    let mut tracked_kyotaku = 0u8;
    let mut expected_next: Option<ExpectedNextKyoku> = None;
    let mut compact_kyokus = Vec::with_capacity(kyoku_ranges.len());
    let mut seat_valid_kyoku_mask = if is_sanma {
        [u64::MAX, u64::MAX, u64::MAX, 0]
    } else {
        [u64::MAX; 4]
    };
    let mut total_afk_seat_kyokus = 0usize;

    for (k_seq, &(st_i, end_i)) in kyoku_ranges.iter().enumerate() {
        let slice = &events[st_i..=end_i];
        let MjaiEvent::StartKyoku {
            bakaze,
            kyoku,
            honba,
            kyotaku,
            oya,
            dora_marker,
            scores,
            tehais,
        } = &slice[0]
        else {
            return Ok(None);
        };

        let rw_wind = parse_bakaze(bakaze)?;
        let Some(k_idx) = kyoku.checked_sub(1) else {
            return Ok(None);
        };
        if *oya != (k_idx % p_u8) {
            return Ok(None);
        }
        let round_num = rw_wind * p_u8 + k_idx;
        let mut init_scores = scores.unwrap_or(tracked_scores);
        if is_sanma {
            init_scores[3] = 0;
        }

        if let Some(exp) = expected_next.take() {
            let Some((exp_r, exp_h, exp_k, exp_sc)) = exp else {
                return Ok(None);
            };
            if (round_num, *honba, *kyotaku, init_scores) != (exp_r, exp_h, exp_k, exp_sc) {
                return Ok(None);
            }
        }

        // 1. Reconstruct 136-card (4P) or 108-card (3P Sanma) conserved physical `Wall` from `[StartKyoku .. EndKyoku]`.
        let mut pool = Card136Pool::new_for_rules(&rules);
        let mut wall_cards = [None::<Tile136>; 136];
        let deal_cards = p_cnt * 13;
        let dora_base = if is_sanma { 94usize } else { 122usize };
        let max_rinshan = if is_sanma { 8usize } else { 4usize };
        let total_cards = if is_sanma { 108usize } else { 136usize };

        for s in 0..p_cnt {
            for t_idx in 0..13 {
                let (t, aka) = parse_known_tile(&tehais[s][t_idx])?;
                let Some(c) = pool.alloc(t, aka) else {
                    return Ok(None);
                };
                wall_cards[s * 13 + t_idx] = Some(c);
            }
        }

        let (d0_t, d0_aka) = parse_known_tile(dora_marker)?;
        let Some(d0_c) = pool.alloc(d0_t, d0_aka) else {
            return Ok(None);
        };
        wall_cards[dora_base] = Some(d0_c);
        let mut dora_cnt = 1usize;
        let mut live_cnt = 0usize;
        let mut rinshan_cnt = 0usize;
        let mut expect_rinshan = false;
        let mut ura_allocated = false;

        for ev in &slice[1..slice.len() - 1] {
            match ev {
                MjaiEvent::Ankan { .. }
                | MjaiEvent::Kakan { .. }
                | MjaiEvent::Daiminkan { .. }
                | MjaiEvent::Kita { .. } => {
                    expect_rinshan = true;
                }
                MjaiEvent::Tsumo { pai, .. } => {
                    let (t, aka) = parse_known_tile(pai)?;
                    let Some(c) = pool.alloc(t, aka) else {
                        return Ok(None);
                    };
                    if expect_rinshan {
                        if rinshan_cnt >= max_rinshan {
                            return Ok(None);
                        }
                        let r_slot = Wall::rinshan_slot_index(p_u8, rinshan_cnt);
                        if wall_cards[r_slot].is_some() {
                            return Ok(None);
                        }
                        wall_cards[r_slot] = Some(c);
                        rinshan_cnt += 1;
                        expect_rinshan = false;
                    } else {
                        let l_slot = deal_cards + live_cnt;
                        if l_slot >= dora_base || wall_cards[l_slot].is_some() {
                            return Ok(None);
                        }
                        wall_cards[l_slot] = Some(c);
                        live_cnt += 1;
                    }
                }
                MjaiEvent::Dora { dora_marker: dm } => {
                    if dora_cnt >= 5 {
                        return Ok(None);
                    }
                    let (dt, d_aka) = parse_known_tile(dm)?;
                    let Some(dc) = pool.alloc(dt, d_aka) else {
                        return Ok(None);
                    };
                    wall_cards[dora_base + 2 * dora_cnt] = Some(dc);
                    dora_cnt += 1;
                }
                MjaiEvent::Hora { ura_markers, .. }
                    if !ura_allocated && !ura_markers.is_empty() =>
                {
                    ura_allocated = true;
                    for (u_i, um) in ura_markers.iter().take(5).enumerate() {
                        let (ut, u_aka) = parse_known_tile(um)?;
                        let Some(uc) = pool.alloc(ut, u_aka) else {
                            return Ok(None);
                        };
                        wall_cards[dora_base + 1 + 2 * u_i] = Some(uc);
                    }
                }
                _ => {}
            }
        }

        if deal_cards + live_cnt > dora_base - rinshan_cnt {
            return Ok(None);
        }

        let mut unused_cursor = 0usize;
        let mut tiles136 = [Tile136(0); 136];
        let mut wall_bytes = [0u8; 136];
        for i in 0..total_cards {
            let c = wall_cards[i].unwrap_or_else(|| pool.take_next_unused(&mut unused_cursor));
            tiles136[i] = c;
            wall_bytes[i] = c.0;
        }

        // 2. Step `KyokuState::new_with_wall` + `V2TableStepper` against `slice[1..end]`
        let pre_hist = table_history;
        let wall = Wall::from_tiles_for_players(tiles136, p_u8);
        let mut ks =
            KyokuState::new_with_wall(rules, rw_wind, k_idx, *honba, *kyotaku, init_scores, wall);
        ks.table_history = pre_hist;
        let mut stepper = V2TableStepper::new_all_v2(&ks);
        let body = &slice[1..slice.len() - 1];
        let mut ev_cursor = 0usize;
        let mut active_actions: Vec<u16> = Vec::with_capacity(64);

        // Per-seat AFK tracking within this kyoku
        let mut non_riichi_draws = [0u8; 4];
        let mut non_riichi_tedashis = [0u8; 4];
        let mut active_intent = [false; 4];

        let mut guard_ticks = 0usize;
        while ks.phase != DecisionPhase::Finished {
            guard_ticks += 1;
            if guard_ticks > 2_000 {
                return Ok(None);
            }
            let pending = stepper.pending_v2_frames_mask();
            if pending == 0 {
                return Ok(None);
            }

            let mut tick_actions: [Option<V2Action>; 4] = [None; 4];

            if stepper.is_awaiting_daiminkan_noop() {
                for s in 0..4u8 {
                    if stepper.has_pending_v2_frame(s) {
                        tick_actions[s as usize] = Some(V2Action::NOOP);
                    }
                }
            } else {
                match ks.phase {
                    DecisionPhase::SelfTurn { actor } => {
                        // Advance `ev_cursor` past the `Tsumo` / `Dora` / `ReachAccepted` leading into `actor`'s turn action
                        while ev_cursor < body.len()
                            && matches!(
                                body[ev_cursor],
                                MjaiEvent::Tsumo { .. }
                                    | MjaiEvent::Dora { .. }
                                    | MjaiEvent::ReachAccepted { .. }
                                    | MjaiEvent::None
                            )
                        {
                            ev_cursor += 1;
                        }
                        if ev_cursor >= body.len() {
                            return Ok(None);
                        }
                        let mask = stepper.pending_v2_legal_mask(&ks, actor);
                        let Some((chosen, consumed_evs)) =
                            resolve_self_turn_v2_action(&ks, actor, mask, &body[ev_cursor..])
                        else {
                            return Ok(None);
                        };
                        ev_cursor += consumed_evs;
                        if !mask.contains(chosen) {
                            return Ok(None);
                        }

                        // AFK stats
                        let a_idx = actor as usize;
                        if !ks.players[a_idx].is_riichi && !ks.players[a_idx].reach_declared {
                            non_riichi_draws[a_idx] = non_riichi_draws[a_idx].saturating_add(1);
                            if let Some(janri_core::V2DecodedAction::Tile { family, .. }) =
                                chosen.decode()
                            {
                                if matches!(
                                    family,
                                    V2TileFamily::Tedashi | V2TileFamily::TedashiRed
                                ) {
                                    non_riichi_tedashis[a_idx] =
                                        non_riichi_tedashis[a_idx].saturating_add(1);
                                } else if !matches!(
                                    family,
                                    V2TileFamily::Tsumogiri | V2TileFamily::TsumogiriRed
                                ) {
                                    active_intent[a_idx] = true;
                                }
                            } else if chosen == V2Action::KYUUSHU || chosen == V2Action::KITA {
                                active_intent[a_idx] = true;
                            }
                        }

                        if !mask.is_forced() {
                            active_actions.push(chosen.0);
                        }
                        tick_actions[a_idx] = Some(chosen);
                    }
                    DecisionPhase::MeldDiscard { actor } => {
                        while ev_cursor < body.len()
                            && matches!(
                                body[ev_cursor],
                                MjaiEvent::Dora { .. }
                                    | MjaiEvent::ReachAccepted { .. }
                                    | MjaiEvent::None
                            )
                        {
                            ev_cursor += 1;
                        }
                        if ev_cursor >= body.len() {
                            return Ok(None);
                        }
                        for s in 0..4u8 {
                            if !stepper.has_pending_v2_frame(s) {
                                continue;
                            }
                            let mask = stepper.pending_v2_legal_mask(&ks, s);
                            if s != actor {
                                tick_actions[s as usize] = Some(V2Action::NOOP);
                            } else {
                                let Some((chosen, consumed_evs)) = resolve_self_turn_v2_action(
                                    &ks,
                                    actor,
                                    mask,
                                    &body[ev_cursor..],
                                ) else {
                                    return Ok(None);
                                };
                                ev_cursor += consumed_evs;
                                if !mask.contains(chosen) {
                                    return Ok(None);
                                }
                                if !mask.is_forced() {
                                    active_actions.push(chosen.0);
                                }
                                tick_actions[s as usize] = Some(chosen);
                            }
                        }
                    }
                    DecisionPhase::Claim {
                        discarder,
                        tile: ct,
                        ..
                    } => {
                        let Some((claim_choices, next_cursor)) =
                            resolve_claim_window_v2_actions(&ks, discarder, ct, body, ev_cursor)
                        else {
                            return Ok(None);
                        };
                        ev_cursor = next_cursor;
                        for s in 0..4u8 {
                            if !stepper.has_pending_v2_frame(s) {
                                continue;
                            }
                            let mask = stepper.pending_v2_legal_mask(&ks, s);
                            let chosen = if mask.is_forced() {
                                mask.first_action().unwrap_or(V2Action::NOOP)
                            } else {
                                let c = claim_choices[s as usize];
                                if !mask.contains(c) {
                                    return Ok(None);
                                }
                                if c != V2Action::PASS {
                                    active_intent[s as usize] = true;
                                }
                                active_actions.push(c.0);
                                c
                            };
                            tick_actions[s as usize] = Some(chosen);
                        }
                    }
                    _ => return Ok(None),
                }
            }

            if apply_stepper_tick_actions(&mut stepper, &mut ks, &tick_actions, &[None; 4]).is_err()
            {
                return Ok(None);
            }
        }

        let Some(outcome) = ks.outcome.clone() else {
            return Ok(None);
        };

        // Verify post-kyoku scores against any authoritative `scores` / `deltas` reported in `Hora` / `Ryukyoku`.
        let mut log_expected_scores: Option<[i32; 4]> = None;
        let mut running_sc = ks.scores;
        let _ = &mut running_sc;
        for ev in body.iter().rev() {
            match ev {
                MjaiEvent::Hora {
                    scores: Some(sc), ..
                }
                | MjaiEvent::Ryukyoku {
                    scores: Some(sc), ..
                } => {
                    log_expected_scores = Some(*sc);
                    break;
                }
                _ => {}
            }
        }
        if let Some(exp_sc) = log_expected_scores
            && exp_sc[..p_cnt] != ks.scores[..p_cnt]
        {
            return Ok(None);
        }

        // Flag disconnected/AFK seats (`>= 6` non-riichi turns with `0` tedashi and `0` calls/riichi/hora/kita)
        for s in 0..p_cnt {
            if non_riichi_draws[s] >= 6 && non_riichi_tedashis[s] == 0 && !active_intent[s] {
                seat_valid_kyoku_mask[s] &= !(1u64 << k_seq);
                total_afk_seat_kyokus += 1;
            }
        }
        if total_afk_seat_kyokus >= 2 {
            // Drop severely AFK-tainted matches completely
            return Ok(None);
        }

        tracked_scores = ks.scores;
        tracked_kyotaku = ks.kyotaku;
        expected_next = Some(GameState::compute_next_kyoku_params(
            &rules, round_num, ks.honba, ks.kyotaku, ks.scores, &outcome,
        ));
        ks.record_completed_into_history(&mut table_history);

        compact_kyokus.push(V2CompactKyoku {
            round_wind: rw_wind,
            kyoku_idx: k_idx,
            honba: *honba,
            kyotaku: *kyotaku,
            start_scores: init_scores,
            post_scores: tracked_scores,
            post_kyotaku: tracked_kyotaku,
            pre_table_history: pre_hist,
            wall_tiles: wall_bytes,
            active_actions,
        });
    }

    // Reject mid-match disconnects where `EndGame` arrived before natural rule termination.
    if matches!(expected_next, Some(Some(_))) {
        return Ok(None);
    }

    Ok(Some(UnweightedCleanGame {
        player_names,
        afk_kyokus_masked: total_afk_seat_kyokus,
        game: V2CompactGame {
            year,
            seat_w_sl_milli: if is_sanma {
                [1000, 1000, 1000, 0]
            } else {
                [1000; 4]
            },
            seat_eb_pt_centi: [0; 4],
            seat_valid_kyoku_mask,
            final_scores: tracked_scores,
            final_kyotaku: tracked_kyotaku,
            kyokus: compact_kyokus,
        },
    }))
}

fn resolve_self_turn_v2_action(
    ks: &KyokuState,
    actor: u8,
    mask: janri_core::V2LegalMask,
    tail: &[MjaiEvent],
) -> Option<(V2Action, usize)> {
    let first = tail.first()?;
    match first {
        MjaiEvent::Reach { actor: a } if *a == actor => {
            let mut look = 1usize;
            while look < tail.len() && matches!(tail[look], MjaiEvent::None) {
                look += 1;
            }
            if let Some(MjaiEvent::Dahai {
                actor: a2,
                pai,
                tsumogiri,
            }) = tail.get(look)
                && *a2 == actor
            {
                let (t, is_aka) = parse_known_tile(pai).ok()?;
                let primary = V2Action::from_tile_family(
                    t,
                    match (*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    },
                );
                if mask.contains(primary) {
                    return Some((primary, look + 1));
                }
                let alt = V2Action::from_tile_family(
                    t,
                    match (!*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    },
                );
                if mask.contains(alt) {
                    return Some((alt, look + 1));
                }
            }
            None
        }
        MjaiEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_tile(pai).ok()?;
            let primary = V2Action::from_tile_family(
                t,
                match (*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::Tedashi,
                    (false, true) => V2TileFamily::TedashiRed,
                    (true, false) => V2TileFamily::Tsumogiri,
                    (true, true) => V2TileFamily::TsumogiriRed,
                },
            );
            if mask.contains(primary) {
                return Some((primary, 1));
            }
            // Fallback for post-meld discard or sole-copy drawn tile flag discrepancies
            let alt = V2Action::from_tile_family(
                t,
                match (!*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::Tedashi,
                    (false, true) => V2TileFamily::TedashiRed,
                    (true, false) => V2TileFamily::Tsumogiri,
                    (true, true) => V2TileFamily::TsumogiriRed,
                },
            );
            if mask.contains(alt) {
                return Some((alt, 1));
            }
            None
        }
        MjaiEvent::Ankan {
            actor: a, consumed, ..
        } if *a == actor => {
            let (t, _) = parse_known_tile(&consumed[0]).ok()?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), 1))
        }
        MjaiEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_tile(pai).ok()?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), 1))
        }
        MjaiEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = if let Some(p_str) = pai {
                parse_known_tile(p_str).ok()?.0
            } else {
                ks.players[actor as usize].last_drawn?.0
            };
            Some((V2Action::from_tile_family(t, V2TileFamily::Tsumo), 1))
        }
        MjaiEvent::Kita { actor: a, .. } if *a == actor => Some((V2Action::KITA, 1)),
        MjaiEvent::Ryukyoku { .. } => Some((V2Action::KYUUSHU, 1)),
        _ => None,
    }
}

fn resolve_claim_window_v2_actions(
    ks: &KyokuState,
    discarder: u8,
    ct: Tile34,
    body: &[MjaiEvent],
    start_cursor: usize,
) -> Option<([V2Action; 4], usize)> {
    let mut choices = [V2Action::PASS; 4];
    let mut cur = start_cursor;
    while cur < body.len()
        && matches!(
            body[cur],
            MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. } | MjaiEvent::None
        )
    {
        cur += 1;
    }
    if cur >= body.len() {
        return Some((choices, cur));
    }

    match &body[cur] {
        MjaiEvent::Hora { target, .. } if *target == discarder => {
            while cur < body.len() {
                match &body[cur] {
                    MjaiEvent::Hora { actor, target, .. } if *target == discarder => {
                        choices[(*actor as usize) & 3] =
                            V2Action::from_tile_family(ct, V2TileFamily::Ron);
                        cur += 1;
                    }
                    MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. } | MjaiEvent::None => {
                        cur += 1;
                    }
                    _ => break,
                }
            }
            Some((choices, cur))
        }
        MjaiEvent::Ryukyoku { reason, .. } => {
            let ron_act = V2Action::from_tile_family(ct, V2TileFamily::Ron);
            let p_u8 = ks.rules.active_players() as u8;
            let ron_capable: Vec<u8> = (0..p_u8)
                .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_act))
                .collect();
            if reason.as_deref() == Some("sanchahou")
                || (ron_capable.len() == 3 && ks.live_remaining > 0)
            {
                for s in ron_capable {
                    choices[s as usize] = ron_act;
                }
            }
            Some((choices, cur + 1))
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
            Some((choices, cur + 1))
        }
        MjaiEvent::Daiminkan { actor, .. } => {
            choices[(*actor as usize) & 3] = V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            Some((choices, cur + 1))
        }
        MjaiEvent::Chi {
            actor, consumed, ..
        } => {
            let (p1, a1) = parse_known_tile(&consumed[0]).ok()?;
            let (p2, a2) = parse_known_tile(&consumed[1]).ok()?;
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
            Some((choices, cur + 1))
        }
        MjaiEvent::Tsumo { .. } => {
            // Nobody claimed; leave `cur` at `Tsumo` for the upcoming `SelfTurn`.
            Some((choices, cur))
        }
        _ => None,
    }
}

// ============================================================================
// Empirical-Bayes Player Ranking, Recency Weighting, and `.jv2shard` Packer
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2ShardPackConfig {
    /// Input `.zip` archives, `.mjson(.gz)` files, or directories containing them.
    pub input_paths: Vec<PathBuf>,
    pub train_out_dir: PathBuf,
    pub val_out_dir: PathBuf,
    pub games_per_shard: usize,
    pub require_tenhou_phoenix: bool,
    pub min_year: Option<u16>,
    /// Games with `year > max_train_year` (e.g. `2026` when `max_train_year = Some(2025)`) go strictly into `val_out_dir`.
    pub max_train_year: Option<u16>,
    /// Fallback random validation split ratio if `0` games fall above `max_train_year`.
    pub fallback_val_ratio: f32,
    /// Optional cap on total verified games (`0` = pack all games).
    pub max_games: usize,
    pub rules: RulesetConfig,
    pub seed: u64,
}

impl Default for V2ShardPackConfig {
    fn default() -> Self {
        Self {
            input_paths: Vec::new(),
            train_out_dir: PathBuf::from("shards_v2/train"),
            val_out_dir: PathBuf::from("shards_v2/val"),
            games_per_shard: 16_384,
            require_tenhou_phoenix: true,
            min_year: None,
            max_train_year: Some(2025),
            fallback_val_ratio: 0.02,
            max_games: 0,
            rules: RulesetConfig::tenhou_hanchan(),
            seed: 20261219,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlayerEbSummary {
    pub name: String,
    pub games: usize,
    pub raw_pt_7d: f32,
    pub eb_pt_7d: f32,
    pub w_player: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct V2ShardPackReport {
    pub elapsed_sec: f64,
    pub candidates_scanned: usize,
    pub filtered_by_meta: usize,
    pub skipped_incomplete_or_afk: usize,
    pub single_afk_kyokus_masked: usize,
    pub train_games: usize,
    pub train_kyokus: usize,
    pub val_games: usize,
    pub val_kyokus: usize,
    pub unique_named_players: usize,
    pub modern_elite_train_games: usize,
    pub train_shards_written: usize,
    pub val_shards_written: usize,
    pub top_players_by_eb_pt: Vec<PlayerEbSummary>,
}

#[inline]
pub fn is_placeholder_player(name: &str) -> bool {
    let t = name.trim();
    t.is_empty() || t == "NoName" || t.starts_with("EXAMPLE")
}

#[inline]
pub fn era_recency_weight(year: u16) -> f32 {
    match year {
        2022..=u16::MAX => 1.00,
        2019..=2021 => 0.85,
        2015..=2018 => 0.60,
        _ => 0.35,
    }
}

#[inline]
pub fn player_eb_skill_weight(eb_pt_7d: f32) -> f32 {
    if eb_pt_7d >= 3.5 {
        2.00
    } else if eb_pt_7d >= 1.5 {
        1.55
    } else if eb_pt_7d >= 0.3 {
        1.20
    } else if eb_pt_7d >= -1.2 {
        0.90
    } else {
        0.25
    }
}

/// Compute Tenhou final placements (`0..num_players`) using Tenhou `InitialSeatOrder` tie-breaking,
/// Strictly excluding dummy seat `3` in 3-player Sanma (`ranks[3] = 3`).
#[inline]
pub fn compute_tenhou_final_ranks_for_players(
    final_scores: [i32; 4],
    final_kyotaku: u8,
    num_players: u8,
) -> [u8; 4] {
    let _ = final_kyotaku;
    if num_players == 3 {
        let mut order = [0usize, 1, 2];
        order.sort_by(|&a, &b| {
            final_scores[b]
                .cmp(&final_scores[a])
                .then_with(|| a.cmp(&b))
        });
        let mut ranks = [3u8; 4];
        for (rk, &seat) in order.iter().enumerate() {
            ranks[seat] = rk as u8;
        }
        ranks
    } else {
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| {
            final_scores[b]
                .cmp(&final_scores[a])
                .then_with(|| a.cmp(&b))
        });
        let mut ranks = [0u8; 4];
        for (rk, &seat) in order.iter().enumerate() {
            ranks[seat] = rk as u8;
        }
        ranks
    }
}

/// Compute Tenhou 4-player final placements `0..4` (`0` = 1st, `3` = 4th) using Tenhou `InitialSeatOrder` tie-breaking.
#[inline]
pub fn compute_tenhou_final_ranks(final_scores: [i32; 4], final_kyotaku: u8) -> [u8; 4] {
    compute_tenhou_final_ranks_for_players(final_scores, final_kyotaku, 4)
}

/// Clean, verify, compute Empirical-Bayes player skill & era weights, shuffle globally across years,
/// and pack Tenhou `.zip` / `.mjson(.gz)` logs into compact `.jv2shard` train/val shards.
pub fn pack_tenhou_to_v2_shards(cfg: &V2ShardPackConfig) -> Result<V2ShardPackReport> {
    let t0 = std::time::Instant::now();
    let zip_files = discover_zip_archives(&cfg.input_paths)?;
    let filtered_meta = AtomicUsize::new(0);
    let scanned = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);

    let mut all_clean: Vec<UnweightedCleanGame> = Vec::new();

    let is_sanma = cfg.rules.is_sanma();
    let p_cnt = cfg.rules.active_players();

    if !zip_files.is_empty() {
        eprintln!(
            "[make-v2-shards] discovered {} .zip archives; scanning & verifying via Rayon...",
            zip_files.len()
        );
        // Process newest `.zip` archives first when `max_games > 0` so modern games are prioritized.
        let mut ordered_zips = zip_files;
        ordered_zips.sort_by(|a, b| b.cmp(a));

        for zp in &ordered_zips {
            if cfg.max_games > 0 && all_clean.len() >= cfg.max_games {
                break;
            }
            let mut entries = list_filtered_zip_entries(
                zp,
                is_sanma,
                cfg.require_tenhou_phoenix,
                cfg.min_year,
                None,
                &filtered_meta,
            )?;
            if cfg.max_games > 0 {
                let rem = cfg.max_games.saturating_sub(all_clean.len());
                if entries.len() > rem * 2 {
                    entries.truncate(rem * 2);
                }
            }
            let zip_t0 = std::time::Instant::now();
            let parsed_batch: Vec<UnweightedCleanGame> = entries
                .par_iter()
                .map_init(
                    || File::open(zp).ok(),
                    |file_opt, entry| {
                        scanned.fetch_add(1, Ordering::Relaxed);
                        let f = file_opt.as_mut()?;
                        let text = read_zip_entry_text(f, entry).ok()?;
                        match parse_and_verify_mjson_for_v2(&text, entry.year, cfg.rules) {
                            Ok(Some(g)) => Some(g),
                            _ => {
                                skipped.fetch_add(1, Ordering::Relaxed);
                                None
                            }
                        }
                    },
                )
                .flatten()
                .collect();
            let got = parsed_batch.len();
            all_clean.extend(parsed_batch);
            if cfg.max_games > 0 && all_clean.len() > cfg.max_games {
                all_clean.truncate(cfg.max_games);
            }
            eprintln!(
                "[make-v2-shards] {} -> {:>7} clean games ({:.1}s, cumulative={})",
                zp.file_name().and_then(|s| s.to_str()).unwrap_or("zip"),
                got,
                zip_t0.elapsed().as_secs_f64(),
                all_clean.len()
            );
        }
    } else {
        let mut files = collect_mjson_candidates(&cfg.input_paths)?;
        files.sort_by(|a, b| b.cmp(a));
        let mut kept_files = Vec::with_capacity(files.len());
        for p in files {
            let meta = parse_tenhou_filename(&p);
            let yr = meta.map_or(2024, |m| m.year);
            if let Some(min_y) = cfg.min_year
                && yr < min_y
            {
                filtered_meta.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let Some(m) = meta
                && m.is_four_player != !is_sanma
            {
                filtered_meta.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if cfg.require_tenhou_phoenix
                && let Some(m) = meta
                && !(m.is_four_player == !is_sanma
                    && m.is_phoenix
                    && m.is_hanchan
                    && m.has_aka
                    && m.has_kuitan)
            {
                filtered_meta.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            kept_files.push((p, yr));
            if cfg.max_games > 0 && kept_files.len() >= cfg.max_games * 2 {
                break;
            }
        }
        let parsed_batch: Vec<UnweightedCleanGame> = kept_files
            .par_iter()
            .filter_map(|(p, yr)| {
                scanned.fetch_add(1, Ordering::Relaxed);
                let mut rdr = open_mjai_reader(p).ok()?;
                let mut s = String::new();
                rdr.read_to_string(&mut s).ok()?;
                match parse_and_verify_mjson_for_v2(&s, *yr, cfg.rules) {
                    Ok(Some(g)) => Some(g),
                    _ => {
                        skipped.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                }
            })
            .collect();
        all_clean.extend(parsed_batch);
        if cfg.max_games > 0 && all_clean.len() > cfg.max_games {
            all_clean.truncate(cfg.max_games);
        }
    }

    if all_clean.is_empty() {
        bail!("0 valid complete games found in {:?}", cfg.input_paths);
    }

    // Split train vs held-out chronological validation (`year > max_train_year`, e.g. `2026`).
    let mut train_raw = Vec::new();
    let mut val_raw = Vec::new();
    for g in all_clean {
        if let Some(max_ty) = cfg.max_train_year
            && g.game.year > max_ty
        {
            val_raw.push(g);
        } else {
            train_raw.push(g);
        }
    }

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    train_raw.shuffle(&mut rng);
    if val_raw.is_empty() && cfg.fallback_val_ratio > 0.0 && train_raw.len() >= 10 {
        let n_val = ((train_raw.len() as f32) * cfg.fallback_val_ratio)
            .round()
            .max(1.0) as usize;
        let split_at = train_raw.len().saturating_sub(n_val).max(1);
        val_raw = train_raw.split_off(split_at);
    }

    // Accumulate Empirical-Bayes player 7-dan net points strictly on `train_raw` (zero val leakage).
    let pt_table = if is_sanma {
        &TENHOU_SANMA_7DAN_PTS
    } else {
        &TENHOU_7DAN_PTS
    };
    let mut player_stats: HashMap<String, (usize, f64)> = HashMap::new();
    for ug in &train_raw {
        let ranks = compute_tenhou_final_ranks_for_players(
            ug.game.final_scores,
            ug.game.final_kyotaku,
            cfg.rules.num_players,
        );
        for s in 0..p_cnt {
            let name = &ug.player_names[s];
            if is_placeholder_player(name) {
                continue;
            }
            let entry = player_stats.entry(name.clone()).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += pt_table[ranks[s] as usize];
        }
    }

    let lookup_eb_and_w = |name: &str, year: u16| -> (i16, u16) {
        let w_era = era_recency_weight(year);
        if is_placeholder_player(name) {
            let wm = (0.75 * w_era * 1000.0).round().clamp(1.0, 50_000.0) as u16;
            return (0, wm);
        }
        if let Some(&(n_games, sum_pt)) = player_stats.get(name) {
            let eb_pt = (sum_pt / ((n_games as f64) + EB_PRIOR_GAMES)) as f32;
            let w_pl = player_eb_skill_weight(eb_pt);
            let wm = (w_pl * w_era * 1000.0).round().clamp(1.0, 50_000.0) as u16;
            let ebc = (eb_pt * 100.0).round().clamp(-30_000.0, 30_000.0) as i16;
            (ebc, wm)
        } else {
            let wm = (0.90 * w_era * 1000.0).round().clamp(1.0, 50_000.0) as u16;
            (0, wm)
        }
    };

    let mut single_afk_masked = 0usize;
    let mut modern_elite_train_games = 0usize;
    let mut train_games_vec = Vec::with_capacity(train_raw.len());
    let mut train_kyokus = 0usize;

    for mut ug in train_raw {
        single_afk_masked += ug.afk_kyokus_masked;
        train_kyokus += ug.game.kyokus.len();
        let mut any_elite = false;
        for s in 0..p_cnt {
            let (ebc, wm) = lookup_eb_and_w(&ug.player_names[s], ug.game.year);
            ug.game.seat_eb_pt_centi[s] = ebc;
            ug.game.seat_w_sl_milli[s] = wm;
            if ug.game.year >= 2019 && ebc >= 100 {
                any_elite = true;
            }
        }
        if is_sanma {
            ug.game.seat_eb_pt_centi[3] = 0;
            ug.game.seat_w_sl_milli[3] = 0;
            ug.game.seat_valid_kyoku_mask[3] = 0;
        }
        if any_elite {
            modern_elite_train_games += 1;
        }
        train_games_vec.push(ug.game);
    }

    let mut val_games_vec = Vec::with_capacity(val_raw.len());
    let mut val_kyokus = 0usize;
    for mut ug in val_raw {
        single_afk_masked += ug.afk_kyokus_masked;
        val_kyokus += ug.game.kyokus.len();
        for s in 0..p_cnt {
            // Validation uses uniform weight `1.0` on all valid non-AFK seats for unbiased `2026` CE evaluation.
            let (ebc, _) = lookup_eb_and_w(&ug.player_names[s], ug.game.year);
            ug.game.seat_eb_pt_centi[s] = ebc;
            ug.game.seat_w_sl_milli[s] = 1000;
        }
        if is_sanma {
            ug.game.seat_eb_pt_centi[3] = 0;
            ug.game.seat_w_sl_milli[3] = 0;
            ug.game.seat_valid_kyoku_mask[3] = 0;
        }
        val_games_vec.push(ug.game);
    }

    let gps = cfg.games_per_shard.max(1);
    std::fs::create_dir_all(&cfg.train_out_dir)?;
    let train_chunks: Vec<(usize, &[V2CompactGame])> =
        train_games_vec.chunks(gps).enumerate().collect();
    train_chunks.par_iter().try_for_each(|&(idx, slice)| {
        let p = cfg.train_out_dir.join(format!("train_{idx:05}.jv2shard"));
        write_v2_shard_file(&p, slice)
    })?;
    let train_shards_written = train_chunks.len();

    let mut val_shards_written = 0usize;
    if !val_games_vec.is_empty() {
        std::fs::create_dir_all(&cfg.val_out_dir)?;
        let val_chunks: Vec<(usize, &[V2CompactGame])> = val_games_vec
            .chunks(gps.clamp(1, 4_096))
            .enumerate()
            .collect();
        val_chunks.par_iter().try_for_each(|&(idx, slice)| {
            let p = cfg.val_out_dir.join(format!("val_{idx:05}.jv2shard"));
            write_v2_shard_file(&p, slice)
        })?;
        val_shards_written = val_chunks.len();
    }

    let mut ranked_players: Vec<PlayerEbSummary> = player_stats
        .iter()
        .map(|(name, &(n_games, sum_pt))| {
            let raw_pt = (sum_pt / (n_games.max(1) as f64)) as f32;
            let eb_pt = (sum_pt / ((n_games as f64) + EB_PRIOR_GAMES)) as f32;
            PlayerEbSummary {
                name: name.clone(),
                games: n_games,
                raw_pt_7d: raw_pt,
                eb_pt_7d: eb_pt,
                w_player: player_eb_skill_weight(eb_pt),
            }
        })
        .collect();
    ranked_players.sort_by(|a, b| b.eb_pt_7d.total_cmp(&a.eb_pt_7d));
    ranked_players.truncate(30);

    let report = V2ShardPackReport {
        elapsed_sec: t0.elapsed().as_secs_f64(),
        candidates_scanned: scanned.load(Ordering::Relaxed),
        filtered_by_meta: filtered_meta.load(Ordering::Relaxed),
        skipped_incomplete_or_afk: skipped.load(Ordering::Relaxed),
        single_afk_kyokus_masked: single_afk_masked,
        train_games: train_games_vec.len(),
        train_kyokus,
        val_games: val_games_vec.len(),
        val_kyokus,
        unique_named_players: player_stats.len(),
        modern_elite_train_games,
        train_shards_written,
        val_shards_written,
        top_players_by_eb_pt: ranked_players,
    };

    if let Some(root_parent) = cfg.train_out_dir.parent() {
        let rep_path = root_parent.join("v2_cleaning_report.json");
        let _ = std::fs::write(&rep_path, serde_json::to_string_pretty(&report)?);
    }

    Ok(report)
}

// ============================================================================
// Single-Seat O(1) Compact Kyoku -> `V2KyokuRecord` Reconstructor & `$S_3$` Permuter
// ============================================================================

/// Permute a `684`-dim [`V2Action`] under `$S_3$` suit permutation `suit_perm` (`old_suit -> new_suit`).
#[inline]
pub fn permute_v2_action_s3(act: V2Action, suit_perm: &[usize; 3]) -> V2Action {
    let idx = act.index();
    if idx < 680 {
        let tile = idx / 20;
        let fam = idx % 20;
        if tile < 27 {
            let new_tile = permute_tile34(tile, *suit_perm);
            return V2Action((new_tile * 20 + fam) as u16);
        }
    }
    act
}

/// Permute a `684`-bit [`janri_core::V2LegalMask`] under `$S_3$` suit permutation `suit_perm`.
#[inline]
pub fn permute_v2_legal_mask_s3(
    mask: janri_core::V2LegalMask,
    suit_perm: &[usize; 3],
) -> janri_core::V2LegalMask {
    if *suit_perm == [0, 1, 2] {
        return mask;
    }
    let mut out = janri_core::V2LegalMask::EMPTY;
    for a in mask.iter() {
        out.set(permute_v2_action_s3(a, suit_perm));
    }
    out
}

/// Reconstruct one `(V2KyokuRecord, w_sl)` for `hero_seat` in `O(1)` directly from `game.kyokus[kyoku_i]`
/// (encoding `V2EntityObs` Only on frames emitted to `hero_seat`, then applying `suit_perm` in O(1)).
pub fn replay_v2_compact_kyoku_for_seat(
    game: &V2CompactGame,
    kyoku_i: usize,
    hero_seat: u8,
    rules: RulesetConfig,
    alpha: f32,
    suit_perm: &[usize; 3],
    game_id: u64,
) -> Option<(V2KyokuRecord, f32)> {
    let ky = game.kyokus.get(kyoku_i)?;
    let hero = (hero_seat as usize) & 3;
    if hero >= rules.active_players() || !game.is_seat_kyoku_valid(hero_seat, kyoku_i) {
        return None;
    }
    let w_sl = game.seat_w_sl(hero_seat);
    if w_sl <= 0.0 {
        return None;
    }

    let mut tiles136 = [Tile136(0); 136];
    for (dst, &b) in tiles136.iter_mut().zip(ky.wall_tiles.iter()) {
        *dst = Tile136(b);
    }
    let wall = Wall::from_tiles_for_players(tiles136, rules.num_players);
    let mut ks = KyokuState::new_with_wall(
        rules,
        ky.round_wind,
        ky.kyoku_idx,
        ky.honba,
        ky.kyotaku,
        ky.start_scores,
        wall,
    );
    ks.table_history = ky.pre_table_history;
    let start_table_obs = encode_table_obs(
        &rules,
        ky.round_wind,
        ky.kyoku_idx,
        ky.honba,
        ky.kyotaku,
        ky.start_scores,
        hero_seat,
    );

    let mut stepper = V2TableStepper::new_all_v2(&ks);
    let mut act_cursor = 0usize;
    let mut frames = Vec::with_capacity(64);
    let do_perm = *suit_perm != [0, 1, 2];

    while ks.phase != DecisionPhase::Finished {
        let pending = stepper.pending_v2_frames_mask();
        if pending == 0 {
            return None;
        }
        let is_dm_noop = stepper.is_awaiting_daiminkan_noop();
        let mut tick_actions: [Option<V2Action>; 4] = [None; 4];
        let mut tick_masks: [Option<janri_core::V2LegalMask>; 4] = [None; 4];
        let mut chosen_prios = [0u8; 4];
        let mut hero_pushed_this_tick = false;

        for s in 0..4u8 {
            if !stepper.has_pending_v2_frame(s) {
                continue;
            }
            let mask = stepper.pending_v2_legal_mask(&ks, s);
            let is_forced = mask.is_forced();
            let chosen = if is_forced {
                mask.first_action()?
            } else {
                let raw_id = *ky.active_actions.get(act_cursor)?;
                act_cursor += 1;
                let a = V2Action(raw_id);
                if !mask.contains(a) {
                    return None;
                }
                a
            };
            tick_actions[s as usize] = Some(chosen);
            tick_masks[s as usize] = Some(mask);
            chosen_prios[s as usize] = janri_core::v2_action_claim_priority(chosen);

            if s == hero_seat {
                let p_cnt = rules.active_players();
                let pub_dead = compute_public_dead_counts(&ks);
                let hero_dp = compute_private_distances_public_capped(
                    &ks.players[hero].hand.counts,
                    &ks.players[hero].melds,
                    &pub_dead,
                    ks.seat_wind(hero_seat),
                    ks.round_wind,
                );
                let mut obs = V2EntityObs::default();
                let cond = janri_core::V2RewardCond::from_rules(&rules);
                encode_v2_entity_obs_with_dp_into(
                    &ks,
                    hero_seat,
                    cond,
                    alpha,
                    is_dm_noop,
                    Some(&hero_dp),
                    &mut obs,
                );
                let view = V2OracleHandsView::from_kyoku_with_dead_counts(&ks, hero_seat, pub_dead);
                let mut ora = if p_cnt == 3 {
                    let s1 = (hero + 1) % 3;
                    let s2 = (hero + 2) % 3;
                    let d0 = compute_private_distances_public_capped(
                        &ks.players[s1].hand.counts,
                        &ks.players[s1].melds,
                        &pub_dead,
                        ks.seat_wind(s1 as u8),
                        ks.round_wind,
                    );
                    let d1 = compute_private_distances_public_capped(
                        &ks.players[s2].hand.counts,
                        &ks.players[s2].melds,
                        &pub_dead,
                        ks.seat_wind(s2 as u8),
                        ks.round_wind,
                    );
                    V2OracleObs::encode_with_dp(view, &[&d0, &d1])
                } else {
                    let s1 = (hero + 1) % 4;
                    let s2 = (hero + 2) % 4;
                    let s3 = (hero + 3) % 4;
                    let d0 = compute_private_distances_public_capped(
                        &ks.players[s1].hand.counts,
                        &ks.players[s1].melds,
                        &pub_dead,
                        ks.seat_wind(s1 as u8),
                        ks.round_wind,
                    );
                    let d1 = compute_private_distances_public_capped(
                        &ks.players[s2].hand.counts,
                        &ks.players[s2].melds,
                        &pub_dead,
                        ks.seat_wind(s2 as u8),
                        ks.round_wind,
                    );
                    let d2 = compute_private_distances_public_capped(
                        &ks.players[s3].hand.counts,
                        &ks.players[s3].melds,
                        &pub_dead,
                        ks.seat_wind(s3 as u8),
                        ks.round_wind,
                    );
                    V2OracleObs::encode_with_dp(view, &[&d0, &d1, &d2])
                };
                let (mut aw, mut ao, mut ad) = extract_v2_aux_targets(&ks, hero_seat);
                let mut f_mask = mask;
                let mut f_act = chosen;
                if do_perm {
                    obs = permute_v2_entity_obs_s3(&obs, suit_perm);
                    ora = permute_v2_oracle_obs_s3(&ora, *suit_perm);
                    aw = permute_aux_tile3_s3(&aw, suit_perm);
                    ao = permute_aux_tile3_s3(&ao, suit_perm);
                    ad = permute_aux_tile3_s3(&ad, suit_perm);
                    f_mask = permute_v2_legal_mask_s3(mask, suit_perm);
                    f_act = permute_v2_action_s3(chosen, suit_perm);
                }
                frames.push(V2FrameRecord {
                    obs,
                    ora_obs: Some(Box::new(ora)),
                    legal_mask: f_mask,
                    executed_action: f_act,
                    is_forced,
                    actor_overridden: false,
                    worker_old_log_prob: 0.0,
                    aux_wait: aw,
                    aux_own: ao,
                    aux_danger: ad,
                });
                hero_pushed_this_tick = true;
            }
        }

        if hero_pushed_this_tick && !is_dm_noop && matches!(ks.phase, DecisionPhase::Claim { .. }) {
            let overridden = janri_core::compute_v2_claim_overridden_seats(
                &ks,
                &tick_masks,
                &chosen_prios,
                false,
            );
            if overridden[hero]
                && let Some(last_fr) = frames.last_mut()
            {
                last_fr.actor_overridden = true;
            }
        }

        if apply_stepper_tick_actions(&mut stepper, &mut ks, &tick_actions, &[None; 4]).is_err() {
            return None;
        }
    }

    if frames.is_empty() {
        return None;
    }
    let outcome = ks.outcome.as_ref()?;
    let ending_class = classify_v2_kyoku_ending(outcome, hero_seat);
    let cond = janri_core::V2RewardCond::from_rules(&rules);
    let term_v5_all =
        janri_arena::compute_terminal_v5(&rules, game.final_scores, game.final_kyotaku);
    let rel_g20 =
        janri_arena::rotate_abs_g20_to_rel(&term_v5_all, hero_seat, rules.active_players());

    Some((
        V2KyokuRecord {
            game_id,
            seat: hero_seat,
            kyoku_seq: kyoku_i as u16,
            alpha,
            rank_weights: rules.rank_weights,
            cond,
            start_table_obs,
            post_kyoku_table_obs_4seat: None,
            terminal_v5: rel_g20[0],
            terminal_g20_rel: rel_g20,
            ending_class,
            frames,
        },
        w_sl,
    ))
}

// ============================================================================
// Multi-Shard 1-Seat-Per-Kyoku Background Streaming Prefetcher (`< 1.5 GB` RAM)
// ============================================================================

#[derive(Clone)]
struct QueuedKyokuTask {
    game: Arc<V2CompactGame>,
    kyoku_i: u16,
    seat: u8,
    is_modern_elite: bool,
    game_uid: u64,
}

/// Decoded sequence + skill weight ready for micro-batch packing.
pub struct SampledV2SlKyoku {
    pub record: V2KyokuRecord,
    pub w_sl: f32,
}

/// Dynamic regime controller shared with the background prefetcher thread so Phase 1 -> Phase 2
/// (`70%` modern high-EV `2019+` `eb_pt >= +1.0` + `30%` broad anti-forgetting) switches seamlessly.
pub struct V2SlStreamControl {
    elite_mix_milli: AtomicUsize,
    shard_reads: AtomicUsize,
    stop_flag: AtomicBool,
}

impl V2SlStreamControl {
    pub fn new(initial_elite_mix: f32) -> Arc<Self> {
        Arc::new(Self {
            elite_mix_milli: AtomicUsize::new(
                (initial_elite_mix.clamp(0.0, 1.0) * 1000.0) as usize,
            ),
            shard_reads: AtomicUsize::new(0),
            stop_flag: AtomicBool::new(false),
        })
    }

    pub fn set_elite_mix(&self, prob: f32) {
        self.elite_mix_milli
            .store((prob.clamp(0.0, 1.0) * 1000.0) as usize, Ordering::Relaxed);
    }

    #[inline]
    pub fn elite_mix(&self) -> f32 {
        (self.elite_mix_milli.load(Ordering::Relaxed) as f32) * 0.001
    }

    #[inline]
    pub fn shard_reads(&self) -> usize {
        self.shard_reads.load(Ordering::Relaxed)
    }
}

pub struct StreamingV2KyokuSampler {
    rx: Receiver<Result<Vec<SampledV2SlKyoku>>>,
    ctrl: Arc<V2SlStreamControl>,
    worker: Option<JoinHandle<()>>,
    num_shards: usize,
}

impl StreamingV2KyokuSampler {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        shard_paths: &[PathBuf],
        macro_batch_kyokus: usize,
        rules: RulesetConfig,
        suit_augment: bool,
        alpha_min: f32,
        alpha_max: f32,
        elite_min_year: u16,
        elite_min_eb_pt: f32,
        initial_elite_mix: f32,
        seed: u64,
    ) -> Result<Self> {
        let files = discover_v2_shard_files(shard_paths)?;
        if files.is_empty() {
            bail!("no .jv2shard files found in {shard_paths:?}");
        }
        let num_shards = files.len();
        let ctrl = V2SlStreamControl::new(initial_elite_mix);
        let ctrl_bg = Arc::clone(&ctrl);
        let (tx, rx) = bounded::<Result<Vec<SampledV2SlKyoku>>>(2);
        let batch_n = macro_batch_kyokus.max(1);
        let elite_eb_centi = (elite_min_eb_pt * 100.0).round() as i16;

        let handle = thread::Builder::new()
            .name("v2-shard-prefetcher".to_string())
            .spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x517C_C1B7_2722_0A95);
                let mut file_order: Vec<usize> = (0..files.len()).collect();
                file_order.shuffle(&mut rng);
                let mut file_cursor = 0usize;
                let mut broad_pool: Vec<QueuedKyokuTask> = Vec::with_capacity(24_576);
                let mut elite_pool: Vec<QueuedKyokuTask> = Vec::with_capacity(16_384);
                let mut next_uid = 1u64;

                let lo_ln = alpha_min.clamp(1e-5, 1.0).ln();
                let hi_ln = alpha_max.clamp(alpha_min.max(1e-5), 1.0).ln();
                let pool_target = 8_192.min((batch_n * 32).max(256));
                const MAX_POOL_CAP: usize = 32_768;
                let max_waves_per_step = files.len().div_ceil(4).max(1);
                let mut elite_added_in_pass = 0usize;
                let mut full_pass_lacks_elite = false;

                while !ctrl_bg.stop_flag.load(Ordering::Relaxed) {
                    let elite_prob = ctrl_bg.elite_mix().clamp(0.0, 1.0);
                    let min_elite_needed = if elite_prob > 0.0 { batch_n + 8 } else { 0 };
                    let mut waves_loaded = 0usize;
                    // Refill disjoint `elite_pool` and non-elite `broad_pool` in parallel 4-shard waves.
                    // If a full pass across `file_order` yielded `< min_elite_needed` elite tasks (e.g. pre-2019
                    // or unrated custom corpus), suppress forced elite-hunting waves once total pool >= `pool_target`
                    // to prevent O(all_shards) disk rescans on every Phase 2 step.
                    while waves_loaded < max_waves_per_step
                        && (broad_pool.len() + elite_pool.len() < pool_target
                            || (min_elite_needed > 0
                                && !full_pass_lacks_elite
                                && elite_pool.len() < min_elite_needed))
                    {
                        waves_loaded += 1;
                        if file_cursor >= file_order.len() {
                            file_order.shuffle(&mut rng);
                            file_cursor = 0;
                            elite_added_in_pass = 0;
                        }
                        let wave = (file_order.len() - file_cursor).clamp(1, 4);
                        let slice = &file_order[file_cursor..file_cursor + wave];
                        ctrl_bg
                            .shard_reads
                            .fetch_add(slice.len(), Ordering::Relaxed);
                        let loaded_res: Result<Vec<Vec<V2CompactGame>>> = slice
                            .par_iter()
                            .map(|&idx| read_v2_shard_file(&files[idx]))
                            .collect();
                        file_cursor += wave;

                        let shard_vecs = match loaded_res {
                            Ok(v) => v,
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        };

                        let mut new_broad = Vec::new();
                        let mut new_elite = Vec::new();
                        for games in shard_vecs {
                            for g in games {
                                let arc_g = Arc::new(g);
                                let uid = next_uid;
                                next_uid = next_uid.wrapping_add(1);
                                // Pick AT MOST 1 valid random seat per kyoku (Horvitz-Thompson anti-memorization)
                                let p_u8 = rules.active_players() as u8;
                                for k_i in 0..arc_g.kyokus.len() {
                                    let mut valid_seats: [u8; 4] = [0; 4];
                                    let mut n_vs = 0usize;
                                    for s in 0..p_u8 {
                                        if arc_g.is_seat_kyoku_valid(s, k_i)
                                            && arc_g.seat_w_sl(s) > 0.0
                                        {
                                            valid_seats[n_vs] = s;
                                            n_vs += 1;
                                        }
                                    }
                                    if n_vs == 0 {
                                        continue;
                                    }
                                    let chosen_s = valid_seats[rng.random_range(0..n_vs)];
                                    let is_el = arc_g.year >= elite_min_year
                                        && arc_g.seat_eb_pt_centi[chosen_s as usize]
                                            >= elite_eb_centi;
                                    let task = QueuedKyokuTask {
                                        game: Arc::clone(&arc_g),
                                        kyoku_i: k_i as u16,
                                        seat: chosen_s,
                                        is_modern_elite: is_el,
                                        game_uid: uid,
                                    };
                                    // Strictly disjoint partition: never push an elite kyoku into both pools.
                                    if is_el {
                                        new_elite.push(task);
                                    } else {
                                        new_broad.push(task);
                                    }
                                }
                            }
                        }
                        if new_broad.is_empty() && new_elite.is_empty() {
                            let _ = tx.send(Err(anyhow::anyhow!(
                                "loaded .jv2shard wave contained 0 valid non-AFK kyokus"
                            )));
                            return;
                        }
                        elite_added_in_pass = elite_added_in_pass.saturating_add(new_elite.len());
                        if min_elite_needed > 0 && elite_added_in_pass >= min_elite_needed {
                            full_pass_lacks_elite = false;
                        } else if file_cursor >= file_order.len() && min_elite_needed > 0 {
                            full_pass_lacks_elite = elite_added_in_pass < min_elite_needed;
                        }
                        new_broad.shuffle(&mut rng);
                        new_elite.shuffle(&mut rng);
                        broad_pool.extend(new_broad);
                        elite_pool.extend(new_elite);
                        if broad_pool.len() > MAX_POOL_CAP {
                            broad_pool.shuffle(&mut rng);
                            broad_pool.truncate(MAX_POOL_CAP);
                        }
                        if elite_pool.len() > MAX_POOL_CAP {
                            elite_pool.shuffle(&mut rng);
                            elite_pool.truncate(MAX_POOL_CAP);
                        }
                    }

                    let n_elite_want = if elite_prob > 0.0 {
                        ((batch_n as f32) * elite_prob).round() as usize
                    } else {
                        0
                    };

                    let suit_perms = suit_permutations_for_players(rules.num_players);
                    let mut specs = Vec::with_capacity(batch_n + 8);
                    for i in 0..(batch_n + 8) {
                        let total_rem = elite_pool.len() + broad_pool.len();
                        if total_rem == 0 {
                            break;
                        }
                        let take_elite = if elite_prob <= 0.0 {
                            // Phase 1 (`elite_mix == 0`): uniform draw across `elite_pool ⊔ broad_pool`
                            // preserves exact natural corpus proportion AND continuously refreshes both pools
                            rng.random_range(0..total_rem) < elite_pool.len()
                        } else if i < batch_n {
                            // Phase 2 (`elite_mix > 0`): exact `n_elite_want : (batch_n - n_elite_want)` ratio
                            (i < n_elite_want && !elite_pool.is_empty()) || broad_pool.is_empty()
                        } else {
                            (rng.random::<f32>() < elite_prob && !elite_pool.is_empty())
                                || broad_pool.is_empty()
                        };
                        let task = if take_elite && !elite_pool.is_empty() {
                            let pick = rng.random_range(0..elite_pool.len());
                            elite_pool.swap_remove(pick)
                        } else {
                            let pick = rng.random_range(0..broad_pool.len());
                            broad_pool.swap_remove(pick)
                        };
                        let _ = task.is_modern_elite;
                        let perm = if suit_augment {
                            suit_perms[rng.random_range(0..suit_perms.len())]
                        } else {
                            [0, 1, 2]
                        };
                        let alpha = if (hi_ln - lo_ln).abs() <= 1e-9 {
                            lo_ln.exp()
                        } else {
                            rng.random_range(lo_ln..=hi_ln).exp()
                        };
                        specs.push((task, perm, alpha));
                    }
                    if elite_prob > 0.0 && specs.len() > 1 {
                        let head_len = batch_n.min(specs.len());
                        specs[..head_len].shuffle(&mut rng);
                    }

                    let mut decoded: Vec<SampledV2SlKyoku> = specs
                        .par_iter()
                        .filter_map(|(t, perm, alpha)| {
                            replay_v2_compact_kyoku_for_seat(
                                &t.game,
                                t.kyoku_i as usize,
                                t.seat,
                                rules,
                                *alpha,
                                perm,
                                t.game_uid,
                            )
                            .map(|(record, w_sl)| SampledV2SlKyoku { record, w_sl })
                        })
                        .collect();
                    decoded.truncate(batch_n);
                    if decoded.is_empty() {
                        continue;
                    }
                    if tx.send(Ok(decoded)).is_err() {
                        break;
                    }
                }
            })
            .context("failed spawning v2-shard-prefetcher thread")?;

        Ok(Self {
            rx,
            ctrl,
            worker: Some(handle),
            num_shards,
        })
    }

    #[inline]
    pub const fn num_shards(&self) -> usize {
        self.num_shards
    }

    #[inline]
    pub fn control(&self) -> &Arc<V2SlStreamControl> {
        &self.ctrl
    }

    pub fn next_macro_batch(&self) -> Result<Vec<SampledV2SlKyoku>> {
        self.rx
            .recv()
            .context("v2-shard-prefetcher terminated unexpectedly")?
    }
}

impl Drop for StreamingV2KyokuSampler {
    fn drop(&mut self) {
        self.ctrl.stop_flag.store(true, Ordering::Relaxed);
        // Drain channel to unblock sender if waiting on bounded(2)
        while self.rx.try_recv().is_ok() {}
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Deterministically load a fixed validation set of `(V2KyokuRecord, w_sl = 1.0)` from `val_shard_paths`
/// (up to `max_val_kyokus`, `1` seat per kyoku, fixed `alpha = 0.003`, identity suit permutation)
/// for low-variance `2026` held-out CE & Top-1 tracking.
pub fn load_fixed_v2_validation_kyokus(
    val_shard_paths: &[PathBuf],
    max_val_kyokus: usize,
    rules: RulesetConfig,
    seed: u64,
) -> Result<Vec<SampledV2SlKyoku>> {
    let files = discover_v2_shard_files(val_shard_paths)?;
    if files.is_empty() {
        bail!("no validation .jv2shard files found in {val_shard_paths:?}");
    }
    let mut all_games = Vec::new();
    for f in &files {
        let mut gs = read_v2_shard_file(f)?;
        all_games.append(&mut gs);
        if all_games.len() * 8 >= max_val_kyokus * 2 {
            break;
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A_F00D_CAFE);
    all_games.shuffle(&mut rng);

    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let mut tasks = Vec::with_capacity(max_val_kyokus);
    for (g_idx, g) in all_games.into_iter().enumerate() {
        let arc_g = Arc::new(g);
        for k_i in 0..arc_g.kyokus.len() {
            if tasks.len() >= max_val_kyokus {
                break;
            }
            let s = ((g_idx + k_i) % p_cnt) as u8;
            let chosen_s = (0..p_u8)
                .map(|off| (s + off) % p_u8)
                .find(|&cand| arc_g.is_seat_kyoku_valid(cand, k_i));
            if let Some(hero) = chosen_s {
                tasks.push((Arc::clone(&arc_g), k_i, hero, (g_idx as u64) + 1));
            }
        }
        if tasks.len() >= max_val_kyokus {
            break;
        }
    }

    let _ = Mutex::new(());
    let out: Vec<SampledV2SlKyoku> = tasks
        .par_iter()
        .filter_map(|(g, k_i, hero, uid)| {
            replay_v2_compact_kyoku_for_seat(
                g,
                *k_i,
                *hero,
                rules,
                V2_DEFAULT_EVAL_ALPHA,
                &[0, 1, 2],
                *uid,
            )
            .map(|(record, _)| SampledV2SlKyoku { record, w_sl: 1.0 })
        })
        .collect();
    Ok(out)
}
