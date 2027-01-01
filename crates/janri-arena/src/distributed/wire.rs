use super::crypto_delta::{gzip_compress_fast, gzip_decompress};
use crate::duplicate::{DuplicateConfig, SingleDuplicateGameResult};
use crate::league::LeagueSamplingSpec;
use crate::runner::{CompactSelfPlayGame, SelfPlayConfig};
use crate::v2_runner::{CompactV2SelfPlayGame, V2SelfPlayConfig};
use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use serde::{Deserialize, Serialize};
use std::io::{Cursor, Write};

const fn default_one_u64() -> u64 {
    1
}

pub const WEIGHT_CHUNK_BYTES: usize = 2 * 1024 * 1024;
pub(super) const BIN_TAG_WEIGHT_CHUNK: u8 = 0x01;
pub(super) const BIN_TAG_SELF_PLAY_BATCH: u8 = 0x02;
pub(super) const BIN_TAG_DUPLICATE_BATCH: u8 = 0x03;
pub(super) const BIN_TAG_V2_SELF_PLAY_BATCH: u8 = 0x04;
pub(super) const WEIGHT_FLAG_CACHE_ON_DISK: u8 = 0x01;
pub(super) const WEIGHT_FLAG_XOR_DELTA: u8 = 0x02;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ActiveJobSpec {
    Idle,
    SelfPlay {
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        #[serde(default = "default_one_u64")]
        max_epoch_lag: u64,
        sp_cfg: SelfPlayConfig,
        learner_key: String,
        ref_anchor_key: Option<String>,
        league_spec: Option<LeagueSamplingSpec>,
    },
    V2SelfPlay {
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        #[serde(default = "default_one_u64")]
        max_epoch_lag: u64,
        v2_sp_cfg: V2SelfPlayConfig,
        learner_key: String,
        league_spec: Option<LeagueSamplingSpec>,
    },
    DuplicateEval {
        job_id: u64,
        dup_cfg: DuplicateConfig,
        challenger_key: String,
        anchor_key: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum WorkerToCoordMsg {
    Hello {
        protocol_version: u32,
        token: String,
        worker_name: String,
        device_info: String,
        num_envs: usize,
        #[serde(default)]
        instance_id: u64,
    },
    Heartbeat {
        active_tables: usize,
        completed_games: u64,
    },
    FetchModel {
        model_key: String,
        #[serde(default)]
        base_model_key: Option<String>,
        #[serde(default)]
        base_model_keys: Vec<String>,
    },
    RequestLease {
        job_id: u64,
        max_items: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum CoordToWorkerMsg {
    Welcome {
        worker_id: u64,
        wire_bf16: bool,
        #[serde(default)]
        revoked_lease_ids: Vec<u64>,
    },
    Reject {
        reason: String,
    },
    JobUpdate {
        job: ActiveJobSpec,
    },
    ModelNotFound {
        model_key: String,
    },
    LeaseGrantSelfPlay {
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        lease_id: u64,
        game_indices: Vec<u32>,
    },
    LeaseGrantDuplicate {
        job_id: u64,
        lease_id: u64,
        wall_set_indices: Vec<u32>,
    },
}

pub(super) fn encode_weight_chunk_frame(
    model_key: &str,
    cache_on_disk: bool,
    is_xor_delta: bool,
    chunk_idx: u32,
    total_chunks: u32,
    total_compressed_len: u64,
    payload: &[u8],
) -> Result<Vec<u8>> {
    let key_bytes = model_key.as_bytes();
    let mut flags = 0u8;
    if cache_on_disk {
        flags |= WEIGHT_FLAG_CACHE_ON_DISK;
    }
    if is_xor_delta {
        flags |= WEIGHT_FLAG_XOR_DELTA;
    }
    let mut buf = Vec::with_capacity(1 + 2 + key_bytes.len() + 1 + 4 + 4 + 8 + payload.len());
    buf.write_u8(BIN_TAG_WEIGHT_CHUNK)?;
    buf.write_u16::<LittleEndian>(key_bytes.len() as u16)?;
    buf.write_all(key_bytes)?;
    buf.write_u8(flags)?;
    buf.write_u32::<LittleEndian>(chunk_idx)?;
    buf.write_u32::<LittleEndian>(total_chunks)?;
    buf.write_u64::<LittleEndian>(total_compressed_len)?;
    buf.write_all(payload)?;
    Ok(buf)
}

#[allow(clippy::type_complexity)]
pub(super) fn decode_weight_chunk_frame(
    frame: &[u8],
) -> Result<(String, bool, bool, u32, u32, u64, &[u8])> {
    let mut cur = Cursor::new(frame);
    let tag = cur.read_u8()?;
    if tag != BIN_TAG_WEIGHT_CHUNK {
        bail!("unexpected binary tag {tag:#x} for weight chunk");
    }
    let key_len = cur.read_u16::<LittleEndian>()? as usize;
    let pos = cur.position() as usize;
    if pos + key_len + 1 + 4 + 4 + 8 > frame.len() {
        bail!("truncated weight chunk header");
    }
    let model_key = std::str::from_utf8(&frame[pos..pos + key_len])
        .context("invalid UTF-8 model_key in weight chunk")?
        .to_string();
    cur.set_position((pos + key_len) as u64);
    let flags = cur.read_u8()?;
    let cache_on_disk = (flags & WEIGHT_FLAG_CACHE_ON_DISK) != 0;
    let is_xor_delta = (flags & WEIGHT_FLAG_XOR_DELTA) != 0;
    let chunk_idx = cur.read_u32::<LittleEndian>()?;
    let total_chunks = cur.read_u32::<LittleEndian>()?;
    let total_compressed_len = cur.read_u64::<LittleEndian>()?;
    let data_pos = cur.position() as usize;
    Ok((
        model_key,
        cache_on_disk,
        is_xor_delta,
        chunk_idx,
        total_chunks,
        total_compressed_len,
        &frame[data_pos..],
    ))
}

pub(super) fn encode_self_play_batch_frame(games: &[CompactSelfPlayGame]) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(games.len() * 8192 + 8);
    raw.write_u32::<LittleEndian>(games.len() as u32)?;
    for g in games {
        g.write_binary(&mut raw)?;
    }
    let gz = gzip_compress_fast(&raw)?;
    let mut frame = Vec::with_capacity(1 + gz.len());
    frame.push(BIN_TAG_SELF_PLAY_BATCH);
    frame.extend_from_slice(&gz);
    Ok(frame)
}

pub(super) fn decode_self_play_batch_frame(frame: &[u8]) -> Result<Vec<CompactSelfPlayGame>> {
    if frame.first().copied() != Some(BIN_TAG_SELF_PLAY_BATCH) {
        bail!("invalid BIN_TAG_SELF_PLAY_BATCH header");
    }
    let raw = gzip_decompress(&frame[1..])?;
    let mut cur = Cursor::new(raw.as_slice());
    let count = cur.read_u32::<LittleEndian>()? as usize;
    if count > 65_536 {
        bail!("self-play batch count {count} exceeds sanity bound");
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(CompactSelfPlayGame::read_binary(&mut cur)?);
    }
    Ok(out)
}

pub(super) fn encode_v2_self_play_batch_frame(games: &[CompactV2SelfPlayGame]) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(games.len() * 2048 + 8);
    raw.write_u32::<LittleEndian>(games.len() as u32)?;
    for g in games {
        g.write_binary(&mut raw)?;
    }
    let gz = gzip_compress_fast(&raw)?;
    let mut frame = Vec::with_capacity(1 + gz.len());
    frame.push(BIN_TAG_V2_SELF_PLAY_BATCH);
    frame.extend_from_slice(&gz);
    Ok(frame)
}

pub(super) fn decode_v2_self_play_batch_frame(frame: &[u8]) -> Result<Vec<CompactV2SelfPlayGame>> {
    if frame.first().copied() != Some(BIN_TAG_V2_SELF_PLAY_BATCH) {
        bail!("invalid BIN_TAG_V2_SELF_PLAY_BATCH header");
    }
    let raw = gzip_decompress(&frame[1..])?;
    let mut cur = Cursor::new(raw.as_slice());
    let count = cur.read_u32::<LittleEndian>()? as usize;
    if count > 65_536 {
        bail!("v2 self-play batch count {count} exceeds sanity bound");
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(CompactV2SelfPlayGame::read_binary(&mut cur)?);
    }
    Ok(out)
}

pub(crate) fn encode_duplicate_batch_frame(
    job_id: u64,
    lease_id: u64,
    items: &[(u32, Vec<SingleDuplicateGameResult>)],
) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(items.len() * 2048 + 32);
    raw.write_u64::<LittleEndian>(job_id)?;
    raw.write_u64::<LittleEndian>(lease_id)?;
    raw.write_u32::<LittleEndian>(items.len() as u32)?;
    for (ws_idx, cluster) in items {
        raw.write_u32::<LittleEndian>(*ws_idx)?;
        for g in cluster {
            g.write_binary(&mut raw)?;
        }
    }
    let gz = gzip_compress_fast(&raw)?;
    let mut frame = Vec::with_capacity(1 + gz.len());
    frame.push(BIN_TAG_DUPLICATE_BATCH);
    frame.extend_from_slice(&gz);
    Ok(frame)
}

/// Decode a `BIN_TAG_DUPLICATE_BATCH` frame when its uncompressed header `job_id` matches
/// `expected_job_id`; returns `Ok(None)` early on stale tail frames from a prior job so
/// a 3-player Sanma tail cluster is never mis-decoded with a 4-player stride.
#[allow(clippy::type_complexity)]
pub(crate) fn decode_duplicate_batch_frame(
    frame: &[u8],
    games_per_ws: usize,
    expected_job_id: u64,
) -> Result<Option<(u64, u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>)>> {
    if frame.first().copied() != Some(BIN_TAG_DUPLICATE_BATCH) {
        bail!("invalid BIN_TAG_DUPLICATE_BATCH header");
    }
    let raw = gzip_decompress(&frame[1..])?;
    let mut cur = Cursor::new(raw.as_slice());
    let job_id = cur.read_u64::<LittleEndian>()?;
    if job_id != expected_job_id {
        return Ok(None);
    }
    let lease_id = cur.read_u64::<LittleEndian>()?;
    let count = cur.read_u32::<LittleEndian>()? as usize;
    if count > 65_536 {
        bail!("duplicate batch count {count} exceeds sanity bound");
    }
    let p_cnt = games_per_ws.clamp(3, 4);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let ws_idx = cur.read_u32::<LittleEndian>()?;
        let mut cluster = Vec::with_capacity(p_cnt);
        for _ in 0..p_cnt {
            cluster.push(SingleDuplicateGameResult::read_binary(&mut cur)?);
        }
        out.push((ws_idx, cluster));
    }
    Ok(Some((job_id, lease_id, out)))
}
