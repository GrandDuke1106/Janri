//! True hot-pluggable WebSocket (`ws://` & `wss://`) distributed multi-GPU Worker pool
//! for online self-play (`train-v2-rnad`, `train-v1-ppo`) and 4-seat symmetric duplicate
//! evaluation (`eval-duplicate`, `soup`, periodic evaluation, and `R-NaD` Magnet gates).
//!
//! Key architectural guarantees:
//! - **Zero external dependencies beyond workspace crates**: Built directly on `tungstenite`
//!   (`ws://` + `rustls` `wss://` for TLS reverse-proxy WAN workers) and `flate2`.
//! - **2 MiB chunked weight streaming + 16-bit byte-plane `XOR` delta + local disk/RAM cache**:
//!   Streams `.safetensors` in `2 MiB` binary WebSocket frames (bypassing single-frame proxy limits),
//!   encodes transient updates as lossless `BF16` High/Low Byte-Plane `XOR` deltas, and caches
//!   immutable league / anchor checkpoints by `SHA-256` content hash in `.janri_worker_cache` so each
//!   historical snapshot is downloaded at most once.
//! - **Compact lossless `FP32` replay packets (`0` Master GPU forward passes)**: Self-play workers
//!   transmit `flate2`-compressed action sequences (`~6-8 KB/game`) plus lossless `FP32` learner
//!   step scalars (`behavior_log_prob`, `v_public_pred`, `v_oracle_pred`, `post_kyoku_table_v_dp`,
//!   and legal-mask `ref_log_probs`). Master multi-core CPU replays the state machine in milliseconds
//!   to reconstruct bit-exact [`StepRecord`]s without touching Master GPU inference.
//! - **Rolling concurrency + `max_lag <= worker_sync_every` zero tail latency + hot-unplug recovery**:
//!   Workers maintain a `--num-envs` rolling table pool with asynchronous low-watermark lease
//!   prefetching. In-flight self-play tables roll seamlessly across up to `worker_sync_every` epochs
//!   (invalidated strictly at Warmup-Unfreeze and Magnet-Promotion generation boundaries), while
//!   disconnected or timed-out workers automatically return uncompleted deterministic seeds back to
//!   the Coordinator queue.

use crate::batcher::BatchClient;
use crate::buffer::PlayerEpisode;
use crate::duplicate::{
    AIVAT_FLUSH_THRESHOLD_TABLES, ActiveDuplicateTable, DuplicateConfig, DuplicateReport,
    MAX_CONCURRENT_DUPLICATE_GAMES, PendingDupDecision, SingleDuplicateGameResult,
    advance_duplicate_table_to_neural, aggregate_duplicate_outcomes, finalize_duplicate_table,
    forward_dup_chunked, init_duplicate_table, play_duplicate_game,
    play_duplicate_v2_or_crossgen_indices, score_aivat_tuple_outputs,
};
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::{
    ActiveSelfPlayTable, CompactLearnerStep, CompactSelfPlayGame, CompletedGameOutcome,
    MAX_CONCURRENT_SELF_PLAY_TABLES, SelfPlayConfig, SelfPlayStats,
    advance_table_to_next_neural_decision, aggregate_self_play_outcomes,
    eval_centered_table_values_4seat, finalize_table_outcome, forward_engine_chunked,
    init_self_play_table, init_self_play_table_from_spec, replay_compact_self_play_game,
    sample_policy_action,
};
use crate::v2_runner::{
    ActiveV2RolloutSlot, CompactV2SelfPlayGame, CompletedV2CompactGameOutcome,
    CompletedV2GameOutcome, MAX_CONCURRENT_V2_SELF_PLAY_TABLES, V2CompactHanchanReplay,
    V2CompactSeatKyoku, V2MultiEngineRingPool, V2PlayerEpisode, V2SelfPlayConfig,
    aggregate_v2_compact_hanchans_stats, aggregate_v2_compact_self_play_outcomes,
    aggregate_v2_self_play_outcomes, replay_compact_v2_self_play_game_compact,
    run_v2_self_play_compact_hanchans_updating_league,
    run_v2_self_play_compact_kyokus_updating_league, run_v2_self_play_games_updating_league,
    step_active_v2_rollout_slots,
};
use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crossbeam_channel::{Receiver, Sender, unbounded};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use janri_core::{Action, DecisionPhase, LegalActionMask, NUM_ACTIONS, RankWeights};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, JanriWeights, ModelGeneration,
    SafetensorsDtype, keep_tensor_fp32_in_bf16_safetensors,
};
use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs, TABLE_OBS_DIM, encode_table_obs};
use parking_lot::{Condvar, Mutex, RwLock};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{Cursor, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tungstenite::client::IntoClientRequest;
use tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};
use tungstenite::http::{HeaderValue, StatusCode};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error as WsError, Message, WebSocket};

pub const DISTRIBUTED_PROTOCOL_VERSION: u32 = 3;

#[derive(Debug)]
struct FatalWorkerAuthError(String);

impl std::fmt::Display for FatalWorkerAuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FatalWorkerAuthError {}
/// `2 MiB` chunk size per WebSocket binary frame (safely below WebSocket reverse-proxy frame caps).
pub const WEIGHT_CHUNK_BYTES: usize = 2 * 1024 * 1024;
const WORKER_THREAD_STACK_BYTES: usize = 16 * 1024 * 1024;

const BIN_TAG_WEIGHT_CHUNK: u8 = 0x01;
const BIN_TAG_SELF_PLAY_BATCH: u8 = 0x02;
const BIN_TAG_DUPLICATE_BATCH: u8 = 0x03;
const BIN_TAG_V2_SELF_PLAY_BATCH: u8 = 0x04;

const WEIGHT_FLAG_CACHE_ON_DISK: u8 = 0x01;
const WEIGHT_FLAG_XOR_DELTA: u8 = 0x02;
const XOR_DELTA_MAGIC: [u8; 8] = *b"JRXD\x01\x00\x00\x00";
const ZZ16_DELTA_MAGIC: [u8; 8] = *b"JRZD\x02\x00\x00\x00";

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let j = i * 4;
            *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("64-byte slice");
            Self::compress_block(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.buf);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

/// Compute lowercase 64-character `SHA-256` hex digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize_hex()
}

/// Compute parallel deterministic `SHA-256` content hash of [`JanriWeights`] (across tensor metadata + IEEE-754 bits).
pub fn hash_janri_weights(weights: &JanriWeights, wire_dtype: SafetensorsDtype) -> String {
    let per_tensor: Vec<[u8; 32]> = weights
        .tensors
        .par_iter()
        .map(|pt| {
            let mut h = Sha256::new();
            h.update(pt.name.as_bytes());
            for &d in &pt.shape {
                h.update(&(d as u64).to_le_bytes());
            }
            match wire_dtype {
                SafetensorsDtype::F32 => {
                    for &v in &pt.data {
                        h.update(&v.to_le_bytes());
                    }
                }
                SafetensorsDtype::BF16 => {
                    if keep_tensor_fp32_in_bf16_safetensors(&pt.name, &pt.shape) {
                        for &v in &pt.data {
                            h.update(&v.to_le_bytes());
                        }
                    } else {
                        for &v in &pt.data {
                            let bits = half::bf16::from_f32(v).to_bits();
                            h.update(&bits.to_le_bytes());
                        }
                    }
                }
            }
            let hex = h.finalize_hex();
            let mut raw = [0u8; 32];
            for i in 0..32 {
                raw[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or(0);
            }
            raw
        })
        .collect();

    let mut root = Sha256::new();
    root.update(weights.config.generation.as_str().as_bytes());
    root.update(&weights.config.v2_arch_version.to_le_bytes());
    root.update(&[u8::from(weights.config.has_oracle_critic)]);
    if weights.config.num_players != 4 {
        root.update(&[weights.config.num_players]);
    }
    root.update(&[match wire_dtype {
        SafetensorsDtype::F32 => 32,
        SafetensorsDtype::BF16 => 16,
    }]);
    for digest in &per_tensor {
        root.update(digest);
    }
    root.finalize_hex()
}

// ============================================================================
// Wire Protocol Messages (JSON control frames + `flate2` binary payload frames)
// ============================================================================

const fn default_one_u64() -> u64 {
    1
}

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
enum WorkerToCoordMsg {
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
enum CoordToWorkerMsg {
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

fn gzip_compress_fast(raw: &[u8]) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 2 + 64), Compression::fast());
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

fn gzip_compress_default(raw: &[u8]) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(
        Vec::with_capacity(raw.len() / 4 + 64),
        Compression::default(),
    );
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

fn gzip_decompress(compressed: &[u8]) -> Result<Vec<u8>> {
    let mut dec = GzDecoder::new(compressed);
    let mut out = Vec::new();
    dec.read_to_end(&mut out)?;
    Ok(out)
}

/// Split a serialized `.safetensors` byte buffer into `(header_with_8b_len_prefix, tensor_data_section)`.
pub fn split_safetensors_header_and_data(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    if bytes.len() < 8 {
        bail!(
            "safetensors buffer too short ({} bytes < 8-byte header length)",
            bytes.len()
        );
    }
    let header_len_u64 = u64::from_le_bytes(bytes[..8].try_into().expect("8-byte slice"));
    let header_len = usize::try_from(header_len_u64).context("safetensors header_len overflow")?;
    let header_end = 8usize
        .checked_add(header_len)
        .context("safetensors header_end overflow")?;
    if header_end > bytes.len() {
        bail!(
            "safetensors header_end ({header_end}) exceeds buffer len ({})",
            bytes.len()
        );
    }
    Ok((&bytes[..header_end], &bytes[header_end..]))
}

/// Encode a lossless 16-bit High/Low Byte-Plane `XOR` delta from `base_bytes` to `new_bytes`
/// (tolerating arbitrary `HashMap` JSON metadata key reordering in the `.safetensors` header)
/// and compress it with `flate2::Compression::default()` (Level 6).
pub fn encode_safetensors_xor_delta_gz(
    base_key: &str,
    base_bytes: &[u8],
    new_bytes: &[u8],
) -> Result<Vec<u8>> {
    let (_base_hdr, base_data) = split_safetensors_header_and_data(base_bytes)?;
    let (new_hdr, new_data) = split_safetensors_header_and_data(new_bytes)?;
    if base_data.len() != new_data.len() {
        bail!(
            "safetensors tensor data section length mismatch: base={} vs new={}",
            base_data.len(),
            new_data.len()
        );
    }
    if !new_data.len().is_multiple_of(2) {
        bail!(
            "safetensors tensor data length ({}) is not 16-bit aligned",
            new_data.len()
        );
    }

    let target_sha256 = sha256_hex(new_bytes);
    let base_key_bytes = base_key.as_bytes();
    let half_n = new_data.len() / 2;

    let mut raw = Vec::with_capacity(
        8 + 2 + base_key_bytes.len() + 64 + 8 + new_hdr.len() + 8 + new_data.len(),
    );
    raw.extend_from_slice(&ZZ16_DELTA_MAGIC);
    raw.write_u16::<LittleEndian>(base_key_bytes.len() as u16)?;
    raw.extend_from_slice(base_key_bytes);
    raw.extend_from_slice(target_sha256.as_bytes());
    raw.write_u64::<LittleEndian>(new_hdr.len() as u64)?;
    raw.extend_from_slice(new_hdr);
    raw.write_u64::<LittleEndian>(new_data.len() as u64)?;

    // ZigZag-encoded `u16::wrapping_sub` High/Low Byte-Plane split:
    // Eliminates power-of-2 mantissa carry avalanches (`0x3F -> 0x40` is `d = +1 -> zz = 2` instead of `0x7F`!)
    // AND maps both positive and negative small RL updates (`|d| <= 127` ULPs) to `hi_byte == 0x00`.
    for (nb, bb) in new_data
        .as_chunks::<2>()
        .0
        .iter()
        .zip(base_data.as_chunks::<2>().0.iter())
    {
        let d = u16::from_le_bytes(*nb).wrapping_sub(u16::from_le_bytes(*bb)) as i16;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        raw.push((zz >> 8) as u8);
    }
    debug_assert_eq!(
        raw.len(),
        8 + 2 + base_key_bytes.len() + 64 + 8 + new_hdr.len() + 8 + half_n
    );
    for (nb, bb) in new_data
        .as_chunks::<2>()
        .0
        .iter()
        .zip(base_data.as_chunks::<2>().0.iter())
    {
        let d = u16::from_le_bytes(*nb).wrapping_sub(u16::from_le_bytes(*bb)) as i16;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        raw.push((zz & 0xFF) as u8);
    }

    gzip_compress_default(&raw)
}

/// Reconstruct bit-exact `.safetensors` bytes from a `flate2`-compressed High/Low Byte-Plane
/// `ZigZag-u16` (or legacy `XOR`) delta stream, verifying full-file `SHA-256` integrity before returning.
pub fn decode_safetensors_xor_delta_gz<'a, F>(
    compressed_gz: &[u8],
    lookup_base: F,
) -> Result<Vec<u8>>
where
    F: FnOnce(&str) -> Option<&'a [u8]>,
{
    let raw = gzip_decompress(compressed_gz)?;
    if raw.len() < 8 {
        bail!("truncated delta magic header");
    }
    let is_zz16 = raw[..8] == ZZ16_DELTA_MAGIC;
    let is_xor_v1 = raw[..8] == XOR_DELTA_MAGIC;
    if !is_zz16 && !is_xor_v1 {
        bail!("invalid delta magic header");
    }
    let mut cur = Cursor::new(raw.as_slice());
    cur.set_position(8);

    let base_key_len = cur.read_u16::<LittleEndian>()? as usize;
    let pos = cur.position() as usize;
    if pos + base_key_len + 64 + 8 > raw.len() {
        bail!("truncated XOR delta metadata header");
    }
    let base_key = std::str::from_utf8(&raw[pos..pos + base_key_len])
        .context("invalid UTF-8 base_key in XOR delta")?;
    let sha_start = pos + base_key_len;
    let expected_sha256 = std::str::from_utf8(&raw[sha_start..sha_start + 64])
        .context("invalid UTF-8 target_sha256 in XOR delta")?;
    cur.set_position((sha_start + 64) as u64);

    let new_hdr_len = cur.read_u64::<LittleEndian>()? as usize;
    let hdr_pos = cur.position() as usize;
    if hdr_pos + new_hdr_len + 8 > raw.len() {
        bail!("truncated new safetensors header in XOR delta");
    }
    let new_hdr = &raw[hdr_pos..hdr_pos + new_hdr_len];
    cur.set_position((hdr_pos + new_hdr_len) as u64);

    let data_len = cur.read_u64::<LittleEndian>()? as usize;
    if !data_len.is_multiple_of(2) {
        bail!("XOR delta data_len ({data_len}) is not 16-bit aligned");
    }
    let planes_pos = cur.position() as usize;
    if planes_pos + data_len != raw.len() {
        bail!(
            "XOR delta payload size mismatch: expected {} bytes of planes, got {}",
            data_len,
            raw.len().saturating_sub(planes_pos)
        );
    }

    let base_bytes = lookup_base(base_key).with_context(|| {
        format!("missing local base safetensors '{base_key}' required to reconstruct XOR delta")
    })?;
    let (_base_hdr, base_data) = split_safetensors_header_and_data(base_bytes)?;
    if base_data.len() != data_len {
        bail!(
            "base safetensors data length ({}) != delta data_len ({data_len})",
            base_data.len()
        );
    }

    let half_n = data_len / 2;
    let hi_plane = &raw[planes_pos..planes_pos + half_n];
    let lo_plane = &raw[planes_pos + half_n..planes_pos + data_len];

    let mut out = Vec::with_capacity(new_hdr_len + data_len);
    out.extend_from_slice(new_hdr);
    if is_zz16 {
        for ((bb, &hi_b), &lo_b) in base_data
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hi_plane.iter())
            .zip(lo_plane.iter())
        {
            let zz = u16::from_le_bytes([lo_b, hi_b]);
            let d = ((zz >> 1) as i16) ^ (-((zz & 1) as i16));
            let rec = u16::from_le_bytes(*bb).wrapping_add(d as u16);
            out.extend_from_slice(&rec.to_le_bytes());
        }
    } else {
        for ((bb, &hi_xor), &lo_xor) in base_data
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hi_plane.iter())
            .zip(lo_plane.iter())
        {
            out.push(bb[0] ^ lo_xor);
            out.push(bb[1] ^ hi_xor);
        }
    }

    let actual_sha256 = sha256_hex(&out);
    if actual_sha256 != expected_sha256 {
        bail!(
            "delta reconstructed SHA-256 mismatch: got {actual_sha256}, expected {expected_sha256}"
        );
    }
    Ok(out)
}

fn encode_weight_chunk_frame(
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
fn decode_weight_chunk_frame(frame: &[u8]) -> Result<(String, bool, bool, u32, u32, u64, &[u8])> {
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

fn encode_self_play_batch_frame(games: &[CompactSelfPlayGame]) -> Result<Vec<u8>> {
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

fn decode_self_play_batch_frame(frame: &[u8]) -> Result<Vec<CompactSelfPlayGame>> {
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

fn encode_v2_self_play_batch_frame(games: &[CompactV2SelfPlayGame]) -> Result<Vec<u8>> {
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

fn decode_v2_self_play_batch_frame(frame: &[u8]) -> Result<Vec<CompactV2SelfPlayGame>> {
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

fn encode_duplicate_batch_frame(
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

#[allow(clippy::type_complexity)]
fn decode_duplicate_batch_frame(
    frame: &[u8],
    games_per_ws: usize,
) -> Result<(u64, u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>)> {
    if frame.first().copied() != Some(BIN_TAG_DUPLICATE_BATCH) {
        bail!("invalid BIN_TAG_DUPLICATE_BATCH header");
    }
    let raw = gzip_decompress(&frame[1..])?;
    let mut cur = Cursor::new(raw.as_slice());
    let job_id = cur.read_u64::<LittleEndian>()?;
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
    Ok((job_id, lease_id, out))
}

// ============================================================================
// Coordinator (`--worker-listen <HOST:PORT>`)
// ============================================================================

/// Configuration for [`WorkerCoordinator`].
#[derive(Clone, Debug)]
pub struct WorkerCoordinatorConfig {
    pub listen_addr: String,
    pub auth_token: Option<String>,
    /// Transmit model weights in `BF16` over the wire (`true` for GPU BF16 runs, cutting WAN traffic 2x;
    /// `false` for lossless `FP32` CPU parity tests).
    pub wire_bf16: bool,
    /// Period (in self-play epochs) between publishing refreshed transient learner weights to remote
    /// Workers (`1` default = every epoch; `> 1` reuses the published learner for `N - 1` intermediate
    /// epochs with `0 MB` traffic while immediately forcing sync on `generation_id` changes).
    pub worker_sync_every: usize,
    /// Dead-worker watchdog timeout (`120s` default so multi-worker WAN weight uploads over home uplinks never false-timeout; uncompleted leases are requeued automatically on expiry).
    pub heartbeat_timeout: Duration,
    /// Whether the Master process also runs local tables alongside connected Workers (`true` default;
    /// can be set to `false` in pure-loopback tests to force 100% execution through remote Workers).
    pub master_participates: bool,
    /// Allow leasing extra `game_idx >= num_games` headroom so rolling Worker pools never stall at epoch
    /// boundaries and roll unfinished games (`lag <= worker_sync_every`) into subsequent epochs (`true` default).
    pub allow_rollover_overshoot: bool,
}

impl Default for WorkerCoordinatorConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:7878".to_string(),
            auth_token: None,
            wire_bf16: true,
            worker_sync_every: 1,
            heartbeat_timeout: Duration::from_secs(120),
            master_participates: true,
            allow_rollover_overshoot: true,
        }
    }
}

struct LazyModelBlob {
    weights: JanriWeights,
    wire_dtype: SafetensorsDtype,
    cache_on_disk: AtomicBool,
    created_epoch_rev: u64,
    last_used_epoch_rev: AtomicU64,
    raw_st: OnceLock<Arc<Vec<u8>>>,
    compressed_gz: OnceLock<Arc<Vec<u8>>>,
    delta_gz_by_base: Mutex<HashMap<String, Arc<Vec<u8>>>>,
}

impl LazyModelBlob {
    #[inline]
    fn touch(&self, epoch_rev: u64) {
        self.last_used_epoch_rev
            .fetch_max(epoch_rev, Ordering::Relaxed);
    }

    fn raw_safetensors_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.raw_st.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = Arc::new(self.weights.to_safetensors_bytes(self.wire_dtype, false)?);
        let _ = self.raw_st.set(Arc::clone(&st_bytes));
        Ok(st_bytes)
    }

    fn compressed_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.compressed_gz.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = self.raw_safetensors_bytes()?;
        let gz = Arc::new(gzip_compress_fast(&st_bytes)?);
        let _ = self.compressed_gz.set(Arc::clone(&gz));
        Ok(gz)
    }

    fn delta_compressed_bytes(
        &self,
        base_key: &str,
        base_blob: &LazyModelBlob,
    ) -> Result<Option<Arc<Vec<u8>>>> {
        {
            let guard = self.delta_gz_by_base.lock();
            if let Some(existing) = guard.get(base_key) {
                return Ok(Some(Arc::clone(existing)));
            }
        }
        let base_bytes = base_blob.raw_safetensors_bytes()?;
        let new_bytes = self.raw_safetensors_bytes()?;
        let (_bh, base_data) = split_safetensors_header_and_data(&base_bytes)?;
        let (_nh, new_data) = split_safetensors_header_and_data(&new_bytes)?;
        if base_data.len() != new_data.len() || !new_data.len().is_multiple_of(2) {
            return Ok(None);
        }
        let delta_gz = Arc::new(encode_safetensors_xor_delta_gz(
            base_key,
            &base_bytes,
            &new_bytes,
        )?);
        let mut guard = self.delta_gz_by_base.lock();
        if guard.len() >= 8 {
            guard.clear();
        }
        let entry = guard
            .entry(base_key.to_string())
            .or_insert_with(|| Arc::clone(&delta_gz));
        Ok(Some(Arc::clone(entry)))
    }
}

#[derive(Clone)]
struct SelfPlayEpochContext {
    epoch_rev: u64,
    generation_id: u64,
    sp_cfg: SelfPlayConfig,
    league_spec: Option<LeagueSamplingSpec>,
}

#[derive(Clone)]
struct V2SelfPlayEpochContext {
    epoch_rev: u64,
    generation_id: u64,
    v2_sp_cfg: V2SelfPlayConfig,
    league_spec: Option<LeagueSamplingSpec>,
    opp_is_v2: Vec<bool>,
}

struct SpLeaseRecord {
    worker_id: u64,
    owner_instance_id: u64,
    job_id: u64,
    epoch_rev: u64,
    remaining_seeds: Vec<u32>,
    leased_at: Instant,
    disconnected_at: Option<Instant>,
}

struct DupLeaseRecord {
    worker_id: u64,
    job_id: u64,
    remaining_wall_sets: Vec<u32>,
    leased_at: Instant,
}

struct ConnectedWorkerHandle {
    worker_id: u64,
    instance_id: u64,
    worker_name: String,
    num_envs: usize,
    outbound_tx: Sender<CoordToWorkerMsg>,
}

struct CoordSharedState {
    wire_dtype: SafetensorsDtype,
    active_job: ActiveJobSpec,
    next_job_id: u64,
    next_lease_id: u64,
    sp_reconnect_grace: Duration,

    // Lazy-compressed model registry + immutable league/anchor hash memoization + XOR delta baselines
    models: HashMap<String, Arc<LazyModelBlob>>,
    league_hash_memo: HashMap<(String, u64), String>,
    cached_ptr_hashes: HashMap<usize, String>,
    published_learner_key: Option<String>,
    published_learner_prev_key: Option<String>,
    published_learner_sync_rev: u64,
    published_learner_gen_id: u64,
    protected_bases_by_oracle: [(Option<String>, Option<String>); 2],
    delta_transfers_served: u64,
    full_transfers_served: u64,
    delta_bytes_served: u64,
    full_bytes_served: u64,

    // Connected workers
    workers: HashMap<u64, ConnectedWorkerHandle>,

    // Self-play job state & decoupled `max_sp_epoch_lag` rollover buffer
    max_sp_epoch_lag: u64,
    current_epoch_rev: u64,
    current_generation_id: u64,
    sp_target_games: usize,
    sp_next_game_idx: u32,
    sp_backup_cursor: usize,
    sp_requeued_seeds: VecDeque<u32>,
    sp_leases: HashMap<u64, SpLeaseRecord>,
    revoked_lease_ids: VecDeque<u64>,
    revoked_lease_set: HashSet<u64>,
    sp_contexts: HashMap<u64, Arc<SelfPlayEpochContext>>,
    sp_inbox: VecDeque<CompactSelfPlayGame>,
    v2_sp_contexts: HashMap<u64, Arc<V2SelfPlayEpochContext>>,
    v2_sp_inbox: VecDeque<CompactV2SelfPlayGame>,
    sp_completed_keys: HashSet<(u64, u32)>,

    // Duplicate evaluation job state
    dup_job_id: u64,
    dup_total_wall_sets: usize,
    dup_pending_wall_sets: VecDeque<u32>,
    dup_leases: HashMap<u64, DupLeaseRecord>,
    dup_completed: Vec<Option<Vec<SingleDuplicateGameResult>>>,
    dup_completed_count: usize,
}

impl CoordSharedState {
    fn new(
        wire_dtype: SafetensorsDtype,
        max_sp_epoch_lag: u64,
        sp_reconnect_grace: Duration,
    ) -> Self {
        Self {
            wire_dtype,
            active_job: ActiveJobSpec::Idle,
            next_job_id: 1,
            next_lease_id: 1,
            sp_reconnect_grace,
            models: HashMap::new(),
            league_hash_memo: HashMap::new(),
            cached_ptr_hashes: HashMap::new(),
            published_learner_key: None,
            published_learner_prev_key: None,
            published_learner_sync_rev: 0,
            published_learner_gen_id: 0,
            protected_bases_by_oracle: [(None, None), (None, None)],
            delta_transfers_served: 0,
            full_transfers_served: 0,
            delta_bytes_served: 0,
            full_bytes_served: 0,
            workers: HashMap::new(),
            max_sp_epoch_lag: max_sp_epoch_lag.max(1),
            current_epoch_rev: 0,
            current_generation_id: 0,
            sp_target_games: 0,
            sp_next_game_idx: 0,
            sp_backup_cursor: 0,
            sp_requeued_seeds: VecDeque::new(),
            sp_leases: HashMap::new(),
            revoked_lease_ids: VecDeque::new(),
            revoked_lease_set: HashSet::new(),
            sp_contexts: HashMap::new(),
            sp_inbox: VecDeque::new(),
            v2_sp_contexts: HashMap::new(),
            v2_sp_inbox: VecDeque::new(),
            sp_completed_keys: HashSet::new(),
            dup_job_id: 0,
            dup_total_wall_sets: 0,
            dup_pending_wall_sets: VecDeque::new(),
            dup_leases: HashMap::new(),
            dup_completed: Vec::new(),
            dup_completed_count: 0,
        }
    }

    fn register_model(
        &mut self,
        weights: JanriWeights,
        cache_on_disk: bool,
        epoch_rev: u64,
    ) -> String {
        let has_oracle = weights.config.has_oracle_critic;
        let key = hash_janri_weights(&weights, self.wire_dtype);
        let blob = self.models.entry(key.clone()).or_insert_with(|| {
            Arc::new(LazyModelBlob {
                weights,
                wire_dtype: self.wire_dtype,
                cache_on_disk: AtomicBool::new(cache_on_disk),
                created_epoch_rev: epoch_rev,
                last_used_epoch_rev: AtomicU64::new(epoch_rev),
                raw_st: OnceLock::new(),
                compressed_gz: OnceLock::new(),
                delta_gz_by_base: Mutex::new(HashMap::new()),
            })
        });
        if cache_on_disk {
            blob.cache_on_disk.store(true, Ordering::Relaxed);
        }
        blob.touch(epoch_rev);

        let slot = &mut self.protected_bases_by_oracle[usize::from(has_oracle)];
        if slot.0.as_deref() != Some(key.as_str()) {
            slot.1 = slot.0.take();
            slot.0 = Some(key.clone());
        }
        key
    }

    fn prune_stale_transient_models(&mut self, min_keep_epoch_rev: u64) {
        let ptr_pinned: HashSet<String> = self.cached_ptr_hashes.values().cloned().collect();
        let disk_evict_before = min_keep_epoch_rev.saturating_sub(16);
        let protected: HashSet<String> = [
            self.published_learner_key.clone(),
            self.published_learner_prev_key.clone(),
            self.protected_bases_by_oracle[0].0.clone(),
            self.protected_bases_by_oracle[0].1.clone(),
            self.protected_bases_by_oracle[1].0.clone(),
            self.protected_bases_by_oracle[1].1.clone(),
        ]
        .into_iter()
        .flatten()
        .collect();

        self.models.retain(|k, blob| {
            if protected.contains(k) || ptr_pinned.contains(k) {
                return true;
            }
            if blob.cache_on_disk.load(Ordering::Relaxed) {
                blob.last_used_epoch_rev.load(Ordering::Relaxed) >= disk_evict_before
            } else {
                blob.created_epoch_rev >= min_keep_epoch_rev
            }
        });
    }

    fn broadcast_active_job(&self) {
        let msg = CoordToWorkerMsg::JobUpdate {
            job: self.active_job.clone(),
        };
        for w in self.workers.values() {
            let _ = w.outbound_tx.send(msg.clone());
        }
    }

    fn total_worker_envs(&self) -> usize {
        self.workers.values().map(|w| w.num_envs.max(1)).sum()
    }

    fn record_revoked_lease(&mut self, lease_id: u64) {
        if self.revoked_lease_set.insert(lease_id) {
            self.revoked_lease_ids.push_back(lease_id);
            while self.revoked_lease_ids.len() > 4096 {
                if let Some(old) = self.revoked_lease_ids.pop_front() {
                    self.revoked_lease_set.remove(&old);
                }
            }
        }
    }

    fn reap_expired_sp_leases_locked(&mut self, grace: Duration) -> usize {
        let mut sp_requeued = 0usize;
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        let mut expired_lids = Vec::new();
        for (&lid, rec) in &self.sp_leases {
            if rec.disconnected_at.is_some_and(|t| t.elapsed() >= grace) {
                expired_lids.push(lid);
            }
        }
        for lid in expired_lids {
            if let Some(rec) = self.sp_leases.remove(&lid) {
                self.record_revoked_lease(lid);
                if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                    for seed in rec.remaining_seeds.into_iter().rev() {
                        if !self.sp_completed_keys.contains(&(cur_rev, seed)) {
                            self.sp_requeued_seeds.push_front(seed);
                            sp_requeued += 1;
                        }
                    }
                }
            }
        }
        sp_requeued
    }

    fn resume_worker_instance_leases(&mut self, new_worker_id: u64, instance_id: u64) -> usize {
        if instance_id == 0 {
            return 0;
        }
        let _ = self.reap_expired_sp_leases_locked(self.sp_reconnect_grace);
        let mut resumed_seeds = 0usize;
        for rec in self.sp_leases.values_mut() {
            if rec.owner_instance_id == instance_id && rec.disconnected_at.is_some() {
                rec.worker_id = new_worker_id;
                rec.disconnected_at = None;
                resumed_seeds += rec.remaining_seeds.len();
            }
        }
        resumed_seeds
    }

    fn reap_idle_worker_orphan_sp_leases_locked(&mut self, worker_id: u64) -> usize {
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        let mut orphan_lids = Vec::new();
        for (&lid, rec) in &self.sp_leases {
            if rec.worker_id == worker_id
                && rec.disconnected_at.is_none()
                && rec.leased_at.elapsed() >= Duration::from_secs(3)
            {
                orphan_lids.push(lid);
            }
        }
        let mut sp_requeued = 0usize;
        for lid in orphan_lids {
            if let Some(rec) = self.sp_leases.remove(&lid) {
                self.record_revoked_lease(lid);
                if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                    for seed in rec.remaining_seeds.into_iter().rev() {
                        if !self.sp_completed_keys.contains(&(cur_rev, seed))
                            && !self.sp_requeued_seeds.contains(&seed)
                        {
                            self.sp_requeued_seeds.push_front(seed);
                            sp_requeued += 1;
                        }
                    }
                }
            }
        }
        sp_requeued
    }

    fn claim_sp_seeds_locked(&mut self, max_items: usize, cap_total: u32) -> Vec<u32> {
        let base_grace = self.sp_reconnect_grace;
        let _ = self.reap_expired_sp_leases_locked(base_grace);
        let cur_rev = self.current_epoch_rev;
        let mut out = Vec::with_capacity(max_items);
        while out.len() < max_items {
            if let Some(requeued) = self.sp_requeued_seeds.pop_front() {
                if !self.sp_completed_keys.contains(&(cur_rev, requeued))
                    && !out.contains(&requeued)
                {
                    out.push(requeued);
                }
            } else if self.sp_next_game_idx < cap_total {
                let candidate = self.sp_next_game_idx;
                self.sp_next_game_idx += 1;
                if !self.sp_completed_keys.contains(&(cur_rev, candidate))
                    && !out.contains(&candidate)
                {
                    out.push(candidate);
                }
            } else {
                // Epoch seed ceiling reached:
                // 1) Accelerate grace expiry for disconnected workers so a dead VM never blocks epoch end.
                let tail_grace = (base_grace / 3).min(Duration::from_secs(5));
                if self.reap_expired_sp_leases_locked(tail_grace) > 0 {
                    continue;
                }
                // 2) Speculative straggler tail backup (analogous to `DuplicateEval` tail backup):
                //    when `allow_rollover_overshoot == false` caps primary seeds at `cap_total`,
                //    allow fast idle GPUs to redundantly race up to 4 in-flight seeds held >3s by
                //    slower WAN workers (`sp_completed_keys` guarantees exact `{0..cap_total}` 1:1
                //    deduplication with zero short-game bias and zero tail stall).
                let mut straggler_pool = Vec::new();
                for rec in self.sp_leases.values() {
                    if rec.epoch_rev == cur_rev && rec.leased_at.elapsed() >= Duration::from_secs(3)
                    {
                        for &seed in &rec.remaining_seeds {
                            if !self.sp_completed_keys.contains(&(cur_rev, seed))
                                && !out.contains(&seed)
                                && !straggler_pool.contains(&seed)
                            {
                                straggler_pool.push(seed);
                            }
                        }
                    }
                }
                if !straggler_pool.is_empty() {
                    straggler_pool.sort_unstable();
                    let take_backup = (max_items - out.len()).min(4).min(straggler_pool.len());
                    let pool_len = straggler_pool.len();
                    let start_c = self.sp_backup_cursor % pool_len;
                    for offset in 0..take_backup {
                        out.push(straggler_pool[(start_c + offset) % pool_len]);
                    }
                    self.sp_backup_cursor = start_c.wrapping_add(take_backup);
                }
                break;
            }
        }
        out
    }

    fn claim_dup_wall_sets_locked(&mut self, max_items: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_items);
        while out.len() < max_items {
            let Some(ws) = self.dup_pending_wall_sets.pop_front() else {
                break;
            };
            if (ws as usize) < self.dup_completed.len() && self.dup_completed[ws as usize].is_none()
            {
                out.push(ws);
            }
        }
        out
    }

    fn disconnect_worker_leases(
        &mut self,
        worker_id: u64,
        hold_sp_in_grace: bool,
    ) -> (usize, usize, usize) {
        let mut sp_requeued = 0usize;
        let mut sp_held_grace = 0usize;
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        if hold_sp_in_grace {
            let now = Instant::now();
            for rec in self.sp_leases.values_mut() {
                if rec.worker_id == worker_id {
                    rec.disconnected_at = Some(now);
                    sp_held_grace += rec.remaining_seeds.len();
                }
            }
        } else {
            let mut dead_sp_leases = Vec::new();
            for (&lid, rec) in &self.sp_leases {
                if rec.worker_id == worker_id {
                    dead_sp_leases.push(lid);
                }
            }
            for lid in dead_sp_leases {
                if let Some(rec) = self.sp_leases.remove(&lid) {
                    self.record_revoked_lease(lid);
                    if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                        for seed in rec.remaining_seeds.into_iter().rev() {
                            if !self.sp_completed_keys.contains(&(cur_rev, seed)) {
                                self.sp_requeued_seeds.push_front(seed);
                                sp_requeued += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut dup_requeued = 0usize;
        let active_dup_job = self.dup_job_id;
        let mut dead_dup_leases = Vec::new();
        for (&lid, rec) in &self.dup_leases {
            if rec.worker_id == worker_id {
                dead_dup_leases.push(lid);
            }
        }
        for lid in dead_dup_leases {
            if let Some(rec) = self.dup_leases.remove(&lid)
                && rec.job_id == active_dup_job
            {
                for ws in rec.remaining_wall_sets.into_iter().rev() {
                    if (ws as usize) < self.dup_completed.len()
                        && self.dup_completed[ws as usize].is_none()
                    {
                        self.dup_pending_wall_sets.push_front(ws);
                        dup_requeued += 1;
                    }
                }
            }
        }
        (sp_requeued, sp_held_grace, dup_requeued)
    }
}

struct LocalSpTableSlot {
    epoch_rev: u64,
    generation_id: u64,
    game_idx: u32,
    opp_engines: [Option<Arc<InferenceEngine>>; 4],
    opp_ids: [Option<String>; 4],
    tbl: ActiveSelfPlayTable,
}

type LocalFinalizedSpOutcome = (CompletedGameOutcome, u64, u64, u32, [Option<String>; 4]);

#[derive(Default)]
struct LocalMasterSpPool {
    slots: Vec<Option<LocalSpTableSlot>>,
    overflow_outcomes: VecDeque<LocalFinalizedSpOutcome>,
}

struct LocalMasterV2SpPool {
    ring_pool: V2MultiEngineRingPool,
    slots: Vec<Option<ActiveV2RolloutSlot>>,
    overflow_packets: VecDeque<CompactV2SelfPlayGame>,
}

impl Default for LocalMasterV2SpPool {
    fn default() -> Self {
        Self {
            ring_pool: V2MultiEngineRingPool::new(),
            slots: Vec::new(),
            overflow_packets: VecDeque::new(),
        }
    }
}

enum OutcomeAttribution {
    Remote(Arc<SelfPlayEpochContext>),
    Local([Option<String>; 4]),
}

/// Persistent WebSocket Coordinator managing hot-pluggable local, LAN, and WAN GPU Workers.
pub struct WorkerCoordinator {
    cfg: WorkerCoordinatorConfig,
    local_addr: SocketAddr,
    shared: Arc<(Mutex<CoordSharedState>, Condvar)>,
    local_sp_pool: Mutex<LocalMasterSpPool>,
    local_v2_sp_pool: Mutex<LocalMasterV2SpPool>,
    connected_count: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl WorkerCoordinator {
    /// Bind the WebSocket listener on `cfg.listen_addr` (pass `"127.0.0.1:0"` for an OS-assigned ephemeral port).
    pub fn bind(cfg: WorkerCoordinatorConfig) -> Result<Self> {
        let listener = TcpListener::bind(&cfg.listen_addr)
            .with_context(|| format!("failed to bind --worker-listen on {}", cfg.listen_addr))?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let wire_dtype = if cfg.wire_bf16 {
            SafetensorsDtype::BF16
        } else {
            SafetensorsDtype::F32
        };
        let sync_every_u64 = cfg.worker_sync_every.max(1) as u64;
        let max_sp_epoch_lag = (sync_every_u64 + 2).max(4);
        let sp_reconnect_grace =
            (cfg.heartbeat_timeout / 2).clamp(Duration::from_millis(200), Duration::from_secs(18));
        let shared = Arc::new((
            Mutex::new(CoordSharedState::new(
                wire_dtype,
                max_sp_epoch_lag,
                sp_reconnect_grace,
            )),
            Condvar::new(),
        ));
        let connected_count = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));

        let accept_shared = Arc::clone(&shared);
        let accept_cnt = Arc::clone(&connected_count);
        let accept_shutdown = Arc::clone(&shutdown);
        let accept_cfg = cfg.clone();

        let accept_thread = thread::Builder::new()
            .name("janri-coord-accept".to_string())
            .stack_size(WORKER_THREAD_STACK_BYTES)
            .spawn(move || {
                let next_worker_id = AtomicU64::new(1);
                while !accept_shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, peer_addr)) => {
                            let wid = next_worker_id.fetch_add(1, Ordering::Relaxed);
                            let s_shared = Arc::clone(&accept_shared);
                            let s_cnt = Arc::clone(&accept_cnt);
                            let s_stop = Arc::clone(&accept_shutdown);
                            let s_cfg = accept_cfg.clone();
                            let _ = thread::Builder::new()
                                .name(format!("janri-coord-ws-{wid}"))
                                .stack_size(WORKER_THREAD_STACK_BYTES)
                                .spawn(move || {
                                    handle_worker_connection(
                                        wid, stream, peer_addr, s_cfg, s_shared, s_cnt, s_stop,
                                    );
                                });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })
            .context("failed to spawn janri-coord-accept thread")?;

        eprintln!(
            "[worker-pool] listening for hot-plug GPU workers on ws://{local_addr} (wire_dtype={:?}, sync_every={}, auth={})",
            wire_dtype,
            cfg.worker_sync_every.max(1),
            if cfg.auth_token.as_ref().is_some_and(|t| !t.is_empty()) {
                "token"
            } else {
                "open"
            }
        );

        Ok(Self {
            cfg,
            local_addr,
            shared,
            local_sp_pool: Mutex::new(LocalMasterSpPool::default()),
            local_v2_sp_pool: Mutex::new(LocalMasterV2SpPool::default()),
            connected_count,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Bound local socket address (`127.0.0.1:<PORT>`).
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Number of currently authenticated & active remote Workers.
    #[inline]
    pub fn connected_workers(&self) -> usize {
        self.connected_count.load(Ordering::Relaxed)
    }

    /// Snapshot `(worker_id, worker_name, num_envs)` of all currently connected remote Workers.
    pub fn connected_worker_summaries(&self) -> Vec<(u64, String, usize)> {
        let st = self.shared.0.lock();
        let mut list: Vec<(u64, String, usize)> = st
            .workers
            .values()
            .map(|w| (w.worker_id, w.worker_name.clone(), w.num_envs))
            .collect();
        list.sort_by_key(|x| x.0);
        list
    }

    /// Switch connected Workers into `Idle` mode (e.g. during Coordinator gradient updates if needed).
    pub fn set_idle(&self) {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        cvar.notify_all();
    }

    /// Strictly drain all Master-side V2 rollout slots & overflow packets, free all Master V2
    /// `RingHistory` KV pools, clear coordinator V2 inbox/leases, and switch all remote Workers to
    /// `Idle` (which immediately clears Worker V2 slots & `RingHistory` KV pools as well).
    pub fn clear_v2_rollout_pool_and_set_idle(&self) {
        {
            let mut local_pool = self.local_v2_sp_pool.lock();
            let drained: Vec<_> = local_pool.slots.drain(..).flatten().collect();
            for sl in drained {
                let _ = sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
            }
            local_pool.overflow_packets.clear();
            local_pool.ring_pool.clear_all();
        }
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        st.v2_sp_inbox.clear();
        st.v2_sp_contexts.clear();
        st.sp_leases.clear();
        st.sp_requeued_seeds.clear();
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        cvar.notify_all();
    }

    /// Whether [`run_self_play_games_distributed`] will publish a refreshed transient learner model
    /// on `(epoch_rev, generation_id)` under `cfg.worker_sync_every`.
    pub fn will_sync_on_epoch(&self, epoch_rev: u64, generation_id: u64) -> bool {
        let sync_every = self.cfg.worker_sync_every.max(1) as u64;
        if sync_every <= 1 {
            return true;
        }
        let st = self.shared.0.lock();
        match &st.published_learner_key {
            Some(k) if st.models.contains_key(k) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        }
    }

    /// Cumulative `(delta_transfers_served, full_transfers_served, delta_bytes_served, full_bytes_served)`.
    pub fn transfer_stats(&self) -> (u64, u64, u64, u64) {
        let st = self.shared.0.lock();
        (
            st.delta_transfers_served,
            st.full_transfers_served,
            st.delta_bytes_served,
            st.full_bytes_served,
        )
    }

    /// Register an immutable [`InferenceEngine`] (such as a frozen `eval_anchor` or `magnet`) by `Arc` pointer
    /// so repeated evaluations reuse its memoized content hash without re-exporting from GPU.
    fn register_engine_memoized(
        st: &mut CoordSharedState,
        eng: &Arc<InferenceEngine>,
        force_refresh: bool,
        cache_on_disk: bool,
        epoch_rev: u64,
    ) -> String {
        let ptr_key = Arc::as_ptr(eng) as usize;
        if !force_refresh
            && let Some(existing) = st.cached_ptr_hashes.get(&ptr_key).cloned()
            && let Some(blob) = st.models.get(&existing)
        {
            if cache_on_disk {
                blob.cache_on_disk.store(true, Ordering::Relaxed);
            }
            blob.touch(epoch_rev);
            return existing;
        }
        let w = eng.export_weights();
        let hash = st.register_model(w, cache_on_disk, epoch_rev);
        st.cached_ptr_hashes.insert(ptr_key, hash.clone());
        hash
    }

    /// Invalidate a memoized `Arc<InferenceEngine>` hash after `import_weights` mutates its in-device weights
    /// (e.g. when `magnet_eng` promotes to a new EMA checkpoint).
    pub fn invalidate_engine_cache(&self, eng: &Arc<InferenceEngine>) {
        let ptr_key = Arc::as_ptr(eng) as usize;
        let (lock, _) = &*self.shared;
        lock.lock().cached_ptr_hashes.remove(&ptr_key);
    }
}

impl Drop for WorkerCoordinator {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.shared.1.notify_all();
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
    }
}

fn ws_send_coord(ws: &mut WebSocket<TcpStream>, msg: Message) -> Result<()> {
    let _ = ws.get_ref().set_read_timeout(Some(Duration::from_secs(60)));
    let mut res = ws.send(msg);
    let deadline = Instant::now() + Duration::from_secs(60);
    while let Err(WsError::Io(ref io_err)) = res {
        if matches!(
            io_err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ) && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
            res = ws.flush();
        } else {
            break;
        }
    }
    let _ = ws
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(20)));
    res.map_err(Into::into)
}

fn verify_bearer_or_raw_token(expected: &str, provided: &str) -> bool {
    let exp = expected.trim();
    if exp.is_empty() {
        return true;
    }
    let clean = provided
        .trim()
        .strip_prefix("Bearer ")
        .or_else(|| provided.trim().strip_prefix("bearer "))
        .unwrap_or(provided.trim())
        .trim();
    clean == exp
}

fn handle_worker_connection(
    worker_id: u64,
    stream: TcpStream,
    peer_addr: SocketAddr,
    cfg: WorkerCoordinatorConfig,
    shared: Arc<(Mutex<CoordSharedState>, Condvar)>,
    connected_count: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));

    let mut header_token_ok = cfg.auth_token.as_ref().is_none_or(|t| t.trim().is_empty());
    let expected_tok = cfg.auth_token.clone().unwrap_or_default();

    let ws_res = tungstenite::accept_hdr(stream, |req: &HsRequest, resp: HsResponse| {
        if !header_token_ok {
            for hdr_name in ["Authorization", "X-Janri-Token"] {
                if let Some(val) = req.headers().get(hdr_name)
                    && let Ok(s) = val.to_str()
                    && verify_bearer_or_raw_token(&expected_tok, s)
                {
                    header_token_ok = true;
                }
            }
        }
        Ok(resp)
    });

    let mut ws = match ws_res {
        Ok(ws) => ws,
        Err(_) => return,
    };

    // Wait for `Hello` frame
    let hello = match ws.read() {
        Ok(Message::Text(txt)) => serde_json::from_str::<WorkerToCoordMsg>(txt.as_ref()).ok(),
        _ => None,
    };
    let Some(WorkerToCoordMsg::Hello {
        protocol_version,
        token,
        worker_name,
        device_info,
        num_envs,
        instance_id,
    }) = hello
    else {
        let _ = ws.close(None);
        return;
    };

    if protocol_version != DISTRIBUTED_PROTOCOL_VERSION {
        let msg = CoordToWorkerMsg::Reject {
            reason: format!(
                "protocol version mismatch: worker={protocol_version}, coordinator={DISTRIBUTED_PROTOCOL_VERSION}"
            ),
        };
        if let Ok(j) = serde_json::to_string(&msg) {
            let _ = ws.send(Message::Text(j.into()));
        }
        let _ = ws.close(None);
        return;
    }

    if !header_token_ok && !verify_bearer_or_raw_token(&expected_tok, &token) {
        let msg = CoordToWorkerMsg::Reject {
            reason: "invalid --worker-token".to_string(),
        };
        if let Ok(j) = serde_json::to_string(&msg) {
            let _ = ws.send(Message::Text(j.into()));
        }
        let _ = ws.close(None);
        return;
    }

    let (outbound_tx, outbound_rx) = unbounded::<CoordToWorkerMsg>();
    let (resumed_sp_seeds, revoked_lease_ids) = {
        let mut st = shared.0.lock();
        let resumed = st.resume_worker_instance_leases(worker_id, instance_id);
        let revoked: Vec<u64> = st.revoked_lease_ids.iter().copied().collect();
        (resumed, revoked)
    };

    let welcome = CoordToWorkerMsg::Welcome {
        worker_id,
        wire_bf16: cfg.wire_bf16,
        revoked_lease_ids,
    };
    if ws
        .send(Message::Text(
            serde_json::to_string(&welcome).unwrap().into(),
        ))
        .is_err()
    {
        if resumed_sp_seeds > 0 {
            let mut st = shared.0.lock();
            let _ = st.disconnect_worker_leases(worker_id, /*hold_sp_in_grace=*/ true);
        }
        return;
    }

    let _ = ws
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(20)));

    {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock();
        let initial_job = CoordToWorkerMsg::JobUpdate {
            job: st.active_job.clone(),
        };
        let _ = outbound_tx.send(initial_job);
        st.workers.insert(
            worker_id,
            ConnectedWorkerHandle {
                worker_id,
                instance_id,
                worker_name: worker_name.clone(),
                num_envs: num_envs.max(1),
                outbound_tx,
            },
        );
        connected_count.store(st.workers.len(), Ordering::SeqCst);
        cvar.notify_all();
    }

    if resumed_sp_seeds > 0 {
        eprintln!(
            "[worker-pool] + worker #{worker_id} '{}' ({device_info}, num_envs={num_envs}, peer={peer_addr}) rejoined (resumed {resumed_sp_seeds} in-flight self-play seed(s); {} connected)",
            worker_name,
            connected_count.load(Ordering::Relaxed)
        );
    } else {
        eprintln!(
            "[worker-pool] + worker #{worker_id} '{}' ({device_info}, num_envs={num_envs}, peer={peer_addr}) joined ({} connected)",
            worker_name,
            connected_count.load(Ordering::Relaxed)
        );
    }

    let mut last_seen = Instant::now();
    let mut last_ping_sent = Instant::now();
    let mut clean_close = false;
    let ping_interval =
        (cfg.heartbeat_timeout / 3).clamp(Duration::from_millis(80), Duration::from_secs(15));

    while !shutdown.load(Ordering::Relaxed) {
        // 1. Flush any queued outbound control messages (`JobUpdate`, etc.)
        let mut send_failed = false;
        while let Ok(out_msg) = outbound_rx.try_recv() {
            if let Ok(txt) = serde_json::to_string(&out_msg)
                && ws_send_coord(&mut ws, Message::Text(txt.into())).is_err()
            {
                send_failed = true;
                break;
            }
        }
        if send_failed {
            break;
        }

        // 2. Periodic WebSocket Ping keepalive
        if last_ping_sent.elapsed() >= ping_interval {
            last_ping_sent = Instant::now();
            if ws_send_coord(&mut ws, Message::Ping(Vec::new().into())).is_err() {
                break;
            }
        }

        // 3. Dead-worker watchdog
        if last_seen.elapsed() > cfg.heartbeat_timeout {
            eprintln!(
                "[worker-pool] ! worker #{worker_id} ('{worker_name}') heartbeat timed out after {:.1}s",
                last_seen.elapsed().as_secs_f64()
            );
            break;
        }

        // 4. Non-blocking / 20ms-timeout read from Worker socket
        match ws.read() {
            Ok(msg) => {
                last_seen = Instant::now();
                match msg {
                    Message::Text(txt) => {
                        let Ok(wmsg) = serde_json::from_str::<WorkerToCoordMsg>(txt.as_ref())
                        else {
                            continue;
                        };
                        if handle_worker_control_msg(
                            worker_id,
                            wmsg,
                            &mut ws,
                            &shared,
                            cfg.allow_rollover_overshoot,
                        )
                        .is_err()
                        {
                            break;
                        }
                        // Refresh `last_seen` after serving control requests (especially multi-chunk
                        // `FetchModel` weight uploads that may take >30-60s over residential uplinks)
                        // so the next loop iteration never misclassifies upload time as worker silence.
                        last_seen = Instant::now();
                    }
                    Message::Binary(bin) => {
                        if handle_worker_binary_frame(worker_id, &bin, &shared).is_err() {
                            break;
                        }
                        last_seen = Instant::now();
                    }
                    Message::Ping(payload) => {
                        if ws_send_coord(&mut ws, Message::Pong(payload)).is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Close(_) => {
                        clean_close = true;
                        break;
                    }
                    Message::Frame(_) => {}
                }
            }
            Err(WsError::Io(ref io_err))
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => break,
        }
    }

    let _ = ws.close(None);
    let hold_sp_in_grace = !clean_close && instance_id != 0 && !shutdown.load(Ordering::Relaxed);
    let (sp_req, sp_held, dup_req, rem_workers) = {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock();
        let _ = st.workers.remove(&worker_id);
        let rem = st.workers.len();
        connected_count.store(rem, Ordering::SeqCst);
        let (sp_r, sp_h, dup_r) = st.disconnect_worker_leases(worker_id, hold_sp_in_grace);
        cvar.notify_all();
        (sp_r, sp_h, dup_r, rem)
    };
    if sp_held > 0 {
        eprintln!(
            "[worker-pool] ~ worker #{worker_id} ('{worker_name}') socket dropped (holding {sp_held} self-play seed(s) in reconnect grace + requeued {dup_req} duplicate seed(s); {rem_workers} connected)"
        );
    } else {
        eprintln!(
            "[worker-pool] - worker #{worker_id} ('{worker_name}') disconnected (requeued {sp_req} self-play + {dup_req} duplicate seed(s); {rem_workers} connected)"
        );
    }
}

fn handle_worker_control_msg(
    worker_id: u64,
    msg: WorkerToCoordMsg,
    ws: &mut WebSocket<TcpStream>,
    shared: &Arc<(Mutex<CoordSharedState>, Condvar)>,
    allow_rollover_overshoot: bool,
) -> Result<()> {
    match msg {
        WorkerToCoordMsg::Hello { .. } => Ok(()),
        WorkerToCoordMsg::Heartbeat { active_tables, .. } => {
            if active_tables == 0 {
                let (lock, cvar) = &**shared;
                let mut st = lock.lock();
                if st.reap_idle_worker_orphan_sp_leases_locked(worker_id) > 0 {
                    cvar.notify_all();
                }
            }
            Ok(())
        }
        WorkerToCoordMsg::FetchModel {
            model_key,
            base_model_key,
            base_model_keys,
        } => {
            let (blob_opt, candidate_bases) = {
                let st = shared.0.lock();
                let target = st.models.get(&model_key).cloned();
                let mut bases = Vec::new();
                let mut seen = HashSet::new();
                for bk in base_model_key.into_iter().chain(base_model_keys) {
                    if bk != model_key
                        && seen.insert(bk.clone())
                        && let Some(b_blob) = st.models.get(&bk).cloned()
                    {
                        bases.push((bk, b_blob));
                    }
                }
                (target, bases)
            };
            let Some(blob) = blob_opt else {
                let not_found = CoordToWorkerMsg::ModelNotFound { model_key };
                ws_send_coord(
                    &mut *ws,
                    Message::Text(serde_json::to_string(&not_found)?.into()),
                )?;
                return Ok(());
            };
            let mut chosen_payload: Option<(Arc<Vec<u8>>, bool)> = None;
            for (bk, b_blob) in &candidate_bases {
                if let Ok(Some(delta_gz)) = blob.delta_compressed_bytes(bk, b_blob) {
                    chosen_payload = Some((delta_gz, true));
                    break;
                }
            }
            let (payload_bytes, is_xor_delta) = match chosen_payload {
                Some(pair) => pair,
                None => (blob.compressed_bytes()?, false),
            };
            {
                let mut st = shared.0.lock();
                if is_xor_delta {
                    st.delta_transfers_served += 1;
                    st.delta_bytes_served += payload_bytes.len() as u64;
                } else {
                    st.full_transfers_served += 1;
                    st.full_bytes_served += payload_bytes.len() as u64;
                }
            }
            let cache_disk_flag = blob.cache_on_disk.load(Ordering::Relaxed);
            let total_len = payload_bytes.len() as u64;
            let total_chunks = payload_bytes.len().div_ceil(WEIGHT_CHUNK_BYTES).max(1) as u32;
            for chunk_idx in 0..total_chunks {
                let start = (chunk_idx as usize) * WEIGHT_CHUNK_BYTES;
                let end = (start + WEIGHT_CHUNK_BYTES).min(payload_bytes.len());
                let frame = encode_weight_chunk_frame(
                    &model_key,
                    cache_disk_flag,
                    is_xor_delta,
                    chunk_idx,
                    total_chunks,
                    total_len,
                    &payload_bytes[start..end],
                )?;
                ws_send_coord(&mut *ws, Message::Binary(frame.into()))?;
            }
            Ok(())
        }
        WorkerToCoordMsg::RequestLease { job_id, max_items } => {
            let req_n = max_items.clamp(1, 128);
            let grant_opt = {
                let mut st = shared.0.lock();
                match &st.active_job {
                    ActiveJobSpec::SelfPlay {
                        job_id: active_jid,
                        epoch_rev,
                        generation_id,
                        ..
                    } if *active_jid == job_id => {
                        let ep_rev = *epoch_rev;
                        let gen_id = *generation_id;
                        let owner_inst = st.workers.get(&worker_id).map_or(0, |w| w.instance_id);
                        let inbox_cap_limit = st.sp_target_games.saturating_mul(3) / 2;
                        let seeds = if allow_rollover_overshoot
                            && st.sp_inbox.len() >= inbox_cap_limit.max(st.sp_target_games)
                        {
                            Vec::new()
                        } else {
                            let cap_total = if allow_rollover_overshoot {
                                (st.sp_target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2))
                                .min(u32::MAX as usize) as u32
                            } else {
                                st.sp_target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(req_n, cap_total)
                        };
                        let lease_id = if seeds.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.sp_leases.insert(
                                lid,
                                SpLeaseRecord {
                                    worker_id,
                                    owner_instance_id: owner_inst,
                                    job_id,
                                    epoch_rev: ep_rev,
                                    remaining_seeds: seeds.clone(),
                                    leased_at: Instant::now(),
                                    disconnected_at: None,
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev: ep_rev,
                            generation_id: gen_id,
                            lease_id,
                            game_indices: seeds,
                        })
                    }
                    ActiveJobSpec::V2SelfPlay {
                        job_id: active_jid,
                        epoch_rev,
                        generation_id,
                        ..
                    } if *active_jid == job_id => {
                        let ep_rev = *epoch_rev;
                        let gen_id = *generation_id;
                        let owner_inst = st.workers.get(&worker_id).map_or(0, |w| w.instance_id);
                        let inbox_cap_limit = st.sp_target_games.saturating_mul(3) / 2;
                        let seeds = if allow_rollover_overshoot
                            && st.v2_sp_inbox.len() >= inbox_cap_limit.max(st.sp_target_games)
                        {
                            Vec::new()
                        } else {
                            let cap_total = if allow_rollover_overshoot {
                                (st.sp_target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2))
                                .min(u32::MAX as usize) as u32
                            } else {
                                st.sp_target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(req_n, cap_total)
                        };
                        let lease_id = if seeds.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.sp_leases.insert(
                                lid,
                                SpLeaseRecord {
                                    worker_id,
                                    owner_instance_id: owner_inst,
                                    job_id,
                                    epoch_rev: ep_rev,
                                    remaining_seeds: seeds.clone(),
                                    leased_at: Instant::now(),
                                    disconnected_at: None,
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev: ep_rev,
                            generation_id: gen_id,
                            lease_id,
                            game_indices: seeds,
                        })
                    }
                    ActiveJobSpec::DuplicateEval {
                        job_id: active_jid, ..
                    } if *active_jid == job_id => {
                        let wall_sets = st.claim_dup_wall_sets_locked(req_n);
                        let lease_id = if wall_sets.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.dup_leases.insert(
                                lid,
                                DupLeaseRecord {
                                    worker_id,
                                    job_id,
                                    remaining_wall_sets: wall_sets.clone(),
                                    leased_at: Instant::now(),
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantDuplicate {
                            job_id,
                            lease_id,
                            wall_set_indices: wall_sets,
                        })
                    }
                    _ => None,
                }
            };

            if let Some(grant) = grant_opt {
                ws_send_coord(
                    &mut *ws,
                    Message::Text(serde_json::to_string(&grant)?.into()),
                )?;
            }
            Ok(())
        }
    }
}

fn handle_worker_binary_frame(
    _worker_id: u64,
    bin: &[u8],
    shared: &Arc<(Mutex<CoordSharedState>, Condvar)>,
) -> Result<()> {
    let Some(&tag) = bin.first() else {
        return Ok(());
    };
    match tag {
        BIN_TAG_SELF_PLAY_BATCH => {
            let games = decode_self_play_batch_frame(bin)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            let cur_gen = st.current_generation_id;
            let cur_rev = st.current_epoch_rev;
            let max_lag = st.max_sp_epoch_lag;
            let mut accepted_any = false;
            for g in games {
                if let Some(lease) = st.sp_leases.get_mut(&g.lease_id) {
                    lease.remaining_seeds.retain(|&s| s != g.game_idx);
                    if lease.remaining_seeds.is_empty() {
                        st.sp_leases.remove(&g.lease_id);
                    }
                }
                if g.epoch_rev == cur_rev {
                    st.sp_requeued_seeds.retain(|&s| s != g.game_idx);
                }
                // Enforce strict `max_lag <= worker_sync_every`, generation boundary validity,
                // AND `(epoch_rev, game_idx)` deduplication across persistent-compute reconnects!
                if g.generation_id == cur_gen
                    && g.epoch_rev <= cur_rev
                    && g.epoch_rev.saturating_add(max_lag) >= cur_rev
                    && st.sp_contexts.contains_key(&g.epoch_rev)
                    && st.sp_completed_keys.insert((g.epoch_rev, g.game_idx))
                {
                    st.sp_inbox.push_back(g);
                    accepted_any = true;
                }
            }
            if accepted_any {
                cvar.notify_all();
            }
            Ok(())
        }
        BIN_TAG_V2_SELF_PLAY_BATCH => {
            let games = decode_v2_self_play_batch_frame(bin)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            let cur_gen = st.current_generation_id;
            let cur_rev = st.current_epoch_rev;
            let max_lag = st.max_sp_epoch_lag;
            let mut accepted_any = false;
            for g in games {
                if let Some(lease) = st.sp_leases.get_mut(&g.lease_id) {
                    lease.remaining_seeds.retain(|&s| s != g.game_idx);
                    if lease.remaining_seeds.is_empty() {
                        st.sp_leases.remove(&g.lease_id);
                    }
                }
                if g.epoch_rev == cur_rev {
                    st.sp_requeued_seeds.retain(|&s| s != g.game_idx);
                }
                if g.generation_id == cur_gen
                    && g.epoch_rev <= cur_rev
                    && g.epoch_rev.saturating_add(max_lag) >= cur_rev
                    && st.v2_sp_contexts.contains_key(&g.epoch_rev)
                    && st.sp_completed_keys.insert((g.epoch_rev, g.game_idx))
                {
                    st.v2_sp_inbox.push_back(g);
                    accepted_any = true;
                }
            }
            if accepted_any {
                cvar.notify_all();
            }
            Ok(())
        }
        BIN_TAG_DUPLICATE_BATCH => {
            let games_per_ws = {
                let st = shared.0.lock();
                match &st.active_job {
                    ActiveJobSpec::DuplicateEval { dup_cfg, .. } => {
                        dup_cfg.ruleset.active_players()
                    }
                    _ => 4,
                }
            };
            let (job_id, lease_id, items) = decode_duplicate_batch_frame(bin, games_per_ws)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            if job_id != st.dup_job_id {
                return Ok(());
            }
            if let Some(lease) = st.dup_leases.get_mut(&lease_id) {
                for (ws_idx, _) in &items {
                    lease.remaining_wall_sets.retain(|&w| w != *ws_idx);
                }
                if lease.remaining_wall_sets.is_empty() {
                    st.dup_leases.remove(&lease_id);
                }
            }
            let mut newly_completed = false;
            for (ws_idx, cluster) in items {
                let idx = ws_idx as usize;
                if cluster.len() == games_per_ws
                    && idx < st.dup_completed.len()
                    && st.dup_completed[idx].is_none()
                {
                    st.dup_completed[idx] = Some(cluster);
                    st.dup_completed_count += 1;
                    newly_completed = true;
                }
            }
            if newly_completed {
                cvar.notify_all();
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

// ============================================================================
// Coordinator-Backed Distributed Self-Play (`train-v2-rnad` & `train-v1-ppo`)
// ============================================================================

/// Run `cfg.num_games` self-play games across Master + any connected hot-plug WebSocket Workers,
/// enforcing `max_lag <= 1` rollover (with automatic invalidation across `generation_id` boundaries
/// such as Critic Warmup Unfreeze or Magnet Promotion) and updating `league` ratings.
#[allow(clippy::too_many_arguments)]
pub fn run_self_play_games_distributed(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<PlayerEpisode>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return crate::runner::run_self_play_games_updating_league(
            learner, ref_anchor, league, cfg,
        );
    };

    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok((Vec::new(), SelfPlayStats::default()));
    }

    let learner_eng = learner.engine();
    let anchor_eng = ref_anchor.map(|c| c.engine());
    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let max_lag = sync_every.max(1);

    let mut completed_outcomes: Vec<(CompletedGameOutcome, OutcomeAttribution)> =
        Vec::with_capacity(target_games + 16);
    let master_participates = coord.cfg.master_participates;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;

    // 0. Drain valid Master-side `overflow_outcomes` FIRST so already-finalized host GPU games
    //    never starve in RAM when remote Workers continuously saturate `sp_inbox`!
    {
        let mut local_pool = coord.local_sp_pool.lock();
        let mut kept_local_overflow = VecDeque::new();
        while let Some((out, o_rev, o_gen, o_gidx, o_ids)) =
            local_pool.overflow_outcomes.pop_front()
        {
            if master_participates
                && allow_rollover
                && o_gen == generation_id
                && o_rev <= epoch_rev
                && o_rev.saturating_add(max_lag) >= epoch_rev
            {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(o_ids)));
                } else {
                    kept_local_overflow.push_back((out, o_rev, o_gen, o_gidx, o_ids));
                }
            }
        }
        local_pool.overflow_outcomes = kept_local_overflow;
    }
    let prefilled_local_overflow = completed_outcomes.len();

    // 1. Register models & publish `SelfPlay` job for `epoch_rev`, and drain valid `lag <= max_lag` rollover games!
    let mut initial_rollover_packets: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
        Vec::new();
    let cur_ctx: Arc<SelfPlayEpochContext>;
    {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let job_id = st.next_job_id;
        st.next_job_id += 1;
        st.max_sp_epoch_lag = max_lag;
        st.current_epoch_rev = epoch_rev;
        if st.current_generation_id != generation_id {
            st.revoked_lease_ids.clear();
            st.revoked_lease_set.clear();
        }
        st.current_generation_id = generation_id;
        st.sp_target_games = target_games;
        st.sp_next_game_idx = 0;
        st.sp_backup_cursor = 0;
        st.sp_requeued_seeds.clear();
        st.sp_leases.clear();

        // Determine whether remote Workers should sync a fresh transient learner model this epoch
        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng.export_weights();
            let fresh_key = st.register_model(learner_w, /*cache_on_disk=*/ false, epoch_rev);
            if st.published_learner_key.as_deref() != Some(fresh_key.as_str()) {
                st.published_learner_prev_key = st.published_learner_key.take();
            }
            st.published_learner_key = Some(fresh_key.clone());
            st.published_learner_sync_rev = epoch_rev;
            st.published_learner_gen_id = generation_id;
            fresh_key
        } else {
            let k = st
                .published_learner_key
                .clone()
                .expect("verified published_learner_key present");
            if let Some(blob) = st.models.get(&k) {
                blob.touch(epoch_rev);
            }
            k
        };

        // Prune stale contexts (`lag > max_lag` or old `generation_id`) and transient learner blobs
        // AFTER updating `published_learner_key` / `published_learner_prev_key` so active XOR baselines survive!
        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        // Drain up to remaining `target_games - prefilled_local_overflow` valid `lag <= max_lag` rollover packets
        let max_remote_take = target_games.saturating_sub(prefilled_local_overflow);
        let mut kept_overflow = VecDeque::new();
        while let Some(pkt) = st.sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if initial_rollover_packets.len() < max_remote_take {
                    initial_rollover_packets.push((pkt, ctx));
                } else {
                    kept_overflow.push_back(pkt);
                }
            }
        }
        st.sp_inbox = kept_overflow;

        let ref_anchor_key = anchor_eng.map(|ae| {
            WorkerCoordinator::register_engine_memoized(&mut st, ae, false, true, epoch_rev)
        });

        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                let memo_key = (entry.id.clone(), entry.snapshot_seq);
                let active_prob = probs.get(idx).copied().unwrap_or(0.0);
                let hash = if let Some(existing) = st.league_hash_memo.get(&memo_key).cloned()
                    && let Some(blob) = st.models.get(&existing)
                {
                    blob.cache_on_disk.store(true, Ordering::Relaxed);
                    blob.touch(epoch_rev);
                    existing
                } else if active_prob > 0.0 {
                    let w = entry.client.engine().export_weights();
                    let h = st.register_model(w, /*cache_on_disk=*/ true, epoch_rev);
                    st.league_hash_memo.insert(memo_key, h.clone());
                    h
                } else {
                    // Inactive cohort snapshot: placeholder key (sampling probability is 0.0!)
                    format!("inactive_{}_{}", entry.id, entry.snapshot_seq)
                };
                entry_models.push((entry.id.clone(), hash));
            }
            Some(LeagueSamplingSpec {
                min_learner_seats: lg.config().min_learner_seats,
                self_play_seat_prob: lg.config().self_play_seat_prob,
                entry_models,
                sampling_probs: probs,
            })
        });

        cur_ctx = Arc::new(SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            sp_cfg: *cfg,
            league_spec: league_spec.clone(),
        });
        st.sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        st.active_job = ActiveJobSpec::SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            sp_cfg: *cfg,
            learner_key,
            ref_anchor_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    // Helper closure to replay remote Worker packets on Rayon CPU without silently dropping failures:
    // on any `Err(e)`, logs an explicit warning, removes `(epoch_rev, game_idx)` from `sp_completed_keys`,
    // and requeues `game_idx` into `sp_requeued_seeds` when it belongs to `st.current_epoch_rev`.
    let replay_remote_batch =
        |pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)>|
         -> Vec<(CompletedGameOutcome, OutcomeAttribution)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_self_play_game(&pkt, ctx.league_spec.as_ref(), &ctx.sp_cfg)
                    {
                        Ok(out) => Ok((out, OutcomeAttribution::Remote(ctx))),
                        Err(e) => Err((pkt.epoch_rev, pkt.game_idx, e)),
                    }
                })
                .collect();

            let mut ok_outcomes = Vec::with_capacity(results.len());
            let mut failed_keys = Vec::new();
            for res in results {
                match res {
                    Ok(pair) => ok_outcomes.push(pair),
                    Err((f_rev, f_gidx, err)) => {
                        eprintln!(
                            "[worker-pool] WARN: replay_compact_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
                        );
                        failed_keys.push((f_rev, f_gidx));
                    }
                }
            }
            if !failed_keys.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                let cur_rev_now = st.current_epoch_rev;
                let mut requeued_cur = false;
                for (f_rev, f_gidx) in failed_keys {
                    st.sp_completed_keys.remove(&(f_rev, f_gidx));
                    if f_rev == cur_rev_now && !st.sp_requeued_seeds.contains(&f_gidx) {
                        st.sp_requeued_seeds.push_back(f_gidx);
                        requeued_cur = true;
                    }
                }
                if requeued_cur {
                    cvar.notify_all();
                }
            }
            ok_outcomes
        };

    if !initial_rollover_packets.is_empty() {
        completed_outcomes.extend(replay_remote_batch(initial_rollover_packets));
    }

    // 2. Hybrid Master + Remote Worker persistent rolling vectorized self-play loop:
    //    - Master checks `sp_completed_keys` so requeued seeds never produce duplicate samples.
    //    - When remote Workers are online, Master only spawns tables up to the actual unfulfilled
    //      deficit (`<= 128` tables, zero blind `256`-table overshoot), and smoothly drains any
    //      leftover in-flight Master tables across 1-2 short bursts (`<= 64` steps) even when
    //      remote rollover already filled `target_games`, completely eliminating Master table starvation!
    let max_local_slots = if !master_participates {
        0
    } else if coord.connected_workers() > 0 {
        target_games.min(256)
    } else if allow_rollover {
        MAX_CONCURRENT_SELF_PLAY_TABLES
    } else {
        target_games.min(MAX_CONCURRENT_SELF_PLAY_TABLES)
    };

    let gating = InferenceGatingConfig::default();
    let league_ref: Option<&OpponentLeague> = league.as_deref();

    {
        let mut local_pool = coord.local_sp_pool.lock();

        // Prune stale, generation-crossed, or already-remotely-completed Master in-flight tables
        {
            let st = coord.shared.0.lock();
            for slot_opt in &mut local_pool.slots {
                let keep = slot_opt.as_ref().is_some_and(|sl| {
                    master_participates
                        && allow_rollover
                        && sl.generation_id == generation_id
                        && sl.epoch_rev <= epoch_rev
                        && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                        && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                });
                if !keep {
                    *slot_opt = None;
                }
            }
        }
        if max_local_slots == 0 {
            local_pool.slots.clear();
        } else if local_pool.slots.len() < max_local_slots {
            local_pool.slots.resize_with(max_local_slots, || None);
        }

        let mut active_local_count = local_pool.slots.iter().filter(|s| s.is_some()).count();
        let mut finished_local_slots: Vec<LocalSpTableSlot> = Vec::new();
        let mut leftover_drain_steps = 0usize;
        const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

        // Helper closure to drain newly arrived remote Worker packets and replay them on Rayon CPU
        let drain_remote_into =
            |completed: &mut Vec<(CompletedGameOutcome, OutcomeAttribution)>| {
                let mut batch_pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
                    Vec::new();
                {
                    let mut st = coord.shared.0.lock();
                    while completed.len() + batch_pkts.len() < target_games {
                        let Some(pkt) = st.sp_inbox.pop_front() else {
                            break;
                        };
                        if pkt.generation_id == generation_id
                            && pkt.epoch_rev <= epoch_rev
                            && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
                        {
                            batch_pkts.push((pkt, ctx));
                        }
                    }
                }
                if !batch_pkts.is_empty() {
                    completed.extend(replay_remote_batch(batch_pkts));
                }
            };

        loop {
            let need_more_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if need_more_for_epoch {
                drain_remote_into(&mut completed_outcomes);
            }
            let still_need_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if !still_need_for_epoch {
                // Epoch target is already satisfied! If Master still holds leftover in-flight tables
                // from an earlier shortfall, advance them up to `MAX_LEFTOVER_DRAIN_STEPS` batched
                // neural steps (`< 0.35s` on GPU) without spawning new tables so they finish cleanly
                // into `overflow_outcomes` instead of starving across epochs.
                if !allow_rollover
                    || active_local_count == 0
                    || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                {
                    break;
                }
                leftover_drain_steps += 1;
            }

            if still_need_for_epoch && max_local_slots > 0 {
                let n_remote = coord.connected_workers();
                let desired_cap = if n_remote > 0 {
                    max_local_slots.min(256)
                } else {
                    max_local_slots
                };
                if local_pool.slots.len() < desired_cap {
                    local_pool.slots.resize_with(desired_cap, || None);
                }
                let done_so_far = completed_outcomes.len() + finished_local_slots.len();
                let deficit = target_games.saturating_sub(done_so_far + active_local_count);
                let can_spawn = if n_remote > 0 || !allow_rollover {
                    deficit.min(desired_cap.saturating_sub(active_local_count))
                } else {
                    desired_cap.saturating_sub(active_local_count)
                };

                if can_spawn > 0 {
                    let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                    for (s_idx, s_opt) in local_pool.slots.iter().take(desired_cap).enumerate() {
                        if s_opt.is_none() {
                            empty_slot_indices.push(s_idx);
                            if empty_slot_indices.len() == can_spawn {
                                break;
                            }
                        }
                    }
                    if !empty_slot_indices.is_empty() {
                        let claimed_seeds = {
                            let mut st = coord.shared.0.lock();
                            let cap_total = if allow_rollover {
                                (target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2)
                                    + desired_cap
                                    + 64)
                                    .min(u32::MAX as usize) as u32
                            } else {
                                target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                        };
                        if !claimed_seeds.is_empty() {
                            empty_slot_indices.truncate(claimed_seeds.len());
                            let new_tables: Vec<(usize, u32, ActiveSelfPlayTable)> =
                                empty_slot_indices
                                    .into_par_iter()
                                    .zip(claimed_seeds.into_par_iter())
                                    .map(|(slot_idx, g_idx)| {
                                        (
                                            slot_idx,
                                            g_idx,
                                            init_self_play_table(g_idx as usize, league_ref, cfg),
                                        )
                                    })
                                    .collect();
                            for (slot_idx, g_idx, tbl) in new_tables {
                                let opp_engines: [Option<Arc<InferenceEngine>>; 4] =
                                    std::array::from_fn(|seat| {
                                        if tbl.is_learner[seat] {
                                            None
                                        } else {
                                            tbl.opp_indices[seat].and_then(|idx| {
                                                league_ref
                                                    .and_then(|lg| lg.entries().get(idx))
                                                    .map(|e| Arc::clone(e.client.engine()))
                                            })
                                        }
                                    });
                                let opp_ids: [Option<String>; 4] = std::array::from_fn(|seat| {
                                    if tbl.is_learner[seat] {
                                        None
                                    } else {
                                        tbl.opp_indices[seat].and_then(|idx| {
                                            league_ref
                                                .and_then(|lg| lg.entries().get(idx))
                                                .map(|e| e.id.clone())
                                        })
                                    }
                                });
                                local_pool.slots[slot_idx] = Some(LocalSpTableSlot {
                                    epoch_rev,
                                    generation_id,
                                    game_idx: g_idx,
                                    opp_engines,
                                    opp_ids,
                                    tbl,
                                });
                                active_local_count += 1;
                            }
                        }
                    }
                }
            }

            if active_local_count == 0 {
                if !still_need_for_epoch {
                    break;
                }
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.sp_inbox.is_empty() {
                    cvar.wait_for(&mut st, Duration::from_millis(20));
                }
                continue;
            }

            let pool_len = local_pool.slots.len();
            let first_pass: Vec<(usize, Option<crate::runner::PendingTableDecision>)> = local_pool
                .slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(slot_idx, slot_opt)| {
                    slot_opt.as_mut().map(|sl| {
                        advance_table_to_next_neural_decision(
                            slot_idx,
                            &mut sl.tbl,
                            cfg.collect_oracle_obs,
                        )
                        .map(|dec| (slot_idx, dec))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            let mut pending = Vec::with_capacity(active_local_count);
            let mut newly_done = Vec::new();
            for (slot_idx, dec_opt) in first_pass {
                if let Some(dec) = dec_opt {
                    pending.push(dec);
                } else {
                    let done_sl = local_pool.slots[slot_idx]
                        .take()
                        .expect("finished slot occupied");
                    active_local_count -= 1;
                    newly_done.push(done_sl);
                }
            }
            if !newly_done.is_empty() {
                let mut st = coord.shared.0.lock();
                let cur_rev_now = st.current_epoch_rev;
                for done_sl in newly_done {
                    if done_sl.epoch_rev == cur_rev_now {
                        st.sp_requeued_seeds.retain(|&s| s != done_sl.game_idx);
                    }
                    // Deduplicate immediately before counting toward `target_games` so a requeue
                    // race never causes the epoch loop to exit short of `target_games`!
                    if st
                        .sp_completed_keys
                        .insert((done_sl.epoch_rev, done_sl.game_idx))
                    {
                        finished_local_slots.push(done_sl);
                    }
                }
            }

            if pending.is_empty()
                || (still_need_for_epoch
                    && completed_outcomes.len() + finished_local_slots.len() >= target_games
                    && active_local_count == 0)
            {
                continue;
            }

            let p_len = pending.len();
            let mut resolved: Vec<Option<crate::runner::ResolvedTableDecision>> =
                (0..p_len).map(|_| None).collect();

            let mut lrn_indices = Vec::with_capacity(p_len);
            let mut lrn_pubs = Vec::with_capacity(p_len);
            let mut lrn_oras = cfg.collect_oracle_obs.then(|| Vec::with_capacity(p_len));
            let mut lrn_masks = Vec::with_capacity(p_len);
            let mut lrn_rws = Vec::with_capacity(p_len);
            let mut opp_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<usize>)> = HashMap::new();

            for (p_idx, req) in pending.iter().enumerate() {
                if req.is_learner_seat {
                    lrn_indices.push(p_idx);
                    lrn_pubs.push(req.pub_obs.clone());
                    if let Some(ref mut oras_vec) = lrn_oras {
                        oras_vec.push(
                            req.ora_obs
                                .clone()
                                .expect("learner decision collected ora_obs"),
                        );
                    }
                    lrn_masks.push(req.legal_mask);
                    lrn_rws.push(req.rank_weights);
                } else {
                    let opp_eng = local_pool.slots[req.table_slot]
                        .as_ref()
                        .and_then(|sl| sl.opp_engines[req.seat as usize].as_ref())
                        .cloned()
                        .unwrap_or_else(|| Arc::clone(learner_eng));
                    let ptr_key = Arc::as_ptr(&opp_eng) as usize;
                    opp_groups
                        .entry(ptr_key)
                        .or_insert_with(|| (opp_eng, Vec::new()))
                        .1
                        .push(p_idx);
                }
            }

            if !lrn_indices.is_empty() {
                let lrn_outs = forward_engine_chunked(
                    learner_eng,
                    &lrn_pubs,
                    lrn_oras.as_deref(),
                    &lrn_masks,
                    &lrn_rws,
                    gating,
                );
                if let Some(a_eng) = anchor_eng {
                    let anc_outs = forward_engine_chunked(
                        a_eng, &lrn_pubs, None, &lrn_masks, &lrn_rws, gating,
                    );
                    for ((&p_idx, out), a_out) in lrn_indices.iter().zip(lrn_outs).zip(anc_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: Some(a_out.masked_log_probs),
                        });
                    }
                } else {
                    for (&p_idx, out) in lrn_indices.iter().zip(lrn_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: None,
                        });
                    }
                }
            }

            for (_ptr_key, (opp_eng, bucket)) in opp_groups {
                let mut b_pubs = Vec::with_capacity(bucket.len());
                let mut b_masks = Vec::with_capacity(bucket.len());
                let mut b_rws = Vec::with_capacity(bucket.len());
                for &p_idx in &bucket {
                    let req = &pending[p_idx];
                    b_pubs.push(req.pub_obs.clone());
                    b_masks.push(req.legal_mask);
                    b_rws.push(req.rank_weights);
                }
                let b_outs =
                    forward_engine_chunked(&opp_eng, &b_pubs, None, &b_masks, &b_rws, gating);
                for (p_idx, out) in bucket.into_iter().zip(b_outs) {
                    resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                        out,
                        ref_log_probs: None,
                    });
                }
            }

            let mut by_slot: Vec<
                Option<(
                    crate::runner::PendingTableDecision,
                    crate::runner::ResolvedTableDecision,
                )>,
            > = (0..pool_len).map(|_| None).collect();
            for (req, res_opt) in pending.into_iter().zip(resolved) {
                let slot = req.table_slot;
                by_slot[slot] = Some((req, res_opt.expect("every pending decision resolved")));
            }

            local_pool
                .slots
                .par_iter_mut()
                .zip(by_slot.into_par_iter())
                .try_for_each(|(slot_opt, item_opt)| -> Result<()> {
                    let (Some(sl), Some((req, res))) = (slot_opt.as_mut(), item_opt) else {
                        return Ok(());
                    };
                    let tbl = &mut sl.tbl;
                    let (action, behavior_log_prob) = sample_policy_action(
                        &res.out,
                        req.legal_mask,
                        cfg.temperature,
                        &mut tbl.rng,
                    );
                    if req.is_learner_seat {
                        let ref_lp = res.ref_log_probs.unwrap_or(res.out.masked_log_probs);
                        tbl.seat_steps[req.seat as usize].push(crate::buffer::StepRecord {
                            game_id: tbl.game_id,
                            seat: req.seat,
                            kyoku_seq: req.kyoku_seq,
                            is_micro_followup: req.is_micro_followup,
                            is_forced: req.is_forced,
                            pub_obs: req.pub_obs,
                            ora_obs: req.ora_obs,
                            rank_weights: req.rank_weights,
                            legal_mask: req.legal_mask,
                            action,
                            behavior_log_prob,
                            ref_log_probs: ref_lp,
                            v_public_pred: res.out.v_dp,
                            v_oracle_pred: res.out.oracle_v_dp,
                            kyoku_net_delta: 0.0,
                            post_kyoku_table_v_dp: None,
                            terminal_v_dp: [0.0; 4],
                            terminal_utility: 0.0,
                        });
                    }
                    if !tbl.game.kyoku.apply_action(req.seat, action) {
                        bail!(
                            "Failed to apply legal action {:?} for seat {} in phase {:?}",
                            action,
                            req.seat,
                            tbl.game.kyoku.phase
                        );
                    }
                    Ok(())
                })?;
        }

        // 3. Batch-evaluate `TableValueHead` across ALL locally finished Master tables (zero truncation:
        //    any surplus outcomes beyond `target_games` roll cleanly into `local_pool.overflow_outcomes`!).
        if !finished_local_slots.is_empty() {
            if learner_eng.config().generation == ModelGeneration::V2 {
                let total_boundaries: usize = finished_local_slots
                    .iter()
                    .map(|sl| sl.tbl.pending_table_queries.len())
                    .sum();
                if total_boundaries > 0 {
                    let mut tv_meta = Vec::with_capacity(total_boundaries);
                    let mut quad_obs = Vec::with_capacity(total_boundaries);
                    let mut quad_rws = Vec::with_capacity(total_boundaries);
                    for (g_idx, sl) in finished_local_slots.iter().enumerate() {
                        for q in &sl.tbl.pending_table_queries {
                            tv_meta.push((g_idx, q.seat_ranges));
                            quad_obs.push(q.table_obs_4seat);
                            quad_rws.push(sl.tbl.rank_weights);
                        }
                    }
                    let centered_quads =
                        eval_centered_table_values_4seat(learner_eng, &quad_obs, &quad_rws);
                    for ((g_idx, seat_ranges), centered_4) in
                        tv_meta.into_iter().zip(centered_quads)
                    {
                        for (s_idx, range_opt) in seat_ranges.into_iter().enumerate() {
                            if let Some((step_start, step_end)) = range_opt {
                                let tv = centered_4[s_idx];
                                for step in &mut finished_local_slots[g_idx].tbl.seat_steps[s_idx]
                                    [step_start..step_end]
                                {
                                    step.post_kyoku_table_v_dp = Some(tv);
                                }
                            }
                        }
                    }
                }
            }

            let finalized_local: Vec<LocalFinalizedSpOutcome> = finished_local_slots
                .into_par_iter()
                .map(|sl| {
                    finalize_table_outcome(sl.tbl)
                        .map(|out| (out, sl.epoch_rev, sl.generation_id, sl.game_idx, sl.opp_ids))
                })
                .collect::<Result<Vec<_>>>()?;
            for (out, f_rev, f_gen, f_gidx, f_ids) in finalized_local {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(f_ids)));
                } else if allow_rollover {
                    local_pool
                        .overflow_outcomes
                        .push_back((out, f_rev, f_gen, f_gidx, f_ids));
                }
            }
        }
    }

    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(o, _)| o.episodes.first().map_or(u64::MAX, |e| e.game_id));

    // 4. Update `OpponentLeague` Elo & winrates resolving opponent IDs safely across epoch & eviction boundaries
    if let Some(lg) = league.as_mut() {
        for (out, attr) in &completed_outcomes {
            match attr {
                OutcomeAttribution::Remote(ctx) => {
                    if ctx.epoch_rev != epoch_rev {
                        let mut opp_ids: [Option<&str>; 4] = [None; 4];
                        if let Some(ref spec) = ctx.league_spec {
                            for (s, opp_slot) in opp_ids.iter_mut().enumerate() {
                                if !out.is_learner[s]
                                    && let Some(idx) = out.opp_indices[s]
                                    && let Some((id_str, _)) = spec.entry_models.get(idx)
                                {
                                    *opp_slot = Some(id_str.as_str());
                                }
                            }
                        }
                        lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                    } else {
                        lg.record_game_outcome(&out.opp_indices, &out.is_learner, out.final_ranks);
                    }
                }
                OutcomeAttribution::Local(local_ids) => {
                    let opp_ids: [Option<&str>; 4] =
                        std::array::from_fn(|s| local_ids[s].as_deref());
                    lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                }
            }
        }
    }

    let raw_outcomes: Vec<CompletedGameOutcome> =
        completed_outcomes.into_iter().map(|(o, _)| o).collect();
    Ok(aggregate_self_play_outcomes(raw_outcomes))
}

/// Run `cfg.num_games` `Janri v2` (`684`-action stateful `RingHistory` FTT) self-play games across
/// Master + any connected hot-plug WebSocket Workers.
///
/// Remote Workers transmit ONLY ultra-compact `< 2 KB/game` [`CompactV2SelfPlayGame`] replay packets
/// (zero expanded observation tensors), which Master's multi-core Rayon CPU deterministically
/// reconstructs into full whole-kyoku [`V2KyokuRecord`] sequences!
fn collect_v2_compact_self_play_outcomes_distributed(
    learner_eng: &Arc<InferenceEngine>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coord: &WorkerCoordinator,
) -> Result<Vec<CompletedV2CompactGameOutcome>> {
    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok(Vec::new());
    }

    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;
    let max_lag = if allow_rollover { sync_every.max(1) } else { 0 };
    let master_participates = coord.cfg.master_participates;

    let mut ready_packets: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);

    // 1. Register V2 learner & active PFSP league models, publish `ActiveJobSpec::V2SelfPlay`,
    //    and drain valid `lag <= max_lag` rollover packets from Master overflow + remote `v2_sp_inbox`!
    let cur_ctx: Arc<V2SelfPlayEpochContext>;
    {
        let mut local_pool = coord.local_v2_sp_pool.lock();
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();

        let job_id = st.next_job_id;
        st.next_job_id += 1;
        st.max_sp_epoch_lag = max_lag;
        st.current_epoch_rev = epoch_rev;
        if st.current_generation_id != generation_id {
            st.revoked_lease_ids.clear();
            st.revoked_lease_set.clear();
        }
        st.current_generation_id = generation_id;
        st.sp_target_games = target_games;
        st.sp_next_game_idx = 0;
        st.sp_backup_cursor = 0;
        st.sp_requeued_seeds.clear();
        st.sp_leases.clear();

        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng.export_weights();
            let fresh_key = st.register_model(learner_w, /*cache_on_disk=*/ false, epoch_rev);
            if st.published_learner_key.as_deref() != Some(fresh_key.as_str()) {
                st.published_learner_prev_key = st.published_learner_key.take();
            }
            st.published_learner_key = Some(fresh_key.clone());
            st.published_learner_sync_rev = epoch_rev;
            st.published_learner_gen_id = generation_id;
            fresh_key
        } else {
            let k = st
                .published_learner_key
                .clone()
                .expect("verified published_learner_key present");
            if let Some(blob) = st.models.get(&k) {
                blob.touch(epoch_rev);
            }
            k
        };

        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.v2_sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        let mut opp_is_v2 = Vec::new();
        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            opp_is_v2.reserve(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                opp_is_v2.push(entry.client.engine().generation() == ModelGeneration::V2);
                let memo_key = (entry.id.clone(), entry.snapshot_seq);
                let active_prob = probs.get(idx).copied().unwrap_or(0.0);
                let hash = if let Some(existing) = st.league_hash_memo.get(&memo_key).cloned()
                    && let Some(blob) = st.models.get(&existing)
                {
                    blob.cache_on_disk.store(true, Ordering::Relaxed);
                    blob.touch(epoch_rev);
                    existing
                } else if active_prob > 0.0 {
                    let w = entry.client.engine().export_weights();
                    let h = st.register_model(w, /*cache_on_disk=*/ true, epoch_rev);
                    st.league_hash_memo.insert(memo_key, h.clone());
                    h
                } else {
                    format!("inactive_{}_{}", entry.id, entry.snapshot_seq)
                };
                entry_models.push((entry.id.clone(), hash));
            }
            Some(LeagueSamplingSpec {
                min_learner_seats: lg.config().min_learner_seats,
                self_play_seat_prob: lg.config().self_play_seat_prob,
                entry_models,
                sampling_probs: probs,
            })
        });

        cur_ctx = Arc::new(V2SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            v2_sp_cfg: *cfg,
            league_spec: league_spec.clone(),
            opp_is_v2,
        });
        st.v2_sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        // Drain valid Master-side overflow packets first
        let mut kept_local = VecDeque::new();
        while let Some(pkt) = local_pool.overflow_packets.pop_front() {
            if master_participates
                && allow_rollover
                && pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if ready_packets.len() < target_games {
                    ready_packets.push((pkt, ctx));
                } else {
                    kept_local.push_back(pkt);
                }
            }
        }
        local_pool.overflow_packets = kept_local;

        // Drain valid remote Worker rollover packets up to remaining `target_games`
        let mut kept_remote = VecDeque::new();
        while let Some(pkt) = st.v2_sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if ready_packets.len() < target_games {
                    ready_packets.push((pkt, ctx));
                } else {
                    kept_remote.push_back(pkt);
                }
            }
        }
        st.v2_sp_inbox = kept_remote;

        st.active_job = ActiveJobSpec::V2SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            v2_sp_cfg: *cfg,
            learner_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    let replay_v2_batch =
        |pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)>|
         -> Vec<(CompletedV2CompactGameOutcome, Arc<V2SelfPlayEpochContext>)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_v2_self_play_game_compact(
                        &pkt,
                        ctx.league_spec.as_ref(),
                        Some(&ctx.opp_is_v2),
                        &ctx.v2_sp_cfg,
                    ) {
                        Ok(out) => Ok((out, ctx)),
                        Err(e) => Err((pkt.epoch_rev, pkt.game_idx, e)),
                    }
                })
                .collect();

            let mut ok_outcomes = Vec::with_capacity(results.len());
            let mut failed_keys = Vec::new();
            for res in results {
                match res {
                    Ok(pair) => ok_outcomes.push(pair),
                    Err((f_rev, f_gidx, err)) => {
                        eprintln!(
                            "[worker-pool] WARN: replay_compact_v2_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
                        );
                        failed_keys.push((f_rev, f_gidx));
                    }
                }
            }
            if !failed_keys.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                let cur_rev_now = st.current_epoch_rev;
                let mut requeued_cur = false;
                for (f_rev, f_gidx) in failed_keys {
                    st.sp_completed_keys.remove(&(f_rev, f_gidx));
                    if f_rev == cur_rev_now && !st.sp_requeued_seeds.contains(&f_gidx) {
                        st.sp_requeued_seeds.push_back(f_gidx);
                        requeued_cur = true;
                    }
                }
                if requeued_cur {
                    cvar.notify_all();
                }
            }
            ok_outcomes
        };

    let mut completed_outcomes: Vec<(CompletedV2CompactGameOutcome, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);
    if !ready_packets.is_empty() {
        completed_outcomes.extend(replay_v2_batch(ready_packets));
    }

    // 2. Hybrid Master + Remote Worker rolling V2 `RingHistory` self-play loop
    let max_local_slots = if !master_participates {
        0
    } else if coord.connected_workers() > 0 {
        target_games.min(16).min(MAX_CONCURRENT_V2_SELF_PLAY_TABLES)
    } else if allow_rollover {
        MAX_CONCURRENT_V2_SELF_PLAY_TABLES
    } else {
        target_games.min(MAX_CONCURRENT_V2_SELF_PLAY_TABLES)
    };

    let opp_engines_local: Vec<Arc<InferenceEngine>> = league
        .as_deref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| Arc::clone(e.client.engine()))
                .collect()
        })
        .unwrap_or_default();

    let mut active_master_ptrs: Vec<usize> = vec![Arc::as_ptr(learner_eng) as usize];
    if let Some(ref spec) = cur_ctx.league_spec {
        for (e_opt, &p) in opp_engines_local.iter().zip(spec.sampling_probs.iter()) {
            if p > 0.0 {
                active_master_ptrs.push(Arc::as_ptr(e_opt) as usize);
            }
        }
    }

    {
        let mut local_pool = coord.local_v2_sp_pool.lock();
        local_pool.ring_pool.set_active_engines(&active_master_ptrs);
        {
            let st = coord.shared.0.lock();
            let mut to_release = Vec::new();
            for slot_opt in &mut local_pool.slots {
                let keep = slot_opt.as_ref().is_some_and(|sl| {
                    master_participates
                        && allow_rollover
                        && sl.generation_id == generation_id
                        && sl.epoch_rev <= epoch_rev
                        && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                        && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                });
                if !keep && let Some(evicted) = slot_opt.take() {
                    to_release.push(evicted);
                }
            }
            drop(st);
            for evicted in to_release {
                let _ = evicted.release_rings_and_into_compact(&mut local_pool.ring_pool);
            }
        }
        if max_local_slots == 0 {
            let drained: Vec<_> = local_pool.slots.drain(..).flatten().collect();
            for sl in drained {
                let _ = sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
            }
        } else if local_pool.slots.len() < max_local_slots {
            local_pool.slots.resize_with(max_local_slots, || None);
        }

        let mut active_local_count = local_pool.slots.iter().filter(|s| s.is_some()).count();
        let mut leftover_drain_steps = 0usize;
        const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

        let drain_remote_into =
            |completed: &mut Vec<(CompletedV2CompactGameOutcome, Arc<V2SelfPlayEpochContext>)>| {
                let mut batch_pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
                    Vec::new();
                {
                    let mut st = coord.shared.0.lock();
                    while completed.len() + batch_pkts.len() < target_games {
                        let Some(pkt) = st.v2_sp_inbox.pop_front() else {
                            break;
                        };
                        if pkt.generation_id == generation_id
                            && pkt.epoch_rev <= epoch_rev
                            && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
                        {
                            batch_pkts.push((pkt, ctx));
                        }
                    }
                }
                if !batch_pkts.is_empty() {
                    completed.extend(replay_v2_batch(batch_pkts));
                }
            };

        loop {
            if completed_outcomes.len() < target_games {
                drain_remote_into(&mut completed_outcomes);
            }
            let still_need_for_epoch = completed_outcomes.len() < target_games;
            if !still_need_for_epoch {
                if !allow_rollover
                    || active_local_count == 0
                    || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                {
                    break;
                }
                leftover_drain_steps += 1;
            }

            if still_need_for_epoch && max_local_slots > 0 {
                let n_remote = coord.connected_workers();
                let desired_cap = max_local_slots;
                if local_pool.slots.len() < desired_cap {
                    local_pool.slots.resize_with(desired_cap, || None);
                }
                let deficit =
                    target_games.saturating_sub(completed_outcomes.len() + active_local_count);
                let can_spawn = if n_remote > 0 || !allow_rollover {
                    deficit.min(desired_cap.saturating_sub(active_local_count))
                } else {
                    desired_cap.saturating_sub(active_local_count)
                };

                if can_spawn > 0 {
                    let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                    for (s_idx, s_opt) in local_pool.slots.iter().take(desired_cap).enumerate() {
                        if s_opt.is_none() {
                            empty_slot_indices.push(s_idx);
                            if empty_slot_indices.len() == can_spawn {
                                break;
                            }
                        }
                    }
                    if !empty_slot_indices.is_empty() {
                        let claimed_seeds = {
                            let mut st = coord.shared.0.lock();
                            let cap_total = if allow_rollover {
                                (target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2)
                                    + desired_cap
                                    + 32)
                                    .min(u32::MAX as usize) as u32
                            } else {
                                target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                        };
                        for (slot_idx, g_idx) in empty_slot_indices.into_iter().zip(claimed_seeds) {
                            let num_p = cfg.ruleset_mix.num_players();
                            let def_lrn = if num_p == 3 {
                                [true, true, true, false]
                            } else {
                                [true; 4]
                            };
                            let sl = ActiveV2RolloutSlot::new(
                                0,
                                epoch_rev,
                                generation_id,
                                0,
                                g_idx,
                                cfg,
                                learner_eng,
                                |idx| opp_engines_local.get(idx).cloned(),
                                |rng| match cur_ctx.league_spec.as_ref() {
                                    Some(spec) => {
                                        spec.sample_table_opponents_for_players(num_p, rng)
                                    }
                                    None => ([None; 4], def_lrn),
                                },
                                &mut local_pool.ring_pool,
                            );
                            local_pool.slots[slot_idx] = Some(sl);
                            active_local_count += 1;
                        }
                    }
                }
            }

            if active_local_count == 0 {
                if !still_need_for_epoch {
                    break;
                }
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.v2_sp_inbox.is_empty() {
                    cvar.wait_for(&mut st, Duration::from_millis(20));
                }
                continue;
            }

            let done_slots = step_active_v2_rollout_slots(&mut local_pool.slots)?;
            if !done_slots.is_empty() {
                let mut to_replay_now: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
                    Vec::new();
                for done_sl in done_slots {
                    active_local_count -= 1;
                    let pkt = done_sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                    let (accepted, ctx_opt) = {
                        let mut st = coord.shared.0.lock();
                        if pkt.epoch_rev == st.current_epoch_rev {
                            st.sp_requeued_seeds.retain(|&s| s != pkt.game_idx);
                        }
                        let ins = st.sp_completed_keys.insert((pkt.epoch_rev, pkt.game_idx));
                        let ctx = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned();
                        (ins, ctx)
                    };
                    if accepted && let Some(ctx) = ctx_opt {
                        if completed_outcomes.len() + to_replay_now.len() < target_games {
                            to_replay_now.push((pkt, ctx));
                        } else if allow_rollover {
                            local_pool.overflow_packets.push_back(pkt);
                        }
                    }
                }
                if !to_replay_now.is_empty() {
                    completed_outcomes.extend(replay_v2_batch(to_replay_now));
                }
            }
        }
    }

    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(o, _)| o.hanchan.game_id);

    if let Some(lg) = league.as_mut() {
        for (out, ctx) in &completed_outcomes {
            let ctx_np = ctx.v2_sp_cfg.ruleset_mix.num_players();
            if ctx.epoch_rev != epoch_rev {
                let mut opp_ids: [Option<&str>; 4] = [None; 4];
                if let Some(ref spec) = ctx.league_spec {
                    for (s, opp_slot) in opp_ids.iter_mut().enumerate() {
                        if !out.is_learner[s]
                            && let Some(idx) = out.opp_indices[s]
                            && let Some((id_str, _)) = spec.entry_models.get(idx)
                        {
                            *opp_slot = Some(id_str.as_str());
                        }
                    }
                }
                lg.record_game_outcome_by_ids_for_players(
                    ctx_np,
                    &opp_ids,
                    &out.is_learner,
                    out.final_ranks,
                );
            } else {
                lg.record_game_outcome_for_players(
                    ctx_np,
                    &out.opp_indices,
                    &out.is_learner,
                    out.final_ranks,
                );
            }
        }
    }

    Ok(completed_outcomes.into_iter().map(|(o, _)| o).collect())
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games returning compact whole-Hanchan
/// [`Arc<V2CompactHanchanReplay>`] trajectories (`~6-12 KB/game`, retaining every occurred table kyoku).
pub fn run_v2_self_play_compact_hanchans_distributed(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return run_v2_self_play_compact_hanchans_updating_league(learner_eng, league, cfg);
    };
    let outcomes = collect_v2_compact_self_play_outcomes_distributed(
        learner_eng,
        league,
        cfg,
        epoch_rev,
        generation_id,
        coord,
    )?;
    let hanchans: Vec<Arc<V2CompactHanchanReplay>> =
        outcomes.into_iter().map(|o| o.hanchan).collect();
    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games returning ultra-compact (`~480 B/kyoku`)
/// [`V2CompactSeatKyoku`] handles with **zero** eager observation tensor expansion in RAM!
pub fn run_v2_self_play_compact_kyokus_distributed(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<V2CompactSeatKyoku>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return run_v2_self_play_compact_kyokus_updating_league(learner_eng, league, cfg);
    };
    let outcomes = collect_v2_compact_self_play_outcomes_distributed(
        learner_eng,
        league,
        cfg,
        epoch_rev,
        generation_id,
        coord,
    )?;
    Ok(aggregate_v2_compact_self_play_outcomes(outcomes))
}

pub fn run_v2_self_play_games_distributed(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<V2PlayerEpisode>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return run_v2_self_play_games_updating_league(learner_eng, league, cfg);
    };
    let compact_outcomes = collect_v2_compact_self_play_outcomes_distributed(
        learner_eng,
        league,
        cfg,
        epoch_rev,
        generation_id,
        coord,
    )?;
    let raw_outcomes: Vec<CompletedV2GameOutcome> = compact_outcomes
        .into_par_iter()
        .map(CompletedV2CompactGameOutcome::into_materialized)
        .collect();
    Ok(aggregate_v2_self_play_outcomes(raw_outcomes))
}

// ============================================================================
// Coordinator-Backed Distributed 4-Seat Symmetric Duplicate Evaluation
// ============================================================================

fn flush_dist_dup_aivat(
    awaiting: &mut Vec<ActiveDuplicateTable>,
    base_eng: &InferenceEngine,
    cand_rw: RankWeights,
    anchor_gating: InferenceGatingConfig,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if awaiting.is_empty() {
        return Vec::new();
    }
    awaiting.sort_unstable_by_key(|t| t.orig_flat_idx);
    let is_sanma = awaiting[0].game.rules.is_sanma();
    let p_cnt = awaiting[0].game.rules.active_players();
    let total_obs: usize = awaiting.iter().map(|t| t.aivat_obs.len()).sum();
    if total_obs > 0 {
        let total_tuples = total_obs / p_cnt;
        let mut tuple_slots = Vec::with_capacity(total_tuples);
        let mut flat_obs = Vec::with_capacity(total_obs);
        for (idx, tbl) in awaiting.iter().enumerate() {
            let tbl_tuples = tbl.aivat_obs.len() / p_cnt;
            for _ in 0..tbl_tuples {
                tuple_slots.push((idx, tbl.cand_seat));
            }
            flat_obs.extend_from_slice(&tbl.aivat_obs);
        }
        const AIVAT_CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; AIVAT_CHUNK];
        let rws = [cand_rw; AIVAT_CHUNK];
        let mut start = 0usize;
        let mut q_cursor = 0usize;
        while start < flat_obs.len() {
            let end = (start + AIVAT_CHUNK).min(flat_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_slots[q_cursor];
                q_cursor += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                awaiting[idx].cand_aivat_u_corr += du;
                awaiting[idx].cand_aivat_th_corr += dth;
            }
            start = end;
        }
    }

    std::mem::take(awaiting)
        .into_par_iter()
        .map(|tbl| {
            let orig_idx = tbl.orig_flat_idx;
            (orig_idx, finalize_duplicate_table(tbl))
        })
        .collect()
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets, dynamically distributing wall-set leases across Master + any connected
/// hot-pluggable WebSocket Workers with automatic disconnect requeueing and speculative tail backup.
pub fn evaluate_duplicate_4seat_distributed(
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> DuplicateReport {
    let Some(coord) = coordinator else {
        return crate::duplicate::evaluate_duplicate_4seat(candidate, baseline, cfg);
    };
    let n = cfg.num_wall_sets;
    if n == 0 {
        return crate::duplicate::evaluate_duplicate_4seat(candidate, baseline, cfg);
    }

    let cand_eng = candidate.engine();
    let base_eng = baseline.engine();
    let same_ptr = Arc::ptr_eq(cand_eng, base_eng);

    // Publish DuplicateEval job to Coordinator
    let job_id = {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let jid = st.next_job_id;
        st.next_job_id += 1;

        let cur_rev = st.current_epoch_rev;
        let cand_w = cand_eng.export_weights();
        let challenger_key = st.register_model(cand_w, /*cache_on_disk=*/ false, cur_rev);
        let anchor_key = if same_ptr {
            challenger_key.clone()
        } else {
            WorkerCoordinator::register_engine_memoized(&mut st, base_eng, false, true, cur_rev)
        };

        st.dup_job_id = jid;
        st.dup_total_wall_sets = n;
        st.dup_pending_wall_sets = (0..n as u32).collect();
        st.dup_leases.clear();
        st.dup_completed = (0..n).map(|_| None).collect();
        st.dup_completed_count = 0;

        st.active_job = ActiveJobSpec::DuplicateEval {
            job_id: jid,
            dup_cfg: *cfg,
            challenger_key,
            anchor_key,
        };
        st.broadcast_active_job();
        jid
    };

    let p_cnt = cfg.ruleset.active_players();
    let use_search = cfg
        .challenger_search
        .as_ref()
        .is_some_and(|s| s.sampler.num_worlds > 0);
    let any_v2_dup = cand_eng.generation() == ModelGeneration::V2
        || base_eng.generation() == ModelGeneration::V2;
    let master_participates = coord.cfg.master_participates;

    if any_v2_dup {
        // Stateful `RingHistory` V2 / Cross-Generation (`V2 vs V2`, `V2 vs V1`, `V1 vs V2`, including optional V2 search) vectorized path
        loop {
            let (done_cnt, batch_ws) = {
                let mut st = coord.shared.0.lock();
                if st.dup_completed_count >= n {
                    break;
                }
                let claim_n = if master_participates {
                    if st.workers.is_empty() { 16 } else { 4 }
                } else {
                    0
                };
                let mut claimed = st.claim_dup_wall_sets_locked(claim_n);
                if claimed.is_empty() && master_participates && st.dup_completed_count < n {
                    for rec in st.dup_leases.values() {
                        if rec.leased_at.elapsed() >= Duration::from_secs(5) {
                            for &ws in &rec.remaining_wall_sets {
                                if st.dup_completed[ws as usize].is_none() && claimed.len() < 4 {
                                    claimed.push(ws);
                                }
                            }
                        }
                    }
                }
                (st.dup_completed_count, claimed)
            };
            if done_cnt >= n {
                break;
            }
            if batch_ws.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.dup_completed_count < n {
                    cvar.wait_for(&mut st, Duration::from_millis(25));
                }
                continue;
            }
            let mut flat_indices = Vec::with_capacity(batch_ws.len() * p_cnt);
            for &ws_idx in &batch_ws {
                let base_f = (ws_idx as usize) * p_cnt;
                for s in 0..p_cnt {
                    flat_indices.push(base_f + s);
                }
            }
            let flat_results =
                play_duplicate_v2_or_crossgen_indices(&flat_indices, cand_eng, base_eng, cfg);
            let mut by_ws: HashMap<u32, Vec<Option<SingleDuplicateGameResult>>> = HashMap::new();
            for (f_idx, res) in flat_results {
                let ws_idx = (f_idx / p_cnt) as u32;
                let seat = f_idx % p_cnt;
                by_ws.entry(ws_idx).or_insert_with(|| vec![None; p_cnt])[seat] = Some(res);
            }
            let mut st = coord.shared.0.lock();
            if st.dup_job_id == job_id {
                for (ws_idx, arr) in by_ws {
                    if arr.iter().all(Option::is_some) {
                        let idx = ws_idx as usize;
                        if idx < st.dup_completed.len() && st.dup_completed[idx].is_none() {
                            st.dup_completed[idx] =
                                Some(arr.into_iter().map(Option::unwrap).collect());
                            st.dup_completed_count += 1;
                        }
                    }
                }
            }
        }
    } else if use_search {
        // Selective posterior search path (V1): claim small batches of wall sets and evaluate via `play_duplicate_game`
        loop {
            let (done_cnt, batch_ws) = {
                let mut st = coord.shared.0.lock();
                if st.dup_completed_count >= n {
                    break;
                }
                let claim_n = if master_participates {
                    if st.workers.is_empty() { 16 } else { 4 }
                } else {
                    0
                };
                let mut claimed = st.claim_dup_wall_sets_locked(claim_n);
                if claimed.is_empty() && master_participates && st.dup_completed_count < n {
                    // Speculative straggler backup for in-flight leases older than 5 seconds
                    for rec in st.dup_leases.values() {
                        if rec.leased_at.elapsed() >= Duration::from_secs(5) {
                            for &ws in &rec.remaining_wall_sets {
                                if st.dup_completed[ws as usize].is_none() && claimed.len() < 4 {
                                    claimed.push(ws);
                                }
                            }
                        }
                    }
                }
                (st.dup_completed_count, claimed)
            };
            if done_cnt >= n {
                break;
            }
            if batch_ws.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.dup_completed_count < n {
                    cvar.wait_for(&mut st, Duration::from_millis(25));
                }
                continue;
            }
            let computed: Vec<(u32, Vec<SingleDuplicateGameResult>)> = batch_ws
                .into_par_iter()
                .map(|ws_idx| {
                    let wall_seed = cfg
                        .base_seed
                        .wrapping_add((ws_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                    let mut cluster = Vec::with_capacity(p_cnt);
                    for s in 0..(p_cnt as u8) {
                        cluster.push(play_duplicate_game(wall_seed, s, candidate, baseline, cfg));
                    }
                    (ws_idx, cluster)
                })
                .collect();
            let mut st = coord.shared.0.lock();
            if st.dup_job_id == job_id {
                for (ws_idx, cluster) in computed {
                    let idx = ws_idx as usize;
                    if idx < st.dup_completed.len() && st.dup_completed[idx].is_none() {
                        st.dup_completed[idx] = Some(cluster);
                        st.dup_completed_count += 1;
                    }
                }
            }
        }
    } else {
        // Vectorized rolling lockstep path on Master alongside remote Workers
        let same_engine = same_ptr && !cfg.anchor_zero_cond && cfg.gating == cfg.anchor_gating;
        let cand_rw = cfg.ruleset.rank_weights;
        let base_rw = if cfg.anchor_zero_cond {
            if cfg.ruleset.is_sanma() {
                RankWeights::TENHOU_SANMA
            } else {
                RankWeights::TENHOU
            }
        } else {
            cfg.ruleset.rank_weights
        };
        let max_slots = if !master_participates {
            0
        } else {
            (p_cnt * n).min(MAX_CONCURRENT_DUPLICATE_GAMES)
        };
        let mut slots: Vec<Option<ActiveDuplicateTable>> = (0..max_slots).map(|_| None).collect();
        let mut active_slots = 0usize;
        let mut local_flat_queue: VecDeque<usize> = VecDeque::new();
        let mut local_partial_quads: HashMap<usize, Vec<Option<SingleDuplicateGameResult>>> =
            HashMap::new();
        let mut awaiting_aivat: Vec<ActiveDuplicateTable> =
            Vec::with_capacity(AIVAT_FLUSH_THRESHOLD_TABLES + 32);
        let mut backup_dispatched: HashSet<u32> = HashSet::new();

        let store_flushed_local = |flushed: Vec<(usize, SingleDuplicateGameResult)>,
                                   partials: &mut HashMap<
            usize,
            Vec<Option<SingleDuplicateGameResult>>,
        >| {
            if flushed.is_empty() {
                return;
            }
            let mut completed_clusters = Vec::new();
            for (flat_idx, res) in flushed {
                let set_idx = flat_idx / p_cnt;
                let seat = flat_idx % p_cnt;
                let entry = partials.entry(set_idx).or_insert_with(|| vec![None; p_cnt]);
                entry[seat] = Some(res);
                if entry.iter().all(Option::is_some) {
                    let full = partials.remove(&set_idx).unwrap();
                    completed_clusters.push((
                        set_idx,
                        full.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
                    ));
                }
            }
            if !completed_clusters.is_empty() {
                let mut st = coord.shared.0.lock();
                if st.dup_job_id == job_id {
                    for (set_idx, cluster) in completed_clusters {
                        if set_idx < st.dup_completed.len() && st.dup_completed[set_idx].is_none() {
                            st.dup_completed[set_idx] = Some(cluster);
                            st.dup_completed_count += 1;
                        }
                    }
                }
            }
        };

        loop {
            let all_done = {
                let st = coord.shared.0.lock();
                st.dup_completed_count >= n
            };
            if all_done {
                break;
            }

            if max_slots > 0 {
                let target_active = if coord.connected_workers() > 0 {
                    max_slots.min(256)
                } else {
                    max_slots
                };
                if active_slots + local_flat_queue.len() < target_active {
                    let need_ws = ((target_active - (active_slots + local_flat_queue.len()))
                        / p_cnt)
                        .clamp(1, 32);
                    let claimed_ws = {
                        let mut st = coord.shared.0.lock();
                        let mut c = st.claim_dup_wall_sets_locked(need_ws);
                        if c.is_empty()
                            && active_slots == 0
                            && local_flat_queue.is_empty()
                            && awaiting_aivat.is_empty()
                            && st.dup_completed_count < n
                        {
                            // Speculative tail backup if a remote Worker holds straggler wall sets for > 3s
                            for rec in st.dup_leases.values() {
                                if rec.leased_at.elapsed() >= Duration::from_secs(3) {
                                    for &ws in &rec.remaining_wall_sets {
                                        if st.dup_completed[ws as usize].is_none()
                                            && !backup_dispatched.contains(&ws)
                                            && c.len() < 16
                                        {
                                            backup_dispatched.insert(ws);
                                            c.push(ws);
                                        }
                                    }
                                }
                            }
                        }
                        c
                    };
                    for ws in claimed_ws {
                        let base_flat = (ws as usize) * p_cnt;
                        for s in 0..p_cnt {
                            local_flat_queue.push_back(base_flat + s);
                        }
                    }
                }

                if !local_flat_queue.is_empty() && active_slots < max_slots {
                    let mut to_init = Vec::new();
                    for (slot_idx, slot_opt) in slots.iter().enumerate() {
                        if slot_opt.is_none() {
                            if let Some(flat_idx) = local_flat_queue.pop_front() {
                                to_init.push((slot_idx, flat_idx));
                            } else {
                                break;
                            }
                        }
                    }
                    let inited: Vec<(usize, ActiveDuplicateTable)> = to_init
                        .into_par_iter()
                        .map(|(s_idx, f_idx)| (s_idx, init_duplicate_table(f_idx, cfg)))
                        .collect();
                    for (s_idx, tbl) in inited {
                        slots[s_idx] = Some(tbl);
                        active_slots += 1;
                    }
                }
            }

            if active_slots == 0 {
                if !awaiting_aivat.is_empty() {
                    let flushed = flush_dist_dup_aivat(
                        &mut awaiting_aivat,
                        base_eng,
                        cand_rw,
                        cfg.anchor_gating,
                    );
                    store_flushed_local(flushed, &mut local_partial_quads);
                    continue;
                }
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.dup_completed_count < n {
                    cvar.wait_for(&mut st, Duration::from_millis(20));
                }
                continue;
            }

            let first_pass: Vec<(usize, Option<PendingDupDecision>)> = slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(slot_idx, slot_opt)| {
                    slot_opt
                        .as_mut()
                        .map(|tbl| (slot_idx, advance_duplicate_table_to_neural(slot_idx, tbl)))
                })
                .collect();

            let mut pending = Vec::with_capacity(active_slots);
            for (slot_idx, dec_opt) in first_pass {
                if let Some(dec) = dec_opt {
                    pending.push(dec);
                } else {
                    let done_tbl = slots[slot_idx].take().expect("finished dup slot occupied");
                    active_slots -= 1;
                    awaiting_aivat.push(done_tbl);
                }
            }

            if awaiting_aivat.len() >= AIVAT_FLUSH_THRESHOLD_TABLES
                || (active_slots == 0 && !awaiting_aivat.is_empty())
            {
                let flushed =
                    flush_dist_dup_aivat(&mut awaiting_aivat, base_eng, cand_rw, cfg.anchor_gating);
                store_flushed_local(flushed, &mut local_partial_quads);
            }

            if pending.is_empty() {
                continue;
            }

            let p_len = pending.len();
            let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; max_slots];

            if same_engine {
                let mut pubs = Vec::with_capacity(p_len);
                let mut masks = Vec::with_capacity(p_len);
                for req in &pending {
                    pubs.push(req.pub_obs.clone());
                    masks.push(req.legal_mask);
                }
                let outs = forward_dup_chunked(cand_eng, &pubs, &masks, cand_rw, cfg.gating);
                for (req, out) in pending.into_iter().zip(outs) {
                    chosen_by_slot[req.slot] = Some((req.seat, out.greedy_action(req.legal_mask)));
                }
            } else {
                let mut c_reqs = Vec::with_capacity(p_len / 3 + 4);
                let mut c_pubs = Vec::with_capacity(p_len / 3 + 4);
                let mut c_masks = Vec::with_capacity(p_len / 3 + 4);

                let mut b_reqs = Vec::with_capacity(p_len);
                let mut b_pubs = Vec::with_capacity(p_len);
                let mut b_masks = Vec::with_capacity(p_len);

                for req in pending {
                    if req.is_cand {
                        c_pubs.push(req.pub_obs);
                        c_masks.push(req.legal_mask);
                        c_reqs.push((req.slot, req.seat, req.legal_mask));
                    } else {
                        b_pubs.push(req.pub_obs);
                        b_masks.push(req.legal_mask);
                        b_reqs.push((req.slot, req.seat, req.legal_mask));
                    }
                }

                if !c_reqs.is_empty() {
                    let c_outs =
                        forward_dup_chunked(cand_eng, &c_pubs, &c_masks, cand_rw, cfg.gating);
                    for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                        chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                    }
                }
                if !b_reqs.is_empty() {
                    let b_outs = forward_dup_chunked(
                        base_eng,
                        &b_pubs,
                        &b_masks,
                        base_rw,
                        cfg.anchor_gating,
                    );
                    for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                        chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                    }
                }
            }

            slots
                .par_iter_mut()
                .zip(chosen_by_slot.into_par_iter())
                .for_each(|(slot_opt, act_opt)| {
                    if let (Some(tbl), Some((seat, chosen))) = (slot_opt.as_mut(), act_opt) {
                        let ok = tbl.game.kyoku.apply_action(seat, chosen);
                        debug_assert!(ok, "greedy legal action must always succeed");
                    }
                });
        }
    }

    // Collect `0..n` completed wall-set clusters in exact deterministic order
    let raw_outcomes: Vec<SingleDuplicateGameResult> = {
        let mut st = coord.shared.0.lock();
        let mut flat = Vec::with_capacity(p_cnt * n);
        for (ws_idx, slot) in st.dup_completed.iter_mut().enumerate().take(n) {
            let cluster = slot
                .take()
                .unwrap_or_else(|| panic!("duplicate wall_set {ws_idx} missing at finalize"));
            flat.extend(cluster);
        }
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        flat
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

// ============================================================================
// Distributed Worker Client (`janri worker --connect <ws://...|wss://...>`)
// ============================================================================

/// Configuration for [`run_worker`] (`janri worker`).
#[derive(Clone, Debug)]
pub struct WorkerClientConfig {
    pub connect_url: String,
    pub auth_token: Option<String>,
    pub worker_name: String,
    pub use_cuda: bool,
    pub cuda_device: usize,
    pub use_bf16: bool,
    /// Rolling concurrent self-play / duplicate tables maintained locally (`256` default).
    pub num_envs: usize,
    /// Directory caching immutable league / anchor checkpoints (`SHA-256` keyed).
    pub cache_dir: PathBuf,
    /// Optional cap on reconnect sessions (`None` = auto-reconnect indefinitely).
    pub max_sessions: Option<usize>,
    /// External cancellation flag (allows clean shutdown or simulated hot-unplug in tests).
    pub stop_flag: Arc<AtomicBool>,
}

impl Default for WorkerClientConfig {
    fn default() -> Self {
        Self {
            connect_url: "ws://127.0.0.1:7878".to_string(),
            auth_token: None,
            worker_name: "janri-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 256,
            cache_dir: PathBuf::from(".janri_worker_cache"),
            max_sessions: None,
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }
}

struct WorkerModelCache {
    cache_dir: PathBuf,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
    wire_dtype: SafetensorsDtype,
    /// In-RAM / in-VRAM loaded engines (`model_key -> (Arc<InferenceEngine>, is_disk_cached)`).
    engines: HashMap<String, (Arc<InferenceEngine>, bool)>,
    /// Most recently received transient primary model (`cache_on_disk == false`) `(model_key, raw_safetensors_bytes)`.
    transient_base: Option<(String, Arc<Vec<u8>>)>,
    /// Latest raw `.safetensors` bytes indexed by `tensor_data_section.len()` (`<= 2` entries:
    /// `has_oracle_critic = true` and `has_oracle_critic = false`, ~100 MiB total RAM).
    bases_by_data_len: HashMap<usize, (String, Arc<Vec<u8>>)>,
}

impl WorkerModelCache {
    fn new(cache_dir: PathBuf, use_cuda: bool, cuda_device: usize, use_bf16: bool) -> Self {
        Self {
            cache_dir,
            use_cuda,
            cuda_device,
            use_bf16,
            wire_dtype: if use_bf16 {
                SafetensorsDtype::BF16
            } else {
                SafetensorsDtype::F32
            },
            engines: HashMap::new(),
            transient_base: None,
            bases_by_data_len: HashMap::new(),
        }
    }

    fn set_wire_bf16(&mut self, wire_bf16: bool) {
        let dt = if wire_bf16 {
            SafetensorsDtype::BF16
        } else {
            SafetensorsDtype::F32
        };
        if self.wire_dtype != dt {
            self.wire_dtype = dt;
            self.transient_base = None;
            self.bases_by_data_len.clear();
        }
    }

    fn clear_xor_bases(&mut self) {
        self.transient_base = None;
        self.bases_by_data_len.clear();
    }

    fn candidate_base_keys(&self) -> (Option<String>, Vec<String>) {
        let primary = self.transient_base.as_ref().map(|(k, _)| k.clone());
        let mut all = Vec::with_capacity(self.bases_by_data_len.len() + 1);
        if let Some(ref pk) = primary {
            all.push(pk.clone());
        }
        for (k, _) in self.bases_by_data_len.values() {
            if !all.contains(k) {
                all.push(k.clone());
            }
        }
        (primary, all)
    }

    fn lookup_base_bytes(&self, base_key: &str) -> Option<&[u8]> {
        if let Some((ref k, ref b)) = self.transient_base
            && k == base_key
        {
            return Some(b.as_slice());
        }
        for (k, b) in self.bases_by_data_len.values() {
            if k == base_key {
                return Some(b.as_slice());
            }
        }
        None
    }

    fn disk_path(&self, model_key: &str) -> PathBuf {
        let safe: String = model_key
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        self.cache_dir.join(format!("{safe}.safetensors.gz"))
    }

    fn get_or_try_load_disk(&mut self, model_key: &str) -> Option<Arc<InferenceEngine>> {
        if let Some((eng, _)) = self.engines.get(model_key) {
            return Some(Arc::clone(eng));
        }
        let path = self.disk_path(model_key);
        if path.is_file()
            && let Ok(gz_bytes) = fs::read(&path)
            && let Ok(st_bytes) = gzip_decompress(&gz_bytes)
            && let Ok(weights) = JanriWeights::load_safetensors_from_bytes(&st_bytes)
            && let Ok(eng) = InferenceEngine::from_weights_on_device(
                weights,
                self.use_cuda,
                self.cuda_device,
                self.use_bf16,
            )
        {
            if let Ok((_, data_sec)) = split_safetensors_header_and_data(&st_bytes) {
                let dlen = data_sec.len();
                self.bases_by_data_len
                    .entry(dlen)
                    .or_insert_with(|| (model_key.to_string(), Arc::new(st_bytes)));
            }
            let arc = Arc::new(eng);
            self.engines
                .insert(model_key.to_string(), (Arc::clone(&arc), true));
            return Some(arc);
        }
        None
    }

    fn insert_downloaded(
        &mut self,
        model_key: String,
        cache_on_disk: bool,
        is_xor_delta: bool,
        payload_gz: &[u8],
    ) -> Result<Arc<InferenceEngine>> {
        let st_bytes = if is_xor_delta {
            decode_safetensors_xor_delta_gz(payload_gz, |bk| self.lookup_base_bytes(bk))?
        } else {
            gzip_decompress(payload_gz)?
        };
        let weights = JanriWeights::load_safetensors_from_bytes(&st_bytes)?;
        let actual_key = hash_janri_weights(&weights, self.wire_dtype);
        if actual_key != model_key {
            bail!(
                "downloaded model canonical hash mismatch (is_xor_delta={is_xor_delta}): got {actual_key}, expected {model_key}"
            );
        }

        let (_, data_sec) = split_safetensors_header_and_data(&st_bytes)?;
        let data_len = data_sec.len();
        let st_arc = Arc::new(st_bytes);
        if !cache_on_disk {
            self.transient_base = Some((model_key.clone(), Arc::clone(&st_arc)));
        }
        self.bases_by_data_len
            .insert(data_len, (model_key.clone(), Arc::clone(&st_arc)));

        if self.use_cuda {
            eprintln!(
                "[janri-worker] synced model {}.. ({}, {:.2} MiB wire -> {:.2} MiB safetensors)",
                &model_key[..model_key.len().min(12)],
                if is_xor_delta { "XOR-delta" } else { "full" },
                (payload_gz.len() as f64) / (1024.0 * 1024.0),
                (st_arc.len() as f64) / (1024.0 * 1024.0),
            );
        }

        if cache_on_disk {
            let _ = fs::create_dir_all(&self.cache_dir);
            let dst = self.disk_path(&model_key);
            let tmp = self.cache_dir.join(format!(
                ".tmp_{}_{}.gz",
                std::process::id(),
                &model_key[..model_key.len().min(16)]
            ));
            let disk_gz_cow: std::borrow::Cow<'_, [u8]> = if is_xor_delta {
                std::borrow::Cow::Owned(gzip_compress_fast(&st_arc)?)
            } else {
                std::borrow::Cow::Borrowed(payload_gz)
            };
            if fs::write(&tmp, &*disk_gz_cow).is_ok() {
                let _ = fs::rename(&tmp, &dst);
            }
            self.cap_disk_cache_files(48);
        }
        let eng = Arc::new(InferenceEngine::from_weights_on_device(
            weights,
            self.use_cuda,
            self.cuda_device,
            self.use_bf16,
        )?);
        self.engines
            .insert(model_key, (Arc::clone(&eng), cache_on_disk));
        Ok(eng)
    }

    /// Promote an already-resident RAM/VRAM model (such as a `challenger` just evaluated in `DuplicateEval`
    /// that subsequently entered `OpponentLeague` or became `Magnet`) to disk-backed immutable status
    /// so `retain_active_and_cap_ram` never evicts it without a `.safetensors.gz` disk backup.
    fn promote_immutable_to_disk(&mut self, model_key: &str) {
        let needs_disk_write = match self.engines.get_mut(model_key) {
            Some((_, disk_cached)) if !*disk_cached => {
                *disk_cached = true;
                !self.disk_path(model_key).is_file()
            }
            _ => false,
        };
        if needs_disk_write {
            let raw_opt: Option<Vec<u8>> = self
                .lookup_base_bytes(model_key)
                .map(|b| b.to_vec())
                .or_else(|| {
                    self.engines.get(model_key).and_then(|(eng, _)| {
                        eng.export_weights()
                            .to_safetensors_bytes(self.wire_dtype, false)
                            .ok()
                    })
                });
            if let Some(raw_st) = raw_opt
                && let Ok(gz) = gzip_compress_fast(&raw_st)
            {
                let _ = fs::create_dir_all(&self.cache_dir);
                let dst = self.disk_path(model_key);
                let tmp = self.cache_dir.join(format!(
                    ".tmp_prom_{}_{}.gz",
                    std::process::id(),
                    &model_key[..model_key.len().min(16)]
                ));
                if fs::write(&tmp, &gz).is_ok() {
                    let _ = fs::rename(&tmp, &dst);
                }
                self.cap_disk_cache_files(48);
            }
        }
    }

    /// Prune transient (`!cache_on_disk`) models not referenced by `retain_keys`, and cap total in-VRAM
    /// cached models so Worker VRAM remains strictly bounded (`< 2.5 GiB`) across multi-thousand-epoch runs.
    fn retain_active_and_cap_ram(&mut self, retain_keys: &HashSet<String>) {
        for (k, (eng, _)) in &self.engines {
            if !retain_keys.contains(k) {
                eng.v2_pool_clear();
            }
        }
        self.engines
            .retain(|k, (_, disk_cached)| *disk_cached || retain_keys.contains(k));
        while self.engines.len() > 6 {
            let Some(evict_key) = self
                .engines
                .keys()
                .find(|k| !retain_keys.contains(*k))
                .cloned()
            else {
                break;
            };
            if let Some((ev_eng, _)) = self.engines.remove(&evict_key) {
                ev_eng.v2_pool_clear();
            }
        }
    }

    fn cap_disk_cache_files(&self, max_files: usize) {
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, std::time::SystemTime)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gz") {
                    let mtime = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    Some((p, mtime))
                } else {
                    None
                }
            })
            .collect();
        if files.len() > max_files {
            files.sort_by_key(|(_, t)| *t);
            let remove_n = files.len() - max_files;
            for (p, _) in files.into_iter().take(remove_n) {
                let _ = fs::remove_file(p);
            }
        }
    }
}

#[derive(Clone)]
struct ReadySelfPlaySpec {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    max_epoch_lag: u64,
    sp_cfg: SelfPlayConfig,
    learner_eng: Arc<InferenceEngine>,
    ref_anchor_eng: Option<Arc<InferenceEngine>>,
    league_spec: Option<LeagueSamplingSpec>,
    opp_engines: Vec<Option<Arc<InferenceEngine>>>,
}

#[derive(Clone)]
struct ReadyV2SelfPlaySpec {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    max_epoch_lag: u64,
    v2_sp_cfg: V2SelfPlayConfig,
    learner_eng: Arc<InferenceEngine>,
    league_spec: Option<LeagueSamplingSpec>,
    opp_engines: Vec<Option<Arc<InferenceEngine>>>,
}

#[derive(Clone)]
struct ReadyDuplicateSpec {
    job_id: u64,
    dup_cfg: DuplicateConfig,
    challenger_eng: Arc<InferenceEngine>,
    anchor_eng: Arc<InferenceEngine>,
}

enum ComputeJobCmd {
    Idle,
    ActivateSelfPlay(ReadySelfPlaySpec),
    ActivateV2SelfPlay(ReadyV2SelfPlaySpec),
    ActivateDuplicate(ReadyDuplicateSpec),
    GrantSelfPlay {
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        lease_id: u64,
        seeds: Vec<u32>,
    },
    GrantDuplicate {
        job_id: u64,
        lease_id: u64,
        wall_sets: Vec<u32>,
    },
    RevokeLeases(Vec<u64>),
    Shutdown,
}

enum ComputeResultMsg {
    NeedMoreLeases {
        job_id: u64,
        max_items: usize,
    },
    SelfPlayGames(Vec<CompactSelfPlayGame>),
    V2SelfPlayGames(Vec<CompactV2SelfPlayGame>),
    DuplicateWallSets {
        job_id: u64,
        lease_id: u64,
        items: Vec<(u32, Vec<SingleDuplicateGameResult>)>,
    },
    Status {
        active_tables: usize,
        completed_games: u64,
    },
}

struct PartialWeightDownload {
    cache_on_disk: bool,
    is_xor_delta: bool,
    total_chunks: u32,
    received_chunks: u32,
    chunks: Vec<Option<Vec<u8>>>,
}

fn set_maybe_tls_read_timeout(
    ws: &WebSocket<MaybeTlsStream<TcpStream>>,
    timeout: Option<Duration>,
) {
    match ws.get_ref() {
        MaybeTlsStream::Plain(s) => {
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(timeout);
        }
        MaybeTlsStream::Rustls(tls) => {
            let _ = tls.sock.set_nodelay(true);
            let _ = tls.sock.set_read_timeout(timeout);
        }
        _ => {}
    }
}

/// Reliable outbound WebSocket send over `ws://` & `rustls` `wss://`:
/// Temporarily widens the underlying `TcpStream` read timeout (preventing the 15ms poll timeout
/// from aborting `rustls::StreamOwned::complete_io` during TLS write backpressure) and flushes
/// `tungstenite`'s queued frame buffer across transient `WouldBlock / TimedOut` conditions.
fn ws_send_worker(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, msg: Message) -> Result<()> {
    set_maybe_tls_read_timeout(ws, Some(Duration::from_secs(45)));
    let mut res = ws.send(msg);
    let deadline = Instant::now() + Duration::from_secs(45);
    while let Err(WsError::Io(ref io_err)) = res {
        if matches!(
            io_err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ) && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
            res = ws.flush();
        } else {
            break;
        }
    }
    set_maybe_tls_read_timeout(ws, Some(Duration::from_millis(15)));
    res.map_err(Into::into)
}

fn required_model_keys_for_job(job: &ActiveJobSpec) -> Vec<String> {
    let mut keys = Vec::new();
    match job {
        ActiveJobSpec::Idle => {}
        ActiveJobSpec::SelfPlay {
            learner_key,
            ref_anchor_key,
            league_spec,
            ..
        } => {
            keys.push(learner_key.clone());
            if let Some(rk) = ref_anchor_key
                && !keys.contains(rk)
            {
                keys.push(rk.clone());
            }
            if let Some(spec) = league_spec {
                for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter()) {
                    if prob > 0.0 && !keys.contains(hk) {
                        keys.push(hk.clone());
                    }
                }
            }
        }
        ActiveJobSpec::V2SelfPlay {
            learner_key,
            league_spec,
            ..
        } => {
            keys.push(learner_key.clone());
            if let Some(spec) = league_spec {
                for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter()) {
                    if prob > 0.0 && !keys.contains(hk) {
                        keys.push(hk.clone());
                    }
                }
            }
        }
        ActiveJobSpec::DuplicateEval {
            challenger_key,
            anchor_key,
            ..
        } => {
            keys.push(challenger_key.clone());
            if anchor_key != challenger_key {
                keys.push(anchor_key.clone());
            }
        }
    }
    keys
}

/// Connect to a `WorkerCoordinator` over `ws://` or `wss://` (with automatic exponential-backoff
/// reconnect unless `max_sessions` or `stop_flag` terminates execution) and execute GPU/CPU rollouts.
pub fn run_worker(cfg: WorkerClientConfig) -> Result<()> {
    let model_cache = Arc::new(RwLock::new(WorkerModelCache::new(
        cfg.cache_dir.clone(),
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )));

    let device_info = if cfg.use_cuda {
        format!(
            "CUDA:{} ({})",
            cfg.cuda_device,
            if cfg.use_bf16 { "BF16" } else { "FP32" }
        )
    } else {
        "CPU (FP32)".to_string()
    };

    let (cmd_tx, cmd_rx) = unbounded::<ComputeJobCmd>();
    let (res_tx, res_rx) = unbounded::<ComputeResultMsg>();
    let compute_stop = Arc::clone(&cfg.stop_flag);
    let worker_num_envs = cfg.num_envs.max(1);

    // Persistent GPU/CPU rollout thread survives transient WebSocket / tunnel reconnects so
    // in-flight Hanchan tables keep advancing on GPU with 0 lost compute!
    let compute_thread = thread::Builder::new()
        .name("janri-worker-compute".to_string())
        .stack_size(WORKER_THREAD_STACK_BYTES)
        .spawn(move || {
            run_worker_compute_loop(worker_num_envs, cmd_rx, res_tx, compute_stop);
        })
        .context("failed to spawn janri-worker-compute thread")?;

    let worker_instance_id = rand::random::<u64>() | 1;
    let mut pending_outbound_frames: VecDeque<Vec<u8>> = VecDeque::new();
    let mut sessions_run = 0usize;
    let mut backoff_ms = 250u64;
    let mut fatal_err: Option<anyhow::Error> = None;

    while !cfg.stop_flag.load(Ordering::Relaxed) {
        if let Some(max_s) = cfg.max_sessions
            && sessions_run >= max_s
        {
            break;
        }
        sessions_run += 1;

        match run_single_worker_session(
            &cfg,
            &device_info,
            worker_instance_id,
            &model_cache,
            &cmd_tx,
            &res_rx,
            &mut pending_outbound_frames,
        ) {
            Ok(()) => {
                backoff_ms = 250;
            }
            Err(err) => {
                if cfg.stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                if err.downcast_ref::<FatalWorkerAuthError>().is_some() {
                    fatal_err = Some(err);
                    break;
                }
                if cfg.max_sessions.is_some_and(|m| sessions_run >= m) {
                    fatal_err = Some(err);
                    break;
                }
                eprintln!(
                    "[janri-worker] session disconnected ({err:#}); reconnecting in {backoff_ms}ms (GPU tables still running)..."
                );
            }
        }

        if cfg.stop_flag.load(Ordering::Relaxed)
            || cfg.max_sessions.is_some_and(|m| sessions_run >= m)
        {
            break;
        }
        let sleep_until = Instant::now() + Duration::from_millis(backoff_ms);
        while Instant::now() < sleep_until && !cfg.stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(25));
        }
        backoff_ms = (backoff_ms * 2).min(10_000);
    }

    let _ = cmd_tx.send(ComputeJobCmd::Shutdown);
    let _ = compute_thread.join();
    if let Some(err) = fatal_err {
        return Err(err);
    }
    Ok(())
}

fn flush_pending_worker_frames(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    pending_outbound_frames: &mut VecDeque<Vec<u8>>,
) -> Result<()> {
    while let Some(front) = pending_outbound_frames.front() {
        let msg = Message::Binary(front.clone().into());
        ws_send_worker(ws, msg)?;
        pending_outbound_frames.pop_front();
    }
    Ok(())
}

fn enqueue_pending_worker_frame(pending_outbound_frames: &mut VecDeque<Vec<u8>>, frame: Vec<u8>) {
    const MAX_PENDING_OUTBOUND_FRAMES: usize = 1024;
    if pending_outbound_frames.len() >= MAX_PENDING_OUTBOUND_FRAMES {
        pending_outbound_frames.pop_front();
    }
    pending_outbound_frames.push_back(frame);
}

fn run_single_worker_session(
    cfg: &WorkerClientConfig,
    device_info: &str,
    worker_instance_id: u64,
    model_cache: &Arc<RwLock<WorkerModelCache>>,
    cmd_tx: &Sender<ComputeJobCmd>,
    res_rx: &Receiver<ComputeResultMsg>,
    pending_outbound_frames: &mut VecDeque<Vec<u8>>,
) -> Result<()> {
    let mut req = cfg
        .connect_url
        .as_str()
        .into_client_request()
        .with_context(|| format!("invalid WebSocket URL '{}'", cfg.connect_url))?;
    if let Some(ref tok) = cfg.auth_token
        && !tok.trim().is_empty()
    {
        let clean = tok
            .trim()
            .strip_prefix("Bearer ")
            .unwrap_or(tok.trim())
            .trim();
        if let Ok(hv) = HeaderValue::from_str(&format!("Bearer {clean}")) {
            req.headers_mut().insert("Authorization", hv);
        }
    }

    let (mut ws, _resp) = match tungstenite::connect(req) {
        Ok(pair) => pair,
        Err(WsError::Http(resp)) if resp.status() == StatusCode::UNAUTHORIZED => {
            return Err(anyhow::Error::new(FatalWorkerAuthError(
                "authentication rejected (HTTP 401 Unauthorized)".to_string(),
            )));
        }
        Err(e) => {
            return Err(e).with_context(|| format!("failed connecting to {}", cfg.connect_url));
        }
    };
    set_maybe_tls_read_timeout(&ws, Some(Duration::from_secs(10)));

    let hello = WorkerToCoordMsg::Hello {
        protocol_version: DISTRIBUTED_PROTOCOL_VERSION,
        token: cfg.auth_token.clone().unwrap_or_default(),
        worker_name: cfg.worker_name.clone(),
        device_info: device_info.to_string(),
        num_envs: cfg.num_envs.max(1),
        instance_id: worker_instance_id,
    };
    ws.send(Message::Text(serde_json::to_string(&hello)?.into()))?;

    let welcome = ws.read().context("failed reading Coordinator Welcome")?;
    match welcome {
        Message::Text(txt) => match serde_json::from_str::<CoordToWorkerMsg>(txt.as_ref())? {
            CoordToWorkerMsg::Welcome {
                worker_id,
                wire_bf16,
                revoked_lease_ids,
            } => {
                model_cache.write().set_wire_bf16(wire_bf16);
                if !revoked_lease_ids.is_empty() {
                    let _ = cmd_tx.send(ComputeJobCmd::RevokeLeases(revoked_lease_ids));
                }
                eprintln!(
                    "[janri-worker] connected to {} as worker #{worker_id} ({device_info}, num_envs={}, wire_bf16={wire_bf16})",
                    cfg.connect_url,
                    cfg.num_envs.max(1)
                );
            }
            CoordToWorkerMsg::Reject { reason } => {
                return Err(anyhow::Error::new(FatalWorkerAuthError(format!(
                    "coordinator rejected worker: {reason}"
                ))));
            }
            other => bail!("unexpected handshake message from coordinator: {other:?}"),
        },
        other => bail!("unexpected non-text handshake frame: {other:?}"),
    }

    set_maybe_tls_read_timeout(&ws, Some(Duration::from_millis(15)));

    // Immediately retransmit any completed result frames whose `ws_send_worker` failed on the
    // previous dropped WebSocket connection (`sp_completed_keys` & `dup_completed` deduplicate).
    flush_pending_worker_frames(&mut ws, pending_outbound_frames)?;

    let mut pending_job: Option<ActiveJobSpec> = None;
    let mut prev_epoch_retain_keys: Vec<String> = Vec::new();
    let mut last_sp_retain_keys: Vec<String> = Vec::new();
    let mut active_job_id: u64 = 0;
    let mut lease_in_flight = false;
    let mut lease_retry_after: Option<Instant> = None;
    let mut downloads: HashMap<String, PartialWeightDownload> = HashMap::new();
    let mut requested_models: HashSet<String> = HashSet::new();

    let mut last_heartbeat = Instant::now();
    let mut latest_active_tables = 0usize;
    let mut latest_completed_games = 0u64;

    let try_activate_pending_job = |pending_job: &mut Option<ActiveJobSpec>,
                                    prev_retain: &mut Vec<String>,
                                    last_sp_retain: &mut Vec<String>,
                                    active_job_id: &mut u64,
                                    lease_in_flight: &mut bool,
                                    lease_retry_after: &mut Option<Instant>,
                                    requested_models: &mut HashSet<String>,
                                    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>|
     -> Result<()> {
        let Some(job) = pending_job.as_ref() else {
            return Ok(());
        };
        let req_keys = required_model_keys_for_job(job);
        let mut missing = Vec::new();
        let (base_model_key, base_model_keys) = {
            let mut cache = model_cache.write();
            for k in &req_keys {
                if cache.get_or_try_load_disk(k).is_none() {
                    missing.push(k.clone());
                }
            }
            cache.candidate_base_keys()
        };
        if !missing.is_empty() {
            if requested_models.is_empty() {
                let next_k = missing.into_iter().next().unwrap();
                requested_models.insert(next_k.clone());
                let fetch = WorkerToCoordMsg::FetchModel {
                    model_key: next_k,
                    base_model_key,
                    base_model_keys,
                };
                ws_send_worker(ws, Message::Text(serde_json::to_string(&fetch)?.into()))?;
            }
            return Ok(());
        }

        // All required models for `job` are loaded in RAM/VRAM! Activate immediately on compute thread!
        let job_owned = pending_job.take().unwrap();
        let mut keep_set: HashSet<String> = prev_retain
            .iter()
            .chain(last_sp_retain.iter())
            .cloned()
            .collect();
        for k in &req_keys {
            keep_set.insert(k.clone());
        }
        if matches!(
            job_owned,
            ActiveJobSpec::SelfPlay { .. } | ActiveJobSpec::V2SelfPlay { .. }
        ) {
            *last_sp_retain = req_keys.clone();
        }
        *prev_retain = req_keys;

        match job_owned {
            ActiveJobSpec::Idle => {
                *active_job_id = 0;
                *lease_in_flight = false;
                *lease_retry_after = Some(Instant::now() + Duration::from_secs(3600));
                let _ = cmd_tx.send(ComputeJobCmd::Idle);
            }
            ActiveJobSpec::SelfPlay {
                job_id,
                epoch_rev,
                generation_id,
                max_epoch_lag,
                sp_cfg,
                learner_key,
                ref_anchor_key,
                league_spec,
            } => {
                let mut cache = model_cache.write();
                let learner_eng = cache
                    .get_or_try_load_disk(&learner_key)
                    .expect("verified learner_key loaded");
                let ref_anchor_eng = ref_anchor_key.as_ref().map(|rk| {
                    cache.promote_immutable_to_disk(rk);
                    cache
                        .get_or_try_load_disk(rk)
                        .expect("verified anchor loaded")
                });
                let mut opp_engines = Vec::new();
                if let Some(ref spec) = league_spec {
                    opp_engines.reserve(spec.entry_models.len());
                    for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter())
                    {
                        if prob > 0.0 {
                            cache.promote_immutable_to_disk(hk);
                            opp_engines.push(cache.get_or_try_load_disk(hk));
                        } else {
                            opp_engines.push(None);
                        }
                    }
                }
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateSelfPlay(ReadySelfPlaySpec {
                    job_id,
                    epoch_rev,
                    generation_id,
                    max_epoch_lag: max_epoch_lag.max(1),
                    sp_cfg,
                    learner_eng,
                    ref_anchor_eng,
                    league_spec,
                    opp_engines,
                }));
            }
            ActiveJobSpec::V2SelfPlay {
                job_id,
                epoch_rev,
                generation_id,
                max_epoch_lag,
                v2_sp_cfg,
                learner_key,
                league_spec,
            } => {
                let mut cache = model_cache.write();
                let learner_eng = cache
                    .get_or_try_load_disk(&learner_key)
                    .expect("verified V2 learner_key loaded");
                let mut opp_engines = Vec::new();
                if let Some(ref spec) = league_spec {
                    opp_engines.reserve(spec.entry_models.len());
                    for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter())
                    {
                        if prob > 0.0 {
                            cache.promote_immutable_to_disk(hk);
                            opp_engines.push(cache.get_or_try_load_disk(hk));
                        } else {
                            opp_engines.push(None);
                        }
                    }
                }
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateV2SelfPlay(ReadyV2SelfPlaySpec {
                    job_id,
                    epoch_rev,
                    generation_id,
                    max_epoch_lag: max_epoch_lag.max(1),
                    v2_sp_cfg,
                    learner_eng,
                    league_spec,
                    opp_engines,
                }));
            }
            ActiveJobSpec::DuplicateEval {
                job_id,
                dup_cfg,
                challenger_key,
                anchor_key,
            } => {
                let mut cache = model_cache.write();
                if anchor_key != challenger_key {
                    cache.promote_immutable_to_disk(&anchor_key);
                }
                let challenger_eng = cache
                    .get_or_try_load_disk(&challenger_key)
                    .expect("verified challenger_key loaded");
                let anchor_eng = cache
                    .get_or_try_load_disk(&anchor_key)
                    .expect("verified anchor_key loaded");
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateDuplicate(ReadyDuplicateSpec {
                    job_id,
                    dup_cfg,
                    challenger_eng,
                    anchor_eng,
                }));
            }
        }
        Ok(())
    };

    let mut session_err: Option<anyhow::Error> = None;

    while !cfg.stop_flag.load(Ordering::Relaxed) {
        // 1. Drain completed trajectories / lease prefetch requests from compute thread
        while let Ok(rmsg) = res_rx.try_recv() {
            match rmsg {
                ComputeResultMsg::NeedMoreLeases { job_id, max_items } => {
                    let retry_ready = lease_retry_after.is_none_or(|t| Instant::now() >= t);
                    if job_id == active_job_id && !lease_in_flight && retry_ready {
                        lease_in_flight = true;
                        let req_msg = WorkerToCoordMsg::RequestLease { job_id, max_items };
                        if let Err(e) = ws_send_worker(
                            &mut ws,
                            Message::Text(serde_json::to_string(&req_msg)?.into()),
                        ) {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::SelfPlayGames(games) => {
                    if !games.is_empty() {
                        let frame = encode_self_play_batch_frame(&games)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::V2SelfPlayGames(games) => {
                    if !games.is_empty() {
                        let frame = encode_v2_self_play_batch_frame(&games)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::DuplicateWallSets {
                    job_id,
                    lease_id,
                    items,
                } => {
                    if !items.is_empty() {
                        let frame = encode_duplicate_batch_frame(job_id, lease_id, &items)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::Status {
                    active_tables,
                    completed_games,
                } => {
                    latest_active_tables = active_tables;
                    latest_completed_games = completed_games;
                }
            }
        }
        if session_err.is_some() {
            break;
        }

        // 2. Periodic heartbeat
        if last_heartbeat.elapsed() >= Duration::from_secs(8) {
            last_heartbeat = Instant::now();
            let hb = WorkerToCoordMsg::Heartbeat {
                active_tables: latest_active_tables,
                completed_games: latest_completed_games,
            };
            if let Err(e) =
                ws_send_worker(&mut ws, Message::Text(serde_json::to_string(&hb)?.into()))
            {
                session_err = Some(e);
                break;
            }
        }

        // 3. Read incoming Coordinator messages / WeightChunk binary frames
        match ws.read() {
            Ok(msg) => match msg {
                Message::Text(txt) => {
                    let cmsg: CoordToWorkerMsg = serde_json::from_str(txt.as_ref())?;
                    match cmsg {
                        CoordToWorkerMsg::JobUpdate { job } => {
                            requested_models.clear();
                            pending_job = Some(job);
                            try_activate_pending_job(
                                &mut pending_job,
                                &mut prev_epoch_retain_keys,
                                &mut last_sp_retain_keys,
                                &mut active_job_id,
                                &mut lease_in_flight,
                                &mut lease_retry_after,
                                &mut requested_models,
                                &mut ws,
                            )?;
                        }
                        CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev,
                            generation_id,
                            lease_id,
                            game_indices,
                        } => {
                            if job_id == active_job_id {
                                lease_in_flight = false;
                                if game_indices.is_empty() {
                                    lease_retry_after =
                                        Some(Instant::now() + Duration::from_millis(80));
                                } else {
                                    lease_retry_after = None;
                                    let _ = cmd_tx.send(ComputeJobCmd::GrantSelfPlay {
                                        job_id,
                                        epoch_rev,
                                        generation_id,
                                        lease_id,
                                        seeds: game_indices,
                                    });
                                }
                            }
                        }
                        CoordToWorkerMsg::LeaseGrantDuplicate {
                            job_id,
                            lease_id,
                            wall_set_indices,
                        } => {
                            if job_id == active_job_id {
                                lease_in_flight = false;
                                if wall_set_indices.is_empty() {
                                    lease_retry_after =
                                        Some(Instant::now() + Duration::from_millis(80));
                                } else {
                                    lease_retry_after = None;
                                    let _ = cmd_tx.send(ComputeJobCmd::GrantDuplicate {
                                        job_id,
                                        lease_id,
                                        wall_sets: wall_set_indices,
                                    });
                                }
                            }
                        }
                        CoordToWorkerMsg::ModelNotFound { model_key } => {
                            requested_models.remove(&model_key);
                            downloads.remove(&model_key);
                        }
                        CoordToWorkerMsg::Reject { reason } => {
                            return Err(anyhow::Error::new(FatalWorkerAuthError(format!(
                                "coordinator rejected worker: {reason}"
                            ))));
                        }
                        CoordToWorkerMsg::Welcome { .. } => {}
                    }
                }
                Message::Binary(bin) => {
                    if bin.first().copied() == Some(BIN_TAG_WEIGHT_CHUNK) {
                        let (
                            model_key,
                            cache_on_disk,
                            is_xor_delta,
                            chunk_idx,
                            total_chunks,
                            total_compressed_len,
                            payload,
                        ) = decode_weight_chunk_frame(&bin)?;
                        let entry = downloads.entry(model_key.clone()).or_insert_with(|| {
                            PartialWeightDownload {
                                cache_on_disk,
                                is_xor_delta,
                                total_chunks,
                                received_chunks: 0,
                                chunks: vec![None; total_chunks as usize],
                            }
                        });
                        let c_i = chunk_idx as usize;
                        if c_i < entry.chunks.len() && entry.chunks[c_i].is_none() {
                            entry.chunks[c_i] = Some(payload.to_vec());
                            entry.received_chunks += 1;
                        }
                        if entry.received_chunks >= entry.total_chunks {
                            let completed = downloads.remove(&model_key).unwrap();
                            let mut full_gz = Vec::with_capacity(total_compressed_len as usize);
                            for part in completed.chunks.into_iter().flatten() {
                                full_gz.extend_from_slice(&part);
                            }
                            let insert_res = model_cache.write().insert_downloaded(
                                model_key.clone(),
                                completed.cache_on_disk,
                                completed.is_xor_delta,
                                &full_gz,
                            );
                            if let Err(err) = insert_res {
                                if completed.is_xor_delta {
                                    eprintln!(
                                        "[janri-worker] delta fallback to full fetch for {}: {err:#}",
                                        &model_key[..model_key.len().min(12)]
                                    );
                                    model_cache.write().clear_xor_bases();
                                    let retry_fetch = WorkerToCoordMsg::FetchModel {
                                        model_key: model_key.clone(),
                                        base_model_key: None,
                                        base_model_keys: Vec::new(),
                                    };
                                    ws_send_worker(
                                        &mut ws,
                                        Message::Text(serde_json::to_string(&retry_fetch)?.into()),
                                    )?;
                                    continue;
                                }
                                return Err(err);
                            }
                            requested_models.remove(&model_key);
                            try_activate_pending_job(
                                &mut pending_job,
                                &mut prev_epoch_retain_keys,
                                &mut last_sp_retain_keys,
                                &mut active_job_id,
                                &mut lease_in_flight,
                                &mut lease_retry_after,
                                &mut requested_models,
                                &mut ws,
                            )?;
                        }
                    }
                }
                Message::Ping(p) => {
                    if let Err(e) = ws_send_worker(&mut ws, Message::Pong(p)) {
                        session_err = Some(e);
                        break;
                    }
                }
                Message::Pong(_) => {}
                Message::Close(_) => break,
                Message::Frame(_) => {}
            },
            Err(WsError::Io(ref io_err))
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) => {
                session_err = Some(e.into());
                break;
            }
        }
    }

    if let Some(e) = session_err {
        return Err(e);
    }
    let _ = ws.close(None);
    Ok(())
}

// ============================================================================
// Worker High-Saturation Rolling GPU/CPU Compute Loop
// ============================================================================

struct WorkerSpTableSlot {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    lease_id: u64,
    game_idx: u32,
    temperature: f32,
    collect_oracle_obs: bool,
    learner_eng: Arc<InferenceEngine>,
    ref_anchor_eng: Option<Arc<InferenceEngine>>,
    opp_engines: [Option<Arc<InferenceEngine>>; 4],
    tbl: ActiveSelfPlayTable,
    seat_step_counts: [usize; 4],
    non_forced_actions: Vec<u8>,
    compact_learner_steps: Vec<CompactLearnerStep>,
    post_kyoku_boundaries: Vec<(u8, [[f32; TABLE_OBS_DIM]; 4])>,
}

struct WorkerPendingSpDecision {
    slot: usize,
    seat: u8,
    legal_mask: LegalActionMask,
    rank_weights: RankWeights,
    is_learner_seat: bool,
    pub_obs: PublicObs,
    ora_obs: Option<HandsOnlyOracleObs>,
}

fn advance_worker_sp_slot(
    slot_idx: usize,
    s: &mut WorkerSpTableSlot,
) -> Option<WorkerPendingSpDecision> {
    loop {
        while !s.tbl.game.is_game_over && s.tbl.game.kyoku.phase == DecisionPhase::Finished {
            s.tbl.kyokus_completed += 1;
            s.tbl.game.advance_after_kyoku();
            if !s.tbl.game.is_game_over {
                let nr = s.tbl.game.round_number;
                let nh = s.tbl.game.honba;
                let nk = s.tbl.game.kyotaku;
                let next_sc = s.tbl.game.scores;
                let mut active_seat_mask = 0u8;
                for seat in 0..4usize {
                    if !s.tbl.is_learner[seat] {
                        continue;
                    }
                    let start_i = s.tbl.kyoku_step_start_idx[seat];
                    let end_i = s.seat_step_counts[seat];
                    if end_i > start_i {
                        active_seat_mask |= 1u8 << seat;
                    }
                    s.tbl.kyoku_step_start_idx[seat] = end_i;
                }
                if active_seat_mask != 0 {
                    let table_obs_4seat: [[f32; TABLE_OBS_DIM]; 4] = std::array::from_fn(|seat| {
                        encode_table_obs(
                            &s.tbl.game.rules,
                            nr / 4,
                            nr % 4,
                            nh,
                            nk,
                            next_sc,
                            seat as u8,
                        )
                    });
                    s.post_kyoku_boundaries
                        .push((active_seat_mask, table_obs_4seat));
                }
                s.tbl.cur_kyoku_seq = s.tbl.cur_kyoku_seq.saturating_add(1);
                s.tbl.kyoku_start_scores = s.tbl.game.kyoku.scores;
            }
        }

        if s.tbl.game.is_game_over {
            return None;
        }
        s.tbl.safety_steps += 1;
        if s.tbl.safety_steps > 50_000 {
            return None;
        }

        let mut next_seat_mask: Option<(u8, LegalActionMask)> = None;
        for seat in 0..4u8 {
            let mask = s.tbl.game.kyoku.legal_actions(seat);
            if !mask.is_empty() {
                next_seat_mask = Some((seat, mask));
                break;
            }
        }
        let (seat, legal_mask) = next_seat_mask?;
        if legal_mask.is_forced() {
            let forced_act = legal_mask.first_action().unwrap();
            let _ = s.tbl.game.kyoku.apply_action(seat, forced_act);
            continue;
        }

        let s_idx = seat as usize;
        let is_learner_seat = s.tbl.is_learner[s_idx];
        let pub_obs = PublicObs::encode(&s.tbl.game.kyoku, seat);
        let ora_obs = if is_learner_seat && s.collect_oracle_obs {
            Some(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &s.tbl.game.kyoku,
                seat,
            )))
        } else {
            None
        };

        return Some(WorkerPendingSpDecision {
            slot: slot_idx,
            seat,
            legal_mask,
            rank_weights: s.tbl.seat_cond_weights[s_idx],
            is_learner_seat,
            pub_obs,
            ora_obs,
        });
    }
}

fn finalize_worker_sp_slot(s: WorkerSpTableSlot) -> CompactSelfPlayGame {
    let post_kyoku_table_v_dps = if s.learner_eng.config().generation == ModelGeneration::V2
        && !s.post_kyoku_boundaries.is_empty()
    {
        let quad_obs: Vec<[[f32; TABLE_OBS_DIM]; 4]> =
            s.post_kyoku_boundaries.iter().map(|(_, q)| *q).collect();
        let rws = vec![s.tbl.rank_weights; quad_obs.len()];
        let centered_quads = eval_centered_table_values_4seat(&s.learner_eng, &quad_obs, &rws);
        let mut flat = Vec::with_capacity(centered_quads.len() * 4);
        for ((mask, _), centered_4) in s.post_kyoku_boundaries.iter().zip(centered_quads) {
            for (seat, tv) in centered_4.into_iter().enumerate() {
                if (mask & (1u8 << seat)) != 0 {
                    flat.push(tv);
                }
            }
        }
        flat
    } else {
        Vec::new()
    };

    CompactSelfPlayGame {
        job_id: s.job_id,
        epoch_rev: s.epoch_rev,
        generation_id: s.generation_id,
        lease_id: s.lease_id,
        game_idx: s.game_idx,
        non_forced_actions: s.non_forced_actions,
        learner_steps: s.compact_learner_steps,
        post_kyoku_table_v_dps,
    }
}

struct WorkerDupSlotMeta {
    lease_id: u64,
    wall_set_idx: u32,
    tbl: ActiveDuplicateTable,
}

fn run_worker_compute_loop(
    num_envs: usize,
    cmd_rx: Receiver<ComputeJobCmd>,
    res_tx: Sender<ComputeResultMsg>,
    stop_flag: Arc<AtomicBool>,
) {
    let max_slots = num_envs.clamp(1, 1024);
    let max_v2_slots = num_envs.clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
    let mut cur_sp_spec: Option<ReadySelfPlaySpec> = None;
    let mut cur_v2_sp_spec: Option<ReadyV2SelfPlaySpec> = None;
    let mut cur_dup_spec: Option<ReadyDuplicateSpec> = None;

    let mut sp_seed_queue: VecDeque<(u64 /*lease_id*/, u32 /*game_idx*/)> = VecDeque::new();
    let mut sp_slots: Vec<Option<WorkerSpTableSlot>> = (0..max_slots).map(|_| None).collect();
    let mut active_sp_count = 0usize;
    let mut out_sp_buffer: Vec<CompactSelfPlayGame> = Vec::with_capacity(16);

    let mut v2_ring_pool = V2MultiEngineRingPool::new();
    let mut v2_sp_seed_queue: VecDeque<(u64 /*lease_id*/, u32 /*game_idx*/)> = VecDeque::new();
    let mut v2_sp_slots: Vec<Option<ActiveV2RolloutSlot>> =
        (0..max_v2_slots).map(|_| None).collect();
    let mut active_v2_sp_count = 0usize;
    let mut out_v2_sp_buffer: Vec<CompactV2SelfPlayGame> = Vec::with_capacity(16);

    let mut dup_ws_queue: VecDeque<(u64 /*lease_id*/, u32 /*ws_idx*/)> = VecDeque::new();
    let mut dup_flat_queue: VecDeque<(
        u64, /*lease_id*/
        u32, /*ws_idx*/
        u8,  /*cand_seat*/
    )> = VecDeque::new();
    let mut dup_slots: Vec<Option<WorkerDupSlotMeta>> = (0..max_slots).map(|_| None).collect();
    let mut active_dup_count = 0usize;
    let mut dup_partials: HashMap<(u64, u32), Vec<Option<SingleDuplicateGameResult>>> =
        HashMap::new();

    let mut completed_games_total = 0u64;
    let mut last_flush = Instant::now();
    let mut last_status = Instant::now();

    while !stop_flag.load(Ordering::Relaxed) {
        // 1. Process all pending job activations & lease grants
        let mut shutdown = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                ComputeJobCmd::Shutdown => {
                    shutdown = true;
                    break;
                }
                ComputeJobCmd::Idle => {
                    cur_sp_spec = None;
                    cur_v2_sp_spec = None;
                    cur_dup_spec = None;
                    sp_seed_queue.clear();
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;
                }
                ComputeJobCmd::ActivateSelfPlay(new_spec) => {
                    // Flush any buffered completed self-play games before switching epoch
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    cur_v2_sp_spec = None;
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);
                    cur_dup_spec = None;
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;

                    let same_sp_job = cur_sp_spec.as_ref().is_some_and(|prev| {
                        prev.job_id == new_spec.job_id
                            && prev.epoch_rev == new_spec.epoch_rev
                            && prev.generation_id == new_spec.generation_id
                    });
                    if !same_sp_job {
                        sp_seed_queue.clear();
                    }
                    // Enforce `max_lag <= new_spec.max_epoch_lag` AND generation boundary (`Warmup Unfreeze` / `Magnet Promotion`)!
                    let allowed_lag = new_spec.max_epoch_lag.max(1);
                    for slot_opt in &mut sp_slots {
                        let keep = slot_opt.as_ref().is_some_and(|sl| {
                            sl.generation_id == new_spec.generation_id
                                && sl.epoch_rev <= new_spec.epoch_rev
                                && sl.epoch_rev.saturating_add(allowed_lag) >= new_spec.epoch_rev
                        });
                        if !keep && slot_opt.take().is_some() {
                            active_sp_count -= 1;
                        }
                    }
                    cur_sp_spec = Some(new_spec);
                }
                ComputeJobCmd::ActivateV2SelfPlay(new_v2_spec) => {
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    cur_sp_spec = None;
                    sp_seed_queue.clear();
                    for s in &mut sp_slots {
                        *s = None;
                    }
                    active_sp_count = 0;

                    cur_dup_spec = None;
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;

                    let same_v2_job = cur_v2_sp_spec.as_ref().is_some_and(|prev| {
                        prev.job_id == new_v2_spec.job_id
                            && prev.epoch_rev == new_v2_spec.epoch_rev
                            && prev.generation_id == new_v2_spec.generation_id
                    });
                    if !same_v2_job {
                        v2_sp_seed_queue.clear();
                    }
                    let allowed_lag = new_v2_spec.max_epoch_lag;
                    for slot_opt in &mut v2_sp_slots {
                        let keep = slot_opt.as_ref().is_some_and(|sl| {
                            sl.generation_id == new_v2_spec.generation_id
                                && sl.epoch_rev <= new_v2_spec.epoch_rev
                                && sl.epoch_rev.saturating_add(allowed_lag) >= new_v2_spec.epoch_rev
                        });
                        if !keep && let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    let mut active_ptrs: Vec<usize> =
                        vec![Arc::as_ptr(&new_v2_spec.learner_eng) as usize];
                    for oe in new_v2_spec.opp_engines.iter().flatten() {
                        active_ptrs.push(Arc::as_ptr(oe) as usize);
                    }
                    v2_ring_pool.set_active_engines(&active_ptrs);
                    cur_v2_sp_spec = Some(new_v2_spec);
                }
                ComputeJobCmd::ActivateDuplicate(new_dup) => {
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    // Pause `sp_slots`; release `v2_sp_slots` KV-caches so `DuplicateEval` has full VRAM headroom
                    cur_sp_spec = None;
                    cur_v2_sp_spec = None;
                    sp_seed_queue.clear();
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);

                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;
                    cur_dup_spec = Some(new_dup);
                }
                ComputeJobCmd::GrantSelfPlay {
                    job_id,
                    epoch_rev,
                    generation_id,
                    lease_id,
                    seeds,
                } => {
                    if cur_sp_spec.as_ref().is_some_and(|sp| {
                        sp.job_id == job_id
                            && sp.epoch_rev == epoch_rev
                            && sp.generation_id == generation_id
                    }) {
                        for g_idx in seeds {
                            sp_seed_queue.push_back((lease_id, g_idx));
                        }
                    } else if cur_v2_sp_spec.as_ref().is_some_and(|sp| {
                        sp.job_id == job_id
                            && sp.epoch_rev == epoch_rev
                            && sp.generation_id == generation_id
                    }) {
                        for g_idx in seeds {
                            v2_sp_seed_queue.push_back((lease_id, g_idx));
                        }
                    }
                }
                ComputeJobCmd::GrantDuplicate {
                    job_id,
                    lease_id,
                    wall_sets,
                } => {
                    if let Some(ref dp) = cur_dup_spec
                        && dp.job_id == job_id
                    {
                        let p_u8 = dp.dup_cfg.ruleset.num_players;
                        for ws_idx in wall_sets {
                            dup_ws_queue.push_back((lease_id, ws_idx));
                            for seat in 0..p_u8 {
                                dup_flat_queue.push_back((lease_id, ws_idx, seat));
                            }
                        }
                    }
                }
                ComputeJobCmd::RevokeLeases(revoked) => {
                    if !revoked.is_empty() {
                        let rev_set: HashSet<u64> = revoked.into_iter().collect();
                        sp_seed_queue.retain(|(lid, _)| !rev_set.contains(lid));
                        v2_sp_seed_queue.retain(|(lid, _)| !rev_set.contains(lid));
                        for slot_opt in &mut sp_slots {
                            if slot_opt
                                .as_ref()
                                .is_some_and(|sl| rev_set.contains(&sl.lease_id))
                                && slot_opt.take().is_some()
                            {
                                active_sp_count -= 1;
                            }
                        }
                        for slot_opt in &mut v2_sp_slots {
                            if slot_opt
                                .as_ref()
                                .is_some_and(|sl| rev_set.contains(&sl.lease_id))
                                && let Some(ev) = slot_opt.take()
                            {
                                let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                                active_v2_sp_count -= 1;
                            }
                        }
                    }
                }
            }
        }
        if shutdown {
            break;
        }

        // 2. Drive Self-Play mode if active
        if let Some(ref spec) = cur_sp_spec {
            // Asynchronous low-watermark prefetch (`32` deterministic `game_idx` leases per request on full pools)
            let batch_req = max_slots.clamp(1, 32);
            let low_watermark = (max_slots / 2).clamp(1, 32);
            if sp_seed_queue.len() < low_watermark {
                let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                    job_id: spec.job_id,
                    max_items: batch_req,
                });
            }

            if !sp_seed_queue.is_empty() && active_sp_count < max_slots {
                let mut to_spawn = Vec::new();
                for (slot_idx, slot_opt) in sp_slots.iter().enumerate() {
                    if slot_opt.is_none() {
                        if let Some((lid, g_idx)) = sp_seed_queue.pop_front() {
                            to_spawn.push((slot_idx, lid, g_idx));
                        } else {
                            break;
                        }
                    }
                }
                let spawned: Vec<(usize, WorkerSpTableSlot)> = to_spawn
                    .into_par_iter()
                    .map(|(slot_idx, lid, g_idx)| {
                        let tbl = init_self_play_table_from_spec(
                            g_idx as usize,
                            spec.league_spec.as_ref(),
                            &spec.sp_cfg,
                        );
                        let opp_engines: [Option<Arc<InferenceEngine>>; 4] =
                            std::array::from_fn(|s| {
                                tbl.opp_indices[s].and_then(|e_idx| {
                                    spec.opp_engines.get(e_idx).and_then(|o| o.clone())
                                })
                            });
                        (
                            slot_idx,
                            WorkerSpTableSlot {
                                job_id: spec.job_id,
                                epoch_rev: spec.epoch_rev,
                                generation_id: spec.generation_id,
                                lease_id: lid,
                                game_idx: g_idx,
                                temperature: spec.sp_cfg.temperature,
                                collect_oracle_obs: spec.sp_cfg.collect_oracle_obs,
                                learner_eng: Arc::clone(&spec.learner_eng),
                                ref_anchor_eng: spec.ref_anchor_eng.clone(),
                                opp_engines,
                                tbl,
                                seat_step_counts: [0; 4],
                                non_forced_actions: Vec::with_capacity(280),
                                compact_learner_steps: Vec::with_capacity(180),
                                post_kyoku_boundaries: Vec::with_capacity(12),
                            },
                        )
                    })
                    .collect();
                for (slot_idx, sl) in spawned {
                    sp_slots[slot_idx] = Some(sl);
                    active_sp_count += 1;
                }
            }

            if active_sp_count > 0 {
                let step_decs: Vec<(usize, Option<WorkerPendingSpDecision>)> = sp_slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(s_idx, s_opt)| {
                        s_opt
                            .as_mut()
                            .map(|sl| (s_idx, advance_worker_sp_slot(s_idx, sl)))
                    })
                    .collect();

                let mut pending = Vec::with_capacity(active_sp_count);
                let mut finished_slots = Vec::new();
                for (s_idx, dec_opt) in step_decs {
                    if let Some(dec) = dec_opt {
                        pending.push(dec);
                    } else {
                        let done = sp_slots[s_idx].take().unwrap();
                        active_sp_count -= 1;
                        finished_slots.push(done);
                    }
                }

                if !finished_slots.is_empty() {
                    completed_games_total += finished_slots.len() as u64;
                    let pkts: Vec<CompactSelfPlayGame> = finished_slots
                        .into_par_iter()
                        .map(finalize_worker_sp_slot)
                        .collect();
                    out_sp_buffer.extend(pkts);
                }

                if !out_sp_buffer.is_empty()
                    && (out_sp_buffer.len() >= 8
                        || active_sp_count == 0
                        || last_flush.elapsed() >= Duration::from_millis(120))
                {
                    last_flush = Instant::now();
                    let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                        &mut out_sp_buffer,
                    )));
                }

                if !pending.is_empty() {
                    let gating = InferenceGatingConfig::default();
                    let p_len = pending.len();
                    let mut resolved_out: Vec<
                        Option<(InferenceOutput, Option<[f32; NUM_ACTIONS]>)>,
                    > = (0..p_len).map(|_| None).collect();

                    // Group pending decisions by `(Arc::as_ptr(model_eng), has_ora, Option<Arc::as_ptr(ref_eng)>)`
                    // so draining `lag=1` tables and current-epoch tables each coalesce into single large GPU batches!
                    #[allow(clippy::type_complexity)]
                    let mut groups: HashMap<
                        (usize, bool, usize),
                        (
                            Arc<InferenceEngine>,
                            Option<Arc<InferenceEngine>>,
                            Vec<usize>,
                        ),
                    > = HashMap::new();

                    for (p_idx, req) in pending.iter().enumerate() {
                        let sl = sp_slots[req.slot].as_ref().unwrap();
                        let (eng, ref_eng) = if req.is_learner_seat {
                            (Arc::clone(&sl.learner_eng), sl.ref_anchor_eng.clone())
                        } else {
                            let oe = sl.opp_engines[req.seat as usize]
                                .clone()
                                .unwrap_or_else(|| Arc::clone(&sl.learner_eng));
                            (oe, None)
                        };
                        let key = (
                            Arc::as_ptr(&eng) as usize,
                            req.ora_obs.is_some(),
                            ref_eng.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize),
                        );
                        groups
                            .entry(key)
                            .or_insert_with(|| (eng, ref_eng, Vec::new()))
                            .2
                            .push(p_idx);
                    }

                    for ((_, has_ora, _), (eng, ref_eng, idxs)) in groups {
                        let mut pubs = Vec::with_capacity(idxs.len());
                        let mut oras = has_ora.then(|| Vec::with_capacity(idxs.len()));
                        let mut masks = Vec::with_capacity(idxs.len());
                        let mut rws = Vec::with_capacity(idxs.len());
                        for &i in &idxs {
                            let r = &pending[i];
                            pubs.push(r.pub_obs.clone());
                            if let Some(ref mut ov) = oras {
                                ov.push(r.ora_obs.clone().unwrap());
                            }
                            masks.push(r.legal_mask);
                            rws.push(r.rank_weights);
                        }
                        let outs = forward_engine_chunked(
                            &eng,
                            &pubs,
                            oras.as_deref(),
                            &masks,
                            &rws,
                            gating,
                        );
                        if let Some(re) = ref_eng {
                            let ref_outs =
                                forward_engine_chunked(&re, &pubs, None, &masks, &rws, gating);
                            for ((&i, out), ro) in idxs.iter().zip(outs).zip(ref_outs) {
                                resolved_out[i] = Some((out, Some(ro.masked_log_probs)));
                            }
                        } else {
                            for (&i, out) in idxs.iter().zip(outs) {
                                resolved_out[i] = Some((out, None));
                            }
                        }
                    }

                    type ResolvedWorkerSpSlot = (
                        WorkerPendingSpDecision,
                        InferenceOutput,
                        Option<[f32; NUM_ACTIONS]>,
                    );
                    let mut by_slot: Vec<Option<ResolvedWorkerSpSlot>> =
                        (0..max_slots).map(|_| None).collect();
                    for (req, res_opt) in pending.into_iter().zip(resolved_out) {
                        let slot = req.slot;
                        let (out, ref_lp) = res_opt.unwrap();
                        by_slot[slot] = Some((req, out, ref_lp));
                    }

                    sp_slots
                        .par_iter_mut()
                        .zip(by_slot.into_par_iter())
                        .for_each(|(slot_opt, item_opt)| {
                            let (Some(sl), Some((req, out, ref_lp_opt))) =
                                (slot_opt.as_mut(), item_opt)
                            else {
                                return;
                            };
                            let (action, behavior_log_prob) = sample_policy_action(
                                &out,
                                req.legal_mask,
                                sl.temperature,
                                &mut sl.tbl.rng,
                            );
                            sl.non_forced_actions.push(action.0);
                            if req.is_learner_seat {
                                let full_ref = ref_lp_opt.unwrap_or(out.masked_log_probs);
                                let legal_ref_log_probs: Vec<f32> =
                                    req.legal_mask.iter().map(|a| full_ref[a.index()]).collect();
                                sl.compact_learner_steps.push(CompactLearnerStep {
                                    action_u8: action.0,
                                    legal_mask_u64: req.legal_mask.0,
                                    behavior_log_prob,
                                    v_public_pred: out.v_dp,
                                    v_oracle_pred: out.oracle_v_dp,
                                    legal_ref_log_probs,
                                });
                                sl.seat_step_counts[req.seat as usize] += 1;
                            }
                            let _ = sl.tbl.game.kyoku.apply_action(req.seat, action);
                        });
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        // 2b. Drive V2 Stateful `RingHistory` Self-Play mode if active
        else if let Some(ref v2_spec) = cur_v2_sp_spec {
            let batch_req = max_v2_slots.clamp(1, 32);
            let low_watermark = (max_v2_slots / 2).clamp(1, 32);
            if v2_sp_seed_queue.len() < low_watermark {
                let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                    job_id: v2_spec.job_id,
                    max_items: batch_req,
                });
            }

            if !v2_sp_seed_queue.is_empty() && active_v2_sp_count < max_v2_slots {
                for slot_opt in &mut v2_sp_slots {
                    if slot_opt.is_none() {
                        let Some((lid, g_idx)) = v2_sp_seed_queue.pop_front() else {
                            break;
                        };
                        let num_p = v2_spec.v2_sp_cfg.ruleset_mix.num_players();
                        let def_lrn = if num_p == 3 {
                            [true, true, true, false]
                        } else {
                            [true; 4]
                        };
                        *slot_opt = Some(ActiveV2RolloutSlot::new(
                            v2_spec.job_id,
                            v2_spec.epoch_rev,
                            v2_spec.generation_id,
                            lid,
                            g_idx,
                            &v2_spec.v2_sp_cfg,
                            &v2_spec.learner_eng,
                            |e_idx| v2_spec.opp_engines.get(e_idx).and_then(|o| o.clone()),
                            |rng| match v2_spec.league_spec.as_ref() {
                                Some(spec) => spec.sample_table_opponents_for_players(num_p, rng),
                                None => ([None; 4], def_lrn),
                            },
                            &mut v2_ring_pool,
                        ));
                        active_v2_sp_count += 1;
                    }
                }
            }

            if active_v2_sp_count > 0 {
                match step_active_v2_rollout_slots(&mut v2_sp_slots) {
                    Ok(done_slots) => {
                        if !done_slots.is_empty() {
                            completed_games_total += done_slots.len() as u64;
                            for done in done_slots {
                                active_v2_sp_count -= 1;
                                out_v2_sp_buffer
                                    .push(done.release_rings_and_into_compact(&mut v2_ring_pool));
                            }
                        }
                        if !out_v2_sp_buffer.is_empty()
                            && (out_v2_sp_buffer.len() >= 4
                                || active_v2_sp_count == 0
                                || last_flush.elapsed() >= Duration::from_millis(120))
                        {
                            last_flush = Instant::now();
                            let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                                &mut out_v2_sp_buffer,
                            )));
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "[janri-worker] ERROR in step_active_v2_rollout_slots: {err:#}; resetting V2 slots"
                        );
                        for slot_opt in &mut v2_sp_slots {
                            if let Some(ev) = slot_opt.take() {
                                let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            }
                        }
                        active_v2_sp_count = 0;
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        // 3. Drive Duplicate Evaluation mode if active
        else if let Some(ref dspec) = cur_dup_spec {
            let p_cnt = dspec.dup_cfg.ruleset.active_players();
            let p_u8 = dspec.dup_cfg.ruleset.num_players;
            let use_search = dspec
                .dup_cfg
                .challenger_search
                .as_ref()
                .is_some_and(|s| s.sampler.num_worlds > 0);
            let any_v2_dup = dspec.challenger_eng.generation() == ModelGeneration::V2
                || dspec.anchor_eng.generation() == ModelGeneration::V2;
            if any_v2_dup {
                let batch_ws_cap = (max_v2_slots / p_cnt).clamp(1, 16);
                if dup_ws_queue.len() < batch_ws_cap {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: batch_ws_cap.max(4),
                    });
                }
                if !dup_ws_queue.is_empty() {
                    let mut batch_ws = Vec::with_capacity(batch_ws_cap);
                    while batch_ws.len() < batch_ws_cap {
                        if let Some(pair) = dup_ws_queue.pop_front() {
                            batch_ws.push(pair);
                        } else {
                            break;
                        }
                    }
                    let mut flat_indices = Vec::with_capacity(batch_ws.len() * p_cnt);
                    let mut lid_by_ws: HashMap<u32, u64> = HashMap::with_capacity(batch_ws.len());
                    for &(lid, ws_idx) in &batch_ws {
                        lid_by_ws.insert(ws_idx, lid);
                        let base_f = (ws_idx as usize) * p_cnt;
                        for s in 0..p_cnt {
                            flat_indices.push(base_f + s);
                        }
                    }
                    let flat_res = play_duplicate_v2_or_crossgen_indices(
                        &flat_indices,
                        &dspec.challenger_eng,
                        &dspec.anchor_eng,
                        &dspec.dup_cfg,
                    );
                    let mut clusters_by_ws: HashMap<u32, Vec<Option<SingleDuplicateGameResult>>> =
                        HashMap::new();
                    for (f_idx, res) in flat_res {
                        let ws_idx = (f_idx / p_cnt) as u32;
                        let seat = f_idx % p_cnt;
                        clusters_by_ws
                            .entry(ws_idx)
                            .or_insert_with(|| vec![None; p_cnt])[seat] = Some(res);
                    }
                    let mut by_lease: HashMap<u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>> =
                        HashMap::new();
                    for (ws_idx, arr) in clusters_by_ws {
                        if arr.iter().all(Option::is_some)
                            && let Some(&lid) = lid_by_ws.get(&ws_idx)
                        {
                            completed_games_total += p_cnt as u64;
                            by_lease
                                .entry(lid)
                                .or_default()
                                .push((ws_idx, arr.into_iter().map(Option::unwrap).collect()));
                        }
                    }
                    for (lid, items) in by_lease {
                        let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                            job_id: dspec.job_id,
                            lease_id: lid,
                            items,
                        });
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            } else if use_search {
                if dup_ws_queue.len() < 4 {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: 4,
                    });
                }
                if let Some((lid, ws_idx)) = dup_ws_queue.pop_front() {
                    let cand_cli = BatchClient::direct(Arc::clone(&dspec.challenger_eng));
                    let base_cli = BatchClient::direct(Arc::clone(&dspec.anchor_eng));
                    let wall_seed = dspec
                        .dup_cfg
                        .base_seed
                        .wrapping_add((ws_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                    let cluster_vec: Vec<SingleDuplicateGameResult> = (0..p_u8)
                        .into_par_iter()
                        .map(|seat| {
                            play_duplicate_game(
                                wall_seed,
                                seat,
                                &cand_cli,
                                &base_cli,
                                &dspec.dup_cfg,
                            )
                        })
                        .collect();
                    completed_games_total += p_cnt as u64;
                    let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                        job_id: dspec.job_id,
                        lease_id: lid,
                        items: vec![(ws_idx, cluster_vec)],
                    });
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            } else {
                let low_flat = (max_slots / 2).max(32);
                if dup_flat_queue.len() < low_flat {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: 8,
                    });
                }
                if !dup_flat_queue.is_empty() && active_dup_count < max_slots {
                    let mut to_init = Vec::new();
                    for (slot_idx, slot_opt) in dup_slots.iter().enumerate() {
                        if slot_opt.is_none() {
                            if let Some((lid, ws_idx, seat)) = dup_flat_queue.pop_front() {
                                to_init.push((slot_idx, lid, ws_idx, seat));
                            } else {
                                break;
                            }
                        }
                    }
                    let inited: Vec<(usize, WorkerDupSlotMeta)> = to_init
                        .into_par_iter()
                        .map(|(s_idx, lid, ws_idx, seat)| {
                            let flat_idx = (ws_idx as usize) * p_cnt + (seat as usize);
                            (
                                s_idx,
                                WorkerDupSlotMeta {
                                    lease_id: lid,
                                    wall_set_idx: ws_idx,
                                    tbl: init_duplicate_table(flat_idx, &dspec.dup_cfg),
                                },
                            )
                        })
                        .collect();
                    for (s_idx, meta) in inited {
                        dup_slots[s_idx] = Some(meta);
                        active_dup_count += 1;
                    }
                }

                if active_dup_count > 0 {
                    let first_pass: Vec<(usize, Option<PendingDupDecision>)> = dup_slots
                        .par_iter_mut()
                        .enumerate()
                        .filter_map(|(s_idx, s_opt)| {
                            s_opt.as_mut().map(|m| {
                                (s_idx, advance_duplicate_table_to_neural(s_idx, &mut m.tbl))
                            })
                        })
                        .collect();

                    let mut pending = Vec::with_capacity(active_dup_count);
                    let mut done_metas = Vec::new();
                    for (s_idx, dec_opt) in first_pass {
                        if let Some(dec) = dec_opt {
                            pending.push(dec);
                        } else {
                            let done_m = dup_slots[s_idx].take().unwrap();
                            active_dup_count -= 1;
                            done_metas.push(done_m);
                        }
                    }

                    if !done_metas.is_empty() {
                        completed_games_total += done_metas.len() as u64;
                        let cand_rw = dspec.dup_cfg.ruleset.rank_weights;
                        let mut tables_only: Vec<ActiveDuplicateTable> =
                            Vec::with_capacity(done_metas.len());
                        let mut meta_tags: Vec<(u64, u32, u8)> =
                            Vec::with_capacity(done_metas.len());
                        for mut dm in done_metas {
                            let seat = dm.tbl.cand_seat;
                            // Encode `(lease_id, wall_set_idx)` index via temporary `orig_flat_idx`
                            dm.tbl.orig_flat_idx = meta_tags.len();
                            meta_tags.push((dm.lease_id, dm.wall_set_idx, seat));
                            tables_only.push(dm.tbl);
                        }
                        let flushed = flush_dist_dup_aivat(
                            &mut tables_only,
                            &dspec.anchor_eng,
                            cand_rw,
                            dspec.dup_cfg.anchor_gating,
                        );
                        let mut by_lease: HashMap<u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>> =
                            HashMap::new();
                        for (tag_idx, res) in flushed {
                            let (lid, ws_idx, seat) = meta_tags[tag_idx];
                            let entry = dup_partials
                                .entry((lid, ws_idx))
                                .or_insert_with(|| vec![None; p_cnt]);
                            entry[seat as usize] = Some(res);
                            if entry.iter().all(Option::is_some) {
                                let full = dup_partials.remove(&(lid, ws_idx)).unwrap();
                                by_lease
                                    .entry(lid)
                                    .or_default()
                                    .push((ws_idx, full.into_iter().map(Option::unwrap).collect()));
                            }
                        }
                        for (lid, items) in by_lease {
                            let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                                job_id: dspec.job_id,
                                lease_id: lid,
                                items,
                            });
                        }
                    }

                    if !pending.is_empty() {
                        let cand_rw = dspec.dup_cfg.ruleset.rank_weights;
                        let base_rw = if dspec.dup_cfg.anchor_zero_cond {
                            if dspec.dup_cfg.ruleset.is_sanma() {
                                RankWeights::TENHOU_SANMA
                            } else {
                                RankWeights::TENHOU
                            }
                        } else {
                            dspec.dup_cfg.ruleset.rank_weights
                        };
                        let same_eng = Arc::ptr_eq(&dspec.challenger_eng, &dspec.anchor_eng)
                            && !dspec.dup_cfg.anchor_zero_cond
                            && dspec.dup_cfg.gating == dspec.dup_cfg.anchor_gating;
                        let p_len = pending.len();
                        let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; max_slots];

                        if same_eng {
                            let mut pubs = Vec::with_capacity(p_len);
                            let mut masks = Vec::with_capacity(p_len);
                            for req in &pending {
                                pubs.push(req.pub_obs.clone());
                                masks.push(req.legal_mask);
                            }
                            let outs = forward_dup_chunked(
                                &dspec.challenger_eng,
                                &pubs,
                                &masks,
                                cand_rw,
                                dspec.dup_cfg.gating,
                            );
                            for (req, out) in pending.into_iter().zip(outs) {
                                chosen_by_slot[req.slot] =
                                    Some((req.seat, out.greedy_action(req.legal_mask)));
                            }
                        } else {
                            let mut c_reqs = Vec::with_capacity(p_len / 3 + 4);
                            let mut c_pubs = Vec::with_capacity(p_len / 3 + 4);
                            let mut c_masks = Vec::with_capacity(p_len / 3 + 4);
                            let mut b_reqs = Vec::with_capacity(p_len);
                            let mut b_pubs = Vec::with_capacity(p_len);
                            let mut b_masks = Vec::with_capacity(p_len);
                            for req in pending {
                                if req.is_cand {
                                    c_pubs.push(req.pub_obs);
                                    c_masks.push(req.legal_mask);
                                    c_reqs.push((req.slot, req.seat, req.legal_mask));
                                } else {
                                    b_pubs.push(req.pub_obs);
                                    b_masks.push(req.legal_mask);
                                    b_reqs.push((req.slot, req.seat, req.legal_mask));
                                }
                            }
                            if !c_reqs.is_empty() {
                                let c_outs = forward_dup_chunked(
                                    &dspec.challenger_eng,
                                    &c_pubs,
                                    &c_masks,
                                    cand_rw,
                                    dspec.dup_cfg.gating,
                                );
                                for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                                }
                            }
                            if !b_reqs.is_empty() {
                                let b_outs = forward_dup_chunked(
                                    &dspec.anchor_eng,
                                    &b_pubs,
                                    &b_masks,
                                    base_rw,
                                    dspec.dup_cfg.anchor_gating,
                                );
                                for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                                }
                            }
                        }

                        dup_slots
                            .par_iter_mut()
                            .zip(chosen_by_slot.into_par_iter())
                            .for_each(|(slot_opt, act_opt)| {
                                if let (Some(m), Some((seat, chosen))) =
                                    (slot_opt.as_mut(), act_opt)
                                {
                                    let _ = m.tbl.game.kyoku.apply_action(seat, chosen);
                                }
                            });
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        } else {
            thread::sleep(Duration::from_millis(10));
        }

        if last_status.elapsed() >= Duration::from_secs(2) {
            last_status = Instant::now();
            let _ = res_tx.send(ComputeResultMsg::Status {
                active_tables: if cur_dup_spec.is_some() {
                    active_dup_count
                } else if cur_v2_sp_spec.is_some() {
                    active_v2_sp_count
                } else {
                    active_sp_count
                },
                completed_games: completed_games_total,
            });
        }
    }
}
