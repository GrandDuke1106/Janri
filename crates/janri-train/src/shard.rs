//! Binary `.jshard` replay cleaner, chronological train/val splitter, $S_3$ suit augmentation,
//! and Global Rank Predictor (GRP) zero-sum 4-rank target precomputation.

use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use crossbeam_channel::Receiver;
use flate2::Compression;
use flate2::bufread::MultiGzDecoder;
use flate2::write::GzEncoder;
use janri_arena::compute_terminal_v_dp;
use janri_core::mjai::{decode_mjai_chi, parse_bakaze, parse_known_tile};
use janri_core::state::HoraRecord;
use janri_core::{
    Action, DecisionPhase, DrawReason, GameState, KyokuOutcome, KyokuState, LegalActionMask,
    MjaiEvent, NUM_ACTIONS, PlayerState, RulesetConfig, TieBreakPolicy, open_mjai_reader,
    parse_tenhou_filename,
};
use janri_obs::{
    AuxHiddenTargets, NUM_TILE_TOKENS, OracleHandsView, PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_CHANNELS,
    PUBLIC_SPATIAL_FLOATS, PublicObs, permute_spatial_tensor, permute_tile34,
};
use janri_shanten::{AgariContext, MjaiTile, Tile34, score_agari, settle_hora_deltas};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Magic 8-byte binary header for `.jshard` streams (`JSHD` + version `1`).
pub const JSHARD_MAGIC: [u8; 8] = *b"JSHD\x00\x00\x00\x01";

/// All 6 elements of the symmetric group $S_3$ over `{0: Manzu, 1: Pinzu, 2: Souzu}`.
pub const S3_PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// All 24 rank permutations of `[0, 1, 2, 3]` used for exact doubly-stochastic Plackett-Luce rank estimation.
const PERMS_4: [[usize; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

/// Single non-forced decision record stored in a `.jshard` file (`legal_mask.count_ones() >= 2`).
#[derive(Clone, Debug)]
pub struct ShardRecord {
    pub actor: u8,
    pub at_kan_select: bool,
    pub legal_mask: u64,
    pub chosen_action: u8,
    /// Zero-sum 4-rank Global Rank Predictor offset (`sum(grp_v_dp) == 0.0`).
    pub grp_v_dp: [f32; 4],
    /// 34-bit active non-furiten tenpai wait masks for `[Shimocha, Toimen, Kamicha]`.
    pub opp_active_wait_bits: [u64; 3],
    /// 34-bit closed tile ownership masks for `[Shimocha, Toimen, Kamicha]`.
    pub opp_owns_tile_bits: [u64; 3],
    pub pub_obs: PublicObs,
}

impl PartialEq for ShardRecord {
    fn eq(&self, other: &Self) -> bool {
        self.actor == other.actor
            && self.at_kan_select == other.at_kan_select
            && self.legal_mask == other.legal_mask
            && self.chosen_action == other.chosen_action
            && self.grp_v_dp == other.grp_v_dp
            && self.opp_active_wait_bits == other.opp_active_wait_bits
            && self.opp_owns_tile_bits == other.opp_owns_tile_bits
            && self.pub_obs.spatial == other.pub_obs.spatial
            && self.pub_obs.global == other.pub_obs.global
    }
}

impl ShardRecord {
    #[inline]
    pub const fn legal_action_mask(&self) -> LegalActionMask {
        LegalActionMask(self.legal_mask)
    }

    /// Decode `opp_active_wait_bits` into `[3, 34]` binary `f32` targets (`0.0` or `1.0`).
    pub fn decode_opp_active_wait(&self) -> [[f32; NUM_TILE_TOKENS]; 3] {
        decode_tile34_bitmasks(self.opp_active_wait_bits)
    }

    /// Decode `opp_owns_tile_bits` into `[3, 34]` binary `f32` targets (`0.0` or `1.0`).
    pub fn decode_opp_owns_tile(&self) -> [[f32; NUM_TILE_TOKENS]; 3] {
        decode_tile34_bitmasks(self.opp_owns_tile_bits)
    }

    /// Build 1-hot target probability distribution `[f32; 46]` for `chosen_action`.
    pub fn one_hot_target_policy(&self) -> [f32; NUM_ACTIONS] {
        let mut out = [0.0f32; NUM_ACTIONS];
        let idx = self.chosen_action as usize;
        if idx < NUM_ACTIONS {
            out[idx] = 1.0;
        }
        out
    }

    /// Exact serialized byte length of a single binary [`ShardRecord`] (`75 + 13056 + 256 = 13387`).
    pub const SERIALIZED_BYTES: usize =
        1 + 1 + 8 + 1 + 16 + 24 + 24 + PUBLIC_SPATIAL_FLOATS * 4 + PUBLIC_GLOBAL_DIM * 4;

    /// Write a single binary `ShardRecord` in little-endian format using one contiguous write
    /// (avoiding 3,343 small unbuffered `GzEncoder::write` calls per record).
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        let mut buf = [0u8; Self::SERIALIZED_BYTES];
        buf[0] = self.actor;
        buf[1] = u8::from(self.at_kan_select);
        buf[2..10].copy_from_slice(&self.legal_mask.to_le_bytes());
        buf[10] = self.chosen_action;
        let mut off = 11usize;
        for &v in &self.grp_v_dp {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        for &b in &self.opp_active_wait_bits {
            buf[off..off + 8].copy_from_slice(&b.to_le_bytes());
            off += 8;
        }
        for &b in &self.opp_owns_tile_bits {
            buf[off..off + 8].copy_from_slice(&b.to_le_bytes());
            off += 8;
        }
        for (dst, &s) in buf[off..off + PUBLIC_SPATIAL_FLOATS * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.pub_obs.spatial.iter())
        {
            *dst = s.to_le_bytes();
        }
        off += PUBLIC_SPATIAL_FLOATS * 4;
        for (dst, &g) in buf[off..off + PUBLIC_GLOBAL_DIM * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.pub_obs.global.iter())
        {
            *dst = g.to_le_bytes();
        }
        writer.write_all(&buf)?;
        Ok(())
    }

    /// Read a single binary `ShardRecord` in little-endian format using one contiguous `read_exact`.
    /// Returns `Ok(None)` on clean EOF at record boundary.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Option<Self>> {
        let mut buf = [0u8; Self::SERIALIZED_BYTES];
        match reader.read(&mut buf[0..1])? {
            0 => return Ok(None),
            1 => {}
            _ => unreachable!(),
        }
        reader.read_exact(&mut buf[1..])?;

        let actor = buf[0];
        if actor >= 4 {
            bail!("corrupt ShardRecord: actor {actor} out of 0..=3");
        }
        let ks_byte = buf[1];
        if ks_byte > 1 {
            bail!("corrupt ShardRecord: at_kan_select byte {ks_byte} not in {{0, 1}}");
        }
        let at_kan_select = ks_byte != 0;
        let legal_mask = u64::from_le_bytes(buf[2..10].try_into().unwrap());
        if legal_mask.count_ones() < 2 || (legal_mask >> NUM_ACTIONS) != 0 {
            bail!("corrupt ShardRecord: invalid non-forced legal_mask 0x{legal_mask:016x}");
        }
        let chosen_action = buf[10];
        if (chosen_action as usize) >= NUM_ACTIONS || (legal_mask & (1u64 << chosen_action)) == 0 {
            bail!(
                "corrupt ShardRecord: chosen_action {chosen_action} not in legal_mask 0x{legal_mask:012x}"
            );
        }

        let mut off = 11usize;
        let mut grp_v_dp = [0.0f32; 4];
        for dst in &mut grp_v_dp {
            *dst = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            off += 4;
        }
        let mut opp_active_wait_bits = [0u64; 3];
        for dst in &mut opp_active_wait_bits {
            *dst = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            off += 8;
        }
        let mut opp_owns_tile_bits = [0u64; 3];
        for dst in &mut opp_owns_tile_bits {
            *dst = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            off += 8;
        }

        let mut spatial = [0.0f32; PUBLIC_SPATIAL_FLOATS];
        for (dst, &src) in spatial
            .iter_mut()
            .zip(buf[off..off + PUBLIC_SPATIAL_FLOATS * 4].as_chunks::<4>().0)
        {
            *dst = f32::from_le_bytes(src);
        }
        off += PUBLIC_SPATIAL_FLOATS * 4;

        let mut global = [0.0f32; PUBLIC_GLOBAL_DIM];
        for (dst, &src) in global
            .iter_mut()
            .zip(buf[off..off + PUBLIC_GLOBAL_DIM * 4].as_chunks::<4>().0)
        {
            *dst = f32::from_le_bytes(src);
        }

        Ok(Some(Self {
            actor,
            at_kan_select,
            legal_mask,
            chosen_action,
            grp_v_dp,
            opp_active_wait_bits,
            opp_owns_tile_bits,
            pub_obs: PublicObs::from_v1_tensors(spatial, global),
        }))
    }
}

#[inline]
fn encode_tile34_bitmasks(arr: &[[f32; NUM_TILE_TOKENS]; 3]) -> [u64; 3] {
    let mut out = [0u64; 3];
    for (dst, row) in out.iter_mut().zip(arr.iter()) {
        let mut bits = 0u64;
        for (t, &val) in row.iter().enumerate() {
            if val > 0.5 {
                bits |= 1u64 << t;
            }
        }
        *dst = bits;
    }
    out
}

#[inline]
pub fn decode_tile34_bitmasks(bits: [u64; 3]) -> [[f32; NUM_TILE_TOKENS]; 3] {
    let mut out = [[0.0f32; NUM_TILE_TOKENS]; 3];
    for opp in 0..3 {
        let b = bits[opp];
        for (t, slot) in out[opp].iter_mut().enumerate() {
            if (b & (1u64 << t)) != 0 {
                *slot = 1.0;
            }
        }
    }
    out
}

/// Permute a 46-bit action mask under $S_3$ suit permutation `suit_perm` (`old_suit -> new_suit`).
#[inline]
pub fn permute_action_mask(mask: u64, suit_perm: [usize; 3]) -> u64 {
    let mut out = mask & !((1u64 << 27) - 1) & !(0b111u64 << 34);
    for old_t in 0..27usize {
        if (mask & (1u64 << old_t)) != 0 {
            let new_t = permute_tile34(old_t, suit_perm);
            out |= 1u64 << new_t;
        }
    }
    for (old_suit, &new_suit) in suit_perm.iter().enumerate() {
        if (mask & (1u64 << (34 + old_suit))) != 0 {
            out |= 1u64 << (34 + new_suit);
        }
    }
    out
}

/// Permute a single 46-action index (`0..=45`) under $S_3$ suit permutation `suit_perm`.
#[inline]
pub const fn permute_action_index(action: u8, suit_perm: [usize; 3]) -> u8 {
    if action < 27 {
        permute_tile34(action as usize, suit_perm) as u8
    } else if action >= 34 && action < 37 {
        (34 + suit_perm[(action - 34) as usize]) as u8
    } else {
        action
    }
}

/// Permute a 34-bit tile mask under $S_3$ suit permutation `suit_perm`.
#[inline]
pub fn permute_tile34_bitmask(bits: u64, suit_perm: [usize; 3]) -> u64 {
    let mut out = bits & !((1u64 << 27) - 1);
    for old_t in 0..27usize {
        if (bits & (1u64 << old_t)) != 0 {
            out |= 1u64 << permute_tile34(old_t, suit_perm);
        }
    }
    out
}

/// Apply an $S_3$ suit permutation (`suit_perm` of `[0, 1, 2]`) consistently across all spatial channels,
/// `legal_mask`, `chosen_action`, and auxiliary opponent tile bitmasks of a [`ShardRecord`].
pub fn apply_suit_augmentation_to_record(
    record: &ShardRecord,
    suit_perm: [usize; 3],
) -> ShardRecord {
    if suit_perm == [0, 1, 2] {
        return record.clone();
    }
    let perm_sp =
        permute_spatial_tensor(&record.pub_obs.spatial, PUBLIC_SPATIAL_CHANNELS, suit_perm);
    let mut spatial = [0.0f32; PUBLIC_SPATIAL_FLOATS];
    spatial.copy_from_slice(&perm_sp);

    let legal_mask = permute_action_mask(record.legal_mask, suit_perm);
    let chosen_action = permute_action_index(record.chosen_action, suit_perm);
    debug_assert_ne!(legal_mask & (1u64 << chosen_action), 0);

    let opp_active_wait_bits = [
        permute_tile34_bitmask(record.opp_active_wait_bits[0], suit_perm),
        permute_tile34_bitmask(record.opp_active_wait_bits[1], suit_perm),
        permute_tile34_bitmask(record.opp_active_wait_bits[2], suit_perm),
    ];
    let opp_owns_tile_bits = [
        permute_tile34_bitmask(record.opp_owns_tile_bits[0], suit_perm),
        permute_tile34_bitmask(record.opp_owns_tile_bits[1], suit_perm),
        permute_tile34_bitmask(record.opp_owns_tile_bits[2], suit_perm),
    ];

    ShardRecord {
        actor: record.actor,
        at_kan_select: record.at_kan_select,
        legal_mask,
        chosen_action,
        grp_v_dp: record.grp_v_dp,
        opp_active_wait_bits,
        opp_owns_tile_bits,
        pub_obs: PublicObs::from_v1_tensors(spatial, record.pub_obs.global),
    }
}

/// Re-center a 4-rank offset vector so `sum == 0.0` to exact IEEE-754 `f32` precision.
#[inline]
pub fn recenter_zero_sum_v_dp(mut v: [f32; 4]) -> [f32; 4] {
    let mean = (v[0] + v[1] + v[2] + v[3]) * 0.25;
    v[0] -= mean;
    v[1] -= mean;
    v[2] -= mean;
    v[3] = -(v[0] + v[1] + v[2]);
    v
}

/// Compute a smooth doubly-stochastic Plackett-Luce 4-rank offset estimator `est_v_dp[actor][4]`
/// from current table `scores` and `round_idx`, then blend with game-end `terminal_v_dp[4]`
/// using `w_terminal = (round_idx as f32 / base_rounds).clamp(0.35, 1.0)`, re-centered so `sum == 0.0`.
pub fn compute_grp_v_dp(
    rules: &RulesetConfig,
    current_scores: [i32; 4],
    round_idx: u8,
    terminal_v_dp: [f32; 4],
    actor: u8,
) -> [f32; 4] {
    let base_rounds = (rules.base_rounds as f32).max(1.0);
    let rem_rounds = (base_rounds - (round_idx as f32)).max(1.0);
    let scale = 4_000.0 * rem_rounds.sqrt();

    let mut u = [0.0f64; 4];
    let mut max_u = f64::NEG_INFINITY;
    for s in 0..4usize {
        let tie_bias = match rules.tie_break {
            TieBreakPolicy::InitialSeatOrder => (3 - s) as f64 * 15.0,
            TieBreakPolicy::SplitRankWeights => 0.0,
        };
        let val = ((current_scores[s] as f64) + tie_bias) / (scale as f64);
        u[s] = val;
        if val > max_u {
            max_u = val;
        }
    }

    let weights: [f64; 4] = [
        (u[0] - max_u).exp(),
        (u[1] - max_u).exp(),
        (u[2] - max_u).exp(),
        (u[3] - max_u).exp(),
    ];
    let total_w = weights[0] + weights[1] + weights[2] + weights[3];

    let a_idx = (actor as usize).min(3);
    let mut rank_probs = [0.0f64; 4];
    for perm in &PERMS_4 {
        let w0 = weights[perm[0]];
        let w1 = weights[perm[1]];
        let w2 = weights[perm[2]];
        let w3 = weights[perm[3]];
        let d0 = total_w;
        let d1 = (w1 + w2 + w3).max(1e-30);
        let d2 = (w2 + w3).max(1e-30);
        let p_perm = (w0 / d0) * (w1 / d1) * (w2 / d2);

        if perm[0] == a_idx {
            rank_probs[0] += p_perm;
        } else if perm[1] == a_idx {
            rank_probs[1] += p_perm;
        } else if perm[2] == a_idx {
            rank_probs[2] += p_perm;
        } else {
            rank_probs[3] += p_perm;
        }
    }

    let w_terminal = ((round_idx as f32) / base_rounds).clamp(0.35, 1.0);
    let w_est = 1.0 - w_terminal;
    let raw = [
        w_terminal * terminal_v_dp[0] + w_est * ((rank_probs[0] - 0.25) as f32),
        w_terminal * terminal_v_dp[1] + w_est * ((rank_probs[1] - 0.25) as f32),
        w_terminal * terminal_v_dp[2] + w_est * ((rank_probs[2] - 0.25) as f32),
        w_terminal * terminal_v_dp[3] + w_est * ((rank_probs[3] - 0.25) as f32),
    ];
    recenter_zero_sum_v_dp(raw)
}

/// Atomically write `.safetensors` via `<path>.tmp.<pid>` + `std::fs::rename` so interrupted long
/// runs never leave truncated or half-written checkpoint files on disk.
pub fn save_safetensors_atomic(
    weights: &janri_nn::JanriWeights,
    path: &Path,
    dtype: janri_nn::SafetensorsDtype,
    strip_oracle_for_inference: bool,
) -> Result<()> {
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("checkpoint.safetensors");
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{pid}"));
    weights.save_safetensors(&tmp_path, dtype, strip_oracle_for_inference)?;
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "failed atomic rename {} -> {}",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

/// Configuration for cleaning `.mjson` / `.mjson.gz` / `.jsonl` logs into binary `.jshard` files.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardPackConfig {
    pub input_paths: Vec<PathBuf>,
    pub train_out_dir: PathBuf,
    pub val_out_dir: Option<PathBuf>,
    pub records_per_shard: usize,
    pub require_tenhou_phoenix: bool,
    pub min_year: Option<u16>,
    pub max_year: Option<u16>,
    pub val_split_ratio: f32,
    pub chronological: bool,
    pub rules: RulesetConfig,
}

impl Default for ShardPackConfig {
    fn default() -> Self {
        Self {
            input_paths: Vec::new(),
            train_out_dir: PathBuf::from("shards/train"),
            val_out_dir: Some(PathBuf::from("shards/val")),
            records_per_shard: 65_536,
            require_tenhou_phoenix: true,
            min_year: None,
            max_year: None,
            val_split_ratio: 0.05,
            chronological: true,
            rules: RulesetConfig::tenhou_hanchan(),
        }
    }
}

/// Summary report emitted by [`pack_mjson_to_jshards`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShardPackReport {
    pub files_scanned: usize,
    pub files_filtered_meta: usize,
    pub files_skipped_incomplete: usize,
    pub train_games: usize,
    pub val_games: usize,
    pub train_records: usize,
    pub val_records: usize,
    pub train_shards_written: Vec<PathBuf>,
    pub val_shards_written: Vec<PathBuf>,
}

/// Discover `.mjson`, `.mjson.gz`, `.jsonl`, `.jsonl.gz`, and `.json.gz` files recursively from files/dirs.
pub fn collect_mjson_candidates(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in inputs {
        collect_mjson_recursive(p, &mut out)?;
    }
    Ok(out)
}

fn collect_mjson_recursive(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        if is_mjson_filename(path) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("failed to read directory {}", path.display()))?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for entry in entries {
            collect_mjson_recursive(&entry, out)?;
        }
    }
    Ok(())
}

fn is_mjson_filename(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.ends_with(".mjson")
        || name.ends_with(".mjson.gz")
        || name.ends_with(".jsonl")
        || name.ends_with(".jsonl.gz")
        || name.ends_with(".json.gz")
}

struct RollingShardWriter {
    out_dir: PathBuf,
    prefix: &'static str,
    records_per_shard: usize,
    buffer: Vec<ShardRecord>,
    pending_jobs: Vec<(PathBuf, Vec<ShardRecord>)>,
    next_shard_idx: usize,
    shards_written: Vec<PathBuf>,
}

impl RollingShardWriter {
    fn new(out_dir: PathBuf, prefix: &'static str, records_per_shard: usize) -> Self {
        let cap = records_per_shard.max(1);
        Self {
            out_dir,
            prefix,
            records_per_shard: cap,
            buffer: Vec::with_capacity(cap),
            pending_jobs: Vec::new(),
            next_shard_idx: 0,
            shards_written: Vec::new(),
        }
    }

    fn push(&mut self, rec: ShardRecord) -> Result<()> {
        self.buffer.push(rec);
        if self.buffer.len() >= self.records_per_shard {
            let idx = self.next_shard_idx;
            self.next_shard_idx += 1;
            let shard_path = self
                .out_dir
                .join(format!("{}_{:05}.jshard", self.prefix, idx));
            let batch =
                std::mem::replace(&mut self.buffer, Vec::with_capacity(self.records_per_shard));
            self.pending_jobs.push((shard_path, batch));
            if self.pending_jobs.len() >= 16 {
                self.flush_pending_parallel()?;
            }
        }
        Ok(())
    }

    fn flush_pending_parallel(&mut self) -> Result<()> {
        if self.pending_jobs.is_empty() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.out_dir)
            .with_context(|| format!("failed to create {}", self.out_dir.display()))?;
        let jobs = std::mem::take(&mut self.pending_jobs);
        jobs.par_iter()
            .try_for_each(|(path, recs)| write_jshard_file(path, recs))?;
        for (path, _) in jobs {
            self.shards_written.push(path);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<PathBuf>> {
        if !self.buffer.is_empty() {
            let idx = self.next_shard_idx;
            self.next_shard_idx += 1;
            let shard_path = self
                .out_dir
                .join(format!("{}_{:05}.jshard", self.prefix, idx));
            let batch = std::mem::take(&mut self.buffer);
            self.pending_jobs.push((shard_path, batch));
        }
        self.flush_pending_parallel()?;
        Ok(self.shards_written)
    }
}

/// Write a slice of [`ShardRecord`]s to a single gzip-compressed `.jshard` file with `JSHARD_MAGIC` header.
pub fn write_jshard_file(path: &Path, records: &[ShardRecord]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)
        .with_context(|| format!("failed to create jshard {}", path.display()))?;
    let buf_writer = BufWriter::with_capacity(128 * 1024, file);
    let mut gz = GzEncoder::new(buf_writer, Compression::fast());
    gz.write_all(&JSHARD_MAGIC)?;
    gz.write_u64::<LittleEndian>(records.len() as u64)?;
    for rec in records {
        rec.write_to(&mut gz)?;
    }
    let mut inner = gz.finish()?;
    inner.flush()?;
    Ok(())
}

/// Streaming binary `.jshard` reader auto-detecting `0x1f 0x8b` gzip magic bytes and validating `JSHARD_MAGIC`.
pub struct ShardReader {
    reader: Box<dyn Read + Send>,
    expected_records: u64,
    records_read: u64,
}

impl ShardReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open jshard {}", path.display()))?;
        let mut buf_reader = BufReader::with_capacity(128 * 1024, file);
        let magic_peek = buf_reader.fill_buf()?;
        let mut stream: Box<dyn Read + Send> =
            if magic_peek.len() >= 2 && magic_peek[0] == 0x1f && magic_peek[1] == 0x8b {
                Box::new(BufReader::with_capacity(
                    128 * 1024,
                    MultiGzDecoder::new(buf_reader),
                ))
            } else {
                Box::new(buf_reader)
            };

        let mut header = [0u8; 8];
        stream
            .read_exact(&mut header)
            .with_context(|| format!("failed to read 8-byte JSHD header in {}", path.display()))?;
        if header != JSHARD_MAGIC {
            bail!(
                "invalid .jshard magic header in {}: got {:02x?}, expected {:02x?}",
                path.display(),
                header,
                JSHARD_MAGIC
            );
        }
        let expected_records = stream.read_u64::<LittleEndian>()?;
        Ok(Self {
            reader: stream,
            expected_records,
            records_read: 0,
        })
    }

    #[inline]
    pub const fn expected_records(&self) -> u64 {
        self.expected_records
    }

    #[inline]
    pub const fn records_read(&self) -> u64 {
        self.records_read
    }

    pub fn read_next(&mut self) -> Result<Option<ShardRecord>> {
        if self.records_read >= self.expected_records {
            return Ok(None);
        }
        match ShardRecord::read_from(&mut self.reader)? {
            Some(rec) => {
                self.records_read += 1;
                Ok(Some(rec))
            }
            None => bail!(
                "unexpected EOF in .jshard after {} / {} records",
                self.records_read,
                self.expected_records
            ),
        }
    }

    /// Read all [`ShardRecord`]s from a single `.jshard` file.
    pub fn read_all(path: &Path) -> Result<Vec<ShardRecord>> {
        let mut rdr = Self::open(path)?;
        let mut out = Vec::with_capacity(rdr.expected_records() as usize);
        while let Some(rec) = rdr.read_next()? {
            out.push(rec);
        }
        Ok(out)
    }
}

impl Iterator for ShardReader {
    type Item = Result<ShardRecord>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.read_next() {
            Ok(Some(rec)) => Some(Ok(rec)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

/// Discover all `.jshard` files across a list of file and/or directory paths in deterministic sorted order.
pub fn discover_jshard_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() && p.join("train").is_dir() && p.join("val").is_dir() {
            bail!(
                "shard root '{}' contains both 'train/' and 'val/' subdirectories; pass '{}/train' (and '--val-jshard-dir {}/val') explicitly to prevent validation set leakage",
                p.display(),
                p.display(),
                p.display()
            );
        }
        discover_jshards_recursive(p, &mut out)?;
    }
    out.sort();
    Ok(out)
}

fn discover_jshards_recursive(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        if path.extension().is_some_and(|e| e == "jshard") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
            .with_context(|| format!("failed to read shard dir {}", path.display()))?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for entry in entries {
            discover_jshards_recursive(&entry, out)?;
        }
    }
    Ok(())
}

/// Default streaming shuffle buffer capacity (`65,536` records ≈ `880 MB` RAM, strictly `< 4 GB`).
pub const DEFAULT_STREAM_BUFFER_RECORDS: usize = 65_536;

struct ShardChunkProducer {
    files: Arc<Vec<PathBuf>>,
    file_counts: Vec<usize>,
    file_order: Vec<usize>,
    next_file_cursor: usize,
    max_buffer_records: usize,
    pending_records: VecDeque<ShardRecord>,
    rng: ChaCha8Rng,
}

impl ShardChunkProducer {
    fn produce_next_chunk(&mut self) -> Result<Vec<ShardRecord>> {
        let mut buf = Vec::with_capacity(self.max_buffer_records);
        while buf.len() < self.max_buffer_records {
            if let Some(rec) = self.pending_records.pop_front() {
                buf.push(rec);
                continue;
            }
            if self.next_file_cursor >= self.file_order.len() {
                self.file_order.shuffle(&mut self.rng);
                self.next_file_cursor = 0;
            }

            // Select enough `.jshard` files to fill `rem_records` and decompress them in parallel via Rayon!
            let rem_records = self.max_buffer_records - buf.len();
            let mut planned_records = 0usize;
            let mut wave_files = 0usize;
            while self.next_file_cursor + wave_files < self.file_order.len()
                && planned_records < rem_records
                && wave_files < 64
            {
                let f_idx = self.file_order[self.next_file_cursor + wave_files];
                planned_records += self.file_counts[f_idx].max(1);
                wave_files += 1;
            }
            wave_files = wave_files.max(1);
            let slice = &self.file_order[self.next_file_cursor..self.next_file_cursor + wave_files];

            if slice.len() == 1 {
                let mut rdr = ShardReader::open(&self.files[slice[0]])?;
                while let Some(rec) = rdr.read_next()? {
                    if buf.len() < self.max_buffer_records {
                        buf.push(rec);
                    } else {
                        self.pending_records.push_back(rec);
                    }
                }
            } else {
                let files_ref = &self.files;
                let decoded_wave: Vec<Vec<ShardRecord>> = slice
                    .par_iter()
                    .map(|&f_idx| ShardReader::read_all(&files_ref[f_idx]))
                    .collect::<Result<Vec<_>>>()?;
                for recs in decoded_wave {
                    for rec in recs {
                        if buf.len() < self.max_buffer_records {
                            buf.push(rec);
                        } else {
                            self.pending_records.push_back(rec);
                        }
                    }
                }
            }
            self.next_file_cursor += wave_files;
        }
        buf.shuffle(&mut self.rng);
        Ok(buf)
    }
}

/// Bounded-memory streaming chunked shuffle buffer over `.jshard` files (`< 1.5 GB` peak RAM)
/// with Rayon parallel `.jshard` decompression and double-buffered background prefetching.
pub struct StreamingShardSampler {
    max_buffer_records: usize,
    total_records: usize,
    fits_in_single_buffer: bool,
    buffer: Arc<Vec<ShardRecord>>,
    cursor: usize,
    prefetch_rx: Option<Receiver<Result<Vec<ShardRecord>>>>,
    prefetch_handle: Option<JoinHandle<()>>,
}

impl Drop for StreamingShardSampler {
    fn drop(&mut self) {
        drop(self.prefetch_rx.take());
        if let Some(handle) = self.prefetch_handle.take() {
            let _ = handle.join();
        }
    }
}

impl StreamingShardSampler {
    pub fn new(paths: &[PathBuf], max_buffer_records: usize, rng: &mut ChaCha8Rng) -> Result<Self> {
        let files = discover_jshard_files(paths)?;
        if files.is_empty() {
            bail!("no .jshard files found in {:?}", paths);
        }
        let file_counts: Vec<usize> = files
            .par_iter()
            .map(|f| ShardReader::open(f).map(|r| r.expected_records() as usize))
            .collect::<Result<Vec<_>>>()?;
        let total_records: usize = file_counts.iter().sum();
        if total_records == 0 {
            bail!("loaded 0 ShardRecords from {:?}", paths);
        }

        let eff_max = max_buffer_records.max(1);
        let cap = eff_max.min(total_records);
        let fits_in_single_buffer = total_records <= eff_max;

        let mut file_order: Vec<usize> = (0..files.len()).collect();
        file_order.shuffle(rng);

        let producer_rng = ChaCha8Rng::seed_from_u64(rng.random::<u64>());
        let mut producer = ShardChunkProducer {
            files: Arc::new(files),
            file_counts,
            file_order,
            next_file_cursor: 0,
            max_buffer_records: cap,
            pending_records: VecDeque::new(),
            rng: producer_rng,
        };
        let first_buf = producer.produce_next_chunk()?;

        let (prefetch_rx, prefetch_handle) = if fits_in_single_buffer {
            (None, None)
        } else {
            let (tx, rx) = crossbeam_channel::bounded::<Result<Vec<ShardRecord>>>(1);
            let handle = std::thread::Builder::new()
                .name("janri-shard-prefetch".to_string())
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    loop {
                        let next_res = producer.produce_next_chunk();
                        let is_err = next_res.is_err();
                        if tx.send(next_res).is_err() || is_err {
                            break;
                        }
                    }
                })
                .expect("failed to spawn janri-shard-prefetch thread");
            (Some(rx), Some(handle))
        };

        Ok(Self {
            max_buffer_records: cap,
            total_records,
            fits_in_single_buffer,
            buffer: Arc::new(first_buf),
            cursor: 0,
            prefetch_rx,
            prefetch_handle,
        })
    }

    /// Exact total number of [`ShardRecord`]s across all discovered `.jshard` files.
    #[inline]
    pub const fn total_records(&self) -> usize {
        self.total_records
    }

    /// Current in-memory chunk capacity (strictly bounded by `max_buffer_records`).
    #[inline]
    pub const fn buffer_capacity(&self) -> usize {
        self.max_buffer_records
    }

    fn refill_chunk(&mut self, rng: &mut ChaCha8Rng) -> Result<()> {
        if self.fits_in_single_buffer && !self.buffer.is_empty() {
            let mut vec = match Arc::try_unwrap(std::mem::take(&mut self.buffer)) {
                Ok(v) => v,
                Err(shared) => (*shared).clone(),
            };
            vec.shuffle(rng);
            self.buffer = Arc::new(vec);
            self.cursor = 0;
            return Ok(());
        }

        let rx = self
            .prefetch_rx
            .as_ref()
            .context("StreamingShardSampler prefetch channel missing")?;
        let next_buf = rx
            .recv()
            .context("StreamingShardSampler prefetch thread disconnected unexpectedly")??;
        self.buffer = Arc::new(next_buf);
        self.cursor = 0;
        Ok(())
    }

    /// Draw the next shuffled [`ShardRecord`], refilling the bounded chunk buffer when exhausted.
    pub fn next_record(&mut self, rng: &mut ChaCha8Rng) -> Result<&ShardRecord> {
        if self.cursor >= self.buffer.len() {
            self.refill_chunk(rng)?;
        }
        let idx = self.cursor;
        self.cursor += 1;
        Ok(&self.buffer[idx])
    }

    /// Draw an `Arc`-shared `(chunk, index)` handle for zero-copy parallel minibatch construction.
    pub fn next_record_handle(
        &mut self,
        rng: &mut ChaCha8Rng,
    ) -> Result<(Arc<Vec<ShardRecord>>, usize)> {
        if self.cursor >= self.buffer.len() {
            self.refill_chunk(rng)?;
        }
        let idx = self.cursor;
        self.cursor += 1;
        Ok((Arc::clone(&self.buffer), idx))
    }
}

/// Load all [`ShardRecord`]s across one or more `.jshard` file or directory paths (for small test sets).
pub fn load_all_shard_records(paths: &[PathBuf]) -> Result<Vec<ShardRecord>> {
    let files = discover_jshard_files(paths)?;
    if files.is_empty() {
        bail!("no .jshard files found in {:?}", paths);
    }
    let mut all = Vec::new();
    for f in &files {
        let mut chunk = ShardReader::read_all(f)?;
        all.append(&mut chunk);
    }
    Ok(all)
}

/// Clean, filter, chronologically split, and pack `.mjson` / `.mjson.gz` / `.jsonl` games into binary `.jshard` files.
pub fn pack_mjson_to_jshards(cfg: &ShardPackConfig) -> Result<ShardPackReport> {
    let candidates = collect_mjson_candidates(&cfg.input_paths)?;
    let mut report = ShardPackReport {
        files_scanned: candidates.len(),
        ..Default::default()
    };

    let mut accepted = Vec::with_capacity(candidates.len());
    for path in candidates {
        let meta = parse_tenhou_filename(&path);
        if cfg.require_tenhou_phoenix {
            let ok = meta.is_some_and(|m| {
                m.is_four_player && m.is_phoenix && m.is_hanchan && m.has_aka && m.has_kuitan
            });
            if !ok {
                report.files_filtered_meta += 1;
                continue;
            }
        } else if let Some(m) = meta
            && !m.is_four_player
        {
            report.files_filtered_meta += 1;
            continue;
        }

        if let Some(min_y) = cfg.min_year {
            match meta {
                Some(m) if m.year >= min_y => {}
                _ => {
                    report.files_filtered_meta += 1;
                    continue;
                }
            }
        }
        if let Some(max_y) = cfg.max_year {
            match meta {
                Some(m) if m.year <= max_y => {}
                _ => {
                    report.files_filtered_meta += 1;
                    continue;
                }
            }
        }

        accepted.push(path);
    }

    if cfg.chronological {
        accepted.sort_by(|a, b| {
            let ya = parse_tenhou_filename(a).map(|m| m.year);
            let yb = parse_tenhou_filename(b).map(|m| m.year);
            let fa = a.file_name();
            let fb = b.file_name();
            ya.cmp(&yb).then_with(|| fa.cmp(&fb)).then_with(|| a.cmp(b))
        });
    } else {
        accepted.sort();
    }

    // Replay all accepted files while preserving chronological order so incomplete games don't skew val_split_ratio.
    // Wait: to keep RAM strictly bounded O(records_per_shard) even on 100k+ files, if accepted.len() is large we split
    // paths directly, or if small/moderate both give deterministic chronological tail holdout!
    // Even better: two-pass or path-level split? Wait: what if one of 2 files in a test is incomplete and val_split_ratio=0.0?
    // Path-level tail split when val_split_ratio > 0 and val_out_dir.is_some():
    let use_val = cfg.val_out_dir.is_some() && cfg.val_split_ratio > 0.0;
    let val_path_count = if use_val && !accepted.is_empty() {
        let raw = ((accepted.len() as f64) * (cfg.val_split_ratio.clamp(0.0, 1.0) as f64)).round()
            as usize;
        if accepted.len() >= 2 {
            raw.clamp(1, accepted.len() - 1)
        } else {
            raw.min(accepted.len())
        }
    } else {
        0
    };
    let split_at = accepted.len() - val_path_count;
    let (train_paths, val_paths) = accepted.split_at(split_at);

    const PAR_GAMES_CHUNK: usize = 512;
    let pack_t0 = std::time::Instant::now();
    let mut train_writer =
        RollingShardWriter::new(cfg.train_out_dir.clone(), "train", cfg.records_per_shard);
    for (c_idx, chunk) in train_paths.chunks(PAR_GAMES_CHUNK).enumerate() {
        let extracted: Vec<Option<Vec<ShardRecord>>> = chunk
            .par_iter()
            .map(|path| extract_game_shard_records(path, cfg.rules))
            .collect::<Result<Vec<_>>>()?;
        for opt_recs in extracted {
            match opt_recs {
                Some(recs) => {
                    report.train_games += 1;
                    report.train_records += recs.len();
                    for rec in recs {
                        train_writer.push(rec)?;
                    }
                }
                None => {
                    report.files_skipped_incomplete += 1;
                }
            }
        }
        if train_paths.len() > PAR_GAMES_CHUNK {
            let done = ((c_idx + 1) * PAR_GAMES_CHUNK).min(train_paths.len());
            let secs = pack_t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[make-shards] train {}/{} files ({:.0} games/s) | {} records",
                done,
                train_paths.len(),
                (done as f64) / secs,
                report.train_records
            );
        }
    }
    report.train_shards_written = train_writer.finish()?;

    if let Some(val_dir) = &cfg.val_out_dir
        && !val_paths.is_empty()
    {
        let mut val_writer = RollingShardWriter::new(val_dir.clone(), "val", cfg.records_per_shard);
        for chunk in val_paths.chunks(PAR_GAMES_CHUNK) {
            let extracted: Vec<Option<Vec<ShardRecord>>> = chunk
                .par_iter()
                .map(|path| extract_game_shard_records(path, cfg.rules))
                .collect::<Result<Vec<_>>>()?;
            for opt_recs in extracted {
                match opt_recs {
                    Some(recs) => {
                        report.val_games += 1;
                        report.val_records += recs.len();
                        for rec in recs {
                            val_writer.push(rec)?;
                        }
                    }
                    None => {
                        report.files_skipped_incomplete += 1;
                    }
                }
            }
        }
        report.val_shards_written = val_writer.finish()?;
    }

    Ok(report)
}

/// Raw pre-GRP decision emitted during canonical `.mjson` game replay for `.jshard` packing.
#[derive(Clone, Debug)]
pub(crate) struct RawReplayDecision {
    pub round_idx: u8,
    pub scores: [i32; 4],
    pub actor: u8,
    pub at_kan_select: bool,
    pub legal_mask: u64,
    pub chosen_action: u8,
    pub opp_active_wait_bits: [u64; 3],
    pub opp_owns_tile_bits: [u64; 3],
    pub pub_obs: PublicObs,
}

#[derive(Clone, Debug)]
pub(crate) struct RawReplayedGame {
    pub final_scores: [i32; 4],
    pub leftover_kyotaku: u8,
    pub decisions: Vec<RawReplayDecision>,
}

/// Extract finalized [`ShardRecord`]s (with GRP zero-sum `grp_v_dp` populated) from one `.mjson` file.
/// Returns `Ok(None)` if the game is incomplete/disconnected or non-4p.
pub fn extract_game_shard_records(
    path: &Path,
    rules: RulesetConfig,
) -> Result<Option<Vec<ShardRecord>>> {
    let reader = open_mjai_reader(path)?;
    let Some(raw_game) = replay_mjson_non_forced_decisions(reader, rules, true)
        .with_context(|| format!("error replaying {}", path.display()))?
    else {
        return Ok(None);
    };

    let term_v_dps =
        compute_terminal_v_dp(&rules, raw_game.final_scores, raw_game.leftover_kyotaku);
    let mut records = Vec::with_capacity(raw_game.decisions.len());
    for d in raw_game.decisions {
        let term = term_v_dps[d.actor as usize];
        let grp_v_dp = compute_grp_v_dp(&rules, d.scores, d.round_idx, term, d.actor);
        records.push(ShardRecord {
            actor: d.actor,
            at_kan_select: d.at_kan_select,
            legal_mask: d.legal_mask,
            chosen_action: d.chosen_action,
            grp_v_dp,
            opp_active_wait_bits: d.opp_active_wait_bits,
            opp_owns_tile_bits: d.opp_owns_tile_bits,
            pub_obs: d.pub_obs,
        });
    }
    Ok(Some(records))
}

type NextKyokuParams = (u8, u8, u8, [i32; 4]);
type PendingHoraEntry = (u8, u8, Vec<Tile34>, Option<[i32; 4]>);
type DeferredReachCheck = (u8, Option<[i32; 4]>, Option<[i32; 4]>, usize);

/// Canonical 0-error `mjai` stream replayer visiting every **non-forced decision**
/// (`legal_mask.count() >= 2`, simultaneous `Claim` windows iterated strictly in ascending `actor = 0, 1, 2, 3` order,
/// including two-step `Reach -> ReachDiscard`, `Chi/Pon -> MeldDiscard`, and `Kan -> KanSelect`).
///
/// Returns `Ok(None)` if the game is incomplete (`EndGame` missing or mid-match disconnect) or not 4-player.
pub(crate) fn replay_mjson_non_forced_decisions<R: BufRead>(
    reader: R,
    rules: RulesetConfig,
    require_complete_end_game: bool,
) -> Result<Option<RawReplayedGame>> {
    let mut saw_start_game = false;
    let mut saw_end_game = false;
    let mut kyokus_count = 0usize;

    let mut current_kyoku: Option<KyokuState> = None;
    let mut expected_next: Option<Option<NextKyokuParams>> = None;
    let mut tracked_scores = [rules.start_score; 4];
    let mut tracked_kyotaku = 0u8;
    let mut pending_horas: Vec<PendingHoraEntry> = Vec::with_capacity(3);
    let mut deferred_doras: Vec<(Tile34, bool)> = Vec::with_capacity(2);
    let mut deferred_reach: Option<DeferredReachCheck> = None;
    let mut decisions = Vec::with_capacity(256);

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = line_res.with_context(|| format!("I/O error at line {line_no}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: MjaiEvent = match serde_json::from_str(trimmed) {
            Ok(e) => e,
            Err(err) => {
                // Non-4p sanma `StartKyoku` with 3 tehais fails `[[String; 13]; 4]` deserialization;
                // if it's a 3p `start_kyoku` line, reject cleanly if non-4p, otherwise propagate JSON error.
                if trimmed.contains("\"start_kyoku\"") && trimmed.contains("\"tehais\"") {
                    return Ok(None);
                }
                return Err(err).with_context(|| format!("JSON parse error at line {line_no}"));
            }
        };

        match ev {
            MjaiEvent::StartGame { names, .. } => {
                if !names.is_empty() && names.len() != 4 {
                    return Ok(None);
                }
                saw_start_game = true;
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
                let rw = parse_bakaze(&bakaze)?;
                let k_idx = kyoku.checked_sub(1).context("kyoku must be 1..=4")?;
                let round_num = rw * 4 + k_idx;
                let init_scores = scores.unwrap_or(tracked_scores);

                if let Some(exp) = expected_next.take() {
                    let Some((exp_round, exp_honba, exp_kyotaku, exp_scores)) = exp else {
                        bail!(
                            "line {line_no}: game should have ended before StartKyoku(round={round_num})"
                        );
                    };
                    if (round_num, honba, kyotaku, init_scores)
                        != (exp_round, exp_honba, exp_kyotaku, exp_scores)
                    {
                        bail!(
                            "line {line_no}: kyoku transition mismatch: got ({round_num}, {honba}, {kyotaku}, {init_scores:?}) != expected ({exp_round}, {exp_honba}, {exp_kyotaku}, {exp_scores:?})"
                        );
                    }
                }

                tracked_scores = init_scores;
                tracked_kyotaku = kyotaku;
                let (dora_t, dora_aka) = parse_known_tile(&dora_marker)?;
                let mut players: [PlayerState; 4] = Default::default();
                for seat in 0..4 {
                    for ts in &tehais[seat] {
                        match Tile34::parse_mjai(ts) {
                            Some(MjaiTile::Known { tile, is_aka }) => {
                                if !players[seat].hand.add(tile, is_aka) {
                                    bail!("line {line_no}: >4 copies in initial deal");
                                }
                            }
                            Some(MjaiTile::Unknown) => {
                                return Ok(None);
                            }
                            None => bail!("line {line_no}: invalid tehai '{ts}'"),
                        }
                    }
                }
                let mut new_ks = KyokuState::new_from_stream(
                    rules,
                    rw,
                    k_idx,
                    honba,
                    kyotaku,
                    oya,
                    init_scores,
                    dora_t,
                    players,
                );
                new_ks.record_dora_indicator_aka(dora_t, dora_aka);
                current_kyoku = Some(new_ks);
                pending_horas.clear();
                deferred_doras.clear();
                deferred_reach = None;
            }
            MjaiEvent::Tsumo { actor, pai } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("tsumo outside active kyoku")?;
                if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                    resolve_non_ron_claim_window(
                        ks,
                        [None; 4],
                        &mut deferred_doras,
                        &mut deferred_reach,
                        &mut decisions,
                    )?;
                }
                if ks.phase != (DecisionPhase::SelfTurn { actor }) {
                    bail!(
                        "line {line_no}: unexpected tsumo actor={actor} in phase {:?}",
                        ks.phase
                    );
                }
                if ks.live_remaining == 0 {
                    bail!("line {line_no}: tsumo when live_remaining == 0");
                }
                ks.live_remaining -= 1;
                match Tile34::parse_mjai(&pai) {
                    Some(MjaiTile::Known { tile, is_aka }) => {
                        ks.players[actor as usize].hand.add(tile, is_aka);
                        ks.players[actor as usize].last_drawn = Some((tile, is_aka));
                    }
                    Some(MjaiTile::Unknown) => return Ok(None),
                    None => bail!("line {line_no}: invalid tsumo tile '{pai}'"),
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("dora outside active kyoku")?;
                let (dt, dt_aka) = parse_known_tile(&dora_marker)?;
                match ks.phase {
                    DecisionPhase::Claim { is_kakan: true, .. }
                    | DecisionPhase::Claim { is_ankan: true, .. } => {
                        // Chankan window passed by all eligible claimants before Kan-Dora flip.
                        resolve_non_ron_claim_window(
                            ks,
                            [None; 4],
                            &mut deferred_doras,
                            &mut deferred_reach,
                            &mut decisions,
                        )?;
                        ks.dora_indicators.push(dt);
                        ks.record_dora_indicator_aka(dt, dt_aka);
                        ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
                    }
                    DecisionPhase::Claim { .. } => {
                        // Post-discard Kan-Dora flip arrived while simultaneous discard Claim window is still open;
                        // defer pushing `dt` until all claimants emit on the pre-flip state!
                        deferred_doras.push((dt, dt_aka));
                    }
                    _ => {
                        ks.dora_indicators.push(dt);
                        ks.record_dora_indicator_aka(dt, dt_aka);
                        ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
                    }
                }
            }
            MjaiEvent::Reach { actor } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("reach outside active kyoku")?;
                emit_and_apply_single(ks, actor, Action::REACH, line_no, &mut decisions)?;
            }
            MjaiEvent::Dahai { actor, pai, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("dahai outside active kyoku")?;
                let (tile, is_aka) = parse_known_tile(&pai)?;
                let act = Action::from_discard(tile, is_aka);
                emit_and_apply_single(ks, actor, act, line_no, &mut decisions)?;
            }
            MjaiEvent::ReachAccepted {
                actor,
                deltas,
                scores,
            } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("reach_accepted outside active kyoku")?;
                if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                    // Defer checking/accepting until the simultaneous Claim window emits & resolves!
                    deferred_reach = Some((actor, deltas, scores, line_no));
                } else {
                    verify_reach_accepted(ks, actor, deltas, scores, line_no)?;
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let ks = current_kyoku.as_mut().context("chi outside active kyoku")?;
                let DecisionPhase::Claim { discarder, .. } = ks.phase else {
                    bail!("line {line_no}: chi outside Claim phase ({:?})", ks.phase);
                };
                if target != discarder {
                    bail!("line {line_no}: chi target {target} != discarder {discarder}");
                }
                let (_, called_aka, chi_act, pairs) = decode_mjai_chi(&pai, &consumed)?;
                let mut exact_hand = ks.players[actor as usize].hand;
                for &(pt, p_aka) in &pairs {
                    if !exact_hand.remove(pt, p_aka) {
                        bail!(
                            "line {line_no}: chi consumed tile ({pt}, {p_aka}) missing from hand"
                        );
                    }
                }
                let exact_aka = (called_aka as u8) + (pairs[0].1 as u8) + (pairs[1].1 as u8);

                let mut claim_actions = [None; 4];
                claim_actions[actor as usize] = Some(chi_act);
                resolve_non_ron_claim_window(
                    ks,
                    claim_actions,
                    &mut deferred_doras,
                    &mut deferred_reach,
                    &mut decisions,
                )?;
                ks.players[actor as usize].hand = exact_hand;
                if let Some(m) = ks.players[actor as usize].melds.last_mut() {
                    m.aka_count = exact_aka;
                }
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let ks = current_kyoku.as_mut().context("pon outside active kyoku")?;
                let DecisionPhase::Claim { discarder, .. } = ks.phase else {
                    bail!("line {line_no}: pon outside Claim phase ({:?})", ks.phase);
                };
                if target != discarder {
                    bail!("line {line_no}: pon target {target} != discarder {discarder}");
                }
                let (_, called_aka) = parse_known_tile(&pai)?;
                let (c0, a0) = parse_known_tile(&consumed[0])?;
                let (c1, a1) = parse_known_tile(&consumed[1])?;
                let mut exact_hand = ks.players[actor as usize].hand;
                if !exact_hand.remove(c0, a0) || !exact_hand.remove(c1, a1) {
                    bail!("line {line_no}: pon consumed tiles missing from hand");
                }
                let exact_aka = (called_aka as u8) + (a0 as u8) + (a1 as u8);

                let mut claim_actions = [None; 4];
                claim_actions[actor as usize] = Some(Action::PON);
                resolve_non_ron_claim_window(
                    ks,
                    claim_actions,
                    &mut deferred_doras,
                    &mut deferred_reach,
                    &mut decisions,
                )?;
                ks.players[actor as usize].hand = exact_hand;
                if let Some(m) = ks.players[actor as usize].melds.last_mut() {
                    m.aka_count = exact_aka;
                }
            }
            MjaiEvent::Daiminkan { actor, target, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("daiminkan outside active kyoku")?;
                let DecisionPhase::Claim { discarder, .. } = ks.phase else {
                    bail!(
                        "line {line_no}: daiminkan outside Claim phase ({:?})",
                        ks.phase
                    );
                };
                if target != discarder {
                    bail!("line {line_no}: daiminkan target {target} != discarder {discarder}");
                }
                let mut claim_actions = [None; 4];
                claim_actions[actor as usize] = Some(Action::KAN);
                resolve_non_ron_claim_window(
                    ks,
                    claim_actions,
                    &mut deferred_doras,
                    &mut deferred_reach,
                    &mut decisions,
                )?;
            }
            MjaiEvent::Ankan { actor, consumed } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("ankan outside active kyoku")?;
                let (kt, _) = parse_known_tile(&consumed[0])?;
                emit_and_apply_self_kan(ks, actor, kt, line_no, &mut decisions)?;
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("kakan outside active kyoku")?;
                let (kt, _) = parse_known_tile(&pai)?;
                emit_and_apply_self_kan(ks, actor, kt, line_no, &mut decisions)?;
            }
            MjaiEvent::Hora {
                actor,
                target,
                ura_markers,
                deltas,
                ..
            } => {
                let mut uras = Vec::with_capacity(ura_markers.len());
                for u in &ura_markers {
                    let (ut, _) = parse_known_tile(u)?;
                    uras.push(ut);
                }
                pending_horas.push((actor, target, uras, deltas));
            }
            MjaiEvent::Ryukyoku { reason, deltas, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("ryukyoku outside active kyoku")?;
                apply_ryukyoku_with_emissions(
                    ks,
                    reason.as_deref(),
                    deltas,
                    line_no,
                    &mut deferred_doras,
                    &mut deferred_reach,
                    &mut decisions,
                )?;
            }
            MjaiEvent::EndKyoku => {
                let ks = current_kyoku
                    .as_mut()
                    .context("end_kyoku outside active kyoku")?;
                if !pending_horas.is_empty() {
                    apply_horas_with_emissions(ks, &pending_horas, line_no, &mut decisions)?;
                    pending_horas.clear();
                }
                let Some(outcome) = ks.outcome.as_ref() else {
                    return Ok(None);
                };
                tracked_scores = ks.scores;
                tracked_kyotaku = ks.kyotaku;
                let round_num = ks.round_wind * 4 + ks.kyoku_idx;
                expected_next = Some(GameState::compute_next_kyoku_params(
                    &rules, round_num, ks.honba, ks.kyotaku, ks.scores, outcome,
                ));
                kyokus_count += 1;
                current_kyoku = None;
                deferred_doras.clear();
                deferred_reach = None;
            }
            MjaiEvent::EndGame => {
                saw_end_game = true;
            }
            MjaiEvent::Kita { .. } => {
                bail!("line {line_no}: 3-player Sanma Kita is unsupported in 4-player V1 .jshard");
            }
            MjaiEvent::None => {}
        }
    }

    if !saw_start_game || kyokus_count == 0 {
        return Ok(None);
    }
    if require_complete_end_game {
        if !saw_end_game || current_kyoku.is_some() {
            return Ok(None);
        }
        if matches!(expected_next, Some(Some(_))) {
            return Ok(None);
        }
    }

    Ok(Some(RawReplayedGame {
        final_scores: tracked_scores,
        leftover_kyotaku: tracked_kyotaku,
        decisions,
    }))
}

fn maybe_emit_decision(
    ks: &KyokuState,
    actor: u8,
    chosen: Action,
    line_no: usize,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    let legal = ks.legal_actions(actor);
    if !legal.contains(chosen) {
        bail!(
            "line {line_no}: action {chosen:?} illegal for actor {actor} in phase {:?} (mask={:012x})",
            ks.phase,
            legal.0
        );
    }
    if legal.count() >= 2 {
        let at_kan_select = ks.phase.is_kan_select();
        let pub_obs = PublicObs::encode(ks, actor);
        let aux = AuxHiddenTargets::extract(OracleHandsView::from_kyoku(ks, actor));
        decisions.push(RawReplayDecision {
            round_idx: ks.round_wind * 4 + ks.kyoku_idx,
            scores: ks.scores,
            actor,
            at_kan_select,
            legal_mask: legal.0,
            chosen_action: chosen.0,
            opp_active_wait_bits: encode_tile34_bitmasks(&aux.opp_active_wait),
            opp_owns_tile_bits: encode_tile34_bitmasks(&aux.opp_owns_tile),
            pub_obs,
        });
    }
    Ok(())
}

fn emit_and_apply_single(
    ks: &mut KyokuState,
    actor: u8,
    chosen: Action,
    line_no: usize,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    maybe_emit_decision(ks, actor, chosen, line_no, decisions)?;
    if !ks.apply_action(actor, chosen) {
        bail!("line {line_no}: failed to apply action {chosen:?} for actor {actor}");
    }
    Ok(())
}

fn emit_and_apply_self_kan(
    ks: &mut KyokuState,
    actor: u8,
    kan_tile: Tile34,
    line_no: usize,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    emit_and_apply_single(ks, actor, Action::KAN, line_no, decisions)?;
    if ks.phase == (DecisionPhase::KanSelect { actor }) {
        let sel_act = Action::from_kan_tile(kan_tile);
        emit_and_apply_single(ks, actor, sel_act, line_no, decisions)?;
    }
    Ok(())
}

fn verify_reach_accepted(
    ks: &mut KyokuState,
    actor: u8,
    deltas: Option<[i32; 4]>,
    scores: Option<[i32; 4]>,
    line_no: usize,
) -> Result<()> {
    if ks.pending_reach_actor == Some(actor) {
        ks.scores[actor as usize] -= 1000;
        ks.kyotaku += 1;
        ks.players[actor as usize].is_riichi = true;
        ks.players[actor as usize].is_ippatsu = true;
        ks.pending_reach_actor = None;
    } else if !ks.players[actor as usize].is_riichi {
        bail!("line {line_no}: unexpected reach_accepted for actor {actor}");
    }
    if let Some(d) = deltas {
        let mut exp_d = [0i32; 4];
        exp_d[actor as usize] = -1000;
        if d != exp_d {
            bail!("line {line_no}: reach_accepted delta mismatch");
        }
    }
    if let Some(sc) = scores
        && sc != ks.scores
    {
        bail!(
            "line {line_no}: reach_accepted scores mismatch: got {sc:?}, expected {:?}",
            ks.scores
        );
    }
    Ok(())
}

fn resolve_non_ron_claim_window(
    ks: &mut KyokuState,
    claim_actions: [Option<Action>; 4],
    deferred_doras: &mut Vec<(Tile34, bool)>,
    deferred_reach: &mut Option<DeferredReachCheck>,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    // 1. Emit all open claimants strictly in ascending `actor = 0, 1, 2, 3` order on the un-mutated Claim state!
    let mut to_apply: Vec<(u8, Action)> = Vec::with_capacity(3);
    for actor in 0..4u8 {
        if ks.claim_responses[actor as usize].is_none() {
            let chosen = claim_actions[actor as usize].unwrap_or(Action::PASS);
            maybe_emit_decision(ks, actor, chosen, 0, decisions)?;
            to_apply.push((actor, chosen));
        }
    }

    // 2. Apply all claim responses so `KyokuState::try_resolve_claims()` resolves the window cleanly.
    for (actor, chosen) in to_apply {
        if !ks.apply_action(actor, chosen) {
            bail!("failed to apply claim action {chosen:?} for actor {actor}");
        }
    }

    // 3. Verify any deferred `ReachAccepted` and push any deferred post-discard Kan-Dora flips.
    if let Some((r_actor, deltas, scores, r_line)) = deferred_reach.take() {
        verify_reach_accepted(ks, r_actor, deltas, scores, r_line)?;
    }
    for (dt, dt_aka) in deferred_doras.drain(..) {
        ks.dora_indicators.push(dt);
        ks.record_dora_indicator_aka(dt, dt_aka);
        ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
    }

    Ok(())
}

fn apply_horas_with_emissions(
    ks: &mut KyokuState,
    horas: &[PendingHoraEntry],
    line_no: usize,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    if horas.len() == 1 && horas[0].0 == horas[0].1 {
        // Self-turn Tsumo Hora
        let (winner, _, ref uras, exp_deltas) = horas[0];
        maybe_emit_decision(ks, winner, Action::HORA, line_no, decisions)?;

        let p = &ks.players[winner as usize];
        let (win_tile, _) = p.last_drawn.context("tsumo winner missing last_drawn")?;
        let is_first = !ks.any_call_or_kan && !p.has_discarded;
        let ctx = AgariContext {
            closed_counts: &p.hand.counts,
            melds: &p.melds,
            win_tile,
            is_tsumo: true,
            seat_wind: ks.seat_wind(winner),
            round_wind: ks.round_wind,
            is_riichi: p.is_riichi,
            is_double_riichi: p.is_double_riichi,
            is_ippatsu: p.is_ippatsu,
            is_rinshan: ks.is_rinshan_turn,
            is_chankan: false,
            is_haitei: ks.live_remaining == 0 && !ks.is_rinshan_turn,
            is_houtei: false,
            is_tenhou: is_first && winner == ks.oya,
            is_chiihou: is_first && winner != ks.oya,
            total_aka_count: p.total_aka_with(false),
            kita_count: p.kita_count,
            dora_indicators: &ks.dora_indicators,
            ura_dora_indicators: uras,
            rules: ks.rules.scoring,
        };
        let agari = score_agari(&ctx)
            .with_context(|| format!("line {line_no}: score_agari failed on legal Tsumo"))?;
        let pao = ks.resolve_pao(winner, &agari);
        let deltas = settle_hora_deltas(&agari, ks.oya, winner, winner, ks.honba, ks.kyotaku, pao);
        if let Some(exp_d) = exp_deltas
            && deltas != exp_d
        {
            bail!(
                "line {line_no}: Tsumo delta mismatch for actor {winner}: computed {deltas:?} != log {exp_d:?}"
            );
        }
        for (sc, &d) in ks.scores.iter_mut().zip(deltas.iter()) {
            *sc += d;
        }
        ks.kyotaku = 0;
        let wins = std::iter::once((winner, winner, agari, deltas) as HoraRecord).collect();
        ks.outcome = Some(KyokuOutcome::Hora {
            wins,
            total_deltas: deltas,
        });
        ks.phase = DecisionPhase::Finished;
    } else {
        // Simultaneous Claim Ron / Chankan (single or multi-ron)
        let DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            ..
        } = ks.phase
        else {
            bail!(
                "line {line_no}: Ron HORA outside Claim phase ({:?})",
                ks.phase
            );
        };

        let mut claim_actions = [None; 4];
        for &(w, t, _, _) in horas {
            if t != discarder {
                bail!("line {line_no}: Ron target {t} != discarder {discarder}");
            }
            claim_actions[w as usize] = Some(Action::HORA);
        }

        // Emit all open claimants strictly in ascending `actor = 0, 1, 2, 3` order!
        for actor in 0..4u8 {
            if ks.claim_responses[actor as usize].is_none() {
                let chosen = claim_actions[actor as usize].unwrap_or(Action::PASS);
                maybe_emit_decision(ks, actor, chosen, line_no, decisions)?;
            }
        }

        let mut total_deltas = [0i32; 4];
        let mut wins_vec: Vec<HoraRecord> = Vec::with_capacity(horas.len());
        for (idx, &(winner, _, ref uras, exp_deltas)) in horas.iter().enumerate() {
            let p = &ks.players[winner as usize];
            let mut c = p.hand.counts;
            c[tile.index()] += 1;
            let ctx = AgariContext {
                closed_counts: &c,
                melds: &p.melds,
                win_tile: tile,
                is_tsumo: false,
                seat_wind: ks.seat_wind(winner),
                round_wind: ks.round_wind,
                is_riichi: p.is_riichi,
                is_double_riichi: p.is_double_riichi,
                is_ippatsu: p.is_ippatsu,
                is_rinshan: false,
                is_chankan: is_kakan,
                is_haitei: false,
                is_houtei: ks.live_remaining == 0 && !is_kakan,
                is_tenhou: false,
                is_chiihou: false,
                total_aka_count: p.total_aka_with(is_aka),
                kita_count: p.kita_count,
                dora_indicators: &ks.dora_indicators,
                ura_dora_indicators: uras,
                rules: ks.rules.scoring,
            };
            let agari = score_agari(&ctx)
                .with_context(|| format!("line {line_no}: score_agari failed on legal Ron"))?;
            let pao = ks.resolve_pao(winner, &agari);
            let honba_for_this = if idx == 0 || !ks.rules.double_ron_honba_atamahane {
                ks.honba
            } else {
                0
            };
            let kyotaku_for_this = if idx == 0 { ks.kyotaku } else { 0 };
            let deltas = settle_hora_deltas(
                &agari,
                ks.oya,
                winner,
                discarder,
                honba_for_this,
                kyotaku_for_this,
                pao,
            );
            if let Some(exp_d) = exp_deltas
                && deltas != exp_d
            {
                bail!(
                    "line {line_no}: Ron[{idx}] delta mismatch (winner={winner}): computed {deltas:?} != log {exp_d:?}"
                );
            }
            for i in 0..4 {
                ks.scores[i] += deltas[i];
                total_deltas[i] += deltas[i];
            }
            wins_vec.push((winner, discarder, agari, deltas));
        }
        ks.kyotaku = 0;
        ks.pending_reach_actor = None;
        ks.outcome = Some(KyokuOutcome::Hora {
            wins: wins_vec.into_iter().collect(),
            total_deltas,
        });
        ks.phase = DecisionPhase::Finished;
    }
    Ok(())
}

fn apply_ryukyoku_with_emissions(
    ks: &mut KyokuState,
    reason: Option<&str>,
    exp_deltas: Option<[i32; 4]>,
    line_no: usize,
    deferred_doras: &mut Vec<(Tile34, bool)>,
    deferred_reach: &mut Option<DeferredReachCheck>,
    decisions: &mut Vec<RawReplayDecision>,
) -> Result<()> {
    match ks.phase {
        DecisionPhase::SelfTurn { actor } => {
            emit_and_apply_single(ks, actor, Action::RYUKYOKU, line_no, decisions)?;
        }
        DecisionPhase::Claim { discarder, .. } => {
            let mut ron_capable = 0usize;
            for opp in 0..4u8 {
                if opp != discarder && ks.legal_actions(opp).contains(Action::HORA) {
                    ron_capable += 1;
                }
            }
            if reason == Some("sanchahou") || (ron_capable == 3 && ks.live_remaining > 0) {
                if ron_capable < 3 {
                    bail!("line {line_no}: log claims sanchahou, only {ron_capable} could Ron");
                }
                let mut claim_actions = [None; 4];
                for opp in 0..4u8 {
                    if opp != discarder {
                        claim_actions[opp as usize] = Some(Action::HORA);
                    }
                }
                resolve_non_ron_claim_window(
                    ks,
                    claim_actions,
                    deferred_doras,
                    deferred_reach,
                    decisions,
                )?;
            } else {
                resolve_non_ron_claim_window(
                    ks,
                    [None; 4],
                    deferred_doras,
                    deferred_reach,
                    decisions,
                )?;
            }
        }
        DecisionPhase::Finished => {}
        other => bail!("line {line_no}: unexpected ryukyoku in phase {other:?}"),
    }

    if ks.phase != DecisionPhase::Finished {
        ks.outcome = Some(KyokuOutcome::Ryukyoku {
            reason: DrawReason::Sanchahou,
            tenpai: [false; 4],
            deltas: [0; 4],
        });
        ks.phase = DecisionPhase::Finished;
    }

    if let Some(exp_d) = exp_deltas {
        let Some(KyokuOutcome::Ryukyoku { deltas, .. }) = ks.outcome else {
            bail!("line {line_no}: expected Ryukyoku outcome");
        };
        if deltas != exp_d {
            bail!("line {line_no}: Ryukyoku delta mismatch: computed {deltas:?} != log {exp_d:?}");
        }
    }
    Ok(())
}
