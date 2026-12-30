//! Atomic full-state RL training checkpoints (`--resume`) stored purely in lossless `FP32`
//! `.safetensors` + `.json` (zero arbitrary-code deserialization dependencies).
//!
//! Persists and restores:
//! - Live `master_params` and `ema_params` (`master.safetensors`, `ema.safetensors`)
//! - Active rolling Nash magnet / KL anchor (`magnet.safetensors`)
//! - Full AdamW first & second moments + per-parameter step counters (`optim_exp_avg.safetensors`, `optim_exp_avg_sq.safetensors`, `param_steps`)
//! - Full `OpponentLeague` historical snapshot weights (`league/*.safetensors`), `games_played`, `win_score_ema`, `elo`, `pinned`, `is_examiner`, and `learner_elo`.

use crate::shard::save_safetensors_atomic;
use anyhow::{Context, Result, bail};
use janri_arena::{
    OpponentLeague, V2CompactHanchanReplay, read_v2_critic_replay_stream,
    write_v2_critic_replay_stream,
};
use janri_nn::{
    InferenceEngine, JanriWeights, OptimizerState, RlStepMetrics, SafetensorsDtype, TrainEngine,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Metadata for a single persisted [`OpponentLeague`] entry inside `<save_dir>/resume/league/`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedLeagueEntryMeta {
    pub id: String,
    pub file_name: String,
    pub games_played: u64,
    pub win_score_ema: f64,
    pub elo: f64,
    pub pinned: bool,
    #[serde(default)]
    pub is_examiner: bool,
}

/// Complete JSON sidecar written atomically to `<save_dir>/resume/resume_state.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RlCheckpointMeta {
    pub pipeline: String,
    pub completed_epochs: usize,
    pub total_games: usize,
    pub total_rl_steps: usize,
    pub magnet_updates: usize,
    pub magnet_updates_rejected: usize,
    pub warmup_unfreeze_logged: bool,
    pub entered_tail_logged: bool,
    pub elapsed_sec_offset: f64,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub param_steps: Vec<i64>,
    pub learner_elo: f64,
    pub initial_metrics: RlStepMetrics,
    pub final_metrics: RlStepMetrics,
    pub league_entries: Vec<SavedLeagueEntryMeta>,
}

/// Loaded full-state RL checkpoint ready to restore into `TrainEngine`, `magnet`, and `OpponentLeague`.
pub struct LoadedRlCheckpoint {
    pub meta: RlCheckpointMeta,
    pub master_weights: JanriWeights,
    pub ema_weights: JanriWeights,
    pub magnet_weights: JanriWeights,
    pub eval_anchor_weights: Option<JanriWeights>,
    pub optim_state: OptimizerState,
    pub league_snapshots: Vec<(SavedLeagueEntryMeta, JanriWeights)>,
}

fn sanitize_snapshot_filename(id: &str) -> String {
    let clean: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{clean}.safetensors")
}

/// Return `<save_dir>/resume/resume_state.json`.
pub fn rl_resume_meta_path(save_dir: &Path) -> PathBuf {
    save_dir.join("resume").join("resume_state.json")
}

/// Return `<save_dir>/resume/critic_replay.bin`.
pub fn v2_critic_replay_path(save_dir: &Path) -> PathBuf {
    save_dir.join("resume").join("critic_replay.bin")
}

/// Atomically persist the Stage 2 `critic_replay_buf` (`VecDeque<Arc<V2CompactHanchanReplay>>`)
/// to `<save_dir>/resume/critic_replay.bin`.
pub fn save_v2_critic_replay_atomic(
    save_dir: &Path,
    replay_buf: &VecDeque<Arc<V2CompactHanchanReplay>>,
) -> Result<()> {
    let resume_dir = save_dir.join("resume");
    fs::create_dir_all(&resume_dir)
        .with_context(|| format!("failed to create {}", resume_dir.display()))?;
    let dst_path = resume_dir.join("critic_replay.bin");
    let tmp_path = resume_dir.join("critic_replay.bin.tmp");
    {
        let file = fs::File::create(&tmp_path)
            .with_context(|| format!("failed creating {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        write_v2_critic_replay_stream(
            &mut writer,
            replay_buf.len(),
            replay_buf.iter().map(Arc::as_ref),
        )?;
        writer.flush()?;
    }
    fs::rename(&tmp_path, &dst_path).with_context(|| {
        format!(
            "failed renaming {} -> {}",
            tmp_path.display(),
            dst_path.display()
        )
    })?;
    Ok(())
}

/// Restore `<save_dir>/resume/critic_replay.bin` into a bounded `VecDeque`.
/// Smoothly returns an empty `VecDeque` when resuming from an older checkpoint without `critic_replay.bin`.
pub fn try_load_v2_critic_replay(
    save_dir: &Path,
    max_games: usize,
) -> Result<VecDeque<Arc<V2CompactHanchanReplay>>> {
    let path = v2_critic_replay_path(save_dir);
    if !path.is_file() || max_games == 0 {
        return Ok(VecDeque::with_capacity(max_games.min(32_768)));
    }
    let file =
        fs::File::open(&path).with_context(|| format!("failed opening {}", path.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut magic = [0u8; 8];
    if let Err(e) = std::io::Read::read_exact(&mut reader, &mut magic) {
        return Err(e).with_context(|| format!("failed reading header from {}", path.display()));
    }
    if &magic == b"JV2CRPL1" || &magic == b"JV2CRPL2" {
        eprintln!(
            "[checkpoint] Skipping {} with older replay header {:?}; starting with empty critic replay buffer.",
            path.display(),
            std::str::from_utf8(&magic).unwrap_or("legacy"),
        );
        return Ok(VecDeque::with_capacity(max_games.min(32_768)));
    }
    let mut chained = std::io::Read::chain(std::io::Cursor::new(magic), reader);
    let mut games = read_v2_critic_replay_stream(&mut chained)
        .with_context(|| format!("failed decoding {}", path.display()))?;
    if games.len() > max_games {
        let drop_n = games.len() - max_games;
        games.drain(0..drop_n);
    }
    let mut dq = VecDeque::with_capacity(max_games.min(32_768).max(games.len()));
    dq.extend(games);
    Ok(dq)
}

/// Save a complete, atomic RL training resume checkpoint under `<save_dir>/resume/`.
#[allow(clippy::too_many_arguments)]
pub fn save_rl_checkpoint(
    save_dir: &Path,
    pipeline: &str,
    trainer: &TrainEngine,
    ema_override: Option<&JanriWeights>,
    magnet_eng: &InferenceEngine,
    eval_anchor_eng: Option<&InferenceEngine>,
    league: &OpponentLeague,
    completed_epochs: usize,
    total_games: usize,
    total_rl_steps: usize,
    magnet_updates: usize,
    magnet_updates_rejected: usize,
    warmup_unfreeze_logged: bool,
    entered_tail_logged: bool,
    elapsed_sec_offset: f64,
    tail_checkpoints_saved: &[PathBuf],
    initial_metrics: RlStepMetrics,
    final_metrics: RlStepMetrics,
) -> Result<()> {
    let resume_dir = save_dir.join("resume");
    let league_dir = resume_dir.join("league");
    fs::create_dir_all(&league_dir)
        .with_context(|| format!("failed to create {}", league_dir.display()))?;

    let master_w = trainer.export_weights();
    let owned_ema;
    let ema_w = match ema_override {
        Some(w) => w,
        None => {
            owned_ema = trainer.export_ema_weights();
            &owned_ema
        }
    };
    let magnet_w = magnet_eng.export_weights();
    let optim = trainer.export_optimizer_state();

    save_safetensors_atomic(
        &master_w,
        &resume_dir.join("master.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        ema_w,
        &resume_dir.join("ema.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        &magnet_w,
        &resume_dir.join("magnet.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    let eval_anchor_path = resume_dir.join("eval_anchor.safetensors");
    if let Some(eval_eng) = eval_anchor_eng
        && !eval_anchor_path.is_file()
    {
        let eval_w = eval_eng.export_weights();
        save_safetensors_atomic(&eval_w, &eval_anchor_path, SafetensorsDtype::F32, false)?;
    }
    save_safetensors_atomic(
        &optim.exp_avg,
        &resume_dir.join("optim_exp_avg.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        &optim.exp_avg_sq,
        &resume_dir.join("optim_exp_avg_sq.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;

    let mut active_files = HashSet::with_capacity(league.len());
    let mut league_entries = Vec::with_capacity(league.len());
    for entry in league.entries() {
        let file_name = sanitize_snapshot_filename(&entry.id);
        let snap_path = league_dir.join(&file_name);
        // Write historical snapshot weights once (or always refresh mutable examiner/pinned IDs if absent).
        if !snap_path.is_file() {
            let snap_w = entry.client.engine().export_weights();
            save_safetensors_atomic(&snap_w, &snap_path, SafetensorsDtype::F32, false)?;
        }
        active_files.insert(file_name.clone());
        league_entries.push(SavedLeagueEntryMeta {
            id: entry.id.clone(),
            file_name,
            games_played: entry.games_played,
            win_score_ema: entry.win_score_ema,
            elo: entry.elo,
            pinned: entry.pinned,
            is_examiner: entry.is_examiner,
        });
    }

    // Prune evicted snapshot files no longer referenced by `OpponentLeague`.
    if let Ok(rd) = fs::read_dir(&league_dir) {
        for item in rd.flatten() {
            let fname = item.file_name();
            if let Some(s) = fname.to_str()
                && s.ends_with(".safetensors")
                && !active_files.contains(s)
            {
                let _ = fs::remove_file(item.path());
            }
        }
    }

    let meta = RlCheckpointMeta {
        pipeline: pipeline.to_string(),
        completed_epochs,
        total_games,
        total_rl_steps,
        magnet_updates,
        magnet_updates_rejected,
        warmup_unfreeze_logged,
        entered_tail_logged,
        elapsed_sec_offset,
        tail_checkpoints_saved: tail_checkpoints_saved.to_vec(),
        param_steps: optim.param_steps,
        learner_elo: league.learner_elo(),
        initial_metrics,
        final_metrics,
        league_entries,
    };

    let meta_path = resume_dir.join("resume_state.json");
    let tmp_meta = resume_dir.join("resume_state.json.tmp");
    let json_bytes = serde_json::to_vec_pretty(&meta)?;
    fs::write(&tmp_meta, json_bytes)?;
    fs::rename(&tmp_meta, &meta_path)?;
    Ok(())
}

/// Attempt to load an existing RL training resume checkpoint from `<save_dir>/resume/`.
/// Returns `Ok(None)` if `resume_state.json` does not exist yet.
pub fn try_load_rl_checkpoint(save_dir: &Path) -> Result<Option<LoadedRlCheckpoint>> {
    let resume_dir = save_dir.join("resume");
    let meta_path = resume_dir.join("resume_state.json");
    if !meta_path.is_file() {
        return Ok(None);
    }

    let raw = fs::read_to_string(&meta_path)
        .with_context(|| format!("failed reading {}", meta_path.display()))?;
    let meta: RlCheckpointMeta = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing {}", meta_path.display()))?;

    let master_weights = JanriWeights::load_safetensors(&resume_dir.join("master.safetensors"))?;
    let ema_weights = JanriWeights::load_safetensors(&resume_dir.join("ema.safetensors"))?;
    let magnet_weights = JanriWeights::load_safetensors(&resume_dir.join("magnet.safetensors"))?;
    let eval_anchor_file = resume_dir.join("eval_anchor.safetensors");
    let eval_anchor_weights = if eval_anchor_file.is_file() {
        Some(JanriWeights::load_safetensors(&eval_anchor_file)?)
    } else {
        None
    };
    let exp_avg = JanriWeights::load_safetensors(&resume_dir.join("optim_exp_avg.safetensors"))?;
    let exp_avg_sq =
        JanriWeights::load_safetensors(&resume_dir.join("optim_exp_avg_sq.safetensors"))?;

    if meta.param_steps.len() != master_weights.tensors.len() {
        bail!(
            "RL checkpoint param_steps len ({}) mismatches master_weights tensor count ({})",
            meta.param_steps.len(),
            master_weights.tensors.len()
        );
    }
    let optim_state = OptimizerState {
        exp_avg,
        exp_avg_sq,
        param_steps: meta.param_steps.clone(),
    };

    let league_dir = resume_dir.join("league");
    let mut league_snapshots = Vec::with_capacity(meta.league_entries.len());
    for entry_meta in &meta.league_entries {
        let snap_path = league_dir.join(&entry_meta.file_name);
        let snap_w = JanriWeights::load_safetensors(&snap_path).with_context(|| {
            format!(
                "missing league snapshot '{}' at {}",
                entry_meta.id,
                snap_path.display()
            )
        })?;
        league_snapshots.push((entry_meta.clone(), snap_w));
    }

    Ok(Some(LoadedRlCheckpoint {
        meta,
        master_weights,
        ema_weights,
        magnet_weights,
        eval_anchor_weights,
        optim_state,
        league_snapshots,
    }))
}

/// Populate `league` from loaded checkpoint snapshots on default CUDA device `0` (or CPU).
pub fn restore_league_from_checkpoint(
    league: &mut OpponentLeague,
    ckpt: &LoadedRlCheckpoint,
    use_cuda: bool,
    use_bf16: bool,
) -> Result<()> {
    restore_league_from_checkpoint_on_device(league, ckpt, use_cuda, 0, use_bf16)
}

/// Populate `league` from loaded checkpoint snapshots pinned to `cuda_device`, preserving exact
/// `pinned`, `is_examiner`, `games_played`, `win_score_ema`, `elo`, and `learner_elo`.
pub fn restore_league_from_checkpoint_on_device(
    league: &mut OpponentLeague,
    ckpt: &LoadedRlCheckpoint,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
) -> Result<()> {
    league.set_learner_elo(ckpt.meta.learner_elo);
    for (em, w) in &ckpt.league_snapshots {
        let eng = Arc::new(InferenceEngine::from_weights_on_device(
            w.clone(),
            use_cuda,
            cuda_device,
            use_bf16,
        )?);
        if em.is_examiner {
            league.add_examiner_snapshot(em.id.clone(), eng);
        } else if em.pinned {
            league.add_pinned_snapshot(em.id.clone(), eng);
        } else {
            league.add_snapshot(em.id.clone(), eng);
        }
        league.restore_entry_stats(&em.id, em.games_played, em.win_score_ema, em.elo);
    }
    Ok(())
}

/// Generic JSON sidecar for step-based offline training resume checkpoints (`train-v1-sl`, `train-v1-mpo`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepCheckpointMeta<M> {
    pub pipeline: String,
    pub completed_steps: usize,
    pub elapsed_sec_offset: f64,
    pub param_steps: Vec<i64>,
    pub initial_metrics: M,
    pub final_metrics: M,
}

/// Loaded step-based training checkpoint (`master`, `ema`, and full `AdamW` moments).
pub struct LoadedStepCheckpoint<M> {
    pub meta: StepCheckpointMeta<M>,
    pub master_weights: JanriWeights,
    pub ema_weights: JanriWeights,
    pub optim_state: OptimizerState,
}

/// Save an atomic step-based resume checkpoint (`master + ema + AdamW moments + step_resume.json`)
/// under `<save_dir>/resume/`.
#[allow(clippy::too_many_arguments)]
pub fn save_step_checkpoint<M: Serialize>(
    save_dir: &Path,
    pipeline: &str,
    trainer: &TrainEngine,
    ema_override: Option<&JanriWeights>,
    completed_steps: usize,
    elapsed_sec_offset: f64,
    initial_metrics: M,
    final_metrics: M,
) -> Result<()> {
    let resume_dir = save_dir.join("resume");
    fs::create_dir_all(&resume_dir)
        .with_context(|| format!("failed to create {}", resume_dir.display()))?;

    let master_w = trainer.export_weights();
    let owned_ema;
    let ema_w = match ema_override {
        Some(w) => w,
        None => {
            owned_ema = trainer.export_ema_weights();
            &owned_ema
        }
    };
    let optim = trainer.export_optimizer_state();

    save_safetensors_atomic(
        &master_w,
        &resume_dir.join("master.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        ema_w,
        &resume_dir.join("ema.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        &optim.exp_avg,
        &resume_dir.join("optim_exp_avg.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;
    save_safetensors_atomic(
        &optim.exp_avg_sq,
        &resume_dir.join("optim_exp_avg_sq.safetensors"),
        SafetensorsDtype::F32,
        false,
    )?;

    let meta = StepCheckpointMeta {
        pipeline: pipeline.to_string(),
        completed_steps,
        elapsed_sec_offset,
        param_steps: optim.param_steps,
        initial_metrics,
        final_metrics,
    };
    let json_bytes = serde_json::to_vec_pretty(&meta)?;
    let tmp_meta = resume_dir.join(".step_resume.json.tmp");
    let final_meta = resume_dir.join("step_resume.json");
    fs::write(&tmp_meta, json_bytes)?;
    fs::rename(&tmp_meta, &final_meta)?;
    Ok(())
}

/// Attempt to load an existing step-based resume checkpoint from `<save_dir>/resume/step_resume.json`.
pub fn try_load_step_checkpoint<M: serde::de::DeserializeOwned>(
    save_dir: &Path,
) -> Result<Option<LoadedStepCheckpoint<M>>> {
    let resume_dir = save_dir.join("resume");
    let meta_path = resume_dir.join("step_resume.json");
    if !meta_path.is_file() {
        return Ok(None);
    }

    let raw = fs::read_to_string(&meta_path)
        .with_context(|| format!("failed reading {}", meta_path.display()))?;
    let meta: StepCheckpointMeta<M> = serde_json::from_str(&raw)
        .with_context(|| format!("failed parsing {}", meta_path.display()))?;

    let master_weights = JanriWeights::load_safetensors(&resume_dir.join("master.safetensors"))?;
    let ema_weights = JanriWeights::load_safetensors(&resume_dir.join("ema.safetensors"))?;
    let exp_avg = JanriWeights::load_safetensors(&resume_dir.join("optim_exp_avg.safetensors"))?;
    let exp_avg_sq =
        JanriWeights::load_safetensors(&resume_dir.join("optim_exp_avg_sq.safetensors"))?;

    if meta.param_steps.len() != master_weights.tensors.len() {
        bail!(
            "Step checkpoint param_steps len ({}) mismatches master_weights tensor count ({})",
            meta.param_steps.len(),
            master_weights.tensors.len()
        );
    }
    let optim_state = OptimizerState {
        exp_avg,
        exp_avg_sq,
        param_steps: meta.param_steps.clone(),
    };

    Ok(Some(LoadedStepCheckpoint {
        meta,
        master_weights,
        ema_weights,
        optim_state,
    }))
}

/// Extract the best available `t = 0` fixed anchor weights from a loaded RL resume checkpoint
/// when `--eval-anchor`, `--init-weights`, or `--warm-start` are omitted on `--resume`.
pub fn fallback_t0_weights_from_checkpoint(ckpt: &LoadedRlCheckpoint) -> JanriWeights {
    if let Some(ref ew) = ckpt.eval_anchor_weights {
        return ew.clone();
    }
    if let Some((_, w)) = ckpt.league_snapshots.iter().find(|(m, _)| {
        m.id == "rnad_init_0" || m.id == "offline_anchor" || m.is_examiner || m.pinned
    }) {
        return w.clone();
    }
    ckpt.magnet_weights.clone()
}

/// Remove premature `tail_epoch_*.safetensors` files (`epoch < min_keep_epoch` or `epoch > max_keep_epoch`)
/// from `save_dir` and `tail_checkpoints_saved` when `--t-stable` or `--epochs` is adjusted on `--resume`.
pub fn prune_tail_checkpoints_outside_window(
    save_dir: Option<&Path>,
    min_keep_epoch: usize,
    max_keep_epoch: usize,
    tail_checkpoints_saved: &mut Vec<PathBuf>,
) -> usize {
    let parse_tail_epoch = |fname: &str| -> Option<usize> {
        let rest = fname.strip_prefix("tail_epoch_")?;
        let digits = rest.strip_suffix(".safetensors")?;
        digits.parse::<usize>().ok()
    };
    let should_prune = |p: &Path| -> bool {
        p.file_name()
            .and_then(|s| s.to_str())
            .and_then(parse_tail_epoch)
            .is_none_or(|ep| ep < min_keep_epoch || ep > max_keep_epoch)
    };

    let mut removed = 0usize;
    tail_checkpoints_saved.retain(|p| {
        // Never touch or retain paths pointing outside `save_dir` (e.g. forked `--resume-dir A --save-dir B`).
        let in_save_dir = save_dir.is_some_and(|dir| p.parent() == Some(dir));
        if !in_save_dir {
            return false;
        }
        if should_prune(p) {
            if p.is_file() && fs::remove_file(p).is_ok() {
                removed += 1;
            }
            false
        } else {
            p.is_file()
        }
    });
    if let Some(dir) = save_dir
        && let Ok(rd) = fs::read_dir(dir)
    {
        for item in rd.flatten() {
            let path = item.path();
            let fname = item.file_name();
            if let Some(s) = fname.to_str()
                && let Some(ep) = parse_tail_epoch(s)
                && (ep < min_keep_epoch || ep > max_keep_epoch)
                && fs::remove_file(&path).is_ok()
            {
                removed += 1;
            }
        }
    }
    removed
}

/// Remove premature `tail_epoch_*.safetensors` files from `save_dir` and clear `tail_checkpoints_saved`
/// when a user dynamically extends `--epochs` on `--resume` so the resumed epoch is back before the tail cooldown phase.
pub fn prune_premature_tail_checkpoints(
    save_dir: Option<&Path>,
    tail_checkpoints_saved: &mut Vec<PathBuf>,
) -> usize {
    prune_tail_checkpoints_outside_window(save_dir, usize::MAX, 0, tail_checkpoints_saved)
}
