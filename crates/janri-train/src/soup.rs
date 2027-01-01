//! `EMA(0.9999)` Multi-Ruleset 4-Seat Symmetric Duplicate Greedy Model Soup (`run_greedy_model_soup`).

use crate::shard::save_safetensors_atomic;
use anyhow::{Context, Result, bail};
use janri_arena::{
    BatchClient, DuplicateConfig, WorkerCoordinator, WorkerCoordinatorConfig,
    evaluate_duplicate_4seat_distributed_sharded,
};
use janri_core::RulesetConfig;
use janri_nn::{InferenceEngine, InferenceGatingConfig, JanriWeights, SafetensorsDtype};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const fn default_f32_dtype() -> SafetensorsDtype {
    SafetensorsDtype::F32
}

const fn default_max_soup_candidates() -> usize {
    16
}

/// Wildcard glob matcher supporting `*` (0 or more chars) and `?` (any single char) on UTF-8 filenames.
pub fn matches_glob_pattern(name: &str, pattern: &str) -> bool {
    let n_bytes: Vec<char> = name.chars().collect();
    let p_bytes: Vec<char> = pattern.chars().collect();
    let (mut ni, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ni = 0usize;

    while ni < n_bytes.len() {
        if pi < p_bytes.len() && (p_bytes[pi] == '?' || p_bytes[pi] == n_bytes[ni]) {
            ni += 1;
            pi += 1;
        } else if pi < p_bytes.len() && p_bytes[pi] == '*' {
            star_pi = Some(pi);
            star_ni = ni;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ni += 1;
            ni = star_ni;
        } else {
            return false;
        }
    }

    while pi < p_bytes.len() && p_bytes[pi] == '*' {
        pi += 1;
    }
    pi == p_bytes.len()
}

/// Configuration for 4-seat symmetric duplicate Greedy Model Soup (`run_greedy_model_soup`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoupConfig {
    pub candidates_dir: PathBuf,
    /// Filename glob pattern inside `candidates_dir` (e.g. `"tail_*.safetensors"` or `"*.safetensors"`).
    pub pattern: String,
    /// Maximum number of discovered candidate checkpoints evaluated (`16` default; `0` = all discovered).
    /// When more files match `pattern`, candidates are evenly subsampled across epochs (always keeping the latest).
    #[serde(default = "default_max_soup_candidates")]
    pub max_candidates: usize,
    /// Minimum utility gain `trial_utility - current_soup_utility > min_improvement` required to accept a candidate (`0.0` default).
    #[serde(default)]
    pub min_improvement: f64,
    /// Optional explicit anchor `.safetensors` opponent; defaults to the first selected candidate checkpoint.
    pub anchor_path: Option<PathBuf>,
    pub eval_rulesets: Vec<RulesetConfig>,
    pub num_wall_sets_per_ruleset: usize,
    pub base_seed: u64,
    pub gating: InferenceGatingConfig,
    pub use_cuda: bool,
    #[serde(default)]
    pub cuda_device: usize,
    #[serde(default)]
    pub cuda_devices: Vec<usize>,
    pub use_bf16: bool,
    #[serde(default)]
    pub worker_listen: Option<String>,
    #[serde(default)]
    pub worker_token: Option<String>,
    #[serde(default = "default_f32_dtype")]
    pub dtype: SafetensorsDtype,
    pub strip_oracle_critic: bool,
    pub output_path: PathBuf,
}

impl SoupConfig {
    /// Default multi-ruleset 3-seat symmetric duplicate Greedy Model Soup configuration for 3-player Sanma.
    pub fn sanma_default() -> Self {
        Self {
            eval_rulesets: vec![
                RulesetConfig::tenhou_sanma_hanchan(),
                RulesetConfig::sanma_openskill(),
                RulesetConfig::mahjong_soul_sanma_hanchan(),
                RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(false),
            ],
            output_path: PathBuf::from("janri_v2_sanma_soup.safetensors"),
            ..Self::default()
        }
    }
}

impl Default for SoupConfig {
    fn default() -> Self {
        Self {
            candidates_dir: PathBuf::from("checkpoints/tail"),
            pattern: "tail_*.safetensors".to_string(),
            max_candidates: 16,
            min_improvement: 0.0,
            anchor_path: None,
            eval_rulesets: vec![
                RulesetConfig::tenhou_hanchan(),
                RulesetConfig::riichi_dev_openskill(),
                RulesetConfig::mahjong_soul_hanchan(),
                RulesetConfig::m_league(),
            ],
            num_wall_sets_per_ruleset: 16,
            base_seed: 7777,
            gating: InferenceGatingConfig::default(),
            use_cuda: false,
            cuda_device: 0,
            cuda_devices: Vec::new(),
            use_bf16: false,
            worker_listen: None,
            worker_token: None,
            dtype: SafetensorsDtype::F32,
            strip_oracle_critic: true,
            output_path: PathBuf::from("janri_v2_soup.safetensors"),
        }
    }
}

/// Per-checkpoint multi-ruleset duplicate evaluation record inside [`SoupReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoupCandidateResult {
    pub path: PathBuf,
    pub mean_utility: f64,
    pub per_ruleset_utilities: Vec<f64>,
    pub selected_in_soup: bool,
}

/// Summary report emitted by [`run_greedy_model_soup`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoupReport {
    pub candidates: Vec<SoupCandidateResult>,
    pub selected_paths: Vec<PathBuf>,
    pub best_single_utility: f64,
    pub final_soup_utility: f64,
    pub stripped_oracle_critic: bool,
    pub output_path: PathBuf,
}

fn extract_last_u64_in_stem(path: &Path) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    let mut last_num: Option<u64> = None;
    let mut cur: Option<u64> = None;
    for ch in stem.chars() {
        if let Some(d) = ch.to_digit(10) {
            cur = Some(
                cur.unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add(u64::from(d)),
            );
        } else if let Some(val) = cur.take() {
            last_num = Some(val);
        }
    }
    if let Some(val) = cur {
        last_num = Some(val);
    }
    last_num
}

/// Evenly subsample `max_candidates` items from a sorted candidate slice (always preserving the final checkpoint).
pub fn subsample_soup_candidates(paths: Vec<PathBuf>, max_candidates: usize) -> Vec<PathBuf> {
    if max_candidates == 0 || paths.len() <= max_candidates {
        return paths;
    }
    if max_candidates == 1 {
        return vec![paths.last().cloned().expect("non-empty paths")];
    }
    let n = paths.len();
    let mut selected = Vec::with_capacity(max_candidates);
    let mut last_idx: Option<usize> = None;
    for k in 0..max_candidates {
        let idx = (k * (n - 1)) / (max_candidates - 1);
        if last_idx != Some(idx) {
            selected.push(paths[idx].clone());
            last_idx = Some(idx);
        }
    }
    selected
}

/// Discover candidate `.safetensors` files in `dir` matching `pattern`, sorted in natural numeric epoch order.
pub fn discover_soup_candidates(dir: &Path, pattern: &str) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir)
        .with_context(|| format!("failed to list candidates_dir {}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| matches_glob_pattern(name, pattern))
        })
        .collect();
    paths.sort_by(
        |a, b| match (extract_last_u64_in_stem(a), extract_last_u64_in_stem(b)) {
            (Some(na), Some(nb)) => na.cmp(&nb).then_with(|| a.cmp(b)),
            _ => a.cmp(b),
        },
    );
    // If wildcard pattern matched rolling `latest_ema.safetensors` alongside numbered snapshots, exclude `latest_ema.safetensors`.
    if paths.len() > 1 && pattern != "latest_ema.safetensors" {
        let filtered: Vec<PathBuf> = paths
            .iter()
            .filter(|p| p.file_name().and_then(|s| s.to_str()) != Some("latest_ema.safetensors"))
            .cloned()
            .collect();
        if !filtered.is_empty() {
            return Ok(filtered);
        }
    }
    Ok(paths)
}

fn resolve_soup_gpu_ids(cfg: &SoupConfig) -> Vec<usize> {
    if !cfg.cuda_devices.is_empty() {
        let mut v = Vec::new();
        for &d in &cfg.cuda_devices {
            if !v.contains(&d) {
                v.push(d);
            }
        }
        if !v.is_empty() {
            return v;
        }
    }
    vec![if cfg.use_cuda { cfg.cuda_device } else { 0 }]
}

fn evaluate_weights_multi_ruleset(
    weights: &JanriWeights,
    anchor_clients: &[BatchClient],
    gpu_ids: &[usize],
    cfg: &SoupConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(f64, Vec<f64>)> {
    let mut cand_clients: Vec<BatchClient> = Vec::with_capacity(gpu_ids.len());
    for &dev_id in gpu_ids {
        let eng = Arc::new(InferenceEngine::from_weights_on_device(
            weights.clone(),
            cfg.use_cuda,
            dev_id,
            cfg.use_bf16,
        )?);
        cand_clients.push(BatchClient::direct(eng));
    }
    let shard_refs: Vec<(&BatchClient, &BatchClient)> =
        cand_clients.iter().zip(anchor_clients.iter()).collect();

    let default_4p = [RulesetConfig::tenhou_hanchan()];
    let default_3p = [RulesetConfig::tenhou_sanma_hanchan()];
    let active_rulesets: &[RulesetConfig] = if cfg.eval_rulesets.is_empty() {
        if weights.config.is_sanma() {
            &default_3p
        } else {
            &default_4p
        }
    } else {
        &cfg.eval_rulesets
    };

    let mut per_rs = Vec::with_capacity(active_rulesets.len());
    for (r_idx, &ruleset) in active_rulesets.iter().enumerate() {
        if ruleset.num_players != weights.config.num_players {
            bail!(
                "soup ruleset num_players ({}) mismatches checkpoint num_players ({})",
                ruleset.num_players,
                weights.config.num_players
            );
        }
        let dup_cfg = DuplicateConfig {
            num_wall_sets: cfg.num_wall_sets_per_ruleset.max(1),
            ruleset,
            base_seed: cfg
                .base_seed
                .wrapping_add((r_idx as u64).wrapping_mul(10_007)),
            gating: cfg.gating,
            anchor_gating: cfg.gating,
            ..DuplicateConfig::default()
        };
        let rep = evaluate_duplicate_4seat_distributed_sharded(&shard_refs, &dup_cfg, coordinator);
        per_rs.push(rep.mean_utility);
    }
    for ac in anchor_clients {
        ac.engine().v2_pool_clear();
    }

    let mean_u = per_rs.iter().sum::<f64>() / (per_rs.len() as f64);
    Ok((mean_u, per_rs))
}

/// Evaluate candidate `.safetensors` checkpoints on 4-seat symmetric duplicate walls across `cfg.eval_rulesets`
/// with constant `O(1)` host RAM (streaming 1 candidate from disk at a time), sort descending by mean multi-ruleset
/// utility, greedily accumulate checkpoints in exact `FP64` whenever utility improves by `> cfg.min_improvement`,
/// and export the final soup checkpoint (optionally stripping `ftt.q_oracle.*`).
pub fn run_greedy_model_soup(cfg: &SoupConfig) -> Result<SoupReport> {
    let all_discovered = discover_soup_candidates(&cfg.candidates_dir, &cfg.pattern)?;
    if all_discovered.is_empty() {
        bail!(
            "no candidate checkpoints matching '{}' in {}",
            cfg.pattern,
            cfg.candidates_dir.display()
        );
    }
    let total_discovered = all_discovered.len();
    let cand_paths = subsample_soup_candidates(all_discovered, cfg.max_candidates);
    if cand_paths.len() < total_discovered {
        eprintln!(
            "[soup] evenly subsampled {}/{} candidate checkpoints (--max-candidates {})",
            cand_paths.len(),
            total_discovered,
            cfg.max_candidates
        );
    }

    let coordinator = match &cfg.worker_listen {
        Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: addr.clone(),
            auth_token: cfg.worker_token.clone(),
            wire_bf16: cfg.use_bf16,
            ..WorkerCoordinatorConfig::default()
        })?),
        None => None,
    };

    let cand0_is_sanma = JanriWeights::load_safetensors(&cand_paths[0])?
        .config
        .is_sanma();
    let anchor_weights = match &cfg.anchor_path {
        Some(ap) => {
            let mut aw = JanriWeights::load_safetensors(ap)?;
            if cand0_is_sanma && !aw.config.is_sanma() {
                if aw.config.generation != janri_nn::ModelGeneration::V2 {
                    bail!(
                        "3-player Sanma soup requires a Janri v2 --anchor (or omit --anchor to use the first candidate); got {:?} at {}",
                        aw.config.generation,
                        ap.display()
                    );
                }
                aw.adapt_4p_to_3p_sanma()?;
            }
            aw
        }
        None => JanriWeights::load_safetensors(&cand_paths[0])?,
    };
    let anchor_num_players = anchor_weights.config.num_players;
    for rs in &cfg.eval_rulesets {
        if rs.num_players != anchor_num_players {
            bail!(
                "soup evaluation ruleset num_players ({}) mismatches checkpoint num_players ({})",
                rs.num_players,
                anchor_num_players
            );
        }
    }
    let gpu_ids = resolve_soup_gpu_ids(cfg);
    let mut anchor_clients: Vec<BatchClient> = Vec::with_capacity(gpu_ids.len());
    for &dev_id in &gpu_ids {
        let anchor_eng = Arc::new(InferenceEngine::from_weights_on_device(
            anchor_weights.clone(),
            cfg.use_cuda,
            dev_id,
            cfg.use_bf16,
        )?);
        anchor_clients.push(BatchClient::direct(anchor_eng));
    }
    drop(anchor_weights);

    let t_start = Instant::now();
    let mut indiv_scores: Vec<(f64, Vec<f64>)> = Vec::with_capacity(cand_paths.len());
    for (idx, p) in cand_paths.iter().enumerate() {
        let score = if cfg.anchor_path.is_none() && idx == 0 {
            // Exact N-seat duplicate self-symmetry property: anchor vs itself has 0.0 utility on every ruleset.
            let n_rs = cfg.eval_rulesets.len().max(1);
            (0.0, vec![0.0; n_rs])
        } else {
            let w = JanriWeights::load_safetensors(p)?;
            if w.config.num_players != anchor_num_players {
                bail!(
                    "soup candidate {} num_players ({}) mismatches anchor num_players ({})",
                    p.display(),
                    w.config.num_players,
                    anchor_num_players
                );
            }
            evaluate_weights_multi_ruleset(
                &w,
                &anchor_clients,
                &gpu_ids,
                cfg,
                coordinator.as_ref(),
            )?
        };
        eprintln!(
            "[soup] candidate {}/{} ({}) | mean_utility {:+.5} | {:.1}s",
            idx + 1,
            cand_paths.len(),
            p.file_name().and_then(|s| s.to_str()).unwrap_or("ckpt"),
            score.0,
            t_start.elapsed().as_secs_f64()
        );
        indiv_scores.push(score);
    }

    let mut ranked_indices: Vec<usize> = (0..cand_paths.len()).collect();
    ranked_indices.sort_by(|&a, &b| {
        indiv_scores[b]
            .0
            .total_cmp(&indiv_scores[a].0)
            .then_with(|| a.cmp(&b))
    });

    let best_idx = ranked_indices[0];
    let best_single_utility = indiv_scores[best_idx].0;
    let mut selected_indices = vec![best_idx];
    let mut soup_weights = JanriWeights::load_safetensors(&cand_paths[best_idx])?;
    let mut running_sum_f64: Vec<Vec<f64>> = soup_weights
        .tensors
        .iter()
        .map(|pt| pt.data.iter().map(|&x| f64::from(x)).collect())
        .collect();
    let mut soup_utility = best_single_utility;

    for &cand_idx in &ranked_indices[1..] {
        let cand_w = JanriWeights::load_safetensors(&cand_paths[cand_idx])?;
        if cand_w.tensors.len() != soup_weights.tensors.len() {
            bail!(
                "candidate {} tensor count ({}) mismatches soup base {} ({})",
                cand_paths[cand_idx].display(),
                cand_w.tensors.len(),
                cand_paths[best_idx].display(),
                soup_weights.tensors.len()
            );
        }
        let next_count = (selected_indices.len() + 1) as f64;
        let inv_next = 1.0 / next_count;
        let mut trial_soup = soup_weights.clone();
        for ((dst_pt, acc_vec), cand_pt) in trial_soup
            .tensors
            .iter_mut()
            .zip(running_sum_f64.iter())
            .zip(cand_w.tensors.iter())
        {
            if dst_pt.name != cand_pt.name || dst_pt.shape != cand_pt.shape {
                bail!(
                    "candidate {} tensor '{}' ({:?}) mismatches soup tensor '{}' ({:?})",
                    cand_paths[cand_idx].display(),
                    cand_pt.name,
                    cand_pt.shape,
                    dst_pt.name,
                    dst_pt.shape
                );
            }
            for ((dst_v, &acc_v), &c_v) in dst_pt
                .data
                .iter_mut()
                .zip(acc_vec.iter())
                .zip(cand_pt.data.iter())
            {
                *dst_v = ((acc_v + f64::from(c_v)) * inv_next) as f32;
            }
        }

        let (trial_utility, _) = evaluate_weights_multi_ruleset(
            &trial_soup,
            &anchor_clients,
            &gpu_ids,
            cfg,
            coordinator.as_ref(),
        )?;
        let accepted = trial_utility > soup_utility + cfg.min_improvement;
        if accepted {
            for (acc_vec, cand_pt) in running_sum_f64.iter_mut().zip(cand_w.tensors.iter()) {
                for (acc_v, &c_v) in acc_vec.iter_mut().zip(cand_pt.data.iter()) {
                    *acc_v += f64::from(c_v);
                }
            }
            selected_indices.push(cand_idx);
            soup_weights = trial_soup;
            soup_utility = trial_utility;
        }
        eprintln!(
            "[soup] trial +{} | utility {:+.5} ({}, soup_size={}) | {:.1}s",
            cand_paths[cand_idx]
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ckpt"),
            trial_utility,
            if accepted { "ACCEPT" } else { "SKIP" },
            selected_indices.len(),
            t_start.elapsed().as_secs_f64()
        );
    }

    let stripped_oracle = cfg.strip_oracle_critic && soup_weights.config.has_oracle_critic;
    save_safetensors_atomic(
        &soup_weights,
        &cfg.output_path,
        cfg.dtype,
        cfg.strip_oracle_critic,
    )?;

    let mut candidates = Vec::with_capacity(cand_paths.len());
    for &idx in &ranked_indices {
        candidates.push(SoupCandidateResult {
            path: cand_paths[idx].clone(),
            mean_utility: indiv_scores[idx].0,
            per_ruleset_utilities: indiv_scores[idx].1.clone(),
            selected_in_soup: selected_indices.contains(&idx),
        });
    }
    let selected_paths = selected_indices
        .iter()
        .map(|&i| cand_paths[i].clone())
        .collect();

    Ok(SoupReport {
        candidates,
        selected_paths,
        best_single_utility,
        final_soup_utility: soup_utility,
        stripped_oracle_critic: stripped_oracle,
        output_path: cfg.output_path.clone(),
    })
}
