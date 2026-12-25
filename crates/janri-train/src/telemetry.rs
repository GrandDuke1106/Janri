//! Zero-dependency structured training telemetry (`metrics.jsonl`), periodic duplicate
//! strength & tactical style evaluation records, and self-contained offline/live interactive
//! SVG dashboard generator (`dashboard.html` & `janri board`).

use anyhow::{Context, Result};
use janri_arena::DuplicateReport;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum points kept per series when serializing the standalone `dashboard.html` snapshot,
/// keeping offline HTML files compact and atomic disk writes fast even on multi-million-game runs.
const MAX_SNAPSHOT_TRAIN_POINTS: usize = 4_000;

/// Compute Tenhou Phoenix estimated stable Dan (`7.0` = 7-dan neutral baseline at `[0.25; 4]`).
///
/// Official Tenhou Phoenix point balance at Dan rank `D` (`7-dan` has `pt4 = -135`, `+15` penalty per Dan above 7):
/// `90 * p1 + 45 * p2 - (135 + 15 * (D - 7)) * p4 = 0`
/// `=> D = 7.0 + (90 * p1 + 45 * p2 - 135 * p4) / (15 * p4) = (6 * p1 + 3 * p2) / p4 - 2.0`?
/// Let's verify at `p1 = p2 = p3 = p4 = 0.25`:
/// `(6 * 0.25 + 3 * 0.25) / 0.25 - 2.0 = (1.5 + 0.75) / 0.25 - 2.0 = 9.0 - 2.0 = 7.0` (exact 7-dan!).
/// And at 10-dan (`pt4 = -180`, e.g. `p1=0.28, p2=0.26, p4=0.205`): `(1.68+0.78)/0.205 - 2.0 = 10.0` (exact 10-dan!).
#[inline]
pub fn estimate_tenhou_phoenix_stable_dan(rank_rates: [f64; 4]) -> f64 {
    let p1 = rank_rates[0].clamp(0.0, 1.0);
    let p2 = rank_rates[1].clamp(0.0, 1.0);
    let p4 = rank_rates[3].max(0.02);
    ((6.0 * p1 + 3.0 * p2) / p4 - 2.0).clamp(1.0, 15.0)
}

/// Compute Tenhou 3-player Sanma Phoenix estimated stable Dan (`7.0` = 7-dan neutral baseline at `[1/3, 1/3, 1/3, 0.0]`).
///
/// Using the zero-sum 7-dan balance `90 * p1 + 22.5 * p2 - (112.5 + 15 * (D - 7)) * p3 = 0`:
/// `D = 7.0 + (90 * p1 + 22.5 * p2 - 112.5 * p3) / (15 * p3) = (6 * p1 + 1.5 * p2) / p3 - 0.5`.
/// At `p1 = p2 = p3 = 1/3`: `(2.0 + 0.5) / (1/3) - 0.5 = 7.5 - 0.5 = 7.0` (exact 7-dan!).
#[inline]
pub fn estimate_tenhou_sanma_phoenix_stable_dan(rank_rates: [f64; 4]) -> f64 {
    let p1 = rank_rates[0].clamp(0.0, 1.0);
    let p2 = rank_rates[1].clamp(0.0, 1.0);
    let p3 = rank_rates[2].max(0.02);
    ((6.0 * p1 + 1.5 * p2) / p3 - 0.5).clamp(1.0, 15.0)
}

/// Structured time-series telemetry record appended one JSON object per line to `metrics.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TelemetryRecord {
    /// Run initialization metadata written once at the start of training.
    Meta {
        run_name: String,
        pipeline: String,
        total_target: usize,
        started_unix_sec: u64,
    },
    /// Optimization step or epoch health metrics (`SL`, `MPO`, `KL-PPO`, `R-NaD`).
    Train {
        step: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        epoch: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total_target: Option<usize>,
        elapsed_sec: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        eta_sec: Option<f64>,
        lr: f32,
        /// `samples/sec` for offline SL/MPO, or `games/sec` for online RL.
        throughput: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total_games: Option<usize>,
        policy_loss: f32,
        value_loss: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        oracle_value_loss: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        table_value_loss: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hl_gauss_loss: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        aux_or_adv_loss: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kl_div: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_entropy: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        clip_fraction: Option<f32>,
        grad_norm: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        critic_grad_norm: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top1_acc: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        val_policy_loss: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        learner_elo: Option<f64>,
        #[serde(default)]
        in_warmup: bool,
    },
    /// Periodic 4-seat symmetric duplicate evaluation against a fixed anchor checkpoint.
    Eval {
        step: usize,
        epoch: usize,
        elapsed_sec: f64,
        ruleset: String,
        num_wall_sets: usize,
        total_games: usize,
        mean_utility: f64,
        ci95_utility: (f64, f64),
        #[serde(default)]
        aivat_utility: Option<f64>,
        #[serde(default)]
        ci95_aivat_utility: Option<(f64, f64)>,
        tenhou_7dan_pt_ev: f64,
        ci95_tenhou_7dan_pt: (f64, f64),
        #[serde(default)]
        aivat_tenhou_7dan_pt_ev: Option<f64>,
        #[serde(default)]
        ci95_aivat_tenhou_7dan_pt: Option<(f64, f64)>,
        tenhou_phoenix_stable_dan: f64,
        #[serde(default)]
        majsoul_pt_ev: f64,
        #[serde(default)]
        ci95_majsoul_pt: (f64, f64),
        m_league_pt_ev: f64,
        ci95_m_league_pt: (f64, f64),
        mean_rank: f64,
        ci95_rank: (f64, f64),
        rank_rates: [f64; 4],
        tobi_rate: f64,
        win_rate: f64,
        deal_in_rate: f64,
        call_rate: f64,
        riichi_rate: f64,
        exhaustive_draw_tenpai_rate: f64,
        south4_leading_dealer_call_rate: f64,
        avg_win_score: f64,
        avg_deal_in_score: f64,
    },
    /// Discrete training milestone drawn as a vertical marker across dashboard charts.
    Event {
        step: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        epoch: Option<usize>,
        elapsed_sec: f64,
        /// `"warmup_unfreeze"`, `"magnet_accept"`, `"magnet_reject"`, `"tail_cooldown_start"`.
        event_type: String,
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
    },
}

impl TelemetryRecord {
    /// Construct a [`TelemetryRecord::Eval`] directly from a [`DuplicateReport`].
    pub fn from_duplicate_report(
        step: usize,
        epoch: usize,
        elapsed_sec: f64,
        ruleset: impl Into<String>,
        rep: &DuplicateReport,
    ) -> Self {
        let cs = &rep.challenger_stats;
        Self::Eval {
            step,
            epoch,
            elapsed_sec,
            ruleset: ruleset.into(),
            num_wall_sets: rep.num_wall_sets,
            total_games: rep.total_games,
            mean_utility: rep.mean_utility,
            ci95_utility: rep.ci95_utility,
            aivat_utility: Some(rep.aivat_utility),
            ci95_aivat_utility: Some(rep.ci95_aivat_utility),
            tenhou_7dan_pt_ev: rep.tenhou_7dan_pt_ev,
            ci95_tenhou_7dan_pt: rep.ci95_tenhou_7dan_pt,
            aivat_tenhou_7dan_pt_ev: Some(rep.aivat_tenhou_7dan_pt_ev),
            ci95_aivat_tenhou_7dan_pt: Some(rep.ci95_aivat_tenhou_7dan_pt),
            tenhou_phoenix_stable_dan: if rep.num_wall_sets > 0
                && rep.total_games == rep.num_wall_sets * 3
            {
                estimate_tenhou_sanma_phoenix_stable_dan(rep.rank_rates)
            } else {
                estimate_tenhou_phoenix_stable_dan(rep.rank_rates)
            },
            majsoul_pt_ev: rep.majsoul_pt_ev,
            ci95_majsoul_pt: rep.ci95_majsoul_pt,
            m_league_pt_ev: rep.m_league_pt_ev,
            ci95_m_league_pt: rep.ci95_m_league_pt,
            mean_rank: rep.mean_rank,
            ci95_rank: rep.ci95_rank,
            rank_rates: rep.rank_rates,
            tobi_rate: cs.tobi_rate,
            win_rate: cs.win_rate,
            deal_in_rate: cs.deal_in_rate,
            call_rate: cs.call_rate,
            riichi_rate: cs.riichi_rate,
            exhaustive_draw_tenpai_rate: cs.exhaustive_draw_tenpai_rate,
            south4_leading_dealer_call_rate: cs.south4_leading_dealer_call_rate,
            avg_win_score: cs.avg_win_score,
            avg_deal_in_score: cs.avg_deal_in_score,
        }
    }
}

/// Resolve the telemetry output directory for a training job:
/// uses `save_dir` if provided, otherwise `<output_path_without_ext>.telemetry`.
pub fn resolve_telemetry_dir(save_dir: Option<&Path>, output_path: &Path) -> PathBuf {
    if let Some(dir) = save_dir {
        return dir.to_path_buf();
    }
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("janri_run");
    let folder = format!("{stem}.telemetry");
    match output_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(folder),
        _ => PathBuf::from(folder),
    }
}

/// Container for static snapshot embedding into standalone `dashboard.html`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddedRunPayload {
    pub id: String,
    pub name: String,
    pub records: Vec<TelemetryRecord>,
}

/// Streaming `metrics.jsonl` + atomic standalone `dashboard.html` writer.
pub struct TelemetryLogger {
    dir: PathBuf,
    run_name: String,
    jsonl_path: PathBuf,
    html_path: PathBuf,
    writer: BufWriter<File>,
    train_records: Vec<TelemetryRecord>,
    eval_and_event_records: Vec<TelemetryRecord>,
    meta_record: TelemetryRecord,
    writes_since_html_flush: usize,
}

impl TelemetryLogger {
    /// Initialize a new telemetry directory (`metrics.jsonl` + `dashboard.html`) and write the `Meta` record.
    pub fn new(
        dir: impl AsRef<Path>,
        run_name: impl Into<String>,
        pipeline: impl Into<String>,
        total_target: usize,
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create telemetry directory {}", dir.display()))?;

        let run_name = run_name.into();
        let pipeline = pipeline.into();
        let jsonl_path = dir.join("metrics.jsonl");
        let html_path = dir.join("dashboard.html");

        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&jsonl_path)
            .with_context(|| format!("failed to open {}", jsonl_path.display()))?;
        let writer = BufWriter::new(file);

        let started_unix_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let meta_record = TelemetryRecord::Meta {
            run_name: run_name.clone(),
            pipeline,
            total_target,
            started_unix_sec,
        };

        let mut logger = Self {
            dir,
            run_name,
            jsonl_path,
            html_path,
            writer,
            train_records: Vec::with_capacity(512),
            eval_and_event_records: Vec::with_capacity(128),
            meta_record: meta_record.clone(),
            writes_since_html_flush: 0,
        };
        logger.append_jsonl_only(&meta_record)?;
        logger.flush_html()?;
        Ok(logger)
    }

    /// Open a telemetry directory, resuming and preserving prior `metrics.jsonl` records up to
    /// `resume_completed_epochs` when `Some(ep)` is provided and `metrics.jsonl` already exists.
    pub fn open_or_resume(
        dir: impl AsRef<Path>,
        run_name: impl Into<String>,
        pipeline: impl Into<String>,
        total_target: usize,
        resume_completed_epochs: Option<usize>,
    ) -> Result<Self> {
        let dir_ref = dir.as_ref();
        let jsonl_path = dir_ref.join("metrics.jsonl");
        let Some(done_ep) = resume_completed_epochs else {
            return Self::new(dir_ref, run_name, pipeline, total_target);
        };
        if !jsonl_path.is_file() {
            return Self::new(dir_ref, run_name, pipeline, total_target);
        }

        let run_name = run_name.into();
        let pipeline = pipeline.into();
        fs::create_dir_all(dir_ref).with_context(|| {
            format!("failed to create telemetry directory {}", dir_ref.display())
        })?;
        let html_path = dir_ref.join("dashboard.html");

        let existing_file = File::open(&jsonl_path)
            .with_context(|| format!("failed reading {}", jsonl_path.display()))?;
        let reader = BufReader::new(existing_file);
        let mut kept_meta: Option<TelemetryRecord> = None;
        let mut train_records = Vec::new();
        let mut eval_and_event_records = Vec::new();

        for line in reader.lines() {
            let Ok(line) = line else { continue };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(rec) = serde_json::from_str::<TelemetryRecord>(trimmed) else {
                continue;
            };
            match &rec {
                TelemetryRecord::Meta { .. } => {
                    kept_meta = Some(TelemetryRecord::Meta {
                        run_name: run_name.clone(),
                        pipeline: pipeline.clone(),
                        total_target,
                        started_unix_sec: match rec {
                            TelemetryRecord::Meta {
                                started_unix_sec, ..
                            } => started_unix_sec,
                            _ => 0,
                        },
                    });
                }
                TelemetryRecord::Train { step, epoch, .. } => {
                    if epoch.unwrap_or(*step) <= done_ep {
                        train_records.push(rec);
                    }
                }
                TelemetryRecord::Eval { epoch, .. } => {
                    if *epoch <= done_ep {
                        eval_and_event_records.push(rec);
                    }
                }
                TelemetryRecord::Event { epoch, .. } => {
                    if epoch.unwrap_or(0) <= done_ep {
                        eval_and_event_records.push(rec);
                    }
                }
            }
        }

        let started_unix_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let meta_record = kept_meta.unwrap_or(TelemetryRecord::Meta {
            run_name: run_name.clone(),
            pipeline,
            total_target,
            started_unix_sec,
        });

        // Rewrite clean history up to `done_ep` atomically and open for appending.
        let tmp_jsonl = jsonl_path.with_extension("jsonl.tmp");
        {
            let mut tmp_w = BufWriter::new(File::create(&tmp_jsonl)?);
            serde_json::to_writer(&mut tmp_w, &meta_record)?;
            tmp_w.write_all(b"\n")?;
            for r in &train_records {
                serde_json::to_writer(&mut tmp_w, r)?;
                tmp_w.write_all(b"\n")?;
            }
            for r in &eval_and_event_records {
                serde_json::to_writer(&mut tmp_w, r)?;
                tmp_w.write_all(b"\n")?;
            }
            tmp_w.flush()?;
        }
        fs::rename(&tmp_jsonl, &jsonl_path)?;

        let append_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&jsonl_path)?;
        let mut logger = Self {
            dir: dir_ref.to_path_buf(),
            run_name,
            jsonl_path,
            html_path,
            writer: BufWriter::new(append_file),
            train_records,
            eval_and_event_records,
            meta_record,
            writes_since_html_flush: 0,
        };
        logger.flush_html()?;
        Ok(logger)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn jsonl_path(&self) -> &Path {
        &self.jsonl_path
    }

    pub fn html_path(&self) -> &Path {
        &self.html_path
    }

    fn append_jsonl_only(&mut self, record: &TelemetryRecord) -> Result<()> {
        serde_json::to_writer(&mut self.writer, record)?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        Ok(())
    }

    /// Append a [`TelemetryRecord`] to `metrics.jsonl` and refresh `dashboard.html`
    /// (immediately on `Eval` / `Event` records, or throttled every `html_refresh_every` `Train` records).
    pub fn log(&mut self, record: TelemetryRecord, html_refresh_every: usize) -> Result<()> {
        self.append_jsonl_only(&record)?;
        let force_html = !matches!(record, TelemetryRecord::Train { .. });
        match record {
            TelemetryRecord::Train { .. } => {
                self.train_records.push(record);
                self.writes_since_html_flush += 1;
            }
            TelemetryRecord::Eval { .. } | TelemetryRecord::Event { .. } => {
                self.eval_and_event_records.push(record);
            }
            TelemetryRecord::Meta { .. } => {
                self.meta_record = record;
            }
        }
        if force_html || self.writes_since_html_flush >= html_refresh_every.max(1) {
            self.flush_html()?;
        }
        Ok(())
    }

    /// Force an atomic update of the standalone offline `dashboard.html` snapshot.
    pub fn flush_html(&mut self) -> Result<()> {
        self.writes_since_html_flush = 0;
        let mut records = Vec::with_capacity(
            1 + self.train_records.len().min(MAX_SNAPSHOT_TRAIN_POINTS)
                + self.eval_and_event_records.len(),
        );
        records.push(self.meta_record.clone());

        let n_tr = self.train_records.len();
        if n_tr <= MAX_SNAPSHOT_TRAIN_POINTS {
            records.extend(self.train_records.iter().cloned());
        } else {
            // Uniform index stride always preserving index 0 and the latest `n_tr - 1` point.
            for k in 0..MAX_SNAPSHOT_TRAIN_POINTS {
                let idx = k * (n_tr - 1) / (MAX_SNAPSHOT_TRAIN_POINTS - 1);
                records.push(self.train_records[idx].clone());
            }
        }
        records.extend(self.eval_and_event_records.iter().cloned());

        let payload = vec![EmbeddedRunPayload {
            id: self.run_name.clone(),
            name: self.run_name.clone(),
            records,
        }];
        let raw_json = serde_json::to_string(&payload)?;
        let safe_json = raw_json.replace('<', "\\u003c");
        let html = render_dashboard_html(Some(&safe_json));

        let tmp_path = self.html_path.with_extension("html.tmp");
        fs::write(&tmp_path, html.as_bytes())
            .with_context(|| format!("failed writing {}", tmp_path.display()))?;
        fs::rename(&tmp_path, &self.html_path).with_context(|| {
            format!(
                "failed atomic rename {} -> {}",
                tmp_path.display(),
                self.html_path.display()
            )
        })?;
        Ok(())
    }
}

/// Render the self-contained zero-CDN HTML/SVG interactive dashboard.
///
/// - When `embedded_runs_json` is `Some(json)`, operates as a 100% offline standalone `dashboard.html` file.
/// - When `embedded_runs_json` is `None`, operates as the live multi-run `janri board` Web UI polling
///   `/api/runs` and `/api/metrics?run=...&offset=...` incrementally every 2 seconds.
pub fn render_dashboard_html(embedded_runs_json: Option<&str>) -> String {
    let bootstrap_script = match embedded_runs_json {
        Some(json) => {
            format!("window.__JANRI_STATIC_RUNS__ = {json}; window.__JANRI_LIVE_SERVER__ = false;")
        }
        None => {
            "window.__JANRI_STATIC_RUNS__ = null; window.__JANRI_LIVE_SERVER__ = true;".to_string()
        }
    };
    DASHBOARD_HTML_TEMPLATE.replace("/*__JANRI_BOOTSTRAP__*/", &bootstrap_script)
}

const DASHBOARD_HTML_TEMPLATE: &str = include_str!("dashboard_template.html");
