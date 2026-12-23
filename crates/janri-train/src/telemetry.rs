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

const DASHBOARD_HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="zh-CN" data-ui-rev="3.0" data-theme-pref="auto" data-resolved-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=5" />
<title>Janri Board — Native Training &amp; Duplicate Strength Telemetry</title>
<style>
  :root,
  html[data-resolved-theme="light"] {
    --bg: #f3f5f9;
    --surface: #ffffff;
    --surface-alt: #f8fafc;
    --surface-hover: #f1f5f9;
    --plot-bg: #f8fafc;
    --plot-grid: #dce3ee;
    --plot-axis: #475569;
    --plot-ref: #64748b;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --text-sec: #1e293b;
    --muted: #475569;
    --accent: #1d4ed8;
    --accent-soft: rgba(29, 78, 216, 0.12);
    --accent-border: rgba(29, 78, 216, 0.38);
    --green: #047857;
    --green-soft: rgba(4, 120, 87, 0.14);
    --amber: #b45309;
    --amber-soft: rgba(180, 83, 9, 0.13);
    --red: #dc2626;
    --red-soft: rgba(220, 38, 38, 0.12);
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.03);
    --tooltip-bg: rgba(255, 255, 255, 0.96);
    --tooltip-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    color-scheme: light;
  }

  html[data-resolved-theme="dark"] {
    --bg: #0b0f17;
    --surface: #121824;
    --surface-alt: #172030;
    --surface-hover: #1e293b;
    --plot-bg: #0e1420;
    --plot-grid: #1e293b;
    --plot-axis: #94a3b8;
    --plot-ref: #64748b;
    --border: #222d3f;
    --border-strong: #334155;
    --text: #f1f5f9;
    --text-sec: #cbd5e1;
    --muted: #8b9bb4;
    --accent: #60a5fa;
    --accent-soft: rgba(96, 165, 250, 0.16);
    --accent-border: rgba(96, 165, 250, 0.40);
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.15);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.15);
    --red: #f87171;
    --red-soft: rgba(248, 113, 113, 0.15);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25);
    --shadow-card: 0 2px 8px rgba(0, 0, 0, 0.28);
    --tooltip-bg: rgba(15, 21, 33, 0.96);
    --tooltip-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    color-scheme: dark;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }

  /* Responsive App Shell */
  .mobile-topbar {
    display: none;
    position: sticky;
    top: 0;
    z-index: 60;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 9px 12px;
    align-items: center;
    justify-content: space-between;
    flex-wrap: nowrap;
    gap: 8px;
    box-shadow: var(--shadow-sm);
  }
  .brand-row {
    display: flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
    flex: 1 1 auto;
    overflow: hidden;
  }
  .brand-dot {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: linear-gradient(135deg, var(--accent), var(--green));
    flex-shrink: 0;
  }
  .brand-title {
    font-size: 15.5px;
    font-weight: 700;
    letter-spacing: -0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
  }
  .badge {
    font-size: 10.5px;
    padding: 2px 7px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid var(--accent-border);
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .badge.live {
    background: var(--green-soft);
    color: var(--green);
    border-color: rgba(52, 211, 153, 0.35);
  }

  .topbar-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
  }

  /* Segmented Theme Switcher */
  .theme-seg {
    display: inline-flex;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
    gap: 2px;
  }
  .theme-btn {
    appearance: none;
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
    line-height: 1.2;
    transition: background 0.15s, color 0.15s;
    width: auto;
  }
  .theme-btn:hover { color: var(--text); }
  .theme-btn.active {
    background: var(--surface);
    color: var(--accent);
    box-shadow: var(--shadow-sm);
  }

  .drawer-toggle-btn {
    appearance: none;
    background: var(--surface-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    width: auto;
    white-space: nowrap;
    transition: all 0.15s;
  }
  .drawer-toggle-btn svg {
    width: 13px;
    height: 13px;
    flex-shrink: 0;
  }
  .drawer-toggle-btn.open {
    border-color: var(--accent);
    color: var(--accent);
    background: var(--accent-soft);
  }

  .drawer-backdrop {
    display: none;
  }

  .app-shell {
    display: grid;
    grid-template-columns: 280px minmax(0, 1fr);
    min-height: 100vh;
    align-items: start;
  }

  aside.sidebar {
    position: sticky;
    top: 0;
    height: 100vh;
    overflow-y: auto;
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding: 18px 16px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .sidebar-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .ctrl-card {
    display: flex;
    flex-direction: column;
    gap: 12px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }

  .ctrl-group {
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
  }
  .ctrl-group label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 600;
    color: var(--text-sec);
  }
  select {
    width: 100%;
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 9px;
    font-size: 12px;
    outline: none;
    transition: border-color 0.15s;
  }
  select:focus { border-color: var(--accent); }

  .smooth-row {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .smooth-row input[type="range"] {
    flex: 1 1 auto;
    min-width: 0;
    height: 28px;
    margin: 0;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .smooth-row input[type="number"] {
    width: 66px;
    flex: 0 0 66px;
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 12px;
    font-weight: 600;
    text-align: center;
    font-variant-numeric: tabular-nums;
    outline: none;
    transition: border-color 0.15s;
  }
  .smooth-row input[type="number"]:focus {
    border-color: var(--accent);
  }

  .run-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: 240px;
    overflow-y: auto;
  }
  .run-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 7px 9px;
    border-radius: 7px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 12px;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .run-item:hover { border-color: var(--accent); }
  .swatch {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    flex-shrink: 0;
  }
  .run-meta {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
    color: var(--text);
    font-weight: 500;
  }

  .legend-box {
    font-size: 11.5px;
    color: var(--muted);
    line-height: 1.65;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
  }
  .legend-title {
    font-weight: 700;
    color: var(--text-sec);
    margin-bottom: 4px;
  }
  .legend-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 4px;
    color: var(--text-sec);
    font-weight: 500;
  }
  .legend-swatch {
    width: 16px;
    height: 14px;
    flex-shrink: 0;
    display: inline-block;
    vertical-align: middle;
  }

  /* Main Workspace */
  main.workspace {
    min-width: 0;
    padding: 20px 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  /* Progress Banner + KPI Grid */
  .progress-banner {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .progress-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px 12px;
    font-size: 12.5px;
  }
  .progress-run {
    font-weight: 700;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }
  .progress-stats {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    font-size: 12px;
  }
  .progress-track {
    width: 100%;
    height: 7px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--green));
    border-radius: 999px;
    transition: width 0.3s ease;
  }

  .status-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
    box-shadow: var(--shadow-card);
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 4px;
  }
  .stat-label {
    font-size: 11.5px;
    color: var(--muted);
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .stat-val {
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    line-height: 1.3;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .stat-sub {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Scrollable Segmented Tabs */
  .tabs-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    padding: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-sm);
  }
  .tabs-bar::-webkit-scrollbar { display: none; }
  .tab-btn {
    appearance: none;
    flex: 0 0 auto;
    width: auto;
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 7px 13px;
    border-radius: 7px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s;
  }
  .tab-btn:hover {
    color: var(--text);
    background: var(--surface-alt);
  }
  .tab-btn.active {
    background: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
  }

  /* Prominent Top Ruleset Quick-Switch Pill Bar */
  .ruleset-pills-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    padding: 5px 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-sm);
  }
  .ruleset-pills-bar::-webkit-scrollbar { display: none; }
  .rs-bar-label {
    font-size: 11.5px;
    font-weight: 700;
    color: var(--muted);
    white-space: nowrap;
    padding: 0 4px;
    flex-shrink: 0;
  }
  .rs-pill-btn {
    appearance: none;
    font-family: inherit;
    flex: 0 0 auto;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    color: var(--text-sec);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.15s;
  }
  .rs-pill-btn:hover {
    color: var(--text);
    border-color: var(--border-strong);
  }
  .rs-pill-btn.active {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }
  .rs-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    flex-shrink: 0;
  }

  /* Compact Metric Pair Switcher inside Dual-Metric Cards */
  .card-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
    flex-wrap: wrap;
    justify-content: flex-end;
  }
  .metric-seg {
    display: inline-flex;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 2px;
    gap: 2px;
  }
  .metric-seg-btn {
    appearance: none;
    font-family: inherit;
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 5px;
    cursor: pointer;
    white-space: nowrap;
    transition: all 0.12s;
  }
  .metric-seg-btn:hover { color: var(--text); }
  .metric-seg-btn.active {
    background: var(--surface);
    color: var(--accent);
    box-shadow: var(--shadow-sm);
  }

  /* SVG Hover Spotlight Transitions */
  svg.plot .svg-series-group {
    transition: opacity 0.14s ease;
  }
  svg.plot.has-spotlight .svg-series-group {
    opacity: 0.14;
  }
  svg.plot.has-spotlight .svg-series-group.is-spotlight {
    opacity: 1;
  }
  svg.plot.has-spotlight .svg-series-group.is-spotlight polyline.main-curve {
    stroke-width: 3.1;
  }

  /* Inline Milestone & CI Legend Bar (shown on mobile/tablet right above plots; hidden on desktop where sticky left sidebar shows legend-box) */
  .inline-legend-bar {
    display: none;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 8px;
    padding: 9px 11px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 11.5px;
    color: var(--text-sec);
    line-height: 1.4;
    box-shadow: var(--shadow-sm);
  }
  .inline-legend-label {
    font-weight: 700;
    color: var(--text);
    margin-right: 2px;
  }
  .inline-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    font-weight: 600;
    color: var(--text-sec);
    white-space: nowrap;
  }

  /* Sections & Chart Grid — Zero Negative Margins, Guaranteed Positive Gaps */
  #charts-root {
    display: flex;
    flex-direction: column;
    gap: 24px;
    min-width: 0;
  }
  .chart-section {
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  .section-hdr {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 2px 2px;
    margin: 0;
    min-width: 0;
  }
  .section-pill {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid var(--accent-border);
    flex-shrink: 0;
    font-variant-numeric: tabular-nums;
  }
  .section-title-text {
    font-size: 15px;
    font-weight: 700;
    line-height: 1.4;
    color: var(--text);
    margin: 0;
    min-width: 0;
  }
  .section-line {
    flex: 1;
    height: 1px;
    background: var(--border);
    min-width: 16px;
  }

  .chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
    gap: 14px;
    min-width: 0;
  }
  .chart-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
    transition: border-color 0.15s;
  }
  .chart-card:hover {
    border-color: var(--border-strong);
  }
  .chart-hdr {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    min-width: 0;
  }
  .chart-title-wrap {
    min-width: 0;
    flex: 1;
  }
  .chart-title {
    font-size: 13.5px;
    font-weight: 700;
    line-height: 1.35;
    color: var(--text);
  }
  .chart-sub {
    font-size: 11.5px;
    line-height: 1.4;
    color: var(--muted);
    margin-top: 2px;
  }
  .svg-btn {
    appearance: none;
    flex-shrink: 0;
    width: auto;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    transition: all 0.15s;
  }
  .svg-btn:hover {
    color: var(--accent);
    border-color: var(--accent);
  }

  /* Inline Interactive Series Legend Chips (click to hide/show individual curves) */
  .series-chips {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }
  .series-chip {
    appearance: none;
    font-family: inherit;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    font-size: 11px;
    color: var(--text-sec);
    font-variant-numeric: tabular-nums;
    max-width: 100%;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.15s, opacity 0.15s, background 0.15s;
  }
  .series-chip:hover {
    border-color: var(--accent);
    background: var(--surface-hover);
  }
  .series-chip.is-solo {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .series-chip.is-hidden {
    opacity: 0.44;
    border-style: dashed;
  }
  .series-chip.is-hidden .chip-name,
  .series-chip.is-hidden .chip-val {
    text-decoration: line-through;
  }
  .chip-multi-toggle {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    color: var(--text-sec);
    font-size: 10.5px;
    font-weight: 700;
    line-height: 1;
    margin-left: 1px;
    flex-shrink: 0;
  }
  .chip-multi-toggle:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .series-reset-btn {
    appearance: none;
    font-family: inherit;
    display: inline-flex;
    align-items: center;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .check-row {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    color: var(--text-sec);
    cursor: pointer;
    user-select: none;
  }
  .check-row input[type="checkbox"] {
    accent-color: var(--accent);
    width: 14px;
    height: 14px;
    margin: 0;
    cursor: pointer;
  }
  .chip-dot {
    width: 12px;
    height: 4px;
    border-radius: 999px;
    flex-shrink: 0;
  }
  .chip-name {
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .chip-val {
    font-weight: 700;
    color: var(--text);
    white-space: nowrap;
  }
  .chip-ci {
    font-size: 10.5px;
    color: var(--muted);
    white-space: nowrap;
  }

  svg.plot {
    width: 100%;
    height: auto;
    aspect-ratio: 560 / 235;
    max-height: 250px;
    display: block;
    user-select: none;
    touch-action: pan-y;
    cursor: crosshair;
    border-radius: 8px;
    border: 1px solid var(--border);
  }

  .tooltip {
    position: fixed;
    pointer-events: none;
    background: var(--tooltip-bg);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    padding: 9px 11px;
    font-size: 11.5px;
    line-height: 1.55;
    z-index: 9999;
    display: none;
    max-width: min(340px, calc(100vw - 20px));
    box-shadow: var(--tooltip-shadow);
    font-variant-numeric: tabular-nums;
    backdrop-filter: blur(8px);
    word-break: break-word;
  }

  .empty-banner {
    background: var(--surface);
    border: 1px dashed var(--border-strong);
    border-radius: 12px;
    padding: 28px 20px;
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
    text-align: center;
  }

  /* Tablet & Mobile Responsive Breakpoints */
  @media (max-width: 1280px) {
    .status-strip {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
  }

  @media (max-width: 1023px) {
    .mobile-topbar {
      display: flex;
      z-index: 100;
    }
    .app-shell {
      grid-template-columns: minmax(0, 1fr);
    }
    .drawer-backdrop.open {
      display: block;
      position: fixed;
      inset: 0;
      z-index: 90;
      background: rgba(15, 23, 42, 0.36);
      backdrop-filter: blur(1.5px);
    }
    aside.sidebar {
      display: none;
      position: fixed;
      top: var(--mobile-topbar-h, 49px);
      left: 0;
      right: 0;
      height: auto;
      max-height: calc(100vh - var(--mobile-topbar-h, 49px) - 12px);
      overflow-y: auto;
      z-index: 95;
      border-right: none;
      border-bottom: 1px solid var(--border-strong);
      border-radius: 0 0 14px 14px;
      box-shadow: var(--tooltip-shadow);
      padding: 14px;
      gap: 12px;
    }
    aside.sidebar.open {
      display: flex;
    }
    .sidebar-header,
    .sidebar-theme-group,
    .sidebar-legend {
      display: none;
    }
    .inline-legend-bar {
      display: flex;
    }
    main.workspace {
      padding: 14px 14px 28px;
      gap: 14px;
    }
  }

  @media (max-width: 639px) {
    .mobile-topbar {
      padding: 8px 10px;
      gap: 6px;
    }
    .topbar-actions {
      gap: 6px;
    }
    .brand-title {
      font-size: 14.5px;
    }
    .drawer-toggle-btn {
      padding: 5px 8px;
      font-size: 11.5px;
    }
    main.workspace {
      padding: 10px 10px 24px;
      gap: 12px;
    }
    .progress-banner {
      padding: 10px 12px;
    }
    .status-strip {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    .stat-card {
      padding: 9px 10px;
    }
    .stat-val {
      font-size: 13.5px;
    }
    .section-title-text {
      font-size: 14px;
    }
    .chart-card {
      padding: 11px;
      border-radius: 10px;
    }
    .chart-title {
      font-size: 13px;
    }
    .svg-btn {
      padding: 3px 7px;
      font-size: 10.5px;
    }
  }

  @media (max-width: 460px) {
    #mode-badge-mobile:not(.live) {
      display: none;
    }
  }
</style>
</head>
<body>

<header class="mobile-topbar" id="mobile-topbar">
  <div class="brand-row">
    <span class="brand-dot"></span>
    <span class="brand-title">Janri Board</span>
    <span class="badge" id="mode-badge-mobile">Offline</span>
  </div>
  <div class="topbar-actions">
    <button type="button" class="drawer-toggle-btn" id="mobile-theme-cycle" title="点击切换浅色 / 深色 / 自动主题">
      <span id="mobile-theme-label">◐ 自动</span>
    </button>
    <button type="button" class="drawer-toggle-btn" id="drawer-toggle" aria-expanded="false" title="平滑系数、横轴刻度与赛制选项">
      <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
        <line x1="2" y1="4" x2="14" y2="4"></line>
        <circle cx="6" cy="4" r="1.7" fill="var(--surface)"></circle>
        <line x1="2" y1="8" x2="14" y2="8"></line>
        <circle cx="11" cy="8" r="1.7" fill="var(--surface)"></circle>
        <line x1="2" y1="12" x2="14" y2="12"></line>
        <circle cx="5" cy="12" r="1.7" fill="var(--surface)"></circle>
      </svg>
      <span id="drawer-toggle-label">设置 ▾</span>
    </button>
  </div>
</header>

<div class="drawer-backdrop" id="drawer-backdrop"></div>

<div class="app-shell">
  <aside class="sidebar" id="sidebar">
    <div class="sidebar-header">
      <div class="brand-row">
        <span class="brand-dot"></span>
        <span class="brand-title">Janri Board</span>
      </div>
      <span class="badge" id="mode-badge">Offline</span>
    </div>

    <div class="ctrl-card">
      <div class="ctrl-group sidebar-theme-group">
        <label><span>界面外观 (Theme)</span></label>
        <div class="theme-seg" style="width:100%;display:grid;grid-template-columns:repeat(3,1fr);">
          <button type="button" class="theme-btn" data-set-theme="light">☀️ 浅色</button>
          <button type="button" class="theme-btn" data-set-theme="dark">🌙 深色</button>
          <button type="button" class="theme-btn active" data-set-theme="auto">◐ 自动</button>
        </div>
      </div>

      <div class="ctrl-group">
        <label for="smooth-slider"><span>EMA 平滑系数 (0 ~ 0.96)</span></label>
        <div class="smooth-row">
          <input type="range" id="smooth-slider" min="0" max="0.96" step="0.01" value="0.60" />
          <input type="number" id="smooth-input" min="0" max="0.96" step="0.01" value="0.60" inputmode="decimal" aria-label="EMA 平滑系数数值" />
        </div>
      </div>

      <div class="ctrl-group">
        <label><span>横轴刻度 (X-Axis)</span></label>
        <select id="xaxis-select">
          <option value="step">训练轮次 / 步数 (Epoch / Step)</option>
          <option value="games">累计对局数 (Total Games)</option>
          <option value="minutes">墙钟耗时 (Minutes)</option>
        </select>
      </div>

      <div class="ctrl-group">
        <label><span>评测赛制过滤 (Eval Ruleset)</span></label>
        <select id="ruleset-select">
          <option value="ALL">全部评测赛制 (All Rulesets)</option>
          <option value="tenhou-hanchan">Tenhou Hanchan (00a9 凤凰半庄)</option>
          <option value="tenhou-tonpu">Tenhou Tonpu (00a1 凤凰东风)</option>
          <option value="mahjong-soul">Mahjong Soul (雀魂玉/王座半庄)</option>
          <option value="riichi-dev-openskill">riichi.dev OpenSkill</option>
          <option value="m-league">M-League 职业联赛</option>
        </select>
      </div>

      <div class="ctrl-group">
        <label><span>曲线显示辅助</span></label>
        <label class="check-row"><input type="checkbox" id="raw-trace-cb" checked /><span>显示未平滑原始底线 (Raw)</span></label>
        <label class="check-row"><input type="checkbox" id="ignore-outliers-cb" /><span>Y 轴忽略极值噪点 (2%~98%)</span></label>
      </div>

      <div class="ctrl-group" id="live-ctrl-group">
        <label><span>实时自动刷新</span></label>
        <select id="refresh-select">
          <option value="2000">每 2 秒增量拉取 (2s Live)</option>
          <option value="5000">每 5 秒增量拉取 (5s)</option>
          <option value="0">暂停自动刷新 (Paused)</option>
        </select>
      </div>
    </div>

    <div class="ctrl-card">
      <div class="ctrl-group">
        <label><span>实验运行列表 (Runs)</span><span id="run-count">0</span></label>
        <div class="run-list" id="run-list"></div>
      </div>
    </div>

    <div class="legend-box sidebar-legend">
      <div class="legend-title">里程碑竖线与置信区间图例</div>
      <div class="legend-row">
        <svg class="legend-swatch" viewBox="0 0 16 14"><line x1="8" y1="1" x2="8" y2="13" style="stroke:var(--amber)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        <span>Warmup 解冻 / Tail 退火切入</span>
      </div>
      <div class="legend-row">
        <svg class="legend-swatch" viewBox="0 0 16 14"><line x1="8" y1="1" x2="8" y2="13" style="stroke:var(--accent)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        <span>初始考官退役 (纯 v2 联盟)</span>
      </div>
      <div class="legend-row">
        <svg class="legend-swatch" viewBox="0 0 16 14"><line x1="8" y1="1" x2="8" y2="13" style="stroke:var(--green)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        <span>Magnet 纳什磁铁晋升通过</span>
      </div>
      <div class="legend-row">
        <svg class="legend-swatch" viewBox="0 0 16 14"><line x1="8" y1="1" x2="8" y2="13" style="stroke:var(--red)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        <span>Magnet 门控拒绝 (防退化拦截)</span>
      </div>
      <div class="legend-row">
        <svg class="legend-swatch" viewBox="0 0 16 14"><rect x="1" y="2" width="14" height="10" rx="2" style="fill:var(--accent);stroke:var(--accent)" fill-opacity="0.28" stroke-opacity="0.75" stroke-width="1.2"/><line x1="1.5" y1="7" x2="14.5" y2="7" style="stroke:var(--accent)" stroke-width="2.2"/></svg>
        <span>4 座复式 AIVAT 95% CI (±1.96 SE)</span>
      </div>
    </div>
  </aside>

  <main class="workspace">
    <div id="progress-hero"></div>
    <div class="status-strip" id="status-strip"></div>

    <nav class="tabs-bar" aria-label="Dashboard Sections">
      <button type="button" class="tab-btn active" data-tab="all">全景总览</button>
      <button type="button" class="tab-btn" data-tab="strength">1. 复式战力 &amp; 95% CI</button>
      <button type="button" class="tab-btn" data-tab="style">2. 雀风 &amp; 规则分叉</button>
      <button type="button" class="tab-btn" data-tab="health">3. 训练 &amp; RL 健康度</button>
      <button type="button" class="tab-btn" data-tab="perf">4. 吞吐 &amp; 学习率</button>
    </nav>

    <div class="ruleset-pills-bar" id="ruleset-pills-bar" aria-label="Eval Ruleset Quick Switcher" style="display:none"></div>

    <div class="inline-legend-bar" aria-label="Milestone Legend">
      <span class="inline-legend-label">图例</span>
      <span class="inline-legend-item">
        <svg class="legend-swatch" viewBox="0 0 14 14"><line x1="7" y1="1" x2="7" y2="13" style="stroke:var(--amber)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        Warmup/退火
      </span>
      <span class="inline-legend-item">
        <svg class="legend-swatch" viewBox="0 0 14 14"><line x1="7" y1="1" x2="7" y2="13" style="stroke:var(--accent)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        考官退役
      </span>
      <span class="inline-legend-item">
        <svg class="legend-swatch" viewBox="0 0 14 14"><line x1="7" y1="1" x2="7" y2="13" style="stroke:var(--green)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        Magnet晋升
      </span>
      <span class="inline-legend-item">
        <svg class="legend-swatch" viewBox="0 0 14 14"><line x1="7" y1="1" x2="7" y2="13" style="stroke:var(--red)" stroke-width="3.2" stroke-dasharray="3.5,2.2" stroke-linecap="round"/></svg>
        Magnet拦截
      </span>
      <span class="inline-legend-item">
        <svg class="legend-swatch" viewBox="0 0 16 14"><rect x="1" y="2" width="14" height="10" rx="2" style="fill:var(--accent);stroke:var(--accent)" fill-opacity="0.30" stroke-opacity="0.80" stroke-width="1.2"/><line x1="1.5" y1="7" x2="14.5" y2="7" style="stroke:var(--accent)" stroke-width="2.2"/></svg>
        95% CI
      </span>
    </div>

    <div id="charts-root"></div>
  </main>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
/*__JANRI_BOOTSTRAP__*/

const PALETTE_DARK = [
  "#60a5fa", "#34d399", "#f87171", "#c084fc",
  "#fbbf24", "#22d3ee", "#f472b6", "#818cf8"
];
const PALETTE_LIGHT = [
  "#2563eb", "#059669", "#dc2626", "#7c3aed",
  "#d97706", "#0891b2", "#db2777", "#4f46e5"
];

function activePalette() {
  return document.documentElement.getAttribute("data-resolved-theme") === "light"
    ? PALETTE_LIGHT
    : PALETTE_DARK;
}

function cssToken(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

const RULESET_DASH = {
  "tenhou-hanchan": "",
  "tenhou-tonpu": "4,2",
  "mahjong-soul": "",
  "mahjong-soul-tournament": "6,2,2,2",
  "riichi-dev-openskill": "",
  "m-league": ""
};
const RULESET_LABELS = {
  "ALL": "全部赛制对比",
  "tenhou-hanchan": "天凤凤凰",
  "tenhou-tonpu": "天凤东风",
  "mahjong-soul": "雀魂段位",
  "mahjong-soul-tournament": "雀魂赛事",
  "riichi-dev-openskill": "riichi.dev",
  "m-league": "M-League"
};
const RULESET_COLOR_IDX = {
  "tenhou-hanchan": 0,
  "mahjong-soul": 1,
  "riichi-dev-openskill": 3,
  "m-league": 4,
  "tenhou-tonpu": 5,
  "mahjong-soul-tournament": 6
};
function rulesetColor(rs, fallbackIdx) {
  const pal = activePalette();
  const idx = Object.prototype.hasOwnProperty.call(RULESET_COLOR_IDX, rs)
    ? RULESET_COLOR_IDX[rs]
    : fallbackIdx;
  return pal[idx % pal.length];
}
function rulesetShortLabel(rs) {
  return RULESET_LABELS[rs] || rs;
}

const KNOWN_RULESET_OPTS = new Set([
  "ALL", "tenhou-hanchan", "tenhou-tonpu", "mahjong-soul", "riichi-dev-openskill", "m-league"
]);

function ensureRulesetOption(rs) {
  if (!rs || KNOWN_RULESET_OPTS.has(rs)) return;
  KNOWN_RULESET_OPTS.add(rs);
  const sel = document.getElementById("ruleset-select");
  if (!sel) return;
  const opt = document.createElement("option");
  opt.value = rs;
  opt.textContent = rs;
  sel.appendChild(opt);
}

const state = {
  runs: new Map(), // id -> { id, name, colorIdx, enabled, offset, meta, train: [], eval: [], events: [] }
  selectedSeries: new Map(), // spec.id -> Set<series.name> (absent = All Visible; present = Solo/Multi subset)
  cardMetricMode: new Map(), // spec.id -> number (metric index) | "both"
  smoothing: 0.60,
  showRawTrace: true,
  ignoreOutliers: false,
  xAxis: "step",
  rulesetFilter: "ALL",
  activeTab: "all",
  themePref: "auto",
  refreshMs: 2000,
  timer: null
};

function resolveTheme(pref) {
  if (pref === "light" || pref === "dark") return pref;
  if (document.documentElement.classList.contains("light")) return "light";
  if (document.documentElement.classList.contains("dark")) return "dark";
  try {
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      return "light";
    }
  } catch (_) {}
  return "dark";
}

function applyTheme(pref, skipRender) {
  state.themePref = pref;
  try { localStorage.setItem("janri_board_theme", pref); } catch (_) {}
  const resolved = resolveTheme(pref);
  document.documentElement.setAttribute("data-theme-pref", pref);
  document.documentElement.setAttribute("data-resolved-theme", resolved);
  document.querySelectorAll("[data-set-theme]").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-set-theme") === pref);
  });
  const mobLabel = document.getElementById("mobile-theme-label");
  if (mobLabel) {
    mobLabel.textContent = pref === "light" ? "☀️ 浅色" : (pref === "dark" ? "🌙 深色" : "◐ 自动");
  }
  if (!skipRender) {
    renderRunList();
    renderAll();
  }
}

function formatDuration(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return "--";
  const s = Math.round(sec);
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${r}s`;
  return `${r}s`;
}

function ensureRun(id, name) {
  if (!state.runs.has(id)) {
    const idx = state.runs.size;
    state.runs.set(id, {
      id,
      name: name || id,
      colorIdx: idx,
      enabled: true,
      offset: 0,
      meta: null,
      train: [],
      eval: [],
      events: []
    });
  }
  return state.runs.get(id);
}

function runColor(run) {
  const pal = activePalette();
  return pal[run.colorIdx % pal.length];
}

function ingestRecord(run, rec) {
  if (!rec || !rec.kind) return;
  if (rec.kind === "meta") {
    run.meta = rec;
    if (rec.run_name && !window.__JANRI_LIVE_SERVER__) run.name = rec.run_name;
  } else if (rec.kind === "train") {
    run.train.push(rec);
  } else if (rec.kind === "eval") {
    ensureRulesetOption(rec.ruleset);
    run.eval.push(rec);
  } else if (rec.kind === "event") {
    run.events.push(rec);
  }
}

async function pollLiveServer() {
  if (!window.__JANRI_LIVE_SERVER__) return;
  try {
    const res = await fetch("/api/runs");
    if (!res.ok) return;
    const list = await res.json();
    let changed = false;
    for (const item of list) {
      const existed = state.runs.has(item.id);
      const run = ensureRun(item.id, item.name);
      if (!existed) changed = true;
      if (item.size < run.offset) {
        run.offset = 0;
        run.train = [];
        run.eval = [];
        run.events = [];
      }
      if (item.size > run.offset) {
        const mRes = await fetch(`/api/metrics?run=${encodeURIComponent(item.id)}&offset=${run.offset}`);
        if (mRes.ok) {
          const payload = await mRes.json();
          run.offset = payload.next_offset;
          for (const line of payload.lines) {
            try {
              ingestRecord(run, JSON.parse(line));
              changed = true;
            } catch (_) {}
          }
        }
      }
    }
    if (changed) {
      renderRunList();
      renderAll();
    }
  } catch (_) {}
}

function getX(rec) {
  if (state.xAxis === "minutes") return (rec.elapsed_sec || 0) / 60.0;
  if (state.xAxis === "games") return rec.total_games != null ? rec.total_games : (rec.epoch != null ? rec.epoch : rec.step);
  return rec.epoch != null ? rec.epoch : rec.step;
}

function xAxisLabel() {
  if (state.xAxis === "minutes") return "Elapsed (min)";
  if (state.xAxis === "games") return "Games";
  return "Epoch / Step";
}

function computeEma(points, alpha) {
  if (!points.length || alpha <= 0.001) return points.map(p => p.y);
  const out = [];
  let ema = points[0].y;
  for (let i = 0; i < points.length; i++) {
    ema = alpha * ema + (1.0 - alpha) * points[i].y;
    out.push(ema);
  }
  return out;
}

const CHART_SPECS = [
  // 1. Strength & 95% CI (Platform-specific pt charts strictly filter to their own ruleset!)
  {
    id: "mean_util", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "各赛制零和效用净胜 (AIVAT ΔUtility ± 95% CI)",
    sub: "跨赛制统一对齐的无偏 AIVAT 净胜效用 Δu（0.0000 为基准线）",
    source: "eval", yKey: "mean_utility", ciKey: "ci95_utility",
    aivatYKey: "aivat_utility", aivatCiKey: "ci95_aivat_utility", refLine: 0.0, unit: ""
  },
  {
    id: "mean_rank", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "各赛制平均顺位 (Mean Rank ± 95% CI, 越低越强)",
    sub: "跨赛制顺位横向对比 & riichi.dev OpenSkill 核心指标（零偏基准 = 2.5000）",
    source: "eval", yKey: "mean_rank", ciKey: "ci95_rank", refLine: 2.5, unit: ""
  },
  {
    id: "th_pt", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "天凤七段配点净胜 (Tenhou 7-dan AIVAT Δpt/game ± 95% CI)",
    sub: "仅展示天凤赛制对局 · 配点 [+90, +45, 0, -135]，0.00 pt 为基准线",
    source: "eval", rulesetPrefix: "tenhou", yKey: "tenhou_7dan_pt_ev", ciKey: "ci95_tenhou_7dan_pt",
    aivatYKey: "aivat_tenhou_7dan_pt_ev", aivatCiKey: "ci95_aivat_tenhou_7dan_pt", refLine: 0.0, unit: " pt"
  },
  {
    id: "th_dan", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "天凤凤凰桌等价安定段位 (Phoenix Stable Dan)",
    sub: "仅展示天凤赛制对局 · D = (6·p1 + 3·p2) / p4 - 2.0（基准 = 7.00 七段）",
    source: "eval", rulesetPrefix: "tenhou", yKey: "tenhou_phoenix_stable_dan", refLine: 7.0, unit: " 段"
  },
  {
    id: "ms_pt", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "雀魂玉/王座雀圣净胜分 (Mahjong Soul Δpt/game ± 95% CI)",
    sub: "仅展示雀魂赛制对局 · 配点 [+144, +76, +12, -232] + 终局素点差/1000（基准 = 0.00 pt）",
    source: "eval", rulesetPrefix: "mahjong-soul", yKey: "majsoul_pt_ev", ciKey: "ci95_majsoul_pt", refLine: 0.0, unit: " pt"
  },
  {
    id: "ml_pt", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "M-League 零和顺位马点净胜 (ML Δpt/game ± 95% CI)",
    sub: "仅展示 M-League 对局 · 配点 [+50, +10, -10, -50]（基准 = 0.00 pt）",
    source: "eval", rulesetPrefix: "m-league", yKey: "m_league_pt_ev", ciKey: "ci95_m_league_pt", refLine: 0.0, unit: " pt"
  },
  {
    id: "rank_1_4", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "一位率 vs 四位率演变 (25% 基准剪刀差)",
    sub: "聚焦 25% 基准线上下顺位分叉（右上角可快切指标；单一赛制下默认红蓝同屏对比）",
    source: "eval_multi",
    multi: [
      { label: "一位率 (1st)", short: "一位%", colorIdx: 0, fn: r => r.rank_rates ? r.rank_rates[0] * 100 : null, dash: "" },
      { label: "四位率 (4th)", short: "四位%", colorIdx: 2, fn: r => r.rank_rates ? r.rank_rates[3] * 100 : null, dash: "6,3" }
    ],
    refLine: 25.0, unit: "%"
  },
  {
    id: "tobi_only", tab: "strength", secNum: "01", section: "对固定基准的 4 座对称复式战力与 95% CI",
    title: "被飞率 / 负分终局率演变 (Tobi %)",
    sub: "独立纵轴展示 ~6% 附近被飞率细节（避免压缩 25% 一/四位率分辨率）",
    source: "eval", yFn: r => r.tobi_rate != null ? r.tobi_rate * 100 : null, unit: "%"
  },

  // 2. Tactical Style & Ruleset Divergence
  {
    id: "four_rates", tab: "style", secNum: "02", section: "雀风攻防形态与跨规则分叉监控",
    title: "和牌率 & 放铳率演化 (Win Rate vs Deal-In Rate %)",
    sub: "右上角可快切指标；选定单一赛制时自动同屏对比和牌率与放铳率剪刀差",
    source: "eval_multi",
    multi: [
      { label: "和牌率 (Win)", short: "和牌%", colorIdx: 0, fn: r => r.win_rate != null ? r.win_rate * 100 : null, dash: "" },
      { label: "放铳率 (Deal-In)", short: "放铳%", colorIdx: 2, fn: r => r.deal_in_rate != null ? r.deal_in_rate * 100 : null, dash: "6,3" }
    ],
    unit: "%"
  },
  {
    id: "call_riichi", tab: "style", secNum: "02", section: "雀风攻防形态与跨规则分叉监控",
    title: "副露率 & 立直率演化 (Call Rate vs Riichi Rate %)",
    sub: "监控各赛制鸣牌速攻与门清立直倾向分化（防止自博弈策略坍缩）",
    source: "eval_multi",
    multi: [
      { label: "副露率 (Call)", short: "副露%", colorIdx: 0, fn: r => r.call_rate != null ? r.call_rate * 100 : null, dash: "" },
      { label: "立直率 (Riichi)", short: "立直%", colorIdx: 4, fn: r => r.riichi_rate != null ? r.riichi_rate * 100 : null, dash: "6,3" }
    ],
    unit: "%"
  },
  {
    id: "win_deal_pts", tab: "style", secNum: "02", section: "雀风攻防形态与跨规则分叉监控",
    title: "平均和牌素点 vs 平均放铳失点 (Hand Value Efficiency)",
    sub: "观察 M-League 高打点倾向与天凤/雀魂避四控铳失分差异",
    source: "eval_multi",
    multi: [
      { label: "和牌素点", short: "和牌点", colorIdx: 1, fn: r => r.avg_win_score, dash: "" },
      { label: "放铳失点", short: "铳失点", colorIdx: 2, fn: r => r.avg_deal_in_score, dash: "6,3" }
    ],
    unit: " 点"
  },
  {
    id: "endgame_style", tab: "style", secNum: "02", section: "雀风攻防形态与跨规则分叉监控",
    title: "荒牌流局听牌率 & All-Last 领先亲家副露率 (%)",
    sub: "观察终盘罚符争夺与南4头名亲家和了止め速攻率",
    source: "eval_multi",
    multi: [
      { label: "流局听牌率", short: "流局听牌%", colorIdx: 3, fn: r => r.exhaustive_draw_tenpai_rate != null ? r.exhaustive_draw_tenpai_rate * 100 : null, dash: "" },
      { label: "南4头名亲副露", short: "南4亲副露%", colorIdx: 0, fn: r => r.south4_leading_dealer_call_rate != null ? r.south4_leading_dealer_call_rate * 100 : null, dash: "6,3" }
    ],
    unit: "%"
  },

  // 3. RL & Optimization Health (Each distinct scale has its own dedicated Y-axis!)
  {
    id: "pol_loss", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "策略损失 (Policy Loss)",
    sub: "PPO / R-NaD 裁剪代理策略目标演化",
    source: "train_multi",
    multi: [
      { label: "Train Policy", fn: r => r.policy_loss, dash: "" },
      { label: "Val Policy", fn: r => r.val_policy_loss, dash: "6,3" }
    ],
    unit: ""
  },
  {
    id: "val_loss", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "双头顺位价值损失 (V_public vs 非剧透 V_oracle)",
    sub: "同量纲直接对比：非剧透残差 V_oracle 稳定低于公开 V_public 代表暗手降方差生效",
    source: "train_multi",
    multi: [
      { label: "V_public", fn: r => r.value_loss, dash: "" },
      { label: "V_oracle", fn: r => r.oracle_value_loss, dash: "6,3" },
      { label: "Aux/Adv", fn: r => r.aux_or_adv_loss, dash: "2,3" }
    ],
    unit: ""
  },
  {
    id: "v_table_loss", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "无手牌记分牌势函数损失 (V_table Loss)",
    sub: "跨小局零偏截断势函数 Φ(s_next) 交叉熵（稳态健康区间 ~0.88 ~ 1.06）",
    source: "train", yKey: "table_value_loss", unit: ""
  },
  {
    id: "hl_gauss_loss", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "单局净分差双头分布损失 (51-bin HL-Gauss Loss)",
    sub: "单小局素点变动概率直方图辅助表征损失（稳态健康区间 ~4.4 ~ 4.8）",
    source: "train", yKey: "hl_gauss_loss", unit: ""
  },
  {
    id: "kl_only", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "纳什磁铁解析相对熵 (Magnet KL Divergence)",
    sub: "独立纵轴监控策略相对当前纳什磁铁 π_reg 的演化步幅 (nats)",
    source: "train", yKey: "kl_div", unit: " nats"
  },
  {
    id: "entropy_only", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "策略香农熵与动态护栏 (Policy Entropy)",
    sub: "虚线为 --entropy-floor (0.26 nats) 动态熵下限护栏，防止长程自博弈过早坍缩",
    source: "train", yKey: "policy_entropy", refLine: 0.26, unit: " nats"
  },
  {
    id: "clip_only", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "PPO 比率裁剪触发率 (Clip Fraction %)",
    sub: "独立纵轴监控策略步长新鲜度（健康区间 2% ~ 12%）",
    source: "train", yFn: r => r.clip_fraction != null ? r.clip_fraction * 100 : null, unit: "%"
  },
  {
    id: "grad_only", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "全局 L2 梯度范数 (Grad Norm)",
    sub: "独立纵轴监控反向传播梯度稳定性与裁剪阈值",
    source: "train", yKey: "grad_norm", unit: ""
  },
  {
    id: "acc_elo", tab: "health", secNum: "03", section: "训练收敛与强化学习健康度",
    title: "PFSP 联盟动态 Elo / 离线 Top-1 吻合率",
    sub: "在线自博弈显示相对联盟池动态 Elo；离线 SL/MPO 显示 Top-1 准确率 (%)",
    source: "train_multi",
    multi: [
      { label: "Top-1 Acc %", fn: r => r.top1_acc != null ? r.top1_acc * 100 : null, dash: "" },
      { label: "League Elo", fn: r => r.learner_elo, dash: "" }
    ],
    unit: ""
  },

  // 4. Throughput & LR
  {
    id: "throughput", tab: "perf", secNum: "04", section: "算力吞吐与学习率退火日程",
    title: "实时采样/训练吞吐率 (games/sec 或 samples/sec)",
    sub: "监控 GPU 微批队列、滚动桌池与热插拔 Worker 吞吐饱和度",
    source: "train", yKey: "throughput", unit: "/s"
  },
  {
    id: "lr_sched", tab: "perf", secNum: "04", section: "算力吞吐与学习率退火日程",
    title: "基准学习率日程 (Base Learning Rate)",
    sub: "反映 Warmup、常规平台期与最后 15% 尾段 0.20x 余弦退火",
    source: "train", yKey: "lr", expFmt: true, unit: ""
  }
];

const MAX_UI_SERIES_POINTS = 4000;
function decimatePoints(pts) {
  if (pts.length <= MAX_UI_SERIES_POINTS) return pts;
  const out = new Array(MAX_UI_SERIES_POINTS);
  const last = pts.length - 1;
  const denom = MAX_UI_SERIES_POINTS - 1;
  for (let k = 0; k < MAX_UI_SERIES_POINTS; k++) {
    out[k] = pts[Math.floor((k * last) / denom)];
  }
  return out;
}

function resolveCardMetricMode(spec) {
  if (spec.source !== "eval_multi" || !spec.multi || spec.multi.length <= 1) return "both";
  if (state.cardMetricMode.has(spec.id)) return state.cardMetricMode.get(spec.id);
  // Smart default: in ALL-rulesets mode show primary metric (4 clean ruleset lines);
  // in single-ruleset mode show both paired metrics side-by-side (2 contrasting lines)!
  return state.rulesetFilter === "ALL" ? 0 : "both";
}

function collectSeriesForChart(spec) {
  const pal = activePalette();
  const seriesList = [];
  const metricMode = resolveCardMetricMode(spec);

  for (const run of state.runs.values()) {
    if (!run.enabled) continue;
    const baseCol = runColor(run);
    if (spec.source === "eval" || spec.source === "eval_multi") {
      const byRuleset = new Map();
      for (const r of run.eval) {
        const rs = r.ruleset || "default";
        if (state.rulesetFilter !== "ALL" && rs !== state.rulesetFilter) continue;
        if (spec.rulesetPrefix && !rs.startsWith(spec.rulesetPrefix)) continue;
        if (!byRuleset.has(rs)) byRuleset.set(rs, []);
        byRuleset.get(rs).push(r);
      }
      let rsIdx = 0;
      for (const [rs, recs] of byRuleset.entries()) {
        const rsCol = state.runs.size === 1 ? rulesetColor(rs, rsIdx) : baseCol;
        const rsName = rulesetShortLabel(rs);
        rsIdx++;
        if (spec.source === "eval") {
          const pts = [];
          for (const r of recs) {
            let y = null;
            if (spec.yFn) {
              y = spec.yFn(r);
            } else {
              const useAivat = spec.aivatYKey && r[spec.aivatYKey] != null && isFinite(r[spec.aivatYKey]) && (r.num_wall_sets || 0) >= 8;
              y = useAivat ? r[spec.aivatYKey] : r[spec.yKey];
            }
            if (y == null || !isFinite(y)) continue;
            const useAivatCi = !spec.yFn && spec.aivatYKey && r[spec.aivatYKey] != null && spec.aivatCiKey && Array.isArray(r[spec.aivatCiKey]) && (r.num_wall_sets || 0) >= 8;
            const ciKey = useAivatCi ? spec.aivatCiKey : spec.ciKey;
            const ci = ciKey && Array.isArray(r[ciKey]) ? r[ciKey] : null;
            pts.push({ x: getX(r), y, low: ci ? ci[0] : null, high: ci ? ci[1] : null, raw: r });
          }
          if (pts.length) {
            seriesList.push({
              name: state.runs.size === 1 ? rsName : `${run.name} [${rsName}]`,
              color: rsCol,
              dash: RULESET_DASH[rs] || "",
              pts,
              events: run.events
            });
          }
        } else {
          spec.multi.forEach((m, mIdx) => {
            if (metricMode !== "both" && metricMode !== mIdx) return;
            const pts = [];
            for (const r of recs) {
              const y = m.fn(r);
              if (y == null || !isFinite(y)) continue;
              pts.push({ x: getX(r), y, low: null, high: null, raw: r });
            }
            if (pts.length) {
              const singleRs = byRuleset.size === 1;
              const mColIdx = m.colorIdx != null ? m.colorIdx : mIdx;
              const mCol = (state.runs.size === 1 && singleRs)
                ? pal[mColIdx % pal.length]
                : (metricMode === "both" ? pal[(RULESET_COLOR_IDX[rs] != null ? RULESET_COLOR_IDX[rs] + mIdx * 2 : rsIdx + mIdx * 2) % pal.length] : rsCol);
              const sLabel = singleRs
                ? (state.runs.size === 1 ? m.label : `${run.name} · ${m.label}`)
                : (metricMode !== "both"
                    ? (state.runs.size === 1 ? rsName : `${run.name} [${rsName}]`)
                    : (state.runs.size === 1 ? `${rsName} · ${m.short || m.label}` : `${run.name} [${rsName}] ${m.short || m.label}`));
              seriesList.push({
                name: sLabel,
                color: mCol,
                dash: metricMode === "both" ? (m.dash || "") : (RULESET_DASH[rs] || ""),
                pts,
                events: run.events
              });
            }
          });
        }
      }
    } else if (spec.source === "train") {
      const pts = [];
      for (const r of run.train) {
        const y = spec.yFn ? spec.yFn(r) : r[spec.yKey];
        if (y == null || !isFinite(y)) continue;
        pts.push({ x: getX(r), y, low: null, high: null, raw: r });
      }
      if (pts.length) {
        seriesList.push({ name: run.name, color: baseCol, dash: "", pts: decimatePoints(pts), events: run.events });
      }
    } else if (spec.source === "train_multi") {
      spec.multi.forEach((m, mIdx) => {
        const pts = [];
        for (const r of run.train) {
          const y = m.fn(r);
          if (y == null || !isFinite(y)) continue;
          pts.push({ x: getX(r), y, low: null, high: null, raw: r });
        }
        if (pts.length) {
          const col = state.runs.size === 1 ? pal[mIdx % pal.length] : baseCol;
          seriesList.push({
            name: state.runs.size === 1 ? m.label : `${run.name} · ${m.label}`,
            color: col,
            dash: m.dash,
            pts: decimatePoints(pts),
            events: run.events
          });
        }
      });
    }
  }
  return seriesList;
}

function fmtNum(v, expFmt) {
  if (v == null || !isFinite(v)) return "--";
  if (expFmt || (Math.abs(v) > 0 && Math.abs(v) < 1e-3)) return v.toExponential(2);
  if (Math.abs(v) >= 1000) return v.toFixed(1);
  if (Math.abs(v) >= 10) return v.toFixed(2);
  return v.toFixed(4);
}

function seriesVisibilityKey(spec, s) {
  return `${spec.id}::${s.name}`;
}

function buildSvgChart(spec, allSeriesList, visibleSeriesList) {
  const W = 560, H = 235;
  const padL = 58, padR = 16, padT = 14, padB = 30;
  const pw = W - padL - padR, ph = H - padT - padB;

  const plotBg = cssToken("--plot-bg", "#0e1420");
  const plotGrid = cssToken("--plot-grid", "#1e293b");
  const plotAxis = cssToken("--plot-axis", "#94a3b8");
  const plotRef = cssToken("--plot-ref", "#64748b");
  const colGreen = cssToken("--green", "#34d399");
  const colRed = cssToken("--red", "#f87171");
  const colAccent = cssToken("--accent", "#60a5fa");
  const colAmber = cssToken("--amber", "#fbbf24");

  const emaFactor = spec.source.startsWith("eval") ? Math.min(state.smoothing, 0.45) : state.smoothing;
  const allPrepared = allSeriesList.map(s => ({
    ...s,
    smoothY: computeEma(s.pts, emaFactor)
  }));
  const visibleKeys = new Set(visibleSeriesList.map(s => seriesVisibilityKey(spec, s)));
  const prepared = allPrepared.filter(s => visibleKeys.has(seriesVisibilityKey(spec, s)));

  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "plot");
  svg.setAttribute("xmlns", ns);

  const bg = document.createElementNS(ns, "rect");
  bg.setAttribute("width", W);
  bg.setAttribute("height", H);
  bg.setAttribute("fill", plotBg);
  bg.setAttribute("rx", "8");
  svg.appendChild(bg);

  if (prepared.length === 0) {
    const msg = document.createElementNS(ns, "text");
    msg.setAttribute("x", (W / 2).toFixed(1));
    msg.setAttribute("y", (H / 2 + 4).toFixed(1));
    msg.setAttribute("text-anchor", "middle");
    msg.setAttribute("fill", plotAxis);
    msg.setAttribute("font-size", "12");
    msg.textContent = "已隐藏全部曲线（点击上方图例胶囊恢复显示）";
    svg.appendChild(msg);
    return { svg, allPrepared, prepared };
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const ySamples = [];
  prepared.forEach(s => {
    s.pts.forEach((p, idx) => {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      const syVal = s.smoothY[idx];
      const lo = p.low != null ? Math.min(p.low, syVal) : (state.showRawTrace && !spec.source.startsWith("eval") ? Math.min(syVal, p.y) : syVal);
      const hi = p.high != null ? Math.max(p.high, syVal) : (state.showRawTrace && !spec.source.startsWith("eval") ? Math.max(syVal, p.y) : syVal);
      if (lo < minY) minY = lo;
      if (hi > maxY) maxY = hi;
      ySamples.push(syVal);
    });
  });

  if (state.ignoreOutliers && ySamples.length >= 20 && !spec.source.startsWith("eval")) {
    ySamples.sort((a, b) => a - b);
    const qLo = ySamples[Math.floor(ySamples.length * 0.02)];
    const qHi = ySamples[Math.min(ySamples.length - 1, Math.ceil(ySamples.length * 0.98))];
    if (isFinite(qLo) && isFinite(qHi) && qHi >= qLo) {
      minY = qLo;
      maxY = qHi;
    }
  }

  if (spec.refLine != null && isFinite(spec.refLine)) {
    minY = Math.min(minY, spec.refLine);
    maxY = Math.max(maxY, spec.refLine);
  }
  if (!isFinite(minX) || !isFinite(minY)) {
    minX = 0; maxX = 1; minY = 0; maxY = 1;
  }
  if (Math.abs(maxX - minX) < 1e-9) { minX -= 0.5; maxX += 0.5; }
  const spanY = Math.abs(maxY - minY);
  if (spanY < 1e-9) { minY -= 1.0; maxY += 1.0; }
  else { minY -= spanY * 0.08; maxY += spanY * 0.08; }

  const sx = x => padL + ((x - minX) / (maxX - minX)) * pw;
  const sy = y => padT + ph - ((y - minY) / (maxY - minY)) * ph;

  // Plot clipPath so outlier-clipped series stay strictly inside plot box
  const clipId = `clip_${spec.id}`;
  const defs = document.createElementNS(ns, "defs");
  const cp = document.createElementNS(ns, "clipPath");
  cp.setAttribute("id", clipId);
  const cpRect = document.createElementNS(ns, "rect");
  cpRect.setAttribute("x", padL - 2);
  cpRect.setAttribute("y", padT - 2);
  cpRect.setAttribute("width", pw + 4);
  cpRect.setAttribute("height", ph + 4);
  cp.appendChild(cpRect);
  defs.appendChild(cp);
  svg.appendChild(defs);

  // Grid lines & Y ticks
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * (i / 4);
    const py = sy(yv);
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", padL);
    line.setAttribute("x2", W - padR);
    line.setAttribute("y1", py);
    line.setAttribute("y2", py);
    line.setAttribute("stroke", plotGrid);
    line.setAttribute("stroke-width", "1");
    svg.appendChild(line);

    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", padL - 6);
    txt.setAttribute("y", py + 3.8);
    txt.setAttribute("text-anchor", "end");
    txt.setAttribute("fill", plotAxis);
    txt.setAttribute("font-size", "11");
    txt.textContent = fmtNum(yv, spec.expFmt);
    svg.appendChild(txt);
  }

  // X ticks
  for (let i = 0; i <= 4; i++) {
    const xv = minX + (maxX - minX) * (i / 4);
    const px = sx(xv);
    const txt = document.createElementNS(ns, "text");
    txt.setAttribute("x", px);
    txt.setAttribute("y", H - 8);
    txt.setAttribute("text-anchor", i === 0 ? "start" : (i === 4 ? "end" : "middle"));
    txt.setAttribute("fill", plotAxis);
    txt.setAttribute("font-size", "11");
    txt.textContent = state.xAxis === "minutes" ? xv.toFixed(1) + "m" : Math.round(xv).toLocaleString();
    svg.appendChild(txt);
  }

  // Reference baseline
  if (spec.refLine != null) {
    const ry = sy(spec.refLine);
    const rl = document.createElementNS(ns, "line");
    rl.setAttribute("x1", padL);
    rl.setAttribute("x2", W - padR);
    rl.setAttribute("y1", ry);
    rl.setAttribute("y2", ry);
    rl.setAttribute("stroke", plotRef);
    rl.setAttribute("stroke-dasharray", "4,4");
    rl.setAttribute("stroke-width", "1.2");
    svg.appendChild(rl);
  }

  // Milestone Event vertical lines
  const drawnEvents = new Set();
  for (const s of prepared) {
    for (const ev of (s.events || [])) {
      const ex = getX(ev);
      if (ex < minX || ex > maxX) continue;
      const key = `${ev.event_type}@${ex}`;
      if (drawnEvents.has(key)) continue;
      drawnEvents.add(key);
      const px = sx(ex);
      const col = ev.event_type === "magnet_accept" ? colGreen
                : (ev.event_type === "magnet_reject" ? colRed
                : (ev.event_type === "examiner_retired" ? colAccent : colAmber));
      const vl = document.createElementNS(ns, "line");
      vl.setAttribute("x1", px);
      vl.setAttribute("x2", px);
      vl.setAttribute("y1", padT);
      vl.setAttribute("y2", H - padB);
      vl.setAttribute("stroke", col);
      vl.setAttribute("stroke-dasharray", "5,3");
      vl.setAttribute("stroke-width", "1.9");
      vl.setAttribute("opacity", "0.92");
      svg.appendChild(vl);
    }
  }

  const isLightTheme = document.documentElement.getAttribute("data-resolved-theme") === "light";
  const plotGroup = document.createElementNS(ns, "g");
  plotGroup.setAttribute("clip-path", `url(#${clipId})`);
  svg.appendChild(plotGroup);

  // 95% CI shaded bands + I-beam error bars + raw faint trace + smoothed polyline + dots
  // Horizontal dodge is ONLY used when s.pts.length === 1 (isolated first eval point);
  // as soon as >= 2 points exist, dodgePx = 0 so all curves & shaded bands align strictly on exact X!
  prepared.forEach((s, sIdx) => {
    const sGroup = document.createElementNS(ns, "g");
    sGroup.setAttribute("class", "svg-series-group");
    sGroup.setAttribute("data-series-name", s.name);
    plotGroup.appendChild(sGroup);

    const hasCi = s.pts.some(p => p.low != null && p.high != null);
    const dodgePx = (s.pts.length === 1 && prepared.length > 1)
      ? (sIdx - (prepared.length - 1) / 2) * 18
      : 0;
    const dx = x => dodgePx === 0 ? sx(x) : Math.max(padL + 8, Math.min(W - padR - 8, sx(x) + dodgePx));

    if (hasCi && s.pts.length >= 2) {
      const upper = s.pts.map(p => `${dx(p.x).toFixed(1)},${sy(p.high != null ? p.high : p.y).toFixed(1)}`);
      const lower = s.pts.slice().reverse().map(p => `${dx(p.x).toFixed(1)},${sy(p.low != null ? p.low : p.y).toFixed(1)}`);
      const poly = document.createElementNS(ns, "polygon");
      poly.setAttribute("points", upper.concat(lower).join(" "));
      poly.setAttribute("fill", s.color);
      poly.setAttribute("fill-opacity", isLightTheme ? "0.20" : "0.15");
      sGroup.appendChild(poly);
    }

    if (state.showRawTrace && s.pts.length > 1 && state.smoothing > 0.02 && !spec.source.startsWith("eval")) {
      const rawPts = s.pts.map(p => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      const rawPl = document.createElementNS(ns, "polyline");
      rawPl.setAttribute("fill", "none");
      rawPl.setAttribute("stroke", s.color);
      rawPl.setAttribute("stroke-opacity", isLightTheme ? "0.28" : "0.22");
      rawPl.setAttribute("stroke-width", "1.1");
      rawPl.setAttribute("points", rawPts);
      sGroup.appendChild(rawPl);
    }

    if (s.pts.length >= 2) {
      const smPts = s.pts.map((p, idx) => `${dx(p.x).toFixed(1)},${sy(s.smoothY[idx]).toFixed(1)}`).join(" ");
      const pl = document.createElementNS(ns, "polyline");
      pl.setAttribute("class", "main-curve");
      pl.setAttribute("fill", "none");
      pl.setAttribute("stroke", s.color);
      pl.setAttribute("stroke-width", "2.35");
      pl.setAttribute("stroke-linejoin", "round");
      pl.setAttribute("stroke-linecap", "round");
      if (s.dash) pl.setAttribute("stroke-dasharray", s.dash);
      pl.setAttribute("points", smPts);
      sGroup.appendChild(pl);
    }

    if (s.pts.length <= 40) {
      const drawWhiskers = s.pts.length <= 12;
      s.pts.forEach((p, idx) => {
        const cx = dx(p.x);
        const cy = sy(s.smoothY[idx]);

        if (drawWhiskers && p.low != null && p.high != null) {
          const yTop = sy(p.high);
          const yBot = sy(p.low);
          const yMinPx = Math.min(yTop, yBot);
          const hPx = Math.max(1, Math.abs(yBot - yTop));

          if (s.pts.length === 1) {
            const bandRect = document.createElementNS(ns, "rect");
            bandRect.setAttribute("x", (cx - 6).toFixed(1));
            bandRect.setAttribute("y", yMinPx.toFixed(1));
            bandRect.setAttribute("width", "12");
            bandRect.setAttribute("height", hPx.toFixed(1));
            bandRect.setAttribute("rx", "3");
            bandRect.setAttribute("fill", s.color);
            bandRect.setAttribute("fill-opacity", isLightTheme ? "0.22" : "0.18");
            sGroup.appendChild(bandRect);
          }

          const stem = document.createElementNS(ns, "line");
          stem.setAttribute("x1", cx.toFixed(1));
          stem.setAttribute("x2", cx.toFixed(1));
          stem.setAttribute("y1", yTop.toFixed(1));
          stem.setAttribute("y2", yBot.toFixed(1));
          stem.setAttribute("stroke", s.color);
          stem.setAttribute("stroke-width", "1.8");
          stem.setAttribute("opacity", "0.88");
          sGroup.appendChild(stem);

          const capHalf = s.pts.length === 1 ? 5.0 : 3.6;
          for (const capY of [yTop, yBot]) {
            const cap = document.createElementNS(ns, "line");
            cap.setAttribute("x1", (cx - capHalf).toFixed(1));
            cap.setAttribute("x2", (cx + capHalf).toFixed(1));
            cap.setAttribute("y1", capY.toFixed(1));
            cap.setAttribute("y2", capY.toFixed(1));
            cap.setAttribute("stroke", s.color);
            cap.setAttribute("stroke-width", "2.0");
            cap.setAttribute("stroke-linecap", "round");
            sGroup.appendChild(cap);
          }
        }

        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", cx.toFixed(1));
        c.setAttribute("cy", cy.toFixed(1));
        c.setAttribute("r", hasCi ? "3.8" : "3.4");
        c.setAttribute("fill", s.color);
        c.setAttribute("stroke", plotBg);
        c.setAttribute("stroke-width", "1.2");
        sGroup.appendChild(c);
      });
    }
  });

  // Hover & Mobile Touch crosshair
  const cross = document.createElementNS(ns, "line");
  cross.setAttribute("y1", padT);
  cross.setAttribute("y2", H - padB);
  cross.setAttribute("stroke", plotAxis);
  cross.setAttribute("stroke-width", "1");
  cross.setAttribute("stroke-dasharray", "2,2");
  cross.setAttribute("visibility", "hidden");
  svg.appendChild(cross);

  const tooltip = document.getElementById("tooltip");
  function showInspectAt(clientX, clientY) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((clientX - rect.left) / rect.width) * W;
    if (relX < padL || relX > W - padR) {
      cross.setAttribute("visibility", "hidden");
      tooltip.style.display = "none";
      return;
    }
    const targetX = minX + ((relX - padL) / pw) * (maxX - minX);
    cross.setAttribute("x1", relX.toFixed(1));
    cross.setAttribute("x2", relX.toFixed(1));
    cross.setAttribute("visibility", "visible");

    const rows = [`<div style="color:var(--muted);margin-bottom:3px;font-weight:600">${xAxisLabel()}: <strong style="color:var(--text)">${targetX.toFixed(state.xAxis === "minutes" ? 2 : 0)}</strong></div>`];
    for (const s of prepared) {
      let bestIdx = 0, bestDist = Infinity;
      for (let i = 0; i < s.pts.length; i++) {
        const d = Math.abs(s.pts[i].x - targetX);
        if (d < bestDist) { bestDist = d; bestIdx = i; }
      }
      const p = s.pts[bestIdx];
      const sm = s.smoothY[bestIdx];
      let ciTxt = "";
      if (p.low != null && p.high != null) {
        ciTxt = ` <span style="color:var(--muted)">95%CI [${fmtNum(p.low, false)}, ${fmtNum(p.high, false)}]</span>`;
      }
      rows.push(`<div><span style="color:${s.color}">●</span> ${s.name}: <strong>${fmtNum(sm, spec.expFmt)}${spec.unit || ""}</strong> <span style="color:var(--muted)">(raw ${fmtNum(p.y, spec.expFmt)})</span>${ciTxt}</div>`);
    }
    tooltip.innerHTML = rows.join("");
    tooltip.style.display = "block";
    const tw = tooltip.offsetWidth || 260;
    const th = tooltip.offsetHeight || 110;
    const left = Math.max(10, Math.min(window.innerWidth - tw - 10, clientX + 12));
    const top = clientY + th + 20 > window.innerHeight
      ? Math.max(10, clientY - th - 12)
      : Math.max(10, clientY + 14);
    tooltip.style.left = left + "px";
    tooltip.style.top = top + "px";
  }

  svg.addEventListener("mousemove", ev => showInspectAt(ev.clientX, ev.clientY));
  svg.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden");
    tooltip.style.display = "none";
  });
  svg.addEventListener("touchstart", ev => {
    if (ev.touches && ev.touches.length === 1) {
      showInspectAt(ev.touches[0].clientX, ev.touches[0].clientY);
    }
  }, { passive: true });
  svg.addEventListener("touchmove", ev => {
    if (ev.touches && ev.touches.length === 1) {
      showInspectAt(ev.touches[0].clientX, ev.touches[0].clientY);
    }
  }, { passive: true });

  return { svg, allPrepared, prepared };
}

function downloadSvg(svgElem, filename) {
  const clone = svgElem.cloneNode(true);
  const blob = new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function renderStatusStrip() {
  const hero = document.getElementById("progress-hero");
  const strip = document.getElementById("status-strip");
  const enabledRuns = Array.from(state.runs.values()).filter(r => r.enabled);
  if (!enabledRuns.length) {
    hero.innerHTML = "";
    strip.innerHTML = "";
    return;
  }
  const primary = enabledRuns[enabledRuns.length - 1];
  const lastTr = primary.train.length ? primary.train[primary.train.length - 1] : null;
  const matchingEvals = state.rulesetFilter === "ALL"
    ? primary.eval
    : primary.eval.filter(e => e.ruleset === state.rulesetFilter);
  const lastEv = matchingEvals.length ? matchingEvals[matchingEvals.length - 1] : null;
  const target = (lastTr && lastTr.total_target) || (primary.meta && primary.meta.total_target) || null;
  const curPos = lastTr ? (lastTr.epoch != null ? lastTr.epoch : lastTr.step) : 0;
  const pct = target ? Math.min(100, Math.max(0, (curPos / Math.max(1, target)) * 100)) : 0;
  const progTxt = target ? `${curPos.toLocaleString()} / ${target.toLocaleString()} (${pct.toFixed(1)}%)` : `${curPos.toLocaleString()}`;
  const gamesTxt = lastTr && lastTr.total_games != null ? `累计 ${lastTr.total_games.toLocaleString()} 场半庄` : "";
  const pipeTxt = primary.meta && primary.meta.pipeline ? primary.meta.pipeline : "telemetry";

  hero.innerHTML = `
    <div class="progress-banner">
      <div class="progress-top">
        <div class="progress-run">
          <span class="swatch" style="background:${runColor(primary)}"></span>
          <span>${primary.name}</span>
          <span class="badge">${pipeTxt}</span>
        </div>
        <div class="progress-stats">${progTxt}${gamesTxt ? " · " + gamesTxt : ""}</div>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:${target ? pct.toFixed(2) : 100}%"></div></div>
    </div>`;

  let evCardLabel = "最新复式战力 / Elo";
  let evCardVal = lastTr && lastTr.learner_elo != null ? `Elo ${lastTr.learner_elo.toFixed(1)}` : "待首次复式评测";
  let evCardSub = primary.eval.length ? `已跑 ${primary.eval.length} 组复式评测` : "每 100 轮自动评测 20k 场";
  if (lastEv) {
    if (lastEv.ruleset === "mahjong-soul" && lastEv.majsoul_pt_ev != null) {
      evCardLabel = "复式战力 (雀魂玉/王座)";
      evCardVal = `${lastEv.majsoul_pt_ev >= 0 ? "+" : ""}${lastEv.majsoul_pt_ev.toFixed(2)} pt`;
      evCardSub = `平均顺位 ${lastEv.mean_rank.toFixed(4)}`;
    } else if (lastEv.ruleset === "m-league") {
      evCardLabel = "复式战力 (M-League)";
      evCardVal = `${lastEv.m_league_pt_ev >= 0 ? "+" : ""}${lastEv.m_league_pt_ev.toFixed(2)} ML pt`;
      evCardSub = `平均顺位 ${lastEv.mean_rank.toFixed(4)}`;
    } else if (lastEv.ruleset === "riichi-dev-openskill") {
      evCardLabel = "复式战力 (riichi.dev)";
      evCardVal = `Rank ${lastEv.mean_rank.toFixed(4)}`;
      evCardSub = `AIVAT Δu ${lastEv.aivat_utility != null ? (lastEv.aivat_utility >= 0 ? "+" : "") + lastEv.aivat_utility.toFixed(4) : "--"}`;
    } else {
      const thPt = lastEv.aivat_tenhou_7dan_pt_ev != null ? lastEv.aivat_tenhou_7dan_pt_ev : lastEv.tenhou_7dan_pt_ev;
      evCardLabel = "复式战力 (天凤七段)";
      evCardVal = `${thPt >= 0 ? "+" : ""}${thPt.toFixed(2)} pt`;
      evCardSub = `凤凰安定 ${lastEv.tenhou_phoenix_stable_dan.toFixed(2)} 段`;
    }
  }

  const cards = [
    {
      label: "当前轮次 / 目标",
      val: target ? `${curPos} / ${target}` : `${curPos}`,
      sub: gamesTxt || `Step ${lastTr ? lastTr.step : 0}`
    },
    {
      label: "实时吞吐率",
      val: lastTr ? `${lastTr.throughput.toFixed(2)} /s` : "--",
      sub: lastTr && lastTr.in_warmup ? "Critic 预热阶段" : "BF16 自博弈采样"
    },
    {
      label: "已运行 / 预计剩余",
      val: lastTr ? formatDuration(lastTr.elapsed_sec) : "--",
      sub: lastTr && lastTr.eta_sec != null ? `ETA ${formatDuration(lastTr.eta_sec)}` : "--"
    },
    {
      label: evCardLabel,
      val: evCardVal,
      sub: evCardSub
    },
    {
      label: "价值损失 (Pub / Ora)",
      val: lastTr ? `${lastTr.value_loss.toFixed(4)}` : "--",
      sub: lastTr && lastTr.oracle_value_loss != null ? `V_oracle ${lastTr.oracle_value_loss.toFixed(4)}` : "单头模式"
    },
    {
      label: "磁铁 KL / 策略熵",
      val: lastTr && lastTr.kl_div != null ? `KL ${lastTr.kl_div.toFixed(4)}` : (lastTr ? `LR ${lastTr.lr.toExponential(2)}` : "--"),
      sub: lastTr && lastTr.policy_entropy != null ? `Entropy ${lastTr.policy_entropy.toFixed(3)} nats` : "--"
    }
  ];
  strip.innerHTML = cards.map(c =>
    `<div class="stat-card"><div class="stat-label">${c.label}</div><div class="stat-val" title="${c.val}">${c.val}</div><div class="stat-sub" title="${c.sub}">${c.sub}</div></div>`
  ).join("");
}

function renderRunList() {
  const listEl = document.getElementById("run-list");
  document.getElementById("run-count").textContent = state.runs.size.toString();
  listEl.innerHTML = "";
  for (const run of state.runs.values()) {
    const row = document.createElement("label");
    row.className = "run-item";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = run.enabled;
    cb.addEventListener("change", () => {
      run.enabled = cb.checked;
      renderAll();
    });
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = runColor(run);
    const nm = document.createElement("span");
    nm.className = "run-meta";
    const pipe = run.meta && run.meta.pipeline ? ` (${run.meta.pipeline})` : "";
    nm.textContent = `${run.name}${pipe}`;
    nm.title = `${run.id}${pipe}`;
    row.appendChild(cb);
    row.appendChild(sw);
    row.appendChild(nm);
    listEl.appendChild(row);
  }
}

function setRulesetFilter(nextRs) {
  state.rulesetFilter = nextRs;
  // Clear per-card Solo subset when switching rulesets so new ruleset names show cleanly
  state.selectedSeries.clear();
  const sel = document.getElementById("ruleset-select");
  if (sel && sel.value !== nextRs) sel.value = nextRs;
  renderAll();
}

function renderRulesetPillsBar() {
  const bar = document.getElementById("ruleset-pills-bar");
  if (!bar) return;
  const showEvalTabs = state.activeTab === "all" || state.activeTab === "strength" || state.activeTab === "style";
  const presentRulesets = [];
  const seen = new Set();
  const orderedPref = ["tenhou-hanchan", "tenhou-tonpu", "mahjong-soul", "riichi-dev-openskill", "m-league"];
  for (const run of state.runs.values()) {
    if (!run.enabled) continue;
    for (const ev of run.eval) {
      if (ev.ruleset && !seen.has(ev.ruleset)) seen.add(ev.ruleset);
    }
  }
  if (!showEvalTabs || seen.size === 0) {
    bar.style.display = "none";
    return;
  }
  for (const k of orderedPref) {
    if (seen.has(k)) { presentRulesets.push(k); seen.delete(k); }
  }
  for (const k of seen) presentRulesets.push(k);

  bar.style.display = "flex";
  bar.innerHTML = `<span class="rs-bar-label">评测赛制视图：</span>`;

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = state.rulesetFilter === "ALL" ? "rs-pill-btn active" : "rs-pill-btn";
  allBtn.textContent = "全部赛制对比";
  allBtn.addEventListener("click", () => setRulesetFilter("ALL"));
  bar.appendChild(allBtn);

  presentRulesets.forEach((rs, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = state.rulesetFilter === rs ? "rs-pill-btn active" : "rs-pill-btn";
    const col = rulesetColor(rs, idx);
    btn.innerHTML = `<span class="rs-dot" style="background:${col}"></span><span>${rulesetShortLabel(rs)}</span>`;
    btn.addEventListener("click", () => setRulesetFilter(rs));
    bar.appendChild(btn);
  });
}

function renderAll() {
  document.getElementById("tooltip").style.display = "none";
  renderStatusStrip();
  renderRulesetPillsBar();
  const root = document.getElementById("charts-root");
  root.innerHTML = "";

  let currentSection = null;
  let currentGrid = null;
  let renderedCount = 0;

  for (const spec of CHART_SPECS) {
    if (state.activeTab !== "all" && spec.tab !== state.activeTab) continue;
    const seriesList = collectSeriesForChart(spec);
    if (!seriesList.length) continue;

    if (spec.section !== currentSection) {
      currentSection = spec.section;
      const secEl = document.createElement("section");
      secEl.className = "chart-section";

      const hdrEl = document.createElement("div");
      hdrEl.className = "section-hdr";
      hdrEl.innerHTML = `
        <span class="section-pill">SECTION ${spec.secNum || ""}</span>
        <h2 class="section-title-text">${currentSection}</h2>
        <span class="section-line"></span>`;
      secEl.appendChild(hdrEl);

      currentGrid = document.createElement("div");
      currentGrid.className = "chart-grid";
      secEl.appendChild(currentGrid);
      root.appendChild(secEl);
    }

    const card = document.createElement("div");
    card.className = "chart-card";

    const hdr = document.createElement("div");
    hdr.className = "chart-hdr";
    const titleWrap = document.createElement("div");
    titleWrap.className = "chart-title-wrap";
    titleWrap.innerHTML = `<div class="chart-title">${spec.title}</div><div class="chart-sub">${spec.sub}</div>`;

    const actions = document.createElement("div");
    actions.className = "card-actions";

    if (spec.source === "eval_multi" && spec.multi && spec.multi.length > 1) {
      const seg = document.createElement("div");
      seg.className = "metric-seg";
      const curMode = resolveCardMetricMode(spec);
      spec.multi.forEach((m, mIdx) => {
        const mb = document.createElement("button");
        mb.type = "button";
        mb.className = curMode === mIdx ? "metric-seg-btn active" : "metric-seg-btn";
        mb.textContent = m.short || m.label;
        mb.addEventListener("click", () => {
          state.cardMetricMode.set(spec.id, mIdx);
          state.selectedSeries.delete(spec.id);
          renderAll();
        });
        seg.appendChild(mb);
      });
      const bothBtn = document.createElement("button");
      bothBtn.type = "button";
      bothBtn.className = curMode === "both" ? "metric-seg-btn active" : "metric-seg-btn";
      bothBtn.textContent = "同屏";
      bothBtn.title = "同屏叠加对比配对指标";
      bothBtn.addEventListener("click", () => {
        state.cardMetricMode.set(spec.id, "both");
        state.selectedSeries.delete(spec.id);
        renderAll();
      });
      seg.appendChild(bothBtn);
      actions.appendChild(seg);
    }

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "svg-btn";
    btn.textContent = "SVG ↓";
    actions.appendChild(btn);

    hdr.appendChild(titleWrap);
    hdr.appendChild(actions);
    card.appendChild(hdr);

    let activeSubset = state.selectedSeries.get(spec.id);
    if (activeSubset) {
      const validNames = new Set(seriesList.map(s => s.name));
      const filtered = new Set(Array.from(activeSubset).filter(n => validNames.has(n)));
      if (filtered.size === 0 || filtered.size === seriesList.length) {
        state.selectedSeries.delete(spec.id);
        activeSubset = null;
      } else {
        activeSubset = filtered;
        state.selectedSeries.set(spec.id, filtered);
      }
    }

    const visibleSeries = activeSubset
      ? seriesList.filter(s => activeSubset.has(s.name))
      : seriesList;
    const { svg, allPrepared } = buildSvgChart(spec, seriesList, visibleSeries);

    // W&B / Grafana-style legend chips:
    // - Hover: Spotlight that curve (dims others to 14% opacity)
    // - 1-Click: Solo that single curve & rescale Y-axis (click again to restore All)
    // - Shift/Ctrl+Click or tap '+' badge: multi-select overlay
    const chips = document.createElement("div");
    chips.className = "series-chips";

    function setSvgSpotlight(targetName) {
      const groups = svg.querySelectorAll(".svg-series-group");
      if (!targetName || groups.length <= 1) {
        svg.classList.remove("has-spotlight");
        groups.forEach(g => g.classList.remove("is-spotlight"));
        return;
      }
      let matched = false;
      groups.forEach(g => {
        const hit = g.getAttribute("data-series-name") === targetName;
        g.classList.toggle("is-spotlight", hit);
        if (hit) matched = true;
      });
      svg.classList.toggle("has-spotlight", matched);
    }

    function toggleMultiSeries(sName) {
      const allNames = allPrepared.map(x => x.name);
      const next = activeSubset ? new Set(activeSubset) : new Set(allNames);
      if (next.has(sName)) next.delete(sName);
      else next.add(sName);
      if (next.size === 0 || next.size === allNames.length) {
        state.selectedSeries.delete(spec.id);
      } else {
        state.selectedSeries.set(spec.id, next);
      }
      renderAll();
    }

    for (const s of allPrepared) {
      const isVisible = !activeSubset || activeSubset.has(s.name);
      const isSoloActive = activeSubset && activeSubset.size === 1 && activeSubset.has(s.name);
      const lastVal = s.smoothY[s.smoothY.length - 1];
      const lastPt = s.pts[s.pts.length - 1];
      const ciHtml = (lastPt && lastPt.low != null && lastPt.high != null)
        ? `<span class="chip-ci">[${fmtNum(lastPt.low, spec.expFmt)}, ${fmtNum(lastPt.high, spec.expFmt)}]</span>`
        : "";
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = !isVisible
        ? "series-chip is-hidden"
        : (isSoloActive ? "series-chip is-solo" : "series-chip");
      chip.title = isSoloActive
        ? `当前独显 ${s.name}（再次点击恢复全显）`
        : `单击独显 ${s.name}（Shift/Ctrl+点击 或点右侧 + 号多选叠加）`;
      const dotStyle = !isVisible
        ? `background:transparent;border:1.5px solid ${s.color}`
        : `background:${s.color}`;
      const multiBadgeHtml = (activeSubset && allPrepared.length > 2)
        ? `<span class="chip-multi-toggle" data-multi-toggle="1" title="${isVisible ? "从叠加中移除" : "叠加此曲线"}">${isVisible ? "−" : "+"}</span>`
        : "";
      chip.innerHTML = `<span class="chip-dot" style="${dotStyle}"></span><span class="chip-name">${s.name}</span><span class="chip-val">${fmtNum(lastVal, spec.expFmt)}${spec.unit || ""}</span>${ciHtml}${multiBadgeHtml}`;

      chip.addEventListener("mouseenter", () => {
        if (isVisible) setSvgSpotlight(s.name);
      });
      chip.addEventListener("mouseleave", () => setSvgSpotlight(null));

      chip.addEventListener("click", e => {
        if (allPrepared.length <= 1) return;
        const hitMultiBtn = e.target && e.target.closest && e.target.closest("[data-multi-toggle]");
        if (hitMultiBtn || e.shiftKey || e.ctrlKey || e.metaKey) {
          e.stopPropagation();
          toggleMultiSeries(s.name);
          return;
        }
        if (isSoloActive) {
          state.selectedSeries.delete(spec.id);
        } else {
          state.selectedSeries.set(spec.id, new Set([s.name]));
        }
        renderAll();
      });
      chips.appendChild(chip);
    }

    if (activeSubset && allPrepared.length > 1) {
      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "series-reset-btn";
      resetBtn.textContent = "↺ 全显";
      resetBtn.title = "恢复显示本图全部曲线";
      resetBtn.addEventListener("click", () => {
        state.selectedSeries.delete(spec.id);
        renderAll();
      });
      chips.appendChild(resetBtn);
    }
    card.appendChild(chips);

    btn.addEventListener("click", () => downloadSvg(svg, `janri_${spec.id}.svg`));
    card.appendChild(svg);
    currentGrid.appendChild(card);
    renderedCount++;
  }

  if (renderedCount === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-banner";
    empty.textContent = "当前分类下暂无已产出的时序点（例如周期复式评测将在达到首个 --eval-interval 轮次后自动出现）。可切换上方标签查看实时训练收敛与吞吐面板。";
    root.appendChild(empty);
  }
}

function setupControls() {
  let savedTheme = "auto";
  try {
    const t = localStorage.getItem("janri_board_theme");
    if (t === "light" || t === "dark" || t === "auto") savedTheme = t;
  } catch (_) {}
  applyTheme(savedTheme, true);

  document.querySelectorAll("[data-set-theme]").forEach(btn => {
    btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-set-theme"), false));
  });
  const mobCycleBtn = document.getElementById("mobile-theme-cycle");
  if (mobCycleBtn) {
    const order = ["auto", "light", "dark"];
    mobCycleBtn.addEventListener("click", () => {
      const idx = order.indexOf(state.themePref);
      const next = order[(idx + 1) % order.length];
      applyTheme(next, false);
    });
  }
  try {
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => {
        if (state.themePref === "auto") applyTheme("auto", false);
      });
    }
  } catch (_) {}
  window.addEventListener("themechange", () => {
    if (state.themePref === "auto") applyTheme("auto", false);
  });

  const drawerBtn = document.getElementById("drawer-toggle");
  const drawerLabel = document.getElementById("drawer-toggle-label");
  const drawerBackdrop = document.getElementById("drawer-backdrop");
  const mobileTopbar = document.getElementById("mobile-topbar");
  const sidebar = document.getElementById("sidebar");
  function setDrawerOpen(nextOpen) {
    if (!drawerBtn || !sidebar) return;
    if (nextOpen && mobileTopbar) {
      const h = Math.ceil(mobileTopbar.getBoundingClientRect().height);
      if (h > 0) document.documentElement.style.setProperty("--mobile-topbar-h", `${h}px`);
    }
    sidebar.classList.toggle("open", nextOpen);
    drawerBtn.classList.toggle("open", nextOpen);
    drawerBtn.setAttribute("aria-expanded", nextOpen ? "true" : "false");
    if (drawerBackdrop) drawerBackdrop.classList.toggle("open", nextOpen);
    if (drawerLabel) drawerLabel.textContent = nextOpen ? "收起 ▴" : "设置 ▾";
  }
  if (drawerBtn && sidebar) {
    drawerBtn.addEventListener("click", () => {
      setDrawerOpen(!sidebar.classList.contains("open"));
    });
    if (drawerBackdrop) {
      drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));
    }
    window.addEventListener("keydown", e => {
      if (e.key === "Escape" && sidebar.classList.contains("open")) setDrawerOpen(false);
    });
  }

  const badge = document.getElementById("mode-badge");
  const badgeMob = document.getElementById("mode-badge-mobile");
  const liveGroup = document.getElementById("live-ctrl-group");
  if (window.__JANRI_LIVE_SERVER__) {
    badge.textContent = "Live";
    badge.classList.add("live");
    badgeMob.textContent = "Live";
    badgeMob.classList.add("live");
  } else {
    badge.textContent = "Snapshot";
    badgeMob.textContent = "Snapshot";
    liveGroup.style.display = "none";
  }

  const SMOOTH_MAX = 0.96;
  const smoothSlider = document.getElementById("smooth-slider");
  const smoothInput = document.getElementById("smooth-input");

  function applySmoothing(rawVal, updateInputText) {
    if (!isFinite(rawVal)) return;
    const clamped = Math.max(0, Math.min(SMOOTH_MAX, Math.round(rawVal * 100) / 100));
    state.smoothing = clamped;
    if (smoothSlider) smoothSlider.value = clamped.toFixed(2);
    if (updateInputText && smoothInput) smoothInput.value = clamped.toFixed(2);
    renderAll();
  }

  if (smoothSlider) {
    const onSlide = () => applySmoothing(parseFloat(smoothSlider.value), true);
    smoothSlider.addEventListener("input", onSlide);
    smoothSlider.addEventListener("change", onSlide);
  }
  if (smoothInput) {
    smoothInput.addEventListener("input", () => {
      const v = parseFloat(smoothInput.value);
      if (isFinite(v) && v >= 0 && v <= SMOOTH_MAX) {
        applySmoothing(v, false);
      }
    });
    smoothInput.addEventListener("change", () => {
      const v = parseFloat(smoothInput.value);
      applySmoothing(isFinite(v) ? v : state.smoothing, true);
    });
  }

  document.getElementById("xaxis-select").addEventListener("change", e => {
    state.xAxis = e.target.value;
    renderAll();
  });
  document.getElementById("ruleset-select").addEventListener("change", e => {
    setRulesetFilter(e.target.value);
  });
  const rawTraceCb = document.getElementById("raw-trace-cb");
  if (rawTraceCb) {
    rawTraceCb.addEventListener("change", () => {
      state.showRawTrace = rawTraceCb.checked;
      renderAll();
    });
  }
  const outliersCb = document.getElementById("ignore-outliers-cb");
  if (outliersCb) {
    outliersCb.addEventListener("change", () => {
      state.ignoreOutliers = outliersCb.checked;
      renderAll();
    });
  }
  document.getElementById("refresh-select").addEventListener("change", e => {
    state.refreshMs = parseInt(e.target.value, 10);
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    if (window.__JANRI_LIVE_SERVER__ && state.refreshMs > 0) {
      state.timer = setInterval(pollLiveServer, state.refreshMs);
    }
  });

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeTab = btn.getAttribute("data-tab");
      renderAll();
    });
  });

  window.addEventListener("scroll", () => {
    document.getElementById("tooltip").style.display = "none";
  }, { passive: true });
}

(function init() {
  setupControls();
  if (Array.isArray(window.__JANRI_STATIC_RUNS__)) {
    for (const r of window.__JANRI_STATIC_RUNS__) {
      const run = ensureRun(r.id, r.name);
      for (const rec of (r.records || [])) ingestRecord(run, rec);
    }
    renderRunList();
    renderAll();
  } else if (window.__JANRI_LIVE_SERVER__) {
    pollLiveServer();
    state.timer = setInterval(pollLiveServer, state.refreshMs);
  }
})();
</script>
</body>
</html>
"##;
