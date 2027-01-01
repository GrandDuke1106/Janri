use super::{DecisionReview, ReviewFormat, ReviewReport};
use anyhow::Result;
use std::fmt::Write as _;

// ============================================================================
// 4. Report Renderers (`text`, `json`, `html`)
// ============================================================================

pub fn render_review_report(report: &ReviewReport, format: ReviewFormat) -> Result<String> {
    match format {
        ReviewFormat::Text => Ok(render_review_text(report)),
        ReviewFormat::Json => Ok(serde_json::to_string_pretty(report)?),
        ReviewFormat::Html => Ok(render_review_html(report)),
    }
}

pub fn render_review_text(report: &ReviewReport) -> String {
    let mut out = String::with_capacity(4096);
    let seat_desc = match report.reviewed_seat {
        Some(s) => {
            let name = report
                .player_names
                .get(s as usize)
                .map(String::as_str)
                .unwrap_or("Hero");
            format!("Seat {s} ({name})")
        }
        None => format!("All Known Seats ({})", report.player_names.join(", ")),
    };

    let _ = writeln!(
        out,
        "========================================================================"
    );
    let _ = writeln!(out, "  Janri Game Review Report");
    let _ = writeln!(
        out,
        "========================================================================"
    );
    let _ = writeln!(out, "  Source Format   : {}", report.source_format.as_str());
    let _ = writeln!(
        out,
        "  Ruleset         : {} (w = {:?})",
        report.ruleset_name, report.rank_weights
    );
    let _ = writeln!(out, "  Reviewed Target : {seat_desc}");
    let _ = writeln!(out, "  Kyokus Replayed : {}", report.total_kyokus);
    let _ = writeln!(
        out,
        "  Decisions       : {}",
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "------------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "  Rating Score    : {:6.2} / 100.0",
        report.summary.rating_score
    );
    let _ = writeln!(
        out,
        "  Top-1 Match     : {:6.2}% ({}/{})",
        report.summary.top1_match_rate * 100.0,
        report.summary.top1_matches,
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "  Top-2 Match     : {:6.2}% ({}/{})",
        report.summary.top2_match_rate * 100.0,
        report.summary.top2_matches,
        report.summary.total_decisions
    );
    let _ = writeln!(
        out,
        "  Mean EV Loss    : {:8.4} pt-equiv",
        report.summary.mean_ev_loss
    );
    let _ = writeln!(
        out,
        "  Severity Counts : Optimal={} | Inaccuracy={} | Mistake={} | Blunder={}",
        report.summary.optimal_count,
        report.summary.inaccuracy_count,
        report.summary.mistake_count,
        report.summary.blunder_count
    );
    let _ = writeln!(
        out,
        "------------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        "  {:<20} {:>9} {:>10} {:>12} {:>10}",
        "Kyoku", "Decisions", "Top-1 %", "Mean ΔEV", "Blunders"
    );
    for k in &report.kyokus {
        let rate = if k.decisions > 0 {
            (k.top1_matches as f64 / k.decisions as f64) * 100.0
        } else {
            100.0
        };
        let _ = writeln!(
            out,
            "  {:<20} {:>9} {:>9.1}% {:>12.4} {:>10}",
            k.kyoku_label, k.decisions, rate, k.mean_ev_loss, k.blunders
        );
    }

    let mut ranked_mistakes: Vec<&DecisionReview> = report.decisions.iter().collect();
    ranked_mistakes.sort_by(|a, b| b.ev_loss.total_cmp(&a.ev_loss));
    let top_n: Vec<&DecisionReview> = ranked_mistakes
        .into_iter()
        .filter(|d| !d.is_top1_match || d.ev_loss > 0.0)
        .take(10)
        .collect();

    if !top_n.is_empty() {
        let is_sanma = janri_core::RankWeights(report.rank_weights).is_sanma_weights();
        let active_opps = if is_sanma { 2 } else { 3 };
        let _ = writeln!(
            out,
            "------------------------------------------------------------------------"
        );
        let _ = writeln!(out, "  Top Key Divergences / Worst EV Losses:");
        for (rank_i, d) in top_n.iter().enumerate() {
            let max_wait = d
                .opp_wait_probs
                .iter()
                .take(active_opps)
                .flat_map(|row| row.iter().copied())
                .fold(0.0f32, f32::max);
            let _ = writeln!(
                out,
                "  #{:<2} [{}] {} T{} Seat {} | Hand: {} | Dora: {}",
                rank_i + 1,
                d.severity.as_str(),
                d.kyoku_label,
                d.turn,
                d.seat,
                d.hand_str,
                d.dora_indicators.join(",")
            );
            let _ = writeln!(
                out,
                "      Played : {:<22} (π={:5.1}%, Q={:+.4}) | ΔEV = {:.4}",
                d.player_action_label,
                d.player_prob * 100.0,
                d.player_q_value,
                d.ev_loss
            );
            let _ = writeln!(
                out,
                "      AI Top : {:<22} (π={:5.1}%, Q={:+.4}) | Peak Opp Wait = {:4.1}%",
                d.top_ai_action_label,
                d.top_ai_prob * 100.0,
                d.top_ai_q_value,
                max_wait * 100.0
            );
        }
    }
    let _ = writeln!(
        out,
        "========================================================================"
    );
    out
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render a self-contained dark-theme single-file interactive HTML review report.
pub fn render_review_html(report: &ReviewReport) -> String {
    const TILE_NAMES: [&str; 34] = [
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p",
        "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N",
        "P", "F", "C",
    ];
    const OPP_LABELS_4P: [&str; 3] = ["Shimocha (+1)", "Toimen (+2)", "Kamicha (+3)"];
    const OPP_LABELS_3P: [&str; 2] = ["Shimocha (+1)", "Kamicha (+2)"];
    let is_sanma = janri_core::RankWeights(report.rank_weights).is_sanma_weights();
    let opp_labels: &[&str] = if is_sanma {
        &OPP_LABELS_3P
    } else {
        &OPP_LABELS_4P
    };

    let mut html = String::with_capacity(32 * 1024 + report.decisions.len() * 2048);
    let seat_title = match report.reviewed_seat {
        Some(s) => {
            let name = report
                .player_names
                .get(s as usize)
                .map(String::as_str)
                .unwrap_or("Hero");
            format!("Seat {s} ({})", escape_html(name))
        }
        None => "All Known Seats".to_string(),
    };

    html.push_str(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Janri Mahjong Review Report</title>
<style>
:root {
  --bg: #0d1117;
  --panel: #161b22;
  --panel-alt: #1c222b;
  --border: #30363d;
  --text: #e6edf3;
  --muted: #8b949e;
  --accent: #58a6ff;
  --opt: #2ea043;
  --inac: #d29922;
  --mist: #db6d28;
  --blun: #f85149;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
  line-height: 1.45;
}
.container { max-width: 1240px; margin: 0 auto; }
header {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 20px 24px;
  margin-bottom: 18px;
}
h1 { margin: 0 0 6px 0; font-size: 22px; color: var(--accent); }
.subtitle { color: var(--muted); font-size: 13px; }
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin-top: 16px;
}
.metric-card {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.metric-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
.metric-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
.nav-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px;
}
.nav-btn {
  background: var(--panel-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 12px;
  font-size: 12px;
  cursor: pointer;
}
.nav-btn.active { border-color: var(--accent); background: #1f324d; color: #fff; }
.decision-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
  margin-bottom: 14px;
}
.dec-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 12px;
}
.badge {
  display: inline-block;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
}
.badge-Optimal { background: rgba(46,160,67,0.22); color: #56d364; border: 1px solid var(--opt); }
.badge-Inaccuracy { background: rgba(210,153,34,0.22); color: #e3b341; border: 1px solid var(--inac); }
.badge-Mistake { background: rgba(219,109,40,0.22); color: #ffa657; border: 1px solid var(--mist); }
.badge-Blunder { background: rgba(248,81,73,0.25); color: #ff7b72; border: 1px solid var(--blun); }
.hand-box {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 12px;
  font-size: 13px;
  margin-bottom: 12px;
}
.cand-row {
  display: grid;
  grid-template-columns: 185px 1fr 195px;
  align-items: center;
  gap: 10px;
  margin: 5px 0;
  font-size: 12px;
}
.bar-track {
  height: 16px;
  background: #0b0e14;
  border: 1px solid var(--border);
  border-radius: 4px;
  overflow: hidden;
}
.bar-fill { height: 100%; background: var(--accent); }
.bar-fill.played { background: #a371f7; }
.bar-fill.top-ai { background: #3fb950; }
.heatmap-wrap { margin-top: 12px; overflow-x: auto; }
.heatmap-table {
  border-collapse: collapse;
  width: 100%;
  font-size: 10px;
  text-align: center;
}
.heatmap-table th, .heatmap-table td {
  border: 1px solid #262c36;
  padding: 3px 2px;
  min-width: 24px;
}
.heatmap-table th { background: var(--panel-alt); color: var(--muted); }
</style>
</head>
<body>
<div class="container">
"#,
    );

    let _ = write!(
        html,
        r#"<header>
  <h1>Janri Quantitative Game Review</h1>
  <div class="subtitle">Format: <b>{}</b> &bull; Ruleset: <b>{}</b> &bull; Target: <b>{}</b> &bull; Kyokus: <b>{}</b></div>
  <div class="metrics-grid">
    <div class="metric-card"><div class="metric-label">Rating Score</div><div class="metric-val">{:.1} / 100</div></div>
    <div class="metric-card"><div class="metric-label">Top-1 Match Rate</div><div class="metric-val">{:.1}%</div></div>
    <div class="metric-card"><div class="metric-label">Top-2 Match Rate</div><div class="metric-val">{:.1}%</div></div>
    <div class="metric-card"><div class="metric-label">Mean EV Loss (ΔQ)</div><div class="metric-val">{:.4}</div></div>
    <div class="metric-card"><div class="metric-label">Inacc / Mistake / Blunder</div><div class="metric-val">{} / {} / {}</div></div>
  </div>
</header>
"#,
        escape_html(report.source_format.as_str()),
        escape_html(&report.ruleset_name),
        seat_title,
        report.total_kyokus,
        report.summary.rating_score,
        report.summary.top1_match_rate * 100.0,
        report.summary.top2_match_rate * 100.0,
        report.summary.mean_ev_loss,
        report.summary.inaccuracy_count,
        report.summary.mistake_count,
        report.summary.blunder_count,
    );

    // Interactive Kyoku + Severity Navigation Controls
    html.push_str(r#"<div class="nav-bar" id="kyoku-nav">"#);
    html.push_str(
        r#"<button class="nav-btn active" onclick="filterKyoku('all', this)">All Kyokus</button>"#,
    );
    for k in &report.kyokus {
        let _ = write!(
            html,
            r#"<button class="nav-btn" onclick="filterKyoku('k{}', this)">{} ({})</button>"#,
            k.kyoku_index,
            escape_html(&k.kyoku_label),
            k.decisions
        );
    }
    html.push_str(
        r#"<span style="flex:1"></span>
<button class="nav-btn active" onclick="filterSev('all', this)">All Moves</button>
<button class="nav-btn" onclick="filterSev('nonopt', this)">Inaccuracy+</button>
<button class="nav-btn" onclick="filterSev('blunder', this)">Mistake &amp; Blunder</button>
</div>
<div id="decisions-list">
"#,
    );

    for d in &report.decisions {
        let sev_str = d.severity.as_str();
        let ranks_str = if is_sanma {
            format!(
                "[{:.0}% / {:.0}% / {:.0}%]",
                d.rank_probs[0] * 100.0,
                d.rank_probs[1] * 100.0,
                d.rank_probs[2] * 100.0,
            )
        } else {
            format!(
                "[{:.0}% / {:.0}% / {:.0}% / {:.0}%]",
                d.rank_probs[0] * 100.0,
                d.rank_probs[1] * 100.0,
                d.rank_probs[2] * 100.0,
                d.rank_probs[3] * 100.0,
            )
        };
        let scores_str = if is_sanma {
            format!("{:?}", &d.scores[..3])
        } else {
            format!("{:?}", d.scores)
        };
        let _ = write!(
            html,
            r#"<div class="decision-card" data-kyoku="k{}" data-sev="{}">
  <div class="dec-header">
    <div><b>#{} &bull; {} &bull; Turn {} &bull; Seat {}</b> <span style="color:var(--muted)">({})</span></div>
    <div>
      <span style="margin-right:10px;font-size:12px;">V(s) = <b>{:+.3}</b> &bull; Ranks: {} &bull; ΔQ = <b>{:.4}</b></span>
      <span class="badge badge-{}">{}</span>
    </div>
  </div>
  <div class="hand-box">
    <b>Hand:</b> <code>{}</code> &nbsp;|&nbsp; <b>Dora Ind:</b> <code>{}</code> &nbsp;|&nbsp; <b>Scores:</b> <code>{}</code><br>
    <b>Played:</b> <code>{}</code> ({:.1}%) &nbsp;vs&nbsp; <b>AI Best:</b> <code>{}</code> ({:.1}%)
  </div>
  <div class="candidates">
"#,
            d.kyoku_index,
            sev_str,
            d.decision_index + 1,
            escape_html(&d.kyoku_label),
            d.turn,
            d.seat,
            escape_html(&d.phase_kind),
            d.expected_utility,
            ranks_str,
            d.ev_loss,
            sev_str,
            sev_str,
            escape_html(&d.hand_str),
            escape_html(&d.dora_indicators.join(", ")),
            scores_str,
            escape_html(&d.player_action_label),
            d.player_prob * 100.0,
            escape_html(&d.top_ai_action_label),
            d.top_ai_prob * 100.0,
        );

        // Show top-5 candidate actions + always include the played action if outside top 5
        for (c_idx, cand) in d.candidates.iter().enumerate() {
            let is_played = cand.action_id == d.player_action_id;
            let is_top = cand.action_id == d.top_ai_action_id;
            if c_idx >= 5 && !is_played {
                continue;
            }
            let bar_class = if is_top {
                "bar-fill top-ai"
            } else if is_played {
                "bar-fill played"
            } else {
                "bar-fill"
            };
            let tag = match (is_top, is_played) {
                (true, true) => " [AI + Played]",
                (true, false) => " [AI Best]",
                (false, true) => " [Played]",
                (false, false) => "",
            };
            let width_pct = (cand.prob * 100.0).clamp(0.5, 100.0);
            let _ = write!(
                html,
                r#"    <div class="cand-row">
      <div><code>{}{}</code></div>
      <div class="bar-track"><div class="{}" style="width:{:.1}%"></div></div>
      <div style="text-align:right;color:var(--muted)">π={:5.1}% | Q={:+.3} | Risk={:4.1}%</div>
    </div>
"#,
                escape_html(&cand.label),
                tag,
                bar_class,
                width_pct,
                cand.prob * 100.0,
                cand.q_value,
                cand.deal_in_risk * 100.0,
            );
        }
        html.push_str("  </div>\n");

        // 34-Tile Opponent Wait Danger Heatmap (`AuxHiddenHead` debiased probabilities)
        html.push_str(
            r#"  <div class="heatmap-wrap"><table class="heatmap-table"><thead><tr><th>Opponent Wait %</th>"#,
        );
        for tn in TILE_NAMES {
            let _ = write!(html, "<th>{tn}</th>");
        }
        html.push_str("</tr></thead><tbody>");
        for (opp_i, opp_name) in opp_labels.iter().enumerate() {
            let _ = write!(
                html,
                "<tr><th style=\"text-align:left;padding-left:6px\">{opp_name}</th>"
            );
            if let Some(row) = d.opp_wait_probs.get(opp_i) {
                for &p in row.iter() {
                    let pct = (p.clamp(0.0, 1.0) * 100.0).round() as u32;
                    let alpha = (p.clamp(0.0, 1.0) * 0.85).min(0.85);
                    let _ = write!(
                        html,
                        "<td style=\"background:rgba(248,81,73,{alpha:.2})\">{pct}</td>"
                    );
                }
            }
            html.push_str("</tr>");
        }
        html.push_str("</tbody></table></div>\n</div>\n");
    }

    html.push_str(
        r#"</div>
</div>
<script>
let activeKyoku = 'all';
let activeSev = 'all';
function applyFilters() {
  document.querySelectorAll('.decision-card').forEach(card => {
    const kMatch = (activeKyoku === 'all') || (card.dataset.kyoku === activeKyoku);
    const sev = card.dataset.sev;
    let sMatch = true;
    if (activeSev === 'nonopt') sMatch = (sev !== 'Optimal');
    if (activeSev === 'blunder') sMatch = (sev === 'Mistake' || sev === 'Blunder');
    card.style.display = (kMatch && sMatch) ? '' : 'none';
  });
}
function filterKyoku(k, btn) {
  activeKyoku = k;
  btn.parentElement.querySelectorAll('button[onclick^="filterKyoku"]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}
function filterSev(s, btn) {
  activeSev = s;
  btn.parentElement.querySelectorAll('button[onclick^="filterSev"]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilters();
}
</script>
</body>
</html>
"#,
    );
    html
}
