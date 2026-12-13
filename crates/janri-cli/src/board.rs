//! Pure-Rust zero-dependency HTTP telemetry dashboard server (`janri board --logdir <DIR>`)
//! built strictly on `std::net::TcpListener` and `janri_train::render_dashboard_html`.
//!
//! Endpoints:
//! - `GET /` -> Self-contained zero-CDN interactive SVG/JS dashboard UI
//! - `GET /api/runs` -> Discovered experiment runs (`[{id, name, size}]`) under `logdir`
//! - `GET /api/metrics?run=<id>&offset=<byte_offset>` -> Incremental complete JSONL lines (`{next_offset, lines}`)

use anyhow::{Context, Result, bail};
use janri_train::{EmbeddedRunPayload, TelemetryRecord, render_dashboard_html};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Metadata for a single discovered `metrics.jsonl` run returned by `GET /api/runs`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredRunInfo {
    pub id: String,
    pub name: String,
    pub size: u64,
}

/// Incremental metrics response returned by `GET /api/metrics?run=<id>&offset=<byte_offset>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncrementalMetricsPayload {
    pub next_offset: u64,
    pub lines: Vec<String>,
}

/// Recursively discover all `metrics.jsonl` files under `logdir` (up to depth 6),
/// returning a deterministic sorted map `run_id -> metrics_jsonl_path`.
pub fn discover_metrics_runs(logdir: &Path) -> BTreeMap<String, PathBuf> {
    let mut out = BTreeMap::new();
    if logdir.is_file() {
        if logdir.file_name().and_then(|s| s.to_str()) == Some("metrics.jsonl") {
            let id = derive_run_display_name(logdir.parent().unwrap_or(logdir));
            out.insert(id, logdir.to_path_buf());
        }
        return out;
    }
    if !logdir.is_dir() {
        return out;
    }

    let direct = logdir.join("metrics.jsonl");
    if direct.is_file() {
        let id = derive_run_display_name(logdir);
        out.insert(id, direct);
    }

    scan_dir_recursive(logdir, logdir, 0, 6, &mut out);
    out
}

fn derive_run_display_name(dir: &Path) -> String {
    let raw = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("janri_run");
    raw.strip_suffix(".telemetry").unwrap_or(raw).to_string()
}

fn scan_dir_recursive(
    root: &Path,
    cur: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut BTreeMap<String, PathBuf>,
) {
    if depth >= max_depth {
        return;
    }
    let Ok(entries) = fs::read_dir(cur) else {
        return;
    };
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name == "target" {
            continue;
        }
        if p.is_dir() {
            let candidate = p.join("metrics.jsonl");
            if candidate.is_file() {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let clean_id = rel
                    .strip_suffix(".telemetry")
                    .unwrap_or(&rel)
                    .trim_matches('/')
                    .to_string();
                let key = if clean_id.is_empty() {
                    derive_run_display_name(&p)
                } else {
                    clean_id
                };
                out.insert(key, candidate);
            }
            dirs.push(p);
        }
    }
    dirs.sort();
    for d in dirs {
        scan_dir_recursive(root, &d, depth + 1, max_depth, out);
    }
}

/// Read complete newline-terminated JSONL lines starting at `offset` bytes.
///
/// Any trailing partial line without a terminating `\n` (e.g., mid-write by a concurrent trainer)
/// is safely excluded, keeping `next_offset` aligned strictly to the end of the last complete `\n`.
pub fn read_incremental_jsonl(path: &Path, offset: u64) -> Result<IncrementalMetricsPayload> {
    let mut file =
        File::open(path).with_context(|| format!("failed opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    let start = if offset <= file_len { offset } else { 0 };
    file.seek(SeekFrom::Start(start))?;

    let max_chunk = 8 * 1024 * 1024usize;
    let to_read = ((file_len - start) as usize).min(max_chunk);
    let mut buf = vec![0u8; to_read];
    file.read_exact(&mut buf)?;

    let valid_len = match buf.iter().rposition(|&b| b == b'\n') {
        Some(pos) => pos + 1,
        None => 0,
    };
    let slice = &buf[..valid_len];
    let text = String::from_utf8_lossy(slice);
    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    Ok(IncrementalMetricsPayload {
        next_offset: start + (valid_len as u64),
        lines,
    })
}

/// Bundle all discovered runs under `logdir` into a single multi-run offline `HTML` comparison file
/// (downsampling dense `Train` points to `<= 4,000` points per run while preserving all `Meta`, `Eval`, and `Event` records).
pub fn export_multi_run_static_html(logdir: &Path, output_html: &Path) -> Result<usize> {
    const MAX_EXPORT_TRAIN_POINTS: usize = 4_000;
    let runs = discover_metrics_runs(logdir);
    let mut payloads = Vec::with_capacity(runs.len());
    for (id, path) in &runs {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        let mut metas = Vec::new();
        let mut trains = Vec::new();
        let mut extras = Vec::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<TelemetryRecord>(trimmed) {
                match rec {
                    TelemetryRecord::Meta { .. } => metas.push(rec),
                    TelemetryRecord::Train { .. } => trains.push(rec),
                    TelemetryRecord::Eval { .. } | TelemetryRecord::Event { .. } => {
                        extras.push(rec)
                    }
                }
            }
        }
        let mut records = Vec::with_capacity(
            metas.len() + trains.len().min(MAX_EXPORT_TRAIN_POINTS) + extras.len(),
        );
        records.extend(metas);
        let n_tr = trains.len();
        if n_tr <= MAX_EXPORT_TRAIN_POINTS {
            records.extend(trains);
        } else {
            for k in 0..MAX_EXPORT_TRAIN_POINTS {
                let idx = k * (n_tr - 1) / (MAX_EXPORT_TRAIN_POINTS - 1);
                records.push(trains[idx].clone());
            }
        }
        records.extend(extras);
        payloads.push(EmbeddedRunPayload {
            id: id.clone(),
            name: id.clone(),
            records,
        });
    }

    let raw_json = serde_json::to_string(&payloads)?;
    let safe_json = raw_json.replace('<', "\\u003c");
    let html = render_dashboard_html(Some(&safe_json));
    if let Some(parent) = output_html.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(output_html, html.as_bytes())
        .with_context(|| format!("failed writing {}", output_html.display()))?;
    Ok(payloads.len())
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (
                    (bytes[i + 1] as char).to_digit(16),
                    (bytes[i + 2] as char).to_digit(16),
                ) {
                    out.push(((hi << 4) | lo) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_params(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        map.insert(k, v);
    }
    map
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn handle_client(mut stream: TcpStream, logdir: &Path, index_html: &str) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    // Drain request headers until blank line.
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr)?;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    if method != "GET" {
        return write_http_response(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            b"Method Not Allowed",
        );
    }

    let (path_part, query_part) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };

    match path_part {
        "/" | "/index.html" => write_http_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            index_html.as_bytes(),
        ),
        "/api/runs" => {
            let runs = discover_metrics_runs(logdir);
            let list: Vec<DiscoveredRunInfo> = runs
                .into_iter()
                .map(|(id, p)| {
                    let size = fs::metadata(&p).map_or(0, |m| m.len());
                    DiscoveredRunInfo {
                        name: id.clone(),
                        id,
                        size,
                    }
                })
                .collect();
            let json = serde_json::to_vec(&list)?;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                &json,
            )
        }
        "/api/metrics" => {
            let params = parse_query_params(query_part);
            let Some(run_id) = params.get("run") else {
                return write_http_response(
                    &mut stream,
                    "400 Bad Request",
                    "text/plain; charset=utf-8",
                    b"missing `run` query parameter",
                );
            };
            let offset: u64 = params
                .get("offset")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let runs = discover_metrics_runs(logdir);
            let Some(metrics_path) = runs.get(run_id) else {
                return write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "text/plain; charset=utf-8",
                    b"run not found",
                );
            };
            let payload = read_incremental_jsonl(metrics_path, offset)?;
            let json = serde_json::to_vec(&payload)?;
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json; charset=utf-8",
                &json,
            )
        }
        _ => write_http_response(
            &mut stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found",
        ),
    }
}

/// Serve `janri board` on an existing [`TcpListener`] until `stop_flag` becomes `true`.
pub fn serve_board_on_listener(
    listener: TcpListener,
    logdir: &Path,
    stop_flag: Option<Arc<AtomicBool>>,
) -> Result<()> {
    listener
        .set_nonblocking(true)
        .context("failed setting nonblocking mode on TcpListener")?;
    let index_html = render_dashboard_html(None);

    loop {
        if stop_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            break;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = handle_client(stream, logdir, &index_html);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                bail!("janri board accept error: {e}");
            }
        }
    }
    Ok(())
}

/// Bind `host:port` and serve the live `janri board` dashboard over `logdir`.
pub fn run_board_server(logdir: &Path, host: &str, port: u16) -> Result<()> {
    if !logdir.exists() {
        fs::create_dir_all(logdir)
            .with_context(|| format!("failed creating logdir {}", logdir.display()))?;
    }
    let addr = format!("{host}:{port}");
    let listener =
        TcpListener::bind(&addr).with_context(|| format!("failed to bind http://{addr}"))?;
    let runs = discover_metrics_runs(logdir);
    eprintln!(
        "[janri-board] serving {} (discovered {} run(s)) -> http://{}",
        logdir.display(),
        runs.len(),
        listener.local_addr()?
    );
    serve_board_on_listener(listener, logdir, None)
}
