//! Standalone 100,000-game Tenhou `.mjson` zero-error replay audit runner.

use anyhow::Result;
use janri_core::verify_tenhou_directory;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let root = PathBuf::from(args.next().unwrap_or_else(|| "data/tenhou".to_string()));
    let target_games: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let num_threads: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(8);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .stack_size(16 * 1024 * 1024)
        .build_global();

    println!(
        "[Janri Replay Audit] Scanning 4-player Phoenix Hanchan (00a9) logs in {} (target={} games)...",
        root.display(),
        target_games
    );
    let t0 = Instant::now();
    let report = verify_tenhou_directory(&root, target_games)?;
    let elapsed = t0.elapsed().as_secs_f64();

    println!("=== Janri Zero-Error Replay Verification Report ===");
    println!("Verified Complete Games : {}", report.games_verified);
    println!(
        "Skipped Mid-Disconnect  : {}",
        report.games_skipped_incomplete
    );
    println!("Total Kyokus Verified   : {}", report.total_kyokus);
    println!("Total Decisions Checked : {}", report.total_decisions);
    println!("Two-Step KanSelect Hits : {}", report.multi_kan_selects);
    println!(
        "Elapsed Wall Time       : {:.2} s ({:.0} games/s)",
        elapsed,
        report.games_verified as f64 / elapsed.max(1e-6)
    );
    println!("Rule / Score Mismatches : {}", report.errors.len());

    if !report.errors.is_empty() {
        for (i, err) in report.errors.iter().take(20).enumerate() {
            eprintln!("  [Error {:02}] {}", i + 1, err);
        }
        anyhow::bail!(
            "Replay audit failed with {} discrepancies",
            report.errors.len()
        );
    }

    Ok(())
}
