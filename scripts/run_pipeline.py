"""
run_pipeline.py — Master orchestration script for the StringSync dataset pipeline.

Execution order:
  1. download_urmp       — Download + organise URMP string-instrument stems
  2. download_maestro    — Fetch MAESTRO manifest (structure reference only)
  3. download_musicxml   — Collect public-domain MusicXML scores
  4. generate_metadata   — Build performance_metadata.csv
  5. align_scores        — Match audio ↔ MusicXML and set alignment_status
  6. quality_filter      — Remove sub-standard recordings
  7. report_summary      — Print / save final dataset statistics

Usage:
    python scripts/run_pipeline.py [--skip-urmp] [--skip-maestro]
                                   [--skip-musicxml] [--no-filter]

Flags:
    --skip-urmp       Skip URMP download (useful if already downloaded)
    --skip-maestro    Skip MAESTRO manifest fetch
    --skip-musicxml   Skip MusicXML score collection
    --no-filter       Skip quality filtering step
"""

import sys
import time
import argparse
import logging
from pathlib import Path

# ── Ensure scripts/ is on the path ────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import LOGS_DIR, DATASET_ROOT

LOGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOGS_DIR / "pipeline.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    level=logging.INFO,
)
root_log = logging.getLogger("pipeline")
console  = logging.StreamHandler()
console.setLevel(logging.INFO)
root_log.addHandler(console)


# ─────────────────────────────────────────────────────────────────────────────
def _step(name: str, fn, *args, **kwargs):
    """Run a pipeline step, log timing, return result."""
    root_log.info("━━━ STEP: %s ━━━", name)
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        root_log.info("✓  %s completed in %.1fs", name, elapsed)
        return result
    except Exception as exc:
        root_log.error("✗  %s FAILED: %s", name, exc, exc_info=True)
        return None


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="StringSync dataset acquisition pipeline"
    )
    parser.add_argument("--skip-urmp",      action="store_true",
                        help="Skip URMP download")
    parser.add_argument("--skip-maestro",   action="store_true",
                        help="Skip MAESTRO manifest fetch")
    parser.add_argument("--skip-musicxml",  action="store_true",
                        help="Skip MusicXML score download")
    parser.add_argument("--no-filter",      action="store_true",
                        help="Skip quality filtering")
    args = parser.parse_args()

    root_log.info("╔══════════════════════════════════════╗")
    root_log.info("║  StringSync — Dataset Pipeline START  ║")
    root_log.info("╚══════════════════════════════════════╝")
    root_log.info("Dataset root: %s", DATASET_ROOT)

    # ── Step 1: URMP ─────────────────────────────────────────────────────────
    if not args.skip_urmp:
        import download_urmp
        urmp_counts = _step("download_urmp", download_urmp.run)
        if urmp_counts:
            root_log.info("URMP audio counts: %s", urmp_counts)
    else:
        root_log.info("Skipping URMP download (--skip-urmp)")

    # ── Step 2: MAESTRO manifest ──────────────────────────────────────────────
    if not args.skip_maestro:
        import download_maestro
        _step("download_maestro", download_maestro.run)
    else:
        root_log.info("Skipping MAESTRO (--skip-maestro)")

    # ── Step 3: MusicXML scores ───────────────────────────────────────────────
    if not args.skip_musicxml:
        import download_musicxml
        xml_records = _step("download_musicxml", download_musicxml.run)
        if xml_records:
            root_log.info("MusicXML files fetched: %d", len(xml_records))
    else:
        root_log.info("Skipping MusicXML download (--skip-musicxml)")

    # ── Step 4: Generate metadata ─────────────────────────────────────────────
    import generate_metadata
    csv_path = _step("generate_metadata", generate_metadata.run)
    if csv_path:
        root_log.info("Metadata CSV: %s", csv_path)

    # ── Step 5: Align scores ──────────────────────────────────────────────────
    import align_scores
    align_stats = _step("align_scores", align_scores.run_alignment)
    if align_stats:
        root_log.info("Alignment stats: %s", align_stats)

    # ── Step 6: Quality filter ────────────────────────────────────────────────
    if not args.no_filter:
        import quality_filter
        filter_stats = _step("quality_filter", quality_filter.run)
        if filter_stats:
            root_log.info("Filter stats: %s", filter_stats)
    else:
        root_log.info("Skipping quality filter (--no-filter)")

    # ── Step 7: Summary report ────────────────────────────────────────────────
    import report_summary
    _step("report_summary", report_summary.run)

    root_log.info("Pipeline COMPLETE.")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
