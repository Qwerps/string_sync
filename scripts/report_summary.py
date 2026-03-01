"""
report_summary.py — Print final dataset statistics after pipeline completion.

Outputs:
  • Total performances per instrument
  • Total MusicXML score files
  • Total paired (audio + score) samples
  • Alignment breakdown (verified / weak / score_only)
  • Estimated dataset size on disk (GB)
"""

import sys
import csv
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DATASET_ROOT, AUDIO_DIR, VIDEO_DIR, SCORES_DIR,
    METADATA_CSV, LOGS_DIR, INSTRUMENTS,
)

logging.basicConfig(
    filename=str(LOGS_DIR / "report_summary.log"),
    filemode="a",
    format="%(asctime)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def _dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _count_files(directory: Path, exts: tuple[str, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for instr in INSTRUMENTS:
        d = directory / instr
        if d.exists():
            counts[instr] = sum(1 for f in d.iterdir()
                                if f.is_file() and f.suffix.lower() in exts)
        else:
            counts[instr] = 0
    return counts


# ─────────────────────────────────────────────────────────────────────────────
def generate_report() -> dict:
    report: dict = {}

    # ── Audio counts ──────────────────────────────────────────────────────────
    audio_counts = _count_files(AUDIO_DIR, (".wav", ".flac", ".mp3"))
    report["audio_per_instrument"] = audio_counts
    report["total_audio"] = sum(audio_counts.values())

    # ── Video counts ──────────────────────────────────────────────────────────
    video_counts = _count_files(VIDEO_DIR, (".mp4", ".avi", ".mkv"))
    report["video_per_instrument"] = video_counts
    report["total_video"] = sum(video_counts.values())

    # ── Score counts ──────────────────────────────────────────────────────────
    score_counts = _count_files(SCORES_DIR, (".musicxml", ".xml"))
    report["scores_per_instrument"] = score_counts
    report["total_musicxml"] = sum(score_counts.values())

    # ── Metadata CSV parsing ──────────────────────────────────────────────────
    paired        = 0
    align_stats   = {"verified": 0, "weak": 0, "score_only": 0, "other": 0}
    perf_per_instr: dict[str, int] = {i: 0 for i in INSTRUMENTS}

    if METADATA_CSV.exists():
        with open(METADATA_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        for row in rows:
            instr  = row.get("instrument", "")
            audio  = row.get("audio_path", "")
            score  = row.get("score_path", "")
            status = row.get("alignment_status", "other")

            if instr in INSTRUMENTS and audio:
                perf_per_instr[instr] = perf_per_instr.get(instr, 0) + 1

            if audio and score:
                paired += 1

            if status in align_stats:
                align_stats[status] += 1
            else:
                align_stats["other"] += 1

    report["performances_per_instrument"] = perf_per_instr
    report["total_performances"]          = sum(perf_per_instr.values())
    report["total_paired_audio_score"]    = paired
    report["alignment_breakdown"]         = align_stats

    # ── Disk size ─────────────────────────────────────────────────────────────
    total_bytes = _dir_size_bytes(DATASET_ROOT)
    report["dataset_size_bytes"] = total_bytes
    report["dataset_size_gb"]    = round(total_bytes / (1024 ** 3), 4)

    return report


# ─────────────────────────────────────────────────────────────────────────────
def print_report(report: dict):
    sep = "─" * 58
    print(f"\n{'═'*58}")
    print("  StringSync — Dataset Summary Report")
    print(f"{'═'*58}")

    print("\n  🎻 Performances per instrument (audio files):")
    for instr, cnt in report.get("performances_per_instrument", {}).items():
        bar = "█" * min(cnt, 40)
        print(f"    {instr:12s}  {cnt:5d}  {bar}")
    print(f"    {'TOTAL':12s}  {report.get('total_performances', 0):5d}")

    print(f"\n  🎼 MusicXML score files per instrument:")
    for instr, cnt in report.get("scores_per_instrument", {}).items():
        print(f"    {instr:12s}  {cnt:5d}")
    print(f"    {'TOTAL':12s}  {report.get('total_musicxml', 0):5d}")

    print(f"\n  🎬 Video files per instrument:")
    for instr, cnt in report.get("video_per_instrument", {}).items():
        print(f"    {instr:12s}  {cnt:5d}")
    print(f"    {'TOTAL':12s}  {report.get('total_video', 0):5d}")

    print(f"\n  🔗 Paired audio + score samples: {report.get('total_paired_audio_score', 0)}")

    print(f"\n  📊 Alignment breakdown:")
    for status, cnt in report.get("alignment_breakdown", {}).items():
        print(f"    {status:12s}  {cnt:5d}")

    print(f"\n  💾 Dataset size on disk: {report.get('dataset_size_gb', 0):.4f} GB")
    print(f"{'═'*58}\n")


# ─────────────────────────────────────────────────────────────────────────────
def run() -> dict:
    report = generate_report()
    print_report(report)

    out = LOGS_DIR / "dataset_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Report saved → %s", out)
    return report


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run()
