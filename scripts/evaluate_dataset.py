"""Inventory and evaluate a folder of evidence files (e.g. the hackathon dataset). READ-ONLY on the dataset.

    python scripts/evaluate_dataset.py /path/to/dataset --output report_dir

For every file it records size, SHA-256, the type detected from the file's bytes, whether the file extension
matches that content, and what the existing analyzers say (images: EXIF + ELA; video: frame continuity and
burned-in clock). Audio and documents are inventoried only: audio gets a signal check plus an optional uncalibrated model score, and the report
says so rather than guessing. Nothing in the dataset is modified or copied.

Outputs: report.md (human readable), report.json (full findings), inventory.csv.
This script reports what the analyzers observe. It does not know the dataset's ground truth; compare the
findings with the organisers' description files yourself, and treat a mismatch either way as a result to report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.analyzers.audio import AudioForensicsAnalyzer  # noqa: E402
from app.analyzers.image import ImageForensicsAnalyzer, _get_exif  # noqa: E402
from app.analyzers.video import VideoForensicsAnalyzer, tesseract_command  # noqa: E402
from app.mediatype import detect, extension_finding, extension_matches  # noqa: E402

EXIF_FIELDS = ("Make", "Model", "Software", "DateTimeOriginal", "DateTime", "DateTimeDigitized", "Artist",
               "Copyright", "ImageDescription")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: Path) -> dict:
    """Container/codec/duration via ffprobe when available (informational only)."""
    if shutil.which("ffprobe") is None:
        return {}
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "format=format_name,duration:stream=codec_type,codec_name,width,height,r_frame_rate",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=30).stdout
        return json.loads(out or "{}")
    except Exception:
        return {}


def evaluate(dataset: Path, out_dir: Path, *, max_video_mb: float, use_model: bool = True) -> list[dict]:
    files = sorted(p for p in dataset.rglob("*") if p.is_file())
    work = Path(tempfile.mkdtemp(prefix="echo-eval-"))
    image_an = ImageForensicsAnalyzer(artifact_dir=work / "img")
    video_an = VideoForensicsAnalyzer(artifact_dir=work / "vid")
    audio_an = AudioForensicsAnalyzer(use_model=use_model)
    rows = []
    for i, path in enumerate(files, 1):
        rel = str(path.relative_to(dataset))
        eid = f"EVAL-{i:03d}"
        det = detect(path)
        row = {"file": rel, "size_bytes": path.stat().st_size, "sha256": sha256(path), "declared_ext": path.suffix.lower(),
               "detected": det["label"], "kind": det["kind"], "extension_matches": extension_matches(path.name, det),
               "findings": [], "notes": [], "seconds": 0.0}
        t0 = time.time()
        mismatch = extension_finding(eid, path.name, det)
        if mismatch:
            row["findings"].append(mismatch.model_dump(mode="json"))
        try:
            if det["kind"] == "image":
                row["exif"] = {k: v for k, v in _get_exif(path).items() if k in EXIF_FIELDS}
                row["findings"] += [f.model_dump(mode="json") for f in image_an.analyze(eid, path)]
            elif det["kind"] == "video":
                row["probe"] = probe(path)
                if path.stat().st_size > max_video_mb * 1024 * 1024:
                    row["notes"].append(f"video larger than {max_video_mb:g} MB: not analysed (raise --max-video-mb)")
                else:
                    row["findings"] += [f.model_dump(mode="json") for f in video_an.analyze(eid, path)]
            elif det["kind"] == "audio":
                row["probe"] = probe(path)
                row["findings"] += [f.model_dump(mode="json") for f in audio_an.analyze(eid, path)]
            else:
                row["notes"].append(f"{det['label']}: inventoried and hashed only")
        except Exception as exc:  # one bad file must not stop the run
            row["notes"].append(f"analysis error: {type(exc).__name__}: {exc}")
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"[{i}/{len(files)}] {rel}: {det['label']}"
              + ("  EXTENSION MISMATCH" if row["extension_matches"] is False else "")
              + f"  ({len(row['findings'])} findings, {row['seconds']}s)", flush=True)
    return rows


def summarise(row: dict) -> str:
    if not row["findings"]:
        return "; ".join(row["notes"]) or "-"
    counts: dict[str, int] = {}
    for f in row["findings"]:
        key = f"{f['category']}:{f['status']}"
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{k}" + (f" x{v}" if v > 1 else "") for k, v in counts.items())


def write_reports(rows: list[dict], out_dir: Path, dataset: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    with (out_dir / "inventory.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "size_bytes", "sha256", "declared_ext", "detected", "extension_matches", "findings"])
        for r in rows:
            w.writerow([r["file"], r["size_bytes"], r["sha256"], r["declared_ext"], r["detected"],
                        r["extension_matches"], summarise(r)])
    mism = [r for r in rows if r["extension_matches"] is False]
    lines = ["# Dataset evaluation report", "",
             f"Dataset folder: `{dataset}` ({len(rows)} files, "
             f"{sum(r['size_bytes'] for r in rows) / 1024 / 1024:.1f} MB). Read-only; nothing was modified.", "",
             "Findings are what the analyzers observed. They are not compared with any ground truth here. "
             f"Timestamp OCR: {'available' if tesseract_command() else 'NOT available (Tesseract missing)'}.", "",
             f"**Extension mismatches: {len(mism)}**" + (": " + ", ".join(f"`{r['file']}` is {r['detected']}"
                                                                            for r in mism) if mism else ""), "",
             "| File | Size | SHA-256 | Declared | Detected from content | Ext. OK | Analyzer output / notes |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ok = {True: "yes", False: "**NO**", None: "n/a"}[r["extension_matches"]]
        lines.append(f"| {r['file']} | {r['size_bytes'] / 1024:.0f} KB | `{r['sha256'][:12]}` | {r['declared_ext'] or '-'} | "
                     f"{r['detected']} | {ok} | {summarise(r)} |")
    exif_rows = [r for r in rows if r.get("exif")]
    if exif_rows:
        lines += ["", "## Image metadata read from the files", "", "| File | " + " | ".join(EXIF_FIELDS) + " |",
                  "|---|" + "---|" * len(EXIF_FIELDS)]
        for r in exif_rows:
            lines.append(f"| {r['file']} | " + " | ".join(str(r["exif"].get(k, "")) for k in EXIF_FIELDS) + " |")
    lines += ["", "## Reading this report honestly", "",
              "- A finding is an observation to investigate. None of these is a verdict of tampering.",
              "- Audio: a digital-silence check, plus a pretrained model score only if the optional AI packages were installed. A model score is uncalibrated and is not a verdict; check the audio rows' findings for 'model unavailable'.",
              "- Compare each file's result with the organisers' description sheets before drawing conclusions, and "
              "report both detections and misses."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--output", type=Path, default=Path("dataset_report"))
    ap.add_argument("--max-video-mb", type=float, default=150.0)
    ap.add_argument("--no-model", action="store_true", help="skip the optional AI voice model")
    args = ap.parse_args()
    if not args.dataset.is_dir():
        sys.exit(f"Not a folder: {args.dataset}")
    rows = evaluate(args.dataset, args.output, max_video_mb=args.max_video_mb, use_model=not args.no_model)
    write_reports(rows, args.output, args.dataset)
    print(f"\nWrote {args.output}/report.md, report.json, inventory.csv")


if __name__ == "__main__":
    main()
