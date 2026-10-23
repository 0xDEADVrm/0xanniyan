"""Evaluate the CCTV analyzer on the controlled fixtures and record the real outcomes.

Usage (from the project root):
    python scripts/evaluate_cctv.py                   # table to stdout
    python scripts/evaluate_cctv.py --output docs/cctv_results.md --json docs/cctv_results.json

Fixtures are regenerated into a temporary directory, so the numbers always come
from the current code. The exit status is 1 if any controlled case is missed or
falsely flagged, so this can gate a release.

IMPORTANT: these are synthetic 60-frame clips with a single moving rectangle. A
perfect table here shows the checks behave as designed on controlled input. It
does not measure performance on real CCTV footage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.analyzers.video import VideoForensicsAnalyzer, tesseract_command  # noqa: E402

SUSPICIOUS = {"suspicious_indicator", "inconsistency"}

# truth: what was done to the clip.  expect: categories that must appear.
# forbid_status: statuses that must NOT appear (false-positive guard).
CASES = [
    dict(id="CCTV-00", clip="BASE", truth="none (clean control)", expect=[], pattern=None),
    dict(id="CCTV-01", clip="DUPLICATE-FRAME", truth="frame 30 repeated as frame 31",
         expect=[("duplicate_frame", "frame_indices", 31)],
         corroborate=("timestamp_second_frame_count", 31)),
    dict(id="CCTV-02", clip="REMOVED-FRAME", truth="original frame 30 removed (gap between frames 29|30)",
         expect=[("motion_discontinuity", "frame_pair", [29, 30])],
         corroborate=("timestamp_second_frame_count", 30)),
    dict(id="CCTV-03", clip="TIMESTAMP-JUMP", truth="burned-in clock jumps +8 s at frame 30, frames continuous",
         expect=[("timestamp_discontinuity", "frame_pair", [29, 30])], corroborate=None),
    dict(id="CCTV-N1", clip="NOISY-BASE", truth="none (noisy clean control)", expect=[],
         pattern="periodic_motion_pattern"),
    dict(id="CCTV-N2", clip="NOISY-DUPLICATE-FRAME", truth="frame 30 repeated as frame 31, sensor noise",
         expect=[("duplicate_frame", "frame_indices", 31)], corroborate=("timestamp_second_frame_count", 31)),
    dict(id="CCTV-N3", clip="NOISY-REMOVED-FRAME", truth="original frame 30 removed, sensor noise",
         expect=[("motion_discontinuity", "frame_pair", [29, 30])],
         corroborate=("timestamp_second_frame_count", 30), pattern="periodic_motion_pattern"),
    dict(id="FP-02", clip="ENCODED-CONTROL", truth="legitimate 10 fps -> 7 fps conversion (no edit)",
         expect=[], pattern="frame_rate_irregularity_pattern"),
    dict(id="FP-03", clip="STATIC-CONTROL", truth="legitimate static scene, identical frames expected",
         expect=[], pattern="static_scene_limited_analysis"),
]


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_controlled_evidence", ROOT / "scripts" / "generate_controlled_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locate(findings, category, key, value):
    for f in findings:
        if f.category == category:
            loc = f.location.get(key)
            if loc == value or (isinstance(loc, list) and not isinstance(value, list) and value in loc):
                return f
    return None


def evaluate(video_dir: Path, artifact_dir: Path):
    analyzer = VideoForensicsAnalyzer(artifact_dir=artifact_dir)
    rows, details = [], {}
    for case in CASES:
        path = video_dir / f"CCTV-{case['clip']}.mp4"
        if not path.is_file():
            rows.append({**case, "outcome": "NOT RUN (fixture missing: install FFmpeg?)"})
            continue
        findings = analyzer.analyze(f"EVD-{case['clip']}", path)
        metrics = json.loads((artifact_dir / findings[0].location["artifact_id"]).read_text()) \
            if findings and "artifact_id" in findings[0].location else {}
        flagged = [f for f in findings if f.status in SUSPICIOUS]
        row = dict(case)
        row["frames"] = metrics.get("decoded_frames")
        row["fps"] = metrics.get("video", {}).get("fps")
        row["ocr"] = ", ".join(f"{t['frame']}:{t['timestamp'][-8:]}"
                               for t in metrics.get("timestamp_transitions", [])) or metrics.get("ocr_state", "")
        row["flagged"] = [f"{f.category} {f.location.get('frame_pair') or f.location.get('frame_indices') or f.location.get('frame_range')}"
                          for f in flagged]
        if case["expect"]:
            hits = [locate(findings, c, k, v) for c, k, v in case["expect"]]
            row["detected"] = all(hits)
            extra = [f for f in flagged if not any(f is h for h in hits)]
            corr = case.get("corroborate")
            row["corroborated"] = None
            if corr:
                cat, frame = corr
                row["corroborated"] = any(
                    f.category == cat and f.location["frame_range"][0] <= frame <= f.location["frame_range"][1]
                    for f in findings)
            row["extra_flags"] = [f"{f.category}" for f in extra if f.category != (corr or (None,))[0]]
            row["outcome"] = "DETECTED" if row["detected"] else "MISSED"
            if row["extra_flags"]:
                row["outcome"] += " + unexpected flag(s)"
        else:
            row["pattern_reported"] = (case.get("pattern") in [f.category for f in findings]) if case.get("pattern") else None
            row["outcome"] = "FALSE POSITIVE" if flagged else "CORRECTLY NOT FLAGGED"
        rows.append(row)
        details[case["id"]] = [f.category + ":" + f.status for f in findings]
    return rows, details


def noise_sweep(generator, workdir: Path):
    """Detection vs sensor noise, pixel checks only (OCR off for speed)."""
    import cv2
    analyzer = VideoForensicsAnalyzer(artifact_dir=workdir / "sweep_art", enable_ocr=False)
    ocr_analyzer = VideoForensicsAnalyzer(artifact_dir=workdir / "sweep_art_ocr")
    results = []
    for sigma in (0, 2, 4, 8, 16, 24):
        frames = [generator.render_cctv_frame(n, n // 10, noise=sigma or None) for n in range(60)]
        variants = {
            "clean": frames,
            "duplicate": frames[:31] + [frames[30].copy()] + frames[31:],
            "removed": frames[:30] + frames[31:],
        }
        row = {"sigma": sigma}
        for name, fr in variants.items():
            path = workdir / f"sweep_{sigma}_{name}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
            for frame in fr:
                writer.write(frame)
            writer.release()
            findings = analyzer.analyze(f"SWEEP-{sigma}-{name}", path)
            if name == "clean":
                row[name] = "flagged!" if any(f.status in SUSPICIOUS for f in findings) else "not flagged"
            elif name == "duplicate":
                row[name] = "detected" if locate(findings, "duplicate_frame", "frame_indices", 31) else "MISSED"
            else:
                row[name] = "detected" if locate(findings, "motion_discontinuity", "frame_pair", [29, 30]) else "MISSED"
            if name in ("clean", "removed"):  # the timestamp-second check needs OCR to read the overlay
                ocr_findings = ocr_analyzer.analyze(f"SWEEPOCR-{sigma}-{name}", path)
                if name == "clean":
                    row["clean_ocr"] = "flagged!" if any(f.status in SUSPICIOUS for f in ocr_findings) else "not flagged"
                else:
                    row["removed_ocr"] = ("detected" if any(f.category == "timestamp_second_frame_count"
                                                            for f in ocr_findings)
                                          else "MISSED (" + ", ".join(sorted({f.category for f in ocr_findings})) + ")")
        results.append(row)
    return results


def render_markdown(rows, sweep):
    out = ["# CCTV analyzer: measured results on controlled fixtures", "",
           "Generated by `scripts/evaluate_cctv.py`. Synthetic 60-frame clips; **not** a measure of real-CCTV "
           "performance.", "",
           "| Case | Clip | What was done | Frames | OCR transitions (frame:time) | Outcome | Flags raised | Corroborated by timestamp count |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| {id} | {clip} | {truth} | {frames} | {ocr} | **{outcome}** | {flags} | {corr} |".format(
            id=r["id"], clip=r["clip"], truth=r["truth"], frames=r.get("frames", "-"), ocr=r.get("ocr", "-"),
            outcome=r["outcome"], flags="; ".join(r.get("flagged", [])) or "none",
            corr={True: "yes", False: "no", None: "n/a"}[r.get("corroborated")]))
    detections = [r for r in rows if r.get("expect")]
    controls = [r for r in rows if not r.get("expect")]
    hit = sum(1 for r in detections if r["outcome"].startswith("DETECTED"))
    clean = sum(1 for r in controls if r["outcome"] == "CORRECTLY NOT FLAGGED")
    out += ["", f"**Edited clips detected and localised:** {hit}/{len(detections)}  ",
            f"**Controls not flagged as suspicious:** {clean}/{len(controls)}", ""]
    out += ["## Sensitivity to sensor noise", "",
            "Pixel columns use the motion/duplicate checks only (OCR off). The `+ OCR` columns run the full "
            "analyzer; 'Removed + OCR' counts only the timestamp-second frame-count check.", "",
            "| Noise std-dev (8-bit levels) | Clean | Duplicate | Removed | Clean + OCR | Removed + OCR |",
            "|---|---|---|---|---|---|"]
    for r in sweep:
        out.append(f"| {r['sigma']} | {r['clean']} | {r['duplicate']} | {r['removed']} | "
                   f"{r.get('clean_ocr', '-')} | {r.get('removed_ocr', '-')} |")
    out += ["", "## Known limitations", "",
            "- Thresholds were chosen by measuring these fixtures; they are not calibrated on real footage.",
            "- A real edit that falls exactly on the encoder's keyframe grid would be classified as periodic.",
            "- A pervasive frame-rate irregularity masks localised motion checks (reported as masked).",
            "- Corrupted but decodable streams can look like edits to every check here.",
            "- Timestamp checks have one-second resolution and depend on OCR reading the overlay correctly.",
            "- A burned-in clock jump shows the clock and the frames disagree, not which one is wrong.", ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--json")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args()
    if tesseract_command() is None:
        print("WARNING: Tesseract not found; timestamp checks will not run and results will differ.",
              file=sys.stderr)
    generator = load_generator()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        generator.OUT = tmp / "clips"
        generator.OUT.mkdir()
        generator.make_video()
        rows, details = evaluate(generator.OUT, tmp / "artifacts")
        sweep = [] if args.skip_sweep else noise_sweep(generator, tmp)
    text = render_markdown(rows, sweep)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"cases": rows, "findings": details, "noise_sweep": sweep},
                                              indent=2, default=str), encoding="utf-8")
    bad = [r for r in rows if r["outcome"].startswith(("MISSED", "FALSE", "NOT RUN")) or "unexpected" in r["outcome"]]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
