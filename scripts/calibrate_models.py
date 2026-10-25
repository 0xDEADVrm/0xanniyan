#!/usr/bin/env python3
"""Measure the optional AI models on LABELLED files and report real error counts.

This is the only thing that turns a model score into a claim you can defend. Input is a CSV with columns
`path,label[,kind]` where label is `fake` or `real` (kind is `audio` or `image`; guessed from the extension if absent).
Output: per-model confusion counts at the default thresholds, the best threshold found, and plain-language caveats.
Nothing is modified. The thresholds it suggests come from THIS sample only; with few files they are not reliable.

    python scripts/calibrate_models.py labels.csv --output calibration.md
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"}


def confusion(scores: list[tuple[float, bool]], threshold: float) -> dict:
    """scores: (score, is_fake). Positive = predicted fake when score >= threshold."""
    tp = sum(1 for s, f in scores if f and s >= threshold)
    fn = sum(1 for s, f in scores if f and s < threshold)
    fp = sum(1 for s, f in scores if not f and s >= threshold)
    tn = sum(1 for s, f in scores if not f and s < threshold)
    n = tp + fn + fp + tn
    return {"threshold": round(threshold, 4), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "accuracy": round((tp + tn) / n, 3) if n else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else None}


def best_threshold(scores: list[tuple[float, bool]]) -> dict | None:
    """Threshold with the fewest errors, preferring fewer false positives on ties (a false accusation costs more)."""
    if not scores or all(f for _, f in scores) or not any(f for _, f in scores):
        return None
    cands = sorted({s for s, _ in scores} | {0.5})
    best = min((confusion(scores, t) for t in cands), key=lambda c: (c["fp"] + c["fn"], c["fp"], abs(c["threshold"] - .5)))
    return best


def run(rows: list[dict], scorers: dict[str, dict]) -> dict:
    """scorers: kind -> {model_id: callable(path)->score}. Returns per-kind, per-model results."""
    out: dict = {}
    for kind, models in scorers.items():
        subset = [r for r in rows if r["kind"] == kind]
        for mid, fn in models.items():
            scored, failed = [], []
            for r in subset:
                try:
                    scored.append((float(fn(Path(r["path"]))), r["label"] == "fake"))
                except Exception as exc:  # report, never hide
                    failed.append({"path": r["path"], "error": f"{type(exc).__name__}: {str(exc)[:100]}"})
            out.setdefault(kind, {})[mid] = {
                "n_scored": len(scored), "n_failed": len(failed), "failed": failed,
                "n_fake": sum(1 for _, f in scored if f), "n_real": sum(1 for _, f in scored if not f),
                "default_thresholds_0.2_0.8": {"at_0.8": confusion(scored, .8), "at_0.2": confusion(scored, .2)},
                "best_threshold_on_this_sample": best_threshold(scored)}
    return out


def read_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            label = r["label"].strip().lower()
            if label not in ("fake", "real"):
                raise SystemExit(f"label must be fake or real, got {label!r} for {r['path']}")
            kind = (r.get("kind") or "").strip() or ("audio" if Path(r["path"]).suffix.lower() in AUDIO_EXT else "image")
            rows.append({"path": r["path"].strip(), "label": label, "kind": kind})
    return rows


def render(results: dict, rows: list[dict]) -> str:
    lines = ["# Model calibration on labelled files", "",
             f"Files: {len(rows)} ({sum(r['label'] == 'fake' for r in rows)} fake, "
             f"{sum(r['label'] == 'real' for r in rows)} real).", "",
             "**Read this first.** These are error counts on THIS sample only. A small or unrepresentative sample "
             "proves little; the suggested thresholds are not validated, and a model that scores well here can still "
             "fail on other recordings, devices, codecs or newer generators.", ""]
    for kind, models in results.items():
        for mid, r in models.items():
            lines += [f"## {kind}: {mid}", f"Scored {r['n_scored']} ({r['n_fake']} fake, {r['n_real']} real); "
                      f"failed {r['n_failed']}.", "", "| threshold | TP | FN | FP | TN | recall | false-positive rate |",
                      "|---|---|---|---|---|---|---|"]
            for c in (r["default_thresholds_0.2_0.8"]["at_0.8"], r["default_thresholds_0.2_0.8"]["at_0.2"],
                      r["best_threshold_on_this_sample"]):
                if c:
                    lines.append(f"| {c['threshold']} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | "
                                 f"{c['recall']} | {c['false_positive_rate']} |")
            for f in r["failed"][:10]:
                lines.append(f"- FAILED {f['path']}: {f['error']}")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels_csv", type=Path)
    ap.add_argument("--output", type=Path, default=Path("calibration.md"))
    a = ap.parse_args()
    from app.analyzers.ai_models import DEFAULT_IMAGE_MODEL, load_image_classifier, model_ids, synthetic_probability
    from app.analyzers.audio import (DEFAULT_MODEL_ID, SAMPLE_RATE, decode_audio, load_default_classifier)
    import numpy as np
    rows = read_rows(a.labels_csv)
    scorers: dict[str, dict] = {"audio": {}, "image": {}}
    for mid in model_ids("ECHOFORENSICS_AUDIO_MODELS", DEFAULT_MODEL_ID):
        try:
            clf = load_default_classifier(mid)
            def audio_score(p, clf=clf):
                x, _ = decode_audio(p)
                step = 5 * SAMPLE_RATE
                ws = [x[i:i + step] for i in range(0, len(x), step) if len(x[i:i + step]) >= step // 2][:12]
                return float(np.mean([synthetic_probability(clf(w)) for w in ws]))
            scorers["audio"][mid] = audio_score
        except Exception as exc:
            print(f"audio model {mid} unavailable: {exc}", file=sys.stderr)
    for mid in model_ids("ECHOFORENSICS_IMAGE_MODELS", DEFAULT_IMAGE_MODEL):
        try:
            clf = load_image_classifier(mid)
            scorers["image"][mid] = lambda p, clf=clf: synthetic_probability(clf(p))
        except Exception as exc:
            print(f"image model {mid} unavailable: {exc}", file=sys.stderr)
    results = run(rows, {k: v for k, v in scorers.items() if v})
    if not results:
        print("No model could be loaded; nothing was measured.", file=sys.stderr)
        return 2
    a.output.write_text(render(results, rows))
    a.output.with_suffix(".json").write_text(json.dumps(results, indent=2))
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
