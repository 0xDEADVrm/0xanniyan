"""Build correlation Observations from actual analyzer output and evidence files.

Nothing here accepts typed-in times. Video clock observations come from the hash-verified
frame-metrics artifact written by VideoForensicsAnalyzer; image observations come from the EXIF of
the actual file. If an artifact is missing, altered, or unreadable the extractor returns an
ObservationUnavailable with the reason (the correlation then reports not_comparable).
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path

from app.analyzers.image import _get_exif, _parse_dt
from app.correlation import ClockSpec, Interval, Observation, ObservationUnavailable
from app.schemas import Finding

PLACEHOLDER_DATE = date(2000, 1, 1)  # parse_timestamp uses this when the overlay shows time only


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_ref(findings: list[Finding]) -> dict | None:
    for f in findings:
        if "artifact_id" in f.location and "artifact_sha256" in f.location:
            return {"artifact_id": f.location["artifact_id"], "sha256": f.location["artifact_sha256"]}
    return None


def video_clock_observation(evidence_id: str, findings: list[Finding], artifact_dir: Path, clock: ClockSpec, *,
                            assumed_date: date | None = None, tolerance_s: float = 0.5
                            ) -> Observation | ObservationUnavailable:
    """Clock-time intervals covered by a clip's burned-in clock, with jumps reported as gaps."""
    kind = "video_overlay_clock"
    related = [f.finding_id for f in findings if f.category.startswith("timestamp") or
               f.category == "frame_continuity_checks"]
    ref = _artifact_ref(findings)
    if ref is None:
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason="the video analysis produced no frame-metrics artifact")
    path = Path(artifact_dir) / ref["artifact_id"]
    if not path.is_file():
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason=f"frame-metrics artifact {ref['artifact_id']} is missing")
    actual = sha256_file(path)
    if actual != ref["sha256"]:
        return ObservationUnavailable(
            evidence_id=evidence_id, kind=kind, source_findings=related,
            reason=f"frame-metrics artifact {ref['artifact_id']} no longer matches its recorded SHA-256 "
                   f"(recorded {ref['sha256'][:12]}..., now {actual[:12]}...); it was changed after analysis")
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason="frame-metrics artifact could not be parsed")
    if metrics.get("ocr_capped_at_frame") is not None:
        return ObservationUnavailable(
            evidence_id=evidence_id, kind=kind, source_findings=related,
            reason=f"the burned-in clock was read only up to frame {metrics['ocr_capped_at_frame']} (OCR call limit), "
                   "so the clip's full time span is unknown")
    transitions = metrics.get("timestamp_transitions") or []
    segments = metrics.get("timestamp_segments")
    if len(transitions) < 3 or not segments:
        why = next((f.observations[0] for f in findings if f.category.startswith("timestamp_ocr")), None)
        return ObservationUnavailable(
            evidence_id=evidence_id, kind=kind, source_findings=related,
            reason="the burned-in clock was not read reliably enough to give a time span"
                   + (f" ({why})" if why else f" (OCR state: {metrics.get('ocr_state')})"))
    values = [(t["frame"], datetime.fromisoformat(t["timestamp"])) for t in transitions]
    if all(v.date() == PLACEHOLDER_DATE for _, v in values):
        if assumed_date is None:
            return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                          reason="the overlay shows a time without a date and no date was supplied")
        values = [(f, datetime.combine(assumed_date, v.time())) for f, v in values]
        date_note = f"Overlay shows time only; date {assumed_date} was supplied by the case record."
    else:
        date_note = None
    baseline = float(metrics.get("baseline_frames_per_timestamp_second") or 0.0)
    last_frame = int(metrics.get("decoded_frames", values[-1][0] + 1)) - 1

    # Split into continuous runs wherever a segment's clock step disagrees with its frame count.
    runs: list[list[tuple[int, datetime]]] = [[values[0]]]
    for (f0, t0), (f1, t1) in zip(values, values[1:]):
        step = (t1 - t0).total_seconds()
        expected = (f1 - f0) / baseline if baseline > 0 else step
        if step <= 0 or abs(step - expected) > tolerance_s:
            runs.append([(f1, t1)])
        else:
            runs[-1].append((f1, t1))
    one = timedelta(seconds=1)  # a displayed second t covers [t, t+1)
    intervals = [Interval(start=r[0][1], end=r[-1][1] + one) for r in runs]
    gaps, notes = [], []
    for a, b in zip(intervals, intervals[1:]):
        if b.start > a.end:
            gaps.append(Interval(start=a.end, end=b.start))
        else:
            notes.append(f"The overlay clock moves backwards or overlaps at {b.start.isoformat()}.")
    frame_map = []
    for idx, r in enumerate(runs):
        nxt = runs[idx + 1][0][0] - 1 if idx + 1 < len(runs) else last_frame
        frame_map.append({"clock_start": intervals[idx].start.isoformat(), "clock_end": intervals[idx].end.isoformat(),
                          "frames": [r[0][0], nxt]})
    if len(runs) > 1:
        notes.append(f"The overlay clock is discontinuous: {len(runs)} continuous runs separated by "
                     f"{len(gaps)} clock gap(s).")
    low, miss = metrics.get("ocr_low_confidence_reads", 0), metrics.get("ocr_isolated_misreads_excluded", 0)
    if low or miss:
        notes.append(f"{low} low-confidence and {miss} isolated inconsistent OCR read(s) were excluded.")
    if date_note:
        notes.append(date_note)
    return Observation(
        observation_id=f"OBS-{evidence_id}-clock", evidence_id=evidence_id, kind=kind, clock=clock,
        intervals=intervals, gaps=gaps, resolution_s=1.0, source_findings=related,
        source_artifact={**ref, "hash_verified": True},
        method="Tesseract OCR of the burned-in clock, one-second resolution; read from the SHA-256-verified "
               "frame-metrics artifact",
        notes=notes, limitations=["The burned-in clock is rendered text and may not match true time; OCR can misread."],
        detail={"frame_map": frame_map, "baseline_frames_per_second": baseline})


def image_exif_observation(evidence_id: str, path: Path, clock: ClockSpec, *, findings: list[Finding] | None = None,
                           field: str = "DateTimeOriginal") -> Observation | ObservationUnavailable:
    """Capture time recorded in the photo's EXIF (one-second resolution, no time zone in the tag)."""
    kind = "image_exif_" + "".join("_" + c.lower() if c.isupper() else c for c in field).lstrip("_")
    related = [f.finding_id for f in (findings or []) if f.category.startswith("exif") or "timestamp" in f.category]
    try:
        exif = _get_exif(Path(path))
    except Exception as exc:  # unreadable/unsupported image
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason=f"the image could not be read ({type(exc).__name__})")
    raw = exif.get(field)
    if not raw:
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason=f"the image carries no EXIF {field}")
    when = _parse_dt(raw)
    if when is None:
        return ObservationUnavailable(evidence_id=evidence_id, kind=kind, source_findings=related,
                                      reason=f"EXIF {field} '{raw}' is not in the expected YYYY:MM:DD HH:MM:SS form")
    notes = [f"EXIF {field} is '{raw}'; the tag has no time-zone, so the clock offset comes from the case record."]
    other = {k: v for k, v in exif.items() if k.startswith("DateTime") and k != field and v != raw}
    if other:
        notes.append("Other EXIF dates differ from the one used: " + ", ".join(f"{k}={v}" for k, v in other.items()))
    return Observation(
        observation_id=f"OBS-{evidence_id}-exif", evidence_id=evidence_id, kind=kind, clock=clock,
        intervals=[Interval(start=when, end=when + timedelta(seconds=1))], resolution_s=1.0,
        source_findings=related, source_artifact={"artifact_id": Path(path).name, "sha256": sha256_file(Path(path)),
                                                  "hash_verified": True},
        method=f"EXIF {field} read from the evidence file", notes=notes,
        limitations=["EXIF metadata can be edited or rewritten by software and is not evidence of true capture time."])
