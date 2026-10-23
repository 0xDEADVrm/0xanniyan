"""CCTV / video frame-integrity analysis.

Checks (every result is an *indicator to investigate*, never a verdict):

* CCTV-01 duplicate frames: exact decoded-pixel match or near-identical frames
  relative to the surrounding motion. Static scenes are exempt because identical
  consecutive frames are normal there.
* CCTV-02 motion discontinuity: consecutive-frame difference far above the
  clip's typical single-step difference. Periodic spikes (encoder keyframes) and
  pervasive irregularity (frame-rate conversion) are reported as patterns, not
  as isolated anomalies.
* CCTV-03 burned-in timestamp OCR: clock jumps and the number of frames shown
  per timestamp-second, compared with the clip's own typical value.

All thresholds are constructor parameters. Defaults were chosen by measuring the
controlled fixtures in ``sample_evidence`` (see ``scripts/evaluate_cctv.py``);
they are not calibrated against real CCTV footage.

Safety notes: decoding uses OpenCV/FFmpeg on untrusted input, so run analysis in
an isolated environment for real evidence. The analyzer streams frames (constant
memory), caps decoded frames and OCR calls, and never modifies the source file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import Finding

ANALYSIS_SIZE = (160, 90)  # (width, height) of the grayscale frame used for differences
TIMESTAMP_RE = re.compile(
    r"(?:(\d{4})[-/.](\d{2})[-/.](\d{2})[ T]+)?(\d{2}):(\d{2}):(\d{2})"
)
# (name, (top_fraction, bottom_fraction)) of the frame searched for a burned-in clock.
ROI_CANDIDATES = (("top", (0.0, 0.15)), ("bottom", (0.85, 1.0)))


def _safe_id(value: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "evidence")[:100]


# --------------------------------------------------------------------------- OCR
def tesseract_command() -> str | None:
    return os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")


def parse_timestamp(text: str) -> datetime | None:
    """Parse YYYY-MM-DD HH:MM:SS (or time-only HH:MM:SS) from OCR text."""
    match = TIMESTAMP_RE.search(" ".join(text.split()))
    if not match:
        return None
    year, month, day, hour, minute, second = match.groups()
    try:
        if year:
            return datetime(int(year), int(month), int(day), int(hour), int(minute), int(second))
        return datetime(2000, 1, 1, int(hour), int(minute), int(second))
    except ValueError:
        return None


OCR_VARIANTS = (("x2-otsu", 2, "otsu"), ("x2-adaptive", 2, "adaptive"), ("x3-otsu", 3, "otsu"),
                ("x4-otsu", 4, "otsu"), ("x5-otsu", 5, "otsu"), ("x5-adaptive", 5, "adaptive"))


def _run_tesseract(binary: np.ndarray, command: str, psm: int) -> tuple[str, float | None]:
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        image_path = Path(tmp) / "roi.png"
        cv2.imwrite(str(image_path), binary)
        proc = subprocess.run(
            [command, str(image_path), "stdout", "--psm", str(psm),
             "-c", "tessedit_char_whitelist=0123456789-:/. ", "tsv"],
            capture_output=True, text=True, timeout=15,
        )
    words, confidences = [], []
    for line in proc.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) >= 12 and cols[0] == "5" and cols[11].strip():
            words.append(cols[11].strip())
            try:
                conf = float(cols[10])
                if conf >= 0:
                    confidences.append(conf)
            except ValueError:
                pass
    return " ".join(words), (sum(confidences) / len(confidences) if confidences else None)


def _preprocess(gray_roi: np.ndarray, scale: int, mode: str) -> np.ndarray:
    import cv2

    big = cv2.resize(gray_roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if mode == "adaptive":
        binary = cv2.adaptiveThreshold(big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5)
    else:
        _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (binary > 127).mean() < 0.5:  # Tesseract expects dark text on a light background.
        binary = 255 - binary
    return cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def ocr_text(gray_roi: np.ndarray, command: str, psm: int = 7) -> tuple[str, float | None]:
    """Single OCR pass (x3 Otsu). Returns (text, mean word confidence 0-100 or None)."""
    return _run_tesseract(_preprocess(gray_roi, 3, "otsu"), command, psm)


QUICK_VARIANTS = (0, 2, 4)  # x2-otsu, x3-otsu, x5-otsu: run first; the rest only when they disagree


def ocr_vote(gray_roi: np.ndarray, command: str, min_agreement: float = 0.66) -> dict[str, Any]:
    """Read one strip with several preprocessings and accept a timestamp only if they agree.

    A single Tesseract pass can misread a digit with moderate confidence, and the result
    changes with the OpenCV/Tesseract build (measured: '10:15:03' read as '10:15:05' at
    confidence 66 by one preprocessing and correctly by three others). Agreement across
    independent preprocessings is a better acceptance test than one confidence number.
    Three preprocessings run first; if they are unanimous the read is accepted, otherwise all six vote.
    """
    texts: dict[int, str] = {}
    parsed_map: dict[int, datetime | None] = {}
    confs: dict[int, float | None] = {}

    def run(indices):
        for i in indices:
            _, scale, mode = OCR_VARIANTS[i]
            text, conf = _run_tesseract(_preprocess(gray_roi, scale, mode), command, 7)
            texts[i], parsed_map[i], confs[i] = text, parse_timestamp(text), conf

    run(QUICK_VARIANTS)
    quick = {parsed_map[i].isoformat() if parsed_map[i] else None for i in QUICK_VARIANTS}
    if len(quick) > 1 or None in quick:
        run([i for i in range(len(OCR_VARIANTS)) if i not in QUICK_VARIANTS])
    done = sorted(texts)
    counts: dict[str, int] = {}
    for i in done:
        if parsed_map[i] is not None:
            key = parsed_map[i].isoformat()
            counts[key] = counts.get(key, 0) + 1
    best, votes = (max(counts.items(), key=lambda kv: kv[1]) if counts else (None, 0))
    agreement = votes / len(done)
    accepted = best if best is not None and agreement >= min_agreement else None  # ISO string
    agreeing = [confs[i] for i in done if parsed_map[i] is not None and parsed_map[i].isoformat() == best
                and confs[i] is not None]
    first = next((texts[i] for i in done if parsed_map[i] is not None and parsed_map[i].isoformat() == best),
                 texts[done[0]])
    return {"parsed": accepted, "candidate": best, "agreement": agreement, "texts": [texts[i] for i in done],
            "text": first, "calls": len(done),
            "confidence": (sum(agreeing) / len(agreeing)) if agreeing else None}


# ------------------------------------------------------------ pure signal logic
def local_motion_reference(d: np.ndarray, k: int, window: int = 8) -> float:
    lo, hi = max(0, k - window), min(len(d), k + window + 1)
    neighbours = np.concatenate([d[lo:k], d[k + 1:hi]])
    local = float(np.median(neighbours)) if neighbours.size else 0.0
    return max(local, 0.5 * float(np.percentile(d, 75)))


def split_periodic(indices: list[int], min_count: int = 3,
                   min_coverage: float = 0.8) -> tuple[int | None, list[int], list[int]]:
    """Separate indices that sit on a regular grid (e.g. keyframe spikes).

    Returns (period, periodic_indices, residual_indices). A grid is accepted only
    when at least ``min_count`` indices share it and they fill >= ``min_coverage``
    of the grid positions between the first and last member, so a lone outlier
    that merely happens to be a multiple of a small period is not absorbed.
    """
    best: tuple[int, int, list[int]] | None = None
    if len(indices) >= min_count:
        for period in range(2, max(indices) + 1):
            for residue in range(period):
                members = [i for i in indices if i % period == residue]
                if len(members) < min_count:
                    continue
                span = (members[-1] - members[0]) // period + 1
                if len(members) / span < min_coverage:
                    continue
                if best is None or (len(members), period) > (len(best[2]), best[0]):
                    best = (period, residue, members)
    if best is None:
        return None, [], list(indices)
    period, _, members = best
    return period, members, [i for i in indices if i not in set(members)]


def group_consecutive(indices: list[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    for i in sorted(indices):
        if groups and i == groups[-1][-1] + 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


class VideoForensicsAnalyzer:
    name = "video-forensics-v1"
    modality = "video"

    def __init__(self, *, artifact_dir: str | Path,
                 duplicate_ratio: float = 0.1, min_motion: float = 0.05,
                 outlier_ratio: float = 1.5, outlier_z: float = 3.0,
                 pervasive_fraction: float = 0.2,
                 timestamp_tolerance_s: float = 0.5, frame_count_tolerance: float = 0.5,
                 variable_rate_fraction: float = 0.3, min_ocr_confidence: float = 50.0,
                 enable_ocr: bool = True, max_frames: int = 30000, max_ocr_calls: int = 6000):
        if artifact_dir is None:
            raise ValueError("artifact_dir is required; keep analysis artifacts outside evidence storage")
        self.artifact_dir = Path(artifact_dir)
        self.duplicate_ratio = duplicate_ratio
        self.min_motion = min_motion
        self.outlier_ratio = outlier_ratio
        self.outlier_z = outlier_z
        self.pervasive_fraction = pervasive_fraction
        self.timestamp_tolerance_s = timestamp_tolerance_s
        self.frame_count_tolerance = frame_count_tolerance
        self.variable_rate_fraction = variable_rate_fraction
        self.min_ocr_confidence = min_ocr_confidence
        self.enable_ocr = enable_ocr
        self.max_frames = max_frames
        self.max_ocr_calls = max_ocr_calls

    # ------------------------------------------------------------------ helpers
    def _finding(self, eid: str, category: str, serial: int, severity: str, status: str,
                 observations: list[str], rationale: str, *, location: dict | None = None,
                 limitations: list[str], alternatives: list[str], action: str) -> Finding:
        return Finding(
            finding_id=f"VID-{category.upper().replace('_', '-')}-{_safe_id(eid)}-{serial}",
            evidence_id=eid, modality="video", detector=self.name, category=category,
            severity=severity, status=status, location=location or {},
            observations=observations, limitations=limitations,
            confidence_rationale=rationale, alternative_explanations=alternatives,
            recommended_action=action,
        )

    def _unreadable(self, eid: str, why: str) -> list[Finding]:
        return [self._finding(
            eid, "video_unreadable", 1, "medium", "inconclusive", [why],
            "The input could not be decoded as video, so no frame analysis was performed.",
            limitations=["No frame-integrity or timestamp assessment was completed."],
            alternatives=["Corrupt or truncated file, unsupported codec/container, or not a video."],
            action="Confirm the format, preserve the original bytes and try an isolated, "
                   "full-featured decoder before drawing any conclusion.")]

    # ------------------------------------------------------------------- decode
    def _decode(self, path: Path, ocr_cmd: str | None) -> dict[str, Any] | str:
        """Single streaming pass. Returns signal dict or an error string."""
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return "OpenCV/FFmpeg could not open the file as a video."
        info = {
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "container_frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC) or 0).to_bytes(4, "little", signed=False)
                      .decode("ascii", "replace").strip("\x00 "),
        }
        diffs: list[float] = []
        exact_equal: list[bool] = []
        reads: list[dict[str, Any]] = []
        prev_small = prev_hash = ref_roi = None
        keep_rows: np.ndarray | None = None
        pending_frame: int | None = None
        retries = 0
        roi_rows: tuple[int, int] | None = None
        ocr_state = "disabled" if not self.enable_ocr else ("unavailable" if ocr_cmd is None else "pending")
        ocr_error: str | None = None
        calls = 0
        n = 0
        truncated = False
        ocr_capped_at: int | None = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if n >= self.max_frames:
                    truncated = True
                    break
                gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray_full, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
                digest = hashlib.sha256(frame.tobytes()).digest()
                if prev_small is not None:
                    delta = np.abs(small - prev_small)
                    if keep_rows is not None:  # the burned-in clock changes by design; do not count it as motion
                        delta = delta[keep_rows]
                    diffs.append(float(delta.mean()))
                    exact_equal.append(digest == prev_hash)
                prev_small, prev_hash = small, digest

                if ocr_state == "pending":  # choose the strip containing a readable clock
                    h = gray_full.shape[0]
                    ocr_state = "no_text"
                    for _, (f0, f1) in ROI_CANDIDATES:
                        rows = (int(h * f0), max(int(h * f0) + 8, int(h * f1)))
                        try:
                            text, conf = ocr_text(gray_full[rows[0]:rows[1]], ocr_cmd)
                        except (OSError, subprocess.SubprocessError) as exc:
                            ocr_state, ocr_error = "unavailable", type(exc).__name__
                            break
                        calls += 1
                        if parse_timestamp(text):
                            roi_rows, ocr_state = rows, "active"
                            mask = np.ones(ANALYSIS_SIZE[1], dtype=bool)
                            a = int(rows[0] * ANALYSIS_SIZE[1] / h)
                            b = int(np.ceil(rows[1] * ANALYSIS_SIZE[1] / h))
                            mask[a:b] = False
                            keep_rows = mask if mask.sum() >= ANALYSIS_SIZE[1] // 2 else None
                            break
                if ocr_state == "active" and roi_rows is not None:
                    roi = gray_full[roi_rows[0]:roi_rows[1]]
                    changed = ref_roi is None or int(
                        (np.abs(roi.astype(np.int16) - ref_roi.astype(np.int16)) > 60).sum()) >= 20
                    if changed and pending_frame is None:
                        pending_frame = n
                    if pending_frame is not None and calls >= self.max_ocr_calls and ocr_capped_at is None:
                        ocr_capped_at = pending_frame  # stop reading the clock, but say so
                    if pending_frame is not None and calls < self.max_ocr_calls:
                        try:
                            vote = ocr_vote(roi, ocr_cmd)
                        except (OSError, subprocess.SubprocessError) as exc:
                            ocr_state, ocr_error = "unavailable", type(exc).__name__
                        else:
                            calls += vote["calls"]
                            parsed = vote["parsed"]
                            if parsed is None and retries < 3:
                                retries += 1  # variants disagree: look again on the next frame
                            else:
                                # Attribute the read to the first frame where the strip changed.
                                reads.append({"frame": pending_frame, "text": vote["text"],
                                              "confidence": vote["confidence"],
                                              "agreement": vote["agreement"],
                                              "parsed": parsed,
                                              "rejected_candidate": None if parsed else vote["candidate"]})
                                ref_roi = roi.copy()
                                pending_frame, retries = None, 0
                n += 1
        except cv2.error as exc:
            cap.release()
            return f"Decoding failed part-way ({type(exc).__name__})."
        cap.release()
        if n == 0:
            return "The file opened but no frames could be decoded."
        return {"info": info, "frames": n, "diffs": np.array(diffs, dtype=np.float64),
                "exact_equal": exact_equal, "reads": reads, "ocr_state": ocr_state,
                "ocr_error": ocr_error, "ocr_calls": calls, "truncated": truncated, "ocr_capped_at": ocr_capped_at,
                "roi_rows": roi_rows}

    # --------------------------------------------------------------------- main
    def analyze(self, evidence_id: str, path: Path) -> list[Finding]:
        path = Path(path)
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return self._unreadable(evidence_id, "The file is missing or empty.")
            import cv2  # noqa: F401  (import failure handled below)
        except ImportError:
            return self._unreadable(evidence_id, "OpenCV is not installed in this environment.")
        except OSError as exc:
            return self._unreadable(evidence_id, f"The file could not be read ({type(exc).__name__}).")

        ocr_cmd = tesseract_command() if self.enable_ocr else None
        try:
            result = self._decode(path, ocr_cmd)
        except (OSError, ValueError, MemoryError) as exc:
            return self._unreadable(evidence_id, f"Video decoding failed ({type(exc).__name__}).")
        if isinstance(result, str):
            return self._unreadable(evidence_id, result)
        return self._interpret(evidence_id, result)

    def _interpret(self, eid: str, sig: dict[str, Any]) -> list[Finding]:
        info, n, d = sig["info"], sig["frames"], sig["diffs"]
        findings: list[Finding] = []
        serial = 0
        anomalies = 0
        ran: list[str] = []
        not_run: list[str] = []

        def add(*args, **kwargs) -> None:
            nonlocal serial
            serial += 1
            findings.append(self._finding(eid, args[0], serial, *args[1:], **kwargs))

        metrics: dict[str, Any] = {"video": info, "decoded_frames": n,
                                   "analysis_size": list(ANALYSIS_SIZE), "pair_diffs": [round(float(x), 4) for x in d],
                                   "exact_duplicate_pairs": [i for i, e in enumerate(sig["exact_equal"]) if e],
                                   "ocr_state": sig["ocr_state"], "ocr_reads": sig["reads"], "ocr_calls": sig["ocr_calls"],
                                   "ocr_capped_at_frame": sig["ocr_capped_at"],
                                   "parameters": {k: getattr(self, k) for k in (
                                       "duplicate_ratio", "min_motion", "outlier_ratio", "outlier_z",
                                       "pervasive_fraction", "timestamp_tolerance_s", "frame_count_tolerance")}}
        common_limits = ["Frame differences are computed on a 160x90 grayscale copy and are descriptive, "
                         "not calibrated probabilities."]

        # ---------------------------------------------------------- decode health
        reported = info["container_frame_count"]
        if sig["truncated"]:
            add("analysis_truncated", "low", "inconclusive",
                [f"Analysis stopped after {self.max_frames} frames (configured limit)."],
                "Frames after the limit were not examined, so continuity is unknown beyond it.",
                limitations=["Anomalies later in the video, if any, were not evaluated."],
                alternatives=["The video may be normal; the limit exists to bound processing time."],
                action="Re-run with a higher max_frames on a working copy if the whole clip matters.")
        elif reported and n < reported - max(2, int(0.02 * reported)):
            add("decode_incomplete", "low", "inconclusive",
                [f"Container reports about {reported} frames but {n} were decoded."],
                "Fewer frames decoded than the container declares, so the analysis covers part of the clip.",
                limitations=["Some frames may be missing because of truncation or decoder limits."],
                alternatives=["Truncated or damaged file, or an inaccurate container frame count."],
                action="Compare against the original acquisition and another decoder.")
        if n < 3:
            add("insufficient_frames", "low", "inconclusive",
                [f"Only {n} frame(s) decoded."],
                "Too few frames to measure continuity or timestamp progression.",
                limitations=["No continuity checks can be made on fewer than three frames."],
                alternatives=["A genuine very short clip."],
                action="Obtain a longer recording if available.")
            return findings

        # Upper quartile decides "static": a clip in which most frames are repeats (frame-rate up-conversion)
        # has a tiny lower quartile but is not a still scene.
        static_scene = float(np.percentile(d, 75)) < self.min_motion
        base = float(np.percentile(d, 25))
        safe_base = max(base, 1e-6)  # guards ratios when a clip (or min_motion=0) makes base 0

        # --------------------------------------------------- CCTV-01 duplicates
        dup_pairs: list[int] = []
        static_exact = 0
        if static_scene:
            static_exact = sum(sig["exact_equal"])
        else:
            for k in range(len(d)):
                reference = local_motion_reference(d, k)
                if reference < self.min_motion:
                    continue
                if sig["exact_equal"][k] or d[k] <= self.duplicate_ratio * reference:
                    dup_pairs.append(k)
            ran.append("duplicate-frame")
            moving = [k for k in range(len(d)) if k not in set(dup_pairs)]
            if dup_pairs and len(moving) >= 3:  # typical step measured on non-repeated pairs only
                base = float(np.percentile(d[moving], 25))
                safe_base = max(base, 1e-6)
        dup_runs = group_consecutive(dup_pairs)
        report_runs = dup_runs
        if len(dup_runs) >= 3:
            # A repeat inserted into a converted clip shifts the grid after it, so look for up to three grids.
            remaining, gridded, periods = list(dup_runs), [], []
            for _ in range(3):
                period, on_grid, _off = split_periodic([r[0] for r in remaining])
                if not on_grid:
                    break
                members = set(on_grid)
                gridded += [r for r in remaining if r[0] in members]
                remaining = [r for r in remaining if r[0] not in members]
                periods.append(period)
            if gridded:
                report_runs = remaining
                not_run.append("duplicate-frame (limited: regular repetition)")
                add("periodic_duplicate_pattern", "low", "inconclusive",
                    [f"{len(gridded)} repeated frames recur on a regular grid of {periods[0]} frames"
                     + (f" (further grids: {', '.join(str(x) for x in periods[1:])})" if len(periods) > 1 else "")
                     + ".",
                     "Regular repetition of frames is characteristic of frame-rate conversion (for example "
                     "re-encoding by a messaging app or video tool), not of a targeted edit."],
                    "A regular grid of repeated frames matches frame-rate conversion, so these repeats are not "
                    "reported individually.",
                    location={"frame_indices": sorted(r[0] + 1 for r in gridded)[:50], "period_frames": periods[0],
                              "grid_periods": periods, "repeat_count": len(gridded)},
                    limitations=common_limits + ["A real edit located exactly on this grid would be hidden by "
                                                 "this classification."],
                    alternatives=["Frame-rate conversion or constant-frame-rate re-encoding of a variable-rate source."],
                    action="No action unless corroborated by independent signals; compare with the original export.")
        if len(report_runs) > 5:
            not_run.append("duplicate-frame (limited: many repeated frames)")
            add("frame_duplication_pattern", "low", "inconclusive",
                [f"{len(report_runs)} separate repeated-frame events in {len(d) + 1} frames "
                 f"({100 * sum(len(r) for r in report_runs) / len(d):.0f}% of frame pairs).",
                 "Repeated frames this widespread are more typical of variable-frame-rate recording or "
                 "re-encoding than of a few targeted edits, so they are not reported one by one."],
                "Many repeated frames spread through the clip point to the recording or encoding pipeline.",
                location={"frame_indices": [r[0] + 1 for r in report_runs][:50], "event_count": len(report_runs)},
                limitations=common_limits + ["Genuine edits that repeat frames would be hidden among these events."],
                alternatives=["Variable-to-constant frame-rate conversion, messaging-app re-encoding, recorder stalls."],
                action="Check the recording or export history; compare with an independent copy if available.")
            report_runs = []
        for run in report_runs:
            first_pair, last_pair = run[0], run[-1]
            repeats = list(range(first_pair + 1, last_pair + 2))
            exact = all(sig["exact_equal"][k] for k in run)
            reference = local_motion_reference(d, first_pair)
            anomalies += 1
            add("duplicate_frame", "medium", "suspicious_indicator",
                [f"Frame(s) {repeats} repeat frame {first_pair} "
                 f"({'identical decoded pixels' if exact else 'near-identical content'}).",
                 f"Method: consecutive-frame mean absolute difference {float(np.mean(d[run])):.3f} "
                 f"against surrounding motion {reference:.3f} (8-bit scale, 160x90 grayscale)."]
                + (["Exact pixel equality was not required because lossy re-encoding alters repeated frames."]
                   if not exact else []),
                "Consecutive frames are far more alike than the surrounding moving scene, "
                "which can indicate a repeated frame; it is an indicator, not proof of tampering.",
                location={"frame_indices": repeats, "frame_range": [first_pair, last_pair + 1],
                          "method": "exact_hash" if exact else "near_identical_difference"},
                limitations=common_limits + ["Frames can legitimately repeat when a camera stalls or an encoder "
                                             "pads frames."],
                alternatives=["Recorder or encoder stall, frame-rate padding, or a briefly motionless scene."],
                action="Check the recorder logs and compare with an independent copy of the stream.")

        # ------------------------------------------- CCTV-02 motion discontinuity
        if static_scene:
            not_run.append("motion-continuity (scene has too little motion)")
            add("static_scene_limited_analysis", "low", "inconclusive",
                [f"Typical consecutive-frame difference is {base:.3f}, below the {self.min_motion} motion floor.",
                 f"{static_exact} consecutive frame pair(s) are pixel-identical, which is expected in a still scene."],
                "With almost no motion, repeated frames and motion jumps cannot be separated from normal behaviour.",
                limitations=["Duplicate-frame and motion-discontinuity checks were skipped for this clip."],
                alternatives=["A genuinely static camera view."],
                action="Rely on timestamp-based checks and independent evidence for this clip.")
        else:
            ran.append("motion-discontinuity")
            mad = float(np.median(np.abs(d - np.median(d))))
            scale = max(1.4826 * mad, 0.02 * base, 1e-6)
            candidates = [k for k in range(len(d))
                          if k not in dup_pairs and d[k] >= self.outlier_ratio * base
                          and (d[k] - base) / scale >= self.outlier_z]
            if candidates and len(candidates) / len(d) > self.pervasive_fraction:
                not_run.append("localised motion-discontinuity (masked by pervasive frame-rate irregularity)")
                add("frame_rate_irregularity_pattern", "low", "inconclusive",
                    [f"{len(candidates)} of {len(d)} consecutive-frame pairs ({100 * len(candidates) / len(d):.0f}%) "
                     f"show about {float(np.median(d[candidates])) / safe_base:.1f}x the typical step.",
                     "The irregularity is spread through the clip rather than localised."],
                    "A pervasive pattern is characteristic of frame-rate conversion or variable frame timing, "
                    "not of a localised edit.",
                    location={"frame_range": [0, n - 1], "affected_pairs": len(candidates)},
                    limitations=common_limits + ["Pervasive irregularity can also hide a localised edit."],
                    alternatives=["Re-encoding with a different frame rate, variable-frame-rate recording, "
                                  "or frame dropping by a streaming/export pipeline."],
                    action="Inspect container timestamps (ffprobe) and obtain the original recorder export.")
            else:
                period, periodic, residual = split_periodic(candidates)
                if periodic:
                    add("periodic_motion_pattern", "low", "inconclusive",
                        [f"{len(periodic)} differences about {float(np.median(d[periodic])) / safe_base:.1f}x the typical "
                         f"step recur every {period} frames."],
                        "Regularly spaced spikes match encoder keyframe (GOP) boundaries rather than an edit.",
                        location={"frame_indices": [k + 1 for k in periodic], "period_frames": period},
                        limitations=common_limits + ["A real edit located exactly on this grid would be hidden "
                                                     "by this classification."],
                        alternatives=["Keyframe/GOP structure of the video encoder."],
                        action="No action unless corroborated by independent signals.")
                for run in group_consecutive(residual):
                    anomalies += 1
                    peak = max(run, key=lambda k: d[k])
                    add("motion_discontinuity", "medium", "suspicious_indicator",
                        [f"Difference between frames {run[0]} and {run[-1] + 1} is {float(d[peak]):.3f}, "
                         f"{float(d[peak]) / safe_base:.1f}x the typical single-step difference ({base:.3f}).",
                         "No periodic (keyframe) pattern explains this isolated outlier."],
                        "An isolated step much larger than the clip's normal motion can indicate removed "
                        "frames; it is an indicator to review, not proof.",
                        location={"frame_pair": [run[0], run[-1] + 1], "frame_range": [run[0], run[-1] + 1],
                                  "difference_ratio": round(float(d[peak]) / safe_base, 2)},
                        limitations=common_limits + ["Scene cuts, fast subject motion, lighting changes and "
                                                     "compression can produce the same signal."],
                        alternatives=["Dropped frames during recording, a legitimate fast event, a scene change, "
                                      "or exposure change."],
                        action="Review the surrounding frames visually and compare with the recorder's frame log.")

        # ------------------------------------------------- CCTV-03 timestamp OCR
        state = sig["ocr_state"]
        if state in ("disabled", "unavailable", "no_text") or not sig["reads"]:
            reasons = {
                "disabled": "OCR was disabled for this run.",
                "unavailable": "Tesseract OCR is not available"
                               + (f" ({sig['ocr_error']})." if sig["ocr_error"] else "; install it and set TESSERACT_CMD if needed."),
                "no_text": "No readable timestamp (YYYY-MM-DD HH:MM:SS or HH:MM:SS) was found in the top or "
                           "bottom strip of the first frame.",
                "active": "No timestamp reads were recorded.",
                "pending": "No timestamp reads were recorded.",
            }
            not_run.append("burned-in timestamp")
            add("timestamp_ocr_unavailable" if state in ("disabled", "unavailable") else "timestamp_ocr_no_text",
                "low", "inconclusive", [reasons.get(state, reasons["active"])],
                "Timestamp-based checks could not run, so continuity is judged from pixel differences only.",
                limitations=["No comparison between the visible clock and frame order was made."],
                alternatives=["The clip may have no overlay, a different format or position, or unreadable text."],
                action="Provide the timestamp region manually or use another reading method.")
        else:
            ran.append("burned-in timestamp")
            findings_ts, ts_anoms = self._timestamp_checks(eid, sig, metrics, serial, common_limits)
            serial += len(findings_ts)
            findings.extend(findings_ts)
            anomalies += ts_anoms

        # ------------------------------------------------------ artifact + summary
        if sig["ocr_capped_at"] is not None:
            not_run.append(f"burned-in timestamp from frame {sig['ocr_capped_at']} onward (OCR call limit)")
            add("timestamp_ocr_incomplete", "low", "inconclusive",
                [f"The clock was read only up to frame {sig['ocr_capped_at']} of {n}; the OCR call limit "
                 f"({self.max_ocr_calls}) was reached.",
                 "Timestamp checks and any clock span derived from this clip cover only the part that was read."],
                "Part of the clip's clock was not read, so timestamp conclusions are limited to the earlier frames.",
                limitations=["Clock-based checks were not run for the remaining frames.",
                             "A time span taken from this clip would be too short."],
                alternatives=["A long clip with a clock that changes every second; the limit bounds processing time."],
                action="Re-run with a higher max_ocr_calls on a working copy, or analyse a shorter excerpt.")
        artifact_ref = self._write_artifact(eid, metrics)
        for f in findings:
            f.location.update(artifact_ref)
        if anomalies == 0:
            add("frame_continuity_checks", "info", "no_anomaly_detected",
                [f"No duplicate-frame, motion-discontinuity or timestamp anomaly was found in {n} frames "
                 f"({info['width']}x{info['height']}, {info['fps']:.2f} fps, codec {info['fourcc'] or 'unknown'}).",
                 "Checks run: " + (", ".join(ran) or "none") + ".",
                 "Checks not run or limited: " + ("; ".join(not_run) or "none") + "."],
                "No indicator crossed the configured thresholds; this does not show the video is authentic.",
                location=dict(artifact_ref),
                limitations=common_limits + ["Absence of an indicator does not prove the recording is unaltered; "
                                             "sophisticated edits can preserve frame continuity."],
                alternatives=["The video may still be altered in ways these checks cannot see."],
                action="Combine with provenance, hash verification and independent evidence.")
        return findings

    # -------------------------------------------------------- timestamp checks
    def _timestamp_checks(self, eid: str, sig: dict[str, Any], metrics: dict[str, Any],
                          serial0: int, common_limits: list[str]) -> tuple[list[Finding], int]:
        out: list[Finding] = []
        anomalies = 0

        def add(category, severity, status, observations, rationale, **kw):
            out.append(self._finding(eid, category, serial0 + len(out) + 1, severity, status,
                                     observations, rationale, **kw))

        # First frame carrying each new, confidently read timestamp value.
        usable = [r for r in sig["reads"] if r["parsed"] and (r["confidence"] is None
                                                               or r["confidence"] >= self.min_ocr_confidence)]
        dropped = len(sig["reads"]) - len(usable)
        transitions: list[tuple[int, datetime]] = []
        for r in usable:
            t = datetime.fromisoformat(r["parsed"])
            if not transitions or t != transitions[-1][1]:
                transitions.append((r["frame"], t))

        def seconds(a, b):
            return (b[1] - a[1]).total_seconds()

        # Baseline frames per timestamp-second from normal +1 s steps.
        normal = [transitions[i + 1][0] - transitions[i][0] for i in range(len(transitions) - 1)
                  if seconds(transitions[i], transitions[i + 1]) == 1]
        fps = sig["info"]["fps"]
        baseline = float(np.median(normal)) if len(normal) >= 3 else (fps if fps > 0 else 0.0)

        # Drop isolated OCR misreads that disagree with both neighbours but not with each other.
        misreads = 0
        if baseline > 0 and len(transitions) >= 3:
            def consistent(a, b):
                return abs(seconds(a, b) - (b[0] - a[0]) / baseline) <= self.timestamp_tolerance_s
            kept = [transitions[0]]
            for i in range(1, len(transitions) - 1):
                if (not consistent(kept[-1], transitions[i]) and not consistent(transitions[i], transitions[i + 1])
                        and consistent(kept[-1], transitions[i + 1])):
                    misreads += 1
                    continue
                kept.append(transitions[i])
            kept.append(transitions[-1])
            transitions = kept
        metrics["timestamp_transitions"] = [{"frame": f, "timestamp": t.isoformat()} for f, t in transitions]
        metrics["ocr_low_confidence_reads"] = dropped
        metrics["ocr_isolated_misreads_excluded"] = misreads
        metrics["baseline_frames_per_timestamp_second"] = baseline

        if len(transitions) < 3 or baseline <= 0:
            add("timestamp_ocr_insufficient", "low", "inconclusive",
                [f"{len(transitions)} distinct timestamp value(s) read; at least 3 are needed to compare "
                 "clock progression with frame order."],
                "Too few readable timestamp changes to test the visible clock against the frames.",
                limitations=["Timestamp consistency could not be assessed."],
                alternatives=["Short clip, unreadable overlay, or a clock that did not advance."],
                action="Use a longer clip or a manually selected timestamp region.")
            return out, anomalies

        segments = []
        for a, b in zip(transitions, transitions[1:]):
            segments.append({"start": a[0], "end": b[0], "dt": seconds(a, b), "frames": b[0] - a[0],
                             "from": a[1].isoformat(), "to": b[1].isoformat()})
        metrics["timestamp_segments"] = segments
        notes = [f"{len(transitions)} timestamp transitions read by OCR; clip baseline {baseline:g} frames per "
                 "timestamp-second."]
        if dropped or misreads:
            notes.append(f"{dropped} low-confidence and {misreads} isolated inconsistent OCR read(s) excluded.")
        ts_limits = common_limits + ["OCR can misread digits and the overlay clock may not match real time; "
                                     "its format and accuracy were not independently verified."]

        for s in segments:
            expected = s["frames"] / baseline
            if abs(s["dt"] - expected) > self.timestamp_tolerance_s:
                anomalies += 1
                add("timestamp_discontinuity", "medium", "inconsistency",
                    [f"Visible clock moved from {s['from']} to {s['to']} ({s['dt']:+g} s) between frames "
                     f"{s['start']} and {s['end']}.",
                     f"Those {s['frames']} frames span about {expected:.1f} s at the clip's own "
                     f"{baseline:g} frames per timestamp-second."] + notes,
                    "The burned-in clock and the frame sequence disagree by more than the tolerance; "
                    "which of the two is wrong cannot be determined from this clip alone.",
                    # The clock only changes at a transition, so the jump sits between the
                    # last frame of the old reading and the first frame of the new one.
                    location={"frame_pair": [s["end"] - 1, s["end"]], "frame_range": [s["end"] - 1, s["end"]],
                              "segment_frames": [s["start"], s["end"]], "timestamp_from": s["from"],
                              "timestamp_to": s["to"], "observed_seconds": s["dt"],
                              "expected_seconds": round(expected, 2)},
                    limitations=ts_limits,
                    alternatives=["Recorder clock correction or resynchronisation, timezone/DST change, OCR "
                                  "misread, or removed/inserted footage."],
                    action="Compare with recorder logs and independent time sources before concluding anything.")

        regular = [s for s in segments if s["dt"] == 1]
        deviating = [s for s in regular
                     if abs(s["frames"] - baseline) >= max(self.frame_count_tolerance, 1e-9)]
        if regular and len(deviating) / len(regular) > self.variable_rate_fraction:
            add("variable_frame_timing_pattern", "low", "inconclusive",
                [f"{len(deviating)} of {len(regular)} one-second timestamp intervals contain a different "
                 f"number of frames than the clip's typical {baseline:g}."] + notes,
                "Frame counts per timestamp-second vary throughout, consistent with variable frame timing "
                "rather than a localised edit.",
                location={"frame_range": [transitions[0][0], transitions[-1][0]]},
                limitations=ts_limits,
                alternatives=["Variable-frame-rate recording, network jitter or an export pipeline."],
                action="Inspect container timestamps (ffprobe) before interpreting individual intervals.")
        else:
            for s in deviating:
                anomalies += 1
                diff = s["frames"] - baseline
                add("timestamp_second_frame_count", "low", "inconsistency",
                    [f"The visible second {s['from']} lasted {s['frames']} frames (frames {s['start']}-"
                     f"{s['end'] - 1}); the clip's typical value is {baseline:g}.",
                     f"{'One or more extra' if diff > 0 else 'One or more missing'} frame(s) within that second."]
                    + notes,
                    "A single timestamp-second holding a different number of frames than every normal second "
                    "is consistent with inserted or removed frames, but dropped frames also do this.",
                    location={"frame_range": [s["start"], s["end"] - 1], "frames_observed": s["frames"],
                              "frames_expected": baseline, "timestamp": s["from"]},
                    limitations=ts_limits + ["Resolution is one timestamp-second, so the exact frame is not "
                                             "identified by this check alone."],
                    alternatives=["Dropped or duplicated frames during recording, variable frame rate, or "
                                  "overlay rendering jitter."],
                    action="Corroborate with the duplicate-frame and motion checks for the same frame range.")
        return out, anomalies

    # ---------------------------------------------------------------- artifact
    def _write_artifact(self, eid: str, metrics: dict[str, Any]) -> dict[str, str]:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        name = f"{_safe_id(eid)}-frame-metrics.json"
        data = json.dumps(metrics, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        (self.artifact_dir / name).write_bytes(data)
        return {"artifact_id": name, "artifact_sha256": hashlib.sha256(data).hexdigest()}
