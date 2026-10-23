import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta

import numpy as np
import pytest

from app.analyzers import video as video_module
from app.analyzers.video import (
    VideoForensicsAnalyzer, group_consecutive, parse_timestamp, split_periodic,
)
from app.schemas import Finding
from tests.conftest import ffmpeg_missing, tesseract_missing

needs_ocr = pytest.mark.skipif(tesseract_missing(), reason="Tesseract OCR not installed")
needs_ffmpeg = pytest.mark.skipif(ffmpeg_missing(), reason="FFmpeg not installed")

SUSPICIOUS = {"suspicious_indicator", "inconsistency"}


def cats(findings):
    return [f.category for f in findings]


def one(findings, category):
    matches = [f for f in findings if f.category == category]
    assert len(matches) == 1, f"expected one {category}, got {cats(findings)}"
    return matches[0]


# ------------------------------------------------------------- clean / controls
@needs_ocr
def test_clean_clip_gets_no_suspicious_verdict(video_findings):
    findings = video_findings["BASE"]
    assert cats(findings) == ["frame_continuity_checks"]
    assert findings[0].status == "no_anomaly_detected"
    assert "does not show the video is authentic" in findings[0].confidence_rationale


@needs_ocr
def test_noisy_clean_clip_keyframe_spikes_are_a_pattern_not_an_anomaly(video_findings):
    findings = video_findings["NOISY-BASE"]
    assert not any(f.status in SUSPICIOUS for f in findings)
    pattern = one(findings, "periodic_motion_pattern")
    assert pattern.status == "inconclusive"
    assert pattern.location["period_frames"] == 12
    assert "Keyframe/GOP" in " ".join(pattern.alternative_explanations)


@needs_ocr
def test_static_scene_does_not_flag_legitimately_identical_frames(video_findings):
    findings = video_findings["STATIC-CONTROL"]
    assert "duplicate_frame" not in cats(findings)
    assert not any(f.status in SUSPICIOUS for f in findings)
    limited = one(findings, "static_scene_limited_analysis")
    assert limited.status == "inconclusive"


@needs_ocr
@needs_ffmpeg
def test_frame_rate_conversion_control_is_not_reported_as_tampering(video_findings):
    findings = video_findings["ENCODED-CONTROL"]
    assert not any(f.status in SUSPICIOUS for f in findings)
    pattern = one(findings, "frame_rate_irregularity_pattern")
    assert pattern.status == "inconclusive"
    # The summary must admit that localised motion checks were masked.
    summary = one(findings, "frame_continuity_checks")
    assert "masked by pervasive frame-rate irregularity" in " ".join(summary.observations)


# ------------------------------------------------------------------ detections
@needs_ocr
def test_exact_duplicate_frame_is_located_and_corroborated_by_timestamp_count(video_findings):
    findings = video_findings["DUPLICATE-FRAME"]
    dup = one(findings, "duplicate_frame")
    assert dup.location["frame_indices"] == [31]
    assert dup.location["method"] == "exact_hash"
    count = one(findings, "timestamp_second_frame_count")
    assert (count.location["frames_observed"], count.location["frames_expected"]) == (11, 10.0)
    lo, hi = count.location["frame_range"]
    assert lo <= 31 <= hi  # independent signal covers the duplicated frame
    assert "motion_discontinuity" not in cats(findings)


@needs_ocr
def test_noisy_duplicate_needs_similarity_not_exact_hash(video_findings):
    dup = one(video_findings["NOISY-DUPLICATE-FRAME"], "duplicate_frame")
    assert dup.location["frame_indices"] == [31]
    assert dup.location["method"] == "near_identical_difference"
    assert any("lossy re-encoding" in o for o in dup.observations)


@needs_ocr
def test_removed_frame_is_found_by_motion_and_by_timestamp_second_count(video_findings):
    findings = video_findings["REMOVED-FRAME"]
    jump = one(findings, "motion_discontinuity")
    assert jump.location["frame_pair"] == [29, 30]
    assert jump.location["difference_ratio"] > 1.8
    count = one(findings, "timestamp_second_frame_count")
    assert (count.location["frames_observed"], count.location["frames_expected"]) == (9, 10.0)
    assert "duplicate_frame" not in cats(findings)
    # The two independent signals must overlap on the same frames.
    assert set(range(*[jump.location["frame_range"][0], jump.location["frame_range"][1] + 1])) & \
        set(range(count.location["frame_range"][0], count.location["frame_range"][1] + 1))


@needs_ocr
def test_noisy_removed_frame_is_not_hidden_by_keyframe_spikes(video_findings):
    findings = video_findings["NOISY-REMOVED-FRAME"]
    assert one(findings, "motion_discontinuity").location["frame_pair"] == [29, 30]
    assert one(findings, "periodic_motion_pattern").location["period_frames"] == 12


@needs_ocr
def test_timestamp_jump_is_found_without_any_frame_anomaly(video_findings):
    findings = video_findings["TIMESTAMP-JUMP"]
    jump = one(findings, "timestamp_discontinuity")
    assert jump.status == "inconsistency"
    assert jump.location["frame_pair"] == [29, 30]
    assert jump.location["observed_seconds"] == 9.0
    assert jump.location["expected_seconds"] == 1.0
    assert "which of the two is wrong cannot be determined" in jump.confidence_rationale
    # The frames themselves are continuous: that is what makes it a contradiction.
    assert "motion_discontinuity" not in cats(findings)
    assert "duplicate_frame" not in cats(findings)


# -------------------------------------------------------------- schema quality
@needs_ocr
def test_every_finding_is_schema_valid_with_rationale_limits_and_alternatives(video_findings):
    for name, findings in video_findings.items():
        assert findings, name
        for f in findings:
            Finding.model_validate_json(f.model_dump_json())  # JSON-serialisable, no numpy leakage
            assert f.modality == "video" and f.confidence_rationale and f.recommended_action
            assert f.limitations and f.alternative_explanations
            if f.status in SUSPICIOUS:
                assert f.location, (name, f.category)


@needs_ocr
def test_finding_ids_are_unique_per_clip(video_findings):
    for findings in video_findings.values():
        ids = [f.finding_id for f in findings]
        assert len(ids) == len(set(ids))


@needs_ocr
def test_artifact_hash_matches_file_and_source_is_untouched(video_dir, tmp_path):
    source = video_dir / "CCTV-REMOVED-FRAME.mp4"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-ART", source)
    ref = findings[0].location
    data = (tmp_path / "art" / ref["artifact_id"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ref["artifact_sha256"]
    metrics = json.loads(data)
    assert metrics["decoded_frames"] == 59 and len(metrics["pair_diffs"]) == 58
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert all(f.location["artifact_sha256"] == ref["artifact_sha256"] for f in findings)


def test_artifact_dir_is_required():
    with pytest.raises(TypeError):
        VideoForensicsAnalyzer()
    with pytest.raises(ValueError):
        VideoForensicsAnalyzer(artifact_dir=None)


# ---------------------------------------------------------------- failure modes
@pytest.mark.parametrize("payload", [b"", b"not a video\n" * 40, os.urandom(3000)],
                         ids=["empty", "text", "random-bytes"])
def test_non_video_input_is_reported_unreadable(tmp_path, payload):
    path = tmp_path / "x.mp4"
    path.write_bytes(payload)
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False).analyze("EVD-BAD", path)
    assert cats(findings) == ["video_unreadable"]
    assert findings[0].status == "inconclusive" and findings[0].confidence_rationale


def test_truncated_video_is_reported_unreadable_or_incomplete(video_dir, tmp_path):
    data = (video_dir / "CCTV-BASE.mp4").read_bytes()
    path = tmp_path / "cut.mp4"
    path.write_bytes(data[: len(data) // 2])
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False).analyze("EVD-CUT", path)
    assert cats(findings)[0] in {"video_unreadable", "decode_incomplete"}
    assert not any(f.status == "no_anomaly_detected" and f.category == "frame_continuity_checks"
                   for f in findings if f.category == "video_unreadable")


def test_missing_file_and_directory_do_not_raise(tmp_path):
    analyzer = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False)
    assert cats(analyzer.analyze("E", tmp_path / "nope.mp4")) == ["video_unreadable"]
    assert cats(analyzer.analyze("E", tmp_path)) == ["video_unreadable"]


def test_corrupted_videos_never_escape_as_exceptions(video_dir, tmp_path):
    import random
    rng = random.Random(11)
    good = (video_dir / "CCTV-NOISY-REMOVED-FRAME.mp4").read_bytes()
    analyzer = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False)
    path = tmp_path / "fuzz.mp4"
    for i in range(25):
        data = bytearray(good)
        if i % 3 == 0:
            for _ in range(rng.randint(1, 25)):
                data[rng.randrange(len(data))] = rng.randrange(256)
        elif i % 3 == 1:
            data = data[: rng.randrange(100, len(data))]
        else:
            start = rng.randrange(len(data) - 300)
            data[start:start + 200] = os.urandom(200)
        path.write_bytes(bytes(data))
        for f in analyzer.analyze("EVD-FUZZ", path):
            Finding.model_validate_json(f.model_dump_json())


def test_unsupported_codec_is_reported_not_crashed(video_dir, tmp_path, monkeypatch):
    import cv2

    class Closed:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: Closed())
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False).analyze(
        "EVD-CODEC", video_dir / "CCTV-BASE.mp4")
    assert cats(findings) == ["video_unreadable"]
    assert "could not open" in findings[0].observations[0]


def test_max_frames_limit_is_reported(video_dir, tmp_path):
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False, max_frames=20).analyze(
        "EVD-LIMIT", video_dir / "CCTV-BASE.mp4")
    limit = one(findings, "analysis_truncated")
    assert limit.status == "inconclusive" and "20 frames" in limit.observations[0]


# ------------------------------------------------------------------ OCR failures
def test_missing_ocr_disables_timestamp_checks_but_not_frame_checks(video_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(video_module, "tesseract_command", lambda: None)
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze(
        "EVD-NOOCR", video_dir / "CCTV-DUPLICATE-FRAME.mp4")
    assert one(findings, "timestamp_ocr_unavailable").status == "inconclusive"
    assert one(findings, "duplicate_frame").location["frame_indices"] == [31]
    assert "timestamp_second_frame_count" not in cats(findings)


def test_clean_clip_without_ocr_admits_timestamp_check_was_not_run(video_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(video_module, "tesseract_command", lambda: None)
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze(
        "EVD-NOOCR2", video_dir / "CCTV-BASE.mp4")
    summary = one(findings, "frame_continuity_checks")
    assert "burned-in timestamp" in " ".join(summary.observations[-1:])


def test_broken_tesseract_binary_is_handled(video_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("TESSERACT_CMD", str(tmp_path / "no-such-tesseract"))
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze(
        "EVD-BADOCR", video_dir / "CCTV-BASE.mp4")
    assert one(findings, "timestamp_ocr_unavailable").status == "inconclusive"


def test_ocr_disabled_flag(video_dir, tmp_path):
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False).analyze(
        "EVD-OFF", video_dir / "CCTV-BASE.mp4")
    assert "OCR was disabled" in one(findings, "timestamp_ocr_unavailable").observations[0]


@needs_ocr
def test_video_without_overlay_reports_no_text(tmp_path):
    import cv2
    path = tmp_path / "plain.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for n in range(30):
        frame = np.full((180, 320, 3), 40, np.uint8)
        cv2.rectangle(frame, (10 + 4 * n, 60), (50 + 4 * n, 110), (0, 200, 200), -1)
        writer.write(frame)
    writer.release()
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-PLAIN", path)
    assert one(findings, "timestamp_ocr_no_text").status == "inconclusive"
    assert not any(f.status in SUSPICIOUS for f in findings)


# -------------------------------------------------- real-world-ish input variants
@needs_ocr
def test_evidence_stored_with_bin_extension_is_analyzed_by_content(video_dir, tmp_path):
    stored = tmp_path / "EVD-0123.bin"
    shutil.copy(video_dir / "CCTV-DUPLICATE-FRAME.mp4", stored)
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-BIN", stored)
    assert one(findings, "duplicate_frame").location["frame_indices"] == [31]


@needs_ocr
def test_bottom_time_only_overlay_is_read(tmp_path):
    import cv2
    path = tmp_path / "bottom.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for n in range(60):
        frame = np.full((360, 640, 3), 45, np.uint8)
        cv2.rectangle(frame, (70 + 3 * n, 120), (150 + 3 * n, 220), (0, 180, 220), -1)
        cv2.putText(frame, f"10:15:{n // 10:02d}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-BOTTOM", path)
    assert cats(findings) == ["frame_continuity_checks"]
    metrics = json.loads(next((tmp_path / "art").glob("*.json")).read_text())
    assert [t["frame"] for t in metrics["timestamp_transitions"]] == [0, 10, 20, 30, 40, 50]


# --------------------------------------------------------- pure-function units
def test_parse_timestamp_variants():
    assert parse_timestamp("2026-10-17 10:15:22") == datetime(2026, 10, 17, 10, 15, 22)
    assert parse_timestamp("10:15:22") == datetime(2000, 1, 1, 10, 15, 22)
    assert parse_timestamp("2026/10/17  10:15:22") == datetime(2026, 10, 17, 10, 15, 22)
    assert parse_timestamp("2026-13-45 10:15:22") is None  # impossible date
    assert parse_timestamp("25:61:61") is None
    assert parse_timestamp("no digits here") is None


def test_split_periodic_separates_grid_from_lone_outlier():
    period, periodic, residual = split_periodic([12, 24, 36, 48])
    assert (period, periodic, residual) == (12, [12, 24, 36, 48], [])
    period, periodic, residual = split_periodic([12, 24, 30, 36, 48])
    assert period == 12 and residual == [30]
    assert split_periodic([5, 9]) == (None, [], [5, 9])
    assert split_periodic([]) == (None, [], [])


def test_group_consecutive():
    assert group_consecutive([5, 6, 7, 20, 22, 23]) == [[5, 6, 7], [20], [22, 23]]


def _reads(spec, fps=10):
    """spec: list of (frame, seconds_offset, confidence)."""
    base = datetime(2026, 10, 17, 10, 15, 0)
    return [{"frame": f, "text": "", "confidence": c, "parsed": (base + timedelta(seconds=s)).isoformat()}
            for f, s, c in spec]


def _ts(tmp_path, spec, fps=10.0):
    analyzer = VideoForensicsAnalyzer(artifact_dir=tmp_path)
    sig = {"reads": _reads(spec), "info": {"fps": fps}}
    return analyzer._timestamp_checks("E", sig, {}, 0, [])


def test_isolated_ocr_misread_is_excluded_not_reported_as_a_jump(tmp_path):
    spec = [(0, 0, 95), (10, 1, 95), (20, 2, 95), (30, 7, 95), (40, 4, 95), (50, 5, 95), (60, 6, 95)]
    findings, anomalies = _ts(tmp_path, spec)  # frame 30 misread as +7 s but neighbours agree
    assert anomalies == 0 and not findings


def test_low_confidence_reads_are_dropped(tmp_path):
    spec = [(0, 0, 95), (10, 1, 95), (20, 2, 95), (30, 9, 20), (40, 4, 95), (50, 5, 95), (60, 6, 95)]
    findings, anomalies = _ts(tmp_path, spec)
    # The bad read at frame 30 has low confidence so it is ignored; frame 40 then reads +4 s
    # after frame 20's +2 s over 20 frames (2 s), which is consistent.
    assert anomalies == 0


def test_real_jump_is_reported_when_both_sides_agree(tmp_path):
    spec = [(0, 0, 95), (10, 1, 95), (20, 2, 95), (30, 11, 95), (40, 12, 95), (50, 13, 95)]
    findings, anomalies = _ts(tmp_path, spec)
    assert anomalies == 1 and findings[0].category == "timestamp_discontinuity"
    assert findings[0].location["frame_pair"] == [29, 30]


def test_backwards_clock_is_reported(tmp_path):
    spec = [(0, 10, 95), (10, 11, 95), (20, 12, 95), (30, 5, 95), (40, 6, 95), (50, 7, 95)]
    findings, anomalies = _ts(tmp_path, spec)
    assert any(f.category == "timestamp_discontinuity" and f.location["observed_seconds"] < 0 for f in findings)


def test_variable_frame_timing_is_a_pattern_not_many_anomalies(tmp_path):
    frames = [0, 10, 21, 31, 43, 53, 64, 74, 86]
    spec = [(f, i, 95) for i, f in enumerate(frames)]
    findings, anomalies = _ts(tmp_path, spec)
    assert anomalies == 0
    assert [f.category for f in findings] == ["variable_frame_timing_pattern"]
    assert findings[0].status == "inconclusive"


def test_too_few_timestamp_changes_is_inconclusive(tmp_path):
    findings, anomalies = _ts(tmp_path, [(0, 0, 95), (10, 1, 95)])
    assert anomalies == 0 and findings[0].category == "timestamp_ocr_insufficient"
    assert findings[0].status == "inconclusive"


def test_zero_motion_floor_on_static_clip_does_not_divide_by_zero(video_dir, tmp_path):
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False, min_motion=0.0).analyze(
        "EVD-ZERO", video_dir / "CCTV-STATIC-CONTROL.mp4")
    for f in findings:
        Finding.model_validate_json(f.model_dump_json())


# ------------------------------------------------ real-DVR style containers and OCR limits
import shutil as _shutil
import subprocess as _subprocess


def _has_libx265() -> bool:
    if _shutil.which("ffmpeg") is None:
        return False
    out = _subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx265" in out


needs_hevc = pytest.mark.skipif(not _has_libx265(), reason="ffmpeg with libx265 not installed")


def _remux(src, dst, fmt):
    audio = ["-c:a", "pcm_mulaw"] if fmt == "mpegts" else ["-c:a", "mp2", "-strict", "-2"]
    _subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                     "-t", "6", "-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p",
                     *audio, "-f", fmt, str(dst)], check=True, capture_output=True)


def test_sniff_recognises_dvr_container_signatures(tmp_path):
    from app.pipeline import sniff_kind
    cases = {"ps": (b"\x00\x00\x01\xba" + b"\x44" * 12, "video"),
             "ts": ((b"\x47" + b"\x00" * 187) * 3, "video"),
             "mp4": (b"\x00\x00\x00\x20ftypisom" + b"\0" * 8, "video"),
             "jpg": (b"\xff\xd8\xff\xe0" + b"\0" * 12, "image"),
             "text": (b"hello world, not media" * 30, None),
             "fake_ts": (b"\x47" + b"\x00" * 600, None)}
    for name, (data, expected) in cases.items():
        (tmp_path / name).write_bytes(data)
        assert sniff_kind(tmp_path / name) == expected, name


@needs_ocr
@needs_hevc
@pytest.mark.parametrize("fmt", ["mpeg", "mpegts"])
def test_hevc_program_and_transport_streams_named_mp4_are_analysed(video_dir, tmp_path, fmt):
    """A DVR export is often an MPEG-PS/TS file with HEVC video, saved with an .mp4 name."""
    import json
    from app.analyzers.video import VideoForensicsAnalyzer
    from app.pipeline import sniff_kind
    clip = tmp_path / f"dvr-{fmt}.mp4"
    _remux(video_dir / "CCTV-BASE.mp4", clip, fmt)
    assert sniff_kind(clip) == "video"
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-DVR", clip)
    assert not [f for f in findings if f.status in ("suspicious_indicator", "inconsistency")]
    metrics = json.loads((tmp_path / "art" / findings[0].location["artifact_id"]).read_text())
    assert metrics["video"]["fourcc"].lower() in ("hevc", "hev1", "h265")
    assert [t["timestamp"][-8:] for t in metrics["timestamp_transitions"]] == \
        [f"10:15:0{i}" for i in range(6)]


@needs_ocr
def test_ocr_call_limit_is_reported_and_blocks_a_partial_clock_span(video_dir, tmp_path):
    import json
    from app.analyzers.video import VideoForensicsAnalyzer
    from app.correlation import ClockSpec, ObservationUnavailable
    from app.correlation_extractors import video_clock_observation
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", max_ocr_calls=10).analyze(
        "EVD-CAP", video_dir / "CCTV-BASE.mp4")
    incomplete = [f for f in findings if f.category == "timestamp_ocr_incomplete"]
    assert len(incomplete) == 1 and incomplete[0].status == "inconclusive"
    assert "10" in incomplete[0].observations[0]
    metrics = json.loads((tmp_path / "art" / findings[0].location["artifact_id"]).read_text())
    assert metrics["ocr_capped_at_frame"] is not None
    clock = ClockSpec(clock_id="dvr", utc_offset_minutes=0, uncertainty_s=0.5, synchronized_to="NTP", asserted_by="x")
    obs = video_clock_observation("EVD-CAP", findings, tmp_path / "art", clock)
    assert isinstance(obs, ObservationUnavailable) and "read only up to frame" in obs.reason


@needs_ocr
def test_default_limit_is_not_hit_by_a_normal_clip_and_staged_vote_is_cheap(video_findings, video_dir, tmp_path):
    import json
    from app.analyzers.video import VideoForensicsAnalyzer
    findings = VideoForensicsAnalyzer(artifact_dir=tmp_path / "art").analyze("EVD-N", video_dir / "CCTV-BASE.mp4")
    metrics = json.loads((tmp_path / "art" / findings[0].location["artifact_id"]).read_text())
    assert metrics["ocr_capped_at_frame"] is None
    assert metrics["ocr_calls"] <= 6 * 4   # 6 clock changes, ~3 calls each when the three passes agree


# ------------------------------------------- legitimate repetition from frame-rate conversion
def _gen():
    import importlib.util
    from tests.conftest import ROOT
    spec = importlib.util.spec_from_file_location("gen_dup", ROOT / "scripts" / "generate_controlled_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clip(tmp_path, name, order):
    """Write a clip whose i-th frame is distinct frame order[i] (repeats = repeated frames)."""
    import cv2
    gen = _gen()
    cache = {}
    path = tmp_path / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for n in order:
        cache.setdefault(n, gen.render_cctv_frame(n, n // 10))
        writer.write(cache[n])
    writer.release()
    return path


def _analyze(path, tmp_path):
    return VideoForensicsAnalyzer(artifact_dir=tmp_path / "art", enable_ocr=False).analyze("EVD-D", path)


def _upconvert(n_distinct, every):
    order, k = [], 0
    for i in range(n_distinct):
        order.append(i)
        if (i + 1) % every == 0:
            order.append(i)
    return order


def test_regular_repetition_is_reported_as_one_pattern_not_many_indicators(tmp_path):
    findings = _analyze(_clip(tmp_path, "regular", _upconvert(60, 6)), tmp_path)
    assert not [f for f in findings if f.status in SUSPICIOUS], cats(findings)
    pattern = one(findings, "periodic_duplicate_pattern")
    assert pattern.status == "inconclusive" and pattern.location["period_frames"] == 7
    assert pattern.location["repeat_count"] >= 8 and pattern.confidence_rationale


def test_real_duplicate_hidden_among_regular_repeats_is_still_reported(tmp_path):
    order = _upconvert(60, 6)
    extra = 33                                           # an extra repeat that is not on the 7-frame grid
    at = order.index(extra) + 1
    assert order[at] != extra
    order.insert(at, extra)
    findings = _analyze(_clip(tmp_path, "regular_plus_edit", order), tmp_path)
    one(findings, "periodic_duplicate_pattern")
    dup = one(findings, "duplicate_frame")
    assert dup.location["frame_indices"] == [at]


def test_irregular_widespread_repetition_is_a_pattern_not_dozens_of_indicators(tmp_path):
    order = list(range(100))
    for pos in (5, 9, 20, 26, 41, 47, 60, 71, 77, 92):   # irregular spacing, 10 repeats
        order.insert(order.index(pos) + 1, pos)
    findings = _analyze(_clip(tmp_path, "irregular", order), tmp_path)
    assert not [f for f in findings if f.status in SUSPICIOUS], cats(findings)
    pattern = one(findings, "frame_duplication_pattern")
    assert pattern.status == "inconclusive" and pattern.location["event_count"] >= 6


def test_a_few_isolated_repeats_are_still_individual_indicators(tmp_path):
    order = list(range(80))
    for pos in (10, 35, 61):
        order.insert(order.index(pos) + 1, pos)
    findings = _analyze(_clip(tmp_path, "few", order), tmp_path)
    assert cats(findings).count("duplicate_frame") == 3


def test_mostly_repeated_clip_is_not_mislabelled_as_a_static_scene(tmp_path):
    order = [i for i in range(30) for _ in range(3)]      # every frame shown three times (10 -> 30 fps)
    findings = _analyze(_clip(tmp_path, "triple", order), tmp_path)
    assert "static_scene_limited_analysis" not in cats(findings)
    assert not [f for f in findings if f.status in SUSPICIOUS], cats(findings)
