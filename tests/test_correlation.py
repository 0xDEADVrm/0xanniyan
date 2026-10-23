"""Correlation engine: unit tests on controlled observations, plus extraction from real files."""
import importlib.util
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.correlation import (ClockSpec, CorrelationResult, EventLink, Interval, Observation,
                             ObservationUnavailable, correlate)
from app.correlation_extractors import image_exif_observation, video_clock_observation
from tests.conftest import ROOT, ffmpeg_missing, tesseract_missing

T0 = datetime(2026, 10, 17, 10, 15, 0)


def clock(cid="A", offset=0, unc=0.5, sync="NTP", by="case record"):
    return ClockSpec(clock_id=cid, utc_offset_minutes=offset, uncertainty_s=unc, synchronized_to=sync, asserted_by=by)


def obs(eid, start_s, end_s, clk=None, *, extra=None, gaps=(), notes=()):
    ivs = [Interval(start=T0 + timedelta(seconds=a), end=T0 + timedelta(seconds=b))
           for a, b in ([(start_s, end_s)] + (extra or []))]
    return Observation(observation_id=f"OBS-{eid}", evidence_id=eid, kind="test_clock", clock=clk or clock("A"),
                       intervals=ivs, resolution_s=1.0, notes=list(notes),
                       gaps=[Interval(start=T0 + timedelta(seconds=a), end=T0 + timedelta(seconds=b)) for a, b in gaps])


def link(rel="captured_during", subject="P", reference="V", **kw):
    return EventLink(link_id="L1", subject_evidence_id=subject, reference_evidence_id=reference, relation=rel,
                     asserted_by="analyst", basis="same scene, photographed from the camera's location", **kw)


# two distinct synchronised clocks => tolerance = 0.5 + 0.5 = 1 s
def pair(photo_start, photo_end=None, video=(0, 6), photo_clk=None, video_clk=None, **kw):
    return correlate(link(), obs("P", photo_start, photo_end if photo_end is not None else photo_start + 1,
                                 photo_clk or clock("camera")), obs("V", *video, video_clk or clock("dvr")), **kw)


# ----------------------------------------------------------------- three outcomes
def test_inside_recorded_span_is_consistent():
    r = pair(4)
    assert r.outcome == "temporally_consistent" and r.computed["distance_s"] == 0


def test_inside_tolerance_is_consistent_and_boundary_is_inclusive():
    assert pair(7).outcome == "temporally_consistent"        # 1 s from span end, tolerance 1 s
    r = pair(7.01)
    assert r.outcome == "contradiction_candidate"
    assert r.computed["margin_s"] == pytest.approx(0.01)


def test_beyond_tolerance_is_contradiction_candidate_with_numbers():
    r = pair(100)
    assert r.outcome == "contradiction_candidate"
    assert r.computed["distance_s"] == 94 and r.computed["tolerance_s"] == 1.0 and r.computed["margin_s"] == 93
    assert r.computed["tolerance_components"]["clock_uncertainty_s"] == 1.0


def test_stated_extra_tolerance_widens_the_test():
    assert pair(20).outcome == "contradiction_candidate"
    assert pair(20, stated_tolerance_s=30).outcome == "temporally_consistent"
    with pytest.raises(ValueError):
        pair(20, stated_tolerance_s=-1)


def test_same_clock_has_zero_clock_tolerance():
    r = correlate(link(), obs("P", 7, 8, clock("X")), obs("V", 0, 6, clock("X")))
    assert r.outcome == "contradiction_candidate" and r.computed["tolerance_s"] == 0
    assert any("same clock" in a for a in r.clock_assumptions)


# ------------------------------------------------------------ link requirements
def test_no_link_is_not_comparable():
    r = correlate(None, obs("P", 1, 2), obs("V", 0, 6))
    assert r.outcome == "not_comparable" and "explicit link" in r.reasons[0]


def test_link_naming_other_items_is_not_comparable():
    r = correlate(link(subject="P", reference="OTHER"), obs("P", 1, 2), obs("V", 0, 6))
    assert r.outcome == "not_comparable" and "does not name" in r.reasons[0]


def test_swapped_roles_are_not_comparable_and_self_link_rejected():
    assert correlate(link(subject="V", reference="P"), obs("P", 1, 2), obs("V", 0, 6)).outcome == "not_comparable"
    assert correlate(link(subject="P", reference="P"), obs("P", 1, 2), obs("P", 0, 6)).outcome == "not_comparable"


def test_link_requires_attribution_and_basis():
    with pytest.raises(ValueError):
        EventLink(link_id="L", subject_evidence_id="P", reference_evidence_id="V", relation="captured_during",
                  asserted_by="  ", basis="x")
    with pytest.raises(ValueError):
        EventLink(link_id="L", subject_evidence_id="P", reference_evidence_id="V", relation="captured_during",
                  asserted_by="a", basis="")


def test_same_instant_needs_single_intervals():
    r = correlate(link("same_instant"), obs("P", 1, 2), obs("V", 0, 3, extra=[(10, 12)]))
    assert r.outcome == "not_comparable" and "single time interval" in r.reasons[0]
    assert correlate(link("same_instant"), obs("P", 1, 2), obs("V", 0, 3)).outcome == "temporally_consistent"


# ------------------------------------------------------------ clock requirements
@pytest.mark.parametrize("photo_clk,needle", [
    (clock("camera", offset=None), "UTC offset"),
    (clock("camera", unc=None), "Uncertainty"),
    (clock("camera", sync=None), "synchronisation is not asserted"),
    (clock("camera", sync="GPS"), "different references"),
])
def test_unestablished_clock_relationship_is_not_comparable(photo_clk, needle):
    r = pair(100, photo_clk=photo_clk)  # would be a huge disagreement if the clocks were comparable
    assert r.outcome == "not_comparable"
    assert any(needle in x for x in r.reasons), r.reasons


def test_same_clock_id_with_conflicting_descriptions_is_not_comparable():
    r = correlate(link(), obs("P", 1, 2, clock("X", offset=0)), obs("V", 0, 6, clock("X", offset=60)))
    assert r.outcome == "not_comparable" and "inconsistent" in " ".join(r.reasons)


def test_utc_offsets_are_applied():
    # Camera shows local IST 15:45:04 (UTC+5:30); recorder clock is UTC. Same instant => consistent.
    photo = obs("P", 4 + 5 * 3600 + 1800, 5 + 5 * 3600 + 1800, clock("camera", offset=330))
    r = correlate(link(), photo, obs("V", 0, 6, clock("dvr", offset=0)))
    assert r.outcome == "temporally_consistent"
    # The naive comparison without offsets would be a 5.5 h disagreement; wrong offset must be caught.
    wrong = obs("P", 4 + 5 * 3600 + 1800, 5 + 5 * 3600 + 1800, clock("camera", offset=0))
    r2 = correlate(link(), wrong, obs("V", 0, 6, clock("dvr", offset=0)))
    assert r2.outcome == "contradiction_candidate"


def test_unavailable_observation_is_not_comparable_with_reason():
    gone = ObservationUnavailable(evidence_id="V", kind="video_overlay_clock", reason="the overlay was unreadable")
    r = correlate(link(), obs("P", 1, 2), gone)
    assert r.outcome == "not_comparable" and "overlay was unreadable" in r.reasons[0]


# ------------------------------------------------------------------ policy
def test_contradiction_is_never_a_tamper_verdict():
    r = pair(100)
    f = r.to_finding("F-1")
    assert f.status == "inconsistency" and f.status != "suspicious_indicator"
    assert f.category == "cross_modal_timestamp_contradiction_candidate"
    assert len(r.alternative_explanations) >= 4
    assert any("clock" in a.lower() for a in r.alternative_explanations)
    assert any("link may be wrong" in a for a in r.alternative_explanations)
    text = " ".join(r.reasons + f.observations).lower()
    assert "tampered" not in text and "forged" not in text and "manipulated" not in text
    assert "never a tampering verdict" in r.verdict_policy


def test_findings_validate_for_all_three_outcomes():
    cases = [pair(4), pair(100), correlate(None, obs("P", 1, 2), obs("V", 0, 6))]
    got = [c.to_finding(f"F-{i}") for i, c in enumerate(cases)]
    assert [g.status for g in got] == ["no_anomaly_detected", "inconsistency", "inconclusive"]
    assert got[2].confidence_rationale and got[1].confidence_rationale
    assert all(g.limitations for g in got)


def test_limitations_always_state_that_clock_assertions_are_unverified():
    for r in (pair(4), pair(100)):
        assert any("not independently verified" in x for x in r.limitations)


def test_timezone_like_difference_is_called_out_as_alternative():
    r = pair(3600)
    assert any("time-zone" in a for a in r.alternative_explanations)
    assert not any("time-zone" in a for a in pair(100).alternative_explanations)


def test_photo_inside_clock_gap_names_the_gap_explanation():
    video = obs("V", 0, 3, clock("dvr"), extra=[(11, 14)], gaps=[(3, 11)])
    r = correlate(link(), obs("P", 7, 8, clock("camera")), video)
    assert r.outcome == "contradiction_candidate" and r.computed["distance_s"] == 3
    assert "skips this period" in r.alternative_explanations[0]


def test_supporting_findings_and_digest_and_graph():
    from app.schemas import Finding
    sup = Finding(finding_id="F-S", evidence_id="V", modality="video", detector="d", category="timestamp_discontinuity",
                  severity="medium", status="suspicious_indicator")
    r = pair(100, supporting_findings=[sup])
    assert r.supporting_findings[0]["finding_id"] == "F-S"
    d1 = r.digest()
    r.audit_references = [{"sequence": 3, "event_type": "x", "event_hash": "ab" * 32}]
    assert r.digest() == d1                       # audit references are not part of the digest
    g = r.evidence_graph()
    ids = {n["id"] for n in g["nodes"]}
    assert {"evidence:P", "evidence:V", f"correlation:{r.correlation_id}", "link:L1", "audit:3"} <= ids
    assert all(e["from"] in ids and e["to"] in ids for e in g["edges"])
    json.dumps(r.model_dump(mode="json"))          # serialisable


# ------------------------------------------------- extraction from real files
@pytest.fixture(scope="session")
def photos(video_dir):
    spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "generate_controlled_evidence.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.OUT = video_dir
    gen.make_images()
    return video_dir


needs_ocr = pytest.mark.skipif(tesseract_missing(), reason="Tesseract not installed")



@needs_ocr
def test_video_observation_from_real_analysis(video_findings, video_artifact_dir):
    art = video_artifact_dir
    o = video_clock_observation("V", video_findings["BASE"], art, clock("dvr"))
    assert isinstance(o, Observation) and o.source_artifact["hash_verified"]
    assert [(i.start.time().isoformat(), i.end.time().isoformat()) for i in o.intervals] == [("10:15:00", "10:15:06")]
    assert o.detail["frame_map"][0]["frames"] == [0, 59] and not o.gaps


@needs_ocr
def test_clock_jump_becomes_a_gap_with_frame_mapping(video_findings, video_artifact_dir):
    o = video_clock_observation("V", video_findings["TIMESTAMP-JUMP"], video_artifact_dir,
                                clock("dvr"))
    assert [(i.start.time().isoformat(), i.end.time().isoformat()) for i in o.intervals] == \
        [("10:15:00", "10:15:03"), ("10:15:11", "10:15:14")]
    assert [(g.start.time().isoformat(), g.end.time().isoformat()) for g in o.gaps] == [("10:15:03", "10:15:11")]
    assert [m["frames"] for m in o.detail["frame_map"]] == [[0, 29], [30, 59]]
    assert any("discontinuous" in n for n in o.notes)


@needs_ocr
def test_removed_frame_clip_keeps_one_continuous_span(video_findings, video_artifact_dir):
    o = video_clock_observation("V", video_findings["REMOVED-FRAME"], video_artifact_dir,
                                clock("dvr"))
    assert len(o.intervals) == 1 and not o.gaps


@needs_ocr
def test_altered_artifact_is_detected_by_hash(video_dir, tmp_path):
    from app.analyzers.video import VideoForensicsAnalyzer
    fs = VideoForensicsAnalyzer(artifact_dir=tmp_path).analyze("V", video_dir / "CCTV-BASE.mp4")
    aid = next(f.location["artifact_id"] for f in fs if "artifact_id" in f.location)
    path = tmp_path / aid
    data = json.loads(path.read_text())
    data["timestamp_transitions"][0]["timestamp"] = "2026-10-17T12:00:00"   # someone edits the metrics
    path.write_text(json.dumps(data))
    o = video_clock_observation("V", fs, tmp_path, clock("dvr"))
    assert isinstance(o, ObservationUnavailable) and "no longer matches" in o.reason
    r = correlate(link(), obs("P", 1, 2, clock("camera")), o)
    assert r.outcome == "not_comparable"
    path.unlink()
    assert "missing" in video_clock_observation("V", fs, tmp_path, clock("dvr")).reason


def test_video_without_clock_text_is_unavailable(tmp_path):
    from app.analyzers.video import VideoForensicsAnalyzer
    p = tmp_path / "plain.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for n in range(40):
        f = np.full((180, 320, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + 5 * n, 60), (50 + 5 * n, 120), (0, 200, 200), -1)
        w.write(f)
    w.release()
    fs = VideoForensicsAnalyzer(artifact_dir=tmp_path).analyze("V", p)
    o = video_clock_observation("V", fs, tmp_path, clock("dvr"))
    assert isinstance(o, ObservationUnavailable) and "not read reliably" in o.reason


@needs_ocr
def test_time_only_overlay_needs_a_supplied_date(tmp_path):
    from app.analyzers.video import VideoForensicsAnalyzer
    p = tmp_path / "bottom.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for n in range(60):
        f = np.full((360, 640, 3), 45, np.uint8)
        cv2.rectangle(f, (70 + 3 * n, 120), (150 + 3 * n, 220), (0, 180, 220), -1)
        cv2.putText(f, f"10:15:{n // 10:02d}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        w.write(f)
    w.release()
    fs = VideoForensicsAnalyzer(artifact_dir=tmp_path).analyze("V", p)
    assert "without a date" in video_clock_observation("V", fs, tmp_path, clock("dvr")).reason
    o = video_clock_observation("V", fs, tmp_path, clock("dvr"), assumed_date=date(2026, 10, 17))
    assert isinstance(o, Observation) and o.intervals[0].start == datetime(2026, 10, 17, 10, 15, 0)
    assert any("supplied by the case record" in n for n in o.notes)


def test_exif_observation_from_real_photo(photos):
    o = image_exif_observation("P", photos / "IMG-EXIF-INCLIP.jpg", clock("camera"))
    assert isinstance(o, Observation) and o.intervals[0].start == datetime(2026, 10, 17, 10, 15, 4)
    assert o.source_artifact["sha256"] and o.kind == "image_exif_date_time_original"
    assert any("no time-zone" in n for n in o.notes)


def test_photo_without_exif_or_unreadable_is_unavailable(photos, tmp_path):
    assert "no EXIF" in image_exif_observation("P", photos / "IMG-BASE.jpg", clock("camera")).reason
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert "could not be read" in image_exif_observation("P", bad, clock("camera")).reason


@needs_ocr
@pytest.mark.parametrize("clip,photo,outcome", [
    ("BASE", "IMG-EXIF-INCLIP", "temporally_consistent"),
    ("BASE", "IMG-EXIF-MISMATCH", "contradiction_candidate"),
    ("TIMESTAMP-JUMP", "IMG-EXIF-INGAP", "contradiction_candidate"),
    # 10:15:04 is inside the clock gap but only 1 s after the last recorded second: within the 1 s tolerance.
    ("TIMESTAMP-JUMP", "IMG-EXIF-INCLIP", "temporally_consistent"),
])
def test_real_files_end_to_end(video_findings, video_artifact_dir, photos, clip, photo, outcome):
    fs = video_findings[clip]
    ref = video_clock_observation("V", fs, video_artifact_dir, clock("dvr"))
    sub = image_exif_observation("P", photos / f"{photo}.jpg", clock("camera"))
    r = correlate(link(), sub, ref, supporting_findings=fs)
    assert r.outcome == outcome, r.reasons
    assert r.supporting_findings and r.subject.source_artifact["sha256"]
    if (clip, photo) == ("TIMESTAMP-JUMP", "IMG-EXIF-INCLIP"):
        assert any("weak" in x for x in r.reasons)   # the gap-edge match is flagged as weak, not silently accepted
    if clip == "TIMESTAMP-JUMP":   # the clip's own timestamp_discontinuity finding is preserved as support
        assert any(s["category"] == "timestamp_discontinuity" for s in r.supporting_findings)


@needs_ocr
def test_same_photo_without_link_or_with_unsynchronised_camera_is_not_comparable(video_findings, video_artifact_dir, photos):
    fs = video_findings["BASE"]
    ref = video_clock_observation("V", fs, video_artifact_dir, clock("dvr"))
    sub = image_exif_observation("P", photos / "IMG-EXIF-MISMATCH.jpg", clock("camera"))
    assert correlate(None, sub, ref).outcome == "not_comparable"
    unsynced = image_exif_observation("P", photos / "IMG-EXIF-MISMATCH.jpg", clock("camera", sync=None))
    assert correlate(link(), unsynced, ref).outcome == "not_comparable"
