"""End-to-end through the real API: upload -> hash check -> analysis -> correlation -> audit chain."""
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from tests.conftest import tesseract_missing

pytestmark = pytest.mark.skipif(tesseract_missing(), reason="Tesseract not installed")

LINK = {"link_id": "LINK-1", "subject_evidence_id": None, "reference_evidence_id": None,
        "relation": "captured_during", "asserted_by": "investigator A. Rao",
        "basis": "Photo taken from the corridor covered by this DVR channel (case note 12)"}
CAMERA = {"clock_id": "phone", "utc_offset_minutes": 330, "uncertainty_s": 0.5, "synchronized_to": "NTP",
          "asserted_by": "case record"}
DVR = {"clock_id": "dvr", "utc_offset_minutes": 330, "uncertainty_s": 0.5, "synchronized_to": "NTP",
       "asserted_by": "case record"}


@pytest.fixture()
def env(tmp_path, video_dir, photos):
    app = create_app(db_path=tmp_path / "data" / "audit.db", evidence_dir=tmp_path / "data" / "evidence",
                     private_key_path=tmp_path / "keys" / "k.pem", anchor_path=tmp_path / "trust" / "head.json",
                     artifact_dir=tmp_path / "data" / "artifacts")
    with TestClient(app) as client:
        yield client, tmp_path, video_dir, app


def upload(client, path: Path, mime="application/octet-stream"):
    r = client.post("/api/v1/evidence", files={"file": (path.name, path.read_bytes(), mime)})
    assert r.status_code == 201, r.text
    return r.json()


def run(client, video_name, photo_name, *, link=True, subject_clock=CAMERA, reference_clock=DVR, base=None):
    video = upload(client, base / video_name)
    photo = upload(client, base / photo_name)
    for e in (video, photo):
        assert client.post(f"/api/v1/evidence/{e['evidence_id']}/analyze").status_code == 200
    body = {"subject_evidence_id": photo["evidence_id"], "reference_evidence_id": video["evidence_id"],
            "subject_clock": subject_clock, "reference_clock": reference_clock}
    if link:
        body["link"] = {**LINK, "subject_evidence_id": photo["evidence_id"],
                        "reference_evidence_id": video["evidence_id"]}
    return video, photo, client.post("/api/v1/correlations", json=body)


def events(tmp_path):
    with sqlite3.connect(tmp_path / "data" / "audit.db") as con:
        return [json.loads(r[0]) for r in con.execute("SELECT event_json FROM audit_events ORDER BY sequence")]


def test_consistent_photo_goes_through_whole_pipeline_and_is_audited(env):
    client, tmp, base, _ = env
    video, photo, r = run(client, "CCTV-BASE.mp4", "IMG-EXIF-INCLIP.jpg", base=base)
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["result"]["outcome"] == "temporally_consistent"
    assert out["finding"]["status"] == "no_anomaly_detected"
    # measured from the files, not supplied
    assert out["result"]["reference"]["kind"] == "video_overlay_clock"
    assert out["result"]["subject"]["source_artifact"]["sha256"]
    # audit trail: acquisition -> integrity -> analysis -> correlation, and the result points at its own event
    types = [e["event_type"] for e in events(tmp)]
    assert types.count("evidence_acquired") == 2 and types.count("analysis_completed") == 2
    assert types[-1] == "correlation_completed"
    ref = out["result"]["audit_references"][0]
    last = events(tmp)[-1]
    assert ref["sequence"] == last["sequence"] and ref["event_hash"] == last["event_hash"]
    assert last["details"]["digest"] == out["digest"]
    assert last["details"]["subject_sha256"] == photo["sha256"] and last["details"]["reference_sha256"] == video["sha256"]
    assert client.get("/api/v1/audit/verify").json()["valid"] is True
    # retrievable later, identical digest
    again = client.get(f"/api/v1/correlations/{out['result']['correlation_id']}").json()
    assert again["digest"] == out["digest"]


def test_contradiction_candidate_is_not_a_tamper_verdict_and_keeps_context(env):
    client, tmp, base, _ = env
    _, _, r = run(client, "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", base=base)
    out = r.json()
    assert out["result"]["outcome"] == "contradiction_candidate"
    assert out["finding"]["status"] == "inconsistency" and out["finding"]["severity"] == "medium"
    blob = json.dumps(out).lower()
    assert "never a tampering verdict" in blob and "not a finding that either item was altered" in blob
    assert out["result"]["alternative_explanations"] and out["result"]["clock_assumptions"]
    assert out["result"]["supporting_findings"]            # source findings preserved
    assert any(n["type"] == "audit_event" for n in out["graph"]["nodes"])
    assert client.get("/api/v1/audit/verify").json()["valid"] is True


def test_no_link_is_not_comparable_but_still_logged(env):
    client, tmp, base, _ = env
    _, _, r = run(client, "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", link=False, base=base)
    out = r.json()
    assert out["result"]["outcome"] == "not_comparable"
    assert out["finding"]["status"] == "inconclusive"
    assert events(tmp)[-1]["event_type"] == "correlation_completed"


def test_unsynchronised_clock_is_not_comparable(env):
    client, _, base, _ = env
    unsynced = {**CAMERA, "synchronized_to": None}
    _, _, r = run(client, "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", subject_clock=unsynced, base=base)
    assert r.json()["result"]["outcome"] == "not_comparable"


def test_tampered_stored_evidence_is_refused_and_logged(env):
    client, tmp, base, _ = env
    photo = upload(client, base / "IMG-EXIF-INCLIP.jpg")
    stored = tmp / "data" / "evidence" / f"{photo['evidence_id']}.bin"
    stored.chmod(0o644)
    stored.write_bytes(stored.read_bytes() + b"x")
    r = client.post(f"/api/v1/evidence/{photo['evidence_id']}/analyze")
    assert r.status_code == 409
    types = [e["event_type"] for e in events(tmp)]
    assert "operation_refused" in types and "analysis_completed" not in types
    assert client.get("/api/v1/audit/verify").json()["valid"] is True   # the log itself is still intact


def test_altered_artifact_is_detected_even_if_stored_findings_are_rewritten_to_match(env):
    client, tmp, base, _ = env
    video = upload(client, base / "CCTV-BASE.mp4")
    photo = upload(client, base / "IMG-EXIF-INCLIP.jpg")
    for e in (video, photo):
        client.post(f"/api/v1/evidence/{e['evidence_id']}/analyze")
    artifact = next((tmp / "data" / "artifacts").glob("*frame-metrics.json"))
    doc = json.loads(artifact.read_text())
    doc["timestamp_transitions"] = [{**t, "timestamp": t["timestamp"].replace("10:15", "03:40")}
                                    for t in doc["timestamp_transitions"]]
    artifact.write_text(json.dumps(doc))
    body = {"subject_evidence_id": photo["evidence_id"], "reference_evidence_id": video["evidence_id"],
            "subject_clock": CAMERA, "reference_clock": DVR,
            "link": {**LINK, "subject_evidence_id": photo["evidence_id"], "reference_evidence_id": video["evidence_id"]}}
    out = client.post("/api/v1/correlations", json=body).json()["result"]
    assert out["outcome"] == "not_comparable"
    assert "SHA-256" in " ".join(out["reasons"])
    # now also rewrite the stored findings + artifact hash so the stores agree with each other
    new_hash = __import__("hashlib").sha256(artifact.read_bytes()).hexdigest()
    with sqlite3.connect(tmp / "data" / "audit.db") as con:
        raw = con.execute("SELECT findings_json FROM analyses WHERE evidence_id=?", (video["evidence_id"],)).fetchone()[0]
        old = json.loads(raw)[0]["location"]["artifact_sha256"]
        con.execute("UPDATE analyses SET findings_json=? WHERE evidence_id=?",
                    (raw.replace(old, new_hash), video["evidence_id"]))
    out = client.post("/api/v1/correlations", json=body).json()["result"]
    assert out["outcome"] == "not_comparable"          # the audit log still holds the original hashes
    assert "audit log" in " ".join(out["reasons"])
    # an attacker who also rewrites the stored findings hash still disagrees with the audit event
    import hashlib
    with sqlite3.connect(tmp / "data" / "audit.db") as con:
        raw = con.execute("SELECT findings_json FROM analyses WHERE evidence_id=?", (video["evidence_id"],)).fetchone()[0]
        recomputed = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"))
        con.execute("UPDATE analyses SET findings_json=?, findings_sha256=? WHERE evidence_id=?",
                    (recomputed, hashlib.sha256(recomputed.encode()).hexdigest(), video["evidence_id"]))
    out = client.post("/api/v1/correlations", json=body).json()["result"]
    assert out["outcome"] == "not_comparable"
    assert "audit log" in " ".join(out["reasons"])


def test_error_responses(env, tmp_path):
    client, _, _, _ = env
    assert client.post("/api/v1/evidence/EVD-missing/analyze").status_code == 404
    junk = tmp_path / "notes.txt"
    junk.write_bytes(b"just some text, not media")
    e = upload(client, junk, "text/plain")
    assert client.post(f"/api/v1/evidence/{e['evidence_id']}/analyze").status_code == 415
    assert client.get("/api/v1/correlations/COR-none").status_code == 404


def test_missing_frame_metrics_artifact_makes_correlation_not_comparable(env):
    client, tmp, base, _ = env
    video = upload(client, base / "CCTV-BASE.mp4")
    photo = upload(client, base / "IMG-EXIF-INCLIP.jpg")

    # Analyze both evidence files first.
    for evidence in (video, photo):
        response = client.post(
            f"/api/v1/evidence/{evidence['evidence_id']}/analyze"
        )
        assert response.status_code == 200, response.text

    # Delete the generated frame-metrics artifact.
    artifact = next(
        (tmp / "data" / "artifacts").glob("*frame-metrics.json")
    )
    artifact.unlink()

    # Prepare the correlation request.
    body = {
        "subject_evidence_id": photo["evidence_id"],
        "reference_evidence_id": video["evidence_id"],
        "subject_clock": CAMERA,
        "reference_clock": DVR,
        "link": {
            **LINK,
            "subject_evidence_id": photo["evidence_id"],
            "reference_evidence_id": video["evidence_id"],
        },
    }

    # Correlation should complete without claiming comparability.
    response = client.post("/api/v1/correlations", json=body)
    assert response.status_code == 201, response.text

    result = response.json()["result"]

    assert result["outcome"] == "not_comparable"
    assert any(
        "artifact" in reason.lower() and "missing" in reason.lower()
        for reason in result["reasons"]
    )

    # Verify audit logging and chain integrity.
    assert events(tmp)[-1]["event_type"] == "correlation_completed"
    assert client.get("/api/v1/audit/verify").json()["valid"] is True
def test_corrupted_frame_metrics_artifact_makes_correlation_not_comparable(env):
    client, tmp, base, _ = env
    video = upload(client, base / "CCTV-BASE.mp4")
    photo = upload(client, base / "IMG-EXIF-INCLIP.jpg")

    # Analyze both evidence files.
    for evidence in (video, photo):
        response = client.post(
            f"/api/v1/evidence/{evidence['evidence_id']}/analyze"
        )
        assert response.status_code == 200, response.text

    # Corrupt the frame-metrics JSON artifact.
    artifact = next(
        (tmp / "data" / "artifacts").glob("*frame-metrics.json")
    )
    artifact.write_text("{ this is not valid JSON !!!", encoding="utf-8")

    body = {
        "subject_evidence_id": photo["evidence_id"],
        "reference_evidence_id": video["evidence_id"],
        "subject_clock": CAMERA,
        "reference_clock": DVR,
        "link": {
            **LINK,
            "subject_evidence_id": photo["evidence_id"],
            "reference_evidence_id": video["evidence_id"],
        },
    }

    # Correlation should handle the malformed artifact without crashing.
    response = client.post("/api/v1/correlations", json=body)
    assert response.status_code == 201, response.text

    result = response.json()["result"]
    assert result["outcome"] == "not_comparable"

    # The reason should identify the unusable artifact.
    reasons = " ".join(result["reasons"]).lower()
    assert "artifact" in reasons
    assert any(
        term in reasons
        for term in ("invalid", "unreadable", "json", "parse", "corrupt", "sha-256")
    )

    # The correlation must be logged and the audit chain remain valid.
    assert events(tmp)[-1]["event_type"] == "correlation_completed"
    assert client.get("/api/v1/audit/verify").json()["valid"] is True
