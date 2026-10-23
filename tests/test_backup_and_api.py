import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from app.audit import AuditLog, export_public_key
from app.db_backup import backup_database
from app.api import create_app


def test_sqlite_backup_includes_wal_committed_data(tmp_path):
    db = tmp_path / "source.db"
    anchor = tmp_path / "trusted" / "head.json"
    log = AuditLog(db, Ed25519PrivateKey.generate(), anchor)
    log.append("one", {"value": 1})
    backup = backup_database(db, tmp_path / "backup" / "snapshot.db")
    with sqlite3.connect(backup) as con:
        row = con.execute("SELECT COUNT(*) FROM audit_events").fetchone()
    assert row[0] == 1


def test_missing_verifier_db_does_not_create_file(tmp_path):
    missing = tmp_path / "missing.db"
    pub = tmp_path / "public.pem"
    export_public_key(Ed25519PrivateKey.generate().public_key(), pub)
    import subprocess
    result = subprocess.run([
        sys.executable, "-m", "app.verify_audit", "--db", str(missing),
        "--anchor", str(tmp_path / "anchor.json"), "--public-key", str(pub),
    ], capture_output=True, text=True)
    assert result.returncode == 1
    assert not missing.exists()
    assert json.loads(result.stdout)["valid"] is False


def test_upload_registers_hash_and_audit_event(tmp_path, monkeypatch):
    trusted_anchor = tmp_path / "external-trust" / "head.json"
    app = create_app(
        db_path=tmp_path / "audit.db", evidence_dir=tmp_path / "evidence",
        private_key_path=tmp_path / "private" / "key.pem", anchor_path=trusted_anchor,
        max_upload_bytes=1024,
    )
    payload = b"controlled test evidence\x00\x01"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evidence",
            files={"file": ("../../proof.bin", payload, "application/octet-stream")},
        )
        assert response.status_code == 201, response.text
        data = response.json()
        assert data["original_filename"] == "proof.bin"
        assert data["sha256"] == hashlib.sha256(payload).hexdigest()
        assert data["size_bytes"] == len(payload)
        stored = Path(data_path := str(tmp_path / "evidence" / f"{data['evidence_id']}.bin"))
        assert stored.read_bytes() == payload
    with sqlite3.connect(tmp_path / "audit.db") as con:
        registered = con.execute("SELECT sha256 FROM evidence_records WHERE evidence_id = ?", (data["evidence_id"],)).fetchone()
        audit = con.execute("SELECT event_json FROM audit_events ORDER BY sequence").fetchall()
    assert registered[0] == data["sha256"]
    assert len(audit) == 1
    assert json.loads(audit[0][0])["details"]["evidence_id"] == data["evidence_id"]


def test_upload_rejects_oversized_file_without_registry_entry(tmp_path):
    app = create_app(
        db_path=tmp_path / "audit.db", evidence_dir=tmp_path / "evidence",
        private_key_path=tmp_path / "private" / "key.pem",
        anchor_path=tmp_path / "external" / "head.json", max_upload_bytes=4,
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/evidence", files={"file": ("large.bin", b"12345", "application/octet-stream")})
    assert response.status_code == 413
    with sqlite3.connect(tmp_path / "audit.db") as con:
        count = con.execute("SELECT COUNT(*) FROM evidence_records").fetchone()[0]
        audit_count = con.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
    assert count == 0
    assert audit_count == 0


def _make_app(tmp_path, *, max_upload_bytes=1024, anchor_path=None):
    return create_app(
        db_path=tmp_path / "audit.db", evidence_dir=tmp_path / "evidence",
        private_key_path=tmp_path / "private" / "key.pem",
        anchor_path=anchor_path or tmp_path / "external-trust" / "head.json",
        max_upload_bytes=max_upload_bytes,
    )


def test_cors_preflight_allows_vite_origin(tmp_path):
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        response = client.options("/api/v1/evidence", headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in response.headers["access-control-allow-methods"]


def test_verify_endpoint_detects_changed_stored_evidence_and_logs_check(tmp_path):
    app = _make_app(tmp_path)
    payload = b"original evidence"
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/evidence", files={"file": ("proof.bin", payload)})
        assert uploaded.status_code == 201, uploaded.text
        record = uploaded.json()
        stored = tmp_path / "evidence" / f"{record['evidence_id']}.bin"
        stored.chmod(0o600)
        stored.write_bytes(b"X" + payload[1:])
        verified = client.get(f"/api/v1/evidence/{record['evidence_id']}/verify")
    assert verified.status_code == 200
    assert verified.json()["intact"] is False
    assert verified.json()["status"] == "integrity_mismatch"
    with sqlite3.connect(tmp_path / "audit.db") as con:
        event_types = [json.loads(r[0])["event_type"] for r in con.execute(
            "SELECT event_json FROM audit_events ORDER BY sequence")]
    assert event_types == ["evidence_acquired", "integrity_check"]


def test_anchor_write_failure_returns_committed_success_without_retry_duplicate(tmp_path, monkeypatch):
    app = _make_app(tmp_path)
    import app.audit as audit_module
    def fail_anchor_write(*args, **kwargs):
        raise OSError("simulated anchor storage failure after DB commit")
    monkeypatch.setattr(audit_module, "_atomic_write", fail_anchor_write)
    with TestClient(app) as client:
        response = client.post("/api/v1/evidence", files={"file": ("proof.bin", b"same bytes")})
    assert response.status_code == 201, response.text
    assert response.json()["anchor_synced"] is False
    with sqlite3.connect(tmp_path / "audit.db") as con:
        assert con.execute("SELECT COUNT(*) FROM evidence_records").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 1


def test_anchor_in_database_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="database directory"):
        _make_app(tmp_path, anchor_path=tmp_path / "audit.anchor.json")


def test_anchor_inside_evidence_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="evidence directory"):
        _make_app(tmp_path, anchor_path=tmp_path / "evidence" / "anchor.json")


def test_import_target_fails_at_startup_when_anchor_missing(tmp_path):
    import subprocess
    import os
    env = os.environ.copy()
    env.pop("ECHOFORENSICS_TRUSTED_ANCHOR", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    script = (
        "from fastapi.testclient import TestClient; from app.api import app; "
        "client = TestClient(app); client.__enter__()"
    )
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "Set ECHOFORENSICS_TRUSTED_ANCHOR" in result.stderr


def test_analyzer_stubs_return_finding_schema(tmp_path):
    from app.analyzers.interface import ImageAnalyzerStub, VideoAnalyzerStub, AudioAnalyzerStub
    from app.schemas import Finding
    for analyzer, modality in [
        (ImageAnalyzerStub(), "image"), (VideoAnalyzerStub(), "video"),
        (AudioAnalyzerStub(), "audio"),
    ]:
        result = analyzer.analyze("EVD-test", tmp_path / "not-read-by-stub")
        assert len(result) == 1
        assert isinstance(result[0], Finding)
        assert result[0].modality == modality
        assert result[0].status == "inconclusive"


def test_anchor_inside_configured_data_dir_is_rejected(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("ECHOFORENSICS_DATA_DIR", str(data_dir))
    with pytest.raises(ValueError, match="ECHOFORENSICS_DATA_DIR"):
        create_app(
            db_path=data_dir / "audit.db", evidence_dir=data_dir / "evidence",
            private_key_path=tmp_path / "private" / "key.pem",
            anchor_path=data_dir / "trusted" / "anchor.json",
        )


def test_uvicorn_import_target_serves_routes(tmp_path):
    import os
    import subprocess
    env = {**os.environ,
           "ECHOFORENSICS_DATA_DIR": str(tmp_path / "data"),
           "ECHOFORENSICS_TRUSTED_ANCHOR": str(tmp_path / "trust" / "head.json"),
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    code = "from app.api import app; import json; print(json.dumps(sorted(r.path for r in app.routes)))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, cwd=str(Path(__file__).resolve().parents[1]), timeout=10)
    assert out.returncode == 0, out.stderr
    paths = json.loads(out.stdout.strip().splitlines()[-1])
    assert "/health" in paths and "/api/v1/evidence" in paths
    assert "/api/v1/evidence/{evidence_id}/verify" in paths


def test_list_endpoint_restores_registry_newest_first(tmp_path):
    app = _make_app(tmp_path, max_upload_bytes=4096)
    with TestClient(app) as client:
        assert client.get("/api/v1/evidence").json() == []
        first = client.post("/api/v1/evidence", files={"file": ("a.bin", b"first", "application/octet-stream")}).json()
        second = client.post("/api/v1/evidence", files={"file": ("b.bin", b"second", "application/octet-stream")}).json()
        listed = client.get("/api/v1/evidence").json()
    assert [x["evidence_id"] for x in listed] == [second["evidence_id"], first["evidence_id"]]
    assert listed[0]["sha256"] == hashlib.sha256(b"second").hexdigest()
    assert listed[0]["audit_sequence"] == second["audit_sequence"] and listed[0]["analysis_status"] == "pending"


def test_verify_endpoint_accepts_unchanged_evidence(tmp_path):
    app = _make_app(tmp_path)
    payload = b"original evidence"

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/evidence",
            files={"file": ("proof.bin", payload, "application/octet-stream")},
        )
        assert uploaded.status_code == 201, uploaded.text
        record = uploaded.json()

        verified = client.get(
            f"/api/v1/evidence/{record['evidence_id']}/verify"
        )

    assert verified.status_code == 200
    result = verified.json()
    assert result["intact"] is True
    assert result["status"] == "verified"
    assert result["expected_sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["actual_sha256"] == result["expected_sha256"]
    assert result["acquisition_event_sha256"] == result["expected_sha256"]


def test_verify_endpoint_reports_missing_evidence_file(tmp_path):
    app = _make_app(tmp_path)

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/evidence",
            files={"file": ("proof.bin", b"original evidence",
                            "application/octet-stream")},
        )
        assert uploaded.status_code == 201, uploaded.text
        record = uploaded.json()

        stored = tmp_path / "evidence" / f"{record['evidence_id']}.bin"
        stored.unlink()

        verified = client.get(
            f"/api/v1/evidence/{record['evidence_id']}/verify"
        )

    assert verified.status_code == 200
    result = verified.json()
    assert result["intact"] is False
    assert result["file_exists"] is False
    assert result["actual_sha256"] is None
    assert result["status"] == "integrity_mismatch"
