import json
from concurrent.futures import ThreadPoolExecutor
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from app.audit import (
    AuditLog, GENESIS_HASH, make_event, verify_chain,
    verify_checkpoint, sign_checkpoint, export_public_key,
)


def test_chain_detects_modified_event():
    first = make_event(GENESIS_HASH, 1, "evidence_acquired", {"id": "E001"})
    second = make_event(first["event_hash"], 2, "analysis_completed", {"id": "E001"})
    assert verify_chain([first, second])
    second["details"]["id"] = "E999"
    assert not verify_chain([first, second])


def test_chain_detects_reordered_events():
    first = make_event(GENESIS_HASH, 1, "a", {})
    second = make_event(first["event_hash"], 2, "b", {})
    assert not verify_chain([second, first])


def test_signed_checkpoint_detects_tampering():
    key = Ed25519PrivateKey.generate()
    cp = sign_checkpoint(key, 1, "a" * 64)
    assert verify_checkpoint(cp, key.public_key())
    cp["chain_head"] = "b" * 64
    assert not verify_checkpoint(cp, key.public_key())


def test_sqlite_log_and_signed_checkpoints(tmp_path):
    key = Ed25519PrivateKey.generate()
    log = AuditLog(tmp_path / "audit.sqlite3", key, tmp_path / "trusted" / "head.anchor.json")
    log.append("evidence_acquired", {"evidence_id": "E001", "path": tmp_path / "x"})
    log.append("analysis_completed", {"evidence_id": "E001"})
    result = log.verify()
    assert result["valid"] is True
    assert result["event_count"] == 2
    assert len(log.checkpoints()) == 2


def test_tail_truncation_detected_by_external_anchor(tmp_path):
    key = Ed25519PrivateKey.generate()
    db = tmp_path / "audit.sqlite3"
    anchor = tmp_path / "trusted" / "head.anchor.json"
    log = AuditLog(db, key, anchor)
    log.append("one", {"x": 1})
    log.append("two", {"x": 2})
    assert log.verify()["valid"]

    with log._connect() as con:
        con.execute("DELETE FROM audit_events WHERE sequence = 2")
        con.execute("DELETE FROM checkpoints WHERE sequence = 2")
    result = log.verify()
    assert not result["valid"]
    assert not result["anchor_valid"]


def test_concurrent_appends_are_serialized(tmp_path):
    key = Ed25519PrivateKey.generate()
    log = AuditLog(tmp_path / "audit.sqlite3", key, tmp_path / "trusted" / "head.anchor.json")
    def add(i):
        return log.append("parallel_event", {"i": i})["sequence"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        sequences = list(pool.map(add, range(60)))
    assert len(set(sequences)) == 60
    result = log.verify()
    assert result["valid"]
    assert result["event_count"] == 60


def test_standalone_public_key_export(tmp_path):
    key = Ed25519PrivateKey.generate()
    log = AuditLog(tmp_path / "audit.sqlite3", key, tmp_path / "trusted" / "head.anchor.json")
    log.append("test", {"ok": True})
    pub = tmp_path / "public.pem"
    export_public_key(key.public_key(), pub)
    # A separate verifier can load this public key without the private key.
    from app.audit import load_public_key, verify_database_state
    result = verify_database_state(
        log.events(), log.checkpoints(), load_public_key(pub), log.anchor_path
    )
    assert result["valid"]


def test_wrong_public_key_rejected(tmp_path):
    key = Ed25519PrivateKey.generate()
    wrong = Ed25519PrivateKey.generate().public_key()
    log = AuditLog(tmp_path / "audit.sqlite3", key, tmp_path / "trusted" / "head.anchor.json")
    log.append("test", {})
    from app.audit import verify_database_state
    result = verify_database_state(log.events(), log.checkpoints(), wrong, log.anchor_path)
    assert not result["valid"]


def test_anchor_path_is_required(tmp_path):
    key = Ed25519PrivateKey.generate()
    import pytest
    with pytest.raises(ValueError, match="anchor_path is required"):
        AuditLog(tmp_path / "audit.sqlite3", key, None)


def test_datetime_and_path_details_are_json_serializable(tmp_path):
    from datetime import datetime, timezone
    key = Ed25519PrivateKey.generate()
    log = AuditLog(tmp_path / "audit.sqlite3", key, tmp_path / "trusted" / "head.json")
    event = log.append("typed_details", {"when": datetime(2026, 10, 18, tzinfo=timezone.utc), "path": tmp_path / "evidence.bin"})
    stored = log.events()[0]["details"]
    assert stored["when"].startswith("2026-10-18")
    assert stored["path"] == str(tmp_path / "evidence.bin")
    assert log.verify()["valid"]
