"""SQLite hash-chained audit log with signed checkpoints and an external anchor.

The anchor detects database rollback/truncation only if the anchor itself is kept
in a trusted location outside the database's attacker-controlled storage.
A locally generated key establishes integrity relative to its public key,
not real-world signer identity.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey
)

GENESIS_HASH = "0" * 64


def _json_default(value):
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, default=_json_default
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_event(previous_hash: str, sequence: int, event_type: str,
               details: dict, timestamp: str | None = None) -> dict:
    payload = {
        "sequence": sequence,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "details": details,
        "previous_hash": previous_hash,
    }
    return {**payload, "event_hash": sha256_bytes(canonical_json(payload))}


def verify_chain(events: list[dict]) -> bool:
    previous_hash = GENESIS_HASH
    for expected_sequence, event in enumerate(events, start=1):
        if event.get("sequence") != expected_sequence:
            return False
        if event.get("previous_hash") != previous_hash:
            return False
        payload = {k: v for k, v in event.items() if k != "event_hash"}
        if sha256_bytes(canonical_json(payload)) != event.get("event_hash"):
            return False
        previous_hash = event["event_hash"]
    return True


def public_key_fingerprint(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sha256_bytes(raw)


def export_public_key(public_key: Ed25519PublicKey, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ))


def load_public_key(path: str | Path) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(Path(path).read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("Public key file is not an Ed25519 key")
    return key


def sign_checkpoint(private_key: Ed25519PrivateKey, sequence: int,
                    chain_head: str) -> dict:
    payload = {"sequence": sequence, "chain_head": chain_head}
    return {
        **payload,
        "signature_hex": private_key.sign(canonical_json(payload)).hex(),
        "public_key_fingerprint": public_key_fingerprint(private_key.public_key()),
    }


def verify_checkpoint(checkpoint: dict, public_key: Ed25519PublicKey) -> bool:
    payload = {"sequence": checkpoint.get("sequence"),
               "chain_head": checkpoint.get("chain_head")}
    try:
        public_key.verify(bytes.fromhex(checkpoint["signature_hex"]),
                          canonical_json(payload))
        return checkpoint.get("public_key_fingerprint") == public_key_fingerprint(public_key)
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return False


def load_or_create_key(path: str | Path) -> Ed25519PrivateKey:
    """Load or create a PEM key; caller must keep it outside the repository."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("Private key file is not Ed25519")
        return key

    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    # Use exclusive creation; on POSIX request restrictive mode at creation.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    return key


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


class AuditLog:
    """SQLite hash chain; serializes appends with BEGIN IMMEDIATE.

    anchor_path must point to a trusted, separately retained checkpoint file.
    If the database is rolled back behind that anchor, verification fails.
    """

    def __init__(self, db_path: str | Path, private_key: Ed25519PrivateKey,
                 anchor_path: str | Path):
        if anchor_path is None or not str(anchor_path).strip():
            raise ValueError("anchor_path is required; store it outside the DB rollback boundary")
        self.db_path = str(db_path)
        self.private_key = private_key
        self.anchor_path = Path(anchor_path)
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("""CREATE TABLE IF NOT EXISTS audit_events (
                sequence INTEGER PRIMARY KEY,
                event_json TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            )""")
            con.execute("""CREATE TABLE IF NOT EXISTS checkpoints (
                sequence INTEGER PRIMARY KEY,
                checkpoint_json TEXT NOT NULL
            )""")

    def _connect(self):
        con = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=30000")
        return con

    def events(self) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT event_json FROM audit_events ORDER BY sequence"
            ).fetchall()
        return [json.loads(row["event_json"]) for row in rows]

    def checkpoints(self) -> list[dict]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT checkpoint_json FROM checkpoints ORDER BY sequence"
            ).fetchall()
        return [json.loads(row["checkpoint_json"]) for row in rows]

    def append(self, event_type: str, details: dict) -> dict:
        # Serialize head read + insert; prevents concurrent sequence collisions.
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            rows = con.execute(
                "SELECT event_json FROM audit_events ORDER BY sequence"
            ).fetchall()
            existing = [json.loads(row["event_json"]) for row in rows]
            if not verify_chain(existing):
                raise ValueError("Existing audit chain failed verification")
            previous_hash = existing[-1]["event_hash"] if existing else GENESIS_HASH
            event = make_event(previous_hash, len(existing) + 1, event_type, details)
            checkpoint = sign_checkpoint(
                self.private_key, event["sequence"], event["event_hash"]
            )
            con.execute(
                "INSERT INTO audit_events(sequence,event_json,event_hash) VALUES(?,?,?)",
                (event["sequence"], canonical_json(event).decode(), event["event_hash"]),
            )
            con.execute(
                "INSERT INTO checkpoints(sequence,checkpoint_json) VALUES(?,?)",
                (event["sequence"], canonical_json(checkpoint).decode()),
            )
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

        # Update the external signed head after committing the database event.
        # If a crash occurs before this write, the DB is ahead of the anchor.
        # Verification accepts that state (the older anchor still matches a prefix),
        # so the newest event is not protected against tail truncation until the
        # updated anchor has been durably copied to trusted external storage.
        _atomic_write(self.anchor_path, canonical_json(checkpoint))
        return event

    def verify(self) -> dict:
        events = self.events()
        checkpoints = self.checkpoints()
        public_key = self.private_key.public_key()
        return verify_database_state(
            events, checkpoints, public_key, self.anchor_path
        )


def verify_database_state(events: list[dict], checkpoints: list[dict],
                          public_key: Ed25519PublicKey,
                          anchor_path: str | Path) -> dict:
    chain_ok = verify_chain(events)
    checkpoints_ok = (
        len(checkpoints) == len(events)
        and all(verify_checkpoint(cp, public_key) for cp in checkpoints)
        and all(
            cp.get("sequence") == event.get("sequence")
            and cp.get("chain_head") == event.get("event_hash")
            for cp, event in zip(checkpoints, events)
        )
    )
    anchor_ok = False
    anchor_error = None
    try:
        anchor = json.loads(Path(anchor_path).read_text(encoding="utf-8"))
        anchor_ok = verify_checkpoint(anchor, public_key)
        if anchor_ok:
            seq = anchor["sequence"]
            if seq == 0:
                anchor_ok = not events
            elif len(events) < seq:
                anchor_ok = False  # DB tail is behind trusted external anchor.
            else:
                anchor_ok = events[seq - 1]["event_hash"] == anchor["chain_head"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        anchor_error = str(exc)

    return {
        "chain_valid": chain_ok,
        "checkpoints_valid": checkpoints_ok,
        "anchor_valid": anchor_ok,
        "event_count": len(events),
        "public_key_fingerprint": public_key_fingerprint(public_key),
        "anchor_error": anchor_error,
        "valid": chain_ok and checkpoints_ok and anchor_ok,
    }
