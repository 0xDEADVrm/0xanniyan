"""Minimal FastAPI evidence acquisition API for the hackathon prototype."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from datetime import date

from pydantic import BaseModel

from app.audit import AuditLog, load_or_create_key
from app.correlation import ClockSpec, EventLink
from app.security import SecurityMiddleware
from app.pipeline import EvidenceNotFound, EvidencePipeline, IntegrityFailure, UnsupportedEvidence

CHUNK_SIZE = 1024 * 1024
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024


class CorrelationRequest(BaseModel):
    """Explicit case-record statements. Times are never supplied here: they are measured from the files."""
    subject_evidence_id: str
    reference_evidence_id: str
    link: EventLink | None = None           # no link => the engine reports not_comparable
    subject_clock: ClockSpec
    reference_clock: ClockSpec
    assumed_date: date | None = None        # only for overlays that show time without a date
    stated_tolerance_s: float = 0.0


class AcquisitionResponse(BaseModel):
    evidence_id: str
    original_filename: str
    sha256: str
    size_bytes: int
    media_type: str
    acquired_at: str
    audit_sequence: int
    status: str = "acquired"
    analysis_status: str = "pending"
    anchor_synced: bool = True


def create_app(
    *, db_path: str | Path | None = None,
    evidence_dir: str | Path | None = None,
    private_key_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    anchor_path: str | Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    api_key: str | None = None,
    rate_limit_per_min: int | None = None,
) -> FastAPI:
    """Create app with explicit paths; production must externally protect anchor/key."""
    base = Path(os.environ.get("ECHOFORENSICS_DATA_DIR", "data")).resolve()
    db = Path(db_path or base / "audit.sqlite3").resolve()
    store = Path(evidence_dir or base / "evidence").resolve()
    key_path = Path(private_key_path or base.parent / "private_keys" / "echoforensics-ed25519.pem").resolve()
    anchor = Path(anchor_path or os.environ.get("ECHOFORENSICS_TRUSTED_ANCHOR", "")).resolve() if (anchor_path or os.environ.get("ECHOFORENSICS_TRUSTED_ANCHOR")) else None
    if anchor is None:
        raise ValueError("Set anchor_path or ECHOFORENSICS_TRUSTED_ANCHOR to a separately protected location")
    if max_upload_bytes <= 0:
        raise ValueError("max_upload_bytes must be positive")
    # Fail closed on common misconfigurations. This is a guardrail, not proof
    # that the selected location is independently trusted or access-controlled.
    if anchor.parent == db.parent:
        raise ValueError("Trusted anchor must not share the database directory")
    if anchor == store or store in anchor.parents:
        raise ValueError("Trusted anchor must not be inside the evidence directory")
    if anchor == base or base in anchor.parents:
        raise ValueError("Trusted anchor must not be inside ECHOFORENSICS_DATA_DIR")

    store.mkdir(parents=True, exist_ok=True)
    db.parent.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(db, load_or_create_key(key_path), anchor)
    with sqlite3.connect(db) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS evidence_records (
            evidence_id TEXT PRIMARY KEY, original_filename TEXT NOT NULL,
            stored_path TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL, media_type TEXT NOT NULL,
            acquired_at TEXT NOT NULL
        )""")
        # Additive migration: existing evidence remains active by default.
        columns = {
            row[1] for row in con.execute(
                "PRAGMA table_info(evidence_records)"
            ).fetchall()
        }
        if "deleted_at" not in columns:
            con.execute(
                "ALTER TABLE evidence_records ADD COLUMN deleted_at TEXT"
            )

    artifacts = Path(artifact_dir or base / "artifacts").resolve()
    if anchor == artifacts or artifacts in anchor.parents:
        raise ValueError("Trusted anchor must not be inside the analysis artifact directory")
    pipeline = EvidencePipeline(db_path=db, audit=audit, artifact_dir=artifacts)

    api_key = api_key or os.environ.get("ECHOFORENSICS_API_KEY") or None
    if api_key is not None and len(api_key) < 16:
        raise ValueError("ECHOFORENSICS_API_KEY must be at least 16 characters")
    rate = rate_limit_per_min or int(os.environ.get("ECHOFORENSICS_RATE_LIMIT_PER_MIN", "240"))
    # Interactive docs would advertise the whole surface; keep them only for unauthenticated local development.
    app = FastAPI(title="ECHOFORENSICS 2.0 API", version="0.4.0",
                  docs_url=None if api_key else "/docs", redoc_url=None, openapi_url=None if api_key else "/openapi.json")
    cors_origins = [x.strip() for x in os.environ.get(
        "ECHOFORENSICS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if x.strip()]
    # Security is added first (inner) and CORS last (outer) so that 401/429 replies still carry CORS headers and the
    # browser UI can show the real error instead of an opaque network failure.
    app.add_middleware(SecurityMiddleware, api_key=api_key, rate_limit_per_min=rate, max_upload_bytes=max_upload_bytes)
    app.add_middleware(
        CORSMiddleware, allow_origins=cors_origins,
        allow_credentials=False, allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Authorization", "Idempotency-Key", "X-API-Key"],
    )
    app.state.auth_enabled = api_key is not None
    app.state.audit = audit
    app.state.db_path = db
    app.state.evidence_dir = store
    app.state.max_upload_bytes = max_upload_bytes

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "echoforensics-api", "auth": "required" if app.state.auth_enabled else "disabled"}

    @app.post("/api/v1/evidence", response_model=AcquisitionResponse, status_code=201)
    async def acquire_evidence(file: UploadFile = File(...)):
        # Use a generated storage name; never trust client-supplied paths.
        original_filename = Path(file.filename or "upload.bin").name[:255] or "upload.bin"
        evidence_id = "EVD-" + uuid.uuid4().hex
        destination = store / f"{evidence_id}.bin"
        temp_path = store / f".{evidence_id}.uploading"
        digest = hashlib.sha256()
        size = 0
        try:
            with temp_path.open("xb") as out:
                while True:
                    chunk = await file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Upload exceeds configured size limit")
                    digest.update(chunk)
                    out.write(chunk)
            if size == 0:
                raise HTTPException(status_code=400, detail="Empty evidence files are not accepted")
            sha256 = digest.hexdigest()
            media_type = (file.content_type or "application/octet-stream")[:255]
            acquired_at = datetime.now(timezone.utc).isoformat()
            os.replace(temp_path, destination)
            try:
                with sqlite3.connect(db) as con:
                    con.execute(
                        """INSERT INTO evidence_records (
                            evidence_id, original_filename, stored_path, sha256,
                            size_bytes, media_type, acquired_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (evidence_id, original_filename, str(destination), sha256, size, media_type, acquired_at),
                    )
                event_details = {
                    "evidence_id": evidence_id,
                    "original_filename": original_filename,
                    "sha256": sha256,
                    "size_bytes": size,
                    "media_type": media_type,
                    "acquired_at": acquired_at,
                }
                try:
                    event = audit.append("evidence_acquired", event_details)
                    anchor_synced = True
                except Exception:
                    # append() may commit the DB event before the external anchor
                    # write fails. Return the committed acquisition as successful
                    # but explicitly report degraded anchoring, avoiding client
                    # retries that silently create duplicate evidence records.
                    event = next((item for item in reversed(audit.events())
                                  if item.get("event_type") == "evidence_acquired"
                                  and item.get("details", {}).get("evidence_id") == evidence_id), None)
                    if event is None:
                        raise
                    anchor_synced = False
            except Exception:
                # append() may have committed the event but failed while writing
                # the external anchor. Do not delete evidence if its acquisition
                # event already exists; that would create a worse custody gap.
                committed = any(
                    event.get("event_type") == "evidence_acquired"
                    and event.get("details", {}).get("evidence_id") == evidence_id
                    for event in audit.events()
                )
                if not committed:
                    with sqlite3.connect(db) as con:
                        con.execute("DELETE FROM evidence_records WHERE evidence_id = ?", (evidence_id,))
                    destination.unlink(missing_ok=True)
                raise
            # Best-effort read-only evidence permissions. Filesystem permissions
            # are a defence-in-depth measure, not a cryptographic integrity check.
            try:
                destination.chmod(0o444)
            except OSError:
                pass
            return AcquisitionResponse(
                evidence_id=evidence_id, original_filename=original_filename,
                sha256=sha256, size_bytes=size, media_type=media_type,
                acquired_at=acquired_at, audit_sequence=event["sequence"],
                anchor_synced=anchor_synced,
            )
        finally:
            temp_path.unlink(missing_ok=True)
            await file.close()

    @app.get("/api/v1/evidence")
    def list_evidence():
        """All acquired evidence, newest first, so a refreshed UI can restore its list."""
        acquisition = {e["details"]["evidence_id"]: e["sequence"] for e in audit.events()
                       if e["event_type"] == "evidence_acquired"}
        with sqlite3.connect(db) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                """SELECT * FROM evidence_records
                   WHERE deleted_at IS NULL
                   ORDER BY acquired_at DESC"""
            ).fetchall()
            analyzed = {r[0] for r in con.execute("SELECT evidence_id FROM analyses").fetchall()}
        return [{"evidence_id": r["evidence_id"], "original_filename": r["original_filename"],
                 "sha256": r["sha256"], "size_bytes": r["size_bytes"], "media_type": r["media_type"],
                 "acquired_at": r["acquired_at"], "audit_sequence": acquisition.get(r["evidence_id"], 0),
                 "status": "acquired", "analysis_status": "complete" if r["evidence_id"] in analyzed else "pending",
                 "anchor_synced": True} for r in rows]

    def _require_active_evidence(evidence_id: str) -> sqlite3.Row:
        """Return an active evidence row or raise 404 for missing/soft-deleted evidence."""
        with sqlite3.connect(db) as con:
            con.row_factory = sqlite3.Row
            row = con.execute(
                """SELECT * FROM evidence_records
                   WHERE evidence_id = ? AND deleted_at IS NULL""",
                (evidence_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Active evidence record not found")
        return row

    @app.delete("/api/v1/evidence/{evidence_id}")
    def delete_evidence(evidence_id: str):
        """Soft-delete an evidence record without deleting its file or forensic history."""
        _require_active_evidence(evidence_id)
        deleted_at = datetime.now(timezone.utc).isoformat()

        # Audit append commits its DB event before writing the external anchor.
        # If either operation fails, do not hide the evidence.
        try:
            event = audit.append(
                "evidence_soft_delete_requested",
                {
                    "evidence_id": evidence_id,
                    "deleted_at": deleted_at,
                    "preservation": "original_file_and_forensic_history_retained",
                },
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Audit anchoring failed; evidence remains visible",
            ) from exc

        try:
            with sqlite3.connect(db) as con:
                result = con.execute(
                    """UPDATE evidence_records
                       SET deleted_at = ?
                       WHERE evidence_id = ? AND deleted_at IS NULL""",
                    (deleted_at, evidence_id),
                )
                if result.rowcount != 1:
                    raise HTTPException(
                        status_code=409,
                        detail="Evidence state changed; refresh and retry",
                    )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Audit event recorded, but evidence state was not updated",
            ) from exc

        return {
            "evidence_id": evidence_id,
            "deleted": True,
            "deleted_at": deleted_at,
            "audit_sequence": event["sequence"],
        }

    @app.get("/api/v1/evidence/{evidence_id}/verify")
    def verify_evidence(evidence_id: str):
        with sqlite3.connect(db) as con:
            con.row_factory = sqlite3.Row
            row = con.execute(
                """SELECT * FROM evidence_records
                   WHERE evidence_id = ? AND deleted_at IS NULL""",
                (evidence_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Evidence record not found")

        path = Path(row["stored_path"])
        actual_hash = None
        actual_size = None
        file_exists = path.is_file()
        if file_exists:
            digest = hashlib.sha256()
            actual_size = 0
            with path.open("rb") as handle:
                while True:
                    chunk = handle.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    digest.update(chunk)
                    actual_size += len(chunk)
            actual_hash = digest.hexdigest()

        acquisition_event = next((event for event in audit.events()
            if event.get("event_type") == "evidence_acquired"
            and event.get("details", {}).get("evidence_id") == evidence_id), None)
        event_hash = acquisition_event.get("details", {}).get("sha256") if acquisition_event else None
        intact = bool(file_exists and actual_hash == row["sha256"] == event_hash
                      and actual_size == row["size_bytes"])
        check = audit.append("integrity_check", {
            "evidence_id": evidence_id,
            "stored_sha256": row["sha256"],
            "actual_sha256": actual_hash,
            "acquisition_event_sha256": event_hash,
            "file_exists": file_exists,
            "intact": intact,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        })
        return {
            "evidence_id": evidence_id, "intact": intact,
            "file_exists": file_exists, "expected_sha256": row["sha256"],
            "actual_sha256": actual_hash, "acquisition_event_sha256": event_hash,
            "audit_sequence": check["sequence"],
            "status": "verified" if intact else "integrity_mismatch",
        }

    def _guard(call):
        try:
            return call()
        except EvidenceNotFound as exc:
            raise HTTPException(status_code=404, detail=f"Not found: {exc}")
        except IntegrityFailure as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except UnsupportedEvidence as exc:
            raise HTTPException(status_code=415, detail=str(exc))

    @app.post("/api/v1/evidence/{evidence_id}/analyze")
    def analyze_evidence(evidence_id: str):
        _require_active_evidence(evidence_id)
        return _guard(lambda: pipeline.analyze(evidence_id))

    @app.get("/api/v1/evidence/{evidence_id}/findings")
    def evidence_findings(evidence_id: str):
        _require_active_evidence(evidence_id)

        def run():
            kind, findings, row = pipeline.stored_findings(evidence_id)
            return {"evidence_id": evidence_id, "kind": kind, "findings_sha256": row["findings_sha256"],
                    "audit_sequence": row["audit_sequence"], "findings": [f.model_dump(mode="json") for f in findings]}
        return _guard(run)

    @app.post("/api/v1/correlations", status_code=201)
    def create_correlation(request: CorrelationRequest):
        def run():
            _require_active_evidence(request.subject_evidence_id)
            _require_active_evidence(request.reference_evidence_id)
            result = pipeline.correlate(
                subject_evidence_id=request.subject_evidence_id, reference_evidence_id=request.reference_evidence_id,
                link=request.link, subject_clock=request.subject_clock, reference_clock=request.reference_clock,
                assumed_date=request.assumed_date, stated_tolerance_s=request.stated_tolerance_s)
            return {"result": result.model_dump(mode="json"), "digest": result.digest(),
                    "finding": result.to_finding("COR-F-" + result.correlation_id[4:]).model_dump(mode="json"),
                    "graph": result.evidence_graph()}
        return _guard(run)

    @app.get("/api/v1/correlations/{correlation_id}")
    def get_correlation(correlation_id: str):
        def run():
            result = pipeline.stored_correlation(correlation_id)
            return {"result": result.model_dump(mode="json"), "digest": result.digest(),
                    "finding": result.to_finding("COR-F-" + result.correlation_id[4:]).model_dump(mode="json"),
                    "graph": result.evidence_graph()}
        return _guard(run)

    @app.get("/api/v1/audit/verify")
    def verify_audit():
        report = audit.verify()
        return {**report, "event_count": len(audit.events())}

    app.state.pipeline = pipeline
    return app


# Uvicorn import target. Use the same factory as tests so the documented
# command actually registers all API routes. Missing trust configuration fails
# during ASGI startup, not later as a route-less application.
from contextlib import asynccontextmanager

@asynccontextmanager
async def _unconfigured_lifespan(_app):
    raise RuntimeError(
        "Set ECHOFORENSICS_TRUSTED_ANCHOR to a separately protected checkpoint path before startup"
    )
    yield  # pragma: no cover - makes this an async context manager

if os.environ.get("ECHOFORENSICS_TRUSTED_ANCHOR"):
    if not os.environ.get("ECHOFORENSICS_API_KEY") and os.environ.get("ECHOFORENSICS_ALLOW_NO_AUTH") != "1":
        import secrets
        os.environ["ECHOFORENSICS_API_KEY"] = secrets.token_urlsafe(24)
        print("\n[echoforensics] ECHOFORENSICS_API_KEY was not set; generated one for this run:\n  "
              + os.environ["ECHOFORENSICS_API_KEY"] + "\n  Enter it in the web UI. Set the variable to keep a fixed key.\n",
              flush=True)
    app = create_app()
else:
    app = FastAPI(
        title="ECHOFORENSICS 2.0 API (unconfigured)",
        version="0.2.0",
        lifespan=_unconfigured_lifespan,
    )