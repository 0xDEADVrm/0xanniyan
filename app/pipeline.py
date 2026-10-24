"""Evidence pipeline: stored-file hash verification -> analysis -> correlation, all audit-logged.

Rules enforced here (and tested):

* A stored file is re-hashed immediately before every analysis or correlation. If it no longer matches the
  hash recorded at acquisition, nothing is analysed; the refusal itself is audit-logged.
* Every analysis records the finding set's SHA-256 and the SHA-256 of each artifact it wrote in the audit
  log. Correlation re-checks artifact hashes against that audit record (not only against the findings
  store), so editing both the artifact and the stored findings is still detected.
* A correlation result records its own digest, the evidence hashes it used and the artifact hashes it read.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from app.analyzers.image import ImageForensicsAnalyzer
from app.analyzers.video import VideoForensicsAnalyzer
from app.audit import AuditLog
from app.correlation import (ClockSpec, CorrelationResult, EventLink, Observation, ObservationUnavailable,
                             correlate)
from app.correlation_extractors import image_exif_observation, sha256_file, video_clock_observation
from app.mediatype import detect, extension_finding
from app.schemas import Finding

CHUNK = 1 << 20


class EvidenceNotFound(LookupError):
    pass


class IntegrityFailure(RuntimeError):
    """The stored file no longer matches the hash recorded at acquisition."""


class UnsupportedEvidence(ValueError):
    pass


def sniff_kind(path: Path) -> str | None:
    """'image' / 'video' when the analyzers can process the content, else None (decided from bytes only)."""
    kind = detect(Path(path))["kind"]
    return kind if kind in ("image", "video") else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidencePipeline:
    def __init__(self, *, db_path: Path, audit: AuditLog, artifact_dir: Path):
        self.db = Path(db_path)
        self.audit = audit
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS analyses (
                evidence_id TEXT PRIMARY KEY, kind TEXT NOT NULL, findings_json TEXT NOT NULL,
                findings_sha256 TEXT NOT NULL, completed_at TEXT NOT NULL, audit_sequence INTEGER NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS correlations (
                correlation_id TEXT PRIMARY KEY, result_json TEXT NOT NULL, digest TEXT NOT NULL,
                completed_at TEXT NOT NULL, audit_sequence INTEGER NOT NULL)""")

    # ------------------------------------------------------------------ helpers
    def _record(self, evidence_id: str) -> sqlite3.Row:
        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM evidence_records WHERE evidence_id=?", (evidence_id,)).fetchone()
        if row is None:
            raise EvidenceNotFound(evidence_id)
        return row

    def verify_stored(self, evidence_id: str, purpose: str) -> sqlite3.Row:
        """Re-hash the stored file; audit-log the check; raise IntegrityFailure on mismatch."""
        row = self._record(evidence_id)
        path = Path(row["stored_path"])
        actual = sha256_file(path) if path.is_file() else None
        intact = actual == row["sha256"] and path.is_file() and path.stat().st_size == row["size_bytes"]
        event = self.audit.append("integrity_check", {
            "evidence_id": evidence_id, "purpose": purpose, "stored_sha256": row["sha256"],
            "actual_sha256": actual, "file_exists": path.is_file(), "intact": intact, "checked_at": _now()})
        if not intact:
            self.audit.append("operation_refused", {
                "evidence_id": evidence_id, "operation": purpose, "reason": "stored file failed hash verification",
                "integrity_check_sequence": event["sequence"]})
            raise IntegrityFailure(f"{evidence_id}: stored file does not match its recorded SHA-256; "
                                   f"'{purpose}' refused")
        return row

    # ----------------------------------------------------------------- analysis
    def analyze(self, evidence_id: str) -> dict[str, Any]:
        row = self.verify_stored(evidence_id, "analysis")
        path = Path(row["stored_path"])
        detected = detect(path)
        kind = detected["kind"] if detected["kind"] in ("image", "video") else None
        if kind is None:
            self.audit.append("analysis_refused", {"evidence_id": evidence_id, "reason": "unsupported file type",
                                                   "detected": detected["label"], "magic_bytes_hex": detected["magic_hex"],
                                                   "declared_name": row["original_filename"]})
            raise UnsupportedEvidence(
                f"Content detected as: {detected['label']}. Only JPEG/PNG/GIF/WebP images and "
                "MP4/MOV/AVI/MKV/MPEG-PS/TS video can be analysed; "
                + ("audio analysis is not implemented." if detected["kind"] == "audio" else "other types are not analysed."))
        analyzer = (ImageForensicsAnalyzer(artifact_dir=self.artifact_dir) if kind == "image"
                    else VideoForensicsAnalyzer(artifact_dir=self.artifact_dir))
        findings: list[Finding] = analyzer.analyze(evidence_id, path)
        mismatch = extension_finding(evidence_id, row["original_filename"], detected)
        if mismatch is not None:
            findings = [mismatch] + findings
        payload = [f.model_dump(mode="json") for f in findings]
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        findings_sha = hashlib.sha256(blob.encode()).hexdigest()
        artifacts = {}
        for f in findings:
            if "artifact_id" in f.location and "artifact_sha256" in f.location:
                artifacts[f.location["artifact_id"]] = f.location["artifact_sha256"]
        event = self.audit.append("analysis_completed", {
            "evidence_id": evidence_id, "evidence_sha256": row["sha256"], "kind": kind,
            "analyzer": type(analyzer).__name__, "finding_count": len(findings),
            "finding_ids": [f.finding_id for f in findings], "findings_sha256": findings_sha,
            "artifacts": artifacts, "completed_at": _now()})
        with sqlite3.connect(self.db) as con:
            con.execute("INSERT OR REPLACE INTO analyses VALUES (?,?,?,?,?,?)",
                        (evidence_id, kind, blob, findings_sha, _now(), event["sequence"]))
        return {"evidence_id": evidence_id, "kind": kind, "findings": payload,
                "findings_sha256": findings_sha, "artifacts": artifacts, "audit_sequence": event["sequence"]}

    def stored_findings(self, evidence_id: str) -> tuple[str, list[Finding], dict[str, Any]]:
        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM analyses WHERE evidence_id=?", (evidence_id,)).fetchone()
        if row is None:
            raise EvidenceNotFound(f"no analysis stored for {evidence_id}")
        return row["kind"], [Finding(**x) for x in json.loads(row["findings_json"])], dict(row)

    def _audited_analysis(self, evidence_id: str) -> dict[str, Any] | None:
        for event in reversed(self.audit.events()):
            if event["event_type"] == "analysis_completed" and event["details"].get("evidence_id") == evidence_id:
                return event
        return None

    # -------------------------------------------------------------- correlation
    def _observation(self, evidence_id: str, clock: ClockSpec, assumed_date: date | None):
        row = self.verify_stored(evidence_id, "correlation")
        try:
            kind, findings, stored = self.stored_findings(evidence_id)
        except EvidenceNotFound:
            self.analyze(evidence_id)
            kind, findings, stored = self.stored_findings(evidence_id)
        audited = self._audited_analysis(evidence_id)
        if audited is None or audited["details"]["findings_sha256"] != stored["findings_sha256"] or \
                hashlib.sha256(json.dumps([f.model_dump(mode="json") for f in findings], sort_keys=True,
                                          separators=(",", ":")).encode()).hexdigest() != stored["findings_sha256"]:
            return ObservationUnavailable(
                evidence_id=evidence_id, kind="stored_analysis",
                reason="the stored findings do not match the findings hash recorded in the audit log")
        if kind == "video":
            audited_artifacts = audited["details"].get("artifacts", {})
            for f in findings:
                aid, ash = f.location.get("artifact_id"), f.location.get("artifact_sha256")
                if aid and audited_artifacts.get(aid) != ash:
                    return ObservationUnavailable(
                        evidence_id=evidence_id, kind="video_overlay_clock",
                        reason=f"artifact {aid} is not the one recorded in the audit log")
            return video_clock_observation(evidence_id, findings, self.artifact_dir, clock,
                                           assumed_date=assumed_date)
        return image_exif_observation(evidence_id, Path(row["stored_path"]), clock, findings=findings)

    def correlate(self, *, subject_evidence_id: str, reference_evidence_id: str, link: EventLink | None,
                  subject_clock: ClockSpec, reference_clock: ClockSpec, assumed_date: date | None = None,
                  stated_tolerance_s: float = 0.0) -> CorrelationResult:
        subject = self._observation(subject_evidence_id, subject_clock, assumed_date)
        reference = self._observation(reference_evidence_id, reference_clock, assumed_date)
        supporting: list[Finding] = []
        for eid in (subject_evidence_id, reference_evidence_id):
            try:
                supporting += self.stored_findings(eid)[1]
            except EvidenceNotFound:
                pass
        result = correlate(link, subject, reference, supporting_findings=supporting,
                           stated_tolerance_s=stated_tolerance_s,
                           correlation_id="COR-" + uuid.uuid4().hex[:12])
        used = {}
        for o in (subject, reference):
            if isinstance(o, Observation) and o.source_artifact:
                used[o.evidence_id] = o.source_artifact
        event = self.audit.append("correlation_completed", {
            "correlation_id": result.correlation_id, "outcome": result.outcome, "digest": result.digest(),
            "subject_evidence_id": subject_evidence_id, "reference_evidence_id": reference_evidence_id,
            "subject_sha256": self._record(subject_evidence_id)["sha256"],
            "reference_sha256": self._record(reference_evidence_id)["sha256"],
            "link_id": link.link_id if link else None, "observation_artifacts": used,
            "verdict_policy": result.verdict_policy, "completed_at": _now()})
        result.audit_references = [{"sequence": event["sequence"], "event_type": event["event_type"],
                                    "event_hash": event["event_hash"]}]
        with sqlite3.connect(self.db) as con:
            con.execute("INSERT OR REPLACE INTO correlations VALUES (?,?,?,?,?)",
                        (result.correlation_id, result.model_dump_json(), result.digest(), _now(),
                         event["sequence"]))
        return result

    def stored_correlation(self, correlation_id: str) -> CorrelationResult:
        with sqlite3.connect(self.db) as con:
            row = con.execute("SELECT result_json FROM correlations WHERE correlation_id=?",
                              (correlation_id,)).fetchone()
        if row is None:
            raise EvidenceNotFound(correlation_id)
        return CorrelationResult.model_validate_json(row[0])
