"""Evidence pipeline: stored-file hash verification -> analysis -> correlation, all audit-logged.

Rules enforced here:

* A stored file is re-hashed immediately before every analysis or correlation.
  If it no longer matches the hash recorded at acquisition, nothing is analysed.
* Every analysis records the finding set's SHA-256 and artifact hashes in the
  audit log.
* Correlation checks artifact hashes against the audit record.
* Soft-deleted evidence is unavailable for verification, analysis, findings,
  and correlation.
* Soft deletion does not remove the original evidence file or audit history.
"""

from __future__ import annotations

import hashlib
import os
import json
import sqlite3
import uuid

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from app.analyzers.audio import AudioForensicsAnalyzer
from app.analyzers.ai_models import ImageAIAnalyzer
from app.analyzers.image import ImageForensicsAnalyzer
from app.analyzers.video import VideoForensicsAnalyzer

from app.audit import AuditLog

from app.correlation import (
    ClockSpec,
    CorrelationResult,
    EventLink,
    Observation,
    ObservationUnavailable,
    correlate,
)

from app.correlation_extractors import (
    image_exif_observation,
    sha256_file,
    video_clock_observation,
)

from app.mediatype import detect, extension_finding
from app.schemas import Finding


CHUNK = 1 << 20


class EvidenceNotFound(LookupError):
    """Raised when evidence is missing or has been soft-deleted."""

    pass


class IntegrityFailure(RuntimeError):
    """The stored file no longer matches its recorded SHA-256."""

    pass


class UnsupportedEvidence(ValueError):
    """Raised when evidence uses an unsupported file type."""

    pass


def sniff_kind(path: Path) -> str | None:
    """Return the supported image/video kind based on file contents."""
    kind = detect(Path(path))["kind"]
    return kind if kind in ("image", "video") else None


def _now() -> str:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class EvidencePipeline:
    def __init__(
        self,
        *,
        db_path: Path,
        audit: AuditLog,
        artifact_dir: Path,
    ):
        self.db = Path(db_path)
        self.audit = audit
        self.artifact_dir = Path(artifact_dir)

        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # Set ECHOFORENSICS_DISABLE_AI=1 to disable optional model checks.
        use_ai = os.environ.get("ECHOFORENSICS_DISABLE_AI") != "1"

        self.audio_analyzer = AudioForensicsAnalyzer(
            artifact_dir=self.artifact_dir,
            use_model=use_ai,
        )

        self.image_ai = ImageAIAnalyzer(use_model=use_ai)

        with sqlite3.connect(self.db) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    evidence_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    findings_sha256 TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    audit_sequence INTEGER NOT NULL
                )
                """
            )

            con.execute(
                """
                CREATE TABLE IF NOT EXISTS correlations (
                    correlation_id TEXT PRIMARY KEY,
                    result_json TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    audit_sequence INTEGER NOT NULL
                )
                """
            )

    # ------------------------------------------------------------------
    # Evidence lookup and integrity verification
    # ------------------------------------------------------------------

    def _record(self, evidence_id: str) -> sqlite3.Row:
        """Return active evidence only.

        Evidence with a non-NULL deleted_at timestamp is treated as missing.
        The original database record and evidence file are preserved.
        """
        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row

            row = con.execute(
                """
                SELECT *
                FROM evidence_records
                WHERE evidence_id = ?
                  AND deleted_at IS NULL
                """,
                (evidence_id,),
            ).fetchone()

        if row is None:
            raise EvidenceNotFound(evidence_id)

        return row

    def verify_stored(
        self,
        evidence_id: str,
        purpose: str,
    ) -> sqlite3.Row:
        """Re-hash stored evidence and audit-log the integrity check.

        Raises:
            EvidenceNotFound: Evidence is missing or soft-deleted.
            IntegrityFailure: The file hash or size does not match.
        """
        row = self._record(evidence_id)

        path = Path(row["stored_path"])

        actual = sha256_file(path) if path.is_file() else None

        intact = (
            actual == row["sha256"]
            and path.is_file()
            and path.stat().st_size == row["size_bytes"]
        )

        event = self.audit.append(
            "integrity_check",
            {
                "evidence_id": evidence_id,
                "purpose": purpose,
                "stored_sha256": row["sha256"],
                "actual_sha256": actual,
                "file_exists": path.is_file(),
                "intact": intact,
                "checked_at": _now(),
            },
        )

        if not intact:
            self.audit.append(
                "operation_refused",
                {
                    "evidence_id": evidence_id,
                    "operation": purpose,
                    "reason": "stored file failed hash verification",
                    "integrity_check_sequence": event["sequence"],
                },
            )

            raise IntegrityFailure(
                f"{evidence_id}: stored file does not match its recorded "
                f"SHA-256; '{purpose}' refused"
            )

        return row

    # ------------------------------------------------------------------
    # Evidence analysis
    # ------------------------------------------------------------------

    def analyze(self, evidence_id: str) -> dict[str, Any]:
        """Analyse active evidence after verifying its integrity."""
        row = self.verify_stored(evidence_id, "analysis")

        path = Path(row["stored_path"])
        detected = detect(path)

        kind = (
            detected["kind"]
            if detected["kind"] in ("image", "video", "audio")
            else None
        )

        if kind is None:
            self.audit.append(
                "analysis_refused",
                {
                    "evidence_id": evidence_id,
                    "reason": "unsupported file type",
                    "detected": detected["label"],
                    "magic_bytes_hex": detected["magic_hex"],
                    "declared_name": row["original_filename"],
                },
            )

            raise UnsupportedEvidence(
                f"Content detected as: {detected['label']}. "
                "Only JPEG/PNG/GIF/WebP images and "
                "MP4/MOV/AVI/MKV/MPEG-PS/TS video and "
                "WAV/MP3/M4A/OGG/FLAC audio can be analysed; "
                "other types are not analysed."
            )

        if kind == "image":
            analyzer = ImageForensicsAnalyzer(
                artifact_dir=self.artifact_dir
            )
        elif kind == "video":
            analyzer = VideoForensicsAnalyzer(
                artifact_dir=self.artifact_dir
            )
        else:
            analyzer = self.audio_analyzer

        findings: list[Finding] = analyzer.analyze(
            evidence_id,
            path,
        )

        # Apply the optional AI image analysis to image evidence.
        if kind == "image":
            findings += self.image_ai.analyze(
                evidence_id,
                path,
            )

        mismatch = extension_finding(
            evidence_id,
            row["original_filename"],
            detected,
        )

        if mismatch is not None:
            findings = [mismatch] + findings

        payload = [
            finding.model_dump(mode="json")
            for finding in findings
        ]

        blob = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        )

        findings_sha = hashlib.sha256(
            blob.encode()
        ).hexdigest()

        artifacts: dict[str, str] = {}

        for finding in findings:
            if (
                "artifact_id" in finding.location
                and "artifact_sha256" in finding.location
            ):
                artifacts[
                    finding.location["artifact_id"]
                ] = finding.location["artifact_sha256"]

        event = self.audit.append(
            "analysis_completed",
            {
                "evidence_id": evidence_id,
                "evidence_sha256": row["sha256"],
                "kind": kind,
                "analyzer": type(analyzer).__name__,
                "finding_count": len(findings),
                "finding_ids": [
                    finding.finding_id
                    for finding in findings
                ],
                "findings_sha256": findings_sha,
                "artifacts": artifacts,
                "completed_at": _now(),
            },
        )

        with sqlite3.connect(self.db) as con:
            con.execute(
                """
                INSERT OR REPLACE INTO analyses
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    evidence_id,
                    kind,
                    blob,
                    findings_sha,
                    _now(),
                    event["sequence"],
                ),
            )

        return {
            "evidence_id": evidence_id,
            "kind": kind,
            "findings": payload,
            "findings_sha256": findings_sha,
            "artifacts": artifacts,
            "audit_sequence": event["sequence"],
        }

    def stored_findings(
        self,
        evidence_id: str,
    ) -> tuple[str, list[Finding], dict[str, Any]]:
        """Return saved findings only for active evidence.

        Previously saved findings remain stored for audit purposes, but
        callers cannot retrieve them through this method after soft deletion.
        """
        self._record(evidence_id)

        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row

            row = con.execute(
                """
                SELECT *
                FROM analyses
                WHERE evidence_id = ?
                """,
                (evidence_id,),
            ).fetchone()

        if row is None:
            raise EvidenceNotFound(
                f"no analysis stored for {evidence_id}"
            )

        return (
            row["kind"],
            [
                Finding(**item)
                for item in json.loads(row["findings_json"])
            ],
            dict(row),
        )

    def _audited_analysis(
        self,
        evidence_id: str,
    ) -> dict[str, Any] | None:
        """Return the latest audit event recording a completed analysis."""
        for event in reversed(self.audit.events()):
            if (
                event["event_type"] == "analysis_completed"
                and event["details"].get("evidence_id") == evidence_id
            ):
                return event

        return None

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def _observation(
        self,
        evidence_id: str,
        clock: ClockSpec,
        assumed_date: date | None,
    ):
        """Create a time-correlation observation from active evidence."""
        row = self.verify_stored(
            evidence_id,
            "correlation",
        )

        try:
            kind, findings, stored = self.stored_findings(
                evidence_id
            )
        except EvidenceNotFound:
            # The analysis is created only if the evidence is active.
            self.analyze(evidence_id)

            kind, findings, stored = self.stored_findings(
                evidence_id
            )

        audited = self._audited_analysis(evidence_id)

        stored_findings_hash = hashlib.sha256(
            json.dumps(
                [
                    finding.model_dump(mode="json")
                    for finding in findings
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

        if (
            audited is None
            or audited["details"]["findings_sha256"]
            != stored["findings_sha256"]
            or stored_findings_hash != stored["findings_sha256"]
        ):
            return ObservationUnavailable(
                evidence_id=evidence_id,
                kind="stored_analysis",
                reason=(
                    "the stored findings do not match the findings "
                    "hash recorded in the audit log"
                ),
            )

        # Audio clock correlation is not implemented in this build.
        if kind == "audio":
            return ObservationUnavailable(
                evidence_id=evidence_id,
                kind="audio_clock",
                reason=(
                    "audio files carry no clock observation in this "
                    "build, so they cannot be time-correlated"
                ),
            )

        if kind == "video":
            audited_artifacts = audited["details"].get(
                "artifacts",
                {},
            )

            for finding in findings:
                artifact_id = finding.location.get("artifact_id")
                artifact_hash = finding.location.get(
                    "artifact_sha256"
                )

                if (
                    artifact_id
                    and audited_artifacts.get(artifact_id)
                    != artifact_hash
                ):
                    return ObservationUnavailable(
                        evidence_id=evidence_id,
                        kind="video_overlay_clock",
                        reason=(
                            f"artifact {artifact_id} is not the one "
                            "recorded in the audit log"
                        ),
                    )

            return video_clock_observation(
                evidence_id,
                findings,
                self.artifact_dir,
                clock,
                assumed_date=assumed_date,
            )

        return image_exif_observation(
            evidence_id,
            Path(row["stored_path"]),
            clock,
            findings=findings,
        )

    def correlate(
        self,
        *,
        subject_evidence_id: str,
        reference_evidence_id: str,
        link: EventLink | None,
        subject_clock: ClockSpec,
        reference_clock: ClockSpec,
        assumed_date: date | None = None,
        stated_tolerance_s: float = 0.0,
    ) -> CorrelationResult:
        """Correlate two active evidence records and audit the result."""
        subject = self._observation(
            subject_evidence_id,
            subject_clock,
            assumed_date,
        )

        reference = self._observation(
            reference_evidence_id,
            reference_clock,
            assumed_date,
        )

        supporting: list[Finding] = []

        for evidence_id in (
            subject_evidence_id,
            reference_evidence_id,
        ):
            try:
                supporting += self.stored_findings(
                    evidence_id
                )[1]
            except EvidenceNotFound:
                pass

        result = correlate(
            link,
            subject,
            reference,
            supporting_findings=supporting,
            stated_tolerance_s=stated_tolerance_s,
            correlation_id="COR-" + uuid.uuid4().hex[:12],
        )

        used: dict[str, Any] = {}

        for observation in (subject, reference):
            if (
                isinstance(observation, Observation)
                and observation.source_artifact
            ):
                used[
                    observation.evidence_id
                ] = observation.source_artifact

        # Resolve active evidence again before recording the correlation.
        subject_record = self._record(
            subject_evidence_id
        )

        reference_record = self._record(
            reference_evidence_id
        )

        event = self.audit.append(
            "correlation_completed",
            {
                "correlation_id": result.correlation_id,
                "outcome": result.outcome,
                "digest": result.digest(),
                "subject_evidence_id": subject_evidence_id,
                "reference_evidence_id": reference_evidence_id,
                "subject_sha256": subject_record["sha256"],
                "reference_sha256": reference_record["sha256"],
                "link_id": link.link_id if link else None,
                "observation_artifacts": used,
                "verdict_policy": result.verdict_policy,
                "completed_at": _now(),
            },
        )

        result.audit_references = [
            {
                "sequence": event["sequence"],
                "event_type": event["event_type"],
                "event_hash": event["event_hash"],
            }
        ]

        with sqlite3.connect(self.db) as con:
            con.execute(
                """
                INSERT OR REPLACE INTO correlations
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    result.correlation_id,
                    result.model_dump_json(),
                    result.digest(),
                    _now(),
                    event["sequence"],
                ),
            )

        return result

    def stored_correlation(
        self,
        correlation_id: str,
    ) -> CorrelationResult:
        """Return a previously stored correlation result."""
        with sqlite3.connect(self.db) as con:
            row = con.execute(
                """
                SELECT result_json
                FROM correlations
                WHERE correlation_id = ?
                """,
                (correlation_id,),
            ).fetchone()

        if row is None:
            raise EvidenceNotFound(correlation_id)

        return CorrelationResult.model_validate_json(
            row[0]
        )
