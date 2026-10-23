"""Stable analyzer contract for image, video and audio team members.

Stubs intentionally return an inconclusive Finding. Replace the body with
measured observations; do not label a file authentic merely because no detector
has been implemented.
"""
from pathlib import Path
from typing import Protocol
from app.schemas import Finding


class Analyzer(Protocol):
    name: str
    modality: str

    def analyze(self, evidence_id: str, path: Path) -> list[Finding]: ...


def not_implemented_finding(*, evidence_id: str, modality: str, detector: str) -> Finding:
    return Finding(
        finding_id=f"{detector.upper()}-NOT-IMPLEMENTED-{evidence_id}",
        evidence_id=evidence_id,
        modality=modality,  # validated by Pydantic
        detector=detector,
        category="analysis_not_implemented",
        severity="low",
        status="inconclusive",
        observations=["The analyzer interface is connected, but detection logic is not implemented."],
        limitations=["No authenticity conclusion can be drawn from this stub."],
        confidence_rationale="No detector has run; this result represents missing analysis, not evidence of tampering.",
        alternative_explanations=["The evidence may be benign or altered; this stub has not evaluated it."],
        recommended_action="Run a modality-specific analyzer before interpreting this evidence.",
    )


class ImageAnalyzerStub:
    name = "image-stub-v1"
    modality = "image"
    def analyze(self, evidence_id: str, path: Path) -> list[Finding]:
        return [not_implemented_finding(evidence_id=evidence_id, modality=self.modality, detector=self.name)]


class VideoAnalyzerStub:
    name = "video-stub-v1"
    modality = "video"
    def analyze(self, evidence_id: str, path: Path) -> list[Finding]:
        return [not_implemented_finding(evidence_id=evidence_id, modality=self.modality, detector=self.name)]


class AudioAnalyzerStub:
    name = "audio-stub-v1"
    modality = "audio"
    def analyze(self, evidence_id: str, path: Path) -> list[Finding]:
        return [not_implemented_finding(evidence_id=evidence_id, modality=self.modality, detector=self.name)]
