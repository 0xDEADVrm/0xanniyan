from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Finding(BaseModel):
    finding_id: str
    evidence_id: str
    modality: Literal["image", "video", "audio", "metadata"]
    detector: str
    category: str
    severity: Literal["info", "low", "medium", "high"]
    status: Literal[
        "suspicious_indicator",
        "inconsistency",
        "no_anomaly_detected",
        "inconclusive",
    ]
    location: dict = Field(default_factory=dict)
    observations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    score: float | None = Field(default=None, ge=0, le=1)
    score_type: Literal[
        "rule_based_indicator", "model_score", "calibrated_probability"
    ] | None = None
    confidence_rationale: str | None = None
    alternative_explanations: list[str] = Field(default_factory=list)
    recommended_action: str | None = None

    @model_validator(mode="after")
    def validate_judgment(self):
        if self.severity == "low" or self.status == "inconclusive":
            if not self.confidence_rationale or not self.confidence_rationale.strip():
                raise ValueError(
                    "confidence_rationale is required and must be non-empty "
                    "for low-severity or inconclusive findings"
                )
        if self.score is not None and self.score_type is None:
            raise ValueError("score_type is required whenever score is provided")
        if self.score_type == "calibrated_probability" and self.score is None:
            raise ValueError("score is required for calibrated_probability")
        return self


class EvidenceRecord(BaseModel):
    evidence_id: str
    original_filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    media_type: str
    acquired_at: str


class InvestigationResult(BaseModel):
    investigation_id: str
    evidence: list[EvidenceRecord]
    findings: list[Finding]
    conclusion: Literal[
        "suspicious_indicators_found", "no_anomaly_detected", "inconclusive"
    ]
    limitations: list[str] = Field(default_factory=list)
