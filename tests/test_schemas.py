import pytest
from pydantic import ValidationError
from app.schemas import Finding


def base(**updates):
    data = dict(
        finding_id="F-001",
        evidence_id="E-001",
        modality="image",
        detector="ela-v1",
        category="compression_difference",
        severity="medium",
        status="suspicious_indicator",
    )
    data.update(updates)
    return data


def test_low_severity_requires_rationale():
    with pytest.raises(ValidationError):
        Finding(**base(severity="low"))


def test_inconclusive_requires_rationale():
    with pytest.raises(ValidationError):
        Finding(**base(status="inconclusive"))


def test_rationale_allows_low_severity():
    finding = Finding(**base(
        severity="low",
        confidence_rationale="ELA can be affected by legitimate recompression.",
        alternative_explanations=["Social platform recompression"],
        recommended_action="Compare with the original file.",
    ))
    assert finding.severity == "low"


def test_score_requires_type():
    with pytest.raises(ValidationError):
        Finding(**base(score=0.4))


def test_rule_score_is_not_probability_by_default():
    finding = Finding(**base(score=0.4, score_type="rule_based_indicator"))
    assert finding.score_type == "rule_based_indicator"
