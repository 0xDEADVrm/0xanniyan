"""Ensemble and image-AI rules. Stub classifiers only: nothing here measures any real model's accuracy."""
import numpy as np
import pytest
from PIL import Image

from app.analyzers.ai_models import ImageAIAnalyzer, ensemble_status, synthetic_probability, ModelUnavailable
from app.analyzers.audio import AudioForensicsAnalyzer, SAMPLE_RATE


def img(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (32, 32), (120, 80, 40)).save(p)
    return p


def fake(p):
    return lambda _x: {"artificial": p, "human": 1 - p}


@pytest.mark.parametrize("scores,status", [({"a": .9, "b": .95}, "suspicious_indicator"),
                                           ({"a": .1, "b": .05}, "no_anomaly_detected"),
                                           ({"a": .9, "b": .1}, "inconclusive"),
                                           ({"a": .9, "b": .5}, "inconclusive"),
                                           ({"a": .5}, "inconclusive")])
def test_ensemble_needs_unanimity(scores, status):
    assert ensemble_status(scores, .2, .8)[0] == status


def test_disagreement_is_reported_as_such():
    st, sev, why = ensemble_status({"a": .95, "b": .05}, .2, .8)
    assert st == "inconclusive" and "disagree" in why


def test_image_models_scored_and_labelled_uncalibrated(tmp_path):
    an = ImageAIAnalyzer(classifiers={"m1": lambda p: {"artificial": .93, "human": .07},
                                      "m2": lambda p: {"AI": .9, "real": .1}})
    [f] = an.analyze("EVD-I", img(tmp_path))
    assert f.category == "ai_image_model_score" and f.status == "suspicious_indicator"
    assert f.score_type == "model_score" and f.location["models"] == {"m1": .93, "m2": .9}
    t = " ".join(f.limitations)
    assert "Uncalibrated" in t and "does not show an image is a real photograph" in t and "local edits" in t


def test_image_models_disagreeing_is_inconclusive_with_rationale(tmp_path):
    an = ImageAIAnalyzer(classifiers={"m1": fake(.95), "m2": fake(.05)})
    [f] = an.analyze("EVD-I", img(tmp_path))
    assert f.status == "inconclusive" and "disagree" in f.confidence_rationale


def test_image_model_failure_never_becomes_a_finding_about_the_image(tmp_path):
    def boom(_p):
        raise RuntimeError("x")
    [f] = ImageAIAnalyzer(classifiers={"m1": boom}).analyze("EVD-I", img(tmp_path))
    assert f.category == "ai_image_model_unavailable" and f.status == "inconclusive" and f.confidence_rationale
    [g] = ImageAIAnalyzer(classifiers={"m1": lambda p: {"LABEL_0": .5, "LABEL_1": .5}}).analyze("EVD-I", img(tmp_path))
    assert g.category == "ai_image_model_unavailable"


def test_one_failing_model_does_not_hide_the_others(tmp_path):
    def boom(_p):
        raise RuntimeError("x")
    [f] = ImageAIAnalyzer(classifiers={"bad": boom, "good": fake(.05)}).analyze("EVD-I", img(tmp_path))
    assert f.status == "no_anomaly_detected" and "did not run" in " ".join(f.limitations)


def test_disabled_models_say_so(tmp_path):
    [f] = ImageAIAnalyzer(use_model=False).analyze("EVD-I", img(tmp_path))
    assert f.category == "ai_image_model_unavailable" and "disabled" in f.observations[0]


def test_audio_ensemble_uses_all_models():
    x = (0.2 * np.sin(np.arange(SAMPLE_RATE * 6) / 20)).astype(np.float32)
    an = AudioForensicsAnalyzer(classifier=None)
    an.models, an.classifiers = ["a", "b"], {"a": lambda w: {"fake": .9, "real": .1}, "b": lambda w: {"fake": .1, "real": .9}}
    f = [y for y in an.analyze_array("EVD-A", x) if y.category == "ai_voice_model_score"][0] if hasattr(an, "analyze_array") else None
    if f is None:
        f = an._model_finding("EVD-A", x)[0]
    assert f.status == "inconclusive" and set(f.location["models"]) == {"a", "b"}
