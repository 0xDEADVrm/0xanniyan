"""Audio analyzer: signal check on real fixtures, and the AI-model part with stub classifiers.

The model part is tested ONLY with stubs: real model weights are never downloaded in tests, and these tests say
nothing about how accurate any real model is.
"""
import wave

import numpy as np
import pytest

from app.analyzers import audio as audio_module
from app.analyzers.audio import (AudioForensicsAnalyzer, ModelUnavailable, SAMPLE_RATE, digital_silence_runs,
                                 synthetic_probability)

SUSPICIOUS = ("suspicious_indicator", "inconsistency")


def cats(findings):
    return [f.category for f in findings]


def write_wav(path, x, rate=SAMPLE_RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.int16(np.clip(x, -1, 1) * 32767).tobytes())
    return path


def tone(seconds=4.0, amp=0.2, freq=440.0):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return amp * np.sin(2 * np.pi * freq * t)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    import importlib.util
    from tests.conftest import ROOT
    spec = importlib.util.spec_from_file_location("gen_audio", ROOT / "scripts" / "generate_controlled_evidence.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    out = tmp_path_factory.mktemp("audio")
    gen.OUT = out
    gen.make_audio()
    return out


def stub(scores):
    return lambda _wave: scores


# ------------------------------------------------------------------ signal check
def test_digital_silence_gap_in_fixture_is_located(fixtures):
    findings = AudioForensicsAnalyzer(use_model=False).analyze("EVD-A", fixtures / "AUD-SILENT-GAP.wav")
    gap = [f for f in findings if f.category == "digital_silence_gap"]
    assert len(gap) == 1 and gap[0].status == "suspicious_indicator"
    assert abs(gap[0].location["start_s"] - 1.8) < 0.05 and abs(gap[0].location["length_s"] - 0.25) < 0.05
    assert gap[0].alternative_explanations and gap[0].limitations


def test_control_with_smooth_fade_is_not_flagged(fixtures):
    findings = AudioForensicsAnalyzer(use_model=False).analyze("EVD-C", fixtures / "AUD-CONTROL.wav")
    assert not [f for f in findings if f.status in SUSPICIOUS]
    summary = [f for f in findings if f.category == "audio_continuity_checks"]
    assert len(summary) == 1 and "Not run: splice detection" in summary[0].observations[1]


def test_leading_and_trailing_silence_are_not_cuts():
    x = np.concatenate([np.zeros(SAMPLE_RATE), tone(2), np.zeros(SAMPLE_RATE)])
    assert digital_silence_runs(x) == []


def test_many_gaps_are_a_pattern_not_many_indicators(tmp_path):
    x = tone(8.0)
    for start in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        x[int(start * SAMPLE_RATE):int((start + 0.1) * SAMPLE_RATE)] = 0.0
    findings = AudioForensicsAnalyzer(use_model=False).analyze("EVD-P", write_wav(tmp_path / "gated.wav", x))
    assert "digital_silence_pattern" in cats(findings) and "digital_silence_gap" not in cats(findings)
    assert not [f for f in findings if f.status in SUSPICIOUS]


def test_unreadable_and_tiny_audio_are_inconclusive_not_errors(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF" + b"\0" * 40)
    out = AudioForensicsAnalyzer(use_model=False).analyze("EVD-B", bad)
    assert cats(out) == ["audio_unreadable"] and out[0].status == "inconclusive" and out[0].confidence_rationale
    tiny = write_wav(tmp_path / "tiny.wav", tone(0.05))
    assert cats(AudioForensicsAnalyzer(use_model=False).analyze("EVD-T", tiny)) == ["audio_too_short"]


# -------------------------------------------------------------- model (stubs only)
def test_label_mapping_rejects_unrecognisable_labels():
    assert synthetic_probability({"real": 0.1, "fake": 0.9}) == pytest.approx(0.9)
    assert synthetic_probability({"bonafide": 0.7, "spoof": 0.3}) == pytest.approx(0.3)
    with pytest.raises(ModelUnavailable):
        synthetic_probability({"LABEL_0": 0.4, "LABEL_1": 0.6})
    assert synthetic_probability({"human": 0.8, "ai_generated": 0.2}) == pytest.approx(0.2)


@pytest.mark.parametrize("fake,status,severity", [(0.95, "suspicious_indicator", "medium"),
                                                   (0.05, "no_anomaly_detected", "info"),
                                                   (0.5, "inconclusive", "low")])
def test_model_score_status_follows_thresholds_but_is_always_labelled_uncalibrated(fixtures, fake, status, severity):
    an = AudioForensicsAnalyzer(classifier=stub({"real": 1 - fake, "fake": fake}))
    f = [x for x in an.analyze("EVD-M", fixtures / "AUD-CONTROL.wav") if x.category == "ai_voice_model_score"][0]
    assert (f.status, f.severity) == (status, severity)
    assert f.score_type == "model_score" and f.score == pytest.approx(fake, abs=1e-3)
    text = " ".join(f.limitations)
    assert "Uncalibrated" in text and "not a verdict" in text and "does not show a voice is real" in text
    assert "not a measurement of the recording" in " ".join(f.observations)
    if status == "inconclusive":
        assert f.confidence_rationale


def test_model_score_does_not_hide_a_signal_finding(fixtures):
    an = AudioForensicsAnalyzer(classifier=stub({"real": 0.9, "fake": 0.1}))
    findings = an.analyze("EVD-S", fixtures / "AUD-SILENT-GAP.wav")
    assert "digital_silence_gap" in cats(findings) and "ai_voice_model_score" in cats(findings)


@pytest.mark.parametrize("bad", [stub({"LABEL_0": 0.5, "LABEL_1": 0.5}),
                                 lambda w: (_ for _ in ()).throw(RuntimeError("weights corrupt"))])
def test_model_problems_become_unavailable_never_a_finding_about_the_audio(fixtures, bad):
    findings = AudioForensicsAnalyzer(classifier=bad).analyze("EVD-X", fixtures / "AUD-CONTROL.wav")
    assert "ai_voice_model_unavailable" in cats(findings) and "ai_voice_model_score" not in cats(findings)
    assert not [f for f in findings if f.status in SUSPICIOUS]
    unavailable = [f for f in findings if f.category == "ai_voice_model_unavailable"][0]
    assert unavailable.status == "inconclusive" and unavailable.confidence_rationale


def test_failed_model_load_is_remembered_not_retried_per_file(fixtures, monkeypatch):
    calls = []

    def fail(model_id=None):
        calls.append(1)
        raise ModelUnavailable("the optional packages are not installed")
    monkeypatch.setattr(audio_module, "load_default_classifier", fail)
    an = AudioForensicsAnalyzer()
    for name in ("AUD-CONTROL.wav", "AUD-SILENT-GAP.wav", "AUD-SPLICED.wav"):
        out = an.analyze("EVD-R", fixtures / name)
        assert "ai_voice_model_unavailable" in cats(out)
        assert "requirements-ai.txt" in [f for f in out if f.category == "ai_voice_model_unavailable"][0].recommended_action
    assert len(calls) == 1


def test_default_loader_reports_missing_packages_honestly(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_transformers(name, *a, **k):
        if name.startswith("transformers"):
            raise ImportError("no transformers")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_transformers)
    with pytest.raises(ModelUnavailable, match="requirements-ai.txt"):
        audio_module.load_default_classifier("anything")
