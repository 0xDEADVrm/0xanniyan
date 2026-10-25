"""Audio analysis: signal checks plus an OPTIONAL pretrained synthetic-voice model.

Two separate parts, reported as separate findings:

1. Signal check (no AI): runs of exact digital silence inside the recording. Real microphones always leave a
   noise floor, so a run of true zeros between audible passages can indicate a cut, gating or muting. It can also
   come from a noise gate or voice-activity processing, so a few gaps are an indicator and many are only a pattern.

2. Model score (AI, optional): a pretrained audio classifier, loaded only if `transformers` and `torch` are
   installed and the model can be loaded. Its output is ALWAYS labelled an uncalibrated model score. It is never
   a probability, never a verdict, and a low score never shows a voice is real. If the model is unavailable the
   analyzer says so (inconclusive) instead of pretending.

The decoder needs FFmpeg (or a PCM WAV file). Nothing here modifies the source file.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.analyzers.ai_models import (ModelUnavailable, ensemble_status, model_ids,  # noqa: F401
                                     synthetic_probability)
from app.schemas import Finding

SAMPLE_RATE = 16000
DEFAULT_MODEL_ID = os.environ.get("ECHOFORENSICS_AUDIO_MODEL", "MelodyMachine/Deepfake-audio-detection-V2")
Classifier = Callable[[np.ndarray], dict[str, float]]


def load_default_classifier(model_id: str = DEFAULT_MODEL_ID) -> Classifier:
    """Build a classifier from a Hugging Face audio-classification model, or raise ModelUnavailable."""
    try:
        from transformers import pipeline  # type: ignore
    except Exception as exc:
        raise ModelUnavailable(
            f"the optional packages are not installed ({type(exc).__name__}); "
            "install them with: pip install -r requirements-ai.txt") from exc
    try:
        pipe = pipeline("audio-classification", model=model_id)
    except Exception as exc:
        raise ModelUnavailable(f"model '{model_id}' could not be loaded ({type(exc).__name__}: {str(exc)[:120]})") from exc

    def classify(wave16k: np.ndarray) -> dict[str, float]:
        out = pipe({"raw": wave16k.astype(np.float32), "sampling_rate": SAMPLE_RATE}, top_k=None)
        return {str(o["label"]): float(o["score"]) for o in out}
    return classify


def decode_audio(path: Path, max_seconds: float = 600.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Mono float32 at 16 kHz (via FFmpeg, or the wave module for PCM WAV) plus basic facts."""
    path = Path(path)
    info: dict[str, Any] = {}
    if shutil.which("ffmpeg"):
        proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-t", f"{max_seconds:g}", "-ac", "1",
                               "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"], capture_output=True, timeout=300)
        if proc.returncode == 0 and proc.stdout:
            data = np.frombuffer(proc.stdout, dtype="<f4").copy()
            info["decoder"] = "ffmpeg"
            if path.suffix.lower() == ".wav":
                try:
                    with wave.open(str(path)) as w:
                        info.update(source_sample_rate=w.getframerate(), channels=w.getnchannels(),
                                    sample_width_bytes=w.getsampwidth())
                except (wave.Error, EOFError):
                    pass
            info["duration_s"] = round(len(data) / SAMPLE_RATE, 3)
            return data, info
    try:
        with wave.open(str(path)) as w:
            width, rate, ch = w.getsampwidth(), w.getframerate(), w.getnchannels()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("only 16-bit PCM WAV is supported without FFmpeg")
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        if rate != SAMPLE_RATE:
            n = int(round(len(data) * SAMPLE_RATE / rate))
            data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.float32)
        info.update(decoder="wave", source_sample_rate=rate, channels=ch, sample_width_bytes=width,
                    duration_s=round(len(data) / SAMPLE_RATE, 3))
        return data, info
    except Exception as exc:
        raise RuntimeError(f"audio could not be decoded ({type(exc).__name__}); install FFmpeg") from exc


def digital_silence_runs(x: np.ndarray, *, min_ms: float = 40.0, floor: float = 1e-4,
                         audible_rms: float = 3e-3) -> list[tuple[float, float]]:
    """Internal runs of (near-)exact zeros >= min_ms with audible signal on both sides: (start_s, length_s)."""
    quiet = np.abs(x) < floor
    min_len = int(SAMPLE_RATE * min_ms / 1000)
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    side = int(0.05 * SAMPLE_RATE)
    out = []
    for a, b in runs:
        if a < side or b + side > len(x):  # leading or trailing silence is not an internal cut
            continue
        before, after = x[a - side:a], x[b:b + side]
        if np.sqrt(np.mean(before ** 2)) >= audible_rms and np.sqrt(np.mean(after ** 2)) >= audible_rms:
            out.append((round(a / SAMPLE_RATE, 3), round((b - a) / SAMPLE_RATE, 3)))
    return out


class AudioForensicsAnalyzer:
    def __init__(self, *, artifact_dir: str | Path | None = None, classifier: Classifier | None = None,
                 model_id: str = DEFAULT_MODEL_ID, use_model: bool = True, window_s: float = 5.0,
                 max_windows: int = 12, high_score: float = 0.8, low_score: float = 0.2, max_gaps: int = 3):
        self.classifier = classifier   # kept for compatibility: a single injected classifier
        self.classifiers: dict[str, Classifier] = {model_id: classifier} if classifier is not None else {}
        self.models = [model_id] if classifier is not None or model_id != DEFAULT_MODEL_ID else model_ids("ECHOFORENSICS_AUDIO_MODELS", DEFAULT_MODEL_ID)
        self._errors: dict[str, str] = {}
        self.model_id = model_id
        self.use_model = use_model
        self.window_s, self.max_windows = window_s, max_windows
        self.high_score, self.low_score, self.max_gaps = high_score, low_score, max_gaps
        self._model_error: str | None = None   # remember a failed load so every file does not retry it

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _finding(eid: str, category: str, severity: str, status: str, observations: list[str], **kw) -> Finding:
        return Finding(finding_id=f"{eid}-{category}", evidence_id=eid, modality="audio",
                       detector="audio-forensics-v1", category=category, severity=severity, status=status,
                       observations=observations, **kw)

    def analyze(self, evidence_id: str, path: Path) -> list[Finding]:
        eid = evidence_id
        try:
            x, info = decode_audio(Path(path))
        except Exception as exc:
            return [self._finding(eid, "audio_unreadable", "low", "inconclusive", [str(exc)],
                                  confidence_rationale="The audio could not be decoded, so nothing was measured.",
                                  limitations=["No audio checks were run."],
                                  alternative_explanations=["Corrupt file, unsupported codec, or FFmpeg missing."],
                                  recommended_action="Install FFmpeg or provide a PCM WAV copy.")]
        if len(x) < SAMPLE_RATE * 0.2:
            return [self._finding(eid, "audio_too_short", "low", "inconclusive",
                                  [f"Only {len(x) / SAMPLE_RATE:.2f} s of audio decoded."],
                                  confidence_rationale="Too little audio to measure anything meaningful.",
                                  limitations=["No audio checks were run."],
                                  alternative_explanations=["A genuinely very short clip."])]
        findings: list[Finding] = []
        limits = ["Measured on audio resampled to 16 kHz mono.",
                  "Absence of an indicator does not show the recording is unaltered."]
        gaps = digital_silence_runs(x)
        if gaps and len(gaps) <= self.max_gaps:
            for start, length in gaps:
                findings.append(self._finding(
                    eid, "digital_silence_gap", "medium", "suspicious_indicator",
                    [f"A run of exact digital silence lasting {length * 1000:.0f} ms starts at {start:.2f} s, "
                     "between two audible passages.",
                     "Real microphone recordings keep a noise floor; true zeros can indicate a cut, mute or gate."],
                    location={"start_s": start, "length_s": length}, limitations=limits,
                    alternative_explanations=["A noise gate or voice-activity processing in the recorder or app.",
                                              "Silence inserted deliberately by the editor, or packet loss in a call."],
                    recommended_action="Listen to the passage and compare with an independent copy."))
        elif gaps:
            findings.append(self._finding(
                eid, "digital_silence_pattern", "low", "inconclusive",
                [f"{len(gaps)} separate runs of digital silence between audible passages (first at {gaps[0][0]:.2f} s).",
                 "Many such gaps usually point to a noise gate or voice-activity processing, not one edit."],
                confidence_rationale="Widespread gating produces the same signal as several cuts, so they are not "
                                     "reported one by one.",
                location={"gap_count": len(gaps), "first_gaps": [list(g) for g in gaps[:20]]},
                limitations=limits + ["Genuine cuts would be hidden among these gaps."],
                alternative_explanations=["Noise gate, voice-activity detection, or call-quality processing."]))
        findings += self._model_finding(eid, x)
        if not [f for f in findings if f.status in ("suspicious_indicator", "inconsistency")]:
            findings.append(self._finding(
                eid, "audio_continuity_checks", "info", "no_anomaly_detected",
                [f"{info.get('duration_s', len(x) / SAMPLE_RATE):.1f} s decoded ({info.get('decoder')}); no digital-silence "
                 "gap was found between audible passages.",
                 "Checks run: digital-silence gaps. Not run: splice detection, spectral discontinuity, "
                 "codec/transcoding history."],
                limitations=limits + ["Splices that leave no silence are not detected by this check."],
                alternative_explanations=["The recording may still be edited or synthetic."]))
        return findings

    # -------------------------------------------------------------- model part
    def _model_finding(self, eid: str, x: np.ndarray) -> list[Finding]:
        def unavailable(reason: str) -> list[Finding]:
            return [self._finding(
                eid, "ai_voice_model_unavailable", "low", "inconclusive",
                [f"No synthetic-voice model score was produced: {reason}."],
                confidence_rationale="The model part is optional and was not run, so nothing is said about whether "
                                     "the voice is real or synthetic.",
                limitations=["Synthetic-voice detection was not performed."],
                alternative_explanations=["Optional AI packages or model weights are not installed on this machine."],
                recommended_action="Install requirements-ai.txt and re-run to obtain a model score.")]
        if not self.use_model:
            return unavailable("model use was disabled for this run")
        step = int(self.window_s * SAMPLE_RATE)
        windows = [x[i:i + step] for i in range(0, len(x), step) if len(x[i:i + step]) >= step // 2]
        windows = windows[: self.max_windows]
        per_model: dict[str, float] = {}
        peaks: dict[str, float] = {}
        problems: list[str] = []
        for mid in self.models:
            try:
                if mid in self._errors:
                    raise ModelUnavailable(self._errors[mid])
                if mid not in self.classifiers:
                    try:
                        self.classifiers[mid] = load_default_classifier(mid)
                    except ModelUnavailable as exc:
                        self._errors[mid] = str(exc)
                        raise
                sc = [synthetic_probability(self.classifiers[mid](w)) for w in windows]
                per_model[mid], peaks[mid] = float(np.mean(sc)), float(np.max(sc))
            except ModelUnavailable as exc:
                problems.append(f"{mid}: {exc}" if len(self.models) > 1 else str(exc))
            except Exception as exc:  # a model failure must never become a finding about the audio
                problems.append(f"{mid}: run failed ({type(exc).__name__})" if len(self.models) > 1
                                else f"model run failed ({type(exc).__name__})")
        if not per_model:
            return unavailable("; ".join(problems))
        mean, peak = float(np.mean(list(per_model.values()))), max(peaks.values())
        status, severity, why = ensemble_status(per_model, self.low_score, self.high_score)
        limits = [
            "Uncalibrated model score: not a probability and not a verdict.",
            f"The thresholds ({self.low_score} / {self.high_score}) are arbitrary and were not validated on labelled data.",
            "Accuracy depends on the model's training data, language, recording channel and codec; compressed or noisy "
            "audio, and voices unlike its training set, can be misjudged in both directions.",
            "A low score does not show a voice is real; a high score does not show it is synthetic.",
            f"Only the first {len(windows)} window(s) of {self.window_s:g} s were scored."]
        who = (f"Model '{next(iter(per_model))}'" if len(per_model) == 1 else
               f"{len(per_model)} models (" + ", ".join(f"{m}={v:.2f}" for m, v in per_model.items()) + ")")
        obs = [f"{who} gave a mean synthetic-voice score of {mean:.2f} (highest window {peak:.2f}) "
               f"over {len(windows)} window(s).", "This is a model output, not a measurement of the recording."]
        if problems:
            limits.append("Some configured models did not run: " + "; ".join(problems))
        common = dict(location={"model_id": ", ".join(per_model), "models": {m: round(v, 4) for m, v in per_model.items()},
                                "windows": len(windows), "window_s": self.window_s,
                                "mean_score": round(mean, 4), "max_score": round(peak, 4)},
                      score=round(mean, 4), score_type="model_score", limitations=limits,
                      confidence_rationale=why,
                      alternative_explanations=["A genuine voice that resembles the model's synthetic training data "
                                                "(accent, low quality, strong compression), or the reverse."])
        actions = {"suspicious_indicator": "Treat as a lead only: listen, check provenance, and corroborate with "
                                           "independent evidence.",
                   "no_anomaly_detected": "None from this check; it does not establish authenticity.",
                   "inconclusive": "Do not rely on this score."}
        return [self._finding(eid, "ai_voice_model_score", severity, status, obs,
                              recommended_action=actions[status], **common)]
