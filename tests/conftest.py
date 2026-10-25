"""Shared fixtures.

Video fixtures are generated into a temporary directory by the real generator,
so tests do not depend on the git-ignored ``sample_evidence/*.mp4`` files and
also exercise the generator itself.
"""
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ("BASE", "DUPLICATE-FRAME", "REMOVED-FRAME", "ENCODED-CONTROL", "TIMESTAMP-JUMP",
         "STATIC-CONTROL", "NOISY-BASE", "NOISY-DUPLICATE-FRAME", "NOISY-REMOVED-FRAME")


@pytest.fixture(scope="session")
def video_dir(tmp_path_factory):
    """Directory containing freshly generated CCTV-*.mp4 fixtures."""
    spec = importlib.util.spec_from_file_location(
        "generate_controlled_evidence", ROOT / "scripts" / "generate_controlled_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("video_fixtures")
    module.OUT = out
    module.make_video()
    return out


@pytest.fixture(scope="session")
def video_artifact_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("video_artifacts")


@pytest.fixture(scope="session")
def video_findings(video_dir, video_artifact_dir):
    """Analyze each CCTV clip once per test session (OCR makes this slowish)."""
    from app.analyzers.video import VideoForensicsAnalyzer
    analyzer = VideoForensicsAnalyzer(artifact_dir=video_artifact_dir)
    results = {}
    for name in CLIPS:
        path = video_dir / f"CCTV-{name}.mp4"
        if path.is_file():
            results[name] = analyzer.analyze(f"EVD-{name}", path)
    return results


def tesseract_missing() -> bool:
    from app.analyzers.video import tesseract_command
    return tesseract_command() is None


def ffmpeg_missing() -> bool:
    return shutil.which("ffmpeg") is None


@pytest.fixture(scope="session")
def photos(video_dir):
    """The same directory as video_dir, with the controlled EXIF photos added."""
    spec = importlib.util.spec_from_file_location(
        "generate_controlled_evidence_photos", ROOT / "scripts" / "generate_controlled_evidence.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.OUT = video_dir
    gen.make_images()
    return video_dir


# Tests must never try to download model weights; model behaviour is tested with stub classifiers only.
import os as _os
_os.environ.setdefault("ECHOFORENSICS_DISABLE_AI", "1")
