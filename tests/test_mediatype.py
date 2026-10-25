"""Content-based type detection, extension mismatch, and its integration in the analysis pipeline."""
import shutil
import subprocess
import wave
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.mediatype import detect, extension_finding, extension_matches
from tests.conftest import ffmpeg_missing


@pytest.fixture()
def samples(tmp_path, video_dir, photos):
    d = tmp_path / "samples"
    d.mkdir()
    shutil.copy(photos / "IMG-BASE.jpg", d / "photo.jpg")
    shutil.copy(photos / "IMG-BASE.png", d / "photo.png")
    shutil.copy(video_dir / "CCTV-BASE.mp4", d / "clip.mp4")
    with wave.open(str(d / "tone.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes((np.sin(np.arange(8000) / 5) * 8000).astype("<i2").tobytes())
    with zipfile.ZipFile(d / "doc.docx", "w") as z:
        z.writestr("[Content_Types].xml", "<x/>"); z.writestr("word/document.xml", "<w/>")
    with zipfile.ZipFile(d / "sheet.xlsx", "w") as z:
        z.writestr("[Content_Types].xml", "<x/>"); z.writestr("xl/workbook.xml", "<w/>")
    (d / "paper.pdf").write_bytes(b"%PDF-1.4\n%fake body\n")
    (d / "notes.txt").write_text("plain notes\nsecond line\n")
    if not ffmpeg_missing():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                        "-c:a", "libmp3lame", str(d / "voice.mp3")], check=False, capture_output=True)
    return d


def test_detects_by_content_not_by_name(samples):
    expected = {"photo.jpg": "image", "photo.png": "image", "clip.mp4": "video", "tone.wav": "audio",
                "doc.docx": "document", "sheet.xlsx": "document", "paper.pdf": "document", "notes.txt": "text"}
    if (samples / "voice.mp3").is_file():
        expected["voice.mp3"] = "audio"
    for name, kind in expected.items():
        assert detect(samples / name)["kind"] == kind, name
    assert detect(samples / "doc.docx")["label"].startswith("Word")
    assert detect(samples / "sheet.xlsx")["label"].startswith("Excel")


def test_correct_extensions_match_and_wrong_ones_do_not(samples):
    for name in ("photo.jpg", "photo.png", "clip.mp4", "tone.wav", "doc.docx", "sheet.xlsx", "paper.pdf", "notes.txt"):
        assert extension_matches(name, detect(samples / name)) is True, name
    wrong = {"Image.jpg": "clip.mp4", "Video.mp4": "photo.jpg", "Audio.mp3": "photo.png", "Doc.pdf": "doc.docx",
             "data.xls": "sheet.xlsx"}
    for fake, real in wrong.items():
        d = detect(samples / real)
        assert extension_matches(fake, d) is False, fake
        f = extension_finding("EVD-X", fake, d)
        assert f and f.status == "inconsistency" and f.category == "file_extension_mismatch"
        assert d["label"] in f.observations[0] and f.alternative_explanations


def test_no_extension_or_unknown_content_gives_no_mismatch_claim(tmp_path):
    p = tmp_path / "blob"
    p.write_bytes(bytes(range(256)) * 4)
    d = detect(p)
    assert d["kind"] == "unknown"
    assert extension_matches("blob.bin", d) is None and extension_finding("E", "blob.bin", d) is None
    q = tmp_path / "x"
    q.write_bytes(b"\xff\xd8\xff\xe0" + b"\0" * 20)
    assert extension_matches("noext", detect(q)) is None


def test_mp3_frame_sync_detection_does_not_swallow_other_bytes(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"\xff\x01" + b"\0" * 64)           # 0xFF but not an MPEG audio frame header
    assert detect(p)["kind"] != "audio"
    q = tmp_path / "y.mp3"
    q.write_bytes(b"\xff\xfb\x90\x00" + b"\0" * 64)   # MPEG-1 Layer III frame header
    assert detect(q)["kind"] == "audio"


def _client(tmp_path):
    app = create_app(db_path=tmp_path / "d" / "audit.db", evidence_dir=tmp_path / "d" / "ev",
                     private_key_path=tmp_path / "k" / "k.pem", anchor_path=tmp_path / "t" / "head.json",
                     artifact_dir=tmp_path / "d" / "art")
    return TestClient(app)


def test_disguised_files_are_analysed_as_what_they_are_and_flagged(tmp_path, samples):
    with _client(tmp_path) as client:
        up = client.post("/api/v1/evidence", files={"file": ("Video.mp4", (samples / "photo.jpg").read_bytes(),
                                                              "video/mp4")}).json()
        out = client.post(f"/api/v1/evidence/{up['evidence_id']}/analyze")
        assert out.status_code == 200, out.text
        body = out.json()
        assert body["kind"] == "image"                                  # analysed by content
        cats = [f["category"] for f in body["findings"]]
        assert cats[0] == "file_extension_mismatch" and len(cats) >= 2
        honest = client.post("/api/v1/evidence", files={"file": ("photo.jpg", (samples / "photo.jpg").read_bytes(),
                                                                  "image/jpeg")}).json()
        clean = client.post(f"/api/v1/evidence/{honest['evidence_id']}/analyze").json()
        assert "file_extension_mismatch" not in [f["category"] for f in clean["findings"]]
        assert client.get("/api/v1/audit/verify").json()["valid"] is True


def test_audio_is_analysed_and_cannot_be_time_correlated(tmp_path, samples):
    from app.analyzers.audio import AudioForensicsAnalyzer
    with _client(tmp_path) as client:
        client.app.state.pipeline.audio_analyzer = AudioForensicsAnalyzer(use_model=False)
        voice = client.post("/api/v1/evidence", files={"file": ("voice.wav", (samples / "tone.wav").read_bytes(),
                                                                 "audio/wav")}).json()
        out = client.post(f"/api/v1/evidence/{voice['evidence_id']}/analyze")
        assert out.status_code == 200, out.text
        cats = [f["category"] for f in out.json()["findings"]]
        assert out.json()["kind"] == "audio" and "ai_voice_model_unavailable" in cats
        photo = client.post("/api/v1/evidence", files={"file": ("p.jpg", (samples / "photo.jpg").read_bytes(),
                                                                 "image/jpeg")}).json()
        clock = {"clock_id": "c", "utc_offset_minutes": 0, "uncertainty_s": 0.5, "synchronized_to": "NTP",
                 "asserted_by": "x"}
        body = {"subject_evidence_id": photo["evidence_id"], "reference_evidence_id": voice["evidence_id"],
                "subject_clock": {**clock, "clock_id": "a"}, "reference_clock": {**clock, "clock_id": "b"},
                "link": {"link_id": "L", "subject_evidence_id": photo["evidence_id"],
                         "reference_evidence_id": voice["evidence_id"], "relation": "captured_during",
                         "asserted_by": "x", "basis": "same room"}}
        res = client.post("/api/v1/correlations", json=body).json()["result"]
        assert res["outcome"] == "not_comparable" and "cannot be time-correlated" in " ".join(res["reasons"])
        assert client.get("/api/v1/audit/verify").json()["valid"] is True


def test_unsupported_types_are_refused_with_the_detected_type_logged(tmp_path, samples):
    with _client(tmp_path) as client:
        up = client.post("/api/v1/evidence", files={"file": ("report.pdf", (samples / "paper.pdf").read_bytes(),
                                                              "application/pdf")}).json()
        r = client.post(f"/api/v1/evidence/{up['evidence_id']}/analyze")
        assert r.status_code == 415 and "PDF document" in r.json()["detail"]
        refused = [e for e in client.app.state.audit.events() if e["event_type"] == "analysis_refused"][-1]["details"]
        assert refused["detected"] == "PDF document" and refused["declared_name"] == "report.pdf"


def test_dataset_script_inventories_without_touching_the_dataset(tmp_path, samples):
    import hashlib
    import importlib.util
    from tests.conftest import ROOT
    # build a small dataset including the five "mismatched extension" style files
    ds = tmp_path / "ds"
    (ds / "Mismatched extension").mkdir(parents=True)
    shutil.copy(samples / "tone.wav", ds / "voice.wav")
    shutil.copy(samples / "photo.jpg", ds / "photo.jpg")
    shutil.copy(samples / "clip.mp4", ds / "clip.mp4")
    shutil.copy(samples / "photo.jpg", ds / "Mismatched extension" / "Video.mp4")
    shutil.copy(samples / "clip.mp4", ds / "Mismatched extension" / "Image.jpg")
    shutil.copy(samples / "doc.docx", ds / "Mismatched extension" / "Doc.pdf")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in ds.rglob("*") if p.is_file()}
    spec = importlib.util.spec_from_file_location("evaluate_dataset", ROOT / "scripts" / "evaluate_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.evaluate(ds, tmp_path / "out", max_video_mb=50, use_model=False)
    mod.write_reports(rows, tmp_path / "out", ds)
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in ds.rglob("*") if p.is_file()}
    by = {r["file"]: r for r in rows}
    assert by["voice.wav"]["kind"] == "audio"
    assert "ai_voice_model_unavailable" in [f["category"] for f in by["voice.wav"]["findings"]]
    for name, shown in (("Mismatched extension/Video.mp4", "image"), ("Mismatched extension/Image.jpg", "video"),
                        ("Mismatched extension/Doc.pdf", "document")):
        assert by[name]["extension_matches"] is False and by[name]["kind"] == shown, name
    assert by["photo.jpg"]["extension_matches"] is True
    assert any(f["category"] == "file_extension_mismatch" for f in by["Mismatched extension/Video.mp4"]["findings"])
    text = (tmp_path / "out" / "report.md").read_text()
    assert "Extension mismatches: 3" in text and "uncalibrated" in text
    assert (tmp_path / "out" / "inventory.csv").is_file() and (tmp_path / "out" / "report.json").is_file()
