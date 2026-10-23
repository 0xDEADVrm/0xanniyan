from pathlib import Path
import pytest
from PIL import Image
from app.analyzers.image import ImageForensicsAnalyzer, create_ela_map

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "sample_evidence"

def test_exif_timestamp_mismatch_fixture_compares_against_reference(tmp_path):
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts").analyze(
        "EVD-EXIF-MISMATCH", FIXTURES / "IMG-EXIF-MISMATCH.jpg", reference_path=FIXTURES / "IMG-EXIF-BASE.jpg")
    timestamp = next(f for f in findings if f.category == "exif_timestamp_mismatch")
    assert timestamp.status == "inconsistency"
    assert "10:17:40" in " ".join(timestamp.observations)
    assert "10:15:22" in " ".join(timestamp.observations)

def test_ela_map_written_and_hash_recorded_without_modifying_source(tmp_path):
    source = FIXTURES / "IMG-BASE.jpg"; before = source.read_bytes(); output = tmp_path / "ela.png"
    metrics = create_ela_map(source, output)
    assert output.is_file() and Image.open(output).format == "PNG"
    assert metrics["artifact_id"] == output.name
    assert len(metrics["artifact_sha256"]) == 64
    assert source.read_bytes() == before

def test_fp01_recompressed_control_reports_observation_not_tampering(tmp_path):
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts").analyze("EVD-FP01", FIXTURES / "IMG-RECOMPRESSED.jpg")
    ela = next(f for f in findings if f.category == "ela_block_difference")
    assert ela.status == "inconclusive" and ela.severity == "low"
    assert not any(f.status == "suspicious_indicator" for f in findings)
    assert "region" in ela.location and len(ela.location["artifact_sha256"]) == 64

def test_ela_highest_block_overlaps_synthetic_edit_region(tmp_path):
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts", grid=8).analyze("EVD-EDITED", FIXTURES / "IMG-EDITED.jpg")
    ela = next(f for f in findings if f.category == "ela_block_difference")
    r = ela.location["region"]
    # Synthetic circle bounds are (430,125)-(510,205), with inclusive overlap.
    assert r["x"] < 510 and r["x"] + r["w"] > 430
    assert r["y"] < 205 and r["y"] + r["h"] > 125

def test_missing_exif_is_reported(tmp_path):
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts").analyze("EVD-NO-EXIF", FIXTURES / "IMG-BASE.jpg")
    assert any(f.category == "exif_missing" for f in findings)

def test_artifact_dir_is_required():
    with pytest.raises(TypeError):
        ImageForensicsAnalyzer()

def test_oversized_image_is_reported_as_unreadable(tmp_path, monkeypatch):
    from PIL import Image as PILImage
    def bomb(*args, **kwargs): raise PILImage.DecompressionBombError("test oversized image")
    monkeypatch.setattr("app.analyzers.image._get_exif", bomb)
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts").analyze("EVD-BOMB", FIXTURES / "IMG-BASE.jpg")
    assert findings[0].category == "image_unreadable"

def test_fp01_records_block_statistics_for_comparison(tmp_path):
    base = create_ela_map(FIXTURES / "IMG-BASE.jpg", tmp_path / "base-ela.png")
    recompressed = create_ela_map(FIXTURES / "IMG-RECOMPRESSED.jpg", tmp_path / "recompressed-ela.png")
    assert base["block_grid"] == recompressed["block_grid"] == 8
    assert len(base["block_statistics"]) == len(recompressed["block_statistics"]) == 64
    # Same fixed cell can be compared between the base and benign recompression control.
    base_blocks = {(b["x"], b["y"]): b["mean_abs_diff"] for b in base["block_statistics"]}
    control_blocks = {(b["x"], b["y"]): b["mean_abs_diff"] for b in recompressed["block_statistics"]}
    assert base_blocks.keys() == control_blocks.keys()
    assert all(v >= 0 for v in control_blocks.values())

def test_single_image_exif_software_and_datetime_ordering(tmp_path):
    from PIL import Image as PILImage
    image = PILImage.new("RGB", (32, 32), "white")
    exif = image.getexif()
    exif[306] = "2026:10:19 12:00:00"  # DateTime
    exif[36867] = "2026:10:17 12:00:00"  # DateTimeOriginal
    exif[305] = "Adobe Photoshop"
    path = tmp_path / "tagged.jpg"
    image.save(path, exif=exif)
    findings = ImageForensicsAnalyzer(artifact_dir=tmp_path / "artifacts").analyze("EVD-TAGGED", path)
    assert any(f.category == "exif_software_tag" and "Adobe Photoshop" in " ".join(f.observations) for f in findings)
    assert any(f.category == "exif_datetime_after_original" and f.status == "inconsistency" for f in findings)
