"""Explainable image checks: EXIF observations and block-level ELA visualization.

ELA is a heuristic visualization, never proof of manipulation.
"""
from __future__ import annotations
import hashlib, io, re
from datetime import datetime
from pathlib import Path
from typing import Any
from PIL import Image, ImageChops, ImageEnhance, ExifTags, UnidentifiedImageError
from app.schemas import Finding

EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME_DIGITIZED = 36868
EXIF_DATETIME = 306
EXIF_SOFTWARE = 305

def _safe_id(value: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "evidence")[:100]

def _get_exif(path: Path) -> dict[str, str]:
    with Image.open(path) as image:
        exif = image.getexif(); values = {}
        for tag, label in ((EXIF_DATETIME,"DateTime"),(EXIF_DATETIME_ORIGINAL,"DateTimeOriginal"),(EXIF_DATETIME_DIGITIZED,"DateTimeDigitized"),(EXIF_SOFTWARE,"Software")):
            value = exif.get(tag)
            if value: values[label] = str(value)
        try: ifd = exif.get_ifd(ExifTags.IFD.Exif)
        except (AttributeError, KeyError, TypeError): ifd = {}
        for tag,label in ((EXIF_DATETIME_ORIGINAL,"DateTimeOriginal"),(EXIF_DATETIME_DIGITIZED,"DateTimeDigitized")):
            if ifd.get(tag): values[label] = str(ifd[tag])
        return values

def _parse_dt(value: str | None) -> datetime | None:
    try: return datetime.strptime(value, "%Y:%m:%d %H:%M:%S") if value else None
    except (TypeError, ValueError): return None

def create_ela_map(path: Path, output_path: Path, *, quality: int = 90, scale: float = 10.0, grid: int = 8) -> dict[str, Any]:
    """Create ELA PNG and return block metrics. Highest block is a location, not a verdict."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        buf = io.BytesIO(); rgb.save(buf, format="JPEG", quality=quality); buf.seek(0)
        with Image.open(buf) as recompressed:
            diff = ImageChops.difference(rgb, recompressed.convert("RGB"))
            ImageEnhance.Brightness(diff).enhance(scale).save(output_path, format="PNG")
            w,h = diff.size; blocks=[]
            # Mean absolute pixel-channel difference per cell (8-bit scale).
            for gy in range(grid):
                for gx in range(grid):
                    x0=gx*w//grid; x1=(gx+1)*w//grid; y0=gy*h//grid; y1=(gy+1)*h//grid
                    crop=diff.crop((x0,y0,x1,y1)); hist=crop.histogram(); pixels=max(1,(x1-x0)*(y1-y0))
                    mean=sum(i*hist[i] for i in range(256))/pixels/3
                    blocks.append({"x":x0,"y":y0,"w":x1-x0,"h":y1-y0,"mean_abs_diff":round(mean,5)})
            best=max(blocks,key=lambda b:b["mean_abs_diff"])
            raw=output_path.read_bytes()
            return {"artifact_id":output_path.name,"artifact_sha256":hashlib.sha256(raw).hexdigest(),"quality":quality,"scale":scale,"difference_max":max(c[1] for c in diff.getextrema()),"block_grid":grid,"highest_contrast_block":best,"block_statistics":blocks}

def _finding(eid, category, severity, status, observations, rationale, **kwargs):
    return Finding(finding_id=f"IMG-{category.upper().replace('_','-')}-{_safe_id(eid)}", evidence_id=eid, modality="image", detector="image-forensics-v2", category=category, severity=severity, status=status, observations=observations, confidence_rationale=rationale, **kwargs)

class ImageForensicsAnalyzer:
    name="image-forensics-v2"; modality="image"
    def __init__(self, *, artifact_dir: str | Path, ela_quality: int=90, ela_scale: float=10.0, grid: int=8):
        if artifact_dir is None: raise ValueError("artifact_dir is required; keep analysis artifacts outside evidence storage")
        self.artifact_dir=Path(artifact_dir); self.ela_quality=ela_quality; self.ela_scale=ela_scale; self.grid=grid

    def analyze(self, evidence_id: str, path: Path, *, reference_path: Path | None=None) -> list[Finding]:
        path=Path(path); findings=[]
        try:
            with Image.open(path) as im:
                is_jpeg=im.format=="JPEG"
                # Force decode while within Pillow's decompression-bomb guard.
                im.verify()
            tags=_get_exif(path)
        except Image.DecompressionBombError as exc:
            return [_finding(evidence_id,"image_unreadable","medium","inconclusive",["Image rejected by Pillow decompression-bomb protection."],"The image exceeds safe decoding limits.", limitations=["No image analysis was completed."], alternative_explanations=["The image may be unusually large or maliciously crafted."], recommended_action="Do not disable image safety limits; inspect in an isolated environment.")]
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            return [_finding(evidence_id,"image_unreadable","medium","inconclusive",[f"Image could not be read ({type(exc).__name__})."],"The input could not be decoded as a supported image.",limitations=["No image or metadata authenticity assessment was completed."],alternative_explanations=["The file may be corrupt, unsupported, or not an image."],recommended_action="Confirm format and preserve original bytes.")]
        if not tags:
            findings.append(_finding(evidence_id,"exif_missing","low","inconclusive",["No EXIF metadata was present."],"The file contains no readable EXIF tags; this alone does not indicate manipulation.",limitations=["Metadata can be absent from original captures or stripped during legitimate export."],alternative_explanations=["Privacy settings, messaging platforms, screenshots, or export workflows may remove metadata."],recommended_action="Compare provenance and independently acquired copies."))
        software=tags.get("Software")
        if software:
            findings.append(_finding(evidence_id,"exif_software_tag","low","inconclusive",[f"EXIF Software tag: {software}"],"The software tag records a claimed software value but can be set or removed freely.",limitations=["This tag does not prove that the image was edited."],alternative_explanations=["Camera software, an export pipeline, or an editor may write this tag."],recommended_action="Corroborate with file provenance and other observations."))
        dt=_parse_dt(tags.get("DateTime")); dto=_parse_dt(tags.get("DateTimeOriginal"))
        if dt and dto and dt>dto:
            findings.append(_finding(evidence_id,"exif_datetime_after_original","medium","inconsistency",[f"DateTime: {tags['DateTime']}",f"DateTimeOriginal: {tags['DateTimeOriginal']}","DateTime is later than DateTimeOriginal."],"Two EXIF time fields have an ordering that may reflect later processing, but their semantics and clocks are not guaranteed.",limitations=["EXIF timestamps are editable and may describe different events."],alternative_explanations=["Legitimate editing/export, incorrect camera clock, or metadata rewriting."],recommended_action="Compare independent timestamps and chain-of-custody records."))
        if reference_path is not None:
            try: ref=_get_exif(Path(reference_path))
            except (OSError,ValueError,Image.DecompressionBombError): ref={}
            left=tags.get("DateTimeOriginal") or tags.get("DateTime"); right=ref.get("DateTimeOriginal") or ref.get("DateTime")
            if left and right and _parse_dt(left) and _parse_dt(right):
                if left!=right:
                    findings.append(_finding(evidence_id,"exif_timestamp_mismatch","medium","inconsistency",[f"Evidence timestamp: {left}",f"Reference timestamp: {right}"],"Comparable selected EXIF timestamp values differ; this alone does not establish manipulation.",location={"metadata_fields":["DateTimeOriginal","DateTime"]},limitations=["EXIF timestamps are editable and may reflect different capture/export events or clock settings."],alternative_explanations=["Different capture times, timezone/clock errors, editing, or metadata rewriting."],recommended_action="Compare independently sourced timestamps."))
                else:
                    findings.append(_finding(evidence_id,"exif_timestamp_comparison","info","no_anomaly_detected",["Selected EXIF timestamp values match."],"The selected values match; this is only a narrow metadata comparison.",limitations=["Matching metadata does not establish authenticity."],alternative_explanations=["Both files may share copied or rewritten metadata."],recommended_action="Retain independent provenance records."))
            elif ref and not tags:
                findings.append(_finding(evidence_id,"exif_stripped_relative_to_reference","low","inconclusive",["Evidence has no readable EXIF while the reference has EXIF metadata."],"Metadata absence is an observable difference, but the cause cannot be determined from this comparison.",limitations=["Metadata may be stripped by legitimate processing."],alternative_explanations=["Messaging, privacy export, screenshot, or metadata removal."],recommended_action="Compare original bytes and acquisition history."))
            else:
                findings.append(_finding(evidence_id,"exif_timestamp_comparison","low","inconclusive",["Comparable timestamps were not available in both images."],"At least one image lacks a parseable comparable timestamp.",limitations=["No timestamp comparison could be completed."],alternative_explanations=["Metadata may be absent or rewritten."],recommended_action="Use an independent reference source."))
        if not is_jpeg:
            findings.append(_finding(evidence_id,"ela_not_applicable","info","inconclusive",["ELA map was not generated because the input is not JPEG."],"The input is outside this JPEG-specific ELA implementation.",limitations=["ELA is not applicable here."],alternative_explanations=["Use format-appropriate methods."],recommended_action="Preserve original bytes.")); return findings
        try:
            out=self.artifact_dir/f"{_safe_id(evidence_id)}-ela.png"
            metrics=create_ela_map(path,out,quality=self.ela_quality,scale=self.ela_scale,grid=self.grid)
            b=metrics["highest_contrast_block"]
            findings.append(_finding(evidence_id,"ela_block_difference","low","inconclusive",[f"Highest-contrast block mean absolute difference: {b['mean_abs_diff']} (8-bit channel scale).",f"ELA artifact SHA-256: {metrics['artifact_sha256']}",f"Block grid: {self.grid}x{self.grid}.","Block contrast is an observation, not evidence that an object was inserted."],"The reported block has the highest measured ELA difference among the fixed grid cells; this is not a calibrated score.",location={"artifact_id":metrics["artifact_id"],"artifact_sha256":metrics["artifact_sha256"],"region":{"x":b["x"],"y":b["y"],"w":b["w"],"h":b["h"]},"image_size":None},limitations=["ELA block differences vary with content, sharp edges, compression history and export settings; region overlap is not proof of manipulation."],alternative_explanations=["Hard-edged or saturated objects, legitimate recompression, resizing, or prior export."],recommended_action="Compare regions across controls and corroborate with independent provenance."))
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            findings.append(_finding(evidence_id,"ela_generation_failed","low","inconclusive",[f"ELA generation failed ({type(exc).__name__})."],"The ELA operation could not process the file.",limitations=["No ELA artifact was produced."],alternative_explanations=["Corrupt image or unavailable output location."],recommended_action="Check input and output permissions."))
        return findings
