"""Content-based media type detection and extension-mismatch checking.

Types are decided from the file's own bytes, never from its name or a client-supplied MIME type.
A mismatch between the declared extension and the detected content is an inconsistency to look at;
it is not evidence of tampering (files are renamed by people, tools and exports all the time).
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

from app.schemas import Finding

# detected label -> (kind, extensions that are normal for that content)
_VIDEO_PS = {".mp4", ".mpg", ".mpeg", ".ts", ".m2ts", ".vob", ".dav"}


def detect(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as fh:
        head = fh.read(4096)
    magic = head[:8].hex()

    def out(kind, label, exts):
        return {"kind": kind, "label": label, "extensions": sorted(exts), "magic_hex": magic}

    if head.startswith(b"\xff\xd8\xff"):
        return out("image", "JPEG image", {".jpg", ".jpeg", ".jpe"})
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return out("image", "PNG image", {".png"})
    if head.startswith((b"GIF87a", b"GIF89a")):
        return out("image", "GIF image", {".gif"})
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return out("image", "WebP image", {".webp"})
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return out("audio", "WAV audio", {".wav"})
    if head.startswith(b"RIFF") and head[8:12] == b"AVI ":
        return out("video", "AVI video", {".avi"})
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand.startswith(b"M4A"):
            return out("audio", "MPEG-4 audio", {".m4a"})
        if brand == b"qt  ":
            return out("video", "QuickTime video", {".mov", ".qt"})
        return out("video", "MP4 video", {".mp4", ".m4v", ".mov"})
    if head.startswith(b"\x1aE\xdf\xa3"):
        return out("video", "Matroska/WebM video", {".mkv", ".webm"})
    if head.startswith(b"\x00\x00\x01\xba") or head.startswith(b"\x00\x00\x01\xb3"):
        return out("video", "MPEG program/elementary stream", _VIDEO_PS)
    if len(head) > 376 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return out("video", "MPEG transport stream", _VIDEO_PS)
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0
                                  and (head[1] & 0x06) != 0):
        if len(head) > 1 and head[0] == 0xFF and head[1] in (0xF1, 0xF9):
            return out("audio", "AAC (ADTS) audio", {".aac"})
        return out("audio", "MP3 audio", {".mp3"})
    if head.startswith(b"OggS"):
        return out("audio", "Ogg audio", {".ogg", ".oga", ".opus"})
    if head.startswith(b"fLaC"):
        return out("audio", "FLAC audio", {".flac"})
    if head.startswith(b"%PDF"):
        return out("document", "PDF document", {".pdf"})
    if head.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(path).namelist()
        except zipfile.BadZipFile:
            return out("archive", "ZIP archive (damaged)", {".zip"})
        if any(n.startswith("word/") for n in names):
            return out("document", "Word document (OOXML)", {".docx", ".docm", ".dotx"})
        if any(n.startswith("xl/") for n in names):
            return out("document", "Excel workbook (OOXML)", {".xlsx", ".xlsm"})
        if any(n.startswith("ppt/") for n in names):
            return out("document", "PowerPoint (OOXML)", {".pptx"})
        return out("archive", "ZIP archive", {".zip", ".jar", ".apk"})
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return out("document", "Legacy Office document (OLE)", {".doc", ".xls", ".ppt", ".msg"})
    sample = head[:2048]
    if sample and all(b == 9 or b == 10 or b == 13 or 32 <= b < 127 or b >= 128 for b in sample):
        try:
            sample.decode("utf-8")
            return out("text", "Plain text", {".txt", ".csv", ".json", ".md", ".log", ".xml", ".html", ".tsv"})
        except UnicodeDecodeError:
            pass
    return out("unknown", "Unrecognised content", set())


def extension_matches(filename: str, detected: dict[str, Any]) -> bool | None:
    """True/False, or None when there is nothing to compare (no extension or unknown content)."""
    ext = Path(filename).suffix.lower()
    if not ext or detected["kind"] == "unknown":
        return None
    return ext in detected["extensions"]


def extension_finding(evidence_id: str, filename: str, detected: dict[str, Any]) -> Finding | None:
    if extension_matches(filename, detected) is not False:
        return None
    ext = Path(filename).suffix.lower()
    return Finding(
        finding_id=f"{evidence_id}-extension-mismatch", evidence_id=evidence_id, modality="metadata",
        detector="mediatype-v1", category="file_extension_mismatch", severity="medium", status="inconsistency",
        location={"declared_extension": ext, "detected": detected["label"], "magic_bytes_hex": detected["magic_hex"]},
        observations=[f"The file name ends in '{ext}', but its content is {detected['label']} "
                      f"(first bytes {detected['magic_hex']}).",
                      "The type was decided from the file's own bytes, not its name."],
        limitations=["A wrong extension says nothing about whether the content itself was altered."],
        alternative_explanations=["The file was renamed by a person or tool, exported with the wrong suffix, or "
                                  "deliberately disguised.",
                                  "Some recorders write one container format under another format's extension."],
        recommended_action="Treat the detected content type as authoritative; ask where the file came from.")
