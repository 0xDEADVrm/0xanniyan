"""End-to-end demonstration on real files, through the real API and audit log.

    python scripts/demo_end_to_end.py [--output docs/demo_run.md] [--keep DIR]

Generates the controlled fixtures, uploads them, analyses them, correlates linked pairs, and then verifies the
audit chain with the *standalone* verifier and the exported public key. All times in the output are measured
from the files (burned-in clock via OCR, EXIF from the photo); none are typed in. The clock-uncertainty values
and the event links are case-record assertions, and the output says so.

These are synthetic controlled fixtures. Results show the pipeline behaves as designed; they are not a
measure of accuracy on real evidence.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.api import create_app  # noqa: E402
from app.analyzers.video import tesseract_command  # noqa: E402

CAMERA = {"clock_id": "phone", "utc_offset_minutes": 330, "uncertainty_s": 0.5, "synchronized_to": "NTP",
          "asserted_by": "case record (demo assumption)"}
DVR = {"clock_id": "dvr", "utc_offset_minutes": 330, "uncertainty_s": 0.5, "synchronized_to": "NTP",
       "asserted_by": "case record (demo assumption)"}

SCENARIOS = [
    ("A", "Photo time falls inside the CCTV clock span", "CCTV-BASE.mp4", "IMG-EXIF-INCLIP.jpg", True, {}),
    ("B", "Photo time is 2 min 18 s after the clip ends", "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", True, {}),
    ("C", "Clip's own clock jumps +8 s; photo time falls inside the skipped period",
     "CCTV-TIMESTAMP-JUMP.mp4", "IMG-EXIF-INGAP.jpg", True, {}),
    ("D", "Same photo as B, but no link between the items was established",
     "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", False, {}),
    ("E", "Same as B, but the phone clock is not asserted to be synchronised",
     "CCTV-BASE.mp4", "IMG-EXIF-MISMATCH.jpg", True, {"subject_clock": {**CAMERA, "synchronized_to": None}}),
]


def load_generator(out: Path):
    spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "generate_controlled_evidence.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.OUT = out
    out.mkdir(parents=True, exist_ok=True)
    gen.make_images()
    gen.make_video()
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output")
    ap.add_argument("--json")
    ap.add_argument("--keep")
    args = ap.parse_args()
    if tesseract_command() is None:
        sys.exit("Tesseract is required for the burned-in clock; install it and retry.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(args.keep) if args.keep else Path(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        fixtures = tmp / "fixtures"
        load_generator(fixtures)
        data, trust, keys = tmp / "data", tmp / "trust", tmp / "keys"
        app = create_app(db_path=data / "audit.db", evidence_dir=data / "evidence", artifact_dir=data / "artifacts",
                         private_key_path=keys / "k.pem", anchor_path=trust / "head.json")
        rows, uploaded = [], {}
        with TestClient(app) as client:
            def acquire(name):
                if name not in uploaded:
                    p = fixtures / name
                    r = client.post("/api/v1/evidence", files={"file": (name, p.read_bytes(), "application/octet-stream")})
                    r.raise_for_status()
                    uploaded[name] = r.json()
                    a = client.post(f"/api/v1/evidence/{uploaded[name]['evidence_id']}/analyze")
                    a.raise_for_status()
                    uploaded[name]["analysis"] = a.json()
                return uploaded[name]

            for sid, title, video_name, photo_name, linked, over in SCENARIOS:
                video, photo = acquire(video_name), acquire(photo_name)
                body = {"subject_evidence_id": photo["evidence_id"], "reference_evidence_id": video["evidence_id"],
                        "subject_clock": CAMERA, "reference_clock": DVR, **over}
                if linked:
                    body["link"] = {"link_id": f"LINK-{sid}", "subject_evidence_id": photo["evidence_id"],
                                    "reference_evidence_id": video["evidence_id"], "relation": "captured_during",
                                    "asserted_by": "demo case record",
                                    "basis": "Photo and CCTV channel cover the same corridor (demo assumption)"}
                resp = client.post("/api/v1/correlations", json=body)
                resp.raise_for_status()
                out = resp.json()
                rows.append({"scenario": sid, "title": title, "video": video_name, "photo": photo_name,
                             "linked": linked, "outcome": out["result"]["outcome"], "digest": out["digest"],
                             "reasons": out["result"]["reasons"], "computed": out["result"]["computed"],
                             "alternatives": out["result"]["alternative_explanations"],
                             "supporting": [f"{s['category']}:{s['status']}" for s in out["result"]["supporting_findings"]],
                             "audit_sequence": out["result"]["audit_references"][0]["sequence"]})
            api_verify = client.get("/api/v1/audit/verify").json()

        pub = keys / "public.pem"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_public_key.py"), "--private-key",
                        str(keys / "k.pem"), "--output", str(pub)], check=True, capture_output=True)
        standalone = subprocess.run([sys.executable, "-m", "app.verify_audit", "--db", str(data / "audit.db"),
                                     "--anchor", str(trust / "head.json"), "--public-key", str(pub)],
                                    capture_output=True, text=True, cwd=ROOT)
        standalone_report = json.loads(standalone.stdout)

    lines = ["# End-to-end demonstration (controlled fixtures)", "",
             "Times below were measured from the files: burned-in clock by OCR (CCTV), EXIF DateTimeOriginal "
             "(photos). Clock uncertainty (+/-0.5 s each, both asserted synchronised to NTP) and the event "
             "links are *case-record assertions made for this demo*; they are not verified.", "",
             "| Scenario | What it tests | Outcome | Distance / tolerance | Source findings kept |",
             "|---|---|---|---|---|"]
    for r in rows:
        c = r["computed"]
        dist = f"{c.get('distance_s'):g}s / {c.get('tolerance_s'):g}s" if c else "n/a (no comparison made)"
        lines.append(f"| {r['scenario']} | {r['title']} | **{r['outcome']}** | {dist} | {len(r['supporting'])} |")
    lines += ["", "## Reasons recorded for each result", ""]
    for r in rows:
        lines.append(f"**{r['scenario']} ({r['outcome']})**")
        lines += [f"- {x}" for x in r["reasons"][:3]]
        if r["alternatives"] and r["outcome"] == "contradiction_candidate":
            lines.append("- Alternative explanations recorded: " + "; ".join(r["alternatives"][:3]))
        lines.append("")
    lines += ["## Audit trail", "",
              f"- API verification: valid={api_verify.get('valid')}, events={api_verify.get('event_count')}",
              f"- Standalone verifier (public key only): exit code {standalone.returncode}, "
              f"valid={standalone_report.get('valid')}", "",
              "A timestamp disagreement is reported as a *contradiction candidate*. It is never a tampering "
              "verdict; each result lists ordinary causes (clock set wrong, time zone, drift, wrong link).", ""]
    text = "\n".join(lines)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps({"scenarios": rows, "api_verify": api_verify,
                                               "standalone_verify": standalone_report}, indent=2, default=str))
    expected = {"A": "temporally_consistent", "B": "contradiction_candidate", "C": "contradiction_candidate",
                "D": "not_comparable", "E": "not_comparable"}
    bad = [r["scenario"] for r in rows if r["outcome"] != expected[r["scenario"]]]
    ok = not bad and api_verify.get("valid") and standalone_report.get("valid")
    if not ok:
        print(f"DEMO CHECK FAILED: unexpected outcomes {bad}", file=sys.stderr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
