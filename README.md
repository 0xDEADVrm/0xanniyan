# ECHOFORENSICS 2.0 — Day 1 Starter

Includes:
- Shared Pydantic `Finding` schema with enforced uncertainty rationale.
- SQLite hash-chained audit log.
- Ed25519-signed checkpoint for every appended event.
- Chain and checkpoint verification tests.
- Synthetic image/audio fixtures and optional timestamp-overlay CCTV fixture.

## Setup (Python 3.11+)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
python scripts/generate_controlled_evidence.py
```

## Important security limitations

- This is a hackathon starter, not a certified evidence-management system.
- Protect the private signing key outside the repository and evidence directory.
- A locally generated key proves integrity relative to a trusted public key, not signer identity.
- SQLite permissions, backups, trusted checkpoint export, API authentication, upload validation,
  and secure key provisioning must be addressed before any real investigative use.
- Synthetic fixtures are controlled demonstrations, not evidence from real incidents.


## Audit hardening added

- `BEGIN IMMEDIATE` serializes the chain-head read and event insert.
- Every event has a signed checkpoint.
- A signed head anchor is written to a sidecar file after each append.
- Verification fails when the DB head is behind the anchor.
- `app.verify_audit` supports independent verification with an exported public key.
- `scripts/generate_controlled_evidence.py` adds EXIF variants (requires `piexif`),
  a removed-frame clip, spliced audio, and an optional FFmpeg re-encoded control clip.

### Standalone verification

Export the public key from the application key at setup time, then run:

```powershell
python -m app.verify_audit --db data/audit.sqlite3 --anchor data/audit.sqlite3.anchor.json --public-key public_keys/echoforensics-public.pem
```

The anchor must be copied to a trusted location outside the database's rollback/deletion boundary.
If both the database and anchor can be rolled back together, local verification alone cannot
detect that rollback. Do not describe this prototype as a fully append-only or certified chain of custody.


## Audit backup and upload API scaffold

Install dependencies and generate fixtures:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/generate_controlled_evidence.py
```

### Consistent SQLite backup

Do not copy only the `.db` file while SQLite WAL mode is enabled. Use the SQLite backup API:

```powershell
python -c "from app.db_backup import backup_database; backup_database('data/audit.sqlite3', 'backups/audit-snapshot.sqlite3')"
```

Back up the trusted anchor separately through your approved trusted-storage process. A DB backup and anchor from different points in time may fail verification, which is safer than silently treating them as a matching snapshot.

### Start the FastAPI scaffold (PowerShell)

Set an anchor location that is protected independently from the database, then start the API:

```powershell
$env:ECHOFORENSICS_TRUSTED_ANCHOR = 'D:\EchoTrust\audit-head.anchor.json'
$env:ECHOFORENSICS_DATA_DIR = 'D:\EchoData'
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

The first startup creates the database, signing key and evidence directory. Protect the private key outside the repository. Keep the anchor in a separately controlled location; setting a different path does not by itself establish trust if the same attacker can modify both locations. The example binds to `127.0.0.1`; do not expose this prototype to a network without authentication, authorization, TLS, rate limits, malware-safe handling, and operational hardening.

- `GET /health` — health check.
- `POST /api/v1/evidence` — multipart form upload with field name `file`.
- `GET /api/v1/evidence/{evidence_id}/verify` — re-hashes stored bytes, compares against the registry and acquisition event, and appends an `integrity_check` event.
- CORS permits `http://localhost:5173` and `http://127.0.0.1:5173` by default. Override with comma-separated `ECHOFORENSICS_CORS_ORIGINS`.
- Upload responses include `status`, `analysis_status`, and `anchor_synced`. If the DB event committed but writing the external anchor failed, the endpoint returns the committed acquisition with `anchor_synced: false`; operators must reconcile the anchor before claiming the latest event is externally anchored.
- Maximum upload size defaults to 100 MiB; configure explicitly in deployment code.
- Uploads receive generated storage names, SHA-256 hashes, metadata registry rows, and `evidence_acquired` audit events. Original filenames are metadata only.

This endpoint is a development scaffold, not a complete forensic acquisition service. It does not yet authenticate users, validate file formats, scan uploads, or provide transactional atomicity across the filesystem, registry and audit anchor. A failed response after a committed audit event requires reconciliation rather than blindly retrying the upload.

### Export public key for independent verification

```powershell
python scripts/export_public_key.py --private-key D:\private_keys\echoforensics-ed25519.pem --output public_keys\echoforensics-public.pem
python -m app.verify_audit --db D:\EchoData\audit.sqlite3 --anchor D:\EchoTrust\audit-head.anchor.json --public-key public_keys\echoforensics-public.pem
```

Distribute the public key through a trusted channel. The verifier intentionally does not load or require the private key.


### v3 API and analyzer contracts

- The app refuses a trusted anchor in the same directory as the DB, inside the evidence directory, or inside `ECHOFORENSICS_DATA_DIR`. This is a configuration guardrail; independently protect the anchor with separate access controls and backup/retention.
- `uvicorn app.api:app` fails during ASGI startup with a clear configuration error if `ECHOFORENSICS_TRUSTED_ANCHOR` is unset.
- `frontend/src/api.ts` and `frontend/src/types.ts` provide the matching upload/verification contracts for the React/Vite frontend.
- `app/analyzers/interface.py` exposes image/video/audio analyzer stubs returning `Finding` objects with explicit `inconclusive` status. These are interface placeholders, not real detectors.
- Stored files are marked read-only as best-effort defense in depth. Re-hashing through the verify endpoint remains necessary; a privileged user can change permissions.

Run the regression suite with `python -m pytest -q`. The API remains a prototype and is not suitable for real evidence without authentication, authorization, upload-content validation, robust crash reconciliation, and deployment hardening.

### v4: image analyzer and ASGI route regression

The module-level `app` now calls `create_app()` when `ECHOFORENSICS_TRUSTED_ANCHOR` is configured. This keeps the documented `uvicorn app.api:app` target connected to the real `/health`, acquisition, verification, and CORS routes. Without the environment variable, the ASGI app fails at startup with a clear configuration error.

`app/analyzers/image.py` adds a first image-analysis implementation:

- `ImageForensicsAnalyzer.analyze(evidence_id, path, reference_path=...)` compares available EXIF `DateTimeOriginal`/`DateTime` values when a reference image is supplied.
- For JPEG input, it writes an ELA visualization PNG under `analysis_artifacts/` (or the configured `artifact_dir`). The source image is not modified.
- For non-JPEG input, ELA is reported as not applicable rather than silently treated as a clean result.
- ELA output is an explanatory visualization only. It is not a calibrated score, does not establish tampering, and may show differences caused by legitimate recompression or export workflows.

Example from the repository root:

```python
from pathlib import Path
from app.analyzers.image import ImageForensicsAnalyzer

root = Path("sample_evidence")
analyzer = ImageForensicsAnalyzer(artifact_dir=Path("analysis_artifacts"))
findings = analyzer.analyze(
    "EVD-EXIF-MISMATCH",
    root / "IMG-EXIF-MISMATCH.jpg",
    reference_path=root / "IMG-EXIF-BASE.jpg",
)
for finding in findings:
    print(finding.model_dump_json(indent=2))
```

The FP-01 recompressed JPEG test asserts that ELA alone produces an `inconclusive` finding and does not claim tampering. This is a guardrail, not proof that the analyzer can classify all benign and manipulated images correctly. Timestamp comparisons are only meaningful when the images are intended to be comparable; EXIF values can be edited, copied, or affected by clock and timezone differences.

Validate the project with `python -m pytest -q`. The image analyzer is currently a callable module; it is not automatically run by the upload endpoint yet.


### v6: CCTV / video analyzer

`app/analyzers/video.py` adds `VideoForensicsAnalyzer(artifact_dir=...)`. `analyze(evidence_id, path)` returns schema-valid
`Finding` objects with rationale, limitations, alternative explanations and a recommended action.

| Check | Finding categories | What it means |
|---|---|---|
| CCTV-01 duplicate frames | `duplicate_frame` | Frame(s) identical (exact pixels) or near-identical to the previous one **relative to surrounding motion**. Static scenes are exempt. |
| CCTV-02 motion discontinuity | `motion_discontinuity`, `periodic_motion_pattern`, `frame_rate_irregularity_pattern`, `static_scene_limited_analysis` | An isolated step far above the clip's normal single-step difference. Keyframe-grid spikes and pervasive frame-rate conversion are reported as inconclusive **patterns**, not anomalies. |
| CCTV-03 burned-in timestamp | `timestamp_discontinuity`, `timestamp_second_frame_count`, `variable_frame_timing_pattern`, `timestamp_ocr_*` | OCR of the overlay clock. A clock jump, or a timestamp-second holding a different number of frames than the clip's normal second (an extra or missing frame). |
| Health | `video_unreadable`, `decode_incomplete`, `analysis_truncated`, `insufficient_frames` | Malformed, truncated, unsupported or oversized input never raises; it yields an inconclusive finding. |
| Summary | `frame_continuity_checks` | `no_anomaly_detected` plus which checks ran and which were limited. It never means "authentic". |

Each result also writes `<evidence-id>-frame-metrics.json` (per-pair differences, OCR reads, transitions, parameters) into
`artifact_dir`; its SHA-256 is in every finding's `location` and can feed the frame-integrity timeline chart.

```python
from pathlib import Path
from app.analyzers.video import VideoForensicsAnalyzer
a = VideoForensicsAnalyzer(artifact_dir=Path("analysis_artifacts"))
for f in a.analyze("EVD-1", Path("sample_evidence/CCTV-REMOVED-FRAME.mp4")):
    print(f.category, f.status, f.location.get("frame_range"))
```

**Requirements:** OpenCV (already in `requirements.txt`) and the **Tesseract OCR binary** for timestamp checks (not a pip
package). Linux: `apt install tesseract-ocr`. Windows: install the UB Mannheim build and add it to `PATH`, or set
`TESSERACT_CMD` to `tesseract.exe`. Without it the analyzer still runs the pixel checks and reports
`timestamp_ocr_unavailable`. FFmpeg is needed only to generate the `CCTV-ENCODED-CONTROL.mp4` fixture.

**New fixtures** (`python scripts/generate_controlled_evidence.py`): `CCTV-TIMESTAMP-JUMP`, `CCTV-STATIC-CONTROL`, and noisy
variants `CCTV-NOISY-BASE/-DUPLICATE-FRAME/-REMOVED-FRAME`. Existing fixtures are byte-identical to v5. Tests generate their
own copies in a temp directory, so they do not rely on the git-ignored `sample_evidence/*.mp4`.

**Measured results:** run `python scripts/evaluate_cctv.py --output docs/cctv_results.md`. The committed
`docs/cctv_results.md` records detections, controls, OCR transitions and a sensor-noise sweep. It exits non-zero if a
controlled case is missed or falsely flagged.

**Limitations to state out loud**
- Thresholds were chosen on these synthetic 60-frame clips and are **not calibrated on real CCTV**.
- The motion check misses a removed frame once sensor noise reaches about 8 grey levels; the timestamp-second check still
  caught it in the sweep, but only localises to a one-second window and needs the overlay to be OCR-readable.
- A real edit on exactly the encoder's keyframe grid would be filed under `periodic_motion_pattern`.
- Corrupted-but-decodable streams can look like edits. A burned-in clock jump shows that clock and frames disagree, not
  which one is wrong.
- Decoding uses OpenCV/FFmpeg on untrusted input: analyse real evidence in an isolated environment.
- The analyzer is not wired into the upload endpoint yet; the analysis artifact hash is not yet in the audit log.

## v6.1 — cross-environment fixes (CCTV analyzer)

v6 passed only on OpenCV 5.0.0. Under OpenCV 4.10/4.12 three tests failed. Root causes and fixes are in
`docs/cctv_results.md`. The suite now passes on OpenCV 5.0.0, 4.12.0 and 4.10.0. Thresholds are still tuned on
synthetic clips, not real CCTV footage. If Tesseract is missing, the clock is not located and is not masked, so a
large clock change can then register as motion.

## v7 — cross-modal correlation, end to end

`app/correlation.py` compares what two *explicitly linked* items say about when, and returns one of
`temporally_consistent`, `contradiction_candidate` or `not_comparable`. A disagreement is never a tampering
verdict; every result keeps the observations, supporting findings, tolerance breakdown, clock assumptions,
alternative explanations, limitations and its audit-log reference.

Pipeline (`app/pipeline.py`, endpoints in `app/api.py`):

1. `POST /api/v1/evidence` stores the file and records its SHA-256 in the audit chain.
2. `POST /api/v1/evidence/{id}/analyze` re-hashes the stored file first (a mismatch is refused and logged),
   detects the file type from content, runs the image or CCTV analyzer, and logs the findings hash and each
   artifact hash.
3. `POST /api/v1/correlations` takes the two evidence ids, an explicit link (who asserted it and why) and the
   clock assertions. Times are measured from the files: the burned-in clock from the hash-verified
   frame-metrics artifact, EXIF from the photo. Artifact and findings hashes are re-checked against the
   audit log. The result is logged as `correlation_completed` with its digest.
4. `GET /api/v1/audit/verify` (and the standalone `python -m app.verify_audit`) verify the chain.

Run `python scripts/demo_end_to_end.py --output docs/demo_run.md` for the five-scenario demonstration.

Limits: clock offsets, uncertainties and event links are case-record assertions that the system records but
cannot verify. Fixtures are synthetic; nothing here is calibrated on real evidence, and this is not a certified
chain-of-custody system.

## v8 — React/Vite frontend

```
# terminal 1 (backend; set the two environment variables first, see "Run" above)
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
# terminal 2
cd frontend
npm install
cp .env.example .env.local        # PowerShell: Copy-Item .env.example .env.local
npm run dev                       # or: npm run build && npm run preview -- --port 5173
```

Open http://127.0.0.1:5173. Journey: upload a CCTV clip and a photo -> Run analysis on each -> Correlation tab
(subject = the photo being checked, reference = the CCTV clip) -> Audit trail -> Verify chain. The evidence
list is restored from the backend on reload (`GET /api/v1/evidence`). The form defaults to clock
uncertainty 0.5 s per clock and 0 s extra tolerance; the allowed tolerance is shown on screen. The CORS
allow-list covers ports 5173 on localhost and 127.0.0.1 only. Full test run takes about 3 minutes
(`python -m pytest -q`; most of that is OCR on the video fixtures).

## v8.2 — real DVR exports

DVR exports are often MPEG program/transport streams (HEVC or H.264) saved with an `.mp4` name, sometimes with
audio that the MP4 container cannot hold. Stored evidence is identified by content, so these are accepted;
the analyzer reports `video_unreadable` if OpenCV cannot decode the codec inside. The burned-in clock is read
with three OCR passes (six if they disagree). If the OCR call limit (`max_ocr_calls`, default 6000) is reached,
the analysis says so (`timestamp_ocr_incomplete`) and a clock span is **not** derived from the partial read, so
a long clip can never produce a falsely short time span. Not yet validated on real CCTV overlays: the clock is
searched for only in the top and bottom 15% of the frame, and results depend on the overlay's font and contrast.

## v8.3 — repeated frames from re-encoding

Messaging apps and video tools convert variable to constant frame rate by repeating frames. The analyzer now
separates (a) repeats on a regular grid (`periodic_duplicate_pattern`), (b) more than five unrelated repeat events
(`frame_duplication_pattern`) and (c) a few isolated repeats (`duplicate_frame`, medium). Only (c) is a
suspicious indicator. A real repeat added to a converted clip is still reported because it falls off the grid.
A clip in which most frames are repeats is no longer called a "static scene".
Limitation: a genuine edit that lands on the grid, or one of several edits scattered through a clip that is
already full of repeats, is hidden by (a) and (b); these are therefore reported as inconclusive, never as clean.

## v8.4 — dataset evaluation and file-type checks

* `app/mediatype.py` decides a file's type from its bytes. If the extension does not match the content, the
  analysis adds a `file_extension_mismatch` finding (status `inconsistency`, with the ordinary explanations) and
  still analyses the file as what it really is. Audio, documents and other types are refused with the detected type
  named and logged; **audio analysis is not implemented**.
* `python scripts/evaluate_dataset.py /path/to/dataset --output dataset_report` inventories a folder read-only
  (SHA-256, detected type, extension check, EXIF fields, image and video analyzer output) and writes
  `report.md`, `report.json` and `inventory.csv`. It does not know the dataset's ground truth: compare the report
  with the organisers' description files and record both detections and misses.

## v8.5 — audio analyzer and optional AI voice score

**What was added**
- `app/analyzers/audio.py`: decodes audio (ffmpeg) and runs a signal check for digital-silence gaps (exact-zero runs
  inside speech; leading/trailing silence ignored; many gaps are reported as one pattern, not many indicators).
- An **optional** AI synthetic-voice classifier (Hugging Face `transformers`). Install with
  `pip install -r requirements-ai.txt`; choose the model with `ECHOFORENSICS_AUDIO_MODEL`.
  Without it the analyzer reports `ai_voice_model_unavailable` (inconclusive) and the signal check still runs.

**Honest limits**
- The model score is `score_type="model_score"`: uncalibrated, thresholds (0.2 / 0.8) are arbitrary, it is never a
  verdict, and a low score does not show a voice is genuine.
- The default model id was **not downloaded or run** during development (no access to the model hub from the
  build sandbox). Tests use stub classifiers only. Validate it on the dataset's labelled clips and report
  true/false positives and negatives before quoting any accuracy.
- Splice detection, noise-floor or codec-history analysis are not implemented. Audio cannot be time-correlated
  (correlation returns `not_comparable`).

## v9 — hardened backend, multi-model AI checks, Tailwind glass UI

### Backend security (`app/security.py`)
- **API key**: every `/api/*` route needs `X-API-Key: <key>` (or `Authorization: Bearer <key>`); `/health` stays public.
  Set `ECHOFORENSICS_API_KEY` (16+ chars). If you start `uvicorn app.api:app` without one, a random key is generated
  and printed in the terminal; set `ECHOFORENSICS_ALLOW_NO_AUTH=1` to opt out (local development only).
- Constant-time key comparison; 10 failed attempts per minute locks the client out (429); rate limit per client
  (`ECHOFORENSICS_RATE_LIMIT_PER_MIN`, default 240); upload and JSON size caps checked before processing;
  security headers on every reply; interactive docs and the OpenAPI schema are disabled when a key is set.
- **Limits, stated plainly**: one shared key, not user accounts or roles; limits are in memory and reset on restart;
  use TLS (a reverse proxy) beyond localhost; the evidence-store trust model is unchanged from earlier versions.

### AI checks (all optional, all labelled model scores)
- Install: `pip install -r requirements-ai.txt`. Choose models with `ECHOFORENSICS_AUDIO_MODELS` and
  `ECHOFORENSICS_IMAGE_MODELS` (comma-separated Hugging Face ids). **No model was downloaded or run during
  development** (the build sandbox cannot reach the model hub); tests use stub classifiers.
- With several models, a result is "suspicious" only if ALL agree; disagreement is reported as inconclusive.
- Image: `ai_image_model_score` (is the image AI-generated?). It says nothing about local edits to a real photo;
  the rule-based ELA/EXIF/video checks remain the measured part.
- **To make findings accurate, measure them**: `python scripts/calibrate_models.py labels.csv` prints true/false
  positive and negative counts for each model on your labelled files. Quote those numbers, not the model's reputation.
- `ECHOFORENSICS_DISABLE_AI=1` skips every model check.

### Frontend
Tailwind CSS (v3) glass design, API-key unlock screen (key kept in the browser tab's session storage only),
audio support. Build with `cd frontend && npm install && npm run build`.

### Deploying behind Nginx (same origin)
- `frontend/.env.production` sets `VITE_API_BASE_URL=` (empty), so the built site calls `/api/...` and `/health` on its own
  host. For local development copy `.env.example` to `.env.local`. Never put the API key in a `VITE_*` variable:
  Vite embeds those in public files. The key is typed into the unlock screen and kept in the tab's session storage.
- Proxy `/api/` and `/health` to the backend, set `client_max_body_size` at least as large as the upload limit, and
  start uvicorn with `--proxy-headers --forwarded-allow-ips 127.0.0.1` so rate limits and lockouts use each visitor's
  real address. Without that, every visitor shares the proxy's address and ten wrong keys would lock everyone out.
- Serve over HTTPS only.
