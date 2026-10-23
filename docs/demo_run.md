# End-to-end demonstration (controlled fixtures)

Times below were measured from the files: burned-in clock by OCR (CCTV), EXIF DateTimeOriginal (photos). Clock uncertainty (+/-0.5 s each, both asserted synchronised to NTP) and the event links are *case-record assertions made for this demo*; they are not verified.

| Scenario | What it tests | Outcome | Distance / tolerance | Source findings kept |
|---|---|---|---|---|
| A | Photo time falls inside the CCTV clock span | **temporally_consistent** | 0s / 1s | 2 |
| B | Photo time is 2 min 18 s after the clip ends | **contradiction_candidate** | 154s / 1s | 2 |
| C | Clip's own clock jumps +8 s; photo time falls inside the skipped period | **contradiction_candidate** | 3s / 1s | 2 |
| D | Same photo as B, but no link between the items was established | **not_comparable** | n/a (no comparison made) | 2 |
| E | Same as B, but the phone clock is not asserted to be synchronised | **not_comparable** | n/a (no comparison made) | 2 |

## Reasons recorded for each result

**A (temporally_consistent)**
- The image_exif_date_time_original of EVD-b5f8baf71ded4863896f01a9cab39cc7 (2026-10-17T10:15:04 to 2026-10-17T10:15:05) falls within the recorded span of the video_overlay_clock of EVD-f02cb307858047a582b007c799eb2642.

**B (contradiction_candidate)**
- The image_exif_date_time_original of EVD-e7a34e9274d54b89b21f97aea7d55118 (2026-10-17T10:17:40 to 2026-10-17T10:17:41) is 154s outside the video_overlay_clock of EVD-f02cb307858047a582b007c799eb2642 (nearest span 2026-10-17T10:15:00 to 2026-10-17T10:15:06); the allowed tolerance is 1s, so it exceeds it by 153s.
- This is a contradiction candidate for investigation, not a finding that either item was altered.
- Alternative explanations recorded: The device clock was mis-set, in a different time zone, or not adjusted for daylight saving.; One device clock drifted by more than the declared uncertainty.; Burned-in overlay text and EXIF metadata are ordinary data: they can be wrong, reset or rewritten by software without any malicious intent.

**C (contradiction_candidate)**
- The image_exif_date_time_original of EVD-64ecdca69f064783a6a419c04db7a62d (2026-10-17T10:15:07 to 2026-10-17T10:15:08) is 3s outside the video_overlay_clock of EVD-7e825ec67dbf4dfa8874c759c0f9512d (nearest span 2026-10-17T10:15:11 to 2026-10-17T10:15:14); the allowed tolerance is 1s, so it exceeds it by 2s.
- This is a contradiction candidate for investigation, not a finding that either item was altered.
- Alternative explanations recorded: The reference recording's own clock skips this period (a jump or reset in the burned-in clock), which can arise from a recorder clock adjustment as well as from an edit.; The device clock was mis-set, in a different time zone, or not adjusted for daylight saving.; One device clock drifted by more than the declared uncertainty.

**D (not_comparable)**
- No explicit link between the two items was provided. Items are never correlated just because both carry a timestamp.

**E (not_comparable)**
- Clock synchronisation is not asserted for: phone.
- Without comparable clocks a time difference cannot be interpreted.

## Audit trail

- API verification: valid=True, events=30
- Standalone verifier (public key only): exit code 0, valid=True

A timestamp disagreement is reported as a *contradiction candidate*. It is never a tampering verdict; each result lists ordinary causes (clock set wrong, time zone, drift, wrong link).
