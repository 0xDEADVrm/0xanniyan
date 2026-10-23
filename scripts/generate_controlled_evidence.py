"""Generate controlled synthetic fixtures; no real case data is used."""
from pathlib import Path
import subprocess
import wave
import numpy as np
from PIL import Image, ImageDraw
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parents[1] / "sample_evidence"
OUT.mkdir(parents=True, exist_ok=True)


def make_images():
    w, h = 640, 360
    image = Image.new("RGB", (w, h), (195, 210, 220))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 250, w, h), fill=(95, 135, 90))
    draw.rectangle((70, 100, 260, 250), fill=(180, 130, 90))
    draw.polygon([(50, 105), (165, 35), (280, 105)], fill=(90, 70, 60))
    draw.rectangle((125, 150, 170, 205), fill=(70, 90, 110))
    image.save(OUT / "IMG-BASE.png")
    image.save(OUT / "IMG-BASE.jpg", quality=95)
    image.save(OUT / "IMG-RECOMPRESSED.jpg", quality=55)
    # Reopen the JPEG baseline first so the edit has a mixed compression history.
    with Image.open(OUT / "IMG-BASE.jpg") as jpeg_base:
        edited = jpeg_base.convert("RGB")
    ImageDraw.Draw(edited).ellipse(
        (430, 125, 510, 205), fill=(220, 35, 45),
        outline=(20, 20, 20), width=3
    )
    edited.save(OUT / "IMG-EDITED.jpg", quality=82)

    # Controlled EXIF DateTimeOriginal values for timestamp comparison tests.
    try:
        import piexif
        exif_a = {"0th": {}, "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2026:10:17 10:15:22"
        }, "GPS": {}, "1st": {}, "thumbnail": None}
        exif_b = {"0th": {}, "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2026:10:17 10:17:40"
        }, "GPS": {}, "1st": {}, "thumbnail": None}
        image.save(OUT / "IMG-EXIF-BASE.jpg", quality=95,
                   exif=piexif.dump(exif_a))
        image.save(OUT / "IMG-EXIF-MISMATCH.jpg", quality=95,
                   exif=piexif.dump(exif_b))
        # Photos for cross-modal correlation against the CCTV clips (overlay clock 10:15:00-10:15:05 on
        # 2026-10-17; the TIMESTAMP-JUMP clip skips 10:15:03 -> 10:15:11).
        for name, stamp in (("IMG-EXIF-INCLIP.jpg", b"2026:10:17 10:15:04"),
                            ("IMG-EXIF-INGAP.jpg", b"2026:10:17 10:15:07")):
            extra = {"0th": {}, "Exif": {piexif.ExifIFD.DateTimeOriginal: stamp},
                     "GPS": {}, "1st": {}, "thumbnail": None}
            image.save(OUT / name, quality=95, exif=piexif.dump(extra))
    except ImportError:
        # Pillow's built-in Exif API is sufficient for these controlled timestamp tags.
        for filename, timestamp in (
            ("IMG-EXIF-BASE.jpg", "2026:10:17 10:15:22"),
            ("IMG-EXIF-MISMATCH.jpg", "2026:10:17 10:17:40"),
            ("IMG-EXIF-INCLIP.jpg", "2026:10:17 10:15:04"),
            ("IMG-EXIF-INGAP.jpg", "2026:10:17 10:15:07"),
        ):
            exif = image.getexif()
            exif_ifd = exif.get_ifd(0x8769)  # Exif IFD pointer
            exif_ifd[0x9003] = timestamp     # DateTimeOriginal
            exif[0x8769] = exif_ifd
            image.save(OUT / filename, quality=95, exif=exif)
        print("Generated EXIF timestamp fixtures with Pillow's built-in Exif support.")


def make_audio():
    rate = 16000
    duration = 4.0
    t = np.arange(int(rate * duration)) / rate
    signal = 0.22 * np.sin(2 * np.pi * 440 * t)
    signal[int(1.8 * rate):int(2.05 * rate)] = 0.0
    with wave.open(str(OUT / "AUD-SILENT-GAP.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        wf.writeframes(np.int16(signal * 32767).tobytes())

    # Deliberate splice: phase/frequency change plus amplitude jump.
    splice = 0.20 * np.sin(2 * np.pi * 330 * t)
    cut = int(2.0 * rate)
    splice[cut:] = 0.85 * np.sin(2 * np.pi * 880 * t[cut:])
    with wave.open(str(OUT / "AUD-SPLICED.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        wf.writeframes(np.int16(np.clip(splice, -1, 1) * 32767).tobytes())

    # Natural-looking control: continuous tone with a gentle amplitude envelope.
    envelope = np.ones_like(t)
    envelope[int(1.4 * rate):int(1.8 * rate)] = np.linspace(1, 0, int(0.4*rate))
    envelope[int(1.8 * rate):int(2.2 * rate)] = np.linspace(0, 1, int(0.4*rate))
    control = 0.20 * envelope * np.sin(2 * np.pi * 440 * t)
    with wave.open(str(OUT / "AUD-CONTROL.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        wf.writeframes(np.int16(control * 32767).tobytes())


def render_cctv_frame(frame_no, stamp_seconds, *, moving=True, noise=None):
    """Render one synthetic CCTV frame with a burned-in timestamp.

    stamp_seconds is the seconds field shown in the overlay, so a fixture can
    make the visible clock disagree with frame order. Noise (std-dev in 8-bit
    levels) is added to the whole frame, including the timestamp, to avoid
    tuning analysis only to idealised flat video.
    """
    import cv2

    frame = np.full((360, 640, 3), (45, 45, 45), dtype=np.uint8)
    x = 70 + (frame_no if moving else 0) * 3
    cv2.rectangle(frame, (x, 120), (x + 80, 220), (0, 180, 220), -1)
    stamp = f"2026-10-17 10:15:{stamp_seconds:02d}"
    cv2.putText(frame, stamp, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    if noise:
        rng = np.random.default_rng(1000 + frame_no)
        frame = np.clip(frame.astype(np.float32)
                        + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame


def make_video():
    try:
        import cv2
    except ImportError:
        print("OpenCV missing: skipping video fixtures.")
        return

    render = render_cctv_frame

    # One-second increments make the overlay readable for OCR.
    frames = [render(n, n // 10) for n in range(60)]

    def write_video(path, frame_list, fps=10.0):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360)
        )
        if not writer.isOpened():
            print(f"Video codec unavailable; skipped {path.name}")
            return
        for frame in frame_list:
            writer.write(frame)
        writer.release()

    write_video(OUT / "CCTV-BASE.mp4", frames)
    duplicate = frames[:31] + [frames[30].copy()] + frames[31:]
    write_video(OUT / "CCTV-DUPLICATE-FRAME.mp4", duplicate)
    removed = frames[:30] + frames[31:]
    write_video(OUT / "CCTV-REMOVED-FRAME.mp4", removed)

    # Visible clock jumps +8 s at frame 30 while the frames and motion continue
    # smoothly: a burned-in timestamp that disagrees with frame order.
    write_video(OUT / "CCTV-TIMESTAMP-JUMP.mp4",
                [render(n, n // 10 + (8 if n >= 30 else 0)) for n in range(60)])

    # Legitimate static scene: nothing moves, so identical consecutive frames
    # are expected and must not be treated as evidence of duplication.
    write_video(OUT / "CCTV-STATIC-CONTROL.mp4",
                [render(n, n // 10, moving=False) for n in range(60)])

    # Noisy variants of the base/duplicate/removed clips (sensor-like noise).
    noisy = [render(n, n // 10, noise=4.0) for n in range(60)]
    write_video(OUT / "CCTV-NOISY-BASE.mp4", noisy)
    write_video(OUT / "CCTV-NOISY-DUPLICATE-FRAME.mp4",
                noisy[:31] + [noisy[30].copy()] + noisy[31:])
    write_video(OUT / "CCTV-NOISY-REMOVED-FRAME.mp4", noisy[:30] + noisy[31:])

    # Encoding-related control: re-encode at a lower frame rate with FFmpeg.
    # -fps_mode replaces the deprecated -vsync on FFmpeg >= 5.1; fall back for older builds.
    source = OUT / "CCTV-BASE.mp4"
    target = OUT / "CCTV-ENCODED-CONTROL.mp4"
    for flag in ("-fps_mode", "-vsync"):
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-vf", "fps=7",
                 flag, "vfr", "-an", str(target)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            break
        except FileNotFoundError:
            print("FFmpeg unavailable: skipped encoding-control video.")
            break
        except subprocess.CalledProcessError:
            if flag == "-vsync":
                print("FFmpeg failed: skipped encoding-control video.")


if __name__ == "__main__":
    make_images()
    make_audio()
    make_video()
    print(f"Fixtures written to {OUT}")
