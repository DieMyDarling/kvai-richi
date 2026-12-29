"""Create small synthetic fixtures, never mixed with the user's media directory."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ffmpeg_tools import FFmpeg


def create_demo(root: Path):
    from PIL import Image, ImageDraw
    import cv2
    import numpy as np
    root.mkdir(parents=True, exist_ok=True)
    ff = FFmpeg()
    for number in range(6):
        w, h = 480, 800
        yy, xx = np.mgrid[:h, :w]
        rgb = np.stack([(xx / w * 180 + number * 25) % 256,
                        (yy / h * 180 + 45) % 256,
                        np.full((h, w), 90 + number * 20)], axis=2).astype(np.uint8)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for i in range(10):
            x, y = 30 + i * 39, 50 + (i * 77 + number * 25) % 620
            draw.ellipse((x, y, x + 45, y + 45), fill=(220, 200 - i * 10, 40 + i * 15))
        draw.text((30, 30), f"SYNTHETIC PHOTO {number + 1}", fill="white", font_size=28)
        image.save(root / f"photo_{number + 1}.jpg", quality=95)
    for number in range(4):
        w, h, fps = 180, 320, 30
        raw_path = root / f"raw_{number}.mp4"
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create the synthetic clip")
        rng = np.random.default_rng(100 + number)
        background = (rng.random((h + 80, w + 100, 3)) * 255).astype(np.uint8)
        background = cv2.GaussianBlur(background, (5, 5), 1)
        for i in range(9 * fps):
            offset = int(i * 0.22)
            frame = background[25:25+h, offset:offset+w].copy()
            # First 0.8s jitter/blur, middle smooth pan, last 0.7s phone movement.
            if i < 24 or i > 249:
                shift = 9 if i % 2 else -9
                frame = cv2.warpAffine(frame, np.float32([[1, 0, shift], [0, 1, -shift]]), (w, h),
                                       borderMode=cv2.BORDER_REFLECT)
                frame = cv2.GaussianBlur(frame, (11, 11), 4)
            cv2.putText(frame, f"CLIP {number + 1}", (8, 290), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            writer.write(frame)
        writer.release()
        target = root / f"video_{number + 1}.mov"
        codec = "libx265" if number == 1 else "libx264"
        args = ["-i", raw_path, "-vf", "fps=60" if number == 1 else "fps=30",
                "-c:v", codec, "-preset", "ultrafast", "-threads", "2"]
        if codec == "libx265":
            args += ["-x265-params", "pools=2:frame-threads=1:log-level=error", "-tag:v", "hvc1"]
        ff.encode([*args, target])
        raw_path.unlink()
    (root / "broken.mov").write_bytes(b"Intentionally corrupt integration fixture")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("verification/demo-media"))
    args = parser.parse_args()
    create_demo(args.output.resolve())
    print(f"Created synthetic media in {args.output}")
