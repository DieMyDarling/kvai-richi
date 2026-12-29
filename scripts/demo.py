"""Render and verify a short edit made entirely from synthetic fixtures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

from create_demo import create_demo
from src.ffmpeg_tools import FFmpeg
from src.models import ReelPlan


ROOT = Path(__file__).resolve().parents[1]


def render(work):
    work.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="kvai-demo-", dir=work.resolve()))
    media, cache, output = run / "media", run / "cache", run / "output"
    create_demo(media)
    start = perf_counter()
    subprocess.run([
        sys.executable, str(ROOT / "make_reel.py"), "--input", str(media),
        "--output", str(output), "--cache", str(cache), "--duration", "12",
        "--seed", "42", "--style", "smooth",
    ], cwd=ROOT, check=True)
    elapsed = perf_counter() - start
    video, = output.glob("*.mp4")
    ffmpeg = FFmpeg()
    probe = ffmpeg.probe(video)
    stream, = probe["streams"]
    expected = {"width": 1080, "height": 1920, "codec_name": "h264",
                "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "codec_type": "video"}
    assert all(stream.get(key) == value for key, value in expected.items())
    assert abs(float(probe["format"]["duration"]) - 12.0) < 1 / 30
    assert int(stream["nb_frames"]) == 360
    subprocess.run([str(ffmpeg.ffmpeg), "-v", "error", "-xerror", "-i", str(video),
                    "-map", "0:v:0", "-f", "null", "-"], check=True)
    plan = ReelPlan.from_dict(json.loads(video.with_suffix(".json").read_text(encoding="utf-8")))
    assert plan.frames == 360 and video.with_suffix(".ffgraph").is_file()
    receipt = {
        "input": "synthetic photos and clips",
        "style": "smooth",
        "seed": 42,
        "video": expected,
        "seconds": 12,
        "frames": 360,
        "audio_streams": 0,
        "source_segments": len(plan.items),
        "decoded_without_errors": True,
        "edit_wall_seconds": round(elapsed, 2),
    }
    (run / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Video: {video}\nReceipt: {run / 'receipt.json'}")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    render(parser.parse_args().work)
