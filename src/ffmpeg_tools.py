from fractions import Fraction
from pathlib import Path
import json
import logging
import os
import re
import shutil
import subprocess

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


class MediaError(RuntimeError):
    pass


def run(args, timeout=7200, binary=False):
    LOG.debug("Command: %s", subprocess.list2cmdline([str(a) for a in args]))
    try:
        proc = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError as exc:
        raise MediaError(f"Executable missing: {args[0]}. Install FFmpeg and ffprobe.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"Operation timed out after {timeout}s: {args[0]}") from exc
    if proc.returncode:
        raise MediaError(proc.stderr.decode("utf-8", errors="replace")[-4000:].strip())
    return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")


def locate(name):
    configured = os.environ.get(name.upper())
    if configured:
        if not Path(configured).is_file():
            raise MediaError(f"{name.upper()} points to a missing executable: {configured}")
        return configured
    found = shutil.which(name)
    if found:
        return found
    suffix = ".exe" if os.name == "nt" else ""
    local = sorted((ROOT / "vendor").glob(f"**/{name}{suffix}"))
    if local:
        return str(local[0])
    raise MediaError(f"{name} not found. Install FFmpeg (macOS: brew install ffmpeg; "
        "Windows: winget install Gyan.FFmpeg), reopen the terminal, or place ffmpeg/ffprobe "
        "in reel-maker/vendor/bin. Environment variables FFMPEG and FFPROBE also work.")


class FFmpeg:
    def __init__(self):
        self.ffmpeg = locate("ffmpeg")
        self.ffprobe = locate("ffprobe")
        self.version = run([self.ffmpeg, "-version"], timeout=30).splitlines()[0]
        release = re.search(r"ffmpeg version (\d+)\.", self.version)
        if release and int(release[1]) < 7:
            raise MediaError("FFmpeg 7 or later is required; this build is too old")
        run([self.ffprobe, "-version"], timeout=30)
        self.filters = run([self.ffmpeg, "-hide_banner", "-filters"], timeout=30)
        encoders = run([self.ffmpeg, "-hide_banner", "-encoders"], timeout=30)
        if "libx264" not in encoders:
            raise MediaError("FFmpeg must include the libx264 encoder")

    def encode(self, args):
        return run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-filter_threads", "1", "-filter_complex_threads", "1", *args])

    def probe(self, path, count_frames=False):
        args = [self.ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json"]
        if count_frames:
            args.append("-count_frames")
        return json.loads(run([*args, path], timeout=180))


def rate(value):
    try:
        return float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return 0.0


def assert_video_contract(ff, path, expected_frames=None, full=False, *, audio=False):
    data = ff.probe(path, count_frames=full)
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"), {})
    actual = (video.get("width"), video.get("height"), video.get("codec_name"), video.get("pix_fmt"))
    if actual != (1080, 1920, "h264", "yuv420p"):
        raise MediaError(f"Output format check failed: {actual}")
    audio_streams = [s for s in streams if s['codec_type'] == 'audio']
    if not audio and audio_streams:
        raise MediaError("Unexpected audio stream")
    if audio and (len(audio_streams) != 1 or audio_streams[0].get('codec_name') != 'aac'):
        raise MediaError('Expected one AAC audio stream')
    if any(abs(rate(video.get(key)) - 30) > 0.001 for key in ("avg_frame_rate", "r_frame_rate")):
        raise MediaError("Output must be 30 FPS CFR")
    if video.get("color_transfer") != "bt709" or video.get("color_primaries") != "bt709":
        raise MediaError("Output must be tagged SDR BT.709")
    rotation = float(video.get("tags", {}).get("rotate", 0))
    rotation += sum(float(s.get("rotation", 0)) for s in video.get("side_data_list", []))
    if rotation % 360:
        raise MediaError("Output still has rotation metadata")
    if expected_frames is not None:
        count = video.get("nb_read_frames") if full else video.get("nb_frames")
        if count is None or count == "N/A":
            count = round(float(video.get("duration", data["format"]["duration"])) * 30)
        if int(count) != expected_frames:
            raise MediaError(f"Output has {count} frames, expected {expected_frames}")
    return data
