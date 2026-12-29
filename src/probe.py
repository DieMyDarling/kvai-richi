from pathlib import Path
import math

from .cache import fingerprint, source_identity
from .ffmpeg_tools import MediaError, rate
from .models import SourceMedia

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv"}
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def scan(directory: Path, recursive=False):
    if not directory.is_dir():
        raise ValueError(f"Input folder does not exist: {directory}")
    files = directory.rglob("*") if recursive else directory.iterdir()
    return sorted((p.resolve() for p in files if p.is_file()
                   and p.suffix.lower() in VIDEO_EXTENSIONS | PHOTO_EXTENSIONS),
                  key=lambda p: str(p).casefold())


def open_photo(path):
    from PIL import Image
    if Path(path).suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise MediaError("HEIC/HEIF needs pillow-heif: pip install pillow-heif") from exc
        register_heif_opener()
    return Image.open(path)


def probe_source(path: Path, ff):
    kind = "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "photo"
    if kind == "photo":
        with open_photo(path) as image:
            data = dict(width=image.width, height=image.height,
                orientation=image.getexif().get(274, 1), format=image.format,
                has_icc=bool(image.info.get("icc_profile")))
    else:
        raw = ff.probe(path)
        video = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"
                      and not s.get("disposition", {}).get("attached_pic")), None)
        if video is None:
            raise MediaError("No video stream")
        duration = float(video.get("duration") or raw.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or duration <= 0:
            raise MediaError("Invalid or missing video duration")
        side = video.get("side_data_list", [])
        rotation = float(video.get("tags", {}).get("rotate", 0))
        for item in side:
            if "rotation" in item:
                rotation = float(item["rotation"])
        hdr = video.get("color_transfer") in {"smpte2084", "arib-std-b67"}
        dolby = any("DOVI" in i.get("side_data_type", "") for i in side)
        data = {k: video.get(k) for k in ["width", "height", "pix_fmt", "avg_frame_rate",
                "r_frame_rate", "time_base", "color_space", "color_transfer", "color_primaries",
                "color_range", "sample_aspect_ratio"]}
        data.update(duration=duration, codec=video.get("codec_name"),
            pixel_format=video.get("pix_fmt"), fps=rate(video.get("avg_frame_rate")),
            rotation=rotation, hdr=hdr, dolby_vision=dolby, side_data=side,
            has_audio=any(s.get("codec_type") == "audio" for s in raw.get("streams", [])))
    return SourceMedia(source_identity(path), str(path), fingerprint(path), kind, data)
