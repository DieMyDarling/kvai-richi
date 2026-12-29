from io import BytesIO
from pathlib import Path
import logging
import os

from .ffmpeg_tools import MediaError, assert_video_contract, rate
from .models import NormalizedMedia
from .probe import open_photo

LOG = logging.getLogger(__name__)


def video_filter(probe, cfg, available_filters, *, placement=None):
    n = cfg.normalization
    filters = []
    if probe.get("dolby_vision") and not probe.get("hdr"):
        raise MediaError("Unsupported Dolby Vision base layer: expected tagged PQ or HLG. "
                         "Export this clip as SDR first.")
    if probe.get("hdr"):
        if "zscale" not in available_filters or "tonemap" not in available_filters:
            raise MediaError("HDR requires an FFmpeg build with zscale and tonemap")
        primaries = probe.get("color_primaries")
        matrix = probe.get("color_space")
        if primaries in {None, "unknown", "unspecified"}:
            primaries = "bt2020"
            LOG.warning("HDR color primaries missing; assuming BT.2020")
        if matrix in {None, "unknown", "unspecified"}:
            matrix = "bt2020nc"
            LOG.warning("HDR color matrix missing; assuming BT.2020 non-constant")
        if n["tonemap"] == "natural":
            # Linearized HLG can lose peak inference. Make the white point explicit
            # and preserve highlight chroma instead of desaturating towards white.
            peak = n["hdr_peak_nits"] / n["nominal_peak"]
            mapper = f"tonemap=tonemap=hable:desat=0:peak={peak:.8g}"
        else:
            mapper = f"tonemap=tonemap={n['tonemap']}:desat=2"
        filters.extend([
            f"zscale=pin={primaries}:min={matrix}:tin={probe['color_transfer']}:t=linear:npl={n['nominal_peak']}",
            "format=gbrpf32le", "zscale=p=bt709", mapper,
            "zscale=t=bt709:m=bt709:r=tv", "format=yuv420p"])
    elif (probe.get("color_primaries") not in {None, "unknown", "unspecified", "bt709"}
          and all(probe.get(k) not in {None, "unknown", "unspecified"}
                  for k in ("color_space", "color_transfer", "color_primaries"))):
        filters.append("colorspace=all=bt709:format=yuv420p")
    # FFmpeg autorotation occurs before this filter graph.
    w, h = probe["width"], probe["height"]
    sar = rate(str(probe.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or 1
    w *= sar
    if abs(round(probe.get("rotation", 0))) % 180 == 90:
        w, h = h, w
    target = cfg.output["width"] / cfg.output["height"]
    close = abs(w / h / target - 1) <= n["crop_tolerance"]
    # First physically square the pixels, then fit/crop without distortion.
    filters.extend(["scale=w='trunc(iw*sar/2)*2':h=ih", "setsar=1"])
    if placement is not None:
        filters.append(placement)
    elif n.get('framing') == 'auto':
        from .framing import choose_framing, frame_filter
        layout = choose_framing(w, h, n['crop_tolerance'], (n['anchor_x'], n['anchor_y']))
        filters.append(frame_filter(layout))
    elif close:
        filters.extend(["scale=1080:1920:force_original_aspect_ratio=increase:force_divisible_by=2",
                        "crop=1080:1920"])
    else:
        filters.extend(["scale=1080:1920:force_original_aspect_ratio=decrease:force_divisible_by=2",
                        "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black"])
    filters.extend(["fps=30", "setpts=PTS-STARTPTS", "setsar=1", "format=yuv420p", "sidedata=delete",
                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited"])
    return ",".join(filters)


def normalize(source, root: Path, cfg, ff, key, *, start_frame=0, frames=None):
    from PIL import Image, ImageCms, ImageOps
    if frames is not None:
        if source.type != 'video' or type(frames) is not int or frames <= 0 or type(start_frame) is not int or start_frame < 0:
            raise ValueError('Invalid normalization interval')
        from .cache import signature
        key = signature([key, start_frame, frames, 'segment-v1'])
    root.mkdir(parents=True, exist_ok=True)
    suffix = ".mp4" if source.type == "video" else ".jpg"
    target = root / f"{source.id}-{source.fingerprint[:12]}-{key[:12]}{suffix}"
    temporary = target.with_name(target.stem + ".partial" + suffix)
    try:
        if source.type == "video":
            vf = video_filter(source.probe, cfg, ff.filters)
            seek = ['-ss', f'{start_frame / 30:.9f}'] if frames is not None else []
            limit = ['-frames:v', str(frames)] if frames is not None else []
            ff.encode(["-threads", "1", *seek, "-i", source.source, *limit, "-map", "0:V:0", "-an", "-sn", "-dn",
                "-vf", vf, "-c:v", "libx264", "-preset", cfg.normalization["preset"],
                "-crf", str(cfg.normalization["crf"]), "-threads", str(cfg.output["threads"]),
                "-r", "30", "-fps_mode", "cfr", "-video_track_timescale", "15360", "-map_metadata", "-1",
                "-metadata:s:v:0", "rotate=0", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart", temporary])
            data = assert_video_contract(ff, temporary, frames)
            stream = next(s for s in data["streams"] if s["codec_type"] == "video")
            duration = float(stream.get("duration") or data["format"]["duration"])
            width, height = 1080, 1920
        else:
            with open_photo(source.source) as original:
                original.load()
                image = ImageOps.exif_transpose(original)
                profile = original.info.get("icc_profile")
                if profile:
                    try:
                        image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(BytesIO(profile)),
                            ImageCms.createProfile("sRGB"), outputMode="RGB")
                    except (ValueError, OSError, ImageCms.PyCMSError) as exc:
                        raise MediaError(f"Cannot convert embedded photo color profile: {exc}") from exc
                if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    background = Image.new("RGBA", image.size, "black")
                    image = Image.alpha_composite(background, rgba).convert("RGB")
                else:
                    image = image.convert("RGB")
                factor = cfg.normalization["photo_supersample"]
                if cfg.normalization.get('framing') == 'auto':
                    image = ImageOps.contain(image, (1080 * factor, 1920 * factor), Image.Resampling.LANCZOS)
                else:
                    image = ImageOps.fit(image, (1080 * factor, 1920 * factor), Image.Resampling.LANCZOS)
                image.save(temporary, quality=95, subsampling=0)
                width, height = image.size
                duration = 0
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return NormalizedMedia(source.id, source.source, source.fingerprint, source.type,
                           str(target.resolve()), duration, width, height, 0, duration)
