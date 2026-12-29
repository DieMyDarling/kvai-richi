from pathlib import Path
import logging
import os

from ..cache import atomic_json
from ..config import from_dict
from ..ffmpeg_tools import MediaError, assert_video_contract
from ..planner import validate_plan
from .photos import photo_filter
from .transitions import join_graph

LOG = logging.getLogger(__name__)


def render_plan(plan, destination: Path, ff, *, preview=False, progress=None):
    validate_plan(plan)
    cfg = from_dict(plan.config)
    args, filters = [], []
    for index, item in enumerate(plan.items):
        if progress:
            progress(index, len(plan.items))
        if item.type == 'video' and item.source_probe:
            from ..cache import fingerprint, normalization_key
            from ..models import SourceMedia
            from ..normalize import normalize
            source_path = Path(item.source)
            if not source_path.is_file() or fingerprint(source_path) != item.fingerprint:
                raise MediaError('Original source missing or changed; cannot rebuild selected segment')
            source = SourceMedia(item.id, item.source, item.fingerprint, 'video', item.source_probe)
            media = normalize(source, destination.parent / 'segments', cfg, ff, normalization_key(cfg),
                              start_frame=item.start_frame, frames=item.frames)
            item.normalized = media.path
            # Keep absolute source coordinates for signatures, history and EDL replay.
            item.normalized_offset_frame = item.start_frame
        if not Path(item.normalized).is_file():
            raise MediaError(f"Normalized source missing: {item.normalized}. Rebuild cache before replay.")
        if item.type == "video":
            args.extend(["-threads", "1", "-ss", f"{(item.start_frame - item.normalized_offset_frame) / plan.fps:.9f}",
                         "-t", f"{item.frames / plan.fps:.9f}", "-i", item.normalized])
            filters.append(f"[{index}:v]trim=end_frame={item.frames},setpts=PTS-STARTPTS,"
                           f"fps=30,setsar=1,format=yuv420p,settb=1/30[v{index}]")
        else:
            args.extend(["-threads", "1", "-i", item.normalized])
            filters.append(f"[{index}:v]{photo_filter(item, cfg, index)}[v{index}]")
    if progress:
        progress(len(plan.items), len(plan.items))
    filters.extend(join_graph(plan))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if plan.text_overlay.get('text'):
        from .text import overlay
        overlay_path = destination.with_suffix('.text.png')
        layout = overlay(plan.text_overlay['text'], overlay_path, plan.text_overlay.get('format'))
        plan.text_overlay.update(layout)
        args.extend(['-threads', '1', '-i', overlay_path])
        filters[-1] = filters[-1].replace('[outv]', '[basev]')
        filters.append(f'[basev][{len(plan.items)}:v]overlay=0:0:format=auto,format=yuv420p[outv]')
    graph_path = destination.with_suffix(".ffgraph")
    graph_path.write_text(";\n".join(filters), encoding="utf-8")
    if preview:
        ff.encode([*args, '-/filter_complex', graph_path, '-map', '[outv]',
                   '-frames:v', '1', '-threads', '1', '-c:v', 'png', '-update', '1', destination])
        return destination
    temporary = destination.with_name(destination.stem + ".partial.mp4")
    metadata = plan.to_dict()
    metadata.update(status="planned", ffmpeg_version=ff.version)
    atomic_json(destination.with_suffix(".json"), metadata)
    try:
        LOG.info("Rendering %s (%.2fs)...", destination.name, plan.frames / plan.fps)
        ff.encode([*args, "-/filter_complex", graph_path, "-map", "[outv]", "-an", "-sn", "-dn",
            "-frames:v", str(plan.frames), "-c:v", "libx264", "-crf", str(cfg.output["crf"]),
            "-preset", cfg.output["preset"], "-threads", str(cfg.output["threads"]),
            "-pix_fmt", "yuv420p", "-r", "30", "-fps_mode", "cfr", "-video_track_timescale", "15360",
            "-map_metadata", "-1", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart", temporary])
        assert_video_contract(ff, temporary, plan.frames)
        os.replace(temporary, destination)
        metadata.update(status="rendered", output=str(destination.resolve()))
        atomic_json(destination.with_suffix(".json"), metadata)
        LOG.info("Done: %s", destination)
    except (MediaError, OSError) as exc:
        metadata.update(status="failed", error=str(exc))
        atomic_json(destination.with_suffix(".json"), metadata)
        raise
    finally:
        temporary.unlink(missing_ok=True)
    return destination
