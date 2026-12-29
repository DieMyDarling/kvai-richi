from dataclasses import asdict
from pathlib import Path
import logging

from .cache import (ANALYSIS_VERSION, NORMALIZATION_VERSION, analysis_key, atomic_json,
                    cache_valid, fingerprint, load_json, normalization_key, source_identity, signature)
from .ffmpeg_tools import MediaError
from .models import NormalizedMedia, PhotoAnalysis
from .normalize import normalize
from .probe import probe_source, scan

LOG = logging.getLogger(__name__)


def build_library(directory, cache_root, cfg, ff, force_normalize=False,
                  force_analysis=False, recursive=False, progress=None, defer_video=False):
    import cv2
    from .analyzer.usable_range import analyze_video
    files = scan(directory, recursive)
    LOG.info("Found %d media files", len(files))
    index_path = cache_root / "index.json"
    index = load_json(index_path)
    if not isinstance(index, dict):
        index = {}
    nk, ak = normalization_key(cfg), analysis_key(cfg)
    if defer_video:
        # Separate source-backed analysis from the legacy normalized cache.
        nk, ak = signature([nk, 'source-backed-v1']), signature([ak, 'source-backed-v1'])
    needs_norm = sum(force_normalize or not cache_valid(index.get(source_identity(p)),
                     fingerprint(p), nk) for p in files)
    needs_analysis = sum(force_analysis or force_normalize or not cache_valid(
        index.get(source_identity(p)), fingerprint(p), nk, ak) for p in files)
    LOG.info("%d require normalization; %d require analysis", needs_norm, needs_analysis)
    library = []
    failures = []
    for number, path in enumerate(files, 1):
        if progress:
            progress(number - 1, len(files))
        try:
            sid, fp = source_identity(path), fingerprint(path)
            entry = index.get(sid, {})
            norm_valid = not force_normalize and cache_valid(entry, fp, nk)
            if norm_valid:
                media = NormalizedMedia(**entry["media"])
            else:
                LOG.info("Preparing [%d/%d] %s", number, len(files), path.name)
                source = probe_source(path, ff)
                if defer_video and source.type == 'video':
                    duration = source.probe['duration']
                    media = NormalizedMedia(source.id, source.source, source.fingerprint,
                        'video', source.source, duration, usable_end=duration, source_probe=source.probe)
                else:
                    media = normalize(source, cache_root / "normalized", cfg, ff, nk)
                entry = dict(source=asdict(source), fingerprint=fp, normalization_key=nk,
                             normalization_version=NORMALIZATION_VERSION, media=asdict(media))
                index[sid] = entry
                atomic_json(index_path, index)
            if force_analysis or not norm_valid or not cache_valid(entry, fp, nk, ak):
                LOG.info("Analyzing [%d/%d] %s", number, len(files), path.name)
                if media.type == "video":
                    analysis = analyze_video(media, cfg, ff)
                    media.usable_start = analysis.usable_start
                    media.usable_end = analysis.usable_end
                    media.motion = analysis.motion
                else:
                    analysis = PhotoAnalysis(media.width, media.height)
                entry.update(analysis=asdict(analysis), analysis_key=ak,
                             analysis_version=ANALYSIS_VERSION, media=asdict(media))
                index[sid] = entry
                atomic_json(index_path, index)
            if media.type == "video" and media.usable_end - media.usable_start < 0.7:
                LOG.warning("Skipping %s: no sufficiently stable usable interval", path.name)
                continue
            library.append(media)
        except (MediaError, OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            LOG.warning("Cannot process %s: %s. Skipping file.", path.name, exc)
            failures.append(dict(source=str(path), error=str(exc)))
        finally:
            if progress:
                progress(number, len(files))
    atomic_json(cache_root / "library.json", {"media": [asdict(m) for m in library], "failures": failures})
    if not library:
        raise ValueError(f"No usable media in {directory}. Add videos/photos; see warnings for skipped files.")
    return library
