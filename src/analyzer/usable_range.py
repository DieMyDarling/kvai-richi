import math
import cv2
import numpy as np

from ..ffmpeg_tools import MediaError, run
from ..models import VideoAnalysis
from .exposure import brightness, scene_difference
from .motion import classify, estimate_motion, motion_metrics
from .sharpness import sharpness


def read_proxy(ff, path, start, duration, cfg, preparation_filter=None):
    w, h, fps = cfg["proxy_width"], cfg["proxy_height"], cfg["fps"]
    vf = f"scale={w}:{h},fps={fps},format=gray"
    if preparation_filter:
        vf = preparation_filter + ',' + vf
    raw = run([ff.ffmpeg, "-v", "error", "-nostdin", "-threads", "1", "-ss", str(start),
        "-protocol_whitelist", "file,pipe", "-i", path, "-t", str(duration), "-map", "0:V:0", "-an", "-vf", vf,
        "-threads", "1", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        timeout=180, binary=True)
    count = len(raw) // (w * h)
    if count < 3 or len(raw) % (w * h):
        raise MediaError("Not enough decodable frames for motion analysis")
    return np.frombuffer(raw, np.uint8).reshape(count, h, w)


def measure(frames):
    samples = []
    for index, frame in enumerate(frames):
        previous = frames[max(0, index - 1)]
        motion = estimate_motion(previous, frame)
        motion.update(sharpness=sharpness(frame), brightness=brightness(frame),
            scene=scene_difference(previous, frame),
            pixel_delta=float(np.mean(cv2.absdiff(previous, frame)) / 255))
        samples.append(motion)
    return samples


def stable_mask(samples, cfg):
    """Windowed variation, not absolute velocity, decides camera stability."""
    half = max(1, round(cfg["window_seconds"] * cfg["fps"] / 2))
    sharp_reference = float(np.percentile([s["sharpness"] for s in samples], 75))
    threshold = max(cfg["sharpness_floor"], sharp_reference * cfg["sharpness_relative"])
    good, scores = [], []
    for index, sample in enumerate(samples):
        window = samples[max(0, index - half):min(len(samples), index + half + 1)]
        metrics = motion_metrics(window)
        exposure_range = max(s["brightness"] for s in window) - min(s["brightness"] for s in window)
        ratios = [metrics["velocity_variance"] / cfg["velocity_jitter"],
                  metrics["acceleration"] / cfg["acceleration_limit"],
                  metrics["jerk"] / cfg["jerk_limit"],
                  metrics["rotation_jitter"] / cfg["rotation_jitter"],
                  metrics["scale_jitter"] / cfg["scale_jitter"],
                  exposure_range / cfg["exposure_delta"]]
        if metrics["speed"] > cfg["static_speed"] * 2:
            ratios.append(metrics["direction_variance"] / 0.4)
        # Unknown tracking is tolerated only for visually quiet frames.
        tracking_ok = metrics["confidence"] >= 0.45 or max(s["pixel_delta"] for s in window) < 0.018
        sharp_ok = sample["sharpness"] >= threshold
        # Uniform views have no corners; avoid declaring an unchanging wall "blurred".
        if sharp_reference < cfg["sharpness_floor"] and sample["pixel_delta"] < 0.005:
            sharp_ok = True
        scene_ok = sample["scene"] < cfg["scene_delta"]
        ok = max(ratios) <= 1 and sharp_ok and tracking_ok and scene_ok
        good.append(bool(ok))
        scores.append(float(max(0, 1 - max(ratios) / 2)) if sharp_ok and tracking_ok and scene_ok else 0)
    return good, scores


def first_good_run(mask, count):
    run_length = 0
    for index, ok in enumerate(mask):
        run_length = run_length + 1 if ok else 0
        if run_length >= count:
            return index - count + 1
    return None


def motion_start(samples, good, cfg):
    fps = cfg["fps"]
    still = round(cfg["static_seconds"] * fps)
    moving = round(cfg["motion_seconds"] * fps)
    speeds = [math.hypot(s["dx"], s["dy"]) for s in samples]
    for i in range(still, min(len(samples) - moving + 1, round(cfg["max_motion_intro"] * fps))):
        if (all(good[max(0, i - still):i])
            and np.median(speeds[i - still:i]) < cfg["static_speed"]
            and all(good[i:i + moving])
            and np.median(speeds[i:i + moving]) > cfg["static_speed"] * 1.5):
            return max(0, i / fps - cfg["pre_roll"])
    return None


def analyze_video(media, config, ff):
    cfg = config.analysis
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    duration = media.duration
    span = min(cfg["edge_seconds"], duration)
    preparation = None
    if media.source_probe:
        from ..normalize import video_filter
        preparation = video_filter(media.source_probe, config, ff.filters)
    frames = read_proxy(ff, media.path, 0, span, cfg, preparation)
    samples = measure(frames)
    good, scores = stable_mask(samples, cfg)
    required = max(2, math.ceil(cfg["good_seconds"] * cfg["fps"]))
    index = first_good_run(good, required)
    diagnostics = dict(start_scores=[round(s, 3) for s in scores],
        start_good=good, sample_fps=cfg["fps"], analyzed_seconds=span,
        scope="First/last edge windows; middle of long clips is not quality-scored")
    if index is None:
        diagnostics["reason"] = "No sustained stable start in inspected edge window"
        return VideoAnalysis(0, 0, dict(type="unstable", intensity=0), diagnostics)
    start = max(0, index / cfg["fps"] - cfg["pre_roll"])
    if cfg["prefer_motion_start"] and start < cfg["static_seconds"]:
        movement = motion_start(samples, good, cfg)
        if movement is not None:
            start = max(start, movement)
            diagnostics["motion_start_applied"] = True
    end = duration
    if cfg["analyze_end"]:
        offset = max(0, duration - span)
        tail_samples = samples if offset == 0 else measure(read_proxy(ff, media.path, offset, span, cfg, preparation))
        tail_good, tail_scores = stable_mask(tail_samples, cfg)
        backwards = first_good_run(list(reversed(tail_good)), required)
        diagnostics["end_scores"] = [round(s, 3) for s in tail_scores]
        if backwards is None:
            diagnostics["reason"] = "No sustained stable end in inspected edge window"
            return VideoAnalysis(0, 0, dict(type="unstable", intensity=0), diagnostics)
        end = min(duration, offset + (len(tail_samples) - backwards) / cfg["fps"])
    return VideoAnalysis(round(start, 4), round(max(start, end), 4),
                         classify(samples, good, cfg), diagnostics)
