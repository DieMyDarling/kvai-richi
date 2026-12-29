from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import tomllib


@dataclass
class Config:
    output: dict = field(default_factory=lambda: dict(width=1080, height=1920, fps=30,
        codec="libx264", crf=20, preset="medium", threads=4))
    normalization: dict = field(default_factory=lambda: dict(crf=18, preset="fast",
        crop_tolerance=0.06, tonemap="natural", nominal_peak=100.0, hdr_peak_nits=1000.0, photo_supersample=2,
        framing="legacy", anchor_x=0.5, anchor_y=0.5))
    reel: dict = field(default_factory=lambda: dict(duration=20.0, min_duration=5.0,
        min_clip_duration=1.5, max_clip_duration=3.5, boundary_margin=0.08, source_order='auto', max_video_segments=1))
    photos: dict = field(default_factory=lambda: dict(min_duration=1.8, max_duration=2.8,
        max_zoom=1.07, shortage_max_duration=5.0))
    media_mix: dict = field(default_factory=lambda: dict(video_weight=0.75, photo_weight=0.25))
    transitions: dict = field(default_factory=lambda: dict(cut_weight=0.65,
        dissolve_weight=0.20, fade_weight=0.075, smooth_weight=0.075,
        min_duration=0.2, max_duration=0.45))
    analysis: dict = field(default_factory=lambda: dict(edge_seconds=5.0, proxy_width=360,
        proxy_height=640, fps=12, window_seconds=0.5, good_seconds=0.65, pre_roll=0.2,
        analyze_end=True, prefer_motion_start=False, static_seconds=0.9,
        motion_seconds=1.0, max_motion_intro=2.5, sharpness_floor=8.0,
        sharpness_relative=0.20, exposure_delta=0.06, scene_delta=0.35,
        velocity_jitter=0.006, acceleration_limit=0.012, jerk_limit=0.018,
        rotation_jitter=0.009, scale_jitter=0.008, static_speed=0.0015))
    history: dict = field(default_factory=lambda: dict(half_life_days=7.0, usage_penalty=0.3))

    def to_dict(self):
        return asdict(self)


def validate(cfg: Config):
    for section, options in cfg.to_dict().items():
        for key, value in options.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{section}.{key} must be finite and non-negative")
    o, a, r, p = cfg.output, cfg.analysis, cfg.reel, cfg.photos
    if r['source_order'] not in {'auto', 'ordered'}:
        raise ValueError('Invalid source ordering')
    if type(r['max_video_segments']) is not int or r['max_video_segments'] not in {1, 2}:
        raise ValueError('max_video_segments must be 1 or 2')
    if (o["width"], o["height"], o["fps"], o["codec"]) != (1080, 1920, 30, "libx264"):
        raise ValueError("MVP output contract: 1080x1920, 30 FPS, libx264")
    for section, key in [(o, "threads"), (a, "fps"), (a, "proxy_width"),
                         (a, "proxy_height"), (cfg.normalization, "photo_supersample")]:
        if type(section[key]) is not int or section[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 1 <= cfg.normalization["photo_supersample"] <= 3:
        raise ValueError("photo_supersample must be 1..3")
    if cfg.normalization['framing'] not in {'legacy', 'auto'} or any(not 0 <= cfg.normalization[k] <= 1 for k in ('anchor_x', 'anchor_y')):
        raise ValueError('Invalid framing policy')
    if not 1 <= a["fps"] <= 30 or a["edge_seconds"] < a["good_seconds"]:
        raise ValueError("Invalid analysis sample rate or edge window")
    for lo, hi in [(r["min_clip_duration"], r["max_clip_duration"]),
                   (p["min_duration"], p["max_duration"]),
                   (cfg.transitions["min_duration"], cfg.transitions["max_duration"])]:
        if not 0 < lo <= hi:
            raise ValueError("Duration ranges must be positive and ordered")
    if not 1 <= p["max_zoom"] <= 1.08:
        raise ValueError("photos.max_zoom must be between 1 and 1.08")
    if r["duration"] < r["min_duration"] or r["min_duration"] <= 0:
        raise ValueError("reel.duration must be >= reel.min_duration > 0")
    for key in ("window_seconds", "good_seconds", "exposure_delta", "velocity_jitter",
                "acceleration_limit", "jerk_limit", "rotation_jitter", "scale_jitter"):
        if a[key] <= 0:
            raise ValueError(f"analysis.{key} must be positive")
    if cfg.history["half_life_days"] <= 0:
        raise ValueError("history.half_life_days must be positive")
    if sum(cfg.media_mix.values()) <= 0:
        raise ValueError("At least one media weight must be positive")
    if sum(v for k, v in cfg.transitions.items() if k.endswith("_weight")) <= 0:
        raise ValueError("At least one transition weight must be positive")
    for section in (o, cfg.normalization):
        if not 0 <= section["crf"] <= 51 or section["preset"] not in {
            "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"}:
            raise ValueError("Invalid x264 CRF or preset")
    if cfg.normalization["tonemap"] not in {"natural", "hable", "mobius", "reinhard"}:
        raise ValueError("Unsupported tone mapper")
    if not 0 < cfg.normalization["nominal_peak"] <= cfg.normalization["hdr_peak_nits"]:
        raise ValueError("HDR peak must be >= positive SDR reference white")
    return cfg


def from_dict(data: dict):
    cfg = Config()
    for section, options in data.items():
        if section not in cfg.__dataclass_fields__ or not isinstance(options, dict):
            raise ValueError(f"Unknown config section: {section}")
        target = getattr(cfg, section)
        for key, value in options.items():
            if key not in target:
                raise ValueError(f"Unknown config key: {section}.{key}")
            expected = type(target[key])
            if (expected is float and (type(value) not in (int, float))) or (
                expected is not float and type(value) is not expected):
                raise ValueError(f"Invalid type for {section}.{key}")
            target[key] = deepcopy(value)
    return validate(cfg)


def load_config(path: Path | None = None):
    if path is None:
        return validate(Config())
    with path.open("rb") as stream:
        return from_dict(tomllib.load(stream))
