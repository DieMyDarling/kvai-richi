import argparse
from datetime import datetime
import importlib.util
import json
import logging
from pathlib import Path
import secrets
import sys

from .cache import atomic_json, cache_lock, load_json, record_usage
from .config import load_config, validate
from .ffmpeg_tools import FFmpeg, MediaError
from .models import ReelPlan

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


def parser():
    p = argparse.ArgumentParser(description="Generate silent vertical Reels from local photos and videos.")
    p.add_argument("--input", type=Path, default=ROOT / "media", help="Source folder (default: project/media)")
    p.add_argument("--output", type=Path, default=ROOT / "output", help="Output folder")
    p.add_argument("--cache", type=Path, default=ROOT / "cache", help="Cache folder")
    p.add_argument("--config", type=Path, default=ROOT / "config" / "default.toml")
    p.add_argument("--duration", type=float, help="Requested seconds (default: 20)")
    p.add_argument("--count", type=int, default=1, help="Number of different plans to render")
    p.add_argument("--seed", type=int, help="Reproducible selection seed; saved in EDL")
    p.add_argument("--style", choices=["clean", "smooth", "dynamic"], default="smooth")
    p.add_argument("--force-analysis", action="store_true")
    p.add_argument("--force-normalize", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Normalize/analyze and save EDL; skip final encode/history")
    p.add_argument("--recursive", action="store_true", help="Include source subfolders")
    p.add_argument("--plan", type=Path, help="Replay a saved EDL using its stored config and normalized media")
    p.add_argument("--verbose", action="store_true")
    return p


def check_python_dependencies():
    missing = [m for m in ("cv2", "numpy", "PIL") if importlib.util.find_spec(m) is None]
    if missing:
        raise ValueError("Missing Python packages: " + ", ".join(missing)
                         + ". Activate the project venv and run: python -m pip install -r requirements.txt")


def reserve_name(directory):
    directory.mkdir(parents=True, exist_ok=True)
    date = datetime.now().strftime("%Y%m%d")
    for index in range(1, 1000000):
        path = directory / f"reel_{date}_{index:03d}.mp4"
        if not path.exists() and not path.with_suffix(".json").exists():
            # Exclusive sidecar creation also prevents overwrites with separate caches.
            try:
                with path.with_suffix(".json").open("x", encoding="utf-8") as stream:
                    json.dump({"status": "reserved"}, stream)
                return path
            except FileExistsError:
                continue
    raise ValueError("Cannot reserve output name")


def show_plan(plan):
    LOG.info("REEL PLAN | seed=%s | style=%s", plan.seed, plan.style)
    for number, item in enumerate(plan.items, 1):
        details = (f"{item.start_frame / plan.fps:.2f} -> {(item.start_frame + item.frames) / plan.fps:.2f}"
                   if item.type == "video" else item.motion)
        LOG.info("%d. %s | %s | %.2fs", number, Path(item.source).name, details, item.frames / plan.fps)
        if number <= len(plan.transitions):
            transition = plan.transitions[number - 1]
            LOG.info("   -> %s %.2fs", transition.type, transition.frames / plan.fps)
    LOG.info("Estimated duration: %.2fs (%d frames)", plan.frames / plan.fps, plan.frames)


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s", force=True)
    try:
        if sys.version_info < (3, 11):
            raise ValueError("Python 3.11+ required")
        if args.count < 1:
            raise ValueError("--count must be positive")
        cfg = load_config(args.config)
        if args.duration is not None:
            cfg.reel["duration"] = args.duration
        validate(cfg)
        check_python_dependencies()
        ff = FFmpeg()
        for name in ("input", "output", "cache"):
            setattr(args, name, getattr(args, name).resolve())
        if args.input == args.output or args.input == args.cache:
            raise ValueError("Input, output and cache must be separate folders")
        if args.recursive and (args.output.is_relative_to(args.input) or args.cache.is_relative_to(args.input)):
            raise ValueError("Recursive input must not contain output or cache")
        from .library import build_library
        from .planner import create_plan, validate_plan
        from .renderer.ffmpeg import render_plan
        with cache_lock(args.cache):
            if args.plan:
                if args.count != 1:
                    raise ValueError("--plan replays one Reel; omit --count")
                plan = validate_plan(ReelPlan.from_dict(json.loads(args.plan.read_text(encoding="utf-8"))))
                show_plan(plan)
                if not args.dry_run:
                    render_plan(plan, reserve_name(args.output), ff)
                return 0
            library = build_library(args.input, args.cache, cfg, ff,
                args.force_normalize, args.force_analysis, args.recursive)
            history_path = args.cache / "history.json"
            history = load_json(history_path)
            if not isinstance(history, dict):
                history = {}
            base_seed = args.seed if args.seed is not None else secrets.randbits(63)
            LOG.info("Base seed: %s", base_seed)
            seen = set()
            from .cache import signature
            for number in range(args.count):
                LOG.info("Generating Reel %d/%d", number + 1, args.count)
                for attempt in range(100):
                    seed = base_seed + number + attempt * args.count
                    plan = create_plan(library, cfg, history, seed, args.style)
                    identity = signature([[i.id, i.start_frame, i.frames, i.motion] for i in plan.items]
                                         + [[t.type, t.frames] for t in plan.transitions])
                    if identity not in seen:
                        seen.add(identity)
                        break
                else:
                    raise ValueError("Not enough possible different plans. Add more media or reduce --count.")
                plan.base_seed = base_seed
                path = reserve_name(args.output)
                show_plan(plan)
                if args.dry_run:
                    data = plan.to_dict()
                    data["status"] = "dry_run"
                    atomic_json(path.with_suffix(".json"), data)
                    LOG.info("Saved plan: %s", path.with_suffix(".json"))
                    # Simulate batch history locally without modifying the disk history.
                    record_usage(history, plan.items)
                else:
                    render_plan(plan, path, ff)
                    record_usage(history, plan.items)
                    atomic_json(history_path, history)
        return 0
    except (ValueError, OSError, MediaError, ImportError, KeyError, TypeError) as exc:
        LOG.error("%s", exc, exc_info=args.verbose)
        return 1
    except KeyboardInterrupt:
        LOG.warning("Interrupted; completed normalized files remain cached")
        return 130
