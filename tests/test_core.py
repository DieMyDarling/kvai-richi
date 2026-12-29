from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from src.cache import (analysis_key, atomic_json, cache_valid, fingerprint, load_json,
                       normalization_key, record_usage, source_identity)
from src.config import Config, from_dict, load_config
from src.models import NormalizedMedia, ReelItem, ReelPlan, Transition
from src.planner import create_plan, validate_plan
from src.selector import history_weight, weighted_order
from src.probe import scan
from src.normalize import video_filter
from src.ffmpeg_tools import MediaError


def media(number, kind="video", duration=12):
    return NormalizedMedia(str(number), f"media/{number}.mp4", f"fp{number}", kind,
        f"cache/{number}.mp4", duration, usable_start=0.5, usable_end=duration - 0.5)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.now = datetime(2026, 9, 7, tzinfo=timezone.utc)

    def test_config_roundtrip_and_toml(self):
        self.assertEqual(from_dict(self.cfg.to_dict()), self.cfg)
        loaded = load_config(Path(__file__).resolve().parents[1] / "config/default.toml")
        self.assertEqual(loaded, self.cfg)

    def test_bad_config(self):
        cases = [{"output": {"fps": 60}}, {"reel": {"duration": -1}},
                 {"reel": {"duration": float("nan")}}, {"photos": {"max_zoom": 1.8}},
                 {"mistake": {}}, {"output": {"typo": 1}},
                 {"analysis": {"analyze_end": 1}}, {"history": {"half_life_days": 0}},
                 {"reel": {"min_clip_duration": 8.0}}]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                from_dict(case)

    def test_frame_budget_overlap_and_source_bounds(self):
        library = [media(i) for i in range(12)] + [media(f"p{i}", "photo") for i in range(4)]
        for style in ("clean", "smooth", "dynamic"):
            for duration in (15, 20, 30):
                self.cfg.reel["duration"] = duration
                for seed in range(30):
                    plan = create_plan(library, self.cfg, {}, seed, style, self.now)
                    self.assertEqual(plan.frames, duration * 30)
                    self.assertEqual(len({i.id for i in plan.items}), len(plan.items))
                    for item in plan.items:
                        if item.type == "video":
                            self.assertGreaterEqual(item.start_frame / 30, 0.5)
                            self.assertLessEqual((item.start_frame + item.frames) / 30, 11.5)

    def test_roundtrip_edl(self):
        plan = create_plan([media(i) for i in range(10)], self.cfg, {}, 42, now=self.now)
        self.assertEqual(ReelPlan.from_dict(plan.to_dict()), plan)
        self.assertEqual(plan.to_dict()["duration"], 20)

    def test_deterministic_seed_with_snapshot(self):
        library = [media(i) for i in range(10)]
        history = {"1": {"times_used": 2, "last_used": self.now.isoformat()}}
        a = create_plan(library, self.cfg, history, 99, now=self.now)
        b = create_plan(library, self.cfg, history, 99, now=self.now)
        c = create_plan(library, self.cfg, history, 100, now=self.now)
        self.assertEqual(a, b)
        self.assertNotEqual(a.items, c.items)

    def test_three_videos_adapt_to_twenty_seconds(self):
        plan = create_plan([media(i) for i in range(3)], self.cfg, {}, 1, now=self.now)
        self.assertEqual(len(plan.items), 3)
        self.assertEqual(plan.frames, 600)

    def test_shortage_shortens_without_repeats(self):
        plan = create_plan([media(i, duration=4) for i in range(3)], self.cfg, {}, 1, now=self.now)
        self.assertGreaterEqual(plan.frames, 150)
        self.assertLess(plan.frames, 600)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            create_plan([media(1, duration=2)], self.cfg, {}, 1)

    def test_photos_only_and_video_only(self):
        for kind in ("photo", "video"):
            plan = create_plan([media(i, kind) for i in range(10)], self.cfg, {}, 8, now=self.now)
            self.assertEqual(plan.frames, 600)
            self.assertTrue(all(i.type == kind for i in plan.items))

    def test_history_decay_and_update(self):
        fresh = dict(times_used=4, last_used=self.now.isoformat())
        old = dict(times_used=4, last_used=(self.now - timedelta(days=90)).isoformat())
        self.assertLess(history_weight(fresh, self.cfg.history, self.now), history_weight(old, self.cfg.history, self.now))
        self.assertLess(history_weight(old, self.cfg.history, self.now), 1)
        history = {}
        plan = create_plan([media(i) for i in range(10)], self.cfg, history, 2)
        record_usage(history, plan.items, self.now)
        record_usage(history, plan.items, self.now)
        self.assertTrue(all(e["times_used"] == 2 for e in history.values()))

    def test_weighted_mix_independent_of_pool_size(self):
        library = [media(i) for i in range(100)] + [media("photo", "photo")]
        first_photo = sum(weighted_order(library, {}, self.cfg, random.Random(seed), self.now)[0].type == "photo"
                          for seed in range(400))
        self.assertTrue(70 <= first_photo <= 130, first_photo)

    def test_cache_invalidation_and_unique_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "clip.mov"
            target = root / "clip.mp4"
            source.write_bytes(b"raw")
            target.write_bytes(b"normalized")
            fp = fingerprint(source)
            nk, ak = normalization_key(self.cfg), analysis_key(self.cfg)
            entry = dict(fingerprint=fp, normalization_key=nk, analysis_key=ak, media={"path": str(target)})
            self.assertTrue(cache_valid(entry, fp, nk, ak))
            source.write_bytes(b"changed source")
            self.assertFalse(cache_valid(entry, fingerprint(source), nk))
            self.assertNotEqual(source_identity(source), source_identity(target))
            self.cfg.analysis["pre_roll"] = 0.15
            self.assertTrue(cache_valid(entry, fp, normalization_key(self.cfg)))
            self.assertFalse(cache_valid(entry, fp, nk, analysis_key(self.cfg)))
            self.cfg.normalization["crf"] = 21
            self.assertFalse(cache_valid(entry, fp, normalization_key(self.cfg)))
            target.unlink()
            self.assertFalse(cache_valid(entry, fp, nk))
            with patch("src.cache.ANALYSIS_VERSION", 99):
                self.assertNotEqual(ak, analysis_key(self.cfg))

    def test_cache_json_and_scanner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            atomic_json(root / "nested/index.json", {"кириллица": 1})
            self.assertEqual(load_json(root / "nested/index.json"), {"кириллица": 1})
            (root / "a.MOV").touch()
            (root / "nested/b.heic").touch()
            self.assertEqual(len(scan(root)), 1)
            self.assertEqual(len(scan(root, recursive=True)), 2)

    def test_overlap_validation(self):
        items = [ReelItem(str(i), "video", "", "", "", 0, 30) for i in range(3)]
        plan = ReelPlan(1, 2, 30, items, [Transition("fade", 16), Transition("fade", 16)], "smooth", self.cfg.to_dict())
        with self.assertRaisesRegex(ValueError, "entire clip"):
            validate_plan(plan)

    def test_normalization_rotation_hdr_and_fit_policy(self):
        probe = dict(width=1920, height=1080, rotation=90)
        self.assertIn("crop=1080:1920", video_filter(probe, self.cfg, ""))
        probe["rotation"] = 0
        self.assertIn("pad=1080:1920", video_filter(probe, self.cfg, ""))
        probe.update(hdr=True, color_transfer="smpte2084", color_primaries="bt2020", color_space="bt2020nc")
        result = video_filter(probe, self.cfg, "zscale tonemap")
        self.assertIn("tonemap=tonemap=hable:desat=0:peak=10", result)
        self.assertNotIn("desat=2", result)
        self.assertIn("sidedata=delete", result)

    def test_hdr_never_silently_falls_back_to_legacy(self):
        probe = dict(width=1080, height=1920, hdr=True, color_transfer="arib-std-b67")
        with self.assertRaisesRegex(MediaError, "zscale and tonemap"):
            video_filter(probe, self.cfg, "")

    def test_hdr_peak_is_explicit_and_part_of_cache_key(self):
        key = normalization_key(self.cfg)
        self.cfg.normalization["hdr_peak_nits"] = 2000.0
        probe = dict(width=1080, height=1920, hdr=True, color_transfer="smpte2084")
        self.assertIn("peak=20", video_filter(probe, self.cfg, "zscale tonemap"))
        self.assertNotEqual(key, normalization_key(self.cfg))

    def test_legacy_edl_tonemapping_remains_explicit(self):
        probe = dict(width=1080, height=1920, hdr=True, color_transfer="smpte2084")
        self.cfg.normalization["tonemap"] = "hable"
        self.assertIn("tonemap=tonemap=hable:desat=2", video_filter(probe, self.cfg, "zscale tonemap"))

    def test_sdr_does_not_require_vulkan(self):
        probe = dict(width=1080, height=1920, hdr=False, color_primaries="bt709")
        self.assertNotIn("libplacebo", video_filter(probe, self.cfg, ""))


if __name__ == "__main__":
    unittest.main()
