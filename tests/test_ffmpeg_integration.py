"""Opt-in real 1080x1920 rendering. RUN_FFMPEG_TESTS=1 enables these tests."""
from dataclasses import asdict
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from src.cache import normalization_key
from src.config import Config
from src.ffmpeg_tools import FFmpeg, assert_video_contract
from src.models import ReelItem, ReelPlan, Transition
from src.normalize import normalize
from src.probe import probe_source
from src.renderer.ffmpeg import render_plan


@unittest.skipUnless(os.environ.get("RUN_FFMPEG_TESTS") == "1", "Set RUN_FFMPEG_TESTS=1 for real FFmpeg tests")
class FFmpegIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ff = FFmpeg()
        cls.temp = tempfile.TemporaryDirectory(prefix="reel-integration-")
        cls.root = Path(cls.temp.name)
        cls.cfg = Config()
        cls.cfg.normalization["preset"] = "ultrafast"
        cls.cfg.output["preset"] = "ultrafast"
        cls.cfg.output["crf"] = 24
        cls.sources = []
        for number, pattern in enumerate(["testsrc2", "smptebars"]):
            path = cls.root / f"клип {number}.mov"
            cls.ff.encode(["-f", "lavfi", "-i", f"{pattern}=size=180x320:rate=60:duration=2.2",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2.2", "-c:v", "libx264",
                "-threads", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path])
            cls.sources.append(normalize(probe_source(path, cls.ff), cls.root / "normalized",
                                        cls.cfg, cls.ff, normalization_key(cls.cfg)))
        from PIL import Image, ImageDraw
        image = Image.new("RGB", (400, 300), "darkgreen")
        draw = ImageDraw.Draw(image)
        draw.rectangle((50, 30, 300, 200), fill="orange")
        exif = Image.Exif()
        exif[274] = 6
        photo = cls.root / "фото.jpg"
        image.save(photo, exif=exif)
        cls.sources.append(normalize(probe_source(photo, cls.ff), cls.root / "normalized",
                                    cls.cfg, cls.ff, normalization_key(cls.cfg)))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_normalization_contract_and_exif(self):
        for source in self.sources[:2]:
            assert_video_contract(self.ff, Path(source.path), 66, full=True)
        from PIL import Image
        with Image.open(self.sources[2].path) as image:
            self.assertEqual(image.size, (2160, 3840))
            self.assertNotIn(274, image.getexif())

    def test_auto_framing_preserves_photo_edges_through_pan(self):
        from copy import deepcopy
        import numpy as np
        from PIL import Image, ImageDraw
        cfg = deepcopy(self.cfg)
        cfg.normalization['framing'] = 'auto'
        cfg.photos['max_zoom'] = 1.08
        for motion, shape in [('pan_left', (640, 360)), ('pan_right', (640, 360)),
                              ('pan_up', (400, 400)), ('pan_down', (400, 400)),
                              ('zoom_pan_left', (640, 360)), ('zoom_pan_right', (640, 360))]:
            with self.subTest(motion=motion):
                image = Image.new('RGB', shape, 'green')
                ImageDraw.Draw(image).rectangle((8, 8, shape[0] - 9, shape[1] - 9), outline='yellow', width=8)
                source = self.root / f'edge-{motion}.png'
                image.save(source)
                normalized = normalize(probe_source(source, self.ff), self.root / 'normalized', cfg, self.ff, normalization_key(cfg))
                item = ReelItem(motion, 'photo', str(source), normalized.path, normalized.fingerprint, 0, 15, motion)
                output = self.root / f'edge-{motion}.mp4'
                render_plan(ReelPlan(1, 0.5, 30, [item], [], 'smooth', cfg.to_dict()), output, self.ff)
                result = subprocess.run([self.ff.ffmpeg, '-v', 'error', '-i', str(output), '-vf', 'scale=180:320,format=rgb24',
                                         '-f', 'rawvideo', '-'], check=True, capture_output=True, timeout=60)
                frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, 320, 180, 3)
                self.assertEqual(len(frames), 15)
                for frame in frames:
                    yy, xx = np.where((frame[:, :, 0] > 200) & (frame[:, :, 1] > 200) & (frame[:, :, 2] < 80))
                    self.assertGreater(len(xx), 100)
                    self.assertGreater(xx.min(), 0)
                    self.assertLess(xx.max(), 179)
                    self.assertGreater(yy.min(), 0)
                    self.assertLess(yy.max(), 319)

    def test_all_transitions_and_photo_motions(self):
        # Unique logical sources deliberately reuse normalized fixtures; planner uniqueness is unit tested.
        motions = ["static", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"]
        items = []
        for index, motion in enumerate(motions):
            source = self.sources[2] if index > 1 else self.sources[index]
            items.append(ReelItem(str(index), source.type, source.source, source.path,
                                  source.fingerprint, 0, 36, motion))
        transitions = [Transition("cut", 0), Transition("dissolve", 9), Transition("fade", 9),
                       Transition("smoothleft", 9), Transition("smoothright", 9), Transition("cut", 0)]
        plan = ReelPlan(1, 7.2, 30, items, transitions, "smooth", self.cfg.to_dict())
        output = self.root / "all effects.mp4"
        render_plan(plan, output, self.ff)
        assert_video_contract(self.ff, output, plan.frames, full=True)
        self.assertEqual(plan.frames, 216)

    def test_rotation_metadata(self):
        path = self.root / "rotated.mov"
        self.ff.encode(["-display_rotation", "90", "-i", self.sources[0].source, "-c", "copy", path])
        source = probe_source(path, self.ff)
        self.assertEqual(abs(source.probe["rotation"]), 90)
        normalized = normalize(source, self.root / "normalized", self.cfg, self.ff, normalization_key(self.cfg))
        assert_video_contract(self.ff, normalized.path, 66, full=True)

    def test_hdr_pq_hlg_and_hevc(self):
        for transfer in ("smpte2084", "arib-std-b67"):
            with self.subTest(transfer=transfer):
                path = self.root / f"hdr-{transfer}.mov"
                self.ff.encode(["-f", "lavfi", "-i", "smptebars=size=180x320:rate=30:duration=1",
                    "-vf", f"zscale=pin=bt709:tin=bt709:min=bt709:p=bt2020:t={transfer}:m=bt2020nc,format=yuv420p10le,"
                    f"setparams=color_primaries=bt2020:color_trc={transfer}:colorspace=bt2020nc",
                    "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "pools=2:frame-threads=1:log-level=error",
                    "-tag:v", "hvc1", "-color_primaries", "bt2020", "-colorspace", "bt2020nc",
                    "-color_trc", transfer, path])
                source = probe_source(path, self.ff)
                self.assertTrue(source.probe["hdr"])
                self.assertEqual(source.probe["codec"], "hevc")
                normalized = normalize(source, self.root / "normalized", self.cfg, self.ff, normalization_key(self.cfg))
                assert_video_contract(self.ff, normalized.path, 30, full=True)
                # The full normalization pipeline must preserve the tone mapper's colors.
                import numpy as np
                reference_filter = (f"zscale=pin=bt2020:min=bt2020nc:tin={transfer}:t=linear:npl=100,"
                                    "format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0:peak=10,"
                                    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,sidedata=delete,"
                                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited")
                reference = self.root / f"reference-{transfer}.mkv"
                self.ff.encode(["-i", path, "-vf", reference_filter, "-c:v", "ffv1", "-pix_fmt", "yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", reference])
                arrays = []
                for candidate in (reference, normalized.path):
                    result = subprocess.run([self.ff.ffmpeg, "-v", "error", "-ss", "0.5", "-i", str(candidate),
                        "-vf", "scale=180:320,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"], check=True, capture_output=True, timeout=60)
                    arrays.append(np.frombuffer(result.stdout, dtype=np.uint8).reshape(320, 180, 3).astype(float))
                np.testing.assert_allclose(arrays[0].mean(axis=(0, 1)), arrays[1].mean(axis=(0, 1)), atol=3)

    def test_photo_only_every_ken_burns_motion(self):
        source = self.sources[2]
        motions = ["static", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"]
        items = [ReelItem(str(i), "photo", source.source, source.path, source.fingerprint,
                          0, 30, motion) for i, motion in enumerate(motions)]
        plan = ReelPlan(3, 7, 30, items, [Transition() for _ in range(6)], "clean", self.cfg.to_dict())
        path = self.root / "photos-only.mp4"
        render_plan(plan, path, self.ff)
        assert_video_contract(self.ff, path, 210, full=True)

    def test_video_only_with_nonzero_start(self):
        items = [ReelItem(str(i), "video", source.source, source.path, source.fingerprint,
                          13, 40) for i, source in enumerate(self.sources[:2])]
        plan = ReelPlan(4, 80 / 30, 30, items, [Transition()], "clean", self.cfg.to_dict())
        path = self.root / "video-only.mp4"
        render_plan(plan, path, self.ff)
        assert_video_contract(self.ff, path, 80, full=True)
        result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "make_reel.py"),
            "--plan", str(path.with_suffix(".json")), "--output", str(self.root / "replay"),
            "--cache", str(self.root / "replay-cache")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        replayed = list((self.root / "replay").glob("*.mp4"))
        self.assertEqual(len(replayed), 1)
        assert_video_contract(self.ff, replayed[0], 80, full=True)
        self.assertEqual(path.read_bytes(), replayed[0].read_bytes())
        self.assertFalse((self.root / "replay-cache/history.json").exists())

    def test_heic_photo(self):
        from PIL import Image
        from pillow_heif import register_heif_opener
        register_heif_opener()
        path = self.root / "test.heic"
        Image.new("RGB", (180, 320), (80, 160, 220)).save(path, format="HEIF", quality=95)
        source = probe_source(path, self.ff)
        normalized = normalize(source, self.root / "normalized", self.cfg, self.ff, normalization_key(self.cfg))
        with Image.open(normalized.path) as image:
            self.assertEqual(image.size, (2160, 3840))
            pixel = image.getpixel((1000, 1000))
            self.assertTrue(all(abs(a - b) < 8 for a, b in zip(pixel, (80, 160, 220))))

    def test_4k_variable_frame_rate(self):
        path = self.root / "4k-vfr.mov"
        self.ff.encode(["-f", "lavfi", "-i", "testsrc2=size=2160x3840:rate=60:duration=0.7",
            "-vf", "select='not(mod(n,3))+not(mod(n,5))'", "-fps_mode", "vfr",
            "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", path])
        source = probe_source(path, self.ff)
        self.assertEqual(source.probe["width"], 2160)
        self.assertNotEqual(source.probe["avg_frame_rate"], source.probe["r_frame_rate"])
        normalized = normalize(source, self.root / "normalized", self.cfg, self.ff, normalization_key(self.cfg))
        assert_video_contract(self.ff, normalized.path, full=True)


if __name__ == "__main__":
    unittest.main()
