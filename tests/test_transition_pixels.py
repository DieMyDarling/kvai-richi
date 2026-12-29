"""Check transition semantics and pixels, not only output codec and duration."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from src.config import Config
from src.ffmpeg_tools import FFmpeg, assert_video_contract
from src.models import ReelItem, ReelPlan, Transition
from src.renderer.ffmpeg import render_plan
from src.renderer.transitions import join_graph


class TransitionGraphTests(unittest.TestCase):
    def test_dissolve_is_a_continuous_crossfade(self):
        items = [ReelItem(str(i), 'video', 'source', 'normalized', 'fingerprint', 0, 60)
                 for i in range(2)]
        plan = ReelPlan(1, 3.6, 30, items, [Transition('dissolve', 12)], 'smooth', Config().to_dict())
        graph = ';'.join(join_graph(plan))
        self.assertIn('xfade=transition=fade:duration=0.400000000:offset=1.600000000', graph)
        self.assertNotIn('transition=dissolve:', graph)
        self.assertEqual(plan.transitions[0].type, 'dissolve')
        self.assertEqual(plan.frames, 108)

    def test_other_transition_mappings_are_unchanged(self):
        for kind in ('fade', 'smoothleft', 'smoothright', 'cut'):
            with self.subTest(kind=kind):
                frames = 0 if kind == 'cut' else 12
                items = [ReelItem(str(i), 'video', 'source', 'normalized', 'fingerprint', 0, 60)
                         for i in range(2)]
                plan = ReelPlan(1, 4, 30, items, [Transition(kind, frames)], 'smooth', Config().to_dict())
                graph = ';'.join(join_graph(plan))
                self.assertIn('concat=n=2' if kind == 'cut' else f'xfade=transition={kind}:', graph)


@unittest.skipUnless(os.environ.get('RUN_FFMPEG_TESTS') == '1', 'Set RUN_FFMPEG_TESTS=1')
class TransitionPixelTests(unittest.TestCase):
    def test_dissolve_midpoint_has_no_spatial_speckles(self):
        import numpy as np
        ff = FFmpeg()
        cfg = Config()
        cfg.output.update(preset='ultrafast', threads=2, crf=18)
        with tempfile.TemporaryDirectory(prefix='reels-transition-pixels-') as directory:
            root = Path(directory)
            items = []
            for i, color in enumerate(('0x303030', '0xd0d0d0')):
                source = root / f'color-{i}.mp4'
                ff.encode(['-f', 'lavfi', '-i', f'color=c={color}:s=1080x1920:r=30:d=2',
                           '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '2',
                           '-pix_fmt', 'yuv420p', source])
                items.append(ReelItem(str(i), 'video', str(source), str(source), str(i), 0, 60))
            plan = ReelPlan(1, 3.6, 30, items, [Transition('dissolve', 12)], 'smooth', cfg.to_dict())
            output = render_plan(plan, root / 'dissolve.mp4', ff)
            assert_video_contract(ff, output, 108, full=True)
            decoded = subprocess.run([ff.ffmpeg, '-v', 'error', '-i', str(output),
                                      '-vf', "select='between(n,49,59)',crop=128:128:400:800,format=rgb24",
                                      '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                                     check=True, capture_output=True, timeout=60)
            frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(-1, 128, 128, 3)
            self.assertEqual(len(frames), 11)
            deviations = frames.astype(float).std(axis=(1, 2))
            self.assertLess(float(deviations.max()), 2.0, 'Dissolve creates spatial pixel noise')
            means = frames.mean(axis=(1, 2, 3))
            self.assertTrue(np.all(np.diff(means) > 0), means)
            self.assertGreater(float(means[5]), 85)
            self.assertLess(float(means[5]), 175)


if __name__ == '__main__':
    unittest.main()
