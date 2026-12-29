"""Source-backed planning and bounded normalization; no external services."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
import json
import os
import shutil

from src.cache import fingerprint, normalization_key, source_identity
from src.config import Config
from src.ffmpeg_tools import FFmpeg, MediaError, assert_video_contract, run
from src.library import build_library
from src.models import NormalizedMedia, ReelItem, ReelPlan, SourceMedia, VideoAnalysis
from src.normalize import normalize
from src.planner import create_plan
from src.probe import probe_source
from src.renderer.ffmpeg import render_plan


class DeferredTests(TestCase):
    def test_analysis_before_encoding_cache_and_rejection(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'input'
            inputs.mkdir()
            for name in ('good.mp4', 'bad.mp4'):
                (inputs / name).write_bytes(b'fixture')
            def probe(path, ff):
                return SourceMedia(source_identity(path), str(path), fingerprint(path),
                                   'video', {'duration': 20})
            def analyze(media, cfg, ff):
                self.assertEqual(media.path, media.source)
                self.assertTrue(media.source_probe)
                return VideoAnalysis(0, 0 if 'bad.mp4' in media.path else 20, {})
            with patch('src.library.probe_source', side_effect=probe), \
                 patch('src.library.normalize') as encode, \
                 patch('src.analyzer.usable_range.analyze_video', side_effect=analyze) as analysis:
                progress = Mock()
                library = build_library(inputs, root / 'cache', Config(), Mock(),
                                        defer_video=True, progress=progress)
                self.assertEqual(len(library), 1)
                self.assertEqual(analysis.call_count, 2)
                encode.assert_not_called()
                self.assertEqual(progress.call_args.args, (2, 2))
                build_library(inputs, root / 'cache', Config(), Mock(), defer_video=True)
                self.assertEqual(analysis.call_count, 2)
                (inputs / 'good.mp4').write_bytes(b'changed fixture')
                build_library(inputs, root / 'cache', Config(), Mock(), defer_video=True)
                self.assertEqual(analysis.call_count, 3)
                self.assertFalse((root / 'cache/normalized').exists())

    def test_plan_keeps_source_coordinates_and_legacy_edl_loads(self):
        cfg = Config()
        cfg.reel.update(duration=10, min_duration=10)
        media = NormalizedMedia('one', 'original.mp4', 'hash', 'video', 'original.mp4',
                                30, usable_start=2, usable_end=29, source_probe={'duration': 30})
        plan = create_plan([media], cfg, {}, 44)
        self.assertGreaterEqual(plan.items[0].start_frame, 60)
        self.assertEqual(plan.items[0].source_probe, media.source_probe)
        self.assertEqual(ReelPlan.from_dict(plan.to_dict()), plan)
        legacy = plan.to_dict()
        del legacy['items'][0]['source_probe']
        del legacy['items'][0]['normalized_offset_frame']
        restored = ReelPlan.from_dict(legacy)
        self.assertEqual(restored.items[0].source_probe, {})
        self.assertEqual(restored.items[0].normalized_offset_frame, 0)

    def test_source_change_fails_before_encoding(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'original.mp4'
            source.write_bytes(b'changed')
            item = ReelItem('one', 'video', str(source), str(source), 'old-fingerprint',
                            30, 60, source_probe={'duration': 20})
            ff = Mock()
            with self.assertRaisesRegex(MediaError, 'missing or changed'):
                render_plan(ReelPlan(1, 2, 30, [item], [], 'smooth', Config().to_dict()), root / 'out.mp4', ff)
            ff.encode.assert_not_called()


@skipUnless(os.environ.get('RUN_FFMPEG_TESTS') == '1', 'Opt-in real FFmpeg tests')
class DeferredFFmpegTests(TestCase):
    def test_segments_match_full_normalization_and_replay(self):
        import numpy as np
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            ff, cfg = FFmpeg(), Config()
            cfg.normalization.update(preset='ultrafast', framing='auto')
            cfg.output.update(preset='ultrafast', threads=2)
            base = root / 'base.mp4'
            ff.encode(['-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=60:duration=3',
                       '-c:v', 'libx264', '-g', '180', '-threads', '2', '-preset', 'ultrafast', base])
            variants = [base]
            rotated = root / 'rotated.mov'
            ff.encode(['-display_rotation', '90', '-i', base, '-c', 'copy', rotated])
            variants.append(rotated)
            vfr = root / 'vfr.mp4'
            ff.encode(['-i', base, '-vf', "select='not(mod(n,3))+not(mod(n,5))'", '-fps_mode', 'vfr',
                       '-c:v', 'libx264', '-threads', '2', '-preset', 'ultrafast', vfr])
            variants.append(vfr)
            for transfer in ('smpte2084', 'arib-std-b67'):
                hdr = root / (transfer + '.mov')
                ff.encode(['-f', 'lavfi', '-i', 'smptebars=size=180x320:rate=30:duration=3',
                    '-vf', f'zscale=pin=bt709:tin=bt709:min=bt709:p=bt2020:t={transfer}:m=bt2020nc,format=yuv420p10le',
                    '-c:v', 'libx265', '-preset', 'ultrafast', '-x265-params', 'pools=2:frame-threads=1:log-level=error',
                    '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', '-color_trc', transfer, hdr])
                variants.append(hdr)
            for path in variants:
                with self.subTest(path=path.name):
                    source = probe_source(path, ff)
                    full = normalize(source, root / 'full', cfg, ff, normalization_key(cfg))
                    original_hash = path.read_bytes()
                    item = ReelItem(source.id, 'video', source.source, source.source, source.fingerprint,
                                    31, 30, source_probe=source.probe)
                    plan = ReelPlan(1, 1, 30, [item], [], 'smooth', cfg.to_dict())
                    output = root / path.stem / 'reel.mp4'
                    progress = Mock()
                    render_plan(plan, output, ff, progress=progress)
                    assert_video_contract(ff, output, 30, full=True)
                    assert_video_contract(ff, item.normalized, 30, full=True)
                    self.assertEqual(item.start_frame, 31)
                    self.assertEqual(item.normalized_offset_frame, 31)
                    self.assertEqual(original_hash, path.read_bytes())
                    progress.assert_called_with(1, 1)
                    arrays = []
                    for candidate, start in ((full.path, 31 / 30), (item.normalized, 0)):
                        raw = run([ff.ffmpeg, '-v', 'error', '-ss', str(start), '-i', candidate,
                                   '-vf', 'scale=90:160,format=rgb24', '-frames:v', '30',
                                   '-threads', '1', '-f', 'rawvideo', 'pipe:1'], binary=True)
                        arrays.append(np.frombuffer(raw, np.uint8).astype(float))
                    self.assertEqual(arrays[0].shape, arrays[1].shape)
                    self.assertLess(np.mean(np.abs(arrays[0] - arrays[1])), 8)
                    if path == base:
                        saved = ReelPlan.from_dict(json.loads(output.with_suffix('.json').read_text()))
                        shutil.rmtree(output.parent / 'segments')
                        replay = render_plan(saved, output.parent / 'replay.mp4', ff)
                        self.assertEqual(output.read_bytes(), replay.read_bytes())
                        from src.analyzer.usable_range import read_proxy
                        from src.normalize import video_filter
                        direct = read_proxy(ff, source.source, 0, 1, cfg.analysis,
                                            video_filter(source.probe, cfg, ff.filters))
                        reference = read_proxy(ff, full.path, 0, 1, cfg.analysis)
                        self.assertEqual(direct.shape, reference.shape)
                        self.assertLess(np.mean(np.abs(direct.astype(float) - reference.astype(float))), 4)

    def test_short_source_cannot_silently_underfill_segment(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            ff, cfg = FFmpeg(), Config()
            cfg.normalization['preset'] = 'ultrafast'
            path = root / 'short.mp4'
            ff.encode(['-f', 'lavfi', '-i', 'color=red:size=180x320:rate=30:duration=1',
                       '-c:v', 'libx264', '-threads', '2', path])
            with self.assertRaises(MediaError):
                normalize(probe_source(path, ff), root / 'segments', cfg, ff,
                          normalization_key(cfg), start_frame=20, frames=30)
            self.assertEqual(list((root / 'segments').glob('*')), [])
