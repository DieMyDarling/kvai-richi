import unittest
import cv2
import numpy as np
import pytest
import pytest

from src.analyzer.motion import estimate_motion
from src.analyzer.usable_range import first_good_run, measure, motion_start, stable_mask
from src.config import Config


def sample(dx=0, dy=0, **kwargs):
    result = dict(dx=dx, dy=dy, rotation=0, scale=1, confidence=1,
                  sharpness=100, brightness=0.5, scene=0, pixel_delta=0.01)
    result.update(kwargs)
    return result


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config().analysis

    @pytest.mark.incompatible_vps_cpu
    @pytest.mark.incompatible_vps_cpu
    def test_optical_flow_translation_rotation_scale(self):
        rng = np.random.default_rng(42)
        frame = (rng.random((240, 180)) * 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        transform = cv2.getRotationMatrix2D((90, 120), 1.0, 1.01)
        transform[:, 2] += [3, 2]
        following = cv2.warpAffine(frame, transform, (180, 240), borderMode=cv2.BORDER_REFLECT)
        result = estimate_motion(frame, following)
        self.assertGreater(result["confidence"], 0.8)
        self.assertAlmostEqual(result["dx"], 3 / 180, delta=0.003)
        self.assertAlmostEqual(result["dy"], 2 / 240, delta=0.003)
        self.assertAlmostEqual(abs(result["rotation"]), np.deg2rad(1), delta=0.005)
        self.assertAlmostEqual(result["scale"], 1.01, delta=0.005)

    def test_fast_smooth_pan_is_good(self):
        good, _ = stable_mask([sample(dx=0.03) for _ in range(60)], self.cfg)
        self.assertTrue(all(good))

    def test_jitter_blur_and_exposure_are_trimmed(self):
        bad_prefixes = [
            [sample(dx=0.04 if i % 2 else -0.04) for i in range(15)],
            [sample(sharpness=1) for _ in range(15)],
            [sample(brightness=0.1 + i * 0.025) for i in range(15)],
        ]
        for prefix in bad_prefixes:
            good, _ = stable_mask(prefix + [sample() for _ in range(35)], self.cfg)
            index = first_good_run(good, 8)
            self.assertIsNotNone(index)
            self.assertGreaterEqual(index, 14)

    def test_single_good_frame_is_insufficient(self):
        self.assertIsNone(first_good_run([False, True, False], 2))

    def test_static_then_pan_preference(self):
        samples = [sample() for _ in range(15)] + [sample(dx=0.003) for _ in range(30)]
        good, _ = stable_mask(samples, self.cfg)
        start = motion_start(samples, good, self.cfg)
        self.assertIsNotNone(start)
        self.assertGreater(start, 0.6)
        self.assertLess(start, 1.3)

    @pytest.mark.incompatible_vps_cpu
    @pytest.mark.incompatible_vps_cpu
    def test_synthetic_blurred_intro_pixels(self):
        rng = np.random.default_rng(81)
        sharp = (rng.random((240, 180)) * 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(sharp, (31, 31), 10)
        frames = [blurred] * 15 + [sharp] * 30
        samples = measure(frames)
        good, _ = stable_mask(samples, self.cfg)
        start = first_good_run(good, 8)
        self.assertIsNotNone(start)
        self.assertGreaterEqual(start, 15)

    @pytest.mark.incompatible_vps_cpu
    @pytest.mark.incompatible_vps_cpu
    def test_sharp_overlay_does_not_hide_blurred_intro(self):
        rng = np.random.default_rng(201)
        sharp = (rng.random((320, 180)) * 255).astype(np.uint8)
        sharp = cv2.GaussianBlur(sharp, (5, 5), 1)
        blurred = cv2.GaussianBlur(sharp, (11, 11), 4)
        for frame in (blurred, sharp):
            cv2.putText(frame, "CLIP 1", (8, 290), cv2.FONT_HERSHEY_SIMPLEX, .5, 255, 1)
        frames = [cv2.resize(f, (360, 640)) for f in [blurred] * 12 + [sharp] * 36]
        good, _ = stable_mask(measure(frames), self.cfg)
        start = first_good_run(good, 8)
        self.assertIsNotNone(start)
        self.assertGreaterEqual(start, 12)


if __name__ == "__main__":
    unittest.main()
