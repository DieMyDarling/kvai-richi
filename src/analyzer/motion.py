import math
import cv2
import numpy as np


def estimate_motion(previous, current):
    """Global similarity transform: translation in frame units, rotation in radians."""
    points = cv2.goodFeaturesToTrack(previous, maxCorners=180, qualityLevel=0.015,
                                     minDistance=9, blockSize=7)
    empty = dict(dx=0.0, dy=0.0, rotation=0.0, scale=1.0, confidence=0.0)
    if points is None or len(points) < 8:
        return empty
    following, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None,
                                                  winSize=(21, 21), maxLevel=3)
    if following is None or status is None:
        return empty
    backwards, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, following, None,
                                                       winSize=(21, 21), maxLevel=3)
    if backwards is None:
        return empty
    valid = ((status.ravel() == 1) & (back_status.ravel() == 1)
             & (np.linalg.norm(points - backwards, axis=2).ravel() < 1.5))
    if valid.sum() < 8:
        return empty
    matrix, inliers = cv2.estimateAffinePartial2D(points[valid], following[valid],
        method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=1000, confidence=0.99)
    if matrix is None or not np.isfinite(matrix).all():
        return empty
    h, w = previous.shape
    # Use movement of frame centre to remove rotation-around-centre translation bias.
    centre = np.array([w / 2, h / 2])
    delta = matrix[:, :2] @ centre + matrix[:, 2] - centre
    return dict(dx=float(delta[0] / w), dy=float(delta[1] / h),
        rotation=float(math.atan2(matrix[1, 0], matrix[0, 0])),
        scale=float(math.hypot(matrix[0, 0], matrix[1, 0])),
        confidence=float(inliers.mean()))


def motion_metrics(samples):
    velocity = np.array([[s["dx"], s["dy"]] for s in samples])
    speeds = np.linalg.norm(velocity, axis=1)
    acceleration = np.diff(velocity, axis=0)
    jerk = np.diff(acceleration, axis=0)
    moving = velocity[speeds > 0.0015]
    direction_variance = 0.0
    if len(moving) > 1:
        unit = moving / np.linalg.norm(moving, axis=1)[:, None]
        direction_variance = float(1 - np.linalg.norm(unit.mean(axis=0)))
    return dict(speed=float(np.median(speeds)),
        velocity_variance=float(np.linalg.norm(np.std(velocity, axis=0))),
        acceleration=float(np.max(np.linalg.norm(acceleration, axis=1))) if len(acceleration) else 0,
        jerk=float(np.max(np.linalg.norm(jerk, axis=1))) if len(jerk) else 0,
        rotation_jitter=float(np.std([s["rotation"] for s in samples])),
        scale_jitter=float(np.std([s["scale"] for s in samples])),
        direction_variance=direction_variance,
        confidence=float(np.mean([s["confidence"] for s in samples])))


def classify(samples, good, cfg):
    confident = [s for s, ok in zip(samples, good) if ok and s["confidence"] >= 0.45]
    if not confident:
        return dict(type="unknown", intensity=0.0)
    metrics = motion_metrics(confident)
    speed = metrics["speed"]
    mean_x = float(np.median([abs(s["dx"]) for s in confident]))
    mean_y = float(np.median([abs(s["dy"]) for s in confident]))
    if float(np.mean(good)) < 0.25:
        kind = "unstable"
    elif speed < cfg["static_speed"]:
        kind = "static"
    elif speed > 0.025:
        kind = "dynamic"
    elif mean_x > mean_y * 1.5:
        kind = "smooth_pan"
    elif mean_y > mean_x * 1.5:
        kind = "smooth_tilt"
    else:
        # A descriptive slow motion category, not inferred high-FPS capture.
        kind = "slow_motion"
    return dict(type=kind, intensity=min(1.0, speed * 20))
