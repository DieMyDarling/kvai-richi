import cv2
import numpy as np


def brightness(gray):
    return float(np.mean(gray) / 255)


def scene_difference(previous, current):
    a = cv2.calcHist([previous], [0], None, [32], [0, 256])
    b = cv2.calcHist([current], [0], None, [32], [0, 256])
    cv2.normalize(a, a, norm_type=cv2.NORM_L1)
    cv2.normalize(b, b, norm_type=cv2.NORM_L1)
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
