import cv2
import numpy as np


def sharpness(gray):
    # A small crisp overlay or letterbox edge must not conceal a blurred scene.
    # The median of central tiles is robust to a few isolated high-contrast edges.
    h, w = gray.shape
    inner = gray[h // 10:h - h // 10, w // 10:w - w // 10]
    tiles = [tile for row in np.array_split(inner, 3, axis=0)
             for tile in np.array_split(row, 3, axis=1)]
    return float(np.median([cv2.Laplacian(tile, cv2.CV_64F).var() for tile in tiles]))
