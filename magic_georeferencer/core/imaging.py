"""Resampling images that are held in memory (NumPy only)."""

from typing import Tuple

import numpy as np

BACKGROUND = 127  # neutral grey where a resampled image has no content


def to_gray(image: np.ndarray) -> np.ndarray:
    """uint8 [h, w] from uint8 [h, w] or [h, w, 3+]."""
    if image.ndim == 2:
        return image
    return (image[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32) + 0.5).astype(np.uint8)


class Pyramid:
    """A grey image and successively halved copies of it, for resampling without aliasing."""

    def __init__(self, gray: np.ndarray):
        self.height, self.width = gray.shape
        self._levels = [gray.astype(np.float32)]
        while min(self._levels[-1].shape) >= 64:
            level = self._levels[-1]
            h, w = level.shape[0] // 2 * 2, level.shape[1] // 2 * 2
            self._levels.append(level[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)))

    def sample(self, matrix: np.ndarray, width: int, height: int) -> np.ndarray:
        """Render `width` x `height` pixels; `matrix` [2, 3] maps output to image coordinates.

        Coordinates count from the outer corner of the top left pixel.
        """
        scale = np.sqrt(abs(np.linalg.det(matrix[:, :2])))
        index = int(np.clip(np.round(np.log2(max(scale, 1e-9))), 0, len(self._levels) - 1))
        level, shrink = self._levels[index], 2.0 ** index
        columns, rows = np.arange(width) + 0.5, np.arange(height)[:, None] + 0.5
        x, y = ((matrix[axis, 0] * columns + matrix[axis, 1] * rows + matrix[axis, 2]) for axis in (0, 1))
        inside = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        output = np.full((height, width), BACKGROUND, np.uint8)
        output[inside] = _bilinear(level, x[inside] / shrink - 0.5, y[inside] / shrink - 0.5) + 0.5
        return output


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = image.shape
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    column, row = np.minimum(x.astype(np.int64), w - 2), np.minimum(y.astype(np.int64), h - 2)
    fx, fy = (x - column).astype(np.float32), (y - row).astype(np.float32)
    flat, index = image.ravel(), row * w + column
    top = flat[index] * (1 - fx) + flat[index + 1] * fx
    bottom = flat[index + w] * (1 - fx) + flat[index + w + 1] * fx
    return top * (1 - fy) + bottom * fy
