"""Resampling images that are held in memory (NumPy only)."""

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

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """The image at these positions [height, width, 2], counted from the outer corner of its top left pixel."""
        row, column = np.array(positions.shape[:2]) // 2
        middle = positions[row, column]
        spacing = np.sqrt(
            abs(np.linalg.det([positions[row, column - 1] - middle, positions[row - 1, column] - middle]))
        )
        index = int(np.clip(np.round(np.log2(max(spacing, 1e-9))), 0, len(self._levels) - 1))
        x, y = np.moveaxis(positions, -1, 0)
        inside = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        output = np.full(inside.shape, BACKGROUND, np.uint8)
        x, y = x[inside] / 2**index - 0.5, y[inside] / 2**index - 0.5
        output[inside] = _bilinear(self._levels[index], x, y) + 0.5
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
