"""Fitting transformations from image pixels to map coordinates (NumPy only).

Pixel rows count downwards and map coordinates upwards, so every sensible
transformation contains a flip. ``Similarity`` builds it in; the others learn it.
"""

from copy import copy

import numpy as np


class Transform:
    """A fitted mapping. Call it with points ``[n, 2]`` to transform them."""

    kind = ""
    label = ""
    min_points = 0

    def __init__(self, src: np.ndarray, dst: np.ndarray):
        # Solve in centred, unit-sized coordinates: map coordinates are often in the
        # millions, which would ruin the numerics of the higher-order fits.
        self._src_origin, self._src_size = _centre_and_size(src)
        self._dst_origin, self._dst_size = _centre_and_size(dst)
        self._fit((src - self._src_origin) / self._src_size, (dst - self._dst_origin) / self._dst_size)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        return self._apply((points - self._src_origin) / self._src_size) * self._dst_size + self._dst_origin

    def residuals(self, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Distance between each transformed source point and its target, in map units."""
        return np.linalg.norm(self(src) - dst, axis=1)

    def scaled(self, factors: np.ndarray) -> "Transform":
        """The same transformation to coordinates that are larger by these factors along x and y."""
        result = copy(self)
        result._dst_origin, result._dst_size = self._dst_origin * factors, self._dst_size * factors
        return result

    def _fit(self, src: np.ndarray, dst: np.ndarray) -> None:
        raise NotImplementedError

    def _apply(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Similarity(Transform):
    """Shift, rotation and one scale. Keeps shapes; the safest choice for few matches."""

    kind, label, min_points = "similarity", "Similarity (shift, rotate, scale)", 2

    def _fit(self, src, dst):
        # With z = x - iy for pixels (rows point down) and w = x + iy for the map: w = a z + b.
        z, w = src[:, 0] - 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
        z_mean, w_mean = z.mean(), w.mean()
        self._a = np.vdot(z - z_mean, w - w_mean) / max(np.vdot(z - z_mean, z - z_mean).real, 1e-30)
        self._b = w_mean - self._a * z_mean

    def _apply(self, points):
        w = self._a * (points[:, 0] - 1j * points[:, 1]) + self._b
        return np.stack([w.real, w.imag], axis=1)


class Polynomial(Transform):
    """Least-squares polynomial. Order 1 is the affine transformation."""

    order = 1

    def _basis(self, points):
        x, y = points.T
        return np.stack(
            [x ** (degree - j) * y**j for degree in range(self.order + 1) for j in range(degree + 1)], axis=1
        )

    def _fit(self, src, dst):
        self._coefficients = np.linalg.lstsq(self._basis(src), dst, rcond=None)[0]

    def _apply(self, points):
        return self._basis(points) @ self._coefficients


class Affine(Polynomial):
    kind, label, min_points, order = "affine", "Affine (polynomial 1)", 3, 1


class Polynomial2(Polynomial):
    kind, label, min_points, order = "polynomial2", "Polynomial 2", 6, 2


class Polynomial3(Polynomial):
    kind, label, min_points, order = "polynomial3", "Polynomial 3", 10, 3


class Projective(Transform):
    """Perspective transformation, for photographs taken at an angle."""

    kind, label, min_points = "projective", "Projective (tilted photo)", 4

    def _fit(self, src, dst):
        x, y = src.T
        one, zero = np.ones_like(x), np.zeros_like(x)
        weight = np.ones_like(x)
        for _ in range(3):  # reweighting turns the algebraic error into a distance on the map
            rows = [
                np.stack([x, y, one, zero, zero, zero, -x * dst[:, 0], -y * dst[:, 0]], axis=1),
                np.stack([zero, zero, zero, x, y, one, -x * dst[:, 1], -y * dst[:, 1]], axis=1),
            ]
            matrix = np.concatenate([r * weight[:, None] for r in rows])
            target = np.concatenate([dst[:, 0] * weight, dst[:, 1] * weight])
            h = np.linalg.lstsq(matrix, target, rcond=None)[0]
            self._matrix = np.append(h, 1.0).reshape(3, 3)
            weight = 1.0 / np.maximum(np.abs(h[6] * x + h[7] * y + 1.0), 1e-3)

    def _apply(self, points):
        q = _with_ones(points) @ self._matrix.T
        return q[:, :2] / q[:, 2:]

    def reaches_horizon(self, size: np.ndarray) -> bool:
        """Whether a part of the image lies beyond the horizon, or more than five times as far away as another one."""
        corners = (size * [[0, 0], [1, 0], [0, 1], [1, 1]] - self._src_origin) / self._src_size
        nearness = _with_ones(corners) @ self._matrix[2]  # one amid the points of the fit, zero at the horizon
        return bool(nearness.min() < 0.2 * nearness.max())


class ThinPlateSpline(Transform):
    """Smooth rubber-sheeting, for paper that has shrunk, stretched or been folded.

    Matches are dense but noisy, so the spline is not forced through each of them.
    It bends an affine transformation by the typical residual of every grid cell.
    """

    kind, label, min_points = "tps", "Thin plate spline (rubber sheet)", 10
    GRID = 12  # cells along the longer side
    SMOOTHING = 1e-3

    def _fit(self, src, dst):
        self._affine = np.linalg.lstsq(_with_ones(src), dst, rcond=None)[0]
        residual = dst - _with_ones(src) @ self._affine
        cell_size = np.ptp(src, axis=0).max() / self.GRID + 1e-12
        cell = np.floor((src - src.min(axis=0)) / cell_size) @ [1, self.GRID]  # counted row by row
        groups = [np.flatnonzero(cell == number) for number in np.unique(cell)]
        self._nodes = np.array([src[g].mean(axis=0) for g in groups])
        values = np.array([np.median(residual[g], axis=0) for g in groups])
        n = len(groups)
        count = np.array([len(g) for g in groups])
        system = np.zeros((n + 3, n + 3))
        system[:n, :n] = _spline_kernel(self._nodes, self._nodes) + np.diag(self.SMOOTHING * n * count.mean() / count)
        system[:n, n:] = _with_ones(self._nodes)
        system[n:, :n] = system[:n, n:].T
        self._weights = np.linalg.lstsq(system, np.vstack([values, np.zeros((3, 2))]), rcond=None)[0]

    def _apply(self, points):
        bend = _spline_kernel(points, self._nodes) @ self._weights[:-3] + _with_ones(points) @ self._weights[-3:]
        return _with_ones(points) @ self._affine + bend


TRANSFORMS: dict[str, type[Transform]] = {
    t.kind: t for t in (Similarity, Affine, Projective, Polynomial2, Polynomial3, ThinPlateSpline)
}


def _centre_and_size(points: np.ndarray) -> tuple[np.ndarray, float]:
    centre = points.mean(axis=0)
    return centre, max(float(np.abs(points - centre).max()), 1e-12)


def _with_ones(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points, np.ones(len(points))])


def _spline_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
    return 0.5 * squared * np.log(np.maximum(squared, 1e-30))
