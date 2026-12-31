"""Separating good matches from bad ones and choosing a transformation (NumPy only)."""

from typing import Optional

import numpy as np

from .transforms import TRANSFORMS, Similarity, Transform

BLOCKS = 10  # the image is divided into this many blocks along each side, to see how much of it agrees, ...
PARTS = 5  # ... and into this many parts, to see how well a transformation predicts one from the others


def block_weights(points: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Weights that sum to one per block of the image.

    Matches cluster where there is a lot to see. Weighted like this, what counts is how
    much of the image agrees rather than how many matches do.
    """
    block = _cell(points, size, BLOCKS)
    return 1.0 / np.bincount(block)[block]


def _cell(points: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    """In which cell each point is if the image is divided into `count` cells along each side."""
    column, row = np.clip(points / size * count, 0, count - 1).astype(int).T
    return row * count + column


def find_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    tolerance: float,
    weights: np.ndarray,
    scale_range: tuple[float, float],
    trials: int = 1500,
) -> tuple[Optional[Transform], float]:
    """The similarity transformation most matches agree on (RANSAC), and the sum of their weights."""
    if len(src) < 3:
        return None, 0.0
    # As complex numbers, two matches determine a similarity by a single division.
    z, w = src[:, 0] - 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    z, w = z - z.mean(), w - w.mean()
    i, j = np.random.default_rng(0).integers(len(z), size=(2, trials))
    apart = np.abs(z[i] - z[j]) > 0.1 * np.abs(z).max()
    i, j = i[apart], j[apart]
    a = (w[i] - w[j]) / (z[i] - z[j])
    plausible = (np.abs(a) > scale_range[0]) & (np.abs(a) < scale_range[1])
    a, i = a[plausible], i[plausible]
    if len(a) == 0:
        return None, 0.0
    b = w[i] - a * z[i]
    agree = np.abs(a[:, None] * z + b[:, None] - w) < tolerance
    mask = agree[np.argmax(agree @ weights)]
    for _ in range(3):  # polish with all agreeing matches instead of just two
        if mask.sum() < 3:
            return None, 0.0
        transform = Similarity(src[mask], dst[mask])
        mask = transform.residuals(src, dst) < tolerance
    return transform, float(weights[mask].sum())


def fit_robust(
    kind: str, src: np.ndarray, dst: np.ndarray, tolerance: float, start: Transform, rounds: int = 8
) -> tuple[Transform, np.ndarray]:
    """Fit a transformation, dropping matches further off than `tolerance` or than is typical."""
    fitter = TRANSFORMS[kind]
    transform = start
    mask = np.zeros(len(src), bool)
    for _ in range(rounds):
        residuals = transform.residuals(src, dst)
        within = residuals < tolerance
        if within.sum() < fitter.min_points:
            break
        typical = 1.4826 * np.median(residuals[within])
        new_mask = within & (residuals < max(3.0 * typical, 0.05 * tolerance))
        if new_mask.sum() < fitter.min_points or (new_mask == mask).all():
            break
        mask = new_mask
        transform = fitter(src[mask], dst[mask])
    return transform, mask


def held_out_residuals(kind: str, src: np.ndarray, dst: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Vectors from the matches to where the transformation puts them if they are left out of the fit.

    Whole parts of the image are left out at a time. This shows how well a transformation
    bridges gaps between matches, rather than how closely it follows single ones.
    """
    row, column = np.divmod(_cell(src, size, PARTS), PARTS)
    fold = (column + 2 * row) % PARTS  # one part from each row and column, a knight's move apart
    residuals = np.full(src.shape, np.inf)
    for test in (fold == f for f in range(PARTS)):
        if (~test).sum() >= 1.5 * TRANSFORMS[kind].min_points:
            residuals[test] = TRANSFORMS[kind](src[~test], dst[~test])(src[test]) - dst[test]
    return residuals


def held_out_error(kind: str, src: np.ndarray, dst: np.ndarray, size: np.ndarray) -> float:
    """Typical distance (root mean square) from the transformation to single matches."""
    squared = (held_out_residuals(kind, src, dst, size) ** 2).sum(axis=1)
    return float(np.sqrt(np.average(squared, weights=block_weights(src, size))))


def deviation(kind: str, src: np.ndarray, dst: np.ndarray, size: np.ndarray) -> float:
    """Typical distance between image and map after the transformation.

    Single matches are far less precise than what hundreds of them result in. So those in the same part of the image
    are averaged first.
    """
    residuals, part = held_out_residuals(kind, src, dst, size), _cell(src, size, PARTS)
    means = np.array([residuals[part == p].mean(axis=0) for p in np.unique(part)])
    return float(np.sqrt((means**2).sum(axis=1).mean()))


def are_few(points: np.ndarray, size: np.ndarray) -> bool:
    """Whether so little of the image has matches that flexible transformations would run wild in the rest."""
    return block_weights(points, size).sum() < 0.4 * BLOCKS**2 or (np.ptp(points, axis=0) / size).min() < 0.7


def is_tilted(src: np.ndarray, dst: np.ndarray, size: np.ndarray) -> bool:
    """Whether matches clearly show perspective, even if they are few, as in a photo of a map on a table.

    In tests, a projective transformation about halved the error of a similarity for such photos. For scans, it never
    was a third smaller, except by chance if less than 30 blocks had matches.
    """
    if block_weights(src, size).sum() < 0.3 * BLOCKS**2:
        return False
    return held_out_error("projective", src, dst, size) < 0.6 * held_out_error("similarity", src, dst, size)


def best_kind(src: np.ndarray, dst: np.ndarray, size: np.ndarray, gain: float = 0.05) -> str:
    """The simplest kind of transformation that no more flexible one beats by more than `gain`."""
    if are_few(src, size):
        return "projective" if is_tilted(src, dst, size) else "similarity"
    best, best_error = "similarity", np.inf
    for kind in TRANSFORMS:
        error = held_out_error(kind, src, dst, size)
        if error < best_error * (1 - gain):
            best, best_error = kind, error
    return best
