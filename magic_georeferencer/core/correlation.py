"""Finding pictures on maps by shifting them, or parts of them, over the map (NumPy only).

Pictures and maps are described by what the network sees in each of their cells. A single cell is hard to find again:
there may be many similar ones, as with regular roads, or only a faint similarity, as with old maps. But for the right
place, the similarities of hundreds of cells add up.
"""

from collections.abc import Sequence

import numpy as np

OVERLAP = 0.6  # how much of a picture has to be on the map


def distinctive(features: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """What is special about each cell, as unit vectors [channels, rows, columns]; zero where `inside` is false.

    Without this, most of the similarity would be due to what all cells have in common, and channels that say
    nearly the same would count several times.
    """
    result = np.zeros_like(features)
    if not inside.any():
        return result
    cells = features[:, inside] - features[:, inside].mean(axis=1, keepdims=True)
    covariance = cells @ cells.T / cells.shape[1]
    noise = 0.003 * np.trace(covariance) / len(covariance) + 1e-9
    variances, directions = np.linalg.eigh(covariance + noise * np.eye(len(covariance), dtype=covariance.dtype))
    cells = directions @ (directions.T @ cells / np.sqrt(variances)[:, None])
    result[:, inside] = cells / (np.linalg.norm(cells, axis=0) + 1e-9)
    return result


class Maps:
    """One or more maps of the same area, prepared for shifting pictures over them."""

    def __init__(self, maps: Sequence[Sequence[np.ndarray]], largest: int):
        """`maps` are descriptions of the cells of each map, several times if its cells were laid differently.

        No side of a picture may have more than `largest` cells.
        """
        self._size = maps[0][0].shape[1:]
        beyond = (1 - OVERLAP) * largest  # pictures can extend beyond the map by this much
        self._shape = [int(np.ceil((side + beyond) / 8)) * 8 for side in self._size]  # quick to transform
        self._spectra = [[np.fft.rfft2(cells, self._shape).astype(np.complex64) for cells in layout] for layout in maps]
        self._area = np.fft.rfft2(np.ones(self._size), self._shape)

    def find(self, picture: np.ndarray, inside: np.ndarray) -> list[tuple[float, np.ndarray]]:
        """The best place of a picture for each layout of cells: how much it stands out from all others, and by how
        many cells the picture has to be shifted to the right and down to get there."""
        overlap = self._correlate(np.conj(np.fft.rfft2(inside, self._shape)), self._area)
        possible = overlap > OVERLAP * inside.sum()
        expected = np.sqrt(overlap[possible])  # sums of unrelated similarities grow like this
        spectrum = np.conj(np.fft.rfft2(picture, self._shape)).astype(np.complex64)
        places = []
        for layout in self._spectra:
            # The right place is rarely the best one on each map, but it is good on all of them.
            clarity = _clarity(sum(_clarity(self._correlate(spectrum, cells)[possible] / expected) for cells in layout))
            shift = np.argwhere(possible)[clarity.argmax()]
            places.append((float(clarity.max()), np.where(shift < self._size, shift, shift - self._shape)[::-1]))
        return places

    def _correlate(self, conjugate: np.ndarray, cells: np.ndarray) -> np.ndarray:
        product = np.einsum("c...,c...->...", conjugate, cells) if conjugate.ndim == 3 else conjugate * cells
        return np.fft.irfft2(product, self._shape)


def _clarity(values: np.ndarray) -> np.ndarray:
    """By how many standard deviations values are above the usual ones. Outliers don't count for what is usual."""
    above = values - np.median(values)
    return above / (1.4826 * np.median(np.abs(above)) + 1e-9)


def shift_parts(
    picture: np.ndarray, inside: np.ndarray, below: np.ndarray, reach: int, radius: int = 8, spacing: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where parts of a picture fit best on a map that roughly lies below it.

    The parts are squares with `radius` cells on each side of their centres, which are `spacing` cells apart. They are
    shifted by up to `reach` cells. Returns the centres and where they belong [n, 2], both in cells from the top left
    corner, and how much better this is than the average shift, in standard deviations of unrelated cells. This is zero
    if the best place could be out of reach.
    """
    channels, height, width = picture.shape
    steps = 2 * reach + 1
    below = np.pad(below, ((0, 0), (reach, reach), (reach, reach)))
    shifted = [below[:, y : y + height, x : x + width] for y in range(steps) for x in range(steps)]
    similarity = sum_around(np.stack([np.einsum("cij,cij->ij", picture, cells) for cells in shifted]), radius)
    count = sum_around(inside[None].astype(float), radius)[0]
    large_enough = inside & (count > 0.4 * (2 * radius + 1) ** 2)
    row, column = np.nonzero(large_enough[spacing // 2 :: spacing, spacing // 2 :: spacing])
    row, column = row * spacing + spacing // 2, column * spacing + spacing // 2
    similarity = similarity[:, row, column] * np.sqrt(channels / count[row, column])

    y, x = np.divmod(similarity.argmax(axis=0), steps)
    within = (np.minimum(x, y) > 0) & (np.maximum(x, y) < steps - 1)
    y, x = np.clip((y, x), 1, steps - 2)
    parts, grid = np.arange(len(row)), similarity.reshape(steps, steps, -1)
    best = grid[y, x, parts]

    def between(before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """Where the peak is, given the similarities beside the best one. It is so sharp that two lines fit better
        than a parabola, which would pull it towards the middle."""
        return 0.5 * (after - before) / np.maximum(best - np.minimum(before, after), 1e-6)

    dx = x - reach + between(grid[y, x - 1, parts], grid[y, x + 1, parts])
    dy = y - reach + between(grid[y - 1, x, parts], grid[y + 1, x, parts])
    centres = np.column_stack([column, row]) + 0.5
    return centres, centres + np.column_stack([dx, dy]), (best - similarity.mean(axis=0)) * within


def sum_around(values: np.ndarray, radius: int) -> np.ndarray:
    """The sum of the square around each cell of [n, rows, columns]."""
    for axis in 1, 2:
        padding = [(0, 0)] * 3
        padding[axis] = radius + 1, radius
        total = np.cumsum(np.pad(values, padding), axis=axis)
        end = np.arange(values.shape[axis]) + 2 * radius + 1
        values = np.take(total, end, axis) - np.take(total, end - 2 * radius - 1, axis)
    return values
