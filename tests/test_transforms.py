"""Fitting transformations, telling good matches from bad ones, and resampling. All NumPy."""

import numpy as np
import pytest

from magic_georeferencer.core.imaging import BACKGROUND, Pyramid, to_gray
from magic_georeferencer.core.robust import best_kind, block_weights, fit_robust, held_out_error
from magic_georeferencer.core.transforms import TRANSFORMS, Similarity

SIZE = np.array([4000, 3000])
CORNERS = SIZE * [[0, 0], [1, 0], [1, 1], [0, 1]]


def on_map(pixels):
    """Turned by 30 degrees, 2 m per pixel, somewhere in UTM."""
    x, y = pixels.T
    cos, sin = 2 * np.cos(np.radians(30)), 2 * np.sin(np.radians(30))
    return np.column_stack([500_000 + cos * x - sin * y, 5_200_000 - sin * x - cos * y])


def sheared(pixels):
    return on_map(pixels * [1, 0.97] + pixels[:, 1:] * [0.05, 0])


def tilted(pixels):
    return on_map(pixels / (1 + pixels[:, :1] / 20_000))


def bulging(pixels):
    x, y = (pixels / SIZE - 0.5).T
    return on_map(pixels + 150 * np.column_stack([x * x + x * y, y * y - x * x]))


def skewed(pixels):
    x, y = (pixels / SIZE - 0.5).T
    return on_map(pixels + 600 * np.column_stack([x**3 - x * y * y, y**3 + x * x * y]))


def wavy(pixels):
    return on_map(pixels + 40 * np.sin(pixels[:, ::-1] / 500))


SHAPES = {
    "similarity": on_map,
    "affine": sheared,
    "projective": tilted,
    "polynomial2": bulging,
    "polynomial3": skewed,
    "tps": wavy,
}


@pytest.fixture
def pixels():
    return np.random.default_rng(0).uniform((0, 0), SIZE, (1500, 2))


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_every_transformation_reproduces_its_own_shape(kind, pixels):
    transform = TRANSFORMS[kind](pixels, SHAPES[kind](pixels))
    inside = CORNERS * 0.8 + SIZE * 0.1
    error = transform.residuals(inside, SHAPES[kind](inside))
    assert error.max() < (8 if kind == "tps" else 0.01)  # the spline only has to follow waves of 80 m roughly


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_the_simplest_transformation_that_fits_is_chosen(kind, pixels):
    noise = np.random.default_rng(1).normal(0, 1, pixels.shape)
    assert best_kind(pixels, SHAPES[kind](pixels) + noise, SIZE) == kind


def test_nothing_is_bent_if_matches_are_few(pixels):
    in_a_corner = pixels[(pixels < SIZE * 0.4).all(axis=1)]
    assert best_kind(in_a_corner, wavy(in_a_corner), SIZE) == "similarity"


def test_perspective_shows_even_if_matches_are_few(pixels):
    """As in a photo of a map on a table."""
    in_the_middle = pixels[(np.abs(pixels / SIZE - 0.5) < 0.3).all(axis=1)]
    assert best_kind(in_the_middle, tilted(in_the_middle), SIZE) == "projective"


def test_errors_of_neighbours_are_not_mistaken_for_a_shape():
    """Matches are the centres of parts that overlap, so neighbours are wrong in the same way. The spline would seem
    to fit best here if they were predicted from each other."""
    y, x = np.mgrid[:45, :60]
    grid = np.column_stack([x.ravel() + 0.5, y.ravel() + 0.5]) * SIZE / (60, 45)
    noise = np.random.default_rng(0).normal(0, 5, (2, 50, 65))
    errors = np.lib.stride_tricks.sliding_window_view(noise, (6, 6), axis=(1, 2)).sum(axis=(-1, -2))
    assert best_kind(grid, on_map(grid) + errors.reshape(2, -1).T, SIZE) == "similarity"


def test_held_out_error_is_the_noise_if_the_shape_is_right(pixels):
    noisy = on_map(pixels) + np.random.default_rng(1).normal(0, 5, pixels.shape)
    assert held_out_error("similarity", pixels, noisy, SIZE) == pytest.approx(5 * np.sqrt(2), rel=0.1)


def test_robust_fit_drops_outliers(pixels):
    random = np.random.default_rng(1)
    coordinates = on_map(pixels) + random.normal(0, 1, pixels.shape)
    coordinates[:500] += random.uniform(-200, 200, (500, 2))
    transform, mask = fit_robust("affine", pixels, coordinates, 100, Similarity(pixels, coordinates))
    assert mask[:500].mean() < 0.05
    assert mask[500:].mean() > 0.95
    assert transform.residuals(CORNERS, on_map(CORNERS)).max() < 0.5


def test_block_weights_count_blocks_rather_than_points():
    points = np.array([[5, 5]] * 99 + [[3995, 2995]])
    assert block_weights(points, SIZE).sum() == pytest.approx(2)


def test_resampling():
    picture = np.kron(np.random.default_rng(0).integers(0, 255, (40, 50), np.uint8), np.ones((8, 8), np.uint8))
    pyramid = Pyramid(picture)
    x, y = np.meshgrid(np.arange(400) + 0.5, np.arange(320) + 0.5)
    positions = np.stack([x, y], axis=-1)
    assert (pyramid.sample(positions) == picture).all()
    assert (pyramid.sample(np.rot90(positions)) == np.rot90(picture)).all()
    smaller = pyramid.sample(8 * np.pad(positions[:40, :50], ((0, 0), (0, 10), (0, 0)), constant_values=99))
    assert np.abs(smaller[:, :50].astype(int) - picture[::8, ::8]).max() <= 1
    assert (smaller[:, 50:] == BACKGROUND).all()


def test_gray():
    assert to_gray(np.array([[[255, 255, 255, 0], [0, 255, 0, 255]]], np.uint8)).tolist() == [[255, 150]]
