"""Fitting transformations, telling good matches from bad ones, and resampling. All NumPy."""

import numpy as np
import pytest

from magic_georeferencer.core.imaging import BACKGROUND, Pyramid, to_gray
from magic_georeferencer.core.robust import best_kind, block_weights, find_similarity, fit_robust, held_out_error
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


def test_held_out_error_is_the_noise_if_the_shape_is_right(pixels):
    noisy = on_map(pixels) + np.random.default_rng(1).normal(0, 5, pixels.shape)
    assert held_out_error("similarity", pixels, noisy, SIZE) == pytest.approx(5 * np.sqrt(2), rel=0.1)


def test_similarity_is_found_among_many_wrong_matches(pixels):
    coordinates = on_map(pixels)
    wrong = np.random.default_rng(1).random(len(pixels)) < 0.8
    coordinates[wrong] = np.random.default_rng(2).permutation(coordinates[wrong])
    weights = block_weights(pixels, SIZE)
    transform, support = find_similarity(pixels, coordinates, 20, weights, (1, 4))
    assert transform.residuals(CORNERS, on_map(CORNERS)).max() < 5
    assert support == pytest.approx(weights[~wrong].sum(), rel=0.2)
    assert find_similarity(pixels, coordinates, 20, weights, (10, 40))[1] < 5  # not at that scale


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
    assert (pyramid.sample(np.eye(2, 3), 400, 320) == picture).all()
    turned = pyramid.sample(np.array([[0, 1, 0], [-1, 0, 320]]), 320, 400)  # clockwise
    assert (turned == np.rot90(picture, -1)).all()
    smaller = pyramid.sample(np.array([[8, 0, 0], [0, 8, 0]]), 60, 40)
    assert np.abs(smaller[:, :50].astype(int) - picture[::8, ::8]).max() <= 1
    assert (smaller[:, 50:] == BACKGROUND).all()


def test_gray():
    assert to_gray(np.array([[[255, 255, 255, 0], [0, 255, 0, 255]]], np.uint8)).tolist() == [[255, 150]]
