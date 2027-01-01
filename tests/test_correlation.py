"""Shifting descriptions of cells over each other. They are smooth random numbers here."""

import numpy as np
import pytest

from magic_georeferencer.core.correlation import Maps, distinctive, shift_parts

CHANNELS = 48


def landscape(rows: int, columns: int, right: float = 0, down: float = 0, seed: int = 0) -> np.ndarray:
    """Cells of an endless landscape, seen from a place that is this many cells further to the right and down."""
    random = np.random.default_rng(seed)
    frequency, phase = random.normal(0, 1, (2, CHANNELS, 8)), random.uniform(0, 2 * np.pi, (CHANNELS, 8))
    y, x = np.mgrid[:rows, :columns]
    waves = np.einsum("dcw,d...->cw...", frequency, [x + right, y + down]) + phase[..., None, None]
    return np.cos(waves).sum(axis=1).astype(np.float32)


def whole(features: np.ndarray) -> np.ndarray:
    return np.ones(features.shape[1:], bool)


def described(features: np.ndarray) -> np.ndarray:
    return distinctive(features, whole(features))


def test_what_all_cells_have_in_common_does_not_count():
    features = landscape(30, 40)
    strong = np.exp(np.random.default_rng(1).normal(0, 1, (CHANNELS, 1, 1)))
    similarity = (described(strong * features + 100) * described(features)).sum(axis=0)
    assert similarity.min() > 0.9
    assert similarity.max() < 1.001


def test_what_is_outside_the_image_does_not_count():
    features = landscape(30, 40)
    inside = np.zeros((30, 40), bool)
    inside[5:25, 10:30] = True
    changed = np.where(inside, features, 1000)
    assert (distinctive(changed, inside) == distinctive(features, inside)).all()
    assert (distinctive(features, inside)[:, ~inside] == 0).all()
    assert (distinctive(features, np.zeros_like(inside)) == 0).all()


@pytest.mark.parametrize(("right", "down"), [(0, 0), (20, 13), (-6, 4), (27, -5), (30, 20)])
def test_finds_the_place_of_a_picture(right, down):
    """It may extend beyond the map. And the more certain one of two maps decides."""
    picture = landscape(20, 24, right, down)
    there, elsewhere = described(landscape(36, 50)), described(landscape(36, 50, seed=1))
    for maps in [there], [elsewhere, there]:
        ((clarity, shift),) = Maps([maps], 24).find(described(picture), whole(picture))
        assert shift.tolist() == [right, down]
        assert clarity > 8
    ((clarity, _),) = Maps([[elsewhere]], 24).find(described(picture), whole(picture))
    assert clarity < 6


def test_cells_that_are_laid_differently():
    """The cells of the picture lie half a cell beside those of the map, so look at the map like that, too."""
    picture = described(landscape(20, 24, 10.5, 6.5))
    layouts = [[described(landscape(36, 50))], [described(landscape(36, 50, 0.5, 0.5))]]
    first, second = Maps(layouts, 24).find(picture, whole(picture))
    assert second[1].tolist() == [10, 6]
    assert second[0] > 1.1 * first[0]


@pytest.mark.parametrize(("right", "down"), [(0, 0), (1.25, -2.5), (-0.4, 2.8)])
def test_how_far_parts_have_to_be_shifted(right, down):
    below, picture = described(landscape(60, 80)), described(landscape(60, 80, right, down))
    centres, shifted, clarity = shift_parts(picture, whole(picture), below, 4)
    on_the_map = ((shifted > 8) & (shifted < (72, 52))).all(axis=1)
    assert np.ptp(centres, axis=0) == pytest.approx((78, 57), abs=3)
    assert (shifted - centres)[on_the_map] == pytest.approx(np.tile((right, down), (on_the_map.sum(), 1)), abs=0.15)
    assert clarity[on_the_map].min() > 12


def test_parts_that_belong_too_far_away():
    below, picture = described(landscape(60, 80)), described(landscape(60, 80, 6, 0))
    _, _, clarity = shift_parts(picture, whole(picture), below, 4)
    assert np.median(clarity) < 6


def test_parts_outside_the_image_are_left_out():
    below = described(landscape(60, 80))
    inside = np.zeros((60, 80), bool)
    inside[:, :40] = True
    centres, _, _ = shift_parts(distinctive(landscape(60, 80), inside), inside, below, 4)
    assert centres[:, 0].max() < 40
