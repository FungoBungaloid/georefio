"""The search for the place of an image, with a stand-in for the network that recognizes every place."""

from typing import Callable

import numpy as np
import pytest

from magic_georeferencer.core import aligner
from magic_georeferencer.core.aligner import Aligner, View, Window
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.network import CELL
from magic_georeferencer.core.robust import best_kind
from magic_georeferencer.core.transforms import TRANSFORMS

SIZE = np.array([1200, 900])
CORNERS = SIZE * [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]
VIEW = View(0, 0, 2400, 1800)  # 2 m per pixel
FAR_AWAY = 1e6


class Waves:
    """Takes the place of the network. Its pictures don't consist of grey values, but of places on the ground, which
    are complex numbers. It describes a place by how high waves of all lengths and directions are there. So only
    places that are close to each other are similar. And it is a bit careless."""

    def __init__(self):
        self.random = np.random.default_rng(0)
        lengths, directions = 10 ** self.random.uniform(1.8, 3.2, 32), self.random.uniform(0, 2 * np.pi, 32)
        self.waves = np.exp(1j * directions) / lengths

    def describe(self, picture: np.ndarray) -> np.ndarray:
        half = CELL // 2
        places = (picture[half - 1 :: CELL, half - 1 :: CELL] + picture[half::CELL, half::CELL]) / 2
        y, x = np.array(places.shape) // 2
        right, down = places[y, x] - places[y, x - 1], places[y, x] - places[y - 1, x]
        visible = np.sinc((self.waves.conj() * [[right], [down]]).real).prod(axis=0)  # not if shorter than a cell
        heights = visible[:, None, None] * np.exp(2j * np.pi * (self.waves.conj()[:, None, None] * places).real)
        heights = np.concatenate([heights.real, heights.imag])
        return (heights + self.random.normal(0, 0.2, heights.shape)).astype(np.float32)


Place = Callable[[np.ndarray], np.ndarray]  # from pixels of the image to the map


class Image:
    """Takes the place of a Pyramid."""

    def __init__(self, truth: Place, size: np.ndarray):
        self.truth, (self.width, self.height) = truth, size

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return (self.truth(positions.reshape(-1, 2)) @ [1, 1j]).reshape(positions.shape[:2])


def ground(window: Window) -> np.ndarray:
    """A map that shows everything."""
    columns, rows = np.arange(window.width) + 0.5, np.arange(window.height)[:, None] + 0.5
    return window.left + columns * window.pixel_size + 1j * (window.top - rows * window.pixel_size)


def elsewhere(window: Window) -> np.ndarray:
    return ground(window).conj() + FAR_AWAY  # mirrored, or some shift would make nearly all waves fit


def placed(rotation: float = 0, units: float = 2, centre: tuple = (0, 0), size: np.ndarray = SIZE) -> Place:
    """The true place of an image: turned clockwise, `units` metres per pixel."""

    def place(pixels: np.ndarray) -> np.ndarray:
        x, y = (pixels - size / 2).T * units
        cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        return np.column_stack([centre[0] + cos * x - sin * y, centre[1] - sin * x - cos * y])

    return place


def align(
    truth, view=VIEW, renders=(ground,), progress=lambda fraction, message: None, corners=CORNERS, size=SIZE
) -> tuple[float, int]:
    """Align the image, and return the worst error at its corners in units of two metres, and which map was used."""
    subject = Aligner(Waves(), np.zeros((64, 64), np.uint8), renders, progress)
    subject.image, subject.size = Image(truth, size), size
    points, reference, _ = subject.align(view)
    transform = TRANSFORMS[best_kind(points.pixels, points.coordinates, size)](points.pixels, points.coordinates)
    return transform.residuals(corners, truth(corners)).max() / 2, reference


@pytest.mark.parametrize(
    ("rotation", "units"), [(0, 2), (20, 2), (-70, 2), (90, 2.8), (180, 2), (0, 1), (0, 3.8), (-135, 2)]
)
def test_finds_images_that_are_turned_and_of_another_size(rotation, units):
    error, _ = align(placed(rotation, units, centre=(300, -200)))
    assert error < 2


@pytest.mark.parametrize("factor", [0.25, 4])
def test_if_only_the_centre_is_known_the_size_may_be_far_off(factor):
    error, _ = align(placed(), View(0, 0, factor * VIEW.width, factor * VIEW.height, centred=True))
    assert error < 2


def test_image_in_one_corner_of_a_long_area():
    error, _ = align(placed(centre=(-1400, 0)), VIEW._replace(width=5400))
    assert error < 2


def test_strip_beside_its_expected_place(monkeypatch):
    strip, seen = np.array([1200, 200]), []
    describe = Waves.describe
    monkeypatch.setattr(Waves, "describe", lambda self, picture: seen.append(picture.size) or describe(self, picture))
    truth = placed(centre=(0, 650), size=strip)
    error, _ = align(truth, View(0, 0, 2400, 400), size=strip, corners=strip * CORNERS / SIZE)
    assert error < 2
    assert max(seen) < 1.02 * aligner.LARGEST


def test_strip_that_is_too_narrow():
    with pytest.raises(GeoreferencingError, match="too narrow"):
        align(placed(), size=np.array([3100, 100]))


def test_starts_from_the_expected_rotation():
    attempts = []
    error, _ = align(placed(90), VIEW._replace(rotation=90), progress=lambda _, message: attempts.append(message))
    assert error < 2
    assert len([message for message in attempts if message.startswith("Searching")]) == 1


def test_picks_the_map_that_shows_the_place():
    assert align(placed(), renders=(elsewhere, ground))[1] == 1


def test_picks_the_map_that_shows_more():
    def half(window):
        return np.where(ground(window).real < 0, ground(window), elsewhere(window))

    assert align(placed(), renders=(half, ground))[1] == 1


@pytest.mark.parametrize(("share", "certain"), [(0.25, aligner.CERTAIN), (0.7, 15)])
def test_similar_things_in_another_place(share, certain, monkeypatch):
    """Where the image is expected, one of the maps shows a part of it, but something else around that.

    If the part is small, the image doesn't belong there. If it is large, there may still be a better place.
    """
    monkeypatch.setattr(aligner, "CERTAIN", certain)
    monkeypatch.setattr(aligner, "ROTATIONS", ((0,), (180,)))  # saves time
    truth = placed(180, 1, centre=(800, 500))

    def similar(window):
        places = ground(window)
        pixels = np.column_stack([places.real.ravel(), -places.imag.ravel()]) / 2 + SIZE / 2
        middle = np.abs(pixels / SIZE - 0.5).max(axis=1) < np.sqrt(share) / 2
        pixels[~middle] += FAR_AWAY
        return (truth(pixels) @ [1, 1j]).reshape(places.shape)

    error, reference = align(truth, renders=(similar, ground))
    assert error < 2
    assert reference == 1


def test_follows_distortions():
    def bent(pixels):
        x, y = (pixels / SIZE).T
        return placed()(pixels) + 30 * np.column_stack([x * y, x * x])

    assert align(bent)[0] < 2


def test_photo_of_a_map_on_a_table():
    def photographed(pixels):
        x, y = (pixels / SIZE - 0.5).T
        coordinates = placed()(pixels) / (1 + 0.3 * y + 0.1 * x)[:, None]
        coordinates[(np.abs(x) > 0.36) | (np.abs(y) > 0.36)] = FAR_AWAY  # there is the table
        return coordinates

    assert align(photographed, corners=0.7 * CORNERS + 0.15 * SIZE)[0] < 2


@pytest.mark.parametrize("looks", [1, aligner.LOOKS])
def test_photo_taken_at_a_steep_angle(looks, monkeypatch):
    """What is at its upper edge is four times as far away as what is at its lower edge."""
    monkeypatch.setattr(aligner, "LOOKS", looks)  # with real photos, looking again doesn't always help

    def photographed(pixels):
        y = pixels[:, 1] / SIZE[1] - 0.5
        return placed()(pixels) / (1 + 1.2 * y)[:, None]

    assert align(photographed)[0] < 5  # at the upper edge, a pixel shows 2.5 times as much as in the middle


def test_what_is_beyond_the_end_of_a_map_does_not_count():
    """A sheet that lies askew, and a map that only consists of lines."""
    sheet, lines = np.zeros((2, 400, 400, 4), np.uint8)
    y, x = np.indices((400, 400))
    sheet[np.abs(x - 200) + np.abs(y - 200) < 150, 3] = 255
    y, x = np.indices((50, 50)) * CELL + CELL / 2
    distance = (150 - np.abs(x - 200) - np.abs(y - 200)) / np.sqrt(2)  # from the edge of the sheet
    assert aligner._on_map(sheet)[distance > 5.5 * CELL].all()
    assert not aligner._on_map(sheet)[distance < 2 * CELL].any()
    lines[::399, :, 3] = lines[:, ::399, 3] = 255
    assert aligner._on_map(lines).all()


def test_map_with_a_lake():
    """It covers a third of the image, and only the other corners can be checked."""

    def lake(window):
        return np.where(ground(window).real > 400, FAR_AWAY, ground(window))

    assert align(placed(), renders=[lake], corners=CORNERS[[0, 3, 4]])[0] < 2


def test_gives_up_if_nothing_matches(monkeypatch):
    monkeypatch.setattr(aligner, "ROTATIONS", aligner.ROTATIONS[:1])  # saves time
    steps = []
    with pytest.raises(GeoreferencingError, match="don't match"):
        align(placed(), renders=[elsewhere], progress=lambda *step: steps.append(step))
    assert steps == sorted(steps, key=lambda step: step[0])  # no progress is lost
    assert 0.5 < steps[-1][0] < 1


def test_progress_can_stop_it():
    class Stop(Exception):
        pass

    def progress(fraction, message):
        raise Stop

    with pytest.raises(Stop):
        align(placed(), progress=progress)
