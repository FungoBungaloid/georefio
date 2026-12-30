"""The search for the place of an image, with a stand-in for the network that knows all the answers."""

from typing import Callable, NamedTuple

import numpy as np
import pytest

from magic_georeferencer.core.aligner import Aligner, View, Window
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.robust import best_kind
from magic_georeferencer.core.transforms import TRANSFORMS
from magic_georeferencer.matchanything.network import Features, Matches

SIZE = np.array([1200, 900])
CORNERS = SIZE * [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]
VIEW = View(0, 0, 2400, 1800)  # 2 m per pixel


class ImagePart(NamedTuple):
    """Instead of a picture: where on the map each of its pixels belongs."""

    place: Callable[[np.ndarray], np.ndarray]
    width: int
    height: int
    ndim = 2


class MapPart(NamedTuple):
    window: Window
    ndim = 2


class Image:
    """Takes the place of a Pyramid."""

    def __init__(self, truth: Callable[[np.ndarray], np.ndarray]):
        self.truth, (self.width, self.height) = truth, SIZE

    def sample(self, matrix: np.ndarray, width: int, height: int) -> ImagePart:
        return ImagePart(lambda pixels: self.truth(pixels @ matrix[:, :2].T + matrix[:, 2]), width, height)


class Oracle:
    """Takes the place of the network. It knows the truth, but tells it only if the two pictures are turned and
    scaled similarly, and even then only two times out of three."""

    def __init__(self):
        self.random = np.random.default_rng(0)

    def features(self, picture) -> Features:
        return Features(picture, None, None)

    def match(self, first: Features, second: Features, precise: bool = True) -> Matches:
        image, (window, *_) = first.coarse, second.coarse

        def partners(pixels: np.ndarray) -> np.ndarray:
            return (image.place(pixels) - (window.left, window.top)) / (window.pixel_size, -window.pixel_size)

        columns, rows = np.meshgrid(np.arange(8, image.width, 16), np.arange(8, image.height, 16))
        pixels = np.column_stack([columns.ravel(), rows.ravel()])
        found = partners(pixels)
        x, y = image.width / 2, image.height / 2
        start, end = partners(np.array([[x, y], [x + 1, y]]))
        scale, turn = np.linalg.norm(end - start), np.degrees(np.arctan2(*(end - start)[::-1]))
        wrong = self.random.random(len(pixels)) < 1 / 3
        if not 1 / 1.5 < scale < 1.5 or abs(turn) > 30:
            wrong[:] = True
        wrong |= ((found < 0) | (found > (window.width, window.height))).any(axis=1)
        found[wrong] = self.random.uniform((0, 0), (window.width, window.height), (wrong.sum(), 2))
        return Matches(pixels, found + self.random.normal(0, 0.5 if precise else 3, found.shape), np.ones(len(pixels)))


def placed(rotation: float = 0, units: float = 2, centre: tuple = (0, 0)) -> Callable[[np.ndarray], np.ndarray]:
    """The true place of an image: turned clockwise, `units` metres per pixel."""

    def place(pixels: np.ndarray) -> np.ndarray:
        x, y = (pixels - SIZE / 2).T * units
        cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        return np.column_stack([centre[0] + cos * x - sin * y, centre[1] - sin * x - cos * y])

    return place


def align(truth, view=VIEW, renders=(MapPart,), progress=lambda fraction, message: None):
    """Align the image, and return the worst error at its corners in pixels, and which map was used."""
    aligner = Aligner(Oracle(), np.zeros((64, 64), np.uint8), renders, progress)
    aligner.image, aligner.size = Image(truth), SIZE
    points, reference = aligner.align(view)
    transform = TRANSFORMS[best_kind(points.pixels, points.coordinates, SIZE)](points.pixels, points.coordinates)
    return transform.residuals(CORNERS, truth(CORNERS)).max() / 2, reference


@pytest.mark.parametrize(
    ("rotation", "units"), [(0, 2), (20, 2), (-70, 2), (90, 2.8), (180, 2), (0, 1), (0, 3.8), (-135, 1.2)]
)
def test_finds_images_that_are_turned_and_of_another_size(rotation, units):
    error, _ = align(placed(rotation, units, centre=(300, -200)))
    assert error < 3


@pytest.mark.parametrize("units", [0.5, 8])
def test_if_only_the_centre_is_known_the_size_may_be_far_off(units):
    error, _ = align(placed(0, units), VIEW._replace(centred=True))
    assert error < 3


def test_starts_from_the_expected_rotation():
    attempts = []
    error, _ = align(placed(90), VIEW._replace(rotation=90), progress=lambda _, message: attempts.append(message))
    assert error < 3
    assert len([message for message in attempts if message.startswith("Searching")]) == 1


def test_picks_the_map_that_shows_the_place():
    def elsewhere(window):
        return MapPart(window._replace(left=window.left + 1e6))

    assert align(placed(), renders=(elsewhere, MapPart))[1] == 1


def test_follows_distortions():
    def bent(pixels):
        x, y = (pixels / SIZE).T
        return placed()(pixels) + 60 * np.column_stack([x * y, x * x])

    assert align(bent)[0] < 3


def test_gives_up_if_nothing_matches():
    fractions = []
    with pytest.raises(GeoreferencingError, match="don't match"):
        align(placed(centre=(1e6, 0)), progress=lambda fraction, _: fractions.append(fraction))
    assert fractions == sorted(fractions)
    assert fractions[-1] <= 1


def test_progress_can_stop_it():
    class Stop(Exception):
        pass

    def progress(fraction, message):
        raise Stop

    with pytest.raises(Stop):
        align(placed(), progress=progress)
