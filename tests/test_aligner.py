"""The search for the place of an image, with a stand-in for the network that knows all the answers."""

from functools import partial
from typing import Callable, NamedTuple, Optional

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


Place = Callable[[np.ndarray], np.ndarray]  # from pixels of the image to the map
ANY = (0, np.inf)


class ImagePart(NamedTuple):
    """Instead of a picture: which pixels of the image it shows, and where they belong."""

    pixels: Callable[[np.ndarray], np.ndarray]
    truth: Place
    width: int
    height: int
    drawn: float  # width of the whole image in this picture
    legible: tuple[float, float]  # the least and the greatest width at which something can be recognized
    ndim = 2


class MapPart(NamedTuple):
    window: Window
    rough: float = 2 / 3  # how many matches are right when searching ...
    precise: float = 2 / 3  # ... and when refining
    empty: bool = False  # except for a road through the middle of the image
    seems: Optional[Place] = None  # where the image seems to be, if that is not the truth
    ndim = 2


class Image:
    """Takes the place of a Pyramid."""

    def __init__(self, truth: Place, legible: tuple[float, float], size: np.ndarray):
        self.truth, self.legible, (self.width, self.height) = truth, legible, size

    def sample(self, matrix: np.ndarray, width: int, height: int) -> ImagePart:
        drawn = self.width / np.linalg.norm(matrix[:, 0])
        return ImagePart(
            lambda pixels: pixels @ matrix[:, :2].T + matrix[:, 2], self.truth, width, height, drawn, self.legible
        )


class Oracle:
    """Takes the place of the network. It knows the truth, but tells it only if the two pictures are turned and
    scaled similarly, and even then not always."""

    def __init__(self):
        self.random = np.random.default_rng(0)

    def features(self, picture) -> Features:
        return Features(picture, None, None)

    def match(self, first: Features, second: Features, precise: bool = True) -> Matches:
        image, (window, rough, exact, empty, seems) = first.coarse, second.coarse

        def partners(pixels: np.ndarray) -> np.ndarray:
            coordinates = (seems or image.truth)(image.pixels(pixels))
            return (coordinates - (window.left, window.top)) / (window.pixel_size, -window.pixel_size)

        columns, rows = np.meshgrid(np.arange(8, image.width, 16), np.arange(8, image.height, 16))
        pixels = np.column_stack([columns.ravel(), rows.ravel()])
        if empty:
            pixels = pixels[pixels[:, 1] == 8 + image.height // 32 * 16]
        found = partners(pixels)
        x, y = image.width / 2, image.height / 2
        start, end = partners(np.array([[x, y], [x + 1, y]]))
        scale, turn = np.linalg.norm(end - start), np.degrees(np.arctan2(*(end - start)[::-1]))
        wrong = self.random.random(len(pixels)) > (exact if precise else rough)
        least, greatest = image.legible
        legible = least <= image.drawn * min(scale, 1) and image.drawn <= greatest  # here and on the map
        if not 1 / 1.5 < scale < 1.5 or abs(turn) > 30 or not legible:
            wrong[:] = True
        wrong |= ((found < 0) | (found > (window.width, window.height))).any(axis=1)
        found[wrong] = self.random.uniform((0, 0), (window.width, window.height), (wrong.sum(), 2))
        return Matches(pixels, found + self.random.normal(0, 0.5 if precise else 3, found.shape), np.ones(len(pixels)))


def placed(rotation: float = 0, units: float = 2, centre: tuple = (0, 0), size: np.ndarray = SIZE) -> Place:
    """The true place of an image: turned clockwise, `units` metres per pixel."""

    def place(pixels: np.ndarray) -> np.ndarray:
        x, y = (pixels - size / 2).T * units
        cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        return np.column_stack([centre[0] + cos * x - sin * y, centre[1] - sin * x - cos * y])

    return place


def align(
    truth,
    view=VIEW,
    renders=(MapPart,),
    progress=lambda fraction, message: None,
    corners=CORNERS,
    legible=ANY,
    size=SIZE,
):
    """Align the image, and return the worst error at its corners in units of two metres, and which map was used."""
    aligner = Aligner(Oracle(), np.zeros((64, 64), np.uint8), renders, progress)
    aligner.image, aligner.size = Image(truth, legible, size), size
    points, reference = aligner.align(view)
    transform = TRANSFORMS[best_kind(points.pixels, points.coordinates, size)](points.pixels, points.coordinates)
    return transform.residuals(corners, truth(corners)).max() / 2, reference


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


@pytest.mark.parametrize(
    ("view", "units", "centre"), [(VIEW, 0.9, (600, -400)), (VIEW._replace(width=5400), 2, (-1400, 0))]
)
def test_small_images_in_large_areas(view, units, centre):
    """In a picture of the whole area, this image would have less than 450 pixels."""
    error, _ = align(placed(0, units, centre), view, legible=(500, np.inf))
    assert error < 3


def test_strip_beside_its_expected_place():
    strip = np.array([1200, 200])
    truth = placed(centre=(0, 650), size=strip)
    error, _ = align(truth, View(0, 0, 2400, 400), size=strip, corners=strip * CORNERS / SIZE)
    assert error < 3


def test_some_images_are_only_recognized_in_smaller_pictures():
    error, _ = align(placed(0, 1.5), legible=(0, 750))
    assert error < 3


def test_starts_from_the_expected_rotation():
    attempts = []
    error, _ = align(placed(90), VIEW._replace(rotation=90), progress=lambda _, message: attempts.append(message))
    assert error < 3
    assert len([message for message in attempts if message.startswith("Searching")]) == 1


def test_stops_as_soon_as_a_rotation_is_right():
    attempts = []
    error, _ = align(placed(90), progress=lambda _, message: attempts.append(message))
    assert error < 3
    assert [message for message in attempts if "Searching" in message][-1] == "Searching (rotation 90°, scale 1)"


def test_picks_the_map_that_shows_the_place():
    def elsewhere(window):
        return MapPart(window._replace(left=window.left + 1e6))

    assert align(placed(), renders=(elsewhere, MapPart))[1] == 1


@pytest.mark.parametrize(("truth", "centred"), [(placed(90, 1), False), (placed(0, 8), True)])
def test_goes_on_until_it_is_certain(truth, centred):
    """One of the maps has a similar road where the image is expected."""
    similar = partial(MapPart, rough=1, empty=True, seems=placed())
    error, reference = align(truth, VIEW._replace(centred=centred), (similar, MapPart))
    assert error < 3
    assert reference == 1


def test_picks_the_map_that_matches_more_of_the_image():
    """Both show the place, but the search notices it only on the other one. Then it is certain, and stops."""
    attempts = []
    deceptive, better = partial(MapPart, precise=0.015), partial(MapPart, rough=0)
    _, reference = align(placed(), renders=(deceptive, better), progress=lambda _, message: attempts.append(message))
    assert reference == 1
    assert len([message for message in attempts if message.startswith("Searching")]) == 1


def test_follows_distortions():
    def bent(pixels):
        x, y = (pixels / SIZE).T
        return placed()(pixels) + 60 * np.column_stack([x * y, x * x])

    assert align(bent)[0] < 3


def test_large_images_are_matched_in_parts():
    """This is more precise. If they were matched only as a whole, the error would be 0.1."""
    error, _ = align(lambda pixels: placed()(pixels / 5), size=5 * SIZE, corners=5 * CORNERS)
    assert error < 0.05


def test_photo_of_a_map_on_a_table():
    def photographed(pixels):
        x, y = (pixels / SIZE - 0.5).T
        coordinates = placed()(pixels) / (1 + 0.3 * y + 0.1 * x)[:, None]
        coordinates[(np.abs(x) > 0.36) | (np.abs(y) > 0.36)] = 1e6  # there is the table
        return coordinates

    assert align(photographed, corners=0.7 * CORNERS + 0.15 * SIZE)[0] < 5


def test_a_single_road_is_enough():
    """Although it doesn't tell how high the image is."""
    assert align(placed(), renders=[partial(MapPart, empty=True)])[0] < 3


def test_gives_up_if_nothing_matches():
    with pytest.raises(GeoreferencingError, match="don't match"):
        align(placed(centre=(1e6, 0)))


def test_matches_that_agree_by_chance_are_not_enough():
    """Some always do, even if none is right."""
    steps = []
    with pytest.raises(GeoreferencingError, match="don't match"):
        align(placed(), renders=[partial(MapPart, precise=0)], progress=lambda *step: steps.append(step))
    assert "Refining" in [message for _, message in steps]
    assert steps == sorted(steps, key=lambda step: step[0])  # no progress is lost
    assert 0.5 < steps[-1][0] < 1


def test_progress_can_stop_it():
    class Stop(Exception):
        pass

    def progress(fraction, message):
        raise Stop

    with pytest.raises(Stop):
        align(placed(), progress=progress)
