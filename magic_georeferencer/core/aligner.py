"""Finding where on the map an image belongs (NumPy only, no QGIS).

The network describes what it sees in each cell of 8 x 8 pixels. The cells of the image are laid over those of the
map, and shifted until both agree best, see ``correlation.py``:

1. *Search*: small pictures of the whole image, turned and scaled in many ways, are shifted over the map until one
   stands out somewhere.
2. *Refine*: the image is laid over the map there, and its parts are shifted by a few cells each. If enough of them
   agree on one transformation, it belongs there. Then the same is done with a large picture, which is more precise.
   If few parts of that agree, the search goes on, and the best place wins.
"""

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple, Optional, Union

import numpy as np

from .correlation import Maps, distinctive, shift_parts, sum_around
from .errors import GeoreferencingError
from .imaging import Pyramid, to_gray
from .network import CELL, Network
from .robust import are_few, fit_robust, is_tilted
from .transforms import TRANSFORMS, Transform

# Pictures of the image have the area of a square with this side, in pixels: when searching, when checking a place, and
# in the end. Small images aren't enlarged that much then.
SEARCH_SIZE, CHECK_SIZE, FINAL_SIZE, ENLARGED = 300, 448, 1500, 1.5
LARGEST = 1600**2  # pixels that the network sees at once; it needs a gigabyte of memory for them
NARROWEST = 30  # times as long as wide; narrower strips consist of edges only
MARGIN = 1.2  # the map shows an area that is larger than the expected one by this factor when searching
# Searching goes through all these, in the order of how likely they are. Rotations come in three groups: nearly as
# expected, nearly upright or upside down, and all others.
ROTATIONS = (
    (0, -7.5, 7.5, -15, 15),
    tuple(turn + more for turn in (180, 90, -90) for more in (0, -7.5, 7.5, -15, 15)),
    tuple(turn + more for turn in (0, 180, 90, -90) for more in (-37.5, -30, -22.5, 22.5, 30, 37.5, 45)),
)
ZOOMS, WIDE_ZOOMS = (  # of the map; the wide range is for images whose size is only a guess
    tuple(2 ** (step / 3) for step in sorted(range(-steps, steps + 1), key=abs)) for steps in (3, 6)
)
SIZES = tuple(2 ** (step / 12) for step in (-0.5, 0.5, -1.5, 1.5))  # of the image on each of them
CLEAR_PLACE = 7  # places that stand out this much are checked before searching on
AGREEMENT = 8, 15, 3  # needed at each look at a place, at the last one, and with the large picture
CERTAIN = 6  # agreement with the large picture that ends the search; a regular grid of streets can reach 4.5 elsewhere
LOOKS = 8  # at most; two are usually enough
NEARLY_ALL = 0.8  # of the parts
TILT = 0.2  # by how much smaller things look at the top of a typical photo taken at an angle than in the middle
REACH = 4  # cells by which parts of the image are shifted at most
CLEAR_PART = 12  # those that stand out less don't count: in many places, they fit by chance
TOLERANCE = 2  # cells by which they may differ from a common transformation
EDGE = 2.5  # cells; closer to the edge of an image or a map, the network also sees what is beyond it


class Window(NamedTuple):
    """A north-up part of the map with square pixels."""

    left: float
    top: float
    pixel_size: float
    width: int
    height: int

    @classmethod
    def covering(cls, x_min: float, y_min: float, x_max: float, y_max: float, pixel_size: float) -> "Window":
        """The smallest window around a rectangle that consists of whole cells."""
        width, height = (
            int(np.ceil(length / pixel_size / CELL - 1e-6)) * CELL for length in (x_max - x_min, y_max - y_min)
        )
        return cls(
            (x_min + x_max - width * pixel_size) / 2,
            (y_min + y_max + height * pixel_size) / 2,
            pixel_size,
            width,
            height,
        )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """x_min, y_min, x_max, y_max"""
        return (self.left, self.top - self.height * self.pixel_size, self.left + self.width * self.pixel_size, self.top)

    def to_map(self, pixels: np.ndarray) -> np.ndarray:
        return np.array([self.left, self.top]) + pixels * (self.pixel_size, -self.pixel_size)


class View(NamedTuple):
    """Where the image is expected: it should roughly fill this rectangle."""

    x: float  # centre, in map coordinates
    y: float
    width: float  # in map units, before rotation
    height: float
    rotation: float = 0.0  # degrees, clockwise
    centred: bool = False  # whether the centre is known better than the size


class Points(NamedTuple):
    """Matched points: image pixels, map coordinates, and how clear each match is."""

    pixels: np.ndarray
    coordinates: np.ndarray
    score: np.ndarray

    def where(self, mask: Union[np.ndarray, slice]) -> "Points":
        return Points(self.pixels[mask], self.coordinates[mask], self.score[mask])


class Place(NamedTuple):
    """Where the image may belong."""

    clarity: float  # by how many standard deviations it stands out from all others
    transform: Transform


class Scene(NamedTuple):
    """What the network sees in a part of the image and on the maps below it."""

    picture: np.ndarray  # a description of each cell
    inside: np.ndarray  # which cells show the image
    positions: np.ndarray  # of their centres in the image
    window: Window
    maps: list[np.ndarray]


class Fit(NamedTuple):
    """How well the image fits somewhere."""

    agreement: float
    share: float  # of the parts that agree
    transform: Transform  # where they say that the image belongs
    scene: Scene


class Result(NamedTuple):
    """Where the image belongs."""

    points: Points  # from all over the image
    reference: int  # index of the map they were found on
    agreement: float

    @property
    def certain(self) -> bool:
        """If not, there may be a better place."""
        return self.agreement >= CERTAIN


Render = Callable[[Window], np.ndarray]


class Aligner:
    """Aligns one image with one of several maps.

    `renders` are functions that draw a window of a map as uint8 [height, width(, red green blue opacity)].
    `progress(fraction, message)` is called often; raise an exception from it to stop.
    """

    def __init__(
        self,
        network: Network,
        image: np.ndarray,
        renders: Sequence[Render],
        progress: Callable[[float, str], None] = lambda fraction, message: None,
    ):
        self.network = network
        self.image = Pyramid(to_gray(image))
        self.size = np.array([self.image.width, self.image.height])
        self.renders = renders
        self.progress = progress
        self._done = 0.0
        self._pictures: dict[tuple, tuple] = {}  # what the network sees in the turned image

    def align(self, view: View) -> Result:
        """Find the place of the image."""
        if self.size.max() > NARROWEST * self.size.min():
            raise GeoreferencingError("The image is too narrow.")
        results = []
        for place in self._search(view):
            result = self._refine(place.transform)
            if result:
                results.append(result)
                if result.certain:
                    break
        if not results:
            raise GeoreferencingError(
                "The image and the map don't match. Do they show the same place, in roughly the "
                "same size? If so, another reference map may work better."
            )
        return max(results, key=lambda result: result.agreement)

    # --- search ---

    def _search(self, view: View) -> Iterator[Place]:
        """Places that stand out, as soon as they are found, and then the best others."""
        places: list[Place] = []
        tried: list[np.ndarray] = []

        def best(number: int, least: float) -> Iterator[Place]:
            while places and number > 0 and places[0].clarity >= least:
                place = places.pop(0)
                if self._is_new(place, tried):
                    yield place
                    number -= 1

        for rotations in ROTATIONS:
            self._pictures.clear()
            for zoom in WIDE_ZOOMS if view.centred else ZOOMS:
                self._report(f"Searching (size {zoom:.0%})")
                places = sorted([*places, *self._places(view, zoom, rotations)], reverse=True, key=lambda p: p.clarity)
                yield from best(100, CLEAR_PLACE)
            yield from best(4, 0)
        yield from best(6, 0)

    def _is_new(self, place: Place, tried: list[np.ndarray]) -> bool:
        """Whether nearly the same place hasn't been tried yet; adds it."""
        corners = place.transform(self.size * [[0, 0], [1, 0], [1, 1], [0, 1]])
        apart = 0.1 * np.linalg.norm(corners[2] - corners[0])
        if any(np.linalg.norm(corners - others, axis=1).max() < apart for others in tried):
            return False
        tried.append(corners)
        return True

    def _places(self, view: View, zoom: float, rotations: Sequence[float]) -> list[Place]:
        """Where the image fits best with each of these rotations, if it is about this much larger than expected."""
        density = np.sqrt(self.size.prod()) / SEARCH_SIZE  # image pixels per pixel of its picture
        pixel_size = zoom * density * min(view.width / self.size[0], view.height / self.size[1])
        largest = zoom * max(SIZES)
        area = max(view.width, view.height) * MARGIN * (largest if view.centred else max(largest, 1))
        area = min(area, np.sqrt(LARGEST) * pixel_size)  # only matters for strips
        centre = np.array([view.x, view.y])
        window = Window.covering(*(centre - area / 2), *(centre + area / 2), pixel_size)
        pictures = [
            self._turned_picture(view.rotation + rotation, density / size) for rotation in rotations for size in SIZES
        ]
        return self._locate(window, pictures)

    def _locate(self, window: Window, pictures: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[Place]:
        """Where each of these pictures of the image fits best in a part of the map."""
        # Pictures are hard to find if their cells lie between those of the map. So look at it twice, half a cell apart.
        half = CELL // 2
        larger = window._replace(width=window.width + half, height=window.height + half)
        drawn = [render(larger) for render in self.renders]
        layouts = [
            [self._see_map(pixels[part, part]) for pixels in drawn] for part in (slice(-half), slice(half, None))
        ]
        maps = Maps(layouts, max(max(inside.shape) for _, inside, _ in pictures))

        def locate(picture: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[Place]:
            cells, inside, positions = picture
            corners = np.array([(0.5, 0.5), np.array(inside.shape[::-1]) - 0.5])  # the first and the last cell
            return [
                Place(
                    clarity,
                    TRANSFORMS["similarity"](
                        positions[[0, -1], [0, -1]], window.to_map((corners + shift) * CELL + layout * half)
                    ),
                )
                for layout, (clarity, shift) in enumerate(maps.find(cells.astype(np.float32), inside))
            ]

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            return [place for places in pool.map(locate, pictures) for place in places]

    def _turned_picture(self, rotation: float, density: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the network sees in the turned image, and where its cells are in the image."""
        key = rotation, density
        if key not in self._pictures:
            cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
            turn = density * np.array([[cos, -sin], [sin, cos]])
            extent = np.abs(np.linalg.inv(turn).round(9)).T @ self.size
            width, height = (int(n) for n in np.ceil(extent / CELL) * CELL)
            pixels = (_grid(width, height) - np.array([width, height]) / 2) @ turn + self.size / 2
            cells, inside, positions = self._see_image(pixels)
            self._pictures[key] = cells.astype(np.float16), inside, positions
        return self._pictures[key]

    # --- refine ---

    def _refine(self, transform: Transform) -> Optional[Result]:
        """Matching points from all over the image, unless it doesn't belong there."""
        each, last, final = AGREEMENT
        fit = self._look(transform)
        if fit.agreement >= each and fit.share < NEARLY_ALL:
            fit = max(fit, self._look(self._tilted(fit.transform)), key=lambda fit: fit.agreement)
        if fit.agreement < last:
            return None
        transform, scene = fit.transform, fit.scene
        found = [self._agreeing(self._shift_parts(scene, below), transform, scene.window) for below in scene.maps]
        reference = max(range(len(found)), key=lambda index: found[index].score.sum())
        self._report("Matching details")
        size = min(FINAL_SIZE, max(ENLARGED * np.sqrt(self.size.prod()), CHECK_SIZE))
        scene = self._see(transform, size, [reference])
        points = self._shift_parts(scene, scene.maps[0])
        agreeing = self._agreeing(points, transform, scene.window)
        agreement = _agreement(agreeing, points)
        return Result(agreeing, reference, agreement) if agreement >= final else None

    def _look(self, transform: Transform) -> Fit:
        """Look at a place as long as that helps: the better the image lies there, the more parts of it agree."""
        agreements = [0.0, 0.0]
        for look in range(LOOKS):
            self._report("Refining")
            scene = self._see(transform, CHECK_SIZE)
            points = self._shift_parts(scene, sum(scene.maps) / np.sqrt(len(scene.maps)))  # all maps at once
            agreeing = self._agreeing(points, transform, scene.window)
            agreements.append(_agreement(agreeing, points))
            share = len(agreeing.score) / max(len(points.score), 1)
            if agreements[-1] < AGREEMENT[0]:
                break
            transform = self._linear(agreeing)
            if (look > 0 and share > NEARLY_ALL) or agreements[-1] < 1.05 * agreements[-3]:
                break
        return Fit(agreements[-1], share, transform, scene)

    def _tilted(self, transform: Transform) -> Transform:
        """As if the image were a photo taken at an angle: what it shows at the top is farther away.

        Otherwise, only the middle of such photos fits, and says too little about the rest.
        """
        corners = self.size * [[0, 0], [1, 0], [1, 1], [0, 1]]
        middle = self.size / 2
        distance = np.array([[1 - TILT], [1 - TILT], [1 + TILT], [1 + TILT]])
        return TRANSFORMS["projective"](corners, transform(middle + (corners - middle) / distance))

    def _see(self, transform: Transform, size: float, references: Optional[Sequence[int]] = None) -> Scene:
        """Lay the image over the maps as `transform` says, and look at it."""
        corners = self.size * [[0, 0], [1, 0], [1, 1], [0, 1]]
        there = transform(corners)
        extent = np.ptp(there, axis=0)
        pixel_size = np.sqrt(max(_area(there) / size**2, extent.prod() / LARGEST))
        window = Window.covering(*there.min(axis=0), *there.max(axis=0), pixel_size)
        to_image = TRANSFORMS["projective"](there, corners)
        pixels = to_image(window.to_map(_grid(window.width, window.height))).reshape(window.height, window.width, 2)
        renders = self.renders if references is None else [self.renders[index] for index in references]
        return Scene(*self._see_image(pixels), window, [self._see_map(render(window)) for render in renders])

    def _shift_parts(self, scene: Scene, below: np.ndarray) -> Points:
        """Where parts of the image fit best on the map, near the place where they are."""
        centres, shifted, clarity = shift_parts(scene.picture, scene.inside, below, REACH)
        column, row = centres.astype(int).T
        return Points(scene.positions[row, column], scene.window.to_map(shifted * CELL), clarity)

    def _agreeing(self, points: Points, start: Transform, window: Window) -> Points:
        """The points that agree on one transformation."""
        points = points.where(points.score >= CLEAR_PART)
        if len(points.score) < 10:
            return points.where(slice(0))
        cell = CELL * window.pixel_size
        kind = "projective" if start.kind == "projective" else "affine"
        transform, mask = fit_robust(kind, points.pixels, points.coordinates, REACH * cell, start)
        rough = points.where(mask)
        if mask.any() and is_tilted(rough.pixels, rough.coordinates, self.size):
            kind = "projective"
        _, mask = fit_robust(kind, points.pixels, points.coordinates, TOLERANCE * cell, transform)
        return points.where(mask)

    # --- helpers ---

    def _report(self, message: str) -> None:
        """Say what comes next. How many steps there will be is unknown, so each one takes a tenth of what is left."""
        self.progress(self._done, message)
        self._done += 0.1 * (1 - self._done)

    def _linear(self, points: Points) -> Transform:
        """How to warp the whole image for matching it again."""
        kind = "similarity" if are_few(points.pixels, self.size) else "affine"
        kind = "projective" if is_tilted(points.pixels, points.coordinates, self.size) else kind
        return TRANSFORMS[kind](points.pixels, points.coordinates)

    def _see_map(self, pixels: np.ndarray) -> np.ndarray:
        """What the network sees on a map. Where it ends, nothing counts: that looks like the edge of a sheet."""
        return distinctive(self.network.describe(to_gray(pixels)), _on_map(pixels))

    def _see_image(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What the network sees in a picture of the image, which cells show the image, and where they are in it.

        `pixels` [height, width, 2] are the positions of its pixels in the image.
        """
        half = CELL // 2  # the centre of a cell is between two pixels
        positions = (pixels[half - 1 :: CELL, half - 1 :: CELL] + pixels[half::CELL, half::CELL]) / 2
        margin = EDGE * np.linalg.norm(positions[0, 1] - positions[0, 0])
        inside = ((positions >= margin) & (positions <= self.size - margin)).all(axis=-1)
        return distinctive(self.network.describe(self.image.sample(pixels)), inside), inside, positions


def _agreement(agreeing: Points, points: Points) -> float:
    """How clear the agreeing points are, averaged over all points."""
    return agreeing.score.sum() / max(len(points.score), 1)


def _on_map(pixels: np.ndarray) -> np.ndarray:
    """Which cells of a drawn map are not beyond its end, or close to it."""
    rows, columns = (side // CELL for side in pixels.shape[:2])
    within = np.ones((rows, columns), bool)
    if pixels.ndim == 3:
        drawn = pixels[..., 3].reshape(rows, CELL, columns, CELL).any(axis=(1, 3))
        for axis in 0, 1:  # a map can have gaps, but there has to be something on all four sides
            before = np.logical_or.accumulate(drawn, axis)
            after = np.flip(np.logical_or.accumulate(np.flip(drawn, axis), axis), axis)
            within &= before & after
    return sum_around(~within[None], int(np.ceil(EDGE)))[0] == 0


def _grid(width: int, height: int) -> np.ndarray:
    """The centres of pixels or cells [height, width, 2] as x and y from the outer corner of the top left one."""
    return np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1) + 0.5


def _area(corners: np.ndarray) -> float:
    """The area of a quadrangle."""
    diagonals = corners[2] - corners[0], corners[3] - corners[1]
    return abs(np.linalg.det(diagonals)) / 2
