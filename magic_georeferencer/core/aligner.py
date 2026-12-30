"""Finding where on the map an image belongs (NumPy only, no QGIS).

The network tolerates a lot, but not everything: about 30 degrees of rotation and a
factor of about 1.5 in scale. So the work is split into three steps:

1. *Search*: match coarsely at several scales and rotations until one of them makes
   sense, i.e. until matches from all over the image agree on one transformation.
2. *Refine*: warp the image onto the map with that transformation and match again.
   Both pictures now look alike, which is where the network is most precise.
3. *Detail*: repeat step 2 for parts of a large image, at a higher resolution.
"""

from collections.abc import Sequence
from typing import Callable, NamedTuple, Optional

import numpy as np

from ..matchanything.network import CELL, STRIDE, Features, Network
from .errors import GeoreferencingError
from .imaging import Pyramid, to_gray
from .robust import best_kind, block_weights, find_similarity, fit_robust
from .transforms import TRANSFORMS, Transform

SIZE = 832  # pixels along the longer side of what the network sees; it was trained at this size
MARGIN = 1.2  # when searching, look at an area this much larger than the expected one
SCALES = (1.0, 0.5, 2.0, 0.7, 1.4)  # of the image, relative to the expected size ...
WIDE_SCALES = (1.0, 0.5, 2.0, 0.25, 4.0)  # ... and if that is only a guess
ROTATIONS = (45, -45, 90, -90, 135, -135, 180)  # degrees, other than the expected one


class Window(NamedTuple):
    """A north-up part of the map with square pixels."""

    left: float
    top: float
    pixel_size: float
    width: int
    height: int

    @classmethod
    def covering(cls, x_min: float, y_min: float, x_max: float, y_max: float, long_side: int) -> "Window":
        """The smallest window around a rectangle whose sides suit the network."""
        pixel_size = max(x_max - x_min, y_max - y_min) / long_side
        width, height = (
            int(np.ceil(length / pixel_size / STRIDE - 1e-6)) * STRIDE for length in (x_max - x_min, y_max - y_min)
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
    """Matched points: image pixels, map coordinates and the network's confidence."""

    pixels: np.ndarray
    coordinates: np.ndarray
    score: np.ndarray

    def where(self, mask: np.ndarray) -> "Points":
        return Points(self.pixels[mask], self.coordinates[mask], self.score[mask])


class Candidate(NamedTuple):
    """A result of the search."""

    support: float  # number of image blocks with matches that agree
    transform: Transform
    reference: int  # index of the map


class Alignment(NamedTuple):
    """A result of refining."""

    support: float
    points: Points
    reference: int


Render = Callable[[Window], np.ndarray]


class Aligner:
    """Aligns one image with one of several maps.

    `renders` are functions that draw a window of a map as uint8 [height, width(, channels)].
    `progress(fraction, message)` is called often; raise an exception from it to stop.
    """

    # Support is the number of image blocks, out of 100, with matches that agree. On real maps
    # and photos, unrelated places reached 5 when searching and 2 after refining. The same
    # place at a wrong rotation can reach 50: street grids look alike from all sides.
    WEAK = 4.0  # search results with less support are ignored
    STRONG = 9.0  # and those with this much are refined before trying anything else
    ACCEPT = 7.0  # support needed after refining ...
    CERTAIN = 60.0  # ... and to do without comparing other rotations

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
        self._attempts = 0
        self._image_features: dict[tuple, Features] = {}
        self._map_features: dict[tuple, Features] = {}

    def align(self, view: View) -> tuple[Points, int]:
        """Matching points from all over the image, and the index of the map they were found on."""
        scales = WIDE_SCALES if view.centred else SCALES
        best = self._search(view, [(0, scale) for scale in scales], eager=True)
        if best is None or best.support < self.CERTAIN:
            for scale in scales[:3]:
                rotated = self._search(view, [(rotation, scale) for rotation in ROTATIONS])
                best = max(filter(None, (best, rotated)), key=lambda result: result.support, default=None)
                if best:
                    break
        if best is None:
            raise GeoreferencingError(
                "The image and the map don't match. Do they show the same place, in roughly the "
                "same size? If so, another reference map may work better."
            )
        return self._add_detail(best.points, best.reference), best.reference

    # --- search ---

    def _search(self, view: View, attempts: list[tuple[float, float]], eager: bool = False) -> Optional[Alignment]:
        """The best result for several rotations and scales, or the first one that holds up if `eager`."""
        candidates: list[Candidate] = []
        self._map_features.clear()
        for rotation, scale in attempts:
            self.progress(
                0.5 * self._attempts / (len(SCALES) + 3 * len(ROTATIONS)),
                f"Searching (rotation {rotation}°, scale {scale:g})",
            )
            self._attempts += 1
            found = [self._try(view, rotation, scale, reference) for reference in range(len(self.renders))]
            candidates += [candidate for candidate in found if candidate and candidate.support >= self.WEAK]
            if eager and any(candidate.support >= self.STRONG for candidate in candidates):
                result = self._refine_best(candidates)
                if result:
                    return result
                candidates = []
        return self._refine_best(candidates)

    def _try(self, view: View, rotation: float, scale: float, reference: int) -> Optional[Candidate]:
        """Match coarsely, assuming that the view is off by a rotation and a scale."""
        rotation += view.rotation
        units = scale * min(view.width / self.image.width, view.height / self.image.height)  # per image pixel
        extent = _rotated_extent(self.size * units, rotation)
        reach = (extent if view.centred else np.maximum(extent, (view.width, view.height))) * MARGIN / 2
        window = Window.covering(view.x - reach[0], view.y - reach[1], view.x + reach[0], view.y + reach[1], SIZE)
        density = round(window.pixel_size / units, 9)
        matrix, width, height = self._rotated_canvas(rotation, density)
        matches = self.network.match(
            self._remember(self._image_features, (rotation, density), lambda: self.image.sample(matrix, width, height)),
            self._remember(self._map_features, (reference, window), lambda: self._draw_map(window, reference)),
            precise=False,
        )
        points = self._collect(matches, matrix, window)
        transform, support = find_similarity(
            points.pixels,
            points.coordinates,
            1.5 * CELL * window.pixel_size,
            block_weights(points.pixels, self.size),
            (0.4 * units, 2.5 * units),
        )
        return Candidate(support, transform, reference) if transform else None

    def _remember(self, cache: dict[tuple, Features], key: tuple, draw: Callable[[], np.ndarray]) -> Features:
        """The features of a picture that several attempts share. The fine ones, most of the data, aren't needed."""
        if key not in cache:
            cache[key] = self.network.features(draw())._replace(quarter=None, half=None)
        return cache[key]

    def _rotated_canvas(self, rotation: float, density: float) -> tuple[np.ndarray, int, int]:
        """The placement and size of a canvas that shows the whole image, rotated clockwise.

        `density` is the number of image pixels per canvas pixel.
        """
        extent = _rotated_extent(self.size / density, rotation)
        canvas = np.maximum(np.round(extent / STRIDE + 0.25), 1).astype(int) * STRIDE
        cos, sin = np.cos(np.radians(rotation)), np.sin(np.radians(rotation))
        linear = density * np.array([[cos, sin], [-sin, cos]])
        return np.column_stack([linear, self.size / 2 - linear @ (canvas / 2)]), int(canvas[0]), int(canvas[1])

    # --- refine ---

    def _refine_best(self, candidates: list[Candidate]) -> Optional[Alignment]:
        best = None
        for candidate in sorted(candidates, reverse=True, key=lambda c: c.support)[:3]:
            result = self._refine(candidate)
            if result and (best is None or result.support > best.support):
                best = result
            if best and best.support >= self.CERTAIN:
                break
        return best

    def _refine(self, candidate: Candidate) -> Optional[Alignment]:
        """Match the whole image again under a rough transformation; None if it doesn't hold up."""
        best, support = None, 0.0
        points = self._rematch(candidate.transform, candidate.reference, "affine", 0.05)
        while points and support < 50:  # a faint match can still get better as the alignment does
            transform = TRANSFORMS["affine"](points.pixels, points.coordinates)
            points = self._rematch(transform, candidate.reference, None, 0.02)
            if points is None or self._support(points) < 1.1 * support:
                break
            support = self._support(points)
            best = Alignment(support, points, candidate.reference)
        return best

    def _rematch(self, transform: Transform, reference: int, kind: Optional[str], tolerance: float) -> Optional[Points]:
        self.progress(0.55, "Refining")
        return self._consistent(
            self._match_region(transform, np.zeros(2), self.size, reference), transform, kind, tolerance
        )

    def _add_detail(self, points: Points, reference: int) -> Points:
        """Replace the matches of a large image by more precise ones."""
        if self.size.max() < 1.5 * SIZE:
            return points
        transform = TRANSFORMS[best_kind(points.pixels, points.coordinates, self.size)](
            points.pixels, points.coordinates
        )
        found = []
        for i, corner in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            self.progress(0.6 + 0.1 * i, f"Matching details ({i + 1}/4)")
            top_left = np.array(corner) * 0.45 * self.size
            found.append(self._match_region(transform, top_left, top_left + 0.55 * self.size, reference))
        finer = self._consistent(Points(*map(np.concatenate, zip(*found))), transform, None, 0.015)
        return finer if finer and self._support(finer) > 0.8 * self._support(points) else points

    def _match_region(
        self, transform: Transform, top_left: np.ndarray, bottom_right: np.ndarray, reference: int
    ) -> Points:
        """Match a rectangle of the image with the part of the map it covers under `transform`."""
        (left, top), (right, bottom) = top_left, bottom_right
        corners = transform(np.array([[left, top], [right, top], [right, bottom], [left, bottom]]))
        window = Window.covering(*corners.min(axis=0), *corners.max(axis=0), SIZE)
        to_map = np.array([[window.pixel_size, 0, window.left], [0, -window.pixel_size, window.top], [0, 0, 1]])
        matrix = (_inverse_near(transform, (top_left + bottom_right) / 2, (right - left) / 4) @ to_map)[:2]
        canvas = self.image.sample(matrix, window.width, window.height)
        matches = self.network.match(
            self.network.features(canvas), self.network.features(self._draw_map(window, reference))
        )
        return self._collect(matches, matrix, window)

    def _consistent(self, points: Points, start: Transform, kind: Optional[str], tolerance: float) -> Optional[Points]:
        """The points that agree on one transformation, provided they are spread over enough of the image.

        `kind` None stands for the most suitable one; `tolerance` is a fraction of the image size.
        """
        if len(points.score) < 10:
            return None
        width, height = self.size
        left, right, top, bottom = start(
            np.array([[0, height / 2], [width, height / 2], [width / 2, 0], [width / 2, height]])
        )
        limit = tolerance * max(np.linalg.norm(right - left), np.linalg.norm(bottom - top))
        if kind is None:
            near = points.where(start.residuals(points.pixels, points.coordinates) < 2 * limit)
            if len(near.score) < 10:
                return None
            kind = best_kind(near.pixels, near.coordinates, self.size)
        _, mask = fit_robust(kind, points.pixels, points.coordinates, limit, start)
        points = points.where(mask)
        return points if self._support(points) >= self.ACCEPT else None

    # --- helpers ---

    def _support(self, points: Points) -> float:
        """The number of image blocks, out of 100, in which there are points."""
        return float(block_weights(points.pixels, self.size).sum())

    def _draw_map(self, window: Window, reference: int) -> np.ndarray:
        return to_gray(self.renders[reference](window))

    def _collect(self, matches, matrix: np.ndarray, window: Window) -> Points:
        """Matches between a canvas and a window as points, without those beyond the edge of the image."""
        pixels = matches.first @ matrix[:, :2].T + matrix[:, 2]
        inside = ((pixels >= 0) & (pixels <= self.size)).all(axis=1)
        return Points(pixels, window.to_map(matches.second), matches.score).where(inside)


def _rotated_extent(size: np.ndarray, rotation: float) -> np.ndarray:
    """Width and height of the box around a rotated rectangle."""
    cos, sin = np.abs(np.round([np.cos(np.radians(rotation)), np.sin(np.radians(rotation))], 9))
    return np.array([[cos, sin], [sin, cos]]) @ size


def _inverse_near(transform: Transform, centre: np.ndarray, step: float) -> np.ndarray:
    """[3, 3] matrix from map to image coordinates that is exact at `centre`."""
    offsets = np.array([[step, 0], [-step, 0], [0, step], [0, -step], [0, 0]])
    east, west, south, north, middle = transform(centre + offsets)
    linear = np.column_stack([east - west, south - north]) / (2 * step)
    inverse = np.linalg.inv(linear)
    return np.vstack([np.column_stack([inverse, centre - inverse @ middle]), [0, 0, 1]])
