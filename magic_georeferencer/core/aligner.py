"""Finding where on the map an image belongs (NumPy only, no QGIS).

The network tolerates a lot, but not everything: about 30 degrees of rotation and a
factor of about 1.5 in scale. So the work is split into three steps:

1. *Search*: match coarsely at several scales and rotations until one of them makes
   sense, i.e. until matches from all over the image agree on one transformation.
2. *Refine*: warp the image onto the map with that transformation and match again.
   Both pictures now look alike, which is where the network is most precise. Of
   several maps, the one that matches more of the image wins.
3. *Detail*: repeat step 2 for parts of a large image, at a higher resolution.
"""

from collections.abc import Sequence
from functools import partial
from itertools import cycle
from typing import Callable, NamedTuple, Optional

import numpy as np

from ..matchanything.network import CELL, STRIDE, Features, Network
from .errors import GeoreferencingError
from .imaging import Pyramid, to_gray
from .robust import are_few, best_kind, block_weights, find_similarity, fit_robust, is_tilted
from .transforms import TRANSFORMS, Transform

SIZE = 832  # pixels along the longer side of what the network sees; it was trained at this size
OTHER_SIZE = 704  # but some images match much better in slightly smaller pictures, ...
SEARCH_SIZE = 1024  # ... and in pictures of a larger area, whole map sheets would be too small to be recognized
MARGIN = 1.2  # when searching, look at an area this much larger than the expected one
SCALES = (1.0, 0.7, 1.4, 2.0, 0.5)  # of the image, relative to the expected size ...
WIDE_SCALES = (1.0, 0.5, 2.0, 0.25, 4.0)  # ... and if that is only a guess
ROTATIONS = (90, -90, 180, 45, -45, 135, -135)  # degrees, other than the expected one; scans often lie on their side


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

    # Support is the number of image blocks, out of 100, with matches that agree. With real maps and photos,
    # the right place had as little as 4.5 when searching, and wrong ones had up to 11. Refining tells them
    # apart: few wrong places got beyond 20, and none beyond 37.
    WEAK = 4.0  # search results with less support are ignored
    STRONG = 9.0  # and those with this much are refined before trying anything else
    ACCEPT = 7.0  # support needed after refining ...
    AGREEMENT = 0.2  # ... also as a part of all blocks with matches, ...
    CERTAIN = 40.0  # ... to do without other sizes and rotations, ...
    GOOD = 80.0  # ... and to do without looking at the same place on other maps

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
        self._features: dict[tuple, Features] = {}  # of pictures that several attempts share

    def align(self, view: View) -> tuple[Points, int]:
        """Matching points from all over the image, and the index of the map they were found on."""
        scales = WIDE_SCALES if view.centred else SCALES
        rounds = [[(0, scale) for scale in scales]]
        rounds += [[(rotation, scale) for rotation in ROTATIONS] for scale in scales[:3]]
        best = None
        for attempts in rounds:
            best = self._search(view, attempts, best)
            if best and best.support >= self.CERTAIN:
                break
        if best is None:
            raise GeoreferencingError(
                "The image and the map don't match. Do they show the same place, in roughly the "
                "same size? If so, another reference map may work better."
            )
        return self._add_detail(best.points, best.reference), best.reference

    # --- search ---

    def _search(
        self, view: View, attempts: list[tuple[float, float]], best: Optional[Alignment]
    ) -> Optional[Alignment]:
        """The best of `best` and the results for several rotations and scales, or the first certain one."""
        candidates: list[Candidate] = []
        self._features.clear()
        for rotation, scale in attempts:
            units = scale * min(view.width / self.image.width, view.height / self.image.height)  # per image pixel
            for window in self._windows(view, rotation, units):
                self._report(f"Searching (rotation {rotation}°, scale {scale:g})")
                candidates += self._try(view.rotation + rotation, units, window)
                if any(candidate.support >= self.STRONG for candidate in candidates):
                    best = self._refine_best(candidates, best)
                    if best and best.support >= self.CERTAIN:
                        return best
                    candidates = []
        return self._refine_best(candidates, best)

    def _windows(self, view: View, rotation: float, units: float) -> list[Window]:
        """Where to look for an image of a certain rotation and size.

        If it is much smaller than the area, it is hard to recognize in a picture of all of it. So there are several,
        which overlap by more than half of the image. With other rotations than the expected one, this would take too
        much time.
        """
        extent = _rotated_extent(self.size * units, view.rotation + rotation)
        expected = _rotated_extent(np.array([view.width, view.height]), view.rotation)
        area = (extent if view.centred else np.maximum(extent, expected)) * MARGIN
        area = np.maximum(area, area.max() / 2)  # long strips can be off by more than their own width
        counts = np.ceil(area / (1.75 * extent)).astype(int) if rotation == 0 else np.array([1, 1])
        size = (area + (counts - 1) * 0.6 * extent) / counts
        corners = [(view.x, view.y) - area / 2 + index * (size - 0.6 * extent) for index in np.ndindex(*counts)]
        return [Window.covering(*corner, *(corner + size), SEARCH_SIZE) for corner in corners]

    def _try(self, rotation: float, units: float, window: Window) -> list[Candidate]:
        """Match a window of each map coarsely with the image, assuming a rotation and a size."""
        density = round(window.pixel_size / units, 9)  # rounded to recognize pictures that were used before
        matrix, width, height = self._rotated_canvas(rotation, density)
        image_features = self._coarse_features((rotation, density), partial(self.image.sample, matrix, width, height))
        candidates = []
        for reference in range(len(self.renders)):
            map_features = self._coarse_features((window, reference), partial(self._draw_map, window, reference))
            points = self._collect(self.network.match(image_features, map_features, precise=False), matrix, window)
            transform, support = find_similarity(
                points.pixels,
                points.coordinates,
                1.5 * CELL * window.pixel_size,
                block_weights(points.pixels, self.size),
                (0.4 * units, 2.5 * units),
            )
            if transform and support >= self.WEAK:
                candidates.append(Candidate(support, transform, reference))
        return candidates

    def _coarse_features(self, key: tuple, draw: Callable[[], np.ndarray]) -> Features:
        """Without the fine ones, which are most of the data and don't matter for the search."""
        if key not in self._features:
            self._features[key] = self.network.features(draw())._replace(quarter=None, half=None)
        return self._features[key]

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

    def _refine_best(self, candidates: list[Candidate], best: Optional[Alignment] = None) -> Optional[Alignment]:
        """The best of `best` and the most promising candidates, which are tried until one is certain."""
        for candidate in sorted(candidates, reverse=True, key=lambda c: c.support)[:3]:
            if best and best.support >= self.CERTAIN:
                break
            result = self._refine(candidate)
            if result and (best is None or result.support > best.support):
                best = self._compare_maps(result)
        return best

    def _compare_maps(self, best: Alignment) -> Alignment:
        """The search may notice a place on one map only, although another one shows more of it."""
        place = self._linear(best.points)
        for reference in range(len(self.renders)):
            if reference != best.reference and best.support < self.GOOD:
                result = self._refine(Candidate(0, place, reference))
                if result and result.support > best.support:
                    best = result
        return best

    def _refine(self, candidate: Candidate) -> Optional[Alignment]:
        """Match the whole image again under a rough transformation; None if it doesn't hold up."""
        points = self._consistent(self._rematch(candidate, OTHER_SIZE), candidate.transform, "affine", 0.05)
        best, sizes, failures = Alignment(0, points, candidate.reference), cycle((SIZE, OTHER_SIZE)), 0
        while best.points and best.support < 50 and failures < 2:  # faint matches get better as the alignment does
            transform = self._linear(best.points)
            matches = self._rematch(candidate._replace(transform=transform), next(sizes))
            points = self._consistent(matches, transform, None, 0.02)
            support = self._support(points) if points else 0.0
            if support > max(1.1 * best.support, self.AGREEMENT * self._support(matches)):
                best, failures = best._replace(support=support, points=points), 0
            else:
                failures += 1
        return best if best.support else None

    def _rematch(self, candidate: Candidate, size: int) -> Points:
        self._report("Refining")
        return self._match_region(candidate.transform, np.zeros(2), self.size, candidate.reference, size)

    def _add_detail(self, points: Points, reference: int) -> Points:
        """Replace the matches of a large image by more precise ones."""
        if self.size.max() < 1.5 * SIZE:
            return points
        kind = best_kind(points.pixels, points.coordinates, self.size)
        transform = TRANSFORMS[kind](points.pixels, points.coordinates)
        found = []
        for i, corner in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            self._report(f"Matching details ({i + 1}/4)")
            top_left = np.array(corner) * 0.45 * self.size
            found.append(self._match_region(transform, top_left, top_left + 0.55 * self.size, reference))
        finer = self._consistent(Points(*map(np.concatenate, zip(*found))), transform, None, 0.015)
        return finer if finer and self._support(finer) > 0.8 * self._support(points) else points

    def _match_region(
        self, transform: Transform, top_left: np.ndarray, bottom_right: np.ndarray, reference: int, size: int = SIZE
    ) -> Points:
        """Match a rectangle of the image with the part of the map it covers under `transform`."""
        (left, top), (right, bottom) = top_left, bottom_right
        corners = transform(np.array([[left, top], [right, top], [right, bottom], [left, bottom]]))
        window = Window.covering(*corners.min(axis=0), *corners.max(axis=0), size)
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
            tilted = points.where(fit_robust("projective", points.pixels, points.coordinates, limit, start)[1])
            # In wrong places, up to a quarter of the matches agree on some perspective by chance.
            if len(tilted.score) > 0.3 * len(points.score) and is_tilted(tilted.pixels, tilted.coordinates, self.size):
                near = tilted  # `start` only fits the middle of such photos
            if len(near.score) < 10:
                return None
            kind = best_kind(near.pixels, near.coordinates, self.size)
        _, mask = fit_robust(kind, points.pixels, points.coordinates, limit, start)
        points = points.where(mask)
        return points if self._support(points) >= self.ACCEPT else None

    # --- helpers ---

    def _report(self, message: str) -> None:
        """Say what comes next. How many steps there will be is unknown, so each one takes a tenth of what is left."""
        self.progress(self._done, message)
        self._done += 0.1 * (1 - self._done)

    def _linear(self, points: Points) -> Transform:
        """How to warp the whole image for matching it again."""
        kind = "similarity" if are_few(points.pixels, self.size) else "affine"
        return TRANSFORMS[kind](points.pixels, points.coordinates)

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
