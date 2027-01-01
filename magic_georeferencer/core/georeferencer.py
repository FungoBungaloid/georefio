"""Georeferencing one image from start to finish.

The panel, the batch dialog and the Processing algorithm all take the same steps:

    match = match_image(image, ...)             # find corresponding points in image and map
    solution = match.write(target, options)     # fit a transformation to them and warp the image

The first one is the slow one. The second can be repeated with other options.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsCsException,
    QgsDistanceArea,
    QgsPointXY,
)

from .aligner import Aligner, Points
from .basemaps import Basemap, matching_crs
from .errors import GeoreferencingError
from .imaging import BACKGROUND, to_gray
from .locations import Location
from .network import Network
from .raster import image_size, read_image, write_georeferenced
from .robust import BLOCKS, best_kind, block_weights, deviation
from .transforms import TRANSFORMS, Projective, Transform

logger = logging.getLogger(__name__)

READ_SIZE = 2048  # pixels; more than the aligner makes use of


class Options(NamedTuple):
    """How to write the result."""

    crs: QgsCoordinateReferenceSystem
    transformation: str = "auto"  # or a key of transforms.TRANSFORMS
    resampling: str = "cubic"  # or another one of raster.RESAMPLING
    compression: str = "lossless"  # or another key of raster.COMPRESSION


@dataclass
class Match:
    """Corresponding points in an image and a map."""

    image: Path
    size: np.ndarray  # width, height in pixels
    points: Points  # in pixels and in coordinates of matching_crs()
    basemap: str
    transform_context: QgsCoordinateTransformContext
    certain: bool  # if not, there may be a better place

    def write(
        self, target: Path, options: Options, progress: Callable[[float], None] = lambda fraction: None
    ) -> "Solution":
        """Write a georeferenced copy of the image."""
        solution = self.solve(options.crs, options.transformation)
        wkt = options.crs.toWkt(QgsCoordinateReferenceSystem.WktVariant.WKT_PREFERRED_GDAL)
        write_georeferenced(
            self.image, target, solution.transform, wkt, options.resampling, options.compression, progress
        )
        logger.info("Wrote %s. %s", target, solution.describe())
        return solution

    def solve(self, crs: QgsCoordinateReferenceSystem, kind: str = "auto") -> "Solution":
        """Fit a transformation: "auto" stands for the most suitable one."""
        pixels, coordinates = self.points.pixels, self._coordinates_in(crs)
        # Shapes are only right in metres on the ground. A degree of longitude is shorter than one of latitude, and
        # Web Mercator, too, stretches one direction slightly.
        metres = self._metres_per_unit(crs, coordinates)
        on_ground = coordinates * metres
        if kind == "auto":
            kind = best_kind(pixels, on_ground, self.size)
        distance = deviation(kind, pixels, on_ground, self.size)
        if np.isinf(distance):
            raise GeoreferencingError("There are too few matches for this transformation. Please choose another one.")
        transform = TRANSFORMS[kind](pixels, on_ground)
        if isinstance(transform, Projective) and transform.reaches_horizon(self.size):
            raise GeoreferencingError(
                "The image seems to be a photo that shows the horizon, or nearly so. Please crop it, or choose "
                "another transformation."
            )
        centre, right, down = transform(self.size / 2 + [[0, 0], [1, 0], [0, 1]])
        pixel_size = np.sqrt(np.prod(np.linalg.norm([right, down] - centre, axis=1)))
        return Solution(
            self,
            crs,
            coordinates,
            transform.scaled(1 / metres),
            coverage=float(block_weights(pixels, self.size).sum() / BLOCKS**2),
            deviation=float(distance / pixel_size),
            pixel_size=float(pixel_size),
        )

    def _coordinates_in(self, crs: QgsCoordinateReferenceSystem) -> np.ndarray:
        to_crs = QgsCoordinateTransform(matching_crs(), crs, self.transform_context)
        try:
            points = [to_crs.transform(x, y) for x, y in self.points.coordinates.tolist()]
        except QgsCsException:
            points = []
        coordinates = np.array([(point.x(), point.y()) for point in points])
        if len(points) == 0 or not np.isfinite(coordinates).all():
            raise GeoreferencingError(f"The coordinate system {crs.userFriendlyIdentifier()} doesn't cover this place.")
        return coordinates

    def _metres_per_unit(self, crs: QgsCoordinateReferenceSystem, coordinates: np.ndarray) -> np.ndarray:
        """How long a unit along x and along y is on the ground, in the middle of these coordinates."""
        ruler = QgsDistanceArea()
        ruler.setSourceCrs(crs, self.transform_context)
        ruler.setEllipsoid(crs.ellipsoidAcronym())
        centre, step = coordinates.mean(axis=0), np.ptp(coordinates, axis=0) / 100
        ends = [(QgsPointXY(*(centre - half)), QgsPointXY(*(centre + half))) for half in np.diag(step / 2)]
        return np.array([ruler.measureLine(start, end) for start, end in ends]) / step


@dataclass
class Solution:
    """A transformation from image to map, and how far to trust it."""

    match: Match
    crs: QgsCoordinateReferenceSystem
    coordinates: np.ndarray  # of the matched points, in `crs`
    transform: Transform
    coverage: float  # part of the image (0-1) with matches that agree with the transformation
    deviation: float  # typical distance between image and map after the transformation, in image pixels
    pixel_size: float  # metres on the ground, at the centre of the image

    RELIABLE_COVERAGE = 0.7  # in tests, no wrong result got beyond 66%

    @property
    def reliable(self) -> bool:
        return self.match.certain and self.coverage >= self.RELIABLE_COVERAGE

    def describe(self) -> str:
        return (
            f"{self.coverage:.0%} of the image matches {self.match.basemap}. Average deviation: "
            f"{_metres(self.deviation * self.pixel_size)} ({self.deviation:.1f} pixels). "
            f"Transformation: {self.transform.label}."
        )

    def corners(self) -> list[QgsPointXY]:
        """Where the top left, top right, bottom right and bottom left corner of the image are on the map."""
        return [
            QgsPointXY(x, y) for x, y in self.transform(self.match.size * [[0, 0], [1, 0], [1, 1], [0, 1]]).tolist()
        ]

    def control_points(self) -> tuple[np.ndarray, np.ndarray]:
        """The average of the matches in each block of the image, in pixels and in map coordinates."""
        pixels = self.match.points.pixels
        block = np.floor(pixels / self.match.size * BLOCKS) @ [1, BLOCKS + 1]
        groups = [block == number for number in np.unique(block)]
        pixels, coordinates = (
            np.array([points[group].mean(axis=0) for group in groups]) for points in (pixels, self.coordinates)
        )
        return pixels, coordinates

    def write_points(self, target: Path) -> None:
        """Save control points that can be loaded, and corrected, in the Georeferencer of QGIS."""
        wkt = self.crs.toWkt(QgsCoordinateReferenceSystem.WktVariant.WKT_PREFERRED)
        lines = [f"#CRS: {wkt}", "mapX,mapY,sourceX,sourceY,enable,dX,dY,residual"]
        # The Georeferencer sees the image as a layer below the x axis, hence the minus.
        lines += [
            f"{x!r},{y!r},{column!r},{-row!r},1,0,0,0"
            for (column, row), (x, y) in zip(*(points.tolist() for points in self.control_points()))
        ]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def match_image(
    image: Path,
    location: Location,
    basemaps: Sequence[Basemap],
    network: Network,
    progress: Callable[[float, str], None] = lambda fraction, message: None,
) -> Match:
    """Find an image near a location on one of several basemaps."""
    progress(0, "Reading the image")
    size = np.array(image_size(image))
    pixels = read_image(image, READ_SIZE)
    gray = to_gray(pixels)
    gray[pixels[..., 3] == 0] = BACKGROUND
    progress(0, "Loading the map")
    suitable = [basemap for basemap in basemaps if basemap.kind == location.reference] or basemaps
    # If a server can't be reached, the other map will do. Trying again and again would take forever.
    visible = [basemap for basemap in suitable if not basemap.is_empty(location.view)]
    if not visible:
        raise GeoreferencingError(
            "The reference map is empty here. Does it cover this place? Online maps also need an internet connection."
        )
    names = " or ".join(basemap.name for basemap in visible)
    logger.info("Matching %s (%d x %d pixels) with %s: %s", image, *size, names, location)
    result = Aligner(network, gray, [basemap.render for basemap in visible], progress).align(location.view)
    basemap = visible[result.reference]
    return Match(
        image,
        size,
        result.points._replace(pixels=result.points.pixels * size / gray.shape[::-1]),
        basemap.name,
        basemap.transform_context,
        result.certain,
    )


def _metres(length: float) -> str:
    return f"{length / 1000:.1f} km" if length >= 1000 else f"{length:.0f} m" if length >= 10 else f"{length:.1f} m"
