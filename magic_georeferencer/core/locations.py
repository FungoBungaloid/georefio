"""Finding out roughly where an image belongs, from what comes with it.

In this order of trust: a table or layer that lists the images, georeferencing the image
already has, and the GPS position of a photo. What is known this way only has to be good
enough for the search in ``aligner.py`` to start from.
"""

import math
import re
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple, Optional

import numpy as np
from osgeo import gdal
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsCsException,
    QgsExifTools,
    QgsPointXY,
    QgsProviderRegistry,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QDateTime, Qt

from .aligner import View
from .basemaps import matching_crs
from .errors import GeoreferencingError
from .raster import image_size, open_raster

DEFAULT_WIDTH = 1000.0  # metres that an image is assumed to cover if only its position is known

# Columns of tables, in lower case
LONGITUDE = ("lon", "lng", "long", "longitude", "x", "gps_lon", "center_lon")
LATITUDE = ("lat", "latitude", "y", "gps_lat", "center_lat")
WIDTH = ("width_m", "extent_m", "footprint_m", "coverage_m", "width", "extent")
ROTATION = ("rotation", "heading", "yaw", "bearing", "azimuth")


class Location(NamedTuple):
    """Where an image probably is."""

    view: View
    source: str  # how we know, in words
    reference: Optional[str] = None  # the kind of map to match it with ("map" or "imagery"), if that is clear


# --- from places to views ---


def view_from_corners(corners: Sequence[QgsPointXY], crs: QgsCoordinateReferenceSystem) -> Optional[View]:
    """Where to look for an image with corners near these points: top left, top right, bottom right, bottom left."""
    to_map = _transform(crs, matching_crs())
    try:
        points = [to_map.transform(corner) for corner in corners]
    except QgsCsException:
        return None
    top_left, top_right, bottom_right, bottom_left = corners = np.array([(p.x(), p.y()) for p in points])
    right = (top_right + bottom_right - top_left - bottom_left) / 2
    down = (bottom_left + bottom_right - top_left - top_right) / 2
    width, height = np.linalg.norm(right), np.linalg.norm(down)
    if not np.isfinite(corners).all() or width == 0 or height == 0:
        return None
    return View(
        *corners.mean(axis=0).tolist(), float(width), float(height), math.degrees(math.atan2(-right[1], right[0]))
    )


def view_from_extent(extent: QgsRectangle, crs: QgsCoordinateReferenceSystem) -> Optional[View]:
    """Where to look for an image that roughly fills a rectangle."""
    x_min, y_min, x_max, y_max = extent.toRectF().getCoords()
    return view_from_corners(
        [QgsPointXY(x_min, y_max), QgsPointXY(x_max, y_max), QgsPointXY(x_max, y_min), QgsPointXY(x_min, y_min)], crs
    )


def view_around(
    point: QgsPointXY,
    crs: QgsCoordinateReferenceSystem,
    image: Path,
    width: float = DEFAULT_WIDTH,
    rotation: float = 0.0,
) -> Optional[View]:
    """Where to look for an image with a known centre whose longer side covers about `width` metres."""
    try:
        latitude = _transform(crs, QgsCoordinateReferenceSystem("EPSG:4326")).transform(point).y()
        centre = _transform(crs, matching_crs()).transform(point)
    except QgsCsException:
        return None
    pixels = np.array(image_size(image))
    # Web Mercator stretches everything by the secant of the latitude.
    size = pixels / pixels.max() * width / max(math.cos(math.radians(latitude)), 0.01)
    return View(centre.x(), centre.y(), *size.tolist(), rotation, centred=True)


# --- from the image itself ---


def locate_image(image: Path, crs: QgsCoordinateReferenceSystem, width: float = DEFAULT_WIDTH) -> Optional[Location]:
    """What the image file and its sidecar files say. `crs` is assumed for coordinates that come without one."""
    return _from_georeferencing(image, crs) or _from_photo(image, width)


def _from_georeferencing(image: Path, crs: QgsCoordinateReferenceSystem) -> Optional[Location]:
    dataset = open_raster(image)
    transform, wkt = dataset.GetGeoTransform(can_return_null=True), dataset.GetProjection()
    if transform is None and dataset.GetGCPCount() >= 3:
        transform, wkt = gdal.GCPsToGeoTransform(dataset.GetGCPs()), dataset.GetGCPProjection()
    if transform is None or (not wkt and abs(transform[1]) == abs(transform[5]) == 1 and transform[0] == 0):
        return None  # the second case is plain pixel coordinates
    width, height = dataset.RasterXSize, dataset.RasterYSize
    corners = [
        QgsPointXY(*gdal.ApplyGeoTransform(transform, x, y))
        for x, y in ((0, 0), (width, 0), (width, height), (0, height))
    ]
    sidecar = image.with_suffix(".prj")
    if not wkt and sidecar.is_file():
        wkt = sidecar.read_text(errors="replace")
    known = QgsCoordinateReferenceSystem.fromWkt(wkt) if wkt else QgsCoordinateReferenceSystem()
    view = view_from_corners(corners, known if known.isValid() else _likely_crs(corners, crs))
    return view and Location(view, "georeferencing in the file")


def _from_photo(image: Path, width: float) -> Optional[Location]:
    path = str(image)
    point, found = QgsExifTools.getGeoTag(path)
    if not found or (point.x() == 0 and point.y() == 0):
        return None
    # Drones also record height above ground and heading, which tells how much a photo covers.
    height, focal_length, heading = (
        _number(QgsExifTools.readTag(path, key))
        for key in (
            "Xmp.drone-dji.RelativeAltitude",
            "Exif.Photo.FocalLengthIn35mmFilm",
            "Xmp.drone-dji.GimbalYawDegree",
        )
    )
    if height and focal_length and height > 0:
        width = height * 36 / focal_length  # 35 mm film is 36 mm wide
    view = view_around(QgsPointXY(point), QgsCoordinateReferenceSystem("EPSG:4326"), image, width, heading or 0.0)
    return view and Location(view, "GPS position of the photo", "imagery")


# --- from a list of images ---


class _Entry(NamedTuple):
    """One feature of a list."""

    extent: QgsRectangle  # without width and height if only the centre is known
    crs: QgsCoordinateReferenceSystem
    width: Optional[float]
    rotation: Optional[float]


class Index:
    """The positions of many images: a table, a GPS track or any other vector file.

    Images are found by name, in whichever text column has the names of most of them, with
    or without folder and extension. Points mark the centre of an image, other geometries
    its extent. If there is no such name, photos are placed by the time they were taken
    between the points of a layer with a time column, such as a GPS track.
    """

    MAX_GAP = 600  # seconds between a photo and the beginning or end of a track

    def __init__(
        self, path: Path, images: Iterable[Path], crs: QgsCoordinateReferenceSystem, width: float = DEFAULT_WIDTH
    ):
        """`crs` is assumed for coordinates that come without one, `width` if there is no column for it."""
        self._name, self._crs, self._width = path.name, crs, width
        wanted = {name for image in images for name in _names(image.name)}
        columns: dict[tuple[int, int], dict[str, _Entry]] = {}  # numbers of layer and column -> image name -> entry
        track: list[tuple[float, QgsPointXY, QgsCoordinateReferenceSystem]] = []
        layers = _open_layers(path)
        for i, layer in enumerate(layers):
            names = [field.name().lower() for field in layer.fields()]
            for feature in layer.getFeatures():
                if not feature.hasGeometry():
                    continue
                extent, values = feature.geometry().boundingBox(), feature.attributes()
                row = dict(zip(names, values))
                entry = _Entry(extent, layer.crs(), _first_number(row, WIDTH), _first_number(row, ROTATION))
                for j, value in enumerate(values):
                    if isinstance(value, str):
                        for name in _names(value) & wanted:
                            columns.setdefault((i, j), {}).setdefault(name, entry)
                    elif isinstance(value, QDateTime) and value.isValid() and extent.width() == extent.height() == 0:
                        track.append((_utc_seconds(value), extent.center(), layer.crs()))
        if not layers:
            raise GeoreferencingError(
                f"There are no positions in {path.name}. A table needs a column with the names of the "
                "images and the columns “lon” and “lat”."
            )
        self._entries = max(columns.values(), key=len, default={})
        self._track = sorted(track, key=lambda point: point[0])
        self._times = [time for time, _, _ in self._track]

    def locate(self, image: Path) -> Optional[Location]:
        for name in image.name.lower(), image.stem.lower():
            if name in self._entries:
                view = self._view(image, self._entries[name])
                return view and Location(view, f"listed in {self._name}")
        time = _time_taken(image) if self._track else None
        if time is None or not self._times[0] - self.MAX_GAP <= time <= self._times[-1] + self.MAX_GAP:
            return None
        view = self._view(image, _Entry(*self._position_at(time), None, None))
        return view and Location(view, f"time of the photo and track in {self._name}", "imagery")

    def _position_at(self, time: float) -> tuple[QgsRectangle, QgsCoordinateReferenceSystem]:
        i = bisect_left(self._times, time)
        (start_time, start, crs), (end_time, end, _) = (
            self._track[max(i - 1, 0)],
            self._track[min(i, len(self._track) - 1)],
        )
        fraction = min(max((time - start_time) / ((end_time - start_time) or 1), 0), 1)
        point = start + (end - start) * fraction
        return QgsRectangle(point, point), crs

    def _view(self, image: Path, entry: _Entry) -> Optional[View]:
        extent = entry.extent
        crs = (
            entry.crs
            if entry.crs.isValid()
            else _likely_crs(
                [QgsPointXY(extent.xMinimum(), extent.yMinimum()), QgsPointXY(extent.xMaximum(), extent.yMaximum())],
                self._crs,
            )
        )
        if extent.width() > 0 and extent.height() > 0:
            return view_from_extent(extent, crs)
        return view_around(extent.center(), crs, image, entry.width or self._width, entry.rotation or 0.0)


def _open_layers(path: Path) -> list[QgsVectorLayer]:
    """All layers with geometry in a vector file."""
    options = ""
    if path.suffix.lower() in (".csv", ".tsv", ".txt"):
        options = "".join(
            f"|option:{key}_POSSIBLE_NAMES={','.join(names)}"
            for key, names in (("X", LONGITUDE), ("Y", LATITUDE), ("GEOM", ("wkt", "geometry", "geom")))
        )
    layers = [
        QgsVectorLayer(sublayer.uri() + options, sublayer.name(), "ogr")
        for sublayer in QgsProviderRegistry.instance().querySublayers(str(path))
        if sublayer.providerKey() == "ogr"
    ]
    return [layer for layer in layers if layer.isValid() and layer.isSpatial()]


# --- helpers ---


def _transform(source: QgsCoordinateReferenceSystem, target: QgsCoordinateReferenceSystem) -> QgsCoordinateTransform:
    """Without the settings of the project, which don't matter for a rough position and belong to the main thread."""
    return QgsCoordinateTransform(source, target, QgsCoordinateTransformContext())


def _likely_crs(points: Sequence[QgsPointXY], fallback: QgsCoordinateReferenceSystem) -> QgsCoordinateReferenceSystem:
    """Coordinates that can be longitude and latitude usually are."""
    if all(abs(point.x()) <= 180 and abs(point.y()) <= 90 for point in points):
        return QgsCoordinateReferenceSystem("EPSG:4326")
    return fallback


def _names(text: str) -> set[str]:
    """The names an image goes by: that of its file, with and without the extension."""
    path = PureWindowsPath(text.strip().lower())  # understands both kinds of slashes
    return {path.name, path.stem}


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_number(row: dict[str, Any], columns: Sequence[str]) -> Optional[float]:
    return next((number for number in (_number(row.get(column)) for column in columns) if number is not None), None)


def _utc_seconds(time: QDateTime) -> float:
    """Seconds since 1970. Times without a time zone are taken as UTC."""
    if time.timeSpec() == Qt.TimeSpec.LocalTime:
        time.setTimeSpec(Qt.TimeSpec.UTC)
    return time.toMSecsSinceEpoch() / 1000


def _time_taken(image: Path) -> Optional[float]:
    time, offset = (
        QgsExifTools.readTag(str(image), f"Exif.Photo.{key}") for key in ("DateTimeOriginal", "OffsetTimeOriginal")
    )
    if not isinstance(time, QDateTime) or not time.isValid():
        return None
    zone = re.fullmatch(r"([+-])(\d\d):(\d\d)", str(offset).strip())
    minutes = int(zone[1] + "1") * (int(zone[2]) * 60 + int(zone[3])) if zone else 0
    return _utc_seconds(time) - minutes * 60
