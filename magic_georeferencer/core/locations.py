"""Finding out roughly where an image belongs, from what comes with it.

In this order of trust: a table or layer that lists the images, georeferencing the image
already has, and the GPS position of a photo. What is known this way only has to be good
enough for the search in ``aligner.py`` to start from.
"""

import codecs
import csv
import io
import math
import re
import sys
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple, Optional

import numpy as np
from osgeo import gdal
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsCsException,
    QgsDistanceArea,
    QgsExifTools,
    QgsGeometry,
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

DEFAULT_WIDTH = 1000.0  # metres that the longer side of an image is assumed to be if only its centre is known

# Columns of tables, in lower case
LONGITUDE = ("lon", "lng", "long", "longitude", "x", "gps_lon", "center_lon")
LATITUDE = ("lat", "latitude", "y", "gps_lat", "center_lat")
OUTLINE = ("wkt", "geometry", "geom")
WIDTH = ("width_m", "extent_m", "footprint_m", "coverage_m", "width", "extent")
ROTATION = ("rotation", "heading", "yaw", "bearing", "azimuth")
NOT_NAMES = {*LONGITUDE, *LATITUDE, *OUTLINE, *WIDTH, *ROTATION, "fid", "objectid"}


class Location(NamedTuple):
    """Where an image probably is."""

    view: View
    source: str  # how we know, in words
    reference: Optional[str] = None  # the kind of map to match it with ("map" or "imagery"), if that is clear
    size_known: bool = True  # if not, it is just DEFAULT_WIDTH

    def assuming(self, width: float) -> "Location":
        """The same place with `width` metres for the longer side of the image, unless its size is known."""
        if self.size_known:
            return self
        factor = width / DEFAULT_WIDTH
        view = self.view._replace(width=factor * self.view.width, height=factor * self.view.height)
        return self._replace(view=view, size_known=True)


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


def view_from_extent(extent: QgsRectangle, crs: QgsCoordinateReferenceSystem, rotation: float = 0.0) -> Optional[View]:
    """Where to look for an image that roughly fills a rectangle once it has been turned clockwise by `rotation`."""
    x_min, y_min, x_max, y_max = extent.toRectF().getCoords()
    view = view_from_corners(
        [QgsPointXY(x_min, y_max), QgsPointXY(x_max, y_max), QgsPointXY(x_max, y_min), QgsPointXY(x_min, y_min)], crs
    )
    if view is None:
        return None
    lies_on_its_side = round(rotation / 90) % 2
    width, height = (view.height, view.width) if lies_on_its_side else (view.width, view.height)
    return view._replace(width=width, height=height, rotation=view.rotation + rotation)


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


def locate_image(image: Path, crs: QgsCoordinateReferenceSystem) -> Optional[Location]:
    """What the image file and its sidecar files say. `crs` is assumed for coordinates that come without one."""
    return _from_georeferencing(image, crs) or _from_photo(image)


def camera_rotation(image: Path) -> int:
    """How far to turn a photo clockwise because the camera was held upright, for example. GDAL doesn't do that."""
    orientation = _number(QgsExifTools.readTag(str(image), "Exif.Image.Orientation"))
    return {3: 180, 6: 90, 8: 270}.get(orientation, 0)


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


def _from_photo(image: Path) -> Optional[Location]:
    path = str(image)
    point, found = QgsExifTools.getGeoTag(path)
    if not found or (point.x() == 0 and point.y() == 0):
        return None
    # Drones also record height above ground and direction of the camera, which tell what a photo covers.
    height, focal_length, heading, pitch = (
        _number(QgsExifTools.readTag(path, key))
        for key in (
            "Xmp.drone-dji.RelativeAltitude",
            "Exif.Photo.FocalLengthIn35mmFilm",
            "Xmp.drone-dji.GimbalYawDegree",
            "Xmp.drone-dji.GimbalPitchDegree",
        )
    )
    centre, crs = QgsPointXY(point), QgsCoordinateReferenceSystem("EPSG:4326")
    width, heading = DEFAULT_WIDTH, heading or 0.0
    size_known = bool(height and focal_length and height > 0)
    if size_known:
        # A pitch of -90 degrees is straight down. If it is far from that, the photo shows the horizon and is of no use.
        tilt = math.radians(0 if pitch is None else min(max(90 + pitch, 0), 60))
        width = height / math.cos(tilt) * 36 / focal_length  # 35 mm film is 36 mm wide
        ruler = QgsDistanceArea()
        ruler.setEllipsoid("WGS84")
        centre = ruler.computeSpheroidProject(centre, height * math.tan(tilt), math.radians(heading))
    view = view_around(centre, crs, image, width, heading + camera_rotation(image))
    return view and Location(view, "GPS position of the photo", "imagery", size_known)


# --- from a list of images ---


class _Entry(NamedTuple):
    """One feature of a list."""

    extent: QgsRectangle  # without width and height if only the centre is known
    crs: QgsCoordinateReferenceSystem
    width: Optional[float]
    rotation: Optional[float]


class Index:
    """The positions of many images: a table, a GPS track or any other vector file.

    Images are found by name, in whichever column has the names of most of them, with or
    without extension. If several have the same name, their folders tell them apart. Points
    mark the centre of an image, other geometries its extent. If there is no such name,
    photos are placed by the time they were taken between the points of a list with times,
    such as a GPS track.
    """

    MAX_GAP = 600  # seconds between a photo and the beginning or end of a track

    def __init__(self, path: Path, images: Iterable[Path], crs: QgsCoordinateReferenceSystem):
        """`crs` is assumed for coordinates that come without one."""
        self._name, self._crs = path.name, crs
        wanted = {name for image in images for name in _names(_path(str(image)))}
        # layer and column -> name of an image -> what it is called there, and the entry
        columns: dict[tuple[int, str], dict[str, list[tuple[PureWindowsPath, _Entry]]]] = {}
        track: list[tuple[float, QgsPointXY, QgsCoordinateReferenceSystem]] = []
        has_positions = False
        for layer, row, geometry, its_crs in _read_list(path):
            extent = _extent(row, geometry)
            if extent is None:
                continue
            has_positions = True
            entry = _Entry(extent, its_crs, _first_number(row, WIDTH), _first_number(row, ROTATION))
            for column, value in row.items():
                if column in NOT_NAMES:
                    continue
                listed = _path(str(value))
                for name in wanted.intersection(_names(listed)):
                    columns.setdefault((layer, column), {}).setdefault(name, []).append((listed, entry))
                time = _time(value)
                if time and extent.width() == extent.height() == 0:
                    track.append((_utc_seconds(time), extent.center(), its_crs))
        if not has_positions:
            raise GeoreferencingError(
                f"There are no positions in {path.name}. A table needs a column with the names of the "
                "images and the columns “lon” and “lat”."
            )
        self._entries = max(columns.values(), key=len, default={})
        self._track = sorted(track, key=lambda point: point[0])
        self._times = [time for time, _, _ in self._track]

    def locate(self, image: Path) -> Optional[Location]:
        path = _path(str(image))
        found = [item for name in _names(path) for item in self._entries.get(name, ())]
        if found:
            _, entry = max(found, key=lambda item: _common_folders(item[0], path))
            return self._location(image, entry, f"listed in {self._name}")
        time = _time_taken(image) if self._track else None
        if time is None or not self._times[0] - self.MAX_GAP <= time <= self._times[-1] + self.MAX_GAP:
            return None
        entry = _Entry(*self._position_at(time), None, None)
        return self._location(image, entry, f"time of the photo and track in {self._name}", "imagery")

    def _position_at(self, time: float) -> tuple[QgsRectangle, QgsCoordinateReferenceSystem]:
        i = bisect_left(self._times, time)
        start_time, start, crs = self._track[max(i - 1, 0)]
        end_time, end, _ = self._track[min(i, len(self._track) - 1)]
        fraction = min(max((time - start_time) / ((end_time - start_time) or 1), 0), 1)
        point = start + (end - start) * fraction
        return QgsRectangle(point, point), crs

    def _location(self, image: Path, entry: _Entry, source: str, reference: Optional[str] = None) -> Optional[Location]:
        extent, crs = entry.extent, entry.crs
        if not crs.isValid():
            corners = (extent.xMinimum(), extent.yMinimum()), (extent.xMaximum(), extent.yMaximum())
            crs = _likely_crs([QgsPointXY(x, y) for x, y in corners], self._crs)
        size_known, rotation = True, (entry.rotation or 0.0) + camera_rotation(image)
        if extent.width() > 0 and extent.height() > 0:
            view = view_from_extent(extent, crs, rotation)
        else:
            size_known = bool(entry.width)
            view = view_around(extent.center(), crs, image, entry.width or DEFAULT_WIDTH, rotation)
        return view and Location(view, source, reference, size_known)


def _read_list(path: Path) -> Iterator[tuple[int, dict[str, Any], QgsGeometry, QgsCoordinateReferenceSystem]]:
    """Everything in a table or vector file: number of the layer, attributes with names in lower case, geometry."""
    if path.suffix.lower() in (".csv", ".tsv", ".txt"):
        for row in _read_table(path):
            yield 0, row, QgsGeometry(), QgsCoordinateReferenceSystem()
        return
    for i, sublayer in enumerate(QgsProviderRegistry.instance().querySublayers(str(path))):
        if sublayer.providerKey() == "ogr":
            layer = QgsVectorLayer(sublayer.uri(), sublayer.name(), "ogr")
            names = [field.name().lower() for field in layer.fields()]
            for feature in layer.getFeatures():
                yield i, dict(zip(names, feature.attributes())), feature.geometry(), layer.crs()


def _read_table(path: Path) -> Iterator[dict[str, str]]:
    """The rows of a text file."""
    try:
        text = _decode(path.read_bytes())
        delimiter = max(",;\t", key=text.partition("\n")[0].count)
        rows = list(csv.DictReader(io.StringIO(text, newline=None), delimiter=delimiter))
    except (OSError, csv.Error) as error:
        raise GeoreferencingError(f"Can't read {path.name}: {error}") from error
    return ({str(title).strip().lower(): value for title, value in row.items()} for row in rows)


def _decode(data: bytes) -> str:
    """Excel can save texts in all of these ways. If not told otherwise, it uses the encoding of the country."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("mbcs" if sys.platform == "win32" else "cp1252", errors="replace")


def _extent(row: dict[str, Any], geometry: QgsGeometry) -> Optional[QgsRectangle]:
    """Where a feature is. The rows of a table have no geometry, but columns with coordinates or an outline."""
    if geometry.isEmpty():
        geometry = QgsGeometry.fromWkt(next((str(row[column]) for column in OUTLINE if column in row), ""))
    if not geometry.isEmpty():
        return geometry.boundingBox()
    x, y = _first_number(row, LONGITUDE), _first_number(row, LATITUDE)
    return None if x is None or y is None else QgsRectangle(x, y, x, y)


# --- helpers ---


def _transform(source: QgsCoordinateReferenceSystem, target: QgsCoordinateReferenceSystem) -> QgsCoordinateTransform:
    """Without the settings of the project, which don't matter for a rough position and belong to the main thread."""
    return QgsCoordinateTransform(source, target, QgsCoordinateTransformContext())


def _likely_crs(points: Sequence[QgsPointXY], fallback: QgsCoordinateReferenceSystem) -> QgsCoordinateReferenceSystem:
    """Coordinates that can be longitude and latitude usually are."""
    if all(abs(point.x()) <= 180 and abs(point.y()) <= 90 for point in points):
        return QgsCoordinateReferenceSystem("EPSG:4326")
    return fallback


def _path(text: str) -> PureWindowsPath:
    """A path that can be compared with others, wherever they were written down."""
    text = unicodedata.normalize("NFC", text.strip().lower())  # Macs may store letters and accents separately
    return PureWindowsPath(text)  # understands both kinds of slashes


def _names(path: PureWindowsPath) -> tuple[str, str]:
    """The names an image goes by: with and without the extension. “Sheet 1.2” has none, as they contain letters."""
    return path.name, path.stem if re.search("[a-z]", path.suffix) else path.name


def _common_folders(first: PureWindowsPath, second: PureWindowsPath) -> int:
    """How many folders two paths have in common, beginning with the innermost one."""
    agree = [a == b for a, b in zip(reversed(first.parent.parts), reversed(second.parent.parts))]
    return [*agree, False].index(False)


def _number(value: Any) -> Optional[float]:
    try:
        number = float(str(value).replace(",", "."))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _time(value: Any) -> Optional[QDateTime]:
    if isinstance(value, str) and ":" in value:
        value = QDateTime.fromString(value.strip(), Qt.DateFormat.ISODate)
    return value if isinstance(value, QDateTime) and value.isValid() else None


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
