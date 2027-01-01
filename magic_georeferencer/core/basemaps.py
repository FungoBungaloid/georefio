"""The maps that images are matched with, rendered by QGIS."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransformContext,
    QgsDataSourceUri,
    QgsMapLayer,
    QgsMapRendererCustomPainterJob,
    QgsMapSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
)
from qgis.PyQt.QtCore import QSize, Qt, QThread
from qgis.PyQt.QtGui import QImage, QPainter

from .aligner import MARGIN, SEARCH_SIZE, View, Window

logger = logging.getLogger(__name__)

TILE_SOURCES = Path(__file__).parent.parent / "config" / "tile_sources.json"
DPI = 96  # tiles are made for this resolution


class TileSource(NamedTuple):
    """An online map from config/tile_sources.json."""

    name: str
    kind: str  # "map" or "imagery"
    url: str  # with {x}, {y} and {z}
    max_zoom: int
    attribution: str

    def layer(self) -> QgsRasterLayer:
        # QGIS versions differ in how they decode this, so let QGIS do the encoding, too.
        uri = QgsDataSourceUri()
        for key, value in ("type", "xyz"), ("url", self.url), ("zmin", "0"), ("zmax", str(self.max_zoom)):
            uri.setParam(key, value)
        uri.setParam("tilePixelRatio", "1")  # tiles have DPI
        layer = QgsRasterLayer(bytes(uri.encodedUri()).decode(), self.name, "wms")
        metadata = layer.metadata()
        metadata.setRights([self.attribution])  # what the expression map_credits() shows
        layer.setMetadata(metadata)
        return layer

    def basemap(self, transform_context: Optional[QgsCoordinateTransformContext] = None) -> "Basemap":
        return Basemap(self.name, [self.layer()], self.kind, transform_context)


def tile_sources() -> dict[str, TileSource]:
    entries = json.loads(TILE_SOURCES.read_text(encoding="utf-8"))
    return {key: TileSource(**entry) for key, entry in entries.items()}


def automatic_sources() -> list[TileSource]:
    """The first map and the first imagery: one of them suits most images."""
    first: dict[str, TileSource] = {}
    for source in tile_sources().values():
        first.setdefault(source.kind, source)
    return list(first.values())


def matching_crs() -> QgsCoordinateReferenceSystem:
    """Web Mercator: online maps come in it, and it hardly distorts shapes."""
    return QgsCoordinateReferenceSystem("EPSG:3857")


class Basemap:
    """Layers to match an image with. Create it in the main thread, then use it in one thread at a time."""

    def __init__(
        self,
        name: str,
        layers: Sequence[QgsMapLayer],
        kind: Optional[str] = None,
        transform_context: Optional[QgsCoordinateTransformContext] = None,
    ):
        """The transform context is that of the current project if none is given."""
        self.name, self.kind = name, kind
        self.transform_context = transform_context or QgsProject.instance().transformContext()
        self._layers: list[QgsMapLayer] = [layer.clone() for layer in layers]
        for layer in self._layers:
            if _is_tiled(layer):  # give the tiles a resolution, because QGIS would ignore that of the map otherwise
                source = layer.source().replace("tilePixelRatio=0", "tilePixelRatio=1")
                source += "" if "tilePixelRatio" in source else "&tilePixelRatio=1"
                layer.setDataSource(source, layer.name(), "wms")
        # QGIS moves the pixels of raster layers around by up to one pixel, depending on the version. So draw
        # them four times as large and scale the result down. That's not for servers that draw maps on demand.
        rasters = [layer for layer in self._layers if isinstance(layer, QgsRasterLayer)]
        exact = not rasters or any(layer.providerType() != "gdal" and not _is_tiled(layer) for layer in rasters)
        self._oversampling = 1 if exact else 4
        self._move_layers(None)

    def __del__(self):
        # If they belonged to another thread, Qt would delete them when that one ends. Then QGIS crashes if it has
        # been closed in the meantime.
        self._move_layers(QThread.currentThread())

    def _move_layers(self, thread: Optional[QThread]) -> None:
        """Between uses they belong to no thread, because only then any other one can take them over."""
        for layer in self._layers:
            layer.moveToThread(thread)

    def is_empty(self, view: View) -> bool:
        """Whether there is nothing to see where the search will start."""
        x, y = view.width * MARGIN / 2, view.height * MARGIN / 2
        pixel_size = np.sqrt(view.width * view.height) / SEARCH_SIZE
        pixels = self.render(Window.covering(view.x - x, view.y - y, view.x + x, view.y + y, pixel_size))
        if np.ptp(pixels[..., :3], axis=(0, 1)).max() > 8:
            return False
        logger.warning("%s is empty here. Does it cover this place, and can its server be reached?", self.name)
        return True

    def render(self, window: Window) -> np.ndarray:
        """Draw part of the map on white ground. uint8 [height, width, 4]; where there is nothing, the opacity is 0."""
        self._move_layers(QThread.currentThread())
        try:
            return self._draw(window)
        finally:
            self._move_layers(None)

    def _draw(self, window: Window) -> np.ndarray:
        settings = QgsMapSettings()
        settings.setTransformContext(self.transform_context)
        settings.setDestinationCrs(matching_crs())
        settings.setLayers(self._layers)
        settings.setExtent(QgsRectangle(*window.bounds))
        settings.setOutputSize(QSize(window.width, window.height) * self._oversampling)
        # QGIS takes the tiles that fit best, and enlarges them by up to a third. These lack small roads, so many images
        # aren't found with them. With three quarters of the resolution, it always takes the next finer ones.
        settings.setOutputDpi(DPI * self._oversampling * 0.75)
        settings.setBackgroundColor(Qt.GlobalColor.transparent)
        image = QImage(settings.outputSize(), QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        QgsMapRendererCustomPainterJob(settings, painter).renderSynchronously()
        painter.end()
        pixels = image_to_array(
            image.scaled(
                window.width,
                window.height,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        opacity = pixels[..., 3:].astype(np.float32) / 255
        pixels[..., :3] = pixels[..., :3] * opacity + 255 * (1 - opacity) + 0.5
        return pixels


def _is_tiled(layer: QgsMapLayer) -> bool:
    """Whether a layer consists of tiles that QGIS chooses according to the resolution."""
    kinds = ["type=xyz", "type=mbtiles"] + ["tileMatrixSet="] * hasattr(Qgis, "TilePixelRatio")  # WMTS since 3.30
    return layer.providerType() == "wms" and any(kind in layer.source() for kind in kinds)


def image_to_array(image: QImage) -> np.ndarray:
    """uint8 [height, width, 4] (red, green, blue, opacity)"""
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    data = image.constBits()
    data.setsize(image.sizeInBytes())
    return np.frombuffer(data, np.uint8).reshape(image.height(), image.width(), 4).copy()


def array_to_image(pixels: np.ndarray) -> QImage:
    """The reverse of image_to_array."""
    height, width = pixels.shape[:2]
    return QImage(pixels.tobytes(), width, height, 4 * width, QImage.Format.Format_RGBA8888).copy()
