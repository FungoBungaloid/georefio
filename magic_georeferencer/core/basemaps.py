"""The maps that images are matched with, rendered by QGIS."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from qgis.core import (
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

from .aligner import Window
from .errors import GeoreferencingError

TILE_SOURCES = Path(__file__).parent.parent / "config" / "tile_sources.json"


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
    """Web Mercator: online maps come in it, and it doesn't distort shapes."""
    return QgsCoordinateReferenceSystem("EPSG:3857")


class Basemap:
    """Layers to match an image with.

    Create it in the main thread; after that, use it in one other thread only.
    """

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
            layer.moveToThread(None)  # free to be taken over by the rendering thread

    def render(self, window: Window) -> np.ndarray:
        """Draw part of the map as uint8 [height, width, 4]."""
        for layer in self._layers:
            if layer.thread() is None:
                layer.moveToThread(QThread.currentThread())
        settings = QgsMapSettings()
        settings.setTransformContext(self.transform_context)
        settings.setDestinationCrs(matching_crs())
        settings.setLayers(self._layers)
        settings.setExtent(QgsRectangle(*window.bounds))
        settings.setOutputSize(QSize(window.width, window.height))
        image = QImage(window.width, window.height, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        QgsMapRendererCustomPainterJob(settings, painter).renderSynchronously()
        painter.end()
        pixels = image_to_array(image)
        if np.ptp(pixels[..., :3], axis=(0, 1)).max() < 8:
            raise GeoreferencingError(
                f"The reference map ({self.name}) is empty here. Does it cover this place? "
                "Online maps also need an internet connection."
            )
        return pixels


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
