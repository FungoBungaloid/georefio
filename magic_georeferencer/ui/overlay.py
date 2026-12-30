"""Showing the image above the map, so that the user can tell where it belongs."""

from typing import Optional

from qgis.core import QgsCoordinateTransform, QgsPointXY, QgsProject, QgsRectangle
from qgis.gui import QgsMapCanvas
from qgis.PyQt.QtCore import QEvent, QRectF, Qt
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPen, QTransform
from qgis.PyQt.QtWidgets import QWidget

from ..core.aligner import View
from ..core.basemaps import matching_crs
from ..core.locations import view_from_corners

FRAME = QColor("#e6399b")


class ImageOverlay(QWidget):
    """An image in the middle of the map window. It stays there while the user moves the map beneath it.

    It is a widget because canvas items would move along with the map while it is dragged.
    """

    SHARE = 0.75  # of the map window's width or height

    def __init__(self, canvas: QgsMapCanvas):
        super().__init__(canvas)
        self._canvas = canvas
        self._image: Optional[QImage] = None
        self._opacity = 0.6
        self._turn = 0.0  # degrees, clockwise on the screen
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()
        canvas.installEventFilter(self)

    def set_image(self, image: Optional[QImage]) -> None:
        self._image, self._turn = image, 0.0
        self.update()

    def set_opacity(self, opacity: float) -> None:
        self._opacity = opacity
        self.update()

    def turn(self, degrees: float) -> None:
        self._turn = (self._turn + degrees) % 360
        self.update()

    # --- between screen and map ---

    def view(self) -> Optional[View]:
        """The part of the map that is beneath the image."""
        to_map, placement, image = self._canvas.getCoordinateTransform(), self._placement(), self._rectangle()
        corners = (
            placement.map(corner)
            for corner in (image.topLeft(), image.topRight(), image.bottomRight(), image.bottomLeft())
        )
        return view_from_corners(
            [to_map.toMapCoordinatesF(corner.x(), corner.y()) for corner in corners],
            self._canvas.mapSettings().destinationCrs(),
        )

    def show_at(self, view: View) -> None:
        """Move the map until the given part of it is beneath the image."""
        self._turn = (view.rotation + self._canvas.rotation()) % 360
        to_canvas = QgsCoordinateTransform(
            matching_crs(), self._canvas.mapSettings().destinationCrs(), QgsProject.instance()
        )
        centre, edge = (to_canvas.transform(QgsPointXY(view.x + dx, view.y)) for dx in (0, view.width / 2))
        scale = 2 * centre.distance(edge) / self._rectangle().width()
        self._canvas.setExtent(QgsRectangle.fromCenterAndSize(centre, scale * self.width(), scale * self.height()))
        self._canvas.refresh()
        self.update()

    def _rectangle(self) -> QRectF:
        """The image, scaled to the window but neither turned nor moved to its middle."""
        width, height = self._image.width(), self._image.height()
        outline = QTransform().rotate(self._turn).mapRect(QRectF(0, 0, width, height))
        scale = self.SHARE * min(self.width() / outline.width(), self.height() / outline.height())
        return QRectF(-scale * width / 2, -scale * height / 2, scale * width, scale * height)

    def _placement(self) -> QTransform:
        return QTransform().translate(self.width() / 2, self.height() / 2).rotate(self._turn)

    # --- Qt ---

    def eventFilter(self, _canvas, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setGeometry(self._canvas.viewport().geometry())
        return False

    def showEvent(self, _event) -> None:
        self.setGeometry(self._canvas.viewport().geometry())
        self.raise_()

    def paintEvent(self, _event) -> None:
        if self._image is None:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        painter.setTransform(self._placement())
        painter.setPen(QPen(FRAME, 2))
        painter.drawRect(self._rectangle())
        painter.setOpacity(self._opacity)
        painter.drawImage(self._rectangle(), self._image)
        painter.end()
