"""The panel that takes one image from a file to a georeferenced layer."""

from collections.abc import Sequence
from functools import partial
from html import escape
from pathlib import Path
from typing import Callable, Optional

from qgis.core import QgsCsException, QgsProject, QgsProviderRegistry
from qgis.gui import QgsDockWidget, QgsFileWidget
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtGui import QDesktopServices, QImage
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import HELP_URL
from ..core import runtime
from ..core.aligner import View
from ..core.basemaps import array_to_image, automatic_sources
from ..core.batch import target_of
from ..core.errors import GeoreferencingError
from ..core.georeferencer import Match, Solution, match_image
from ..core.locations import Location, camera_rotation, locate_image, view_from_corners
from ..core.raster import is_same_file, read_image
from .jobs import JobBox
from .layers import add_matches, add_result, hide_layer, remove_layers
from .options import OptionsBox, ReferenceCombo, default_crs, setup_box
from .overlay import ImageOverlay
from .vision_dialog import VisionDialog
from .widgets import FileField, accept_files, button, column, form, opacity_slider, row, text_label

PREVIEW_SIZE = 1500  # pixels


class Panel(QgsDockWidget):
    """Shows what matters at the moment: at first the download, then an image and its position, then the result."""

    def __init__(self, iface, open_batch: Callable[[Sequence[Path]], None]):
        super().__init__("Magic Georeferencer", iface.mainWindow())
        self.setObjectName("MagicGeoreferencerPanel")  # by which Qt remembers where the panel was
        self.setAcceptDrops(True)
        self._canvas = iface.mapCanvas()
        self._search_place = partial(iface.locatorSearch, "> ")  # after this, the search bar of QGIS expects a place
        self._open_batch = open_batch
        self._overlay = ImageOverlay(self._canvas)
        self._image: Optional[Path] = None
        self._location: Optional[Location] = None  # what the image file says about it
        self._solution: Optional[Solution] = None
        self._result_id = self._matches_id = ""  # of the layers

        self._jobs = JobBox()
        self._jobs.changed.connect(self._refresh)
        self._setup_box = setup_box(self._jobs)
        self._image_box = self._build_image()
        self._position_box = self._build_position()
        self._result_box = self._build_result()
        self._options = OptionsBox()
        self._options.changed.connect(self._update_result)
        self._start_button = button("Georeference", self._georeference)
        links = text_label(f'<a href="many">Georeference many images…</a> · <a href="{HELP_URL}">Help</a>')
        links.linkActivated.connect(
            lambda link: open_batch(()) if link == "many" else QDesktopServices.openUrl(QUrl(link))
        )

        content = QWidget()
        layout = QVBoxLayout(content)
        for widget in (
            self._setup_box,
            self._image_box,
            self._position_box,
            self._result_box,
            self._options,
            self._start_button,
            self._jobs,
        ):
            layout.addWidget(widget)
        layout.addStretch()
        layout.addWidget(links)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(content)
        # Wide enough for everything that will be shown, so that nothing has to be scrolled sideways
        area.setMinimumWidth(content.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width())
        self.setWidget(area)
        self._canvas.layersChanged.connect(self._refresh)
        self.visibilityChanged.connect(self._refresh)
        self._refresh()

    def unload(self) -> None:
        self._canvas.layersChanged.disconnect(self._refresh)
        self._jobs.unload()
        self._overlay.deleteLater()
        self.deleteLater()

    # --- layout ---

    def _build_image(self) -> QWidget:
        self._file = FileField()
        self._file.setDialogTitle("Choose an image")
        self._file.setFilter(QgsProviderRegistry.instance().fileRasterFilters())
        self._file.lineEdit().setPlaceholderText("Choose an image or drop it here")
        self._file.fileChanged.connect(self._load_image)
        return form(("Image", self._file))

    def _build_position(self) -> QWidget:
        self._hint = text_label()
        actions = {
            "add-map": self._add_map,
            "go": self._go_to_known_location,
            "search": self._search_place,
            "ask": self._ask_model,
        }
        self._hint.linkActivated.connect(lambda link: actions[link]())
        self._show_image = QCheckBox("Show image")
        self._show_image.setChecked(True)
        self._show_image.toggled.connect(self._refresh)
        turns = []
        for text, tip, degrees in (("↺", "Turn the image to the left", -90), ("↻", "Turn the image to the right", 90)):
            turn = QToolButton()
            turn.setText(text)
            turn.setToolTip(tip)
            turn.clicked.connect(partial(lambda angle, _checked: self._overlay.turn(angle), degrees))
            turns.append(turn)
        self._reference = ReferenceCombo(self._canvas)
        self._target = FileField()
        self._target.setStorageMode(QgsFileWidget.StorageMode.SaveFile)
        self._target.setFilter("GeoTIFF (*.tif)")
        self._target.setConfirmOverwrite(False)  # we ask later, whichever way the name was entered
        return column(
            self._hint,
            row(self._show_image, opacity_slider(60, self._overlay.set_opacity), *turns),
            form(("Match with", self._reference), ("Save as", self._target)),
        )

    def _build_result(self) -> QWidget:
        self._verdict = text_label()
        self._result_opacity = opacity_slider(100, self._set_result_opacity)
        self._matches_button = QPushButton("Show matches")
        self._matches_button.setCheckable(True)
        self._matches_button.setToolTip("Where nothing matches, the position is only a guess from the surroundings.")
        self._matches_button.toggled.connect(self._show_matches)
        points = button(
            "Save control points…", self._save_points, "To correct them by hand in the Georeferencer of QGIS"
        )
        return column(
            self._verdict,
            row(QLabel("Opacity"), self._result_opacity),
            row(self._matches_button, points),
            button("Position again", self._position_again),
        )

    def _refresh(self, *_) -> None:
        """Show, hide and enable everything according to the current state."""
        installed, done = runtime.is_installed(), self._solution is not None
        positioning = installed and self._image is not None and not done
        for widget, visible in (
            (self._setup_box, not installed),
            (self._image_box, installed),
            (self._position_box, positioning),
            (self._start_button, positioning),
            (self._result_box, done),
            (self._options, positioning or done),
        ):
            widget.setVisible(visible)
            widget.setEnabled(not self._jobs.busy)
        self._overlay.setVisible(positioning and self._show_image.isChecked() and self.isVisible())
        if not self._canvas.layers():
            self._hint.setText('The map is empty. <a href="add-map">Add OpenStreetMap</a>')
        elif self._location:
            self._hint.setText(
                f'The position is known: {self._location.source}. <a href="go">Go there</a><br>'
                'If it is wrong, move the map yourself or <a href="ask">ask a vision model</a>.'
            )
        else:
            self._hint.setText(
                "Move and zoom the map until it shows the same place as the image. Roughly is enough. You can "
                '<a href="search">search for the place by name</a>, or <a href="ask">ask a vision model</a> '
                "if you have no idea where it is."
            )

    # --- from the image to its position ---

    def open(self, image: Path, target: Optional[Path] = None) -> None:
        """Begin with an image, and maybe a file for its result. Nothing that is still going on gets interrupted."""
        if self._jobs.busy:
            return
        self._file.setFilePath("")  # so that the same image can be opened again
        self._file.setFilePath(str(image))
        self._target.setFilePath(str(target or target_of(image, image.parent)))

    def _load_image(self, text: str) -> None:
        image = Path(text)
        self._matches_button.setChecked(False)  # or the next image would be matched with these points, too
        self._image = self._solution = None
        self._options.forget_transformation()
        self._jobs.say("")
        self._refresh()
        if image.is_file():
            self._target.setFilePath(str(target_of(image, image.parent)))
            self._jobs.run(
                f"Reading {image.name}",
                lambda job: array_to_image(read_image(image, PREVIEW_SIZE)),
                partial(self._show_preview, image),
            )

    def _show_preview(self, image: Path, preview: QImage) -> None:
        self._image, self._location = image, locate_image(image, default_crs())
        self._overlay.set_image(preview)
        self._overlay.turn(camera_rotation(image))
        self._show_image.setChecked(True)
        self._refresh()

    def _add_map(self) -> None:
        QgsProject.instance().addMapLayer(automatic_sources()[0].layer())

    def _go_to_known_location(self) -> None:
        self._show_at(self._location.view)

    def _ask_model(self) -> None:
        image, assistant = self._image, VisionDialog.ask([self._image], self)
        if assistant:
            self._jobs.run(
                f"Asking {assistant.model}", lambda job: assistant.locate(image, job.check), self._show_answer
            )

    def _show_answer(self, location: Location) -> None:
        self._jobs.say(location.source)
        self._show_at(location.view)

    def _show_at(self, view: Optional[View]) -> None:
        """Move the map until the image is above the given part of it."""
        try:
            if view:
                self._overlay.show_at(view)
        except QgsCsException:
            self._jobs.warn("The coordinate system of the project doesn't cover this place.")

    # --- from the position to the result ---

    def _georeference(self) -> None:
        image, view, use_gpu = self._image, self._overlay.view(), self._options.use_gpu()
        if view is None:
            self._jobs.warn("The project needs a coordinate system that is valid here.")
            return
        try:
            basemaps = self._reference.basemaps([image])
        except GeoreferencingError as error:
            self._jobs.warn(str(error))
            return
        if self._may_write(Path(self._target.filePath())):
            location = Location(view, "map window")
            self._jobs.run(
                f"Georeferencing {image.name}",
                lambda job: match_image(image, location, basemaps, runtime.load_network(use_gpu), job.report),
                partial(self._write_result, True),
            )

    def _may_write(self, target: Path) -> bool:
        if target.is_dir():  # as is Path("")
            self._jobs.warn("Please choose a file for the result.")
        elif is_same_file(target, self._image):
            self._jobs.warn("Please save the result under another name: the image itself is never changed.")
        elif not target.parent.is_dir():
            self._jobs.warn(f"The folder {target.parent} does not exist.")
        else:
            return (
                not target.exists()
                or QMessageBox.question(self, "Replace file", f"{target.name} exists already. Replace it?")
                == QMessageBox.StandardButton.Yes
            )
        return False

    def _update_result(self) -> None:
        """Apply other options. This doesn't require matching again."""
        if self._solution and not self._jobs.busy:
            self._write_result(False, self._solution.match)

    def _write_result(self, is_new: bool, match: Match) -> None:
        options, target = self._options.options(), Path(self._target.filePath())
        was_shown = remove_layers([target])

        def restore() -> None:
            if was_shown:
                add_result(target, match.image)

        self._jobs.run(
            f"Writing {target.name}",
            lambda job: match.write(target, options, job.report),
            partial(self._show_result, is_new, target),
            failed=restore,
        )

    def _show_result(self, is_new: bool, target: Path, solution: Solution) -> None:
        self._solution = solution
        self._result_id = add_result(target, solution.match.image).id()
        self._result_opacity.setValue(100)
        self._matches_button.setChecked(False)
        if solution.reliable:
            verdict = "<b>Done.</b> "
        else:
            verdict = (
                "<b>Please check the result.</b> Only part of the image matches the map, and the rest may be off. "
            )
        self._verdict.setText(verdict + escape(solution.describe()))
        self._refresh()
        if is_new:
            self._show_at(view_from_corners(solution.corners(), solution.crs))

    # --- after that ---

    def _set_result_opacity(self, opacity: float) -> None:
        layer = QgsProject.instance().mapLayer(self._result_id)
        if layer:
            layer.setOpacity(opacity)
            layer.triggerRepaint()

    def _show_matches(self, show: bool) -> None:
        if show:
            self._matches_id = add_matches(self._solution).id()
        elif QgsProject.instance().mapLayer(self._matches_id):
            QgsProject.instance().removeMapLayer(self._matches_id)
        self._canvas.refresh()

    def _save_points(self) -> None:
        # The Georeferencer loads the control points by itself if they are called like this.
        name, _ = QFileDialog.getSaveFileName(
            self, "Save control points", f"{self._image}.points", "Control points (*.points)"
        )
        if not name:
            return
        try:
            self._solution.write_points(Path(name))
        except OSError as error:
            self._jobs.warn(str(error))
        else:
            self._jobs.say("To correct the control points, open the image in Layer > Georeferencer.")

    def _position_again(self) -> None:
        self._matches_button.setChecked(False)
        hide_layer(self._result_id)
        self._solution = None
        self._jobs.say("")
        self._refresh()

    # --- drag and drop ---

    def dragEnterEvent(self, event) -> None:
        if not self._jobs.busy:
            accept_files(event)

    def dropEvent(self, event) -> None:
        files = accept_files(event)
        if len(files) == 1 and files[0].is_file():
            self.open(files[0])
        else:
            self._open_batch(files)
