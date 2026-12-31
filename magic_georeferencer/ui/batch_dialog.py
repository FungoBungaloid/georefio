"""The window for georeferencing many images in one go."""

from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Callable, Optional

from qgis.core import (
    QgsApplication,
    QgsCsException,
    QgsPointXY,
    QgsProviderRegistry,
    QgsRectangle,
    QgsReferencedRectangle,
)
from qgis.gui import QgsFileWidget, QgsGui
from qgis.PyQt.QtCore import QEvent, Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QLabel,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import runtime
from ..core.basemaps import matching_crs
from ..core.batch import REPORT, Outcome, find_images, georeference_many, target_of
from ..core.errors import GeoreferencingError
from ..core.locations import DEFAULT_WIDTH, Index, Location, camera_rotation, locate_image, view_from_extent
from .jobs import Job, JobBox
from .layers import add_result, find_layers, remove_layers
from .options import OptionsBox, ReferenceCombo, RememberingCombo, default_crs, setup_box
from .vision_dialog import VisionDialog
from .widgets import FileField, accept_files, button, form, row

IMAGE, POSITION, RESULT = range(3)  # columns
ICONS = {"done": "/mIconSuccess.svg", "please check": "/mIconWarning.svg", "failed": "/mIconCritical.svg"}
MANY = 100  # images. Each one takes hundreds of tiles, and OpenStreetMap doesn't want its servers to be used heavily.


class BatchDialog(QDialog):
    """A list of images: where they are and what has become of them. Work goes on while the window is closed."""

    def __init__(self, iface, open_in_panel: Callable[[Path, Path], bool]):
        super().__init__(iface.mainWindow())
        self.setWindowTitle("Georeference many images")
        self.setAcceptDrops(True)
        self.resize(820, 600)  # fits on small screens
        self.setObjectName("MagicGeoreferencerBatchDialog")
        QgsGui.enableAutoGeometryRestore(self)  # as large as the last time
        self._canvas = iface.mapCanvas()
        self._open_in_panel = open_in_panel
        self._locked = False  # while images are being looked for or georeferenced
        self._items: dict[Path, QTreeWidgetItem] = {}
        self._locations: dict[Path, Optional[Location]] = {}  # None if nothing is known; missing if not looked up yet
        self._answers: dict[Path, Location] = {}  # of vision models, which cost money
        self._outcomes: dict[Path, tuple[str, str]] = {}  # status and details
        self._by_hand: set[Path] = set()  # opened in the panel
        self._hidden: set[Path] = set()  # results that aren't in the project just because they are being replaced

        self._jobs = JobBox()
        self._jobs.changed.connect(self._refresh)
        self._setup_box = setup_box(self._jobs)
        self._table = QTreeWidget()
        self._table.setHeaderLabels(["Image", "Position from", "Result"])
        self._table.setRootIsDecorated(False)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setColumnWidth(IMAGE, 220)
        self._table.setColumnWidth(POSITION, 220)
        self._table.header().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)  # until the user clicks on a title
        self._table.headerItem().setData(RESULT, Qt.ItemDataRole.InitialSortOrderRole, 1)  # “Please check” comes first
        self._table.setSortingEnabled(True)
        self._table.itemSelectionChanged.connect(self._refresh)
        self._table.itemDoubleClicked.connect(lambda item, _column: self._show_on_map(self._image_of(item)))
        self._remove_button = button("Remove", self._remove_selected, "Take the selected images off the list")
        self._panel_button = button(
            "Position by hand…", self._position_by_hand, "Find the place of the selected image yourself, or correct it"
        )
        self._list_buttons = row(
            button("Add images…", self._choose_images),
            button("Add folder…", self._choose_folder),
            self._remove_button,
            self._panel_button,
        )
        self._settings = self._build_settings()
        self._options = OptionsBox()
        self._start_button = button("Georeference", self._start)

        layout = QVBoxLayout(self)
        for widget in (
            self._setup_box,
            self._list_buttons,
            self._table,
            self._settings,
            self._options,
            self._jobs,
            self._start_button,
        ):
            layout.addWidget(widget)
        layout.setStretchFactor(self._table, 1)
        self._refresh()

    def _build_settings(self) -> QWidget:
        self._index = FileField()
        self._index.setDialogTitle("Choose a list of positions")
        self._index.setFilter(
            "Tables and vector layers (*.csv *.tsv *.txt *.xlsx *.ods *.gpx *.geojson *.json *.gpkg *.shp *.kml *.kmz)"
            ";;All files (*)"
        )
        self._index.lineEdit().setPlaceholderText("Optional: table, GPS track or vector layer")
        self._index.setToolTip(
            "Lists the names of the images and where they are: a table with the columns “lon” and "
            "“lat”, or a vector layer. In GPS tracks, photos are found by the time they were taken.\n"
            "Images that already have a position, such as photos with GPS, don't need to be listed."
        )
        self._index.fileChanged.connect(lambda _: self._look_up_positions())
        self._width = QSpinBox()
        self._width.setRange(10, 1_000_000)
        self._width.setGroupSeparatorShown(True)
        self._width.setSuffix(" m")
        self._width.setValue(int(DEFAULT_WIDTH))
        self._width.setToolTip(
            "The longer side on the ground, for images of which only the centre is known.\n"
            "Between a quarter and four times the true length will do."
        )
        self._unknown = RememberingCombo(
            "unknown_position",
            {
                "skip": "Leave the image out",
                "window": "Search what the map window shows",
                "model": "Ask a vision model",
            },
        )
        self._reference = ReferenceCombo(self._canvas)
        self._reference.activated.connect(lambda: self._refresh())
        self._online_hint = QLabel("Online maps aren't made for so many images. Better choose a layer of your own.")
        self._folder = FileField()
        self._folder.setStorageMode(QgsFileWidget.StorageMode.GetDirectory)
        self._folder.lineEdit().setPlaceholderText("Next to the images")
        self._folder.fileChanged.connect(lambda _: self._show_rows())
        self._add_layers = QCheckBox("Add results to the project")
        self._add_layers.setChecked(True)
        self._save_points = QCheckBox("Save control points, too")
        self._replace = QCheckBox("Replace existing results")
        self._replace.setToolTip("Otherwise, images that already have a result are left out.")
        return form(
            ("Positions", self._index),
            ("Assumed size of images", self._width),
            ("If the position is unknown", self._unknown),
            ("Match with", self._reference),
            ("", self._online_hint),
            ("Save to", self._folder),
            ("", row(self._add_layers, self._save_points, self._replace)),
        )

    def unload(self) -> None:
        self._jobs.unload()
        self.deleteLater()

    # --- the list ---

    def add(self, paths: Sequence[Path]) -> None:
        """Add image files, or all images in folders."""
        if paths and not self._locked:
            self._locked = True
            self._jobs.run("Looking for images", lambda job: find_images(paths, job.check), self._add_images)

    def _add_images(self, images: Sequence[Path]) -> None:
        folders = {image.parent for image in images}
        # Images from several folders may have the same names, so their results are better kept next to them.
        if len(folders) == 1 and not self._items and not self._folder.filePath():
            self._folder.setFilePath(str(folders.pop() / "georeferenced"))
        for image in images:
            if image not in self._items:
                item = self._items[image] = QTreeWidgetItem(self._table, [image.name])
                item.setToolTip(IMAGE, str(image))
                item.setData(IMAGE, Qt.ItemDataRole.UserRole, str(image))
        self._look_up_positions()

    def _remove_selected(self) -> None:
        items = self._table.selectedItems()
        self._table.clearSelection()  # it would change with each item, which takes long if there are thousands
        for item in items:
            del self._items[self._image_of(item)]
            self._table.takeTopLevelItem(self._table.indexOfTopLevelItem(item))
        self._refresh()

    def _image_of(self, item: QTreeWidgetItem) -> Path:
        return Path(item.data(IMAGE, Qt.ItemDataRole.UserRole))

    def _selected_image(self) -> Optional[Path]:
        items = self._table.selectedItems()
        return self._image_of(items[0]) if len(items) == 1 else None

    def _target(self, image: Path) -> Path:
        folder = self._folder.filePath()
        return target_of(image, Path(folder) if folder else None)

    def _show_rows(self) -> None:
        for image in self._items:
            self._show_row(image)

    def _show_row(self, image: Path) -> None:
        """Bring what the list says about an image up to date."""
        item, location = self._items[image], self._locations.get(image)
        source = location.source if location else "unknown" if image in self._locations else ""
        item.setText(POSITION, source[:1].upper() + source[1:])
        if image in self._outcomes:
            status, details = self._outcomes[image]
        elif self._target(image).exists():
            status, details = "done", "Done earlier"
        else:
            status, details = "", ""
        item.setIcon(RESULT, QgsApplication.getThemeIcon(ICONS[status]) if status else QIcon())
        item.setText(RESULT, details)
        for column in POSITION, RESULT:
            item.setToolTip(column, item.text(column))

    def _refresh(self) -> None:
        """Show, hide and enable everything according to the current state."""
        installed = runtime.is_installed()
        self._locked &= self._jobs.busy  # it ends with the job, however that ends
        self._setup_box.setVisible(not installed)
        self._setup_box.setEnabled(not self._jobs.busy)
        for widget in self._list_buttons, self._settings, self._options:
            widget.setEnabled(not self._locked)
        self._online_hint.setVisible(len(self._items) > MANY and self._reference.is_online())
        self._remove_button.setEnabled(bool(self._table.selectedItems()))
        self._panel_button.setEnabled(installed and self._selected_image() is not None)
        self._start_button.setEnabled(installed and bool(self._items) and not self._jobs.busy)

    # --- positions ---

    def _look_up_positions(self, then: Callable[[], None] = lambda: None) -> None:
        """Find out what is known about the positions of all images."""
        images, index_path, crs = list(self._items), self._index.filePath(), default_crs()

        def work(job: Job) -> dict[Path, Optional[Location]]:
            index = Index(Path(index_path), images, crs) if index_path else None
            locations: dict[Path, Optional[Location]] = {}
            for i, image in enumerate(images):
                job.report(i / len(images))
                try:
                    locations[image] = (index and index.locate(image)) or locate_image(image, crs)
                except RuntimeError:  # unreadable; georeferencing will tell why
                    locations[image] = None
            return locations

        def done(locations: dict[Path, Optional[Location]]) -> None:
            self._locations = {image: location or self._answers.get(image) for image, location in locations.items()}
            self._show_rows()
            then()

        self._locations = {}
        if images:
            self._jobs.run("Looking up positions", work, done)

    def _location_of(self, image: Path) -> Optional[Location]:
        location = self._locations.get(image)
        return location and location.assuming(self._width.value())

    def _show_on_map(self, image: Path) -> None:
        """Zoom to the result, or to where the image is supposed to be."""
        target, location = self._target(image), self._location_of(image)
        if target.exists():
            layers = [layer for _, layer in find_layers([target])] or [add_result(target, image)]
            place = QgsReferencedRectangle(layers[0].extent(), layers[0].crs())
        elif location:
            view = location.view
            place = QgsReferencedRectangle(
                QgsRectangle.fromCenterAndSize(QgsPointXY(view.x, view.y), view.width, view.height), matching_crs()
            )
        else:
            return
        try:
            self._canvas.setReferencedExtent(place)
            self._canvas.refresh()
        except QgsCsException:
            self._jobs.warn("The coordinate system of the project doesn't cover this place.")

    def _position_by_hand(self) -> None:
        image = self._selected_image()
        target = self._target(image)
        with suppress(OSError):  # the panel will say so if the folder is missing
            target.parent.mkdir(parents=True, exist_ok=True)
        if self._open_in_panel(image, target):
            self._outcomes.pop(image, None)
            self._by_hand.add(image)
        else:
            self._jobs.warn("The panel is still busy with another image.")

    # --- georeferencing ---

    def _start(self) -> None:
        """Look up the positions once more, as the list may have been corrected in the meantime, and begin."""
        self._locked = True
        self._look_up_positions(then=self._georeference)

    def _georeference(self) -> None:
        images = [image for image in self._items if self._replace.isChecked() or not self._target(image).exists()]
        if not images:
            self._jobs.say("All images have been georeferenced.")
            return
        choice, assistant = self._unknown.currentData(), None
        unknown = [image for image in images if not self._locations.get(image)]
        if unknown and choice == "model":
            assistant = VisionDialog.ask(unknown, self)
            if not assistant:
                return
        try:
            basemaps = self._reference.basemaps(images)
        except GeoreferencingError as error:
            self._jobs.warn(str(error))
            return
        folder, options, use_gpu = self._folder.filePath(), self._options.options(), self._options.use_gpu()
        locations = {image: self._location_of(image) for image in images}
        extent, crs = self._canvas.extent(), self._canvas.mapSettings().destinationCrs()
        save_points = self._save_points.isChecked()

        def work(job: Job) -> None:
            def locate(image: Path) -> Optional[Location]:
                if locations[image] or choice == "skip":
                    return locations[image]
                if choice == "model":
                    return assistant.locate(image, job.check)
                view = view_from_extent(extent, crs, camera_rotation(image))
                return view and Location(view, "Map window")

            network = runtime.load_network(use_gpu)
            for outcome in georeference_many(
                images, Path(folder) if folder else None, locate, basemaps, network, options, save_points, job.report
            ):
                job.interim.emit(outcome)

        for image in images:
            self._outcomes.pop(image, None)
            self._show_row(image)
        self._hidden = remove_layers({self._target(image) for image in images})
        self._locked = True
        self._jobs.run(
            f"Georeferencing {len(images)} images",
            work,
            lambda _: self._finish(images),
            partial(self._take, assistant is not None),
            lambda: self._finish(images),
        )

    def _take(self, asked_model: bool, outcome: Outcome) -> None:
        """Show what has become of one image."""
        image, target, location, solution, error = outcome
        self._outcomes[image] = outcome.status, f"{outcome.status.capitalize()}: {error or solution.describe()}"
        if asked_model and location and not self._locations.get(image):
            self._locations[image] = self._answers[image] = location
        if (solution and self._add_layers.isChecked()) or target in self._hidden:
            self._hidden.discard(target)
            add_result(target, image)
        self._show_row(image)
        self._table.scrollToItem(self._items[image])

    def _finish(self, images: Sequence[Path]) -> None:
        for image in images:
            if self._target(image) in self._hidden:
                add_result(self._target(image), image)
        self._hidden = set()
        self._show_rows()
        found = [self._outcomes[image][0] for image in images if image in self._outcomes]
        if found:
            counts = ", ".join(f"{found.count(status)} {status}" for status in ICONS if status in found)
            self._jobs.say(f"{counts}. Details are in {REPORT} next to the results.")

    # --- choosing files ---

    def _choose_images(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(
            self, "Add images", "", QgsProviderRegistry.instance().fileRasterFilters()
        )
        self.add([Path(name) for name in names])

    def _choose_folder(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Add all images in a folder and its subfolders")
        if name:
            self.add([Path(name)])

    def dragEnterEvent(self, event) -> None:
        if not self._locked:
            accept_files(event)

    def dropEvent(self, event) -> None:
        self.add(accept_files(event))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self._refresh()  # the panel may have done the download, ...
            for image in self._by_hand & self._items.keys():  # ... or georeferenced these images
                self._show_row(image)
