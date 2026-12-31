"""What the panel and the batch dialog have in common: the download, the reference map and the options."""

from collections.abc import Collection
from pathlib import Path
from typing import Optional

from qgis.core import QgsCoordinateReferenceSystem, QgsMapLayerType, QgsProject, QgsSettings
from qgis.gui import QgsCollapsibleGroupBox, QgsMapCanvas, QgsProjectionSelectionWidget
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import QCheckBox, QComboBox, QFormLayout, QWidget

from ..core import runtime
from ..core.basemaps import Basemap, automatic_sources, matching_crs, tile_sources
from ..core.errors import GeoreferencingError
from ..core.georeferencer import Options
from ..core.transforms import TRANSFORMS
from .jobs import JobBox
from .layers import RESULT_OF
from .widgets import button, column, text_label

SETTINGS = "magic_georeferencer/"

RESAMPLING = {
    "cubic": "Cubic",
    "bilinear": "Bilinear",
    "lanczos": "Lanczos (sharpest)",
    "nearest": "Nearest neighbour (keeps colours)",
}
COMPRESSION = {"lossless": "Lossless", "jpeg": "JPEG (much smaller)"}


class RememberingCombo(QComboBox):
    """A combo box that keeps the chosen key in the settings."""

    def __init__(self, setting: str, choices: dict[str, str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setting = SETTINGS + setting
        self.set_choices(choices, QgsSettings().value(self._setting, ""))
        self.activated.connect(lambda: QgsSettings().setValue(self._setting, self.currentData()))

    def set_choices(self, choices: dict[str, str], current: Optional[str]) -> None:
        self.clear()
        for key, label in choices.items():
            self.addItem(label, key)
        self.setCurrentIndex(max(self.findData(current), 0))


class ReferenceCombo(RememberingCombo):
    """What to match images with: online maps, or something from the project."""

    def __init__(self, canvas: QgsMapCanvas, parent: Optional[QWidget] = None):
        self._canvas = canvas
        super().__init__("reference", self._choices(), parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        names = " or ".join(source.name for source in automatic_sources())
        self.setToolTip(f"The best online map is {names}, whichever matches better.")

    def showPopup(self) -> None:
        self.set_choices(self._choices(), self.currentData())  # layers may have come or gone
        super().showPopup()

    def is_online(self) -> bool:
        return self.currentData() in {"automatic", *tile_sources()}

    def basemaps(self, images: Collection[Path]) -> list[Basemap]:
        """What to match these images with, which is not what the plugin has made of them earlier."""
        choice = self.currentData()
        if choice == "automatic":
            return [source.basemap() for source in automatic_sources()]
        if choice == "visible":
            names = {str(image) for image in images}
            layers = [layer for layer in self._canvas.layers() if layer.customProperty(RESULT_OF) not in names]
            if not layers:
                raise GeoreferencingError("There is no visible layer in the map to match with.")
            return [Basemap("the visible layers", layers)]
        if choice in tile_sources():
            return [tile_sources()[choice].basemap()]
        layer = QgsProject.instance().mapLayer(choice)
        if layer is None:
            raise GeoreferencingError(f"The layer {self.currentText()} is no longer in the project.")
        return [Basemap(layer.name(), [layer])]

    @staticmethod
    def _choices() -> dict[str, str]:
        layers = [
            layer for layer in QgsProject.instance().mapLayers().values() if layer.type() == QgsMapLayerType.RasterLayer
        ]
        return {
            "automatic": "Best online map",
            **{key: source.name for key, source in tile_sources().items()},
            "visible": "Visible layers of the map",
            **{
                layer.id(): f"Layer: {layer.name()}" for layer in sorted(layers, key=lambda layer: layer.name().lower())
            },
        }


class OptionsBox(QgsCollapsibleGroupBox):
    """What most users never need to change."""

    changed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__("Options", parent)
        self._transformation = QComboBox()
        self._transformation.addItem("Automatic", "auto")
        for kind, transform in TRANSFORMS.items():
            self._transformation.addItem(transform.label, kind)
        self._transformation.setToolTip("Automatic picks the simplest transformation that fits the matches well.")
        self._crs = QgsProjectionSelectionWidget()
        self._crs.setOptionVisible(QgsProjectionSelectionWidget.CrsOption.CrsNotSet, True)
        self._crs.setOptionVisible(QgsProjectionSelectionWidget.CrsOption.ProjectCrs, False)
        self._crs.setNotSetText("Project CRS")
        self._crs.setCrs(QgsCoordinateReferenceSystem())
        self._resampling = RememberingCombo("resampling", RESAMPLING)
        self._compression = RememberingCombo("compression", COMPRESSION)
        self._gpu = QCheckBox("Use the graphics card (experimental)")
        self._gpu.setChecked(QgsSettings().value(SETTINGS + "use_gpu", False, type=bool))
        self._gpu.hide()

        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for label, widget in (
            ("Transformation", self._transformation),
            ("Coordinate system", self._crs),
            ("Resampling", self._resampling),
            ("Compression", self._compression),
        ):
            widget.setMinimumWidth(80)  # long texts must not widen the panel
            form.addRow(label, widget)
        form.addRow(self._gpu)
        self.setCollapsed(True)
        self.collapsedStateChanged.connect(lambda: self._gpu.setVisible(runtime.gpu_available()))

        for combo in self._transformation, self._resampling, self._compression:
            combo.activated.connect(lambda: self.changed.emit())
        self._crs.crsChanged.connect(lambda: self.changed.emit())
        self._gpu.toggled.connect(lambda checked: QgsSettings().setValue(SETTINGS + "use_gpu", checked))

    def options(self) -> Options:
        crs = self._crs.crs()
        return Options(
            crs if crs.isValid() else default_crs(),
            self._transformation.currentData(),
            self._resampling.currentData(),
            self._compression.currentData(),
        )

    def forget_transformation(self) -> None:
        """Go back to the automatic choice: what suits one image needn't suit the next one."""
        self._transformation.setCurrentIndex(0)

    def use_gpu(self) -> bool:
        return self._gpu.isChecked()


def setup_box(jobs: JobBox) -> QWidget:
    """Explains and starts the download that is needed once."""
    text = text_label(
        "<b>One download before you start</b><br>Images are matched with maps by a neural network, which runs "
        "on your computer. It needs two files, about 90 MB together: ONNX Runtime from pypi.org and the "
        "MatchAnything model from huggingface.co. They are kept in your QGIS profile."
    )
    return column(
        text,
        button("Download", lambda: jobs.run("Downloading", lambda job: runtime.install(job.report), lambda _: None)),
    )


def default_crs() -> QgsCoordinateReferenceSystem:
    """The coordinate system of the project, or that of web maps if it has none."""
    crs = QgsProject.instance().crs()
    return crs if crs.isValid() else matching_crs()
