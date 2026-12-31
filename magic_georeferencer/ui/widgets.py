"""Shortcuts for building layouts."""

import os
from pathlib import Path
from typing import Any, Callable

from qgis.core import QgsMimeDataUtils
from qgis.gui import QgsFileWidget
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QLayout, QPushButton, QSlider, QVBoxLayout, QWidget


class FileField(QgsFileWidget):
    """Like the original, except that layers dropped on it stay in the project."""

    def __init__(self):
        super().__init__()
        self.lineEdit().setAcceptDrops(False)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        files = accept_files(event)
        wants_folder = self.storageMode() == QgsFileWidget.StorageMode.GetDirectory
        if len(files) != 1 or files[0].is_dir() != wants_folder:
            event.ignore()  # the window behind it may know what to do

    def dropEvent(self, event) -> None:
        self.setFilePath(str(accept_files(event)[0]))


def text_label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    return label


def button(text: str, action: Callable[[], Any], tooltip: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setAutoDefault(False)
    widget.setToolTip(tooltip)
    widget.clicked.connect(lambda: action())
    return widget


def opacity_slider(percent: int, action: Callable[[float], None]) -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(percent)
    slider.setToolTip("Opacity")
    slider.valueChanged.connect(lambda value: action(value / 100))
    return slider


def row(*widgets: QWidget) -> QWidget:
    return _filled(QHBoxLayout(), *widgets)


def column(*widgets: QWidget) -> QWidget:
    return _filled(QVBoxLayout(), *widgets)


def form(*rows: tuple[str, QWidget]) -> QWidget:
    layout = QFormLayout()
    layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for label, widget in rows:
        layout.addRow(label, widget)
    return _filled(layout)


def accept_files(event) -> list[Path]:
    """Accept a drag and drop event if it brings files or folders, also from the browser or the layers of QGIS."""
    data = event.mimeData()
    names = [url.toLocalFile() for url in data.urls()] or [uri.uri for uri in QgsMimeDataUtils.decodeUriList(data)]
    files = [Path(name) for name in names if os.path.exists(name)]
    if files:
        event.setDropAction(Qt.DropAction.CopyAction)  # QGIS removes layers that are moved elsewhere
        event.accept()
    return files


def _filled(layout: QLayout, *widgets: QWidget) -> QWidget:
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    box = QWidget()
    box.setLayout(layout)
    return box
