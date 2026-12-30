"""Shortcuts for building layouts."""

from pathlib import Path
from typing import Any, Callable

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QLayout, QPushButton, QSlider, QVBoxLayout, QWidget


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


def dropped_files(event) -> list[Path]:
    """The files that a drag and drop event brings."""
    return [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]


def _filled(layout: QLayout, *widgets: QWidget) -> QWidget:
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    box = QWidget()
    box.setLayout(layout)
    return box
