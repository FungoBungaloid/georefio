"""Consent and settings for asking a vision model where images are."""

from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Optional

from qgis.gui import QgsPasswordLineEdit
from qgis.PyQt.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QWidget

from ..core.vision import SERVICES, Assistant


class VisionDialog(QDialog):
    """Shown every time before images are sent to a service."""

    def __init__(self, images: Sequence[Path], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Ask a vision model")
        self.setMinimumWidth(400)
        what = escape(images[0].name) if len(images) == 1 else f"{len(images)} images"
        text = QLabel(
            f"A vision model can estimate where an image is from place names and shapes. For this, a reduced copy "
            f"of <b>{what}</b> is sent to the service you choose, which may charge you for it."
        )
        text.setWordWrap(True)
        self._service = QComboBox()
        for key, service in SERVICES.items():
            self._service.addItem(service.label, key)
        self._model, self._url, self._key = QLineEdit(), QLineEdit(), QgsPasswordLineEdit()
        self._key.setToolTip("Kept encrypted in the authentication database of QGIS")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.addButton("Send", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow(text)
        for label, widget in (
            ("Service", self._service),
            ("Model", self._model),
            ("Address", self._url),
            ("API key", self._key),
        ):
            form.addRow(label, widget)
        form.addRow(buttons)

        self._show(Assistant.from_settings())
        self._service.activated.connect(lambda: self._show(Assistant.from_settings(self._service.currentData())))

    @classmethod
    def ask(cls, images: Sequence[Path], parent: Optional[QWidget] = None) -> Optional[Assistant]:
        """The model to use if the user agrees to send the images to it."""
        dialog = cls(images, parent)
        if not dialog.exec():
            return None
        assistant = Assistant(
            dialog._service.currentData(), dialog._url.text(), dialog._model.text(), dialog._key.text()
        )
        assistant.save()
        return assistant

    def _show(self, assistant: Assistant) -> None:
        self._service.setCurrentIndex(self._service.findData(assistant.service))
        self._model.setText(assistant.model)
        self._url.setText(assistant.url)
        self._key.setText(assistant.key)
