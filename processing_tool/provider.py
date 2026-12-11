"""
QgsProcessingProvider for Magic Georeferencer.

Registers the plugin algorithms under the "Magic Georeferencer" group in the
Processing Toolbox. The provider itself is lightweight: it only imports the
algorithm definition (parameters, help), never the model or GDAL pipeline.
"""

from pathlib import Path

from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsProcessingProvider

from .batch_georeference_algorithm import BatchGeoreferenceAlgorithm


class MagicGeoreferencerProvider(QgsProcessingProvider):
    """Processing provider exposing Magic Georeferencer batch algorithms."""

    def __init__(self):
        super().__init__()
        icon_path = Path(__file__).resolve().parent.parent / 'icon.png'
        self._icon = QIcon(str(icon_path)) if icon_path.exists() else QIcon()

    def id(self):
        """Unique provider id (used by QgsProcessingRegistry)."""
        return 'magic_georeferencer'

    def name(self):
        """Short, human readable provider name (Toolbox group title)."""
        return 'Magic Georeferencer'

    def longName(self):
        return 'Magic Georeferencer - AI batch georeferencing'

    def icon(self):
        return self._icon

    def load(self):
        """Load the provider and guard against a QGIS Processing core bug.

        While this provider is active we wrap processing.execAlgorithmDialog so
        that running an algorithm from history cannot crash with "wrapped C/C++
        object of type AlgorithmDialog has been deleted" (QGIS bug #16858).
        See processing_dialog_compat.py for details.
        """
        ok = super().load()
        if ok:
            try:
                from . import processing_dialog_compat
                processing_dialog_compat.install()
            except Exception:
                # The guard is a convenience; never block provider loading.
                pass
        return ok

    def unload(self):
        """Remove the execAlgorithmDialog guard when the provider is removed."""
        try:
            from . import processing_dialog_compat
            processing_dialog_compat.uninstall()
        except Exception:
            pass
        super().unload()

    def loadAlgorithms(self):
        self.addAlgorithm(BatchGeoreferenceAlgorithm())

    def supportsNonFileBasedOutput(self):
        return False
