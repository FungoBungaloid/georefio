"""Connects the plugin to QGIS: menu, toolbar, layer menu, Processing toolbox and log."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from qgis.core import Qgis, QgsApplication, QgsMapLayerType, QgsMessageLog, QgsProviderRegistry
from qgis.PyQt.QtCore import QSysInfo, Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.utils import pluginMetadata

logger = logging.getLogger(__package__)

NAME = "Magic Georeferencer"


class LogHandler(logging.Handler):
    """Shows what the modules of the plugin log in the panel "Log Messages" of QGIS."""

    def emit(self, record: logging.LogRecord) -> None:
        level = Qgis.MessageLevel.Warning if record.levelno >= logging.WARNING else Qgis.MessageLevel.Info
        QgsMessageLog.logMessage(self.format(record), NAME, level, False)


class Plugin:
    """Everything else is imported when it is first used, to keep the start of QGIS fast."""

    def __init__(self, iface):
        self._iface = iface  # None if there is no user interface, as in qgis_process
        self._menu_actions: list[QAction] = []
        self._panel = self._batch = self._provider = None
        self._log_handler = LogHandler()
        logger.setLevel(logging.INFO)
        logger.addHandler(self._log_handler)

    def initProcessing(self) -> None:
        from .processing_provider import Provider

        self._provider = Provider()
        QgsApplication.processingRegistry().addProvider(self._provider)

    def initGui(self) -> None:
        version, system = pluginMetadata(__package__, "version"), QSysInfo.prettyProductName()
        logger.info("Version %s in QGIS %s on %s", version, Qgis.QGIS_VERSION, system)  # for reports of problems
        self.initProcessing()
        icon, window = QIcon(str(Path(__file__).with_name("icon.png"))), self._iface.mainWindow()
        self._panel_action = QAction(icon, "Georeference an Image…", window)
        self._panel_action.setToolTip(NAME)
        self._panel_action.triggered.connect(self._toggle_panel)
        batch_action = QAction(icon, "Georeference Many Images…", window)
        batch_action.triggered.connect(lambda: self._open_batch(()))
        self._menu_actions = [self._panel_action, batch_action]
        for action in self._menu_actions:
            self._iface.addPluginToRasterMenu(NAME, action)
        self._iface.addToolBarIcon(self._panel_action)
        self._layer_action = QAction(icon, "Georeference with " + NAME, window)
        self._layer_action.triggered.connect(self._georeference_layer)
        self._iface.addCustomActionForLayerType(self._layer_action, "", QgsMapLayerType.RasterLayer, True)

    def unload(self) -> None:
        logger.removeHandler(self._log_handler)
        if self._provider:
            QgsApplication.processingRegistry().removeProvider(self._provider)
        if not self._iface:
            return
        for action in self._menu_actions:
            self._iface.removePluginRasterMenu(NAME, action)
        self._iface.removeToolBarIcon(self._panel_action)
        self._iface.removeCustomActionForLayerType(self._layer_action)
        if self._panel:
            self._iface.removeDockWidget(self._panel)
            self._panel.unload()
        if self._batch:
            self._batch.unload()

    def _open_panel(self, image: Optional[Path] = None, target: Optional[Path] = None) -> bool:
        """Show the panel. Returns whether it has opened the image."""
        if not self._panel:
            from .ui.panel import Panel

            self._panel = Panel(self._iface, self._open_batch)
            if not self._iface.mainWindow().restoreDockWidget(self._panel):  # to where it was the last time
                self._iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._panel)
        self._panel.setUserVisible(True)
        return image is not None and self._panel.open(image, target)

    def _toggle_panel(self) -> None:
        if self._panel and self._panel.isUserVisible():
            self._panel.setUserVisible(False)
        else:
            self._open_panel()

    def _open_batch(self, images: Sequence[Path]) -> None:
        if not self._batch:
            from .ui.batch_dialog import BatchDialog

            self._batch = BatchDialog(self._iface, self._open_panel)
        self._batch.show()
        self._batch.raise_()
        self._batch.add(images)

    def _georeference_layer(self) -> None:
        layer = self._iface.activeLayer()
        path = QgsProviderRegistry.instance().decodeUri(layer.providerType(), layer.source()).get("path")
        if path and Path(path).is_file():
            self._open_panel(Path(path))
        else:
            self._iface.messageBar().pushWarning(NAME, f"{layer.name()} is not an image file.")
