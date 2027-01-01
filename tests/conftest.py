"""Starts QGIS for the tests, with a new, empty user profile.

Run them with the Python of QGIS: ``python -m pytest``. Tests that need the matching model
are only run with ``--model``. It is downloaded to ``tests/.model`` the first time.
"""

import gc
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

PROFILE = tempfile.TemporaryDirectory()
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QGIS_CUSTOM_CONFIG_PATH"] = PROFILE.name

import town  # noqa: E402
from qgis.core import QgsApplication, QgsProject, QgsRasterLayer, QgsSettings  # noqa: E402
from qgis.gui import QgisInterface, QgsLayerTreeMapCanvasBridge, QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import QCoreApplication, QEventLoop  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402

from magic_georeferencer import processing_provider  # noqa: E402
from magic_georeferencer.core import batch, runtime  # noqa: E402
from magic_georeferencer.core.aligner import Points  # noqa: E402
from magic_georeferencer.core.georeferencer import Match  # noqa: E402
from magic_georeferencer.core.raster import image_size  # noqa: E402
from magic_georeferencer.ui import panel  # noqa: E402

MODEL = Path(__file__).parent / ".model"


def pytest_addoption(parser):
    parser.addoption("--model", action="store_true", help="also run tests that need the matching model")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--model"):
        for item in items:
            if "network" in item.fixturenames:
                item.add_marker(pytest.mark.skip(reason="needs --model"))


@pytest.fixture(scope="session", autouse=True)
def qgis():
    application = QgsApplication([], True)
    application.initQgis()
    # Without a password for its encrypted storage, QGIS would ask for one, or wait for the keychain of macOS forever.
    QgsApplication.authManager().setMasterPassword("password of the tests", True)
    yield application
    gc.collect()  # QGIS can crash if Python deletes layers after this, as happened on macOS
    application.exitQgis()


@pytest.fixture(autouse=True)
def clean_project():
    yield
    QgsProject.instance().clear()
    QgsSettings().clear()


@pytest.fixture(scope="session")
def network():
    """The real matching network."""
    home = runtime.home
    runtime.home = lambda: MODEL
    try:
        runtime.install()
        yield runtime.load_network()
    finally:
        runtime.home = home
        runtime._load.cache_clear()


@pytest.fixture(scope="session")
def map_file(tmp_path_factory) -> Path:
    return town.save_map(tmp_path_factory.mktemp("map") / "town.tif")


@pytest.fixture
def map_layer(map_file) -> QgsRasterLayer:
    layer = QgsRasterLayer(str(map_file), "Town")
    QgsProject.instance().addMapLayer(layer)
    QgsProject.instance().setCrs(layer.crs())
    return layer


@pytest.fixture
def plan(tmp_path) -> Path:
    """An old plan of the town, turned by 100 degrees. Many file names have umlauts or accents, so this one does."""
    return town.save_plan(tmp_path / "Köniz 1890.jpg", rotation=100)


@pytest.fixture
def known_answer(monkeypatch):
    """Makes the batch, the panel and Processing find the position of `plan` without the network."""

    def match_image(image, location, basemaps, network, progress=lambda fraction, message: None):
        progress(0.5, "Thinking")
        size = np.array(image_size(image))
        pixels = np.random.default_rng(0).uniform((0, 0), size, (400, 2))
        points = Points(pixels, town.true_position(pixels, 100), np.ones(len(pixels)))
        return Match(image, size, points, basemaps[0].name, basemaps[0].transform_context, certain=True)

    for module in batch, panel, processing_provider:
        monkeypatch.setattr(module, "match_image", match_image)
    monkeypatch.setattr(runtime, "is_installed", lambda: True)
    monkeypatch.setattr(runtime, "gpu_available", lambda: False)
    monkeypatch.setattr(runtime, "load_network", lambda use_gpu=False: None)


@pytest.fixture
def iface():
    """The part of the QGIS window that the plugin deals with."""
    window = QMainWindow()
    canvas = QgsMapCanvas()
    window.setCentralWidget(canvas)
    window.resize(1000, 700)
    window.show()
    bridge = QgsLayerTreeMapCanvasBridge(QgsProject.instance().layerTreeRoot(), canvas)
    iface = MagicMock(spec=QgisInterface)
    iface.mainWindow.return_value, iface.mapCanvas.return_value = window, canvas
    iface.addDockWidget.side_effect = window.addDockWidget
    yield iface
    QgsApplication.taskManager().cancelAll()
    del bridge
    window.close()
    window.deleteLater()
    QCoreApplication.processEvents()


@pytest.fixture
def wait():
    """Lets QGIS work until a condition is true."""

    def wait(condition, seconds: float = 20):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, "this takes too long"
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

    return wait
