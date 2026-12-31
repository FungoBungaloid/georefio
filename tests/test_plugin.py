"""How QGIS starts, uses and stops the plugin."""

import configparser
import gc
import json
import sys
import time
import weakref
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import town
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
)
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QCoreApplication, QEvent, Qt

import magic_georeferencer
from magic_georeferencer import processing_provider
from magic_georeferencer.core import runtime
from magic_georeferencer.core.basemaps import automatic_sources, tile_sources
from magic_georeferencer.core.errors import explain
from magic_georeferencer.core.raster import COMPRESSION, RESAMPLING
from magic_georeferencer.ui import options
from magic_georeferencer.ui.jobs import Job, JobBox

FOLDER = Path(magic_georeferencer.__file__).parent
EXTENT = f"{town.LEFT},{town.LEFT + 3000},{town.TOP - 3000},{town.TOP} [EPSG:3857]"


@pytest.fixture
def log():
    """What appears in the log panel of QGIS."""
    entries = []

    def remember(message, tag, _level):
        entries.append((tag, message))

    QgsApplication.messageLog().messageReceived.connect(remember)
    yield entries
    QgsApplication.messageLog().messageReceived.disconnect(remember)


@pytest.fixture
def plugin(iface, known_answer):
    plugin = magic_georeferencer.classFactory(iface)
    plugin.initGui()
    yield plugin
    plugin.unload()


def algorithm(name: str):
    return QgsApplication.processingRegistry().algorithmById(f"magic_georeferencer:{name}")


def test_menu(plugin, iface):
    for call in iface.addPluginToRasterMenu.call_args_list:
        call[0][1].trigger()
    assert plugin._panel.isVisible()
    assert plugin._batch.isVisible()
    toolbar_action = iface.addToolBarIcon.call_args[0][0]
    toolbar_action.trigger()
    assert not plugin._panel.isVisible()


def test_panel_returns_to_where_it_was(iface, known_answer):
    window, left = iface.mainWindow(), Qt.DockWidgetArea.LeftDockWidgetArea
    for _ in "first start of QGIS", "second start":
        plugin = magic_georeferencer.classFactory(iface)
        plugin.initGui()
        plugin._open_panel()
        area = window.dockWidgetArea(plugin._panel)
        window.addDockWidget(left, plugin._panel)
        plugin._panel.close()
        state = window.saveState()
        plugin.unload()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        window.restoreState(state)
    assert area == left


def test_layer_menu(plugin, iface, plan, wait):
    action = iface.addCustomActionForLayerType.call_args[0][0]
    iface.activeLayer.return_value = QgsRasterLayer(str(plan), "plan")
    action.trigger()
    wait(lambda: plugin._panel._image == plan)
    iface.activeLayer.return_value = automatic_sources()[0].layer()
    action.trigger()
    assert "is not an image file" in str(iface.messageBar().pushWarning.call_args)


def test_unloading(iface, known_answer):
    plugin = magic_georeferencer.classFactory(iface)
    plugin.initGui()
    assert algorithm("georeference")
    plugin._open_batch(())
    plugin._open_panel()
    plugin.unload()
    assert not algorithm("georeference")
    assert iface.removePluginRasterMenu.call_count == iface.addPluginToRasterMenu.call_count
    iface.removeToolBarIcon.assert_called_once()
    iface.removeCustomActionForLayerType.assert_called_once()
    iface.removeDockWidget.assert_called_once()


def test_unloading_while_working(iface, known_answer, wait, monkeypatch):
    """This happens when the plugin is updated. Nothing may reach the windows any more: they are gone."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, error, _traceback: errors.append(error))
    plugin = magic_georeferencer.classFactory(iface)
    plugin.initGui()
    plugin._open_batch(())
    plugin._open_panel()

    def work(job):
        while True:
            job.report(0.5, "Working")
            time.sleep(0.01)

    for window in plugin._batch, plugin._panel:
        window._jobs.run("Starting", work, lambda _: None)
        wait(lambda jobs=window._jobs: jobs._text.text() == "Working")
    plugin.unload()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    wait(lambda: not Job._unfinished)
    assert not errors


def test_jobs_let_go_of_everything_at_once(wait):
    """What is left to the garbage collector can outlast QGIS. If there are layers among it, QGIS crashes at the end."""
    box, done, layer = JobBox(), [], QgsVectorLayer("Point", "", "memory")
    used = weakref.ref(layer)
    gc.disable()
    try:
        box.run("Job", lambda job, layer=layer: None, done.append)
        del layer
        wait(lambda: done and not used())
    finally:
        gc.enable()


def test_cancelling_at_the_last_moment(monkeypatch, wait):
    """QGIS deletes a job as soon as it is finished, which is before its result gets through."""
    monkeypatch.setattr("magic_georeferencer.ui.jobs.QTimer", MagicMock())
    box = JobBox()
    box.run("Job", lambda job: None, lambda result: None)
    wait(lambda: sip.isdeleted(box._job))
    box.cancel()


def test_next_job_starts_when_qgis_is_done_with_the_last_one(wait):
    """QGIS sometimes drops a task that is added earlier, and it never starts."""
    jobs, manager, remaining = JobBox(), QgsApplication.taskManager(), []
    jobs.run("First job", lambda _: None, lambda _: remaining.append([task.description() for task in manager.tasks()]))
    wait(lambda: remaining)
    assert "First job" not in remaining[0]


def test_log(log, plugin):
    tag, message = log[0]
    assert tag == "Magic Georeferencer"
    assert f"in QGIS {Qgis.QGIS_VERSION}" in message
    try:
        raise ValueError("a surprise")
    except ValueError as error:
        assert "a surprise" in explain(error)
    assert "Traceback" in log[-1][1]


def test_without_user_interface():
    plugin = magic_georeferencer.classFactory(None)
    plugin.initProcessing()
    assert algorithm("download")
    plugin.unload()
    assert not algorithm("download")


# --- Processing ---


def run(plan, tmp_path, **parameters):
    outputs = {"IMAGE": str(plan), "OUTPUT": str(tmp_path / "out.tif"), "POINTS": str(tmp_path / "out.points")}
    context, feedback = QgsProcessingContext(), QgsProcessingFeedback()
    context.setProject(QgsProject.instance())
    results, successful = algorithm("georeference").run({**outputs, **parameters}, context, feedback)
    return results if successful else feedback.textLog()


def test_algorithm(plugin, plan, map_layer, tmp_path):
    results = run(plan, tmp_path, EXTENT=EXTENT, LAYERS=[map_layer], CRS="EPSG:2056", TRANSFORMATION="affine")
    assert QgsRasterLayer(results["OUTPUT"]).crs().authid() == "EPSG:2056"
    assert Path(results["POINTS"]).exists()
    assert results["COVERAGE"] > 0.9
    assert results["DEVIATION"] < 0.1


def test_algorithm_with_online_maps(plugin, plan, tmp_path, monkeypatch):
    used, match_image = [], processing_provider.match_image

    def match(image, location, basemaps, *others):
        used.append([basemap.name for basemap in basemaps])
        return match_image(image, location, basemaps, *others)

    monkeypatch.setattr(processing_provider, "match_image", match)
    run(plan, tmp_path, EXTENT=EXTENT)
    run(plan, tmp_path, EXTENT=EXTENT, REFERENCE="Esri World Imagery")
    assert used == [["OpenStreetMap", "Esri World Imagery"], ["Esri World Imagery"]]


def test_algorithm_takes_the_coordinate_system_of_the_project(plugin, plan, map_layer, tmp_path):
    positions = tmp_path / "positions.csv"
    positions.write_text("name,lon,lat\nKöniz 1890.jpg,7.45,46.94\n", encoding="utf-8")
    results = run(plan, tmp_path, POSITIONS=str(positions), LAYERS=[map_layer], POINTS=None)
    assert QgsRasterLayer(results["OUTPUT"]).crs() == QgsProject.instance().crs()


def test_algorithm_needs_a_position(plugin, plan, map_layer, tmp_path):
    assert "The position of the image is unknown" in run(plan, tmp_path, LAYERS=[map_layer])


def test_algorithm_needs_an_image_file(plugin, plan, tmp_path):
    assert "is not an image file" in run(plan, tmp_path, IMAGE=automatic_sources()[0].layer())


def test_download_algorithm(plugin, monkeypatch):
    monkeypatch.setattr(runtime, "install", lambda progress: progress(0.5, "Downloading"))
    feedback = QgsProcessingFeedback()
    assert algorithm("download").run({}, QgsProcessingContext(), feedback) == ({}, True)
    assert "Ready. The files are in" in feedback.textLog()


def test_help(plugin):
    guide = (FOLDER.parent / "docs" / "user-guide.md").read_text(encoding="utf-8")
    for name in "georeference", "download":
        text = algorithm(name).shortHelpString()
        assert text
        assert "\n " not in text
        section = algorithm(name).helpUrl().partition("#")[2]
        assert f"(#{section})" in guide  # it is in the table of contents


# --- files that come with the plugin ---


def test_metadata():
    metadata = configparser.ConfigParser()
    metadata.read(FOLDER / "metadata.txt", encoding="utf-8")
    general = metadata["general"]
    for key in "name", "description", "about", "version", "author", "email", "repository", "tracker":
        assert general[key]
    assert general["hasProcessingProvider"] == "yes"
    assert (FOLDER / general["icon"]).is_file()


def test_tile_sources():
    assert {source.kind for source in tile_sources().values()} == {"map", "imagery"}
    for source in json.loads((FOLDER / "config" / "tile_sources.json").read_text(encoding="utf-8")).values():
        assert source["url"].startswith("https://")
        assert source["attribution"]


def test_every_option_has_a_label():
    assert set(options.RESAMPLING) == set(RESAMPLING)
    assert set(options.COMPRESSION) == set(COMPRESSION)
