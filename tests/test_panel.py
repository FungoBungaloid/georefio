"""The panel, from choosing an image to correcting its result."""

import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import town
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsDirectoryItem,
    QgsMimeDataUtils,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
)
from qgis.PyQt.QtCore import QMimeData, Qt
from qgis.PyQt.QtWidgets import QFileDialog, QMessageBox
from ui import choose, drop, files, follow, press, text_of

from magic_georeferencer.core import runtime
from magic_georeferencer.core.aligner import View
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.georeferencer import Match, Solution
from magic_georeferencer.core.locations import Location
from magic_georeferencer.core.transforms import TRANSFORMS
from magic_georeferencer.ui.panel import Panel, VisionDialog

MIDDLE = town.LEFT + town.SIZE / 2, town.TOP - town.SIZE / 2


@pytest.fixture
def panel(iface, known_answer, wait):
    panel = Panel(iface, MagicMock())
    iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, panel)
    wait(panel.isVisible)
    yield panel
    panel.unload()


def layers(name: str) -> list:
    return QgsProject.instance().mapLayersByName(name)


def is_shown(layer) -> bool:
    return QgsProject.instance().layerTreeRoot().findLayer(layer.id()).itemVisibilityChecked()


@pytest.fixture
def positioned(panel, iface, map_layer, plan, wait):
    """The panel with the plan above the map."""
    panel.open(plan)
    wait(lambda: "Georeference" in text_of(panel).splitlines())
    x, y = MIDDLE
    iface.mapCanvas().setExtent(QgsRectangle(x - 1200, y - 1200, x + 1200, y + 1200))
    choose(panel, "Visible layers of the map")
    return panel


def test_from_an_image_to_its_result(positioned, plan, wait):
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    assert "of the image matches the visible layers" in text_of(positioned)
    (result,) = layers("Köniz 1890_georef")
    assert result.extent().center().x() == pytest.approx(MIDDLE[0], abs=5)
    assert result.crs() == QgsProject.instance().crs()
    assert Path(result.source()) == plan.with_name("Köniz 1890_georef.tif")


def test_other_options_change_the_result_without_matching_again(positioned, monkeypatch, wait):
    press(positioned, "Georeference")
    wait(lambda: "Transformation: Affine" in text_of(positioned))
    monkeypatch.setattr("magic_georeferencer.ui.panel.match_image", None)
    positioned._options.setCollapsed(False)
    choose(positioned, TRANSFORMS["similarity"].label)
    wait(lambda: "Transformation: Similarity" in text_of(positioned))
    positioned._options._crs.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    wait(lambda: [layer.crs().authid() for layer in layers("Köniz 1890_georef")] == ["EPSG:4326"])


def test_older_result_stays_if_writing_fails(positioned, monkeypatch, wait):
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    monkeypatch.setattr(Match, "write", MagicMock(side_effect=RuntimeError("The disk is full")))
    positioned._options.setCollapsed(False)
    choose(positioned, TRANSFORMS["affine"].label)
    wait(lambda: "⚠ The disk is full" in text_of(positioned))
    (result,) = layers("Köniz 1890_georef")
    positioned._result_opacity.setValue(40)
    assert result.opacity() == pytest.approx(0.4)


def test_result_that_should_be_checked(positioned, monkeypatch, wait):
    monkeypatch.setattr(Solution, "RELIABLE_COVERAGE", 1.1)
    press(positioned, "Georeference")
    wait(lambda: "Please check the result." in text_of(positioned))
    assert "Done." not in text_of(positioned)


def test_nothing_has_to_be_scrolled_sideways(positioned, iface, wait):
    iface.mainWindow().resizeDocks([positioned], [50], Qt.Orientation.Horizontal)
    positioned._options.setCollapsed(False)
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    area = positioned.widget()
    assert area.viewport().width() >= area.widget().minimumSizeHint().width()


def test_only_preferences_are_kept_for_the_next_image(positioned, plan):
    positioned._options.setCollapsed(False)
    choose(positioned, TRANSFORMS["affine"].label)
    choose(positioned, "Bilinear")
    positioned.open(plan)
    options = positioned._options.options()
    assert (options.transformation, options.resampling) == ("auto", "bilinear")


def test_names_are_not_taken_for_markup(positioned, map_layer, wait):
    map_layer.setName("Town <1900>")
    choose(positioned, "Visible layers of the map")  # updates the list
    choose(positioned, "Layer: Town <1900>")
    press(positioned, "Georeference")
    wait(lambda: "matches Town <1900>." in text_of(positioned))


def test_looking_at_the_matches(positioned, plan, wait):
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    press(positioned, "Show matches")
    (matches,) = layers("Matches of Köniz 1890.jpg")
    assert 80 <= matches.featureCount() <= 100  # one for each tenth of the width and height
    press(positioned, "Show matches")
    assert not layers("Matches of Köniz 1890.jpg")

    press(positioned, "Show matches")
    positioned.open(plan)  # or another image: it should be matched with the map, not with these points
    assert not layers("Matches of Köniz 1890.jpg")


def test_positioning_again(positioned, monkeypatch, wait):
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    press(positioned, "Show matches")
    press(positioned, "Position again")
    assert not layers("Matches of Köniz 1890.jpg")
    assert not is_shown(layers("Köniz 1890_georef")[0])  # it would cover the map

    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    (result,) = layers("Köniz 1890_georef")
    assert is_shown(result)


def test_control_points_get_the_name_that_the_georeferencer_looks_for(positioned, plan, monkeypatch, wait):
    press(positioned, "Georeference")
    wait(lambda: "Done." in text_of(positioned))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda parent, title, name, kinds: (name, kinds))
    press(positioned, "Save control points…")
    assert plan.with_name("Köniz 1890.jpg.points").exists()


def test_files_are_not_replaced_without_asking(positioned, plan, monkeypatch):
    target = plan.with_name("Köniz 1890_georef.tif")
    target.write_text("precious")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
    press(positioned, "Georeference")
    assert target.read_text() == "precious"

    positioned._target.setFilePath(str(plan))
    press(positioned, "Georeference")
    assert "the image itself is never changed" in text_of(positioned)

    positioned._target.setFilePath(str(plan.parent / "missing" / "result.tif"))
    press(positioned, "Georeference")
    assert "Can't write" in text_of(positioned)

    positioned._target.setFilePath("")
    press(positioned, "Georeference")
    assert "choose a file" in text_of(positioned)


def test_nothing_found(positioned, monkeypatch, wait):
    def match_image(*_):
        raise GeoreferencingError("The image and the map don't match.")

    monkeypatch.setattr("magic_georeferencer.ui.panel.match_image", match_image)
    press(positioned, "Georeference")
    wait(lambda: "⚠ The image and the map don't match." in text_of(positioned))
    press(positioned, "Georeference")  # may try again


def test_cancelling(positioned, plan, monkeypatch, wait):
    started, map_loaded = threading.Event(), threading.Event()

    def match_image(image, location, basemaps, network, progress):
        started.set()
        map_loaded.wait(10)
        progress(0.1, "Searching")

    monkeypatch.setattr("magic_georeferencer.ui.panel.match_image", match_image)
    press(positioned, "Georeference")
    wait(started.is_set)
    assert not positioned.open(plan)
    press(positioned, "Cancel")
    assert "Cancelling…" in text_of(positioned)
    map_loaded.set()
    wait(lambda: "Cancel" not in text_of(positioned))
    assert "⚠" not in text_of(positioned)
    press(positioned, "Georeference")


# --- finding the place ---


def test_empty_map(panel, plan, iface, wait):
    panel.open(plan)
    wait(lambda: "The map is empty" in text_of(panel))
    follow(panel, "add-map")
    assert layers("OpenStreetMap")
    wait(lambda: "Move and zoom the map" in text_of(panel))
    follow(panel, "search")
    iface.locatorSearch.assert_called_once_with("> ")


def test_images_with_a_known_position(panel, iface, map_layer, tmp_path, monkeypatch, wait):
    left, top = MIDDLE
    image = town.save(np.zeros((100, 200, 3), np.uint8), tmp_path / "a.tif", (left, 5, 0, top, 0, -5))
    panel.open(image)
    wait(lambda: "The position is known: georeferencing in the file" in text_of(panel))
    follow(panel, "go")
    wait(
        lambda: (
            iface.mapCanvas().extent().contains(QgsRectangle(MIDDLE[0], MIDDLE[1] - 500, MIDDLE[0] + 1000, MIDDLE[1]))
        )
    )
    assert panel._overlay.view() == pytest.approx(View(MIDDLE[0] + 500, MIDDLE[1] - 250, 1000, 500), abs=1)
    ask = MagicMock(return_value=None)
    monkeypatch.setattr(VisionDialog, "ask", ask)
    follow(panel, "ask")  # because it may be wrong, like the GPS position of an old map photographed in an archive
    ask.assert_called_once()


def test_photo_with_a_turned_camera(panel, map_layer, plan, monkeypatch, wait):
    monkeypatch.setattr("magic_georeferencer.ui.panel.camera_rotation", lambda _: 90)
    panel.open(plan)
    wait(lambda: "Georeference" in text_of(panel).splitlines())
    assert panel._overlay.view().rotation == pytest.approx(90)


def test_place_that_the_project_cannot_show(panel, iface, map_layer, tmp_path, wait):
    image = town.save(np.zeros((100, 200, 3), np.uint8), tmp_path / "a.tif", (MIDDLE[0], 5, 0, MIDDLE[1], 0, -5))
    other_side = QgsCoordinateReferenceSystem.fromProj("+proj=ortho +lat_0=-47 +lon_0=-172")
    iface.mapCanvas().setDestinationCrs(other_side)
    panel.open(image)
    wait(lambda: "The position is known" in text_of(panel))
    follow(panel, "go")
    assert "⚠ The coordinate system of the project doesn't cover this place." in text_of(panel)


def test_asking_a_vision_model(positioned, iface, monkeypatch, wait):
    location = Location(View(*MIDDLE, 700, 500, rotation=90, centred=False), "some-model: It says <b>Town</b>.")
    monkeypatch.setattr(VisionDialog, "ask", lambda *_: MagicMock(model="some-model", locate=lambda *_: location))
    follow(positioned, "ask")
    wait(lambda: "It says <b>Town</b>." in text_of(positioned))  # as it was written, not as markup
    assert iface.mapCanvas().extent().center().x() == pytest.approx(MIDDLE[0])
    assert positioned._overlay.view().rotation == pytest.approx(90)


@pytest.mark.parametrize("canvas_rotation", [0, 30])
def test_turning_the_image(positioned, iface, canvas_rotation):
    iface.mapCanvas().setRotation(canvas_rotation)
    before = positioned._overlay.view()
    assert before.rotation == pytest.approx(-canvas_rotation)
    press(positioned, "↻")
    after = positioned._overlay.view()
    assert after.rotation == pytest.approx(90 - canvas_rotation)
    assert (after.x, after.y) == pytest.approx((before.x, before.y))
    assert after.width / after.height == pytest.approx(before.width / before.height)


# --- the rest ---


def test_download_comes_first(panel, monkeypatch, wait):
    installed = False
    monkeypatch.setattr(runtime, "is_installed", lambda: installed)
    panel._refresh()
    assert "One download before you start" in text_of(panel)
    assert "Georeference" not in text_of(panel).splitlines()

    def fail(progress):
        raise GeoreferencingError("Download failed: no connection")

    monkeypatch.setattr(runtime, "install", fail)
    press(panel, "Download")
    wait(lambda: "⚠ Download failed: no connection" in text_of(panel))

    def install(progress):
        nonlocal installed
        progress(1, "Downloading")
        installed = True

    monkeypatch.setattr(runtime, "install", install)
    press(panel, "Download")
    wait(lambda: "One download" not in text_of(panel))


def test_opening_an_image_does_not_interrupt_the_download(panel, plan, monkeypatch, wait):
    installed, finish = False, threading.Event()

    def install(progress):
        nonlocal installed
        while not finish.wait(0.01):
            progress(0.5, "Downloading the matching model")
        installed = True

    monkeypatch.setattr(runtime, "is_installed", lambda: installed)
    monkeypatch.setattr(runtime, "install", install)
    panel._refresh()
    press(panel, "Download")
    panel.open(plan)
    finish.set()
    wait(lambda: "One download" not in text_of(panel))


def test_unreadable_image(panel, tmp_path, wait):
    broken = tmp_path / "broken.jpg"
    broken.write_text("not an image")
    panel.open(broken)
    wait(lambda: "⚠" in text_of(panel) and "broken.jpg" in text_of(panel))


@pytest.fixture(params=["panel", "field"])
def target(request, panel):
    """Where things are dropped."""
    return panel if request.param == "panel" else panel._file.lineEdit()


def test_dropping_files(target, panel, plan, tmp_path):
    drop(target, files(plan, tmp_path))
    panel._open_batch.assert_called_once_with([plan, tmp_path])
    drop(target, files(plan))
    assert panel._file.filePath() == str(plan)


def test_dropping_what_qgis_shows(target, panel, plan, tmp_path):
    folder = QgsDirectoryItem(None, "", str(tmp_path), str(tmp_path))
    drop(target, QgsMimeDataUtils.encodeUriList(folder.mimeUris()))
    panel._open_batch.assert_called_once_with([tmp_path])
    layer = QgsMimeDataUtils.Uri(QgsRasterLayer(str(plan)))
    drop(target, QgsMimeDataUtils.encodeUriList([layer]))
    assert panel._file.filePath() == str(plan)


def test_dropping_something_else(panel):
    with pytest.raises(AssertionError, match="not accepted"):
        drop(panel, QMimeData())
