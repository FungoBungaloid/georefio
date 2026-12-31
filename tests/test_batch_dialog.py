"""The window for many images."""

import math
import re
import shutil
import threading
from unittest.mock import MagicMock

import pytest
import town
from qgis.core import QgsProject, QgsRectangle
from qgis.PyQt.QtCore import QPoint, Qt
from qgis.PyQt.QtTest import QTest
from ui import choose, drop, files, press, text_of

from magic_georeferencer.core import batch, runtime
from magic_georeferencer.core.aligner import View
from magic_georeferencer.core.batch import REPORT
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.locations import Location
from magic_georeferencer.ui import batch_dialog
from magic_georeferencer.ui.batch_dialog import POSITION, RESULT, BatchDialog, VisionDialog

MIDDLE = town.LEFT + town.SIZE / 2, town.TOP - town.SIZE / 2


@pytest.fixture
def images(plan):
    """Two copies of the plan. A table has the position of the first one."""
    second = plan.with_name("unlisted.jpg")
    shutil.copy(plan, second)
    table = f"image,x,y\nKöniz 1890,{MIDDLE[0]},{MIDDLE[1]}\n"
    plan.with_name("positions.csv").write_text(table, encoding="utf-8")
    return [plan, second]


@pytest.fixture
def dialog(iface, known_answer, map_layer, images, wait):
    dialog = BatchDialog(iface, MagicMock())
    dialog.show()
    choose(dialog, "Layer: Town")
    dialog._index.setFilePath(str(images[0].with_name("positions.csv")))
    dialog.add([images[0].parent])
    wait(lambda: rows(dialog, POSITION) == ["Listed in positions.csv", "Unknown"])
    yield dialog
    dialog.unload()


def rows(dialog, column: int) -> list[str]:
    return [dialog._table.topLevelItem(i).text(column) for i in range(dialog._table.topLevelItemCount())]


def select(dialog, row: int) -> None:
    dialog._table.clearSelection()
    dialog._table.topLevelItem(row).setSelected(True)


def results() -> list[str]:
    layers = QgsProject.instance().mapLayers().values()
    return sorted(layer.name() for layer in layers if layer.name().endswith("_georef"))


def test_download_in_the_panel(iface, known_answer, monkeypatch, wait):
    monkeypatch.setattr(runtime, "is_installed", lambda: False)
    dialog = BatchDialog(iface, MagicMock())
    dialog.show()
    assert "One download before you start" in text_of(dialog)
    iface.mainWindow().activateWindow()
    wait(iface.mainWindow().isActiveWindow)
    monkeypatch.setattr(runtime, "is_installed", lambda: True)
    dialog.activateWindow()
    wait(lambda: "One download before you start" not in text_of(dialog))
    dialog.unload()


def test_nothing_interrupts_the_search_for_images(dialog, images, monkeypatch, wait):
    """Or they would be missing without a word."""
    found = threading.Event()
    monkeypatch.setattr(
        "magic_georeferencer.ui.batch_dialog.find_images", lambda paths, check: paths if found.wait(10) else []
    )
    dialog.add([images[0].with_name("late.jpg")])
    assert not dialog._list_buttons.isEnabled()
    assert not dialog._settings.isEnabled()
    found.set()
    wait(lambda: rows(dialog, POSITION) == ["Listed in positions.csv", "Unknown", "Unknown"])
    assert dialog._list_buttons.isEnabled()


def test_dropping_files(iface, known_answer, images, wait):
    folder, table = images[0].parent, images[0].with_name("positions.csv")
    dialog = BatchDialog(iface, MagicMock())
    dialog.show()
    drop(dialog._index.lineEdit(), files(table))
    drop(dialog._folder.lineEdit(), files(folder))
    assert (dialog._index.filePath(), dialog._folder.filePath()) == (str(table), str(folder))
    drop(dialog._index.lineEdit(), files(folder))  # isn't a table
    wait(lambda: rows(dialog, POSITION) == ["Listed in positions.csv", "Unknown"])
    dialog.unload()


def test_images_from_several_folders_may_have_the_same_names(iface, plan, wait):
    another = plan.parent / "another" / plan.name
    another.parent.mkdir()
    shutil.copy(plan, another)
    dialog = BatchDialog(iface, MagicMock())
    dialog.add([plan.parent])
    wait(lambda: rows(dialog, POSITION) == ["Unknown", "Unknown"])
    assert dialog._target(another).parent == another.parent
    dialog.unload()


def test_images_without_a_position_are_left_out(dialog, images, wait):
    press(dialog, "Georeference")
    wait(lambda: "1 done, 1 failed" in text_of(dialog))
    done, failed = rows(dialog, RESULT)
    assert re.match(r"Done: \d+% of the image matches Town\.", done)
    assert failed == "Failed: The position is unknown."
    assert results() == ["Köniz 1890_georef"]
    folder = images[0].parent / "georeferenced"
    assert sorted(file.name for file in folder.iterdir()) == ["Köniz 1890_georef.tif", REPORT]

    press(dialog, "Georeference")  # tries only the other one again
    wait(lambda: "1 failed." in text_of(dialog))


def test_a_click_on_the_title_sorts_the_list(dialog, wait):
    press(dialog, "Georeference")
    wait(lambda: "1 done, 1 failed" in text_of(dialog))
    done, failed = rows(dialog, RESULT)
    header = dialog._table.header()
    title = QPoint(header.sectionViewportPosition(RESULT) + 20, header.height() // 2)
    for expected in [failed, done], [done, failed]:
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=title)
        assert rows(dialog, RESULT) == expected


@pytest.mark.parametrize("focus", [Qt.FocusPolicy.StrongFocus, Qt.FocusPolicy.TabFocus])
def test_starting_right_after_typing_the_size(dialog, focus, monkeypatch, wait):
    """The button takes the focus away from the number, except on Macs. Then it ends when everything is disabled."""
    widths = []

    def match_image(image, location, *_):
        widths.append(location.view.width)
        raise GeoreferencingError("That's enough.")

    monkeypatch.setattr(batch, "match_image", match_image)
    dialog._start_button.setFocusPolicy(focus)
    dialog.activateWindow()
    dialog._width.setFocus()
    wait(dialog._width.hasFocus)
    dialog._width.selectAll()
    QTest.keyClicks(dialog._width, "5000")
    press(dialog, "Georeference")
    wait(lambda: "2 failed" in text_of(dialog))
    assert widths == [pytest.approx(5000 / math.cos(math.radians(46.95)), rel=0.001)]
    assert dialog._list_buttons.isEnabled()


def test_searching_the_map_window(dialog, wait):
    choose(dialog, "Search what the map window shows")
    press(dialog, "Georeference")
    wait(lambda: "2 done" in text_of(dialog))
    assert results() == ["Köniz 1890_georef", "unlisted_georef"]

    press(dialog, "Georeference")
    wait(lambda: "All images have been georeferenced." in text_of(dialog))
    dialog._replace.setChecked(True)
    press(dialog, "Georeference")
    wait(lambda: "2 done" in text_of(dialog))
    assert results() == ["Köniz 1890_georef", "unlisted_georef"]


def test_asking_a_vision_model_only_about_unknown_images(dialog, images, monkeypatch, wait):
    asked = []

    def locate(image, check):
        asked.append(image)
        return Location(View(*MIDDLE, 100, 100), "some-model: It says “Town”.")

    ask = MagicMock(return_value=MagicMock(locate=locate))
    monkeypatch.setattr(VisionDialog, "ask", ask)
    choose(dialog, "Ask a vision model")
    press(dialog, "Georeference")
    wait(lambda: "2 done" in text_of(dialog))
    assert ask.call_args[0][0] == asked == images[1:]
    assert rows(dialog, POSITION)[1] == "Some-model: It says “Town”."

    dialog._replace.setChecked(True)
    press(dialog, "Georeference")  # remembers the answer
    wait(lambda: "2 done" in text_of(dialog))
    assert asked == images[1:]


def test_declining_to_ask_a_vision_model(dialog, monkeypatch, wait):
    ask = MagicMock(return_value=None)
    monkeypatch.setattr(VisionDialog, "ask", ask)
    choose(dialog, "Ask a vision model")
    press(dialog, "Georeference")
    wait(lambda: ask.called and dialog._settings.isEnabled())
    assert not dialog._jobs.busy
    assert rows(dialog, RESULT) == ["", ""]


def test_online_maps_are_not_for_large_jobs(dialog, monkeypatch):
    monkeypatch.setattr(batch_dialog, "MANY", 1)
    choose(dialog, "Best online map")
    assert "Online maps aren't made for so many images" in text_of(dialog)
    choose(dialog, "Layer: Town")
    assert "Online maps aren't made for so many images" not in text_of(dialog)


def test_cancelling(dialog, images, monkeypatch, wait):
    second, match_image = threading.Event(), batch.match_image

    def match(image, location, basemaps, network, progress):
        if image == images[0]:
            return match_image(image, location, basemaps, network, progress)
        second.set()
        while True:
            progress(0.1, "Searching")

    monkeypatch.setattr(batch, "match_image", match)
    choose(dialog, "Search what the map window shows")
    press(dialog, "Georeference")
    wait(second.is_set)
    dialog.close()  # doesn't stop it
    assert dialog._jobs.busy
    dialog.show()
    press(dialog, "Cancel")
    wait(lambda: "1 done. Details" in text_of(dialog))
    assert rows(dialog, RESULT)[1] == ""


def test_cancelling_keeps_older_results(dialog, monkeypatch, wait):
    press(dialog, "Georeference")
    wait(lambda: "1 done" in text_of(dialog))
    started = threading.Event()

    def match(image, location, basemaps, network, progress):
        started.set()
        while True:
            progress(0.1, "Searching")

    monkeypatch.setattr(batch, "match_image", match)
    dialog._replace.setChecked(True)
    press(dialog, "Georeference")
    wait(started.is_set)
    assert results() == []
    press(dialog, "Cancel")
    wait(lambda: results() == ["Köniz 1890_georef"])


def test_correcting_one_by_hand(dialog, images):
    select(dialog, 1)
    press(dialog, "Position by hand…")
    target = images[0].parent / "georeferenced" / "unlisted_georef.tif"
    dialog._open_in_panel.assert_called_once_with(images[1], target)
    assert target.parent.is_dir()
    assert "busy" not in text_of(dialog)
    dialog._open_in_panel.return_value = False
    press(dialog, "Position by hand…")
    assert "The panel is still busy" in text_of(dialog)


def test_showing_images_on_the_map(dialog, iface, wait):
    iface.mapCanvas().setExtent(QgsRectangle(0, 0, 10, 10))
    dialog._table.itemDoubleClicked.emit(dialog._table.topLevelItem(0), 0)
    assert iface.mapCanvas().extent().center().x() == pytest.approx(MIDDLE[0])
    dialog._add_layers.setChecked(False)
    press(dialog, "Georeference")
    wait(lambda: "1 done" in text_of(dialog))
    assert results() == []
    dialog._table.itemDoubleClicked.emit(dialog._table.topLevelItem(0), 0)
    assert results() == ["Köniz 1890_georef"]


def test_removing_images(dialog):
    select(dialog, 0)
    press(dialog, "Remove")
    assert rows(dialog, POSITION) == ["Unknown"]


def test_size_is_remembered(dialog, iface):
    height = dialog.height() + 50
    dialog.resize(dialog.width(), height)
    dialog.close()
    another = BatchDialog(iface, MagicMock())
    another.show()
    assert another.height() == height
    another.unload()


def test_useless_list_of_positions(dialog, images, wait):
    useless = images[0].with_name("useless.csv")
    useless.write_text("a,b\n1,2\n")
    dialog._index.setFilePath(str(useless))
    wait(lambda: "⚠ There are no positions in useless.csv" in text_of(dialog))
    press(dialog, "Georeference")
    assert "There are no positions" not in text_of(dialog)
    wait(lambda: "⚠ There are no positions in useless.csv" in text_of(dialog))
    assert rows(dialog, RESULT) == ["", ""]
    useless.write_text(f"a,x,y\nKöniz 1890,{MIDDLE[0]},{MIDDLE[1]}\n", encoding="utf-8")
    press(dialog, "Georeference")  # notices that it has been corrected
    wait(lambda: "1 done, 1 failed" in text_of(dialog))
