"""Drawing maps, and whether everything on them is exactly where it belongs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from qgis.core import QgsProject, QgsRasterLayer
from qgis.PyQt.QtCore import Qt

from magic_georeferencer.core.aligner import Window
from magic_georeferencer.core.basemaps import Basemap, TileSource, array_to_image, matching_crs
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.imaging import Pyramid, to_gray
from magic_georeferencer.core.raster import read_image

WORLD = 2 * 20037508.342789244  # metres
PIXEL = WORLD / 256


@pytest.fixture(scope="module")
def picture(map_file):
    return read_image(map_file, 256)


@pytest.fixture(params=["tiles", "tiles of the user", "file"])
def layer(request, picture, tmp_path):
    """The picture as a map of the whole world: a single tile, followed by a zoom level without anything to see."""
    blank = np.full((256, 256, 4), 255, np.uint8)
    for pixels, name in (picture, "0/0/0"), (blank, "1/0/0"), (blank, "1/0/1"), (blank, "1/1/0"), (blank, "1/1/1"):
        file = tmp_path / f"{name}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        array_to_image(pixels).save(str(file))
    if request.param == "file":
        (tmp_path / "0/0/0.pgw").write_text(f"{PIXEL}\n0\n0\n{-PIXEL}\n{(PIXEL - WORLD) / 2}\n{(WORLD - PIXEL) / 2}\n")
        layer = QgsRasterLayer(str(tmp_path / "0/0/0.png"), "World")
        layer.setCrs(matching_crs())
    else:
        layer = TileSource("World", "map", f"{tmp_path.as_uri()}/{{z}}/{{x}}/{{y}}.png", 1, "").layer()
        if request.param == "tiles of the user":
            layer = QgsRasterLayer(layer.source().replace("tilePixelRatio=1&", ""), "World", "wms")
            assert "tilePixelRatio" not in layer.source()
    QgsProject.instance().addMapLayer(layer)
    return layer


def test_placement(layer, picture):
    """QGIS alone displaces raster layers by 0.3 pixels on average, and by more than one pixel in places."""
    basemap, pyramid = Basemap("World", [layer]), Pyramid(to_gray(picture))
    random = np.random.default_rng(0)
    steps, displacements = np.linspace(-1, 1, 17), []
    for _ in range(20):
        left, top, scale = *random.uniform(20, 60, 2), random.uniform(0.8, 1.3)
        window = Window(left * PIXEL - WORLD / 2, WORLD / 2 - top * PIXEL, scale * PIXEL, 128, 96)
        drawn = to_gray(basemap.render(window)).astype(float)
        for right, down in (1, 0), (0, 1):
            differences = []
            for step in steps:
                matrix = np.array([[scale, 0, left - right * step], [0, scale, top - down * step]])
                differences.append(np.abs(pyramid.sample(matrix, 128, 96) - drawn).mean())
            displacements.append(steps[np.argmin(differences)])
    assert np.abs(displacements).mean() < 0.15


def test_empty_map(layer):
    with pytest.raises(GeoreferencingError, match=r"The reference map \(World\) is empty here"):
        Basemap("World", [layer]).render(Window(WORLD, 0, PIXEL, 128, 96))


def test_layers_are_deleted_along_with_the_map(layer):
    """Qt puts this off if they belong to another thread, until that one ends. QGIS crashes if it is closed before."""
    deleted = []
    with ThreadPoolExecutor(1) as other_thread:
        for use in True, False:
            basemap = Basemap("World", [layer])
            basemap._layers[0].willBeDeleted.connect(lambda: deleted.append(True), Qt.ConnectionType.DirectConnection)
            if use:
                other_thread.submit(basemap.render, Window(0, 0, PIXEL, 128, 96))
                other_thread.submit(int).result()  # the thread has let go of the map when it gets here
            del basemap
        assert len(deleted) == 2
