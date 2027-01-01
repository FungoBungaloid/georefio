"""Drawing maps, and whether everything on them is exactly where it belongs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from qgis.core import QgsProject, QgsRasterLayer
from qgis.PyQt.QtCore import Qt

from magic_georeferencer.core.aligner import View, Window
from magic_georeferencer.core.basemaps import Basemap, TileSource, array_to_image, matching_crs
from magic_georeferencer.core.imaging import Pyramid, to_gray
from magic_georeferencer.core.raster import read_image

WORLD = 2 * 20037508.342789244  # metres
PIXEL = WORLD / 512


@pytest.fixture(scope="module")
def picture(map_file):
    return read_image(map_file, 512)


@pytest.fixture(params=["tiles", "tiles of the user", "file"])
def layer(request, picture, tmp_path):
    """The picture as a map of the whole world: four tiles. The next zoom levels in both directions are blank."""
    if request.param == "file":
        array_to_image(picture).save(str(tmp_path / "map.png"))
        (tmp_path / "map.pgw").write_text(f"{PIXEL}\n0\n0\n{-PIXEL}\n{(PIXEL - WORLD) / 2}\n{(WORLD - PIXEL) / 2}\n")
        layer = QgsRasterLayer(str(tmp_path / "map.png"), "World")
        layer.setCrs(matching_crs())
    else:
        for zoom in range(3):
            pixels = picture if zoom == 1 else np.full((256 << zoom, 256 << zoom, 4), 255, np.uint8)
            for x, y in np.ndindex(1 << zoom, 1 << zoom):
                file = tmp_path / f"{zoom}/{x}/{y}.png"
                file.parent.mkdir(parents=True, exist_ok=True)
                tile = pixels[256 * y : 256 * (y + 1), 256 * x : 256 * (x + 1)]
                array_to_image(np.ascontiguousarray(tile)).save(str(file))
        layer = TileSource("World", "map", f"{tmp_path.as_uri()}/{{z}}/{{x}}/{{y}}.png", 2, "").layer()
        if request.param == "tiles of the user":
            layer = QgsRasterLayer(layer.source().replace("tilePixelRatio=1&", ""), "World", "wms")
            assert "tilePixelRatio" not in layer.source()
    QgsProject.instance().addMapLayer(layer)
    return layer


def test_placement(layer, picture):
    """QGIS alone displaces raster layers by 0.3 pixels on average, and by up to one pixel. It also enlarges tiles."""
    basemap, pyramid = Basemap("World", [layer]), Pyramid(to_gray(picture))
    random = np.random.default_rng(0)
    pixels = np.stack(np.meshgrid(np.arange(128) + 0.5, np.arange(96) + 0.5), axis=-1)
    steps, displacements = np.linspace(-1, 1, 17), []
    for _ in range(20):
        left, top, scale = *random.uniform(40, 120, 2), random.uniform(1.05, 1.95)
        window = Window(left * PIXEL - WORLD / 2, WORLD / 2 - top * PIXEL, scale * PIXEL, 128, 96)
        drawn = to_gray(basemap.render(window)).astype(float)
        for direction in np.eye(2):
            differences = [
                np.abs(pyramid.sample(scale * pixels + (left, top) - step * direction) - drawn).mean() for step in steps
            ]
            displacements.append(steps[np.argmin(differences)])
    assert np.abs(displacements).mean() < 0.2  # 0.15 on Macs, and less than 0.1 elsewhere


def test_empty_map(layer):
    basemap = Basemap("World", [layer])
    assert not basemap.is_empty(View(0, 0, 0.8 * WORLD, 0.8 * WORLD))
    assert basemap.is_empty(View(2 * WORLD, 0, 0.8 * WORLD, 0.8 * WORLD))


def test_beyond_the_end_of_a_map(layer):
    pixels = Basemap("World", [layer]).render(Window(-WORLD, WORLD / 4, WORLD / 128, 128, 64))
    assert (pixels[:, :60] == (255, 255, 255, 0)).all()
    assert (pixels[:, 68:, 3] == 255).all()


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
