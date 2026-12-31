"""The whole way with the real network, from an old plan to its place on the map."""

import numpy as np
import town
from qgis.core import QgsFeature, QgsGeometry, QgsRectangle, QgsVectorLayer

from magic_georeferencer.core.aligner import View
from magic_georeferencer.core.basemaps import Basemap, matching_crs
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.georeferencer import match_image
from magic_georeferencer.core.locations import Location
from magic_georeferencer.core.raster import read_image

CORNERS = np.array([[0, 0], [1000, 0], [1000, 700], [0, 700]])


def test_right_place(network, map_layer, plan):
    # The plan covers 2000 x 1400 m, and is turned by 100 degrees. None of this is known, except roughly the place.
    view = View(town.LEFT + 1700, town.TOP - 1300, 1700, 1700)
    solution = match_image(plan, Location(view, "a guess"), [Basemap("Town", [map_layer])], network).solve(
        matching_crs()
    )
    error = np.linalg.norm(solution.transform(CORNERS) - town.true_position(CORNERS, 100), axis=1)
    assert error.max() < 6  # metres, which is 3 pixels
    assert solution.reliable


def test_flooded_town(network, map_layer, tmp_path):
    """There is a lake on a quarter of it today: a single colour, so nothing matches there. Another map is empty."""
    plan = town.save_plan(tmp_path / "plan.png", width=2000, height=1400, pixel_size=1)
    lake, water = QgsVectorLayer("Polygon?crs=EPSG:3857", "Lake", "memory"), QgsFeature()
    left, top = town.LEFT + 1300, town.TOP - 1360
    water.setGeometry(QgsGeometry.fromRect(QgsRectangle(left, top - 3000, left + 3000, top)))
    lake.dataProvider().addFeature(water)
    basemaps = [Basemap("Nothing", []), Basemap("Town", [lake, map_layer])]
    view = View(town.LEFT + 1600, town.TOP - 1450, 2300, 1600)
    match = match_image(plan, Location(view, "a guess"), basemaps, network)
    corners = 2 * CORNERS
    error = match.solve(matching_crs()).transform(corners) - town.true_position(corners, 0, 2000, 1400, 1)
    assert np.abs(error).max() < 3  # metres
    assert match.basemap == "Town"


def test_wrong_place(network, map_layer, tmp_path):
    """A mirrored plan shows another town. Its streets look similar enough for a match, but not for a good one."""
    plan = town.save_plan(tmp_path / "plan.png")
    mirrored = town.save(read_image(plan, 2000)[:, ::-1, :3], tmp_path / "mirrored.png")
    view = View(town.LEFT + 1500, town.TOP - 1500, 2000, 1400)
    try:
        match = match_image(mirrored, Location(view, "a guess"), [Basemap("Town", [map_layer])], network)
    except GeoreferencingError:
        return
    assert not match.solve(matching_crs()).reliable
