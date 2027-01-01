"""From matches to results: transformations, their quality, files with control points, and batches."""

import csv
from unittest.mock import MagicMock

import numpy as np
import pytest
import town
from osgeo import gdal
from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsCoordinateTransformContext

from magic_georeferencer.core.aligner import Points, View
from magic_georeferencer.core.basemaps import Basemap, matching_crs
from magic_georeferencer.core.batch import REPORT, find_images, georeference_many, target_of
from magic_georeferencer.core.errors import Cancelled, GeoreferencingError
from magic_georeferencer.core.georeferencer import Match, Options, match_image
from magic_georeferencer.core.locations import Location
from magic_georeferencer.core.transforms import TRANSFORMS

UTM = QgsCoordinateReferenceSystem("EPSG:32632")
SOMEWHERE = Location(View(0, 0, 1, 1), "a guess")


@pytest.fixture
def match(plan):
    """Matches of a plan that are off by a few metres."""
    random = np.random.default_rng(0)
    pixels = random.uniform((0, 0), (1000, 700), (500, 2))
    coordinates = town.true_position(pixels, 100) + random.normal(0, 4, pixels.shape)
    points = Points(pixels, coordinates, np.ones(len(pixels)))
    return Match(plan, np.array([1000, 700]), points, "Town", QgsCoordinateTransformContext(), certain=True)


@pytest.mark.parametrize("crs", ["EPSG:32632", "EPSG:4326"])
def test_solution(match, crs):
    solution = match.solve(QgsCoordinateReferenceSystem(crs))
    assert solution.transform.kind == "similarity"
    assert solution.pixel_size == pytest.approx(2 * np.cos(np.radians(46.95)), rel=0.01)  # Web Mercator exaggerates
    assert solution.coverage > 0.9
    assert solution.reliable
    assert "Average deviation: 1.4 m (1." in solution.describe()


@pytest.mark.parametrize("crs", ["EPSG:32632", "EPSG:4326", "EPSG:3857"])
def test_what_counts_are_shapes_on_the_ground(match, crs):
    """Degrees distort them a lot, and Web Mercator a little. This plan is exact, and that has to show in both."""
    to_mercator = QgsCoordinateTransform(UTM, matching_crs(), match.transform_context)
    exact = [to_mercator.transform(500000 + 2 * x, 5200000 - 2 * y) for x, y in match.points.pixels.tolist()]
    match.points = match.points._replace(coordinates=np.array([(point.x(), point.y()) for point in exact]))
    solution = match.solve(QgsCoordinateReferenceSystem(crs), "similarity")
    assert solution.pixel_size == pytest.approx(2, rel=0.001)
    assert solution.deviation < 0.05


@pytest.mark.parametrize("crs", ["EPSG:32632", "EPSG:4326"])
def test_deviation(match, crs):
    """What counts is how far parts of the image are off, not how much single matches scatter."""
    crs = QgsCoordinateReferenceSystem(crs)
    assert match.solve(crs).deviation < 1.2  # pixels, while single matches are off by three
    column, row = (match.points.pixels // (200, 140)).T
    match.points.coordinates[:, 0] += 12 * (-1) ** (column + row)  # metres to the left or right: 6 pixels
    assert match.solve(crs).deviation == pytest.approx(6, rel=0.1)


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_the_wanted_transformation_is_used(match, kind):
    assert match.solve(matching_crs(), kind).transform.kind == kind


def test_too_few_matches_for_a_transformation(match):
    match.points = match.points.where(np.arange(500) < 16)
    match.solve(matching_crs())
    with pytest.raises(GeoreferencingError, match="too few matches"):
        match.solve(matching_crs(), "polynomial3")


def test_matches_in_only_a_part_of_the_image(match):
    match.points = match.points.where(match.points.pixels[:, 0] < 400)
    solution = match.solve(matching_crs())
    assert solution.coverage == pytest.approx(0.4, abs=0.05)
    assert not solution.reliable


def test_if_there_may_be_a_better_place(match):
    match.certain = False
    assert not match.solve(matching_crs()).reliable


def test_coordinate_system_of_another_place(match):
    new_zealand = QgsCoordinateReferenceSystem("EPSG:2193")
    try:
        solution = match.solve(new_zealand)
    except GeoreferencingError as error:
        assert "doesn't cover this place" in str(error)
    else:
        assert np.isfinite(solution.coordinates).all()


@pytest.mark.parametrize("horizon, suitable", [(-400, True), (-50, False), (200, False)])
def test_photos_taken_at_a_flat_angle(match, horizon, suitable):
    """What is beyond the horizon has no place on the map, and GDAL would never finish with such an image."""
    pixels = match.points.pixels[match.points.pixels[:, 1] > horizon + 100]
    distance = 1e6 / (pixels[:, 1] - horizon)
    coordinates = np.column_stack([(pixels[:, 0] - 500) * distance / 1000, distance])
    match.points = Points(pixels, coordinates, np.ones(len(pixels)))
    if suitable:
        assert match.solve(matching_crs()).transform.kind == "projective"
    else:
        with pytest.raises(GeoreferencingError, match="shows the horizon"):
            match.solve(matching_crs())


def test_empty_map(map_layer, plan):
    with pytest.raises(GeoreferencingError, match="The reference map is empty here"):
        match_image(plan, SOMEWHERE, [Basemap("Town", [map_layer])], network=None)


def test_control_points_for_the_georeferencer(match, tmp_path):
    solution = match.solve(UTM)
    solution.write_points(tmp_path / "a.points")
    crs, header, *lines = (tmp_path / "a.points").read_text().splitlines()
    assert QgsCoordinateReferenceSystem(crs.partition(": ")[2]) == UTM
    assert header == "mapX,mapY,sourceX,sourceY,enable,dX,dY,residual"
    points = np.array([line.split(",") for line in lines], float)
    assert 90 <= len(points) <= 100
    assert (points[:, 3] <= 0).all()  # rows count downwards
    assert solution.transform.residuals(points[:, 2:4] * [1, -1], points[:, :2]).mean() < 2


# --- many images ---


def test_images_in_folders(tmp_path):
    names = "b.JPG", "a.tif", "sub/c.pdf", "sub/c_georef.tif", "notes.txt", "a.tif.aux.xml"
    (tmp_path / "sub").mkdir()
    for name in names:
        (tmp_path / name).touch()
    listed = tmp_path / "notes.txt"
    assert find_images([tmp_path, listed]) == [tmp_path / name for name in ("a.tif", "b.JPG", "sub/c.pdf", "notes.txt")]
    with pytest.raises(Cancelled):
        find_images([tmp_path], check=MagicMock(side_effect=Cancelled))


def run(images, folder, map_layer, locate=lambda image: SOMEWHERE, **options):
    basemaps = [Basemap("Town", [map_layer])]
    return list(georeference_many(images, folder, locate, basemaps, None, Options(matching_crs()), **options))


def test_batch(known_answer, map_layer, plan, tmp_path):
    images = [plan, tmp_path / "missing.jpg", tmp_path / "unknown.jpg", tmp_path / "sub" / plan.name]
    folder, progress = tmp_path / "results", []
    outcomes = run(
        images,
        folder,
        map_layer,
        lambda image: None if image.stem == "unknown" else SOMEWHERE,
        save_points=True,
        progress=lambda fraction, message: progress.append(fraction),
    )
    assert [outcome.status for outcome in outcomes] == ["done", "failed", "failed", "failed"]
    assert "missing.jpg" in outcomes[1].error
    assert outcomes[2].error == "The position is unknown."
    assert "same name" in outcomes[3].error
    assert progress == sorted(progress)

    assert {file.name for file in folder.iterdir()} == {REPORT, "Köniz 1890_georef.points", "Köniz 1890_georef.tif"}
    assert gdal.Open(str(target_of(plan, folder))).GetSpatialRef().GetAuthorityCode(None) == "3857"
    with (folder / REPORT).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["status"] for row in rows] == ["done", "failed", "failed", "failed"]
    assert rows[0]["position from"] == "a guess"
    assert rows[0]["matched with"] == "Town"
    assert float(rows[0]["deviation in metres"]) < 0.01


def test_report_goes_on_where_it_ended(known_answer, map_layer, plan, tmp_path):
    for _ in range(2):
        run([plan], tmp_path / "results", map_layer)
    text = (tmp_path / "results" / REPORT).read_bytes().decode()
    assert text.count("\ufeff") == text.count("position from") == 1
    assert text.count("done") == 2


def test_report_that_cannot_be_written(known_answer, map_layer, plan, caplog):
    """It may be open in a spreadsheet program, for example."""
    plan.with_name(REPORT).mkdir()
    (outcome,) = run([plan], None, map_layer)
    assert outcome.status == "done"
    assert "Can't add" in caplog.text


def test_results_next_to_the_images(known_answer, map_layer, plan):
    (outcome,) = run([plan], None, map_layer)
    assert outcome.target == plan.with_name("Köniz 1890_georef.tif")
    assert outcome.target.exists()
