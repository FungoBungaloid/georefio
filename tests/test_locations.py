"""What images, sidecar files, tables and tracks say about where an image is."""

import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import town
from osgeo import gdal, ogr
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsExifTools,
    QgsPointXY,
)

from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.locations import Index, locate_image, view_around, view_from_corners

WGS84, SWISS, UTM = (QgsCoordinateReferenceSystem(f"EPSG:{code}") for code in (4326, 2056, 32632))
BERN = (7.4386, 46.9511)  # where the Swiss grid has the coordinates 2600000, 1200000


def picture(file: Path) -> Path:
    return town.save(np.zeros((300, 400, 3), np.uint8), file)


def is_at(location, width: float, height: float, place: tuple = BERN) -> bool:
    """Whether the location is there, and about that large on the ground (in metres)."""
    view, web_mercator = location.view, QgsCoordinateReferenceSystem("EPSG:3857")
    to_degrees = QgsCoordinateTransform(web_mercator, WGS84, QgsCoordinateTransformContext())
    centre = to_degrees.transform(QgsPointXY(view.x, view.y))
    shrink = math.cos(math.radians(centre.y()))
    assert (centre.x(), centre.y()) == pytest.approx(place, abs=1e-4)
    assert (view.width * shrink, view.height * shrink) == pytest.approx((width, height), rel=0.01)
    return True


def test_nothing_known(tmp_path):
    for name in "a.jpg", "a.tif", "a.png":
        assert locate_image(picture(tmp_path / name), SWISS) is None


# --- georeferencing the image already has ---


def test_world_file_in_the_given_coordinate_system(tmp_path):
    image = picture(tmp_path / "a.png")
    (tmp_path / "a.pgw").write_text("2\n0\n0\n-2\n2599601\n1200299\n")
    location = locate_image(image, SWISS)
    assert is_at(location, 800, 600)
    assert location.view.rotation == pytest.approx(0, abs=0.1)
    assert not location.view.centred


def test_world_file_with_projection_file(tmp_path):
    image = picture(tmp_path / "a.png")
    (tmp_path / "a.pgw").write_text("2\n0\n0\n-2\n599601\n200299\n")
    (tmp_path / "a.prj").write_text(QgsCoordinateReferenceSystem("EPSG:21781").toWkt())
    assert is_at(locate_image(image, WGS84), 800, 600)


def test_world_file_in_degrees_whatever_the_given_coordinate_system(tmp_path):
    image = picture(tmp_path / "a.png")
    (tmp_path / "a.pgw").write_text("1e-5\n0\n0\n-1e-5\n7.436605\n46.952595\n")
    assert is_at(locate_image(image, SWISS), 304, 334)


def test_turned_geotiff(tmp_path):
    cos, sin = math.cos(math.radians(30)), math.sin(math.radians(30))
    image = town.save(
        np.zeros((300, 400, 3), np.uint8), tmp_path / "a.tif", (400000, cos, -sin, 5200000, -sin, -cos), 32632
    )
    assert locate_image(image, WGS84).view.rotation == pytest.approx(30, abs=1.5)  # UTM isn't exactly north up


def test_ground_control_points(tmp_path):
    points = [gdal.GCP(2599600 + x, 1200300 - y, 0, x / 2, y / 2) for x, y in ((0, 0), (800, 0), (0, 600))]
    image = tmp_path / "a.tif"
    gdal.Translate(str(image), str(picture(tmp_path / "b.png")), outputSRS="EPSG:2056", GCPs=points)
    assert is_at(locate_image(image, WGS84), 800, 600)


# --- photos ---


DRONE = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"
drone-dji:RelativeAltitude="+100.00" drone-dji:GimbalYawDegree="-90.00" drone-dji:GimbalPitchDegree="{}"/>
</rdf:RDF></x:xmpmeta>"""


def photo(file: Path, place: tuple = (), xmp: str = "", **exif: str) -> Path:
    dataset = gdal.GetDriverByName("MEM").Create("", 400, 300, 3)
    dataset.SetMetadata({f"EXIF_{key}": value for key, value in exif.items()})
    gdal.GetDriverByName("JPEG").CreateCopy(str(file), dataset)
    if xmp:  # goes into a segment of its own at the beginning of the file
        segment, content = b"http://ns.adobe.com/xap/1.0/\0" + xmp.encode(), file.read_bytes()
        file.write_bytes(content[:2] + b"\xff\xe1" + (len(segment) + 2).to_bytes(2, "big") + segment + content[2:])
    if place:
        assert QgsExifTools.geoTagImage(str(file), QgsPointXY(*place))
    return file


def test_photo_with_gps(tmp_path):
    location = locate_image(photo(tmp_path / "a.jpg", BERN), SWISS)
    assert is_at(location, 1000, 750)
    assert is_at(location.assuming(2000), 2000, 1500)
    assert location.view.centred
    assert location.reference == "imagery"


@pytest.mark.parametrize(("orientation", "rotation"), [("1", 0), ("3", 180), ("6", 90), ("8", 270)])
def test_photo_with_a_turned_camera(orientation, rotation, tmp_path):
    """The file says how to turn the photo before showing it, which GDAL doesn't do."""
    image = photo(tmp_path / "a.jpg", BERN, Orientation=orientation)
    assert locate_image(image, SWISS).view.rotation == rotation
    table = tmp_path / "positions.csv"
    table.write_text('image,lon,lat,wkt,heading\na,,,"POLYGON((7.43 46.95, 7.44 46.95, 7.44 46.97, 7.43 46.97))",10\n')
    view = Index(table, [image], SWISS).locate(image).view
    assert view.rotation == pytest.approx(10 + rotation)
    assert (view.width > view.height) == (rotation in (90, 270))  # the area is higher than wide


@pytest.mark.parametrize("pitch, width, ahead", [("-90.00", 150, 0), ("-45.00", 212, 100)])
def test_photo_from_a_drone(pitch, width, ahead, tmp_path):
    """Taken 100 m above ground, facing west. If the camera looks ahead, the photo shows a place further on."""
    exif = {"DateTimeOriginal": "2024:05:01 08:01:00", "FocalLengthIn35mmFilm": "24"}
    image = photo(tmp_path / "a.jpg", BERN, DRONE.format(pitch), **exif)
    if QgsExifTools.readTag(str(image), "Xmp.drone-dji.RelativeAltitude") is None:
        pytest.skip("this version of QGIS doesn't read XMP")
    location = locate_image(image, SWISS).assuming(2000)
    longitude, latitude = BERN
    assert is_at(location, width, 0.75 * width, (longitude - ahead / 76_000, latitude))
    assert location.view.rotation == -90


# --- tables and vector layers ---


def test_table_with_centres(tmp_path):
    table = tmp_path / "positions.csv"
    table.write_text(
        "Nr;Note;Image;Longitude;Latitude;Width_m;Heading\n"
        "1;c.png;C:\\scans\\A.TIF;7,4386;46,9511;500;45\n"
        "2;;b;7.4386;46.9511;;\n"
    )
    images = [picture(tmp_path / name) for name in ("a.tif", "b.png", "c.png")]
    a, b, c = (Index(table, images, SWISS).locate(image) for image in images)
    assert is_at(a.assuming(800), 500, 375)
    assert a.view.rotation == 45
    assert a.source == "listed in positions.csv"
    assert is_at(b.assuming(800), 800, 600)
    assert c is None  # it is only mentioned in a note


def test_folders_tell_images_with_the_same_name_apart(tmp_path):
    table = tmp_path / "positions.csv"
    table.write_text("file,lon,lat\nAarau/sheet 1,8.05,47.39\nscans\\Bern\\Sheet 1.png,7.4386,46.9511\n")
    images = [tmp_path / "Bern" / "sheet 1.png", tmp_path / "Aarau" / "sheet 1.png"]
    for image in images:
        image.parent.mkdir()
        picture(image)
    bern, aarau = (Index(table, images, SWISS).locate(image) for image in images)
    assert is_at(bern, 1000, 750)
    assert is_at(aarau, 1000, 750, (8.05, 47.39))


def test_numbers_with_dots(tmp_path):
    table = tmp_path / "positions.csv"
    table.write_text("sheet,lon,lat\n1.2,8.05,47.39\n1,7.4386,46.9511\n")
    images = [picture(tmp_path / name) for name in ("1.png", "1.2.png", "1.3.png")]
    first, second, unlisted = (Index(table, images, SWISS).locate(image) for image in images)
    assert is_at(first, 1000, 750)
    assert is_at(second, 1000, 750, (8.05, 47.39))
    assert unlisted is None


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_whatever_saved_the_table(tmp_path, encoding, line_end):
    table = tmp_path / "Übersicht.txt"
    lines = "Bild\tlon\tlat\tWidth_m", "Größe\t1\t2\t3", "Zürich 1890.tif\t7,4386\t46,9511\t500,5", ""
    table.write_bytes(line_end.join(lines).encode(encoding))
    image = picture(tmp_path / "Zürich 1890.tif")
    location = Index(table, [image], SWISS).locate(image)
    assert is_at(location, 500.5, 375.375)
    assert location.source == "listed in Übersicht.txt"


@pytest.mark.parametrize("driver", ["XLSX", "ODS"])
def test_spreadsheet_with_numbered_maps(tmp_path, driver):
    file = tmp_path / f"sheets.{driver.lower()}"
    dataset = ogr.GetDriverByName(driver).CreateDataSource(str(file))
    layer = dataset.CreateLayer("Sheet 1")
    for title, kind in ("Sheet", ogr.OFTInteger), ("Lon", ogr.OFTReal), ("Lat", ogr.OFTReal), ("Width_m", ogr.OFTReal):
        layer.CreateField(ogr.FieldDefn(title, kind))
    for row in (1165, 1.0, 2.0, 3.0), (1166, *BERN, 500.5):
        feature = ogr.Feature(layer.GetLayerDefn())
        for i, value in enumerate(row):
            feature.SetField(i, value)
        layer.CreateFeature(feature)
    del feature, layer, dataset  # saves the file
    image = picture(tmp_path / "1166.tif")
    assert is_at(Index(file, [image], SWISS).locate(image), 500.5, 375.375)


def test_accents_as_macs_store_them(tmp_path):
    (tmp_path / "positions.csv").write_text("name,lon,lat\nGenève,7.4386,46.9511\n", encoding="utf-8")
    image = picture(tmp_path / unicodedata.normalize("NFD", "Genève.tif"))
    assert is_at(Index(tmp_path / "positions.csv", [image], SWISS).locate(image), 1000, 750)


def test_table_with_outlines(tmp_path):
    table = tmp_path / "sheets.csv"
    outline = "POLYGON((2599000 1199500, 2601000 1199500, 2601000 1200500, 2599000 1200500, 2599000 1199500))"
    table.write_text(f'sheet,wkt\na,"{outline}"\n')
    image = picture(tmp_path / "a.png")
    location = Index(table, [image], SWISS).locate(image)
    assert is_at(location.assuming(800), 2000, 1000)
    assert not location.view.centred


def test_vector_layer(tmp_path):
    layer = tmp_path / "photos.geojson"
    geometry = {"type": "Point", "coordinates": BERN}
    feature = {"type": "Feature", "geometry": geometry, "properties": {"fid": 1, "file": "A.tif", "extent_m": 700}}
    layer.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    image, other = picture(tmp_path / "a.jpg"), picture(tmp_path / "1.jpg")
    assert is_at(Index(layer, [image], SWISS).locate(image), 700, 525)
    assert Index(layer, [other], SWISS).locate(other) is None  # features are numbered automatically


@pytest.fixture
def track(tmp_path):
    file = tmp_path / "track.gpx"
    points = "".join(
        f'<trkpt lat="46.9511" lon="{longitude}"><time>2024-05-01T{time}Z</time></trkpt>'
        for longitude, time in ((7.4286, "08:00:00"), (7.4486, "08:02:00"))
    )
    file.write_text(
        '<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">'
        f'<wpt lat="46" lon="7"><name>listed.jpg</name></wpt><trk><trkseg>{points}</trkseg></trk></gpx>'
    )
    return file


@pytest.mark.parametrize(
    ("time", "offset", "place"),
    [
        ("2024:05:01 08:01:00", "", BERN),
        ("2024:05:01 10:01:00", "+02:00", BERN),
        ("2024:05:01 04:31:00", "-03:30", BERN),
        ("2024:05:01 07:55:00", "", (7.4286, 46.9511)),  # shortly before the track begins
    ],
)
def test_gps_track(track, tmp_path, time, offset, place):
    image = photo(tmp_path / "a.jpg", DateTimeOriginal=time, **({"OffsetTimeOriginal": offset} if offset else {}))
    assert is_at(Index(track, [image], SWISS).locate(image), 1000, 750, place)


def test_track_as_a_table(tmp_path):
    table = tmp_path / "track.csv"
    table.write_text("time,lat,lon\n2024-05-01T08:00:00Z,46.9511,7.4286\n2024-05-01 08:02:00,46.9511,7.4486\n")
    image = photo(tmp_path / "a.jpg", DateTimeOriginal="2024:05:01 08:01:00")
    assert is_at(Index(table, [image], SWISS).locate(image), 1000, 750)


def test_photo_taken_at_another_time_than_the_track(track, tmp_path):
    image = photo(tmp_path / "a.jpg", DateTimeOriginal="2024:05:01 10:01:00")
    assert Index(track, [image], SWISS).locate(image) is None


def test_waypoints_go_by_name(track, tmp_path):
    image = photo(tmp_path / "listed.jpg", DateTimeOriginal="2024:05:01 08:01:00")
    assert is_at(Index(track, [image], SWISS).locate(image), 1000, 750, (7, 46))


def test_useless_lists(tmp_path):
    (tmp_path / "names.csv").write_text("name,lon,lat\na,nan,somewhere\n")
    (tmp_path / "nothing.txt").touch()
    for name, message in (
        ("names.csv", "There are no positions in names.csv"),
        ("nothing.txt", "There are no positions in nothing.txt"),
        ("missing.csv", "Can't read missing.csv"),
        ("missing.gpkg", "There are no positions in missing.gpkg"),
    ):
        with pytest.raises(GeoreferencingError, match=message):
            Index(tmp_path / name, [tmp_path / "a.png"], SWISS)


# --- views ---


def test_places_that_can_not_be_shown_on_a_web_map(tmp_path):
    pole = QgsPointXY(0, 90)
    assert view_from_corners([pole] * 4, WGS84) is None
    assert view_around(QgsPointXY(1e9, 1e9), UTM, picture(tmp_path / "a.png")) is None
