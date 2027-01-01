#!/usr/bin/env python3
"""Measure how reliably the plugin finds images, and how precisely it places them.

Usage, with the Python of QGIS:  python tools/benchmark.py [word ...]

Images are cut out of old maps and aerial photos on the web, and matched with today's online maps. There are also some
complete sheets, with margins and legends. The plugin is told a more or less wrong place, and what it finds is compared
with the true one.

Words select some of the attempts, for example "rough", "bern 1870", "control" or "sheet". All of them take many hours.
What is downloaded is kept in `tools/.benchmark` for the next time, but not the online maps for the complete sheets. So
please don't run these more often than you need to.
"""

import os
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Callable, NamedTuple
from urllib.parse import quote

import numpy as np
from qgis.core import (
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsPointXY,
    QgsRasterLayer,
)

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from magic_georeferencer.core import runtime  # noqa: E402
from magic_georeferencer.core.aligner import View, Window  # noqa: E402
from magic_georeferencer.core.basemaps import (  # noqa: E402
    Basemap,
    TileSource,
    array_to_image,
    automatic_sources,
    matching_crs,
)
from magic_georeferencer.core.errors import GeoreferencingError  # noqa: E402
from magic_georeferencer.core.georeferencer import match_image  # noqa: E402
from magic_georeferencer.core.imaging import Pyramid, to_gray  # noqa: E402
from magic_georeferencer.core.locations import Location  # noqa: E402
from magic_georeferencer.core.raster import read_image  # noqa: E402
from magic_georeferencer.core.web import fetch  # noqa: E402

CACHE = Path(__file__).parent / ".benchmark"
AREA = 2048  # pixels along each side of a place; the stored maps are empty beyond, which online maps aren't
IMAGE = np.array([900, 702])  # width and height of the images that are cut out of it
PHOTO = np.array([1260, 980])  # and of photos that show them on a table
CORRECT = 0.03  # largest error of a correct result, in relation to the width of the image

SWISSTOPO = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo"
SOURCES = {
    **{
        year: TileSource(year, "map", f"{SWISSTOPO}.zeitreihen/default/{year}1231/3857/{{z}}/{{x}}/{{y}}.png", 15, "")
        for year in ("1870", "1900", "1930", "1960", "1990")
    },
    "1946": TileSource(
        "1946", "imagery", f"{SWISSTOPO}.swissimage-product_1946/default/1946/3857/{{z}}/{{x}}/{{y}}.jpeg", 18, ""
    ),
    "topo": TileSource(
        "topo",
        "map",
        "https://server.arcgisonline.com/ArcGIS/rest/services/USA_Topo_Maps/MapServer/tile/{z}/{y}/{x}",
        15,
        "",
    ),
    "photo": TileSource(
        "photo",
        "imagery",
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}",
        16,
        "",
    ),
}


class Place(NamedTuple):
    longitude: float
    latitude: float
    zoom: int
    sources: tuple[str, ...]
    shift: tuple[float, float] = (0, 0)  # of the old map: by how many pixels it is too far to the left and too high


# The aligner was developed with these images ...
TUNING = {
    "Bern": Place(7.447, 46.948, 14, ("1870", "1900", "1930", "1960", "1990")),
    "Lucerne": Place(8.29, 47.045, 14, ("1870", "1900", "1930", "1960")),
    "Emmental": Place(7.78, 46.94, 14, ("1900", "1960")),
    "Interlaken": Place(7.86, 46.69, 14, ("1870", "1930", "1990")),
    "Savannah": Place(-81.09, 32.07, 14, ("topo",)),
    "Ames": Place(-93.62, 42.03, 14, ("topo",)),
    "Boulder": Place(-105.27, 40.02, 14, ("topo",)),
    "Knoxville": Place(-83.93, 35.96, 14, ("topo",)),
    "Bern from above": Place(7.43, 46.94, 16, ("1946",)),
    "Aarau from above": Place(8.05, 47.39, 16, ("1946",)),
    "Burgdorf from above": Place(7.62, 47.02, 16, ("1946",)),
    "Savannah from above": Place(-81.08, 32.05, 16, ("photo",)),
    "Ames from above": Place(-93.60, 42.02, 15, ("photo",)),
    "Boulder from above": Place(-105.25, 40.01, 16, ("photo",)),
    "Zurich": Place(8.54, 47.375, 14, ("1870", "1930")),
    "Fribourg": Place(7.155, 46.805, 14, ("1900", "1960")),
    "Chur": Place(9.53, 46.85, 14, ("1870", "1930")),
    "Lausanne": Place(6.63, 46.53, 14, ("1900",)),
    "Winterthur": Place(8.73, 47.50, 14, ("1900", "1960")),
    "Delemont": Place(7.345, 47.365, 14, ("1870",), (28, 45)),
    "Sion": Place(7.36, 46.23, 14, ("1930",)),
    "Madison": Place(-89.40, 43.07, 14, ("topo",)),
    "Flagstaff": Place(-111.65, 35.20, 14, ("topo",)),
    "Burlington": Place(-73.21, 44.48, 14, ("topo",)),
    "Winterthur from above": Place(8.73, 47.50, 16, ("1946",)),
    "Fribourg from above": Place(7.16, 46.80, 16, ("1946",)),
    "Thun from above": Place(7.63, 46.755, 16, ("1946",)),
    "Madison from above": Place(-89.40, 43.05, 16, ("photo",)),
    "Flagstaff from above": Place(-111.65, 35.20, 16, ("photo",)),
}
# ... and these, drawn by lot, show whether it suits others, too. That only works as long as nothing is adapted to them.
# If that has happened, please add them to the first group and draw new ones.
CONTROL = {
    "Sierre": Place(7.53, 46.29, 14, ("1870",)),
    "Wetzikon": Place(8.80, 47.325, 14, ("1900",)),
    "Bulle": Place(7.055, 46.62, 14, ("1930",)),
    "Basel": Place(7.59, 47.555, 14, ("1960",)),
    "Baden": Place(8.305, 47.475, 14, ("1960",)),
    "Rapperswil": Place(8.82, 47.23, 14, ("1990",)),
    "Tallahassee": Place(-84.28, 30.44, 14, ("topo",)),
    "Carson City": Place(-119.765, 39.165, 14, ("topo",)),
    "Nyon from above": Place(6.235, 46.385, 16, ("1946",)),
    "Kreuzlingen from above": Place(9.175, 47.645, 16, ("1946",)),
    "Augusta from above": Place(-69.78, 44.31, 16, ("photo",)),
    "Trenton from above": Place(-74.76, 40.22, 16, ("photo",)),
}
PLACES = {**TUNING, **CONTROL}

USGS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/GeoTIFF"
TUNING_SHEETS = (
    "AZ/AZ_Yuma_315217_1940_62500",
    "CA/CA_San Jose_301582_1889_62500",
    "CO/CO_Golden_400966_1957_24000",
    "CT/CT_Hartford_331054_1892_62500",
    "IL/IL_Elgin_468436_1925_62500",
    "KS/KS_Lawrence East_511808_1950_24000",
    "KY/KY_Ashland_708094_1953_24000",
    "LA/LA_New Orleans_334860_1954_62500",
    "MA/MA_Boston_352499_1893_62500",
    "MA/MA_Concord_351621_1943_31680",
    "MI/MI_Flint_278123_1920_62500",
    "MN/MN_Duluth_804593_1895_62500",
    "MO/MO_Columbia_324814_1948_62500",
    "MT/MT_Great Falls_472740_1951_62500",
    "NC/NC_Asheville_163616_1936_24000",
    "NM/NM_Santa Fe_192270_1952_24000",
    "NY/NY_Ithaca_130084_1893_62500",
    "OR/OR_Eugene_282480_1910_62500",
    "PA/PA_Lancaster_170144_1904_62500",
    "TN/TN_Chattanooga_148909_1940_24000",
    "VT/VT_Rutland_338145_1893_62500",
    "WA/WA_Spokane SW_243937_1950_24000",
    "WI/WI_Appleton_801362_1955_62500",
    "WV/WV_Parkersburg_253767_1904_62500",
)
CONTROL_SHEETS = (
    "GA/GA_Columbus_247401_1947_62500",
    "IA/IA_Ames_174056_1912_62500",
    "ID/ID_Pocatello_238883_1937_48000",
    "IN/IN_Evansville_156912_1957_24000",
    "MD/MD_Frederick_256324_1953_24000",
    "ME/ME_Lewiston_807549_1908_62500",
    "NH/NH_Manchester_330134_1953_62500",
    "NJ/NJ_Paterson_254694_1955_24000",
    "OH/OH_Akron_474303_1905_62500",
    "TX/TX_El Paso_107851_1943_31680",
    "UT/UT_Provo_251419_1949_62500",
    "VA/VA_Richmond_188533_1895_62500",
)


class Situation(NamedTuple):
    """How wrong the expected place is."""

    right: float  # in relation to the width of the image
    down: float
    size: float  # in relation to the true size
    rotation: float  # degrees, clockwise
    on_table: bool = False  # whether the image is a print, photographed at an angle


SITUATIONS = {
    "exact": Situation(0, 0, 1, 0),
    "typical": Situation(0.15, -0.10, 1.3, 0),
    "too small": Situation(-0.10, 0.12, 0.6, 4),
    "rough": Situation(0.30, 0.22, 1.9, -6),
    "turned by 25": Situation(0.10, 0.08, 1.2, 25),
    "turned by 90": Situation(-0.08, 0.10, 1.15, 90),
    "upside down": Situation(0.05, 0.10, 1.2, 178),
    "on a table": Situation(0.10, -0.08, 1.2, 5, on_table=True),
    "elsewhere": Situation(0, 0, 1, 0),  # in another place, so that nothing should be found
}


class Case(NamedTuple):
    """An image and the truth about it."""

    image: Path
    view: View  # what the plugin is told
    basemaps: list[Basemap]
    pixels: np.ndarray  # points all over the image ...
    truth: np.ndarray  # ... and where they belong on the map
    width: float  # of the image, on the map


class Result(NamedTuple):
    verdict: str
    details: str
    seconds: float


def area_of(place: Place) -> Window:
    to_map = QgsCoordinateTransform(
        QgsCoordinateReferenceSystem("EPSG:4326"), matching_crs(), QgsCoordinateTransformContext()
    )
    centre = to_map.transform(QgsPointXY(place.longitude, place.latitude))
    tile = 2 * 20037508.342789244 / 2**place.zoom  # metres; the area consists of 8 x 8 whole tiles
    left, top = np.floor(centre.x() / tile) - 4, np.ceil(centre.y() / tile) + 4
    return Window(left * tile, top * tile, tile / 256, AREA, AREA)


def picture_of(name: str, source: TileSource) -> Path:
    """What an online map shows of a place, as a georeferenced file."""
    file, area = CACHE / f"{name}, {source.name}.png", area_of(PLACES[name])
    if not file.exists():
        picture = source.basemap().render(area)
        assert np.ptp(picture[..., :3]) > 8, f"{source.name} can't be reached"
        CACHE.mkdir(exist_ok=True)
        unfinished = file.with_suffix(".part")  # renamed when complete, as this can be interrupted
        array_to_image(picture).save(str(unfinished), "PNG")
        unfinished.replace(file)
    size = area.pixel_size
    world_file = size, 0, 0, -size, area.left + size / 2, area.top - size / 2  # the last two: centre of the first pixel
    file.with_suffix(".pgw").write_text("\n".join(map(str, world_file)))
    return file


def print_pixels(photo_pixels: np.ndarray) -> np.ndarray:
    """What is where in a photo of a print on a table. The upper edge of the print is further away."""
    offsets = photo_pixels - PHOTO / 2
    return IMAGE / 2 + offsets / (1 + 0.3 * offsets[:, 1:] / PHOTO[1])


def photograph(image: np.ndarray) -> np.ndarray:
    rows, columns = np.indices(PHOTO[::-1])
    column, row = np.floor(print_pixels(np.column_stack([columns.ravel(), rows.ravel()]) + 0.5)).astype(int).T
    inside = (column >= 0) & (row >= 0) & (column < IMAGE[0]) & (row < IMAGE[1])
    photo = np.full(PHOTO.prod(), 90, np.uint8)  # the table
    photo[inside] = image[row[inside], column[inside]]
    return photo.reshape(PHOTO[::-1])


def grid(size: np.ndarray, margin: float) -> np.ndarray:
    return np.stack(np.meshgrid(*(np.linspace(margin, 1 - margin, 7) * side for side in size)), axis=-1).reshape(-1, 2)


def cut_out(folder: Path, name: str, source: TileSource, title: str) -> Case:
    """A part of an old map or aerial photo."""
    situation, area, place = SITUATIONS[title], area_of(PLACES[name]), name
    if title == "elsewhere":
        group = CONTROL if name in CONTROL else TUNING
        similar = [other for other in group if abs(group[other].zoom - group[name].zoom) <= 1 and other != name]
        place = similar[(list(group).index(name) + 3) % len(similar)]
    basemaps = []
    for online in automatic_sources():
        layer = QgsRasterLayer(str(picture_of(place, online)), online.name)
        layer.setCrs(matching_crs())
        basemaps.append(Basemap(online.name, [layer], online.kind))

    # Somewhere near the centre
    random = np.random.default_rng(zlib.crc32(f"{name} {source.name} {title}".encode()))
    centre = AREA / 2 + random.uniform(-90, 90, 2)
    cos, sin = np.cos(np.radians(situation.rotation)), np.sin(np.radians(situation.rotation))
    linear = np.array([[cos, -sin], [sin, cos]])
    matrix = np.column_stack([linear, centre - linear @ (IMAGE / 2)])  # from the image to the area
    columns, rows = np.meshgrid(*(np.arange(side) + 0.5 for side in IMAGE))
    pixels = np.stack([columns, rows], axis=-1) @ linear.T + matrix[:, 2]
    picture = Pyramid(to_gray(read_image(picture_of(name, source), AREA))).sample(pixels)
    size, to_print = IMAGE, lambda pixels: pixels
    if situation.on_table:
        picture, size, to_print = photograph(picture), PHOTO, print_pixels
    image = folder / "image.png"
    array_to_image(np.dstack([picture, picture, picture, np.full_like(picture, 255)])).save(str(image))

    there = area_of(PLACES[place])
    expected = there.to_map(centre + IMAGE[0] * np.array([situation.right, situation.down]))
    view = View(*expected, *(size * situation.size * there.pixel_size))
    pixels = grid(size, 0.08)
    pixels = pixels[(np.abs(to_print(pixels) / IMAGE - 0.5) < 0.5).all(axis=1)]  # not the table
    truth = area.to_map(to_print(pixels) @ linear.T + matrix[:, 2] + PLACES[name].shift)
    return Case(image, view, basemaps, pixels, truth, IMAGE[0] * area.pixel_size)


def scan_of(sheet: str) -> tuple[Path, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """The file, its size, and the function that tells where its pixels belong on the map."""
    file = CACHE / f"{sheet[3:]}.tif"
    if not file.exists():
        content, problem = fetch(f"{USGS}/{quote(sheet)}_geo.tif", {})
        assert not problem, problem
        CACHE.mkdir(exist_ok=True)
        file.write_bytes(content)
    layer = QgsRasterLayer(str(file))
    size, extent = np.array([layer.width(), layer.height()]), layer.extent()
    transform = QgsCoordinateTransform(layer.crs(), matching_crs(), QgsCoordinateTransformContext())

    def to_map(pixels: np.ndarray) -> np.ndarray:
        points = (extent.xMinimum(), extent.yMaximum()) + pixels / size * (extent.width(), -extent.height())
        return np.array([(point.x(), point.y()) for point in (transform.transform(x, y) for x, y in points.tolist())])

    return file, size, to_map


def complete_sheet(sheet: str, title: str) -> Case:
    """A scan with everything around the map. The plugin isn't told that the file contains its true place."""
    situation, (image, size, to_map) = SITUATIONS[title], scan_of(sheet)
    left, right, centre = to_map(size * [[0, 0.5], [1, 0.5], [0.5, 0.5]])
    width = np.linalg.norm(right - left)
    if title == "elsewhere":
        group = CONTROL_SHEETS if sheet in CONTROL_SHEETS else TUNING_SHEETS
        _, other_size, other_to_map = scan_of(group[group.index(sheet) - 3])
        centre = other_to_map(other_size[None] / 2)[0]
    expected = centre + width * np.array([situation.right, -situation.down])
    view = View(*expected, *(size * situation.size * width / size[0]), -situation.rotation)
    pixels = grid(size, 0.12)  # without the margins
    return Case(image, view, [source.basemap() for source in automatic_sources()], pixels, to_map(pixels), width)


def attempt(network, case: Case) -> Result:
    location, started = Location(case.view, "the benchmark"), time.time()
    try:
        solution = match_image(case.image, location, case.basemaps, network).solve(matching_crs())
    except GeoreferencingError as error:
        return Result("not found", str(error), time.time() - started)
    seconds = time.time() - started
    error = np.sqrt(((solution.transform(case.pixels) - case.truth) ** 2).sum(axis=1).mean()) / case.width
    verdict = "correct" if error < CORRECT else "WRONG"
    if not solution.reliable:
        verdict = verdict.lower() + ", flagged"
    basis = f"{solution.coverage:4.0%} covered, {solution.transform.kind}, {solution.match.basemap}"
    return Result(verdict, f"error {error:6.2%}, {basis}", seconds)


def main(words: list[str]) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # needs no screen
    application = QgsApplication([], False)
    application.initQgis()
    runtime.home = lambda: ROOT / "tests" / ".model"  # where the tests keep the model, too
    runtime.install()
    network = runtime.load_network()
    results: dict[str, list[Result]] = defaultdict(list)
    with tempfile.TemporaryDirectory() as folder:
        cases = []
        for name, place in PLACES.items():
            group = "control" if name in CONTROL else "tuning"
            for source in place.sources:
                make = partial(cut_out, Path(folder), name, SOURCES[source])
                cases += [(f"{name} {source}", title, group, make) for title in SITUATIONS]
        for sheet in TUNING_SHEETS + CONTROL_SHEETS:
            group = "control sheet" if sheet in CONTROL_SHEETS else "tuning sheet"
            _, name, _, year, _ = sheet.split("_")
            make = partial(complete_sheet, sheet)
            cases += [(f"{name} {year}", title, group, make) for title in SITUATIONS if title != "on a table"]
        for name, title, group, make in cases:
            label = f"{name}, {title} ({group})"
            if all(word.lower() in label.lower() for word in words):
                result = attempt(network, make(title))
                results[title + ", sheets" * ("sheet" in group)].append(result)
                print(f"{label:52}{result.verdict:18}{result.details:70}{result.seconds:4.0f} s", flush=True)

    verdicts = ("correct", "correct, flagged", "wrong, flagged", "WRONG", "not found")
    print("\n" + " " * 24 + "".join(f"{verdict:>18}" for verdict in (*verdicts, "seconds")))
    for title, group in results.items():
        counts = [sum(result.verdict == verdict for result in group) for verdict in verdicts]
        seconds = np.mean([result.seconds for result in group])
        print(f"{title:24}" + "".join(f"{count:18}" for count in counts) + f"{seconds:18.0f}")


if __name__ == "__main__":
    main(sys.argv[1:])
