#!/usr/bin/env python3
"""Measure how reliably the plugin finds images, and how precisely it places them.

Usage, with the Python of QGIS:  python tools/benchmark.py [word ...]

Images are cut out of old maps and aerial photos on the web, and matched with today's online maps.
The plugin is told a more or less wrong place, and what it finds is compared with the true one.
Words select some of the attempts, for example "rough" or "bern 1870". All of them take some hours.
What is downloaded is kept in `tools/.benchmark` for the next time.
"""

import os
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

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

CACHE = Path(__file__).parent / ".benchmark"
AREA = 2048  # pixels along each side of a place
IMAGE = np.array([900, 702])  # width and height of the images that are cut out of it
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


PLACES = {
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
}


class Situation(NamedTuple):
    """How wrong the expected place is."""

    right: float  # in relation to the width of the image
    down: float
    size: float  # in relation to the true size
    rotation: float  # degrees, clockwise


SITUATIONS = {
    "exact": Situation(0, 0, 1, 0),
    "typical": Situation(0.15, -0.10, 1.3, 0),
    "too small": Situation(-0.10, 0.12, 0.6, 4),
    "rough": Situation(0.30, 0.22, 1.9, -6),
    "turned by 25": Situation(0.10, 0.08, 1.2, 25),
    "turned by 90": Situation(-0.08, 0.10, 1.15, 90),
    "upside down": Situation(0.05, 0.10, 1.2, 178),
    "elsewhere": Situation(0, 0, 1, 0),  # in another place, so that nothing should be found
}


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


def attempt(network, name: str, source: TileSource, title: str) -> Result:
    situation, place = SITUATIONS[title], name
    if title == "elsewhere":
        similar = [other for other in PLACES if abs(PLACES[other].zoom - PLACES[name].zoom) <= 1 and other != name]
        place = similar[(list(PLACES).index(name) + 3) % len(similar)]
    area = area_of(PLACES[place])

    basemaps = []
    for online in automatic_sources():
        layer = QgsRasterLayer(str(picture_of(place, online)), online.name)
        layer.setCrs(matching_crs())
        basemaps.append(Basemap(online.name, [layer], online.kind))

    # Cut out the image, somewhere near the centre
    random = np.random.default_rng(zlib.crc32(f"{name} {source.name} {title}".encode()))
    centre = AREA / 2 + random.uniform(-90, 90, 2)
    cos, sin = np.cos(np.radians(situation.rotation)), np.sin(np.radians(situation.rotation))
    linear = np.array([[cos, -sin], [sin, cos]])
    matrix = np.column_stack([linear, centre - linear @ (IMAGE / 2)])  # from the image to the area
    pixels = Pyramid(to_gray(read_image(picture_of(name, source), AREA))).sample(matrix, *IMAGE)

    expected = area.to_map(centre + IMAGE[0] * np.array([situation.right, situation.down]))
    location = Location(View(*expected, *(IMAGE * situation.size * area.pixel_size)), "the benchmark")
    with tempfile.TemporaryDirectory() as folder:
        image = Path(folder) / "image.png"
        array_to_image(np.dstack([pixels, pixels, pixels, np.full_like(pixels, 255)])).save(str(image))
        started = time.time()
        try:
            solution = match_image(image, location, basemaps, network).solve(matching_crs())
        except GeoreferencingError as error:
            return Result("not found", str(error), time.time() - started)
        seconds = time.time() - started

    details = f"{solution.coverage:4.0%} covered, {solution.transform.kind}, {solution.match.basemap}"
    verdict = "WRONG" if solution.reliable else "wrong, flagged"
    if title != "elsewhere":
        grid = np.stack(np.meshgrid(*(np.linspace(0.08, 0.92, 7) * side for side in IMAGE)), axis=-1).reshape(-1, 2)
        offsets = solution.transform(grid) - area.to_map(grid @ linear.T + matrix[:, 2])
        error = np.sqrt((offsets**2).sum(axis=1).mean()) / area.pixel_size / IMAGE[0]
        details = f"error {error:6.2%}, {details}"
        verdict = "correct" if error < CORRECT else verdict
    return Result(verdict, details, seconds)


def main(words: list[str]) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # needs no screen
    application = QgsApplication([], False)
    application.initQgis()
    runtime.home = lambda: ROOT / "tests" / ".model"  # where the tests keep the model, too
    runtime.install()
    network = runtime.load_network()
    results: dict[str, list[Result]] = defaultdict(list)
    for name, place in PLACES.items():
        for source in place.sources:
            for title in SITUATIONS:
                label = f"{name} {source}, {title}"
                if all(word.lower() in label.lower() for word in words):
                    result = attempt(network, name, SOURCES[source], title)
                    results[title].append(result)
                    print(f"{label:40}{result.verdict:16}{result.details:70}{result.seconds:4.0f} s", flush=True)

    verdicts = ("correct", "wrong, flagged", "WRONG", "not found")
    print("\n" + " " * 20 + "".join(f"{verdict:>16}" for verdict in (*verdicts, "seconds")))
    for title, group in results.items():
        counts = [sum(result.verdict == verdict for result in group) for verdict in verdicts]
        seconds = np.mean([result.seconds for result in group])
        print(f"{title:20}" + "".join(f"{count:16}" for count in counts) + f"{seconds:16.0f}")


if __name__ == "__main__":
    main(sys.argv[1:])
