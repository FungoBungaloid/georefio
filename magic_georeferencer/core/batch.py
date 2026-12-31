"""Georeferencing many images one after the other, and keeping a record of it."""

import csv
import logging
import os
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from ..matchanything.network import Network
from .basemaps import Basemap
from .errors import GeoreferencingError, explain
from .georeferencer import Options, Solution, match_image
from .locations import Location
from .raster import check_target

logger = logging.getLogger(__name__)

# Not every QGIS can open all of them. But it's better to report such an image than to leave it out silently.
SUFFIXES = (
    *(".bmp", ".ecw", ".gif", ".heic", ".jp2", ".jpeg", ".jpg"),
    *(".pdf", ".png", ".sid", ".tif", ".tiff", ".vrt", ".webp"),
)
ENDING = "_georef"  # added to the names of results
REPORT = "georeferencing.csv"


class Outcome(NamedTuple):
    """What has become of one image."""

    image: Path
    target: Path
    location: Optional[Location]
    solution: Optional[Solution]
    error: str

    @property
    def status(self) -> str:
        return "failed" if self.solution is None else "done" if self.solution.reliable else "please check"


def find_images(paths: Iterable[Path], check: Callable[[], None] = lambda: None) -> list[Path]:
    """Image files, and those in folders and their subfolders except for results of this plugin.

    `check` is called often; raise an exception from it to stop.
    """
    found: list[Path] = []
    for path in paths:
        if path.is_file():
            found.append(path)
            continue
        images = []
        for folder, _, names in os.walk(path):  # unlike Path.rglob, it goes on if a folder can't be read
            check()
            images += [Path(folder, name) for name in names if name.lower().endswith(SUFFIXES)]
        found += sorted(image for image in images if not image.stem.endswith(ENDING))
    return found


def target_of(image: Path, folder: Optional[Path] = None) -> Path:
    """The file for the georeferenced copy of an image: in a folder, or next to the image."""
    return (folder or image.parent) / f"{image.stem}{ENDING}.tif"


def georeference_many(
    images: Sequence[Path],
    folder: Optional[Path],
    locate: Callable[[Path], Optional[Location]],
    basemaps: Sequence[Basemap],
    network: Network,
    options: Options,
    save_points: bool = False,
    progress: Callable[[float, str], None] = lambda fraction, message: None,
) -> Iterator[Outcome]:
    """Georeference images. A problem with one of them doesn't stop the others.

    A report with one line per image is saved along with the results. It is only ever
    added to, so that it stays complete if a large job is done in several goes.
    """
    targets: set[Path] = set()
    for i, image in enumerate(images):

        def report(fraction: float, message: str = "", i: int = i, image: Path = image) -> None:
            progress((i + fraction) / len(images), f"{i + 1} of {len(images)}: {image.name}. {message}")

        target, location, solution, error = target_of(image, folder), None, None, ""
        try:
            report(0, "Looking up its position")
            if target in targets:
                raise GeoreferencingError(
                    "Another image has the same name. Rename one of them, or save the results next to the images."
                )
            targets.add(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            check_target(image, target)
            location = locate(image)
            if location is None:
                raise GeoreferencingError("The position is unknown.")
            match = match_image(
                image, location, basemaps, network, lambda fraction, message: report(0.8 * fraction, message)
            )
            solution = match.write(target, options, lambda fraction: report(0.8 + 0.2 * fraction, "Writing the result"))
            if save_points:
                solution.write_points(target.with_suffix(".points"))
        except Exception as problem:
            error = explain(problem)
        outcome = Outcome(image, target, location, solution, error)
        try:
            _add_to_report(target.with_name(REPORT), outcome)
        except OSError as problem:  # e.g. because it is open in a spreadsheet program
            logger.warning("Can't add %s to the report: %s", image, problem)
        yield outcome


def _add_to_report(file: Path, outcome: Outcome) -> None:
    solution = outcome.solution
    row = {
        "time": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "image": outcome.image,
        "status": outcome.status,
        "problem": outcome.error,
        "position from": outcome.location.source if outcome.location else "",
        "result": outcome.target if solution else "",
        "matched with": solution.match.basemap if solution else "",
        "matches": len(solution.coordinates) if solution else "",
        "covered part of the image": f"{solution.coverage:.2f}" if solution else "",
        "deviation in pixels": f"{solution.deviation:.2f}" if solution else "",
        "deviation in metres": f"{solution.deviation * solution.pixel_size:.2f}" if solution else "",
        "transformation": solution.transform.kind if solution else "",
        "coordinate system": solution.crs.authid() if solution else "",
    }
    is_new = not file.exists()
    encoding = "utf-8-sig" if is_new else "utf-8"  # the signature at the beginning is for Excel
    with file.open("a", newline="", encoding=encoding) as stream:
        writer = csv.DictWriter(stream, list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
