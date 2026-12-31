"""Reading images of all kinds and writing georeferenced copies of them (GDAL).

GDAL either raises exceptions or returns None, depending on a global switch that belongs
to QGIS and all its plugins. The functions here work with both and always raise RuntimeError.
"""

import os
from contextlib import suppress
from pathlib import Path
from typing import Callable

import numpy as np
from osgeo import gdal

from .transforms import Transform

RESAMPLING = ("cubic", "bilinear", "lanczos", "nearest")
COMPRESSION = {"lossless": ("COMPRESS=DEFLATE", "PREDICTOR=YES"), "jpeg": ("COMPRESS=JPEG", "QUALITY=90")}
GRID = 20  # control points along each side of the image


def image_size(path: Path) -> tuple[int, int]:
    """Width and height in pixels."""
    dataset = open_raster(path)
    return dataset.RasterXSize, dataset.RasterYSize


def read_image(path: Path, max_size: int) -> np.ndarray:
    """An image as uint8 [height, width, 4] (red, green, blue, opacity), scaled down to `max_size` pixels."""
    # Resampling is left to the warper: unlike a plain decimated read it averages colours
    # rather than palette indices, and it knows about transparency and missing data.
    problem = f"Can't read {path.name}"
    source = _call(problem, gdal.Translate, "", _with_plain_colors(open_raster(path)), format="VRT")
    width, height = source.RasterXSize, source.RasterYSize
    source.SetGCPs([], "")
    source.SetProjection("")
    source.SetGeoTransform((0, 1, 0, 0, 0, -1))  # ignore georeferencing the image may already have
    scale = min(1.0, max_size / max(width, height))
    small = _call(
        problem,
        gdal.Warp,
        "",
        source,
        format="MEM",
        width=max(1, round(width * scale)),
        height=max(1, round(height * scale)),
        outputBounds=(0, -height, width, 0),
        resampleAlg="average",
        dstAlpha=not _has_alpha(source),
        multithread=True,
    )
    # Not with ReadAsArray(), because that fails if another plugin has installed a newer NumPy than GDAL was built for.
    simple = small.GetRasterBand(1).DataType == gdal.GDT_Byte
    width, height = small.RasterXSize, small.RasterYSize
    data = small.ReadRaster(0, 0, width, height, buf_type=gdal.GDT_Byte if simple else gdal.GDT_Float32)
    *colors, opacity = np.frombuffer(data, np.uint8 if simple else np.float32).reshape(-1, height, width)
    colors, opaque = np.stack(colors[:3] if len(colors) >= 3 else colors[:1] * 3, axis=2), opacity > 0
    if not simple:
        colors = np.nan_to_num(colors)
        low, high = np.percentile(colors[opaque], (1, 99)) if opaque.any() else (0, 1)
        colors = np.clip((colors - low) * (255 / max(high - low, 1e-9)), 0, 255).astype(np.uint8)
    return np.dstack([colors, opaque.astype(np.uint8) * 255])


def check_target(source: Path, target: Path) -> None:
    """Raise an error if the result can't be written there. It is better to know that before minutes of matching."""
    # Comparing names isn't enough: some systems don't care about upper and lower case, for example.
    if source.exists() and target.exists() and source.samefile(target):
        raise RuntimeError("Please save the result under another name: the image itself is never changed.")
    try:
        _unfinished(target).touch()
    except OSError as error:
        raise RuntimeError(f"Can't write {target}: {error.strerror}") from error
    with suppress(OSError):  # e.g. if a virus scanner is looking at it
        _unfinished(target).unlink()


def _unfinished(target: Path) -> Path:
    """The file that becomes the result when it is complete."""
    return target.with_name(target.stem + ".part.tif")


def write_georeferenced(
    source: Path,
    target: Path,
    transform: Transform,
    crs_wkt: str,
    resampling: str = "cubic",
    compression: str = "lossless",
    progress: Callable[[float], None] = lambda fraction: None,
) -> None:
    """Write `source`, warped with `transform`, as a cloud optimized GeoTIFF with transparent surroundings."""
    check_target(source, target)
    problem, image = f"Can't write {target}", _with_plain_colors(open_raster(source))
    if image.RasterCount - _has_alpha(image) not in (1, 3) or image.GetRasterBand(1).DataType != gdal.GDT_Byte:
        compression = "lossless"  # JPEG can't store such images, and GDAL would write an empty one
    size = np.array([image.RasterXSize, image.RasterYSize], float)  # the number of pixels can exceed 32 bits
    pixel = _pixel_size(transform, size)
    placed = _call(
        problem, gdal.Translate, "", image, format="VRT", outputSRS=crs_wkt, GCPs=_control_grid(transform, size)
    )
    stopped = []

    def callback(fraction, _message, _data):
        try:
            if not stopped:
                progress(fraction)
        except BaseException as error:  # must not pass through GDAL
            stopped.append(error)
        return not stopped

    straight = transform.kind in ("similarity", "affine")
    try:
        written = _call(
            problem,
            gdal.Warp,
            str(_unfinished(target)),
            placed,
            format="COG",
            xRes=pixel,
            yRes=pixel,
            resampleAlg=resampling,
            dstAlpha=not _has_alpha(placed),
            multithread=True,
            warpMemoryLimit=512,
            callback=callback,
            creationOptions=[*COMPRESSION[compression], "BIGTIFF=IF_SAFER", "NUM_THREADS=ALL_CPUS"],
            **({"polynomialOrder": 1} if straight else {"tps": True}),
        )
        del written  # closes the file
        os.replace(_unfinished(target), target)
    except RuntimeError:
        if stopped:
            raise stopped.pop() from None  # popped, or it would keep itself and the open files alive
        raise
    finally:
        _unfinished(target).unlink(missing_ok=True)


def _pixel_size(transform: Transform, size: np.ndarray) -> float:
    """Makes the result as fine as the image in its middle.

    GDAL would lose details if a photo was taken at an angle, or if the result is in degrees.
    """
    left, right, top, bottom = transform(size * [[0.25, 0.5], [0.75, 0.5], [0.5, 0.25], [0.5, 0.75]])
    fine = (np.linalg.norm([right - left, bottom - top], axis=1) / (size / 2)).min()
    # With matches in a small part of the image only, a polynomial can put the rest of it very far away.
    area = np.ptp(transform(_grid(size)), axis=0).prod()
    return float(max(fine, np.sqrt(area / (10 * size.prod()))))


def _grid(size: np.ndarray, beyond: int = 0) -> np.ndarray:
    """Regularly spaced points of an image, and that many rows of points beyond its edges."""
    steps = np.arange(-beyond, GRID + beyond) / (GRID - 1)
    return np.stack(np.meshgrid(steps, steps), axis=2).reshape(-1, 2) * size


def _control_grid(transform: Transform, size: np.ndarray) -> list:
    """Points that make GDAL reproduce our transformation.

    GDAL can't be handed a transformation, only control points through which it lays its
    own. Exact points on a regular grid leave it no choice: a polynomial fits them
    perfectly, and between them a thin plate spline follows any smooth transformation.
    The spline is less precise at the edges of the grid, so this extends beyond the image.
    """
    pixels = _grid(size, beyond=2)
    return [
        gdal.GCP(x, y, 0, column, row) for (x, y), (column, row) in zip(transform(pixels).tolist(), pixels.tolist())
    ]


def open_raster(path: Path) -> gdal.Dataset:
    dataset = _call(f"Can't open {path.name}", gdal.OpenEx, str(path), gdal.OF_RASTER | gdal.OF_VERBOSE_ERROR)
    if dataset.RasterCount == 0:
        raise RuntimeError(f"Can't open {path.name}: It contains several images. Please save them separately.")
    return dataset


def _has_alpha(dataset: gdal.Dataset) -> bool:
    return dataset.GetRasterBand(dataset.RasterCount).GetColorInterpretation() == gdal.GCI_AlphaBand


def _with_plain_colors(dataset: gdal.Dataset) -> gdal.Dataset:
    """Replace palette indices, which can't be interpolated, and values of less than 8 bits by ordinary colours."""
    band = dataset.GetRasterBand(1)
    palette, bits = band.GetColorTable(), int(band.GetMetadataItem("NBITS", "IMAGE_STRUCTURE") or 8)
    if palette is not None:
        colors = np.array([palette.GetColorEntry(i) for i in range(palette.GetCount())])
        gray = (colors[:, :3] == colors[:, :1]).all()
        transparent = (colors[:, 3] < 255).any()
        change = {"rgbExpand": "rgba" if transparent else "gray" if gray else "rgb"}
    elif bits < 8:
        change = {"scaleParams": [[0, 2**bits - 1, 0, 255]]}
    else:
        return dataset
    return _call("Can't read the colours", gdal.Translate, "", dataset, format="VRT", **change)


def _call(problem: str, function: Callable, *arguments, **options) -> gdal.Dataset:
    """Call a function of GDAL that returns a dataset. If it fails, raise `problem` and the reason."""
    reasons: list[str] = []  # collected, because GDAL often has forgotten them when the function returns
    gdal.PushErrorHandler(lambda level, _number, text: reasons.append(text) if level >= gdal.CE_Failure else None)
    try:
        dataset = function(*arguments, **options)
    except RuntimeError as error:
        dataset = None
        reasons.append(str(error))
    finally:
        gdal.PopErrorHandler()
    if dataset is None:
        raise RuntimeError(f"{problem}: {reasons[0]}" if reasons else f"{problem}. Is the image damaged?")
    return dataset
