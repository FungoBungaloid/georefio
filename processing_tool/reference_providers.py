"""
Local raster reference provider for Magic Georeferencer batch processing.

Reads a georeferenced raster (GeoTIFF, or any GDAL-readable image with a
world file + CRS) as uint8 RGB windows at arbitrary scales. Every window
carries its own exact affine geotransform, so matched pixel coordinates can
be converted to map coordinates without assuming a north-up image.

Pure GDAL + numpy: no GUI objects, safe to use from a Processing worker
thread. This module is the seam for future reference sources (e.g. XYZ
tiles): any provider that yields ReferenceWindow objects can be plugged
into the batch pipeline.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from osgeo import gdal, osr

# GDAL color interpretation constants (subset).
_GCI_GRAY = 1
_GCI_PALETTE = 2
_GCI_RED = 3
_GCI_GREEN = 4
_GCI_BLUE = 5
_GCI_ALPHA = 6

_DEFAULT_GT = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


class ReferenceError(Exception):
    """Raised when a raster cannot be used as a georeferenced reference."""


@dataclass
class ReferenceWindow:
    """A raster crop as uint8 RGB plus the affine transform of ITS pixels."""

    image: np.ndarray                 # [H, W, 3] uint8 RGB
    geotransform: Tuple[float, float, float, float, float, float]
    xoff: int                         # window origin, full-resolution pixels
    yoff: int
    full_width: int                   # window size, full-resolution pixels
    full_height: int

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    def pixel_to_geo(self, px: float, py: float) -> Tuple[float, float]:
        """Map window pixel coordinates to reference CRS coordinates."""
        gt = self.geotransform
        x = gt[0] + px * gt[1] + py * gt[2]
        y = gt[3] + px * gt[4] + py * gt[5]
        return float(x), float(y)

    def corners_geo(self) -> List[Tuple[float, float]]:
        w, h = self.width, self.height
        return [
            self.pixel_to_geo(0, 0),
            self.pixel_to_geo(w, 0),
            self.pixel_to_geo(w, h),
            self.pixel_to_geo(0, h),
        ]


class RgbRasterReader:
    """Reads any GDAL raster window as a uint8 RGB numpy array.

    Handles band selection by color interpretation, palette color tables,
    single-band gray, extra bands (alpha dropped) and non-byte data types
    (2-98 percentile stretch).
    """

    def __init__(self, ds: gdal.Dataset):
        self.ds = ds
        if ds.RasterCount < 1:
            raise ReferenceError('Raster has no bands.')

        interpretations = [
            ds.GetRasterBand(i + 1).GetRasterColorInterpretation()
            for i in range(ds.RasterCount)
        ]

        def find(ci: int) -> Optional[int]:
            for i, value in enumerate(interpretations):
                if value == ci:
                    return i + 1
            return None

        r, g, b = find(_GCI_RED), find(_GCI_GREEN), find(_GCI_BLUE)
        if r and g and b:
            self.band_indices = [r, g, b]
        else:
            non_alpha = [
                i + 1 for i, value in enumerate(interpretations)
                if value != _GCI_ALPHA
            ]
            if not non_alpha:
                non_alpha = [1]
            self.band_indices = non_alpha[:3]

        # Palette lookup table for indexed single-band rasters.
        self.palette = None
        if len(self.band_indices) == 1:
            band = ds.GetRasterBand(self.band_indices[0])
            if band.GetRasterColorInterpretation() == _GCI_PALETTE:
                table = band.GetRasterColorTable()
                if table is not None and table.GetCount() > 0:
                    self.palette = np.array(
                        [table.GetColorEntry(i)[:3] for i in range(table.GetCount())],
                        dtype=np.uint8,
                    )

    def read(
        self,
        xoff: int,
        yoff: int,
        win_w: int,
        win_h: int,
        max_dim: int,
    ) -> Tuple[np.ndarray, int, int]:
        """Read a window, decimated so its longest side <= max_dim.

        Returns (image [H, W, 3] uint8, buffer_width, buffer_height).
        GDAL transparently uses overviews when available, which keeps reads
        of very large references fast.
        """
        xoff = int(max(0, min(xoff, self.ds.RasterXSize - 1)))
        yoff = int(max(0, min(yoff, self.ds.RasterYSize - 1)))
        win_w = int(min(win_w, self.ds.RasterXSize - xoff))
        win_h = int(min(win_h, self.ds.RasterYSize - yoff))
        if win_w < 8 or win_h < 8:
            raise ReferenceError(
                f'Requested window is too small ({win_w}x{win_h} px).'
            )

        scale = min(1.0, float(max_dim) / float(max(win_w, win_h)))
        buf_w = max(1, int(round(win_w * scale)))
        buf_h = max(1, int(round(win_h * scale)))

        gdal.ErrorReset()
        arr = self.ds.ReadAsArray(
            xoff, yoff, win_w, win_h,
            buf_xsize=buf_w, buf_ysize=buf_h,
            band_list=self.band_indices,
        )
        if arr is None:
            raise ReferenceError(
                f'Failed to read raster window: {gdal.GetLastErrorMsg()}'
            )
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]

        image = self._to_rgb_uint8(arr)
        return image, buf_w, buf_h

    def _to_rgb_uint8(self, arr: np.ndarray) -> np.ndarray:
        if self.palette is not None and arr.shape[0] == 1:
            idx = np.clip(arr[0], 0, len(self.palette) - 1).astype(np.intp)
            return self.palette[idx]

        bands = [self._stretch_band(arr[i]) for i in range(arr.shape[0])]
        if len(bands) < 3:
            # Gray (or gray+alpha): replicate the first band.
            return np.repeat(bands[0][..., np.newaxis], 3, axis=2)
        return np.stack(bands[:3], axis=2)

    @staticmethod
    def _stretch_band(band: np.ndarray) -> np.ndarray:
        if band.dtype == np.uint8:
            return band
        data = band.astype(np.float32)
        finite = np.isfinite(data)
        if not finite.any():
            return np.zeros(data.shape, dtype=np.uint8)
        values = data[finite]
        lo, hi = np.percentile(values, (2.0, 98.0))
        if hi - lo < 1e-6:
            lo, hi = float(values.min()), float(values.max())
        if hi - lo < 1e-6:
            hi = lo + 1.0
        out = (data - lo) / (hi - lo) * 255.0
        out[~finite] = 0.0
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


class LocalImageReferenceProvider:
    """Reference source backed by a local georeferenced raster file."""

    def __init__(self, path: str):
        self.path = str(path)
        gdal.ErrorReset()
        self.ds = gdal.Open(self.path, gdal.GA_ReadOnly)
        if self.ds is None:
            raise ReferenceError(
                f'Cannot open reference raster: {self.path} '
                f'({gdal.GetLastErrorMsg()})'
            )

        self.width = int(self.ds.RasterXSize)
        self.height = int(self.ds.RasterYSize)

        gt = tuple(float(v) for v in self.ds.GetGeoTransform())
        if gt == _DEFAULT_GT:
            raise ReferenceError(
                'Reference raster is not georeferenced (pixel-only '
                'geotransform). Use a georeferenced raster such as a '
                'GeoTIFF or an image with a world file.'
            )
        proj = self.ds.GetProjection()
        if not proj or not proj.strip():
            raise ReferenceError(
                'Reference raster has no CRS defined. Assign a CRS to the '
                'reference raster first (e.g. with gdal_edit -a_srs or '
                'QGIS "Assign Projection").'
            )
        srs = osr.SpatialReference()
        try:
            import_err = srs.ImportFromWkt(proj)
        except Exception as exc:
            raise ReferenceError(f'Invalid reference CRS WKT: {exc}')
        if import_err:
            raise ReferenceError(
                f'Invalid reference CRS WKT (GDAL error code {import_err}).'
            )
        # osr.SpatialReference.IsEmpty() exists in the C++ API but is NOT
        # exposed in the GDAL Python bindings (AttributeError on GDAL 3.11).
        # Validate the CRS by round-tripping it through WKT instead.
        exported_wkt = srs.ExportToWkt() or ''
        if not exported_wkt.strip():
            raise ReferenceError('Reference CRS is empty or invalid.')

        self.geotransform = gt
        self.crs_wkt = proj

        # Inverse affine for map -> full-resolution pixel conversion.
        matrix = np.array([[gt[1], gt[2]], [gt[4], gt[5]]], dtype=np.float64)
        if abs(float(np.linalg.det(matrix))) < 1e-12:
            raise ReferenceError('Reference geotransform is degenerate.')
        self._inv_matrix = np.linalg.inv(matrix)
        self._origin = np.array([gt[0], gt[3]], dtype=np.float64)

        self.reader = RgbRasterReader(self.ds)

    def crs_display_name(self) -> str:
        try:
            srs = osr.SpatialReference()
            srs.ImportFromWkt(self.crs_wkt)
            code = srs.GetAuthorityCode(None)
            if code:
                return f'{srs.GetAuthorityName(None) or "EPSG"}:{code}'
            name = srs.GetName() if hasattr(srs, 'GetName') else None
            return name or 'unknown CRS'
        except Exception:
            return 'unknown CRS'

    def read_window(
        self,
        xoff: int,
        yoff: int,
        win_w: int,
        win_h: int,
        max_dim: int,
    ) -> ReferenceWindow:
        """Read a full-resolution pixel window as a scaled ReferenceWindow."""
        xoff = int(max(0, min(xoff, self.width - 1)))
        yoff = int(max(0, min(yoff, self.height - 1)))
        win_w = int(min(win_w, self.width - xoff))
        win_h = int(min(win_h, self.height - yoff))

        image, buf_w, buf_h = self.reader.read(xoff, yoff, win_w, win_h, max_dim)

        sx = win_w / float(buf_w)
        sy = win_h / float(buf_h)
        gt = self.geotransform
        origin_x = gt[0] + xoff * gt[1] + yoff * gt[2]
        origin_y = gt[3] + xoff * gt[4] + yoff * gt[5]
        window_gt = (
            origin_x, gt[1] * sx, gt[2] * sy,
            origin_y, gt[4] * sx, gt[5] * sy,
        )
        return ReferenceWindow(image, window_gt, xoff, yoff, win_w, win_h)

    def full_window(self, max_dim: int) -> ReferenceWindow:
        return self.read_window(0, 0, self.width, self.height, max_dim)

    def geo_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """Map reference CRS coordinates to full-resolution pixel coords."""
        delta = np.array([x, y], dtype=np.float64) - self._origin
        px, py = self._inv_matrix @ delta
        return float(px), float(py)

    def geo_bbox_to_window(
        self,
        bbox: Tuple[float, float, float, float],
        margin_frac: float = 0.15,
    ) -> Tuple[int, int, int, int]:
        """Convert a map-coordinate bbox to a padded full-res pixel window."""
        xmin, ymin, xmax, ymax = bbox
        corners = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        pixels = [self.geo_to_pixel(x, y) for x, y in corners]
        px_min = min(p[0] for p in pixels)
        px_max = max(p[0] for p in pixels)
        py_min = min(p[1] for p in pixels)
        py_max = max(p[1] for p in pixels)

        w = max(px_max - px_min, 1.0)
        h = max(py_max - py_min, 1.0)
        xoff = int(math.floor(px_min - w * margin_frac))
        yoff = int(math.floor(py_min - h * margin_frac))
        win_w = int(math.ceil(w * (1.0 + 2.0 * margin_frac)))
        win_h = int(math.ceil(h * (1.0 + 2.0 * margin_frac)))

        xoff = max(0, xoff)
        yoff = max(0, yoff)
        win_w = min(win_w, self.width - xoff)
        win_h = min(win_h, self.height - yoff)
        return xoff, yoff, win_w, win_h

    def close(self):
        self.ds = None
        self.reader = None
