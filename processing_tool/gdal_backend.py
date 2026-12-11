"""
In-process GDAL georeferencing backend for batch processing.

Replaces the subprocess-based core.Georeferencer for the Processing
algorithm: gdal.Translate attaches GCPs to an in-memory VRT and gdal.Warp
produces the output GeoTIFF. Running in-process means no dependency on
gdal_translate/gdalwarp being in PATH, and the warp can report progress
and be cancelled through QgsProcessingFeedback.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from osgeo import gdal

RESAMPLING_MAP = {
    'nearest': 'near',
    'bilinear': 'bilinear',
    'cubic': 'cubic',
    'cubicspline': 'cubicspline',
    'lanczos': 'lanczos',
}


class WarpCancelled(Exception):
    """Raised when the user cancels during gdal.Warp."""


def auto_polynomial_order(num_gcps: int) -> int:
    """Mirror GDAL's automatic polynomial order selection for GCP warping."""
    if num_gcps >= 10:
        return 3
    if num_gcps >= 6:
        return 2
    return 1


def resolve_transform(transform: str, num_gcps: int) -> Tuple[bool, Optional[int], str]:
    """Return (use_tps, polynomial_order, label) for a transform setting."""
    if transform == 'tps':
        return True, None, 'thin_plate_spline'
    if transform == 'auto':
        order = auto_polynomial_order(num_gcps)
        return False, order, f'polynomial_{order} (auto)'
    # 'polynomial_1' / 'polynomial_2' / 'polynomial_3'
    order = int(transform.rsplit('_', 1)[-1])
    return False, order, f'polynomial_{order}'


def _polynomial_design(x: np.ndarray, y: np.ndarray, order: int) -> np.ndarray:
    terms = []
    for total in range(order + 1):
        for i in range(total + 1):
            terms.append((x ** (total - i)) * (y ** i))
    return np.stack(terms, axis=1)


def fit_rmse(
    pixel: np.ndarray,
    map_xy: np.ndarray,
    order: int,
    src_size: Tuple[int, int],
) -> Tuple[Optional[float], Optional[float]]:
    """Least-squares polynomial fit residuals as an accuracy estimate.

    Returns (rmse_map_units, rmse_source_pixels_estimate). The pixel RMSE
    is approximated through the mean linear scale of an affine fit, so it
    is a diagnostic, not an exact GDAL residual.
    """
    n = len(pixel)
    min_points = (order + 1) * (order + 2) // 2
    if n < min_points or n < 3:
        return None, None
    try:
        src_w, src_h = float(src_size[0]), float(src_size[1])
        x = pixel[:, 0] / src_w
        y = pixel[:, 1] / src_h
        design = _polynomial_design(x, y, order)
        coef_x, _, _, _ = np.linalg.lstsq(design, map_xy[:, 0], rcond=None)
        coef_y, _, _, _ = np.linalg.lstsq(design, map_xy[:, 1], rcond=None)
        pred = np.stack([design @ coef_x, design @ coef_y], axis=1)
        residuals = np.linalg.norm(map_xy - pred, axis=1)
        rmse_map = float(np.sqrt(np.mean(residuals ** 2)))

        # Mean map-units-per-source-pixel from an affine fit.
        affine = _polynomial_design(x, y, 1)  # columns: [1, x, y] (normalized)
        ax, _, _, _ = np.linalg.lstsq(affine, map_xy[:, 0], rcond=None)
        ay, _, _, _ = np.linalg.lstsq(affine, map_xy[:, 1], rcond=None)
        # Columns: constant, d/dx (normalized), d/dy (normalized).
        jac = np.array([
            [ax[1] / src_w, ax[2] / src_h],
            [ay[1] / src_w, ay[2] / src_h],
        ])
        scale = float(np.sqrt(abs(np.linalg.det(jac))))
        rmse_px = rmse_map / scale if scale > 1e-12 else None
        return rmse_map, rmse_px
    except Exception:
        return None, None


def georeference(
    source_path: str,
    gcps: List[gdal.GCP],
    gcp_crs_wkt: str,
    output_path: Path,
    dst_crs_wkt: Optional[str] = None,
    transform: str = 'auto',
    resampling: str = 'cubic',
    compression: str = 'LZW',
    feedback=None,
    progress_base: float = 0.0,
    progress_span: float = 100.0,
) -> Tuple[str, Optional[int], bool]:
    """Attach GCPs and warp the source image to a georeferenced GeoTIFF.

    Returns (transform_label, polynomial_order, use_tps).
    Raises WarpCancelled on user cancellation, RuntimeError on failure.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gdal.ErrorReset()
    src_ds = gdal.Open(str(source_path), gdal.GA_ReadOnly)
    if src_ds is None:
        raise RuntimeError(
            f'Cannot open source image: {source_path} ({gdal.GetLastErrorMsg()})'
        )

    vrt_ds = None
    out_ds = None
    cancelled = {'flag': False}

    def warp_callback(complete, message, user_data):
        if feedback is not None:
            if feedback.isCanceled():
                cancelled['flag'] = True
                return 0
            feedback.setProgress(progress_base + progress_span * float(complete))
        return 1

    try:
        vrt_ds = gdal.Translate(
            '', src_ds, format='VRT', GCPs=gcps, outputSRS=gcp_crs_wkt
        )
        if vrt_ds is None:
            raise RuntimeError(
                f'Failed to attach GCPs to image: {gdal.GetLastErrorMsg()}'
            )

        use_tps, order, label = resolve_transform(transform, len(gcps))

        creation_options = ['TILED=YES', 'BIGTIFF=IF_SAFER']
        comp = (compression or 'NONE').upper()
        if comp != 'NONE':
            creation_options.append(f'COMPRESS={comp}')

        warp_kwargs = dict(
            format='GTiff',
            dstSRS=dst_crs_wkt or gcp_crs_wkt,
            resampleAlg=RESAMPLING_MAP.get(resampling, 'cubic'),
            creationOptions=creation_options,
            multithread=True,
            warpOptions=['NUM_THREADS=ALL_CPUS'],
            errorThreshold=0.125,
        )
        if use_tps:
            warp_kwargs['tps'] = True
        elif order is not None:
            warp_kwargs['polynomialOrder'] = order

        if output_path.exists():
            output_path.unlink()

        gdal.ErrorReset()
        out_ds = gdal.Warp(
            str(output_path), vrt_ds, callback=warp_callback, **warp_kwargs
        )

        if cancelled['flag']:
            raise WarpCancelled('Cancelled by user')
        if out_ds is None:
            raise RuntimeError(f'gdal.Warp failed: {gdal.GetLastErrorMsg()}')
        out_ds = None  # flush to disk

        if not output_path.exists():
            raise RuntimeError(f'Output file was not created: {output_path}')

        return label, order, use_tps

    except Exception:
        # Remove partial output so failed/cancelled runs leave no junk.
        try:
            if out_ds is not None:
                out_ds = None
            if output_path.exists():
                output_path.unlink()
        except OSError:
            pass
        if cancelled['flag']:
            # With GDAL exceptions enabled Warp raises instead of returning
            # None on cancel; keep the cancellation semantics either way.
            raise WarpCancelled('Cancelled by user') from None
        raise
    finally:
        vrt_ds = None
        src_ds = None
