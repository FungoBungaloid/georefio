"""
Headless batch georeferencing pipeline for the Processing Toolbox.

Orchestrates, per target image:
  load -> match against local reference window(s) -> GCPs -> GDAL warp.

Reuses the plugin core (ModelManager, Matcher) but has no GUI dependency:
progress/cancellation go through QgsProcessingFeedback, errors are isolated
per image so one bad target does not abort the whole batch.

Search modes:
  0 - reference extent roughly matches the target extent (direct matching
      with a few resolution retries);
  1 - large reference: coarse global match, then multi-scale sliding-window
      search, then a fine-resolution refinement pass around the footprint.
"""

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from osgeo import gdal

from .reference_providers import (
    LocalImageReferenceProvider,
    ReferenceWindow,
    RgbRasterReader,
)
from . import gdal_backend
from .report import TargetReport


class PipelineError(Exception):
    """Fatal pipeline error (missing dependencies, model failure, ...)."""


class CancelledError(PipelineError):
    """Raised when the user cancels the batch."""


@dataclass
class BatchSettings:
    output_folder: Path
    suffix: str = '_georef'
    search_mode: int = 0              # 0 = same extent, 1 = search in reference
    confidence_threshold: float = 0.70
    min_gcps: int = 6
    transform: str = 'auto'
    resampling: str = 'cubic'
    compression: str = 'LZW'
    max_load_dim: int = 2048
    max_windows: int = 64
    overwrite: bool = False
    dst_crs_wkt: Optional[str] = None  # None = keep reference CRS


@dataclass
class MatchCandidate:
    result: object                    # core.matcher.MatchResult (filtered)
    window: ReferenceWindow
    score: float


def quality_score(match_result) -> float:
    """Weighted quality score (same weights as the GUI multi-zoom search)."""
    return (
        (match_result.num_matches() / 100.0) * 0.25
        + match_result.mean_confidence() * 0.35
        + match_result.geometric_score * 0.25
        + match_result.distribution_quality * 0.15
    )


def _check_cancelled(feedback):
    if feedback is not None and feedback.isCanceled():
        raise CancelledError('Cancelled by user')


def create_matcher(feedback):
    """Load the MatchAnything model (auto-downloading weights if missing)."""
    try:
        from ..core.model_manager import ModelManager
        from ..core.matcher import Matcher
    except ImportError as exc:
        raise PipelineError(
            f'Missing Python dependencies: {exc}. Install them via the '
            'Magic Georeferencer plugin dialog (toolbar button) or pip, '
            'then restart QGIS.'
        )

    manager = ModelManager()
    if not manager.weights_exist():
        feedback.pushInfo(
            'Model weights not found - downloading from HuggingFace '
            '(~400 MB, one-time operation)...'
        )

        def download_callback(status, current, total):
            feedback.pushInfo(f'  {status} ({current}/{total})')
            _check_cancelled(feedback)

        ok, message = manager.download_weights(download_callback)
        if not ok:
            if feedback.isCanceled():
                raise CancelledError('Cancelled by user')
            raise PipelineError(message)

    ok, message = manager.load_model()
    if not ok:
        raise PipelineError(message)
    feedback.pushInfo(message)

    try:
        matcher = Matcher(manager)
    except Exception as exc:
        raise PipelineError(f'Failed to initialize matcher: {exc}')
    return manager, matcher


def load_target(path: str, max_dim: int) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
    """Load a target image as uint8 RGB, decimated to max_dim.

    Returns (image, (fx, fy), (orig_width, orig_height)) where fx/fy scale
    matched pixel coordinates back to the ORIGINAL image resolution.
    """
    gdal.ErrorReset()
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise PipelineError(
            f'Cannot open target image: {path} ({gdal.GetLastErrorMsg()})'
        )
    try:
        reader = RgbRasterReader(ds)
        orig_w, orig_h = int(ds.RasterXSize), int(ds.RasterYSize)
        image, buf_w, buf_h = reader.read(0, 0, orig_w, orig_h, max_dim)
        return image, (orig_w / float(buf_w), orig_h / float(buf_h)), (orig_w, orig_h)
    finally:
        ds = None


def _match_and_filter(matcher, target_img, window, size, settings):
    raw = matcher.match_single_scale(target_img, window.image, size)
    filtered = matcher.filter_matches(
        raw,
        confidence_threshold=settings.confidence_threshold,
        min_gcps=settings.min_gcps,
    )
    return filtered


def _is_good(result, settings) -> bool:
    return (
        result.num_matches() >= settings.min_gcps
        and result.geometric_score >= 0.5
    )


def _is_excellent(result, settings) -> bool:
    return (
        result.num_matches() >= 2 * settings.min_gcps
        and result.geometric_score >= 0.8
        and result.mean_confidence() >= min(0.85, settings.confidence_threshold + 0.1)
    )


def match_same_extent(matcher, target_img, provider, settings, feedback, base, span):
    """Mode 0: reference extent ~ target extent. Try a few resolutions."""
    config_size = int(matcher.config['size'])
    sizes = [config_size] + [s for s in (832, 1024, 1280) if s > config_size]
    sizes = sizes[:3]

    window = provider.full_window(settings.max_load_dim)
    best = None
    attempts = 0
    for k, size in enumerate(sizes):
        _check_cancelled(feedback)
        filtered = _match_and_filter(matcher, target_img, window, size, settings)
        attempts += 1
        score = quality_score(filtered)
        feedback.pushInfo(
            f'  matching at {size}px: {filtered.num_matches()} matches, '
            f'confidence {filtered.mean_confidence():.3f}, '
            f'geometric score {filtered.geometric_score:.3f}'
        )
        if best is None or score > best.score:
            best = MatchCandidate(filtered, window, score)
        feedback.setProgress(base + span * (0.10 + 0.50 * (k + 1) / len(sizes)))
        if _is_good(filtered, settings):
            break
    return best, attempts


def _grid_positions(total: int, win: int, step_factor: float) -> List[int]:
    if win >= total:
        return [0]
    step = max(1, int(round(win * step_factor)))
    positions = list(range(0, total - win + 1, step))
    if positions[-1] != total - win:
        positions.append(total - win)
    return positions


def _build_grid(width, height, win_w, win_h, max_windows):
    """Sliding-window grid with 25% overlap, coarsened to fit the cap."""
    step_factor = 0.75
    while True:
        xs = _grid_positions(width, win_w, step_factor)
        ys = _grid_positions(height, win_h, step_factor)
        if len(xs) * len(ys) <= max_windows:
            break
        step_factor += 0.25
    if step_factor > 1.0:
        return [(x, y) for y in ys for x in xs], True  # coverage gaps
    return [(x, y) for y in ys for x in xs], False


def _footprint_bbox(result, window, target_img) -> Tuple[float, float, float, float]:
    """Approximate target footprint in reference CRS coordinates."""
    h, w = target_img.shape[:2]
    if result.transform_matrix is not None:
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        homo = np.hstack([corners, np.ones((4, 1))])
        projected = (result.transform_matrix @ homo.T).T
        denom = projected[:, 2:3]
        denom[np.abs(denom) < 1e-9] = 1e-9
        ref_px = projected[:, :2] / denom
    else:
        ref_px = result.keypoints_ref
    ref_px = np.asarray(ref_px, dtype=np.float64).reshape(-1, 2)
    ref_px[:, 0] = np.clip(ref_px[:, 0], 0, window.width)
    ref_px[:, 1] = np.clip(ref_px[:, 1], 0, window.height)
    geo = np.array([window.pixel_to_geo(float(x), float(y)) for x, y in ref_px])
    return (
        float(geo[:, 0].min()), float(geo[:, 1].min()),
        float(geo[:, 0].max()), float(geo[:, 1].max()),
    )


def match_search(matcher, target_img, provider, settings, feedback, base, span):
    """Mode 1: locate the target inside a large reference (coarse-to-fine)."""
    config_size = int(matcher.config['size'])
    search_dim = min(1024, settings.max_load_dim)
    coarse_dim = min(1536, settings.max_load_dim)
    windows_tested = 0

    # Stage 1: coarse global match (works when scale difference is moderate).
    _check_cancelled(feedback)
    coarse = provider.read_window(0, 0, provider.width, provider.height, coarse_dim)
    filtered = _match_and_filter(matcher, target_img, coarse, config_size, settings)
    windows_tested += 1
    best = MatchCandidate(filtered, coarse, quality_score(filtered))
    feedback.pushInfo(
        f'  coarse global pass: {filtered.num_matches()} matches, '
        f'confidence {filtered.mean_confidence():.3f}'
    )
    feedback.setProgress(base + span * 0.20)

    # Stage 2: multi-scale sliding-window search.
    if not _is_good(filtered, settings):
        th, tw = target_img.shape[:2]
        aspect = tw / float(th)
        stop = False
        for ratio in (0.5, 0.25, 0.125, 0.0625):
            win_w = ratio * provider.width
            win_h = win_w / aspect
            if win_h > provider.height:
                win_h = float(provider.height)
                win_w = win_h * aspect
            if win_w < 64 or win_h < 64:
                continue
            win_w, win_h = int(round(win_w)), int(round(win_h))
            grid, has_gaps = _build_grid(
                provider.width, provider.height, win_w, win_h, settings.max_windows
            )
            feedback.pushInfo(
                f'  search scale {ratio:.4f} of reference width: '
                f'{len(grid)} windows ({win_w}x{win_h} px)'
            )
            if has_gaps:
                feedback.pushInfo(
                    '  WARNING: window cap reached, search grid has coverage '
                    'gaps. Increase "Maximum search windows" if the target '
                    'is not found.'
                )
            for gi, (xoff, yoff) in enumerate(grid):
                _check_cancelled(feedback)
                try:
                    window = provider.read_window(xoff, yoff, win_w, win_h, search_dim)
                    filtered = _match_and_filter(
                        matcher, target_img, window, config_size, settings
                    )
                except Exception as exc:
                    feedback.pushInfo(f'    window ({xoff}, {yoff}) skipped: {exc}')
                    continue
                windows_tested += 1
                score = quality_score(filtered)
                if score > best.score:
                    best = MatchCandidate(filtered, window, score)
                    feedback.pushInfo(
                        f'    window ({xoff}, {yoff}): new best - '
                        f'{filtered.num_matches()} matches, '
                        f'confidence {filtered.mean_confidence():.3f}'
                    )
                feedback.setProgress(
                    base + span * (0.20 + 0.35 * (gi + 1) / max(1, len(grid)))
                )
                if _is_excellent(filtered, settings):
                    stop = True
                    break
            if stop or _is_good(best.result, settings):
                break

    if best.result.num_matches() < settings.min_gcps:
        return best, windows_tested

    # Stage 3: fine-resolution refinement around the estimated footprint.
    _check_cancelled(feedback)
    try:
        bbox = _footprint_bbox(best.result, best.window, target_img)
        xoff, yoff, win_w, win_h = provider.geo_bbox_to_window(bbox, margin_frac=0.15)
        fine = provider.read_window(xoff, yoff, win_w, win_h, settings.max_load_dim)
        filtered = _match_and_filter(matcher, target_img, fine, config_size, settings)
        windows_tested += 1
        fine_score = quality_score(filtered)
        feedback.pushInfo(
            f'  fine refinement pass: {filtered.num_matches()} matches, '
            f'confidence {filtered.mean_confidence():.3f}'
        )
        feedback.setProgress(base + span * 0.65)

        # Prefer the tighter fine window (better ground precision) unless it
        # clearly degraded; otherwise fall back to the best search window.
        if filtered.num_matches() >= settings.min_gcps and fine_score >= 0.5 * best.score:
            return MatchCandidate(filtered, fine, fine_score), windows_tested
    except Exception as exc:
        feedback.pushInfo(f'  fine refinement skipped: {exc}')
    return best, windows_tested


def build_gcps(result, window, factors, src_size, max_gcps: int = 200) -> List[gdal.GCP]:
    """Convert filtered matches to GDAL GCPs in original target pixel space.

    Generalizes core.GCPGenerator.pixel_to_geo to the full affine window
    geotransform (rotated/skewed references are handled exactly). Matches
    are deduplicated on a coarse grid (highest confidence wins) to keep
    the polynomial fit well-conditioned.
    """
    fx, fy = factors
    src_w, src_h = src_size
    pts_src = np.asarray(result.keypoints_src, dtype=np.float64) * np.array([fx, fy])
    pts_ref = np.asarray(result.keypoints_ref, dtype=np.float64).copy()
    pts_ref[:, 0] = np.clip(pts_ref[:, 0], 0, window.width)
    pts_ref[:, 1] = np.clip(pts_ref[:, 1], 0, window.height)
    confidence = np.asarray(result.confidence, dtype=np.float64)

    cell = max(16, int(max(src_w, src_h) // 48))
    seen = set()
    gcps = []
    for i in np.argsort(-confidence):
        px, py = float(pts_src[i, 0]), float(pts_src[i, 1])
        key = (int(px // cell), int(py // cell))
        if key in seen:
            continue
        seen.add(key)
        px = min(max(px, 0.0), src_w - 1.0)
        py = min(max(py, 0.0), src_h - 1.0)
        mx, my = window.pixel_to_geo(float(pts_ref[i, 0]), float(pts_ref[i, 1]))
        gcps.append(gdal.GCP(mx, my, 0.0, px, py))
        if len(gcps) >= max_gcps:
            break
    return gcps


def _sanitize_suffix(suffix: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', '_', suffix or '').strip().rstrip('.')


def _crs_display_name(wkt: str) -> str:
    try:
        from osgeo import osr
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        code = srs.GetAuthorityCode(None)
        if code:
            return f'{srs.GetAuthorityName(None) or "EPSG"}:{code}'
        name = srs.GetName() if hasattr(srs, 'GetName') else None
        return name or 'unknown CRS'
    except Exception:
        return 'unknown CRS'


def resolve_output(target_path: str, settings: BatchSettings, used_names: set) -> Optional[Path]:
    """Compute the output path; None means 'skip, file exists'."""
    target = Path(target_path)
    suffix = _sanitize_suffix(settings.suffix)
    name = f'{target.stem}{suffix}.tif'
    candidate = settings.output_folder / name

    try:
        same_file = candidate.resolve() == target.resolve()
    except OSError:
        same_file = False
    if same_file:
        raise PipelineError(
            'Output path would overwrite the source image. Set a suffix '
            'or choose a different output folder.'
        )

    counter = 1
    while name in used_names:
        name = f'{target.stem}{suffix}_{counter}.tif'
        candidate = settings.output_folder / name
        counter += 1

    if candidate.exists() and not settings.overwrite:
        return None

    used_names.add(name)
    return candidate


def run_batch(
    reference_path: str,
    target_paths: List[str],
    settings: BatchSettings,
    feedback,
) -> Tuple[List[TargetReport], bool]:
    """Process all targets. Returns (reports, cancelled)."""
    provider = LocalImageReferenceProvider(reference_path)
    feedback.pushInfo(
        f'Reference: {Path(reference_path).name} '
        f'({provider.width}x{provider.height} px, {provider.crs_display_name()})'
    )
    try:
        manager, matcher = create_matcher(feedback)
    except Exception:
        provider.close()
        raise

    reports: List[TargetReport] = []
    used_names = set()
    cancelled = False
    n = len(target_paths)

    try:
        for i, target_path in enumerate(target_paths):
            if feedback.isCanceled():
                cancelled = True
                break
            base = 5.0 + 95.0 * i / n
            span = 95.0 / n
            rep = TargetReport(name=Path(target_path).name, source=str(target_path))
            started = time.time()
            feedback.pushInfo(f'[{i + 1}/{n}] {Path(target_path).name}')
            feedback.setProgress(base)

            try:
                try:
                    is_reference = (
                        Path(target_path).resolve()
                        == Path(reference_path).resolve()
                    )
                except OSError:
                    is_reference = False
                if is_reference:
                    rep.status = 'skipped'
                    rep.error = 'Target is the reference image itself'
                    feedback.pushInfo(
                        '  skipped: target is the reference image itself'
                    )
                    continue

                out_path = resolve_output(target_path, settings, used_names)
                if out_path is None:
                    rep.status = 'skipped'
                    rep.error = 'Output file exists (overwrite disabled)'
                    feedback.pushInfo('  skipped: output file exists')
                    continue

                target_img, factors, src_size = load_target(
                    target_path, settings.max_load_dim
                )

                if settings.search_mode == 0:
                    candidate, tested = match_same_extent(
                        matcher, target_img, provider, settings, feedback, base, span
                    )
                else:
                    candidate, tested = match_search(
                        matcher, target_img, provider, settings, feedback, base, span
                    )
                rep.windows_tested = tested

                if candidate is None or candidate.result.num_matches() < settings.min_gcps:
                    found = 0 if candidate is None else candidate.result.num_matches()
                    raise PipelineError(
                        f'Not enough reliable matches ({found} < {settings.min_gcps}). '
                        'Try a more permissive quality preset, another search '
                        'mode, or a reference with a closer resolution.'
                    )

                result = candidate.result
                rep.matches_filtered = result.num_matches()
                rep.mean_confidence = result.mean_confidence()
                rep.geometric_score = float(result.geometric_score)
                rep.distribution_quality = float(result.distribution_quality)

                gcps = build_gcps(result, candidate.window, factors, src_size)
                rep.gcps_used = len(gcps)
                if len(gcps) < settings.min_gcps:
                    raise PipelineError(
                        f'Only {len(gcps)} GCPs after deduplication '
                        f'(minimum {settings.min_gcps}).'
                    )

                _check_cancelled(feedback)
                label, order, use_tps = gdal_backend.georeference(
                    target_path,
                    gcps,
                    provider.crs_wkt,
                    out_path,
                    dst_crs_wkt=settings.dst_crs_wkt,
                    transform=settings.transform,
                    resampling=settings.resampling,
                    compression=settings.compression,
                    feedback=feedback,
                    progress_base=base + 0.70 * span,
                    progress_span=0.25 * span,
                )
                rep.transform_used = label

                if order is not None:
                    pixel = np.array([[g.GCPPixel, g.GCPLine] for g in gcps])
                    map_xy = np.array([[g.GCPX, g.GCPY] for g in gcps])
                    rep.rmse_map_units, rep.rmse_source_px = gdal_backend.fit_rmse(
                        pixel, map_xy, order, src_size
                    )

                rep.output_path = str(out_path)
                rep.output_crs = _crs_display_name(
                    settings.dst_crs_wkt or provider.crs_wkt
                )
                rep.status = 'ok'
                feedback.pushInfo(
                    f'  OK: {result.num_matches()} matches, '
                    f'{len(gcps)} GCPs -> {out_path.name}'
                )

            except (CancelledError, gdal_backend.WarpCancelled):
                rep.status = 'cancelled'
                rep.error = 'Cancelled by user'
                reports.append(rep)
                cancelled = True
                break
            except Exception as exc:
                rep.status = 'failed'
                rep.error = str(exc)
                feedback.reportError(f'  FAILED: {exc}', False)
            finally:
                rep.elapsed_s = time.time() - started
                if rep.status != 'cancelled':
                    reports.append(rep)

            feedback.setProgress(base + span)
    finally:
        try:
            manager.unload_model()
        except Exception:
            pass
        provider.close()

    return reports, cancelled
