# Magic Georeferencer — Processing Toolbox (batch)

Batch georeferencing of non-georeferenced images against a **local
georeferenced raster** (no online basemap required).

Toolbox location: **Magic Georeferencer → Batch georeference images
(local reference)**. Right-click the algorithm and choose
*Run as Batch Process…* to use the standard QGIS batch interface, or add it to
a Processing model.

## Requirements

- Plugin Python dependencies installed (torch, transformers, opencv, scipy).
  Run the Magic Georeferencer toolbar dialog once — it offers to install them.
- MatchAnything model weights (~400 MB). Downloaded automatically on first
  run (also cached by the GUI dialog).
- The **reference raster must be georeferenced and have a CRS**: GeoTIFF, or
  PNG/JPG + world file (`.pgw`/`.jgw`/`.wld`) + projection (`.prj`).

## Parameters

| Parameter | Description |
|---|---|
| Reference image | Georeferenced raster used as the matching reference |
| Target images | Images to georeference (project layers or files) |
| Target localization | Mode 1: reference extent ≈ target extent. Mode 2: search the target inside a large reference (coarse-to-fine sliding windows) |
| Output folder | Where `{name}{suffix}.tif` files are written |
| Image suffix | Default `_georef` |
| Output CRS | Optional; defaults to the reference CRS |
| Quality preset | Confidence threshold: strict 0.85 / balanced 0.70 / permissive 0.55 / very permissive 0.20 |
| Minimum matches/GCPs | Below this the image is reported as failed |
| Transformation | Auto (poly order by GCP count), polynomial 1–3, TPS |
| Resampling / Compression | GDAL warp settings (default cubic / LZW) |
| Overwrite | Off: existing outputs are skipped and listed in the report |
| Maximum working resolution | Advanced; longest side of images loaded for matching (default 2048 px) |
| Maximum search windows | Advanced; cap per search scale in mode 2 (default 64) |
| Batch report | Optional CSV/HTML; defaults to `georef_batch_report.csv` in the output folder |

## Behavior

- One failed image does **not** stop the batch; statuses (`ok`, `failed`,
  `skipped`, `cancelled`), match counts, confidence, transform and RMSE
  estimates are written to the report.
- Progress and cancellation are fully supported (including during GDAL warp).
- The model is loaded once per run and unloaded afterwards.
- GCPs are computed through the exact affine geotransform of the reference
  window, so rotated/skewed references are supported.
- All diagnostics (pipeline messages, MatchAnything debug prints, warnings,
  progress bars) go to the **"Magic Georeferencer" tab of the QGIS Log
  Messages panel** (View → Panels → Log Messages). Nothing is printed to the
  Python console during batch runs; output of other threads/plugins is not
  intercepted.

## Mode 2 notes (search inside a large reference)

1. Coarse global match (whole reference downsampled to ≤1536 px).
2. If it fails: sliding windows at target-footprint hypotheses of 1/2, 1/4,
   1/8, 1/16 of the reference width, 25% overlap, best window kept.
3. Fine pass: re-match against a tight, high-resolution crop around the
   estimated footprint for maximum accuracy.

Very small targets in huge references may need a larger *Maximum search
windows* value; the search is CPU-heavy without a CUDA GPU.

## Architecture

```
processing_tool/
  provider.py                    Processing provider ("Magic Georeferencer")
  batch_georeference_algorithm.py  parameters, feedback, report wiring
  batch_pipeline.py              headless orchestration, search strategies
  reference_providers.py         GDAL reference windows (RGB, any scale)
  gdal_backend.py                GCP VRT + cancellable gdal.Warp, RMSE
  report.py                      CSV / HTML batch report
  log_bridge.py                  stdout/stderr -> "Magic Georeferencer" log tab
  processing_dialog_compat.py    guard for QGIS "AlgorithmDialog has been deleted" bug
```

Reuses `core.ModelManager` and `core.Matcher` from the main plugin. The GUI
is not touched. An XYZ-tile reference provider can be added later behind the
same `ReferenceWindow` interface.

## Known QGIS issue worked around

Running any algorithm from the Processing **history** can crash QGIS 3.44.x
with `RuntimeError: wrapped C/C++ object of type AlgorithmDialog has been
deleted` (QGIS bug #16858). The cause is in QGIS core
(`processing.tools.general.execAlgorithmDialog` reads `dlg.results()` after the
dialog has already scheduled its own deletion), not in this plugin.

While the provider is loaded, `processing_dialog_compat.py` wraps
`execAlgorithmDialog` so that this specific error is caught, the previous map
tool is restored, and an empty result is returned instead of crashing. Output
layers are unaffected (they are loaded by the dialog before it closes). The
wrapper is removed when the plugin is unloaded and is a transparent
pass-through whenever the bug does not occur.
