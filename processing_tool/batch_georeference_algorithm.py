"""
Processing algorithm: batch georeferencing against a local reference raster.

Part of the "Magic Georeferencer" Processing provider. The algorithm is a
thin parameter/feedback wrapper; all work happens in batch_pipeline.py.
Heavy imports are deferred to processAlgorithm so that opening the Toolbox
never loads torch/GDAL pipelines.
"""

import json
from pathlib import Path

from qgis.PyQt.QtCore import QCoreApplication
from qgis.core import (
    Qgis,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputNumber,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)

# Fallback values mirroring config/default_settings.json.
_DEFAULT_THRESHOLDS = {
    'strict': 0.85,
    'balanced': 0.70,
    'permissive': 0.55,
    'very_permissive': 0.20,
}
_DEFAULT_MIN_GCPS = 6

_QUALITY_KEYS = ['strict', 'balanced', 'permissive', 'very_permissive']
_TRANSFORMS = ['auto', 'polynomial_1', 'polynomial_2', 'polynomial_3', 'tps']
_RESAMPLINGS = ['nearest', 'bilinear', 'cubic', 'cubicspline', 'lanczos']
_COMPRESSIONS = ['LZW', 'DEFLATE', 'PACKBITS', 'NONE']


def _load_matching_config():
    config_path = (
        Path(__file__).resolve().parent.parent / 'config' / 'default_settings.json'
    )
    thresholds = dict(_DEFAULT_THRESHOLDS)
    min_gcps = _DEFAULT_MIN_GCPS
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        matching = config.get('matching', {})
        thresholds.update(matching.get('confidence_thresholds', {}))
        min_gcps = int(matching.get('min_gcps', min_gcps))
    except (OSError, ValueError):
        pass
    return thresholds, min_gcps


class BatchGeoreferenceAlgorithm(QgsProcessingAlgorithm):
    """Georeference a batch of images against one georeferenced raster."""

    REFERENCE = 'REFERENCE'
    TARGETS = 'TARGETS'
    SEARCH_MODE = 'SEARCH_MODE'
    OUTPUT_FOLDER = 'OUTPUT_FOLDER'
    SUFFIX = 'SUFFIX'
    TARGET_CRS = 'TARGET_CRS'
    QUALITY = 'QUALITY'
    MIN_GCPS = 'MIN_GCPS'
    TRANSFORM = 'TRANSFORM'
    RESAMPLING = 'RESAMPLING'
    COMPRESSION = 'COMPRESSION'
    OVERWRITE = 'OVERWRITE'
    MAX_LOAD_DIM = 'MAX_LOAD_DIM'
    MAX_WINDOWS = 'MAX_WINDOWS'
    REPORT = 'REPORT'
    SUCCESS_COUNT = 'SUCCESS_COUNT'
    FAILED_COUNT = 'FAILED_COUNT'

    def tr(self, string):
        return QCoreApplication.translate('BatchGeoreferenceAlgorithm', string)

    def createInstance(self):
        return BatchGeoreferenceAlgorithm()

    def name(self):
        return 'batch_georeference_images'

    def displayName(self):
        return self.tr('Batch georeference images (local reference)')

    def shortHelpString(self):
        return self.tr(
            '<p>Automatically georeferences a batch of non-georeferenced '
            'images (scanned maps, aerial photos, UAV frames) against a '
            '<b>local georeferenced raster</b> using the MatchAnything AI '
            'model. No online basemap is used.</p>'
            '<p><b>Reference image</b> must be georeferenced and have a CRS '
            '(GeoTIFF, or PNG/JPG with a world file and projection).</p>'
            '<p><b>Search modes:</b><br>'
            '1. <i>Reference covers target</i> - the reference extent roughly '
            'matches each target image (fastest, most reliable).<br>'
            '2. <i>Search inside large reference</i> - each target covers only '
            'a part of the reference; the algorithm locates it with a '
            'coarse-to-fine multi-scale window search (slower, especially on '
            'CPU).</p>'
            '<p><b>Outputs:</b> one GeoTIFF per target named '
            '<i>{original name}{suffix}.tif</i> in the output folder, plus a '
            'CSV/HTML report with match counts, confidence, transform and '
            'RMSE estimates. A failed image does not stop the batch.</p>'
            '<p><b>Requirements:</b> plugin Python dependencies (torch, '
            'transformers, opencv) must be installed - run the Magic '
            'Georeferencer toolbar dialog once to install them. Model weights '
            'are downloaded automatically on first use. Output CRS defaults '
            'to the reference CRS.</p>'
            '<p>Tip: for very small targets inside a huge reference, increase '
            '"Maximum search windows" (advanced).</p>'
            '<p>All detailed logs (pipeline messages and matcher debug '
            'output) are written to the <b>Magic Georeferencer</b> tab of '
            'the QGIS Log Messages panel, not to the Python console.</p>'
        )

    def initAlgorithm(self, config=None):
        thresholds, min_gcps_default = _load_matching_config()

        self.addParameter(QgsProcessingParameterRasterLayer(
            self.REFERENCE,
            self.tr('Reference image (georeferenced raster)'),
        ))
        self.addParameter(QgsProcessingParameterMultipleLayers(
            self.TARGETS,
            self.tr('Target images (to georeference)'),
            layerType=QgsProcessing.TypeRaster,
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.SEARCH_MODE,
            self.tr('Target localization'),
            options=[
                self.tr('Reference extent matches target extent'),
                self.tr('Search target inside large reference'),
            ],
            defaultValue=0,
        ))
        self.addParameter(QgsProcessingParameterFolderDestination(
            self.OUTPUT_FOLDER,
            self.tr('Output folder'),
        ))
        self.addParameter(QgsProcessingParameterString(
            self.SUFFIX,
            self.tr('Image suffix'),
            defaultValue='_georef',
        ))
        self.addParameter(QgsProcessingParameterCrs(
            self.TARGET_CRS,
            self.tr('Output CRS (leave empty to use the reference CRS)'),
            optional=True,
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.QUALITY,
            self.tr('Match quality preset (confidence threshold)'),
            options=[
                f'Strict ({thresholds["strict"]:.2f})',
                f'Balanced ({thresholds["balanced"]:.2f})',
                f'Permissive ({thresholds["permissive"]:.2f})',
                f'Very permissive ({thresholds["very_permissive"]:.2f})',
            ],
            defaultValue=1,
        ))
        self.addParameter(QgsProcessingParameterNumber(
            self.MIN_GCPS,
            self.tr('Minimum number of matches/GCPs per image'),
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=min_gcps_default,
            minValue=4,
            maxValue=500,
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.TRANSFORM,
            self.tr('Transformation type'),
            options=[
                self.tr('Auto (polynomial order by GCP count)'),
                self.tr('Polynomial 1 (affine)'),
                self.tr('Polynomial 2'),
                self.tr('Polynomial 3'),
                self.tr('Thin plate spline'),
            ],
            defaultValue=0,
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.RESAMPLING,
            self.tr('Resampling'),
            options=_RESAMPLINGS,
            defaultValue=2,
        ))
        self.addParameter(QgsProcessingParameterEnum(
            self.COMPRESSION,
            self.tr('Output compression'),
            options=_COMPRESSIONS,
            defaultValue=0,
        ))
        self.addParameter(QgsProcessingParameterBoolean(
            self.OVERWRITE,
            self.tr('Overwrite existing output files'),
            defaultValue=False,
        ))

        max_dim_param = QgsProcessingParameterNumber(
            self.MAX_LOAD_DIM,
            self.tr('Maximum working resolution (longest image side, px)'),
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=2048,
            minValue=512,
            maxValue=8192,
        )
        max_dim_param.setFlags(
            max_dim_param.flags() | QgsProcessingParameterDefinition.FlagAdvanced
        )
        self.addParameter(max_dim_param)

        max_windows_param = QgsProcessingParameterNumber(
            self.MAX_WINDOWS,
            self.tr('Maximum search windows per scale (search mode only)'),
            type=QgsProcessingParameterNumber.Integer,
            defaultValue=64,
            minValue=4,
            maxValue=2000,
        )
        max_windows_param.setFlags(
            max_windows_param.flags() | QgsProcessingParameterDefinition.FlagAdvanced
        )
        self.addParameter(max_windows_param)

        self.addParameter(QgsProcessingParameterFileDestination(
            self.REPORT,
            self.tr('Batch report (optional, CSV or HTML)'),
            fileFilter='CSV files (*.csv);;HTML files (*.html)',
            optional=True,
            createByDefault=False,
        ))

        self.addOutput(QgsProcessingOutputNumber(
            self.SUCCESS_COUNT, self.tr('Successfully georeferenced images')
        ))
        self.addOutput(QgsProcessingOutputNumber(
            self.FAILED_COUNT, self.tr('Failed images')
        ))

    def processAlgorithm(self, parameters, context, feedback):
        # Lazy imports: keep plugin/Toolbox loading lightweight.
        from .batch_pipeline import (
            BatchSettings,
            PipelineError,
            run_batch,
        )
        from .log_bridge import LoggedFeedback, capture_prints, log_message
        from .reference_providers import ReferenceError
        from .report import summarize, write_report

        reference = self.parameterAsRasterLayer(parameters, self.REFERENCE, context)
        if reference is None or not reference.isValid():
            raise QgsProcessingException('Invalid reference raster layer.')

        target_layers = self.parameterAsLayerList(parameters, self.TARGETS, context)
        target_paths = [layer.source() for layer in (target_layers or [])]
        if not target_paths:
            raise QgsProcessingException('No target images provided.')

        output_folder = Path(
            self.parameterAsString(parameters, self.OUTPUT_FOLDER, context)
        )
        try:
            output_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise QgsProcessingException(f'Cannot create output folder: {exc}')

        thresholds, _ = _load_matching_config()
        quality_index = self.parameterAsEnum(parameters, self.QUALITY, context)
        confidence = thresholds[_QUALITY_KEYS[quality_index]]

        dst_crs = self.parameterAsCrs(parameters, self.TARGET_CRS, context)
        dst_crs_wkt = dst_crs.toWkt() if dst_crs.isValid() else None

        settings = BatchSettings(
            output_folder=output_folder,
            suffix=self.parameterAsString(parameters, self.SUFFIX, context),
            search_mode=self.parameterAsEnum(parameters, self.SEARCH_MODE, context),
            confidence_threshold=confidence,
            min_gcps=self.parameterAsInt(parameters, self.MIN_GCPS, context),
            transform=_TRANSFORMS[
                self.parameterAsEnum(parameters, self.TRANSFORM, context)
            ],
            resampling=_RESAMPLINGS[
                self.parameterAsEnum(parameters, self.RESAMPLING, context)
            ],
            compression=_COMPRESSIONS[
                self.parameterAsEnum(parameters, self.COMPRESSION, context)
            ],
            max_load_dim=self.parameterAsInt(parameters, self.MAX_LOAD_DIM, context),
            max_windows=self.parameterAsInt(parameters, self.MAX_WINDOWS, context),
            overwrite=self.parameterAsBool(parameters, self.OVERWRITE, context),
            dst_crs_wkt=dst_crs_wkt,
        )

        report_path = self.parameterAsString(parameters, self.REPORT, context)
        if not report_path:
            report_path = str(output_folder / 'georef_batch_report.csv')
        else:
            report_candidate = Path(report_path)
            if report_candidate.is_dir():
                # A folder was picked instead of a file: write inside it.
                report_path = str(report_candidate / 'georef_batch_report.csv')
            elif not report_candidate.suffix:
                report_path = str(report_candidate.with_suffix('.csv'))

        # Mirror pipeline messages to the "Magic Georeferencer" log tab and
        # capture every print()/stdout/stderr write of this worker thread
        # (MatchAnything debug prints, torch warnings, tqdm bars, tracebacks).
        feedback = LoggedFeedback(feedback)
        feedback.pushInfo(
            f'Batch: {len(target_paths)} image(s), '
            f'search mode {settings.search_mode + 1}, '
            f'confidence threshold {settings.confidence_threshold:.2f}'
        )

        try:
            with capture_prints():
                reports, cancelled = run_batch(
                    reference.source(), target_paths, settings, feedback
                )
        except ReferenceError as exc:
            log_message(f'Reference raster problem: {exc}', Qgis.Critical)
            raise QgsProcessingException(f'Reference raster problem: {exc}')
        except PipelineError as exc:
            log_message(str(exc), Qgis.Critical)
            raise QgsProcessingException(str(exc))

        try:
            write_report(reports, Path(report_path))
            feedback.pushInfo(f'Report written: {report_path}')
        except OSError as exc:
            feedback.reportError(f'Failed to write report: {exc}', False)

        summary = summarize(reports)
        feedback.pushInfo(
            f"Done: {summary['ok']} ok, {summary['failed']} failed, "
            f"{summary['skipped']} skipped, {summary['cancelled']} cancelled"
        )

        if cancelled:
            log_message(
                f'Batch cancelled by user. Partial report: {report_path}',
                Qgis.Warning,
            )
            raise QgsProcessingException(
                f'Cancelled by user. Partial report: {report_path}'
            )
        if summary['ok'] == 0 and summary['failed'] > 0:
            first_error = next(
                (r.error for r in reports if r.status == 'failed'), ''
            )
            log_message(
                f'All {summary["failed"]} image(s) failed. '
                f'First error: {first_error}',
                Qgis.Critical,
            )
            raise QgsProcessingException(
                f'All {summary["failed"]} image(s) failed. '
                f'First error: {first_error}. See report: {report_path}'
            )

        feedback.setProgress(100)
        return {
            self.OUTPUT_FOLDER: str(output_folder),
            self.REPORT: report_path,
            self.SUCCESS_COUNT: summary['ok'],
            self.FAILED_COUNT: summary['failed'],
        }
