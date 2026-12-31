"""The plugin's algorithms for the Processing toolbox, models, scripts and ``qgis_process``."""

from inspect import cleandoc
from pathlib import Path
from typing import Callable

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingOutputNumber,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
    QgsProcessingProvider,
    QgsProviderRegistry,
)
from qgis.PyQt.QtGui import QIcon

from . import HELP_URL
from .core import runtime
from .core.basemaps import Basemap, automatic_sources, matching_crs, tile_sources
from .core.errors import Cancelled, GeoreferencingError, explain
from .core.georeferencer import Options, match_image
from .core.locations import DEFAULT_WIDTH, Index, Location, camera_rotation, locate_image, view_from_extent
from .core.raster import COMPRESSION, RESAMPLING, check_target
from .core.transforms import TRANSFORMS

ICON = str(Path(__file__).with_name("icon.png"))


class Provider(QgsProcessingProvider):
    def id(self) -> str:
        return "magic_georeferencer"

    def name(self) -> str:
        return "Magic Georeferencer"

    def icon(self) -> QIcon:
        return QIcon(ICON)

    def supportedOutputRasterLayerExtensions(self) -> list[str]:
        return ["tif"]

    def loadAlgorithms(self) -> None:
        self.addAlgorithm(Georeference())
        self.addAlgorithm(Download())


class _Algorithm(QgsProcessingAlgorithm):
    """What our algorithms have in common. The docstring of a class is the help text for the user."""

    def createInstance(self) -> QgsProcessingAlgorithm:
        return type(self)()

    def icon(self) -> QIcon:
        return QIcon(ICON)

    def shortHelpString(self) -> str:
        return cleandoc(type(self).__doc__)

    def helpUrl(self) -> str:
        return HELP_URL + "#processing-toolbox-scripts-and-command-line"


class Georeference(_Algorithm):
    """Finds out where on a map an image belongs, and writes a georeferenced copy of it.

    The plugin needs to know roughly where to look: from the extent, from the list of positions, or from the image \
file itself (existing georeferencing or the GPS position of a photo). The image should roughly fill the extent.

    A list of positions is a table with the names of the images and the columns "lon" and "lat", or any vector layer.

    Check the result if the matches cover less than 60% of the image."""

    IMAGE, EXTENT, POSITIONS, WIDTH = "IMAGE", "EXTENT", "POSITIONS", "WIDTH"
    REFERENCE, LAYERS = "REFERENCE", "LAYERS"
    CRS, TRANSFORMATION, RESAMPLING, COMPRESSION = "CRS", "TRANSFORMATION", "RESAMPLING", "COMPRESSION"
    OUTPUT, POINTS = "OUTPUT", "POINTS"
    MATCHES, COVERAGE, DEVIATION = "MATCHES", "COVERAGE", "DEVIATION"

    def name(self) -> str:
        return "georeference"

    def displayName(self) -> str:
        return "Georeference image by matching with a map"

    def tags(self) -> list[str]:
        return ["georeferencer", "register", "align", "historical", "scan", "aerial", "photo", "ai"]

    def initAlgorithm(self, _configuration=None) -> None:
        def enum(name: str, description: str, options: list[str]) -> QgsProcessingParameterEnum:
            return QgsProcessingParameterEnum(
                name, description, options, defaultValue=options[0], usesStaticStrings=True
            )

        width = QgsProcessingParameterNumber(
            self.WIDTH,
            "Longer side of the image on the ground, if only its centre is known (metres)",
            defaultValue=DEFAULT_WIDTH,
            minValue=1,
        )
        resampling = enum(self.RESAMPLING, "Resampling", list(RESAMPLING))
        compression = enum(self.COMPRESSION, "Compression", list(COMPRESSION))
        for parameter in width, resampling, compression:
            parameter.setFlags(parameter.flags() | QgsProcessingParameterDefinition.Flag.FlagAdvanced)
        for parameter in (
            QgsProcessingParameterRasterLayer(self.IMAGE, "Image"),
            QgsProcessingParameterExtent(self.EXTENT, "Where to look", optional=True),
            QgsProcessingParameterFile(self.POSITIONS, "List of positions", optional=True),
            width,
            enum(
                self.REFERENCE, "Match with", ["Best online map", *(source.name for source in tile_sources().values())]
            ),
            QgsProcessingParameterMultipleLayers(self.LAYERS, "Match with these layers instead", optional=True),
            enum(self.TRANSFORMATION, "Transformation", ["auto", *TRANSFORMS]),
            QgsProcessingParameterCrs(
                self.CRS, "Coordinate system of the result, if not that of the project", optional=True
            ),
            resampling,
            compression,
            QgsProcessingParameterRasterDestination(self.OUTPUT, "Georeferenced image"),
            QgsProcessingParameterFileDestination(
                self.POINTS, "Control points", "Control points (*.points)", optional=True, createByDefault=False
            ),
        ):
            self.addParameter(parameter)
        self.addOutput(QgsProcessingOutputNumber(self.MATCHES, "Number of matches"))
        self.addOutput(QgsProcessingOutputNumber(self.COVERAGE, "Part of the image with matches (0-1)"))
        self.addOutput(QgsProcessingOutputNumber(self.DEVIATION, "Average deviation from the reference map (metres)"))

    def prepareAlgorithm(self, parameters, context, _feedback) -> bool:
        """Collect everything that belongs to the main thread."""
        layer = self.parameterAsRasterLayer(parameters, self.IMAGE, context)
        if layer is None:
            raise QgsProcessingException(self.invalidRasterError(parameters, self.IMAGE))
        path = QgsProviderRegistry.instance().decodeUri(layer.providerType(), layer.source()).get("path")
        if not path:
            raise QgsProcessingException(f"{layer.name()} is not an image file.")
        self._image = Path(path)
        layers = self.parameterAsLayerList(parameters, self.LAYERS, context)
        if layers:
            self._basemaps = [
                Basemap(
                    " and ".join(layer.name() for layer in layers), layers, transform_context=context.transformContext()
                )
            ]
        else:
            name = self.parameterAsEnumString(parameters, self.REFERENCE, context)
            sources = [source for source in tile_sources().values() if source.name == name] or automatic_sources()
            self._basemaps = [source.basemap(context.transformContext()) for source in sources]
        crs, project = self.parameterAsCrs(parameters, self.CRS, context), context.project()
        if not crs.isValid() and project:
            crs = project.crs()
        self._crs = crs if crs.isValid() else matching_crs()
        return True

    def processAlgorithm(self, parameters, context, feedback) -> dict:
        options = Options(
            self._crs,
            *(
                self.parameterAsEnumString(parameters, name, context)
                for name in (self.TRANSFORMATION, self.RESAMPLING, self.COMPRESSION)
            ),
        )
        target = self.parameterAsOutputLayer(parameters, self.OUTPUT, context)
        points = self.parameterAsFileOutput(parameters, self.POINTS, context)

        def work(progress: Callable[..., None]) -> dict:
            check_target(self._image, Path(target))
            location = self._locate(parameters, context, options)
            feedback.pushInfo(f"Position: {location.source}")
            match = match_image(
                self._image,
                location,
                self._basemaps,
                runtime.load_network(),
                lambda fraction, message: progress(0.8 * fraction, message),
            )
            solution = match.write(Path(target), options, lambda fraction: progress(0.8 + 0.2 * fraction))
            if points:
                solution.write_points(Path(points))
            (feedback.pushInfo if solution.reliable else feedback.pushWarning)(solution.describe())
            return {
                self.OUTPUT: target,
                self.POINTS: points,
                self.MATCHES: len(solution.coordinates),
                self.COVERAGE: solution.coverage,
                self.DEVIATION: solution.deviation * solution.pixel_size,
            }

        try:
            return _run(work, feedback)
        finally:
            self._basemaps.clear()  # or files would stay open if this fails, see _run

    def _locate(self, parameters, context, options: Options) -> Location:
        extent = self.parameterAsExtent(parameters, self.EXTENT, context, matching_crs())
        positions = self.parameterAsFile(parameters, self.POSITIONS, context)
        location = None
        if not extent.isEmpty():
            view = view_from_extent(extent, matching_crs(), camera_rotation(self._image))
            location = view and Location(view, "extent")
        elif positions:
            location = Index(Path(positions), [self._image], options.crs).locate(self._image)
        location = location or locate_image(self._image, options.crs)
        if location is None:
            raise GeoreferencingError(
                "The position of the image is unknown. Please enter an extent, or a list of positions "
                "that contains the image."
            )
        return location.assuming(self.parameterAsDouble(parameters, self.WIDTH, context))


class Download(_Algorithm):
    """Downloads what the plugin needs for matching images: ONNX Runtime from pypi.org and the MatchAnything model \
from huggingface.co, about 90 MB together. Does nothing if they are there already.

    The panel of the plugin offers the same download."""

    def name(self) -> str:
        return "download"

    def displayName(self) -> str:
        return "Download the matching model"

    def initAlgorithm(self, _configuration=None) -> None:
        pass

    def processAlgorithm(self, _parameters, _context, feedback) -> dict:
        def work(progress: Callable[..., None]) -> dict:
            runtime.install(progress)
            feedback.pushInfo(f"Ready. The files are in {runtime.home()}.")
            return {}

        return _run(work, feedback)


def _run(work: Callable[[Callable[..., None]], dict], feedback: QgsProcessingFeedback) -> dict:
    """Call `work(progress)`, connected to a Processing feedback."""
    said = ""

    def progress(fraction: float, message: str = "") -> None:
        nonlocal said
        if feedback.isCanceled():
            raise Cancelled
        feedback.setProgress(100 * fraction)
        if message and message != said:
            feedback.setProgressText(message)
            said = message

    try:
        return work(progress)
    except Cancelled:
        return {}
    except Exception as error:
        problem = explain(error)
    # QGIS never releases this exception, nor anything that is known where it is raised. So don't raise it
    # further up, where the original error is known and with it all the images and matches.
    raise QgsProcessingException(problem)
