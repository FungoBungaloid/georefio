"""The layers that the plugin adds to the project."""

from collections.abc import Collection
from pathlib import Path

from qgis.core import (
    QgsFeature,
    QgsGeometry,
    QgsMapLayer,
    QgsMarkerSymbol,
    QgsPointXY,
    QgsProject,
    QgsProviderRegistry,
    QgsRasterLayer,
    QgsSingleSymbolRenderer,
    QgsVectorLayer,
)

from ..core.georeferencer import Solution

RESULT_OF = "magic_georeferencer/image"  # custom property with the path of the original image


def find_layers(files: Collection[Path]) -> list[tuple[Path, QgsMapLayer]]:
    """Raster files that are in the project, with their layers."""
    decode = QgsProviderRegistry.instance().decodeUri
    layers = [
        (Path(decode("gdal", layer.source()).get("path") or ""), layer)
        for layer in QgsProject.instance().mapLayers().values()
        if layer.providerType() == "gdal"
    ]
    return [(path, layer) for path, layer in layers if path in files]


def remove_layers(files: Collection[Path]) -> set[Path]:
    """Remove raster files from the project, because Windows doesn't replace files that are open.

    Returns those that were there.
    """
    layers = find_layers(files)
    QgsProject.instance().removeMapLayers([layer.id() for _, layer in layers])
    return {path for path, _ in layers}


def add_result(file: Path, image: Path) -> QgsMapLayer:
    """Show the georeferenced copy of an image above everything else."""
    return _add(QgsRasterLayer(str(file), file.stem), image)


def add_matches(solution: Solution) -> QgsMapLayer:
    """Show where on the map the image matches."""
    image = solution.match.image
    layer = QgsVectorLayer("Point", f"Matches of {image.name}", "memory")
    layer.setCustomProperty("skipMemoryLayersCheck", 1)  # or QGIS warns of losing it when it is closed
    layer.setCrs(solution.crs)
    features = []
    for x, y in solution.control_points()[1].tolist():
        feature = QgsFeature()
        feature.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(x, y)))
        features.append(feature)
    layer.dataProvider().addFeatures(features)
    layer.updateExtents()
    layer.setRenderer(
        QgsSingleSymbolRenderer(
            QgsMarkerSymbol.createSimple({"name": "circle", "color": "#e6399b", "outline_color": "white", "size": "2"})
        )
    )
    return _add(layer, image)


def hide_layer(layer_id: str) -> None:
    entry = QgsProject.instance().layerTreeRoot().findLayer(layer_id)
    if entry:
        entry.setItemVisibilityChecked(False)


def _add(layer: QgsMapLayer, image: Path) -> QgsMapLayer:
    layer.setCustomProperty(RESULT_OF, str(image))
    QgsProject.instance().addMapLayer(layer, False)
    QgsProject.instance().layerTreeRoot().insertLayer(0, layer).setExpanded(False)
    return layer
