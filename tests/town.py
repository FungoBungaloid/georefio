"""A made-up town, drawn as a map or as an old plan. No two pictures of it are more alike than that."""

from pathlib import Path

import numpy as np
from osgeo import gdal, osr
from qgis.PyQt.QtCore import QPointF, QRectF, Qt
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QTransform

from magic_georeferencer.core.basemaps import image_to_array

LEFT, TOP, SIZE = 828_000.0, 5_934_000.0, 3000.0  # where the town is: metres of Web Mercator

PARTS = ("ground", "wood", "house", "water", "edge", "street")
MAP = dict(zip(PARTS, ("#f2efe9", "#add19e", "#d9d0c9", "#aad3df", "#c9c5bf", "#ffffff")))
PLAN = dict(zip(PARTS, ("#e9dfc6", "#b7ac90", "#2b2622", "#cfc8b4", "#2b2622", "#f6efdc")))


def draw(colors: dict[str, str], placement: QTransform, width: int, height: int) -> np.ndarray:
    """The town as uint8 [height, width, 4]; `placement` maps metres from its top left corner to pixels."""
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(colors["ground"]))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setTransform(placement)
    random = np.random.default_rng(0)
    streets, blocks = _streets_and_blocks(QRectF(0, 0, SIZE, SIZE), random)
    for block in blocks:
        kind = random.random()
        if kind < 0.15:
            painter.fillRect(block, QColor(colors["wood"]))
        for x, y, w, h in random.uniform((0.1, 0.1, 15, 15), (0.7, 0.7, 40, 40), (int(6 * kind), 4)):
            house = QRectF(block.left() + x * block.width(), block.top() + y * block.height(), w, h)
            painter.fillRect(house, QColor(colors["house"]))
    river = QPainterPath(QPointF(-100, 0.7 * SIZE))
    river.cubicTo(QPointF(0.4 * SIZE, 0.9 * SIZE), QPointF(0.5 * SIZE, 0.1 * SIZE), QPointF(SIZE + 100, 0.35 * SIZE))
    painter.strokePath(river, QPen(QColor(colors["edge"]), 74))
    painter.strokePath(river, QPen(QColor(colors["water"]), 66))
    for color, margin in ("edge", 5), ("street", 0):
        for i, (start, end) in enumerate(streets):
            width = (20 if i < 8 else 10) + margin
            painter.setPen(QPen(QColor(colors[color]), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            painter.drawLine(start, end)
    painter.end()
    return image_to_array(image)


def _streets_and_blocks(area: QRectF, random: np.random.Generator) -> tuple[list, list[QRectF]]:
    """Cut a rectangle in two with a street, and the parts again until they are small."""
    if max(area.width(), area.height()) < random.uniform(160, 310):
        return [], [area]
    first, second, share = QRectF(area), QRectF(area), random.uniform(0.3, 0.7)
    if area.width() > area.height():
        first.setRight(area.left() + share * area.width())
        second.setLeft(first.right())
        street = first.topRight(), first.bottomRight()
    else:
        first.setBottom(area.top() + share * area.height())
        second.setTop(first.bottom())
        street = first.bottomLeft(), first.bottomRight()
    (streets1, blocks1), (streets2, blocks2) = (_streets_and_blocks(part, random) for part in (first, second))
    return [street, *streets1, *streets2], blocks1 + blocks2


def save(pixels: np.ndarray, file: Path, geotransform: tuple = (), epsg: int = 3857) -> Path:
    """Save uint8 [height, width, bands], georeferenced if there is a geotransform."""
    height, width, bands = pixels.shape
    dataset = gdal.GetDriverByName("MEM").Create("", width, height, bands)
    for band in range(bands):
        dataset.GetRasterBand(band + 1).WriteArray(pixels[..., band])
    if geotransform:
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(epsg)
        dataset.SetProjection(crs.ExportToWkt())
        dataset.SetGeoTransform(geotransform)
    gdal.GetDriverByName({".tif": "GTiff", ".png": "PNG", ".jpg": "JPEG"}[file.suffix]).CreateCopy(str(file), dataset)
    return file


def save_map(file: Path, pixel_size: float = 2.0) -> Path:
    """The town as a georeferenced map."""
    pixels = round(SIZE / pixel_size)
    picture = draw(MAP, QTransform.fromScale(1 / pixel_size, 1 / pixel_size), pixels, pixels)
    return save(picture[..., :3], file, (LEFT, pixel_size, 0, TOP, 0, -pixel_size))


def save_plan(file: Path, rotation: float = 0.0, width: int = 1000, height: int = 700, pixel_size: float = 2.0) -> Path:
    """The middle of the town as a scan of an old plan, turned clockwise, with stains and noise."""
    placement = QTransform().translate(width / 2, height / 2).rotate(rotation)
    placement = placement.scale(1 / pixel_size, 1 / pixel_size).translate(-SIZE / 2, -SIZE / 2)
    picture = draw(PLAN, placement, width, height)[..., :3].astype(float)
    random = np.random.default_rng(1)
    stains = np.kron(random.normal(0, 8, (height // 50 + 1, width // 50 + 1)), np.ones((50, 50)))[:height, :width]
    picture += stains[..., None] + random.normal(0, 6, picture.shape)
    return save(np.clip(picture, 0, 255).astype(np.uint8), file)


def true_position(pixels: np.ndarray, rotation: float, width: int = 1000, height: int = 700, pixel_size: float = 2.0):
    """The map coordinates that belong to pixels of a plan."""
    inverse = QTransform().translate(SIZE / 2, SIZE / 2).scale(pixel_size, pixel_size).rotate(-rotation)
    inverse = inverse.translate(-width / 2, -height / 2)
    points = [inverse.map(QPointF(x, y)) for x, y in pixels]
    return np.array([(LEFT + point.x(), TOP - point.y()) for point in points])
