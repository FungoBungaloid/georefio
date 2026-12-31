"""Reading images of all kinds, and writing georeferenced copies."""

import sys

import numpy as np
import pytest
import town
from osgeo import gdal, osr

from magic_georeferencer.core.raster import COMPRESSION, RESAMPLING, image_size, read_image, write_georeferenced
from magic_georeferencer.core.transforms import TRANSFORMS

CRS = osr.SpatialReference()
CRS.ImportFromEPSG(3857)
WKT = CRS.ExportToWkt()


def raster(file, bands, data_type=gdal.GDT_Byte, nodata=None):
    """Save an array [bands, height, width] as GeoTIFF."""
    count, height, width = bands.shape
    dataset = gdal.GetDriverByName("GTiff").Create(str(file), width, height, count, data_type)
    for i in range(count):
        dataset.GetRasterBand(i + 1).WriteArray(bands[i])
        if nodata is not None:
            dataset.GetRasterBand(i + 1).SetNoDataValue(nodata)
    return file


def test_photo(tmp_path):
    file = town.save(np.full((30, 40, 3), (200, 100, 50), np.uint8), tmp_path / "photo.png")
    assert image_size(file) == (40, 30)
    pixels = read_image(file, 1000)
    assert pixels.shape == (30, 40, 4)
    assert (pixels == (200, 100, 50, 255)).all()


def test_large_images_are_scaled_down(tmp_path):
    file = raster(tmp_path / "large.tif", np.tile(np.uint8([[0, 200], [200, 0]]), (1, 300, 400)))
    pixels = read_image(file, 100)
    assert pixels.shape == (75, 100, 4)
    assert abs(pixels[..., :3].mean() - 100) < 2  # averaged, not picked


def test_palette(tmp_path):
    table = gdal.ColorTable()
    for i, color in enumerate([(255, 0, 0, 255), (0, 0, 255, 255), (0, 0, 0, 0)]):
        table.SetColorEntry(i, color)
    dataset = gdal.GetDriverByName("MEM").Create("", 6, 4, 1)
    dataset.GetRasterBand(1).SetColorTable(table)
    dataset.GetRasterBand(1).WriteArray(np.uint8([[0, 0, 1, 1, 2, 2]] * 4))
    gdal.GetDriverByName("PNG").CreateCopy(str(tmp_path / "palette.png"), dataset)
    pixels = read_image(tmp_path / "palette.png", 1000)
    assert pixels[0, ::2, :3].tolist()[:2] == [[255, 0, 0], [0, 0, 255]]
    assert pixels[0, :, 3].tolist() == [255, 255, 255, 255, 0, 0]


def test_16_bits_are_stretched_and_missing_data_is_transparent(tmp_path):
    values = np.linspace(1000, 3000, 2400).reshape(1, 40, 60).astype(np.uint16)
    values[0, :, :10] = 0
    pixels = read_image(raster(tmp_path / "deep.tif", values, gdal.GDT_UInt16, nodata=0), 1000)
    assert (pixels[:, :10, 3] == 0).all()
    assert (pixels[:, 10:, 3] == 255).all()
    assert pixels[0, 10, 0] < 5
    assert pixels[-1, -1, 0] > 250


def test_existing_georeferencing_is_ignored(tmp_path):
    turned = (828000, 0, 2, 5934000, 2, 0)
    file = town.save(np.arange(1200, dtype=np.uint8).reshape(20, 20, 3), tmp_path / "turned.tif", turned)
    assert (read_image(file, 1000)[..., :3] == np.arange(1200, dtype=np.uint8).reshape(20, 20, 3)).all()


@pytest.fixture(params=[True, False], ids=["exceptions", "no exceptions"])
def both_kinds_of_errors(request):
    """The switch that decides how GDAL reports errors."""
    before = gdal.GetUseExceptions()
    (gdal.UseExceptions if request.param else gdal.DontUseExceptions)()
    yield
    (gdal.UseExceptions if before else gdal.DontUseExceptions)()


def test_unreadable_files(both_kinds_of_errors, tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    complete = town.save(noise, tmp_path / "complete.tif").read_bytes()
    (tmp_path / "half.tif").write_bytes(complete[: len(complete) // 2])
    (tmp_path / "text.jpg").write_bytes(b"not an image")
    for name, problem in ("half.tif", "Can't read"), ("text.jpg", "Can't open"), ("missing.jpg", "Can't open"):
        with pytest.raises(RuntimeError, match=f"{problem} {name}[:.] .+"):
            read_image(tmp_path / name, 1000)


def test_file_with_several_images(tmp_path):
    image = gdal.Open(str(raster(tmp_path / "image.tif", np.zeros((3, 30, 40)))))
    file = tmp_path / "maps.gpkg"
    for options in ["RASTER_TABLE=a"], ["RASTER_TABLE=b", "APPEND_SUBDATASET=YES"]:
        gdal.Translate(
            str(file), image, format="GPKG", outputSRS=WKT, outputBounds=(0, 300, 400, 0), creationOptions=options
        )
    with pytest.raises(RuntimeError, match=r"Can't open maps\.gpkg: It contains several images"):
        read_image(file, 1000)


# --- writing ---

SIZE = np.array([400, 300])
MARKS = np.array([[8, 8], [392, 10], [390, 292], [10, 290], [200, 150]])  # centres of coloured squares


@pytest.fixture
def marked_image(tmp_path):
    pixels = np.full((*SIZE[::-1], 3), 255, np.uint8)
    for x, y in MARKS:
        pixels[y - 6 : y + 6, x - 6 : x + 6] = (0, 0, 255)
    return town.save(pixels, tmp_path / "marked.png")


def place(pixels):
    """Turned by 20 degrees, tilted and slightly bent, 3 m per pixel."""
    x, y = (pixels - SIZE / 2).T
    x, y = 3 * x / (1 + y / 600), 3 * y / (1 + y / 600) + (x / 40) ** 2
    cos, sin = np.cos(np.radians(20)), np.sin(np.radians(20))
    return np.column_stack([828000 + cos * x - sin * y, 5934000 - sin * x - cos * y])


@pytest.mark.parametrize("kind", TRANSFORMS)
def test_everything_ends_up_where_it_belongs(kind, marked_image, tmp_path):
    grid = np.stack(np.meshgrid(*(np.linspace(0, n, 12) for n in SIZE)), axis=2).reshape(-1, 2)
    transform = TRANSFORMS[kind](grid, place(grid))
    target = tmp_path / "result.tif"
    write_georeferenced(marked_image, target, transform, WKT)
    result = gdal.Open(str(target))
    bands = result.ReadAsArray()
    assert bands.shape[0] == 4
    left, pixel, _, top, _, _ = result.GetGeoTransform()
    marked = np.where(bands[3] == 255, 255.0 - bands[0], 0)
    rows, columns = np.nonzero(marked)
    found = np.column_stack([left + (columns + 0.5) * pixel, top - (rows + 0.5) * pixel])
    for x, y in transform(MARKS):
        near = np.abs(found - (x, y)).max(axis=1) < 40
        centre = np.average(found[near], axis=0, weights=marked[marked > 0][near])
        assert np.abs(centre - (x, y)).max() < 0.75  # a quarter of a pixel. GDAL takes the liberty of an eighth.
    corners = bands[3][[0, 0, -1, -1], [0, -1, 0, -1]]
    assert (corners == 0).all()  # transparent, because the image is turned


CORNERS = np.array([[0, 0], [400, 0], [0, 300], [400, 300]])
AFFINE = TRANSFORMS["affine"](CORNERS, place(CORNERS))


@pytest.mark.parametrize("kind, tilt", [("affine", 0), ("projective", 0.5)])
def test_results_are_as_fine_as_the_middle_of_the_image(kind, tilt, marked_image, tmp_path):
    """Even if its pixels aren't square on the map, as in degrees or in photos taken at an angle."""
    x, y = (CORNERS - SIZE / 2).T
    transform = TRANSFORMS[kind](CORNERS, np.column_stack([2 * x, -3 * y]) / (1 + tilt * y / 150)[:, None])
    write_georeferenced(marked_image, tmp_path / "result.tif", transform, WKT)
    assert gdal.Open(str(tmp_path / "result.tif")).GetGeoTransform()[1] == pytest.approx(2, rel=0.01)


def test_nonsense_does_not_fill_the_disk(marked_image, tmp_path):
    """A polynomial that puts the edges of the image very far away."""
    grid = np.stack(np.meshgrid(*(np.linspace(0, n, 12) for n in SIZE)), axis=2).reshape(-1, 2)
    transform = TRANSFORMS["polynomial3"](grid, (grid - SIZE / 2) ** 3)
    write_georeferenced(marked_image, tmp_path / "result.tif", transform, WKT)
    result = gdal.Open(str(tmp_path / "result.tif"))
    assert result.RasterXSize * result.RasterYSize < 11 * SIZE.prod()


@pytest.mark.parametrize("compression", COMPRESSION)
@pytest.mark.parametrize("resampling", RESAMPLING)
def test_format(compression, resampling, marked_image, tmp_path):
    target = tmp_path / "result.tif"
    target.write_text("an older result")
    write_georeferenced(marked_image, target, AFFINE, WKT, resampling, compression)
    result = gdal.Open(str(target))
    assert result.GetMetadataItem("LAYOUT", "IMAGE_STRUCTURE") == "COG"
    assert result.GetSpatialRef().GetAuthorityCode(None) == "3857"
    assert not list(tmp_path.glob("*.part*"))


@pytest.mark.parametrize("bits", [1, 4])
def test_few_shades_of_gray(bits, tmp_path):
    """Scans of line drawings often have just one bit per pixel."""
    scan, target = tmp_path / "scan.png", tmp_path / "result.tif"
    drawing = gdal.GetDriverByName("MEM").Create("", 400, 300, 1)
    drawing.GetRasterBand(1).WriteArray(np.uint8([[0] * 200 + [2**bits - 1] * 200] * 300))
    gdal.GetDriverByName("PNG").CreateCopy(str(scan), drawing, options=[f"NBITS={bits}"])
    assert np.unique(read_image(scan, 1000)[..., 0]).tolist() == [0, 255]
    write_georeferenced(scan, target, AFFINE, WKT, resampling="nearest")
    assert np.unique(gdal.Open(str(target)).ReadAsArray()).tolist() == [0, 255]


@pytest.mark.parametrize("bands, data_type", [(1, gdal.GDT_UInt16), (5, gdal.GDT_Byte)])
def test_nothing_gets_lost_if_jpeg_cannot_store_it(bands, data_type, tmp_path):
    source = raster(tmp_path / "image.tif", np.full((bands, 300, 400), 200), data_type)
    write_georeferenced(source, tmp_path / "result.tif", AFFINE, WKT, compression="jpeg")
    result = gdal.Open(str(tmp_path / "result.tif")).ReadAsArray()
    assert (result[:bands].max(axis=(1, 2)) == 200).all()


def test_failing_to_write(both_kinds_of_errors, tmp_path):
    damaged = raster(tmp_path / "damaged.tif", np.full((1, 300, 400), 200))
    damaged.write_bytes(damaged.read_bytes()[:60_000])
    for target in tmp_path / "result.tif", tmp_path / "missing" / "result.tif":
        with pytest.raises(RuntimeError, match=r"Can't write .*result\.tif[:.] .+"):
            write_georeferenced(damaged, target, AFFINE, WKT)
    assert [file.name for file in tmp_path.iterdir()] == ["damaged.tif"]


def test_newer_numpy_than_gdal_was_built_for(marked_image, tmp_path, monkeypatch):
    """GDAL can't handle arrays then. Version 1 of the plugin installed such a NumPy."""
    monkeypatch.setitem(sys.modules, "osgeo.gdal_array", None)
    monkeypatch.delattr("osgeo.gdal_array")
    with pytest.raises(ImportError):
        gdal.Open(str(marked_image)).ReadAsArray()
    assert read_image(marked_image, 1000).shape == (300, 400, 4)
    write_georeferenced(marked_image, tmp_path / "result.tif", AFFINE, WKT)


def test_the_image_itself_is_never_replaced(marked_image, tmp_path):
    before = marked_image.read_bytes()
    (tmp_path / "folder").mkdir()
    for target in marked_image, tmp_path / "folder" / ".." / marked_image.name:
        with pytest.raises(RuntimeError, match="the image itself is never changed"):
            write_georeferenced(marked_image, target, AFFINE, WKT)
    assert marked_image.read_bytes() == before


def test_cancelling_leaves_nothing_behind(marked_image, tmp_path):
    class Stop(BaseException):
        pass

    def progress(fraction):
        raise Stop

    with pytest.raises(Stop):
        write_georeferenced(marked_image, tmp_path / "x.tif", AFFINE, WKT, progress=progress)
    assert [file.name for file in tmp_path.iterdir()] == ["marked.png"]
