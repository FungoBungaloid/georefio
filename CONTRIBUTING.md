# Contributing

Reports about images that don't work are the most useful contribution. Please attach the image, say where on Earth it
belongs, and add what is in the tab *Magic Georeferencer* under *View > Panels > Log Messages*.

## Getting started

The plugin needs nothing but QGIS. To run it from a clone of this repository, link the folder `magic_georeferencer` into
the folder `python/plugins` of your QGIS profile (*Settings > User Profiles > Open Active Profile Folder*). Restart QGIS
and enable the plugin. With the plugin [Plugin Reloader](https://plugins.qgis.org/plugins/plugin_reloader/), you can
load your changes without restarting.

The tests need the Python of a QGIS with pytest. The same way of getting that works on every system, and doesn't touch a
QGIS that is installed already:
[Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html).

```bash
micromamba create -n qgis -c conda-forge qgis pytest
```

```bash
micromamba run -n qgis python -m pytest
```

This takes about a minute and a half, and opens no windows. With `--model`, the tests also match pictures of an invented
town with the real network. They download it first, and take some minutes.

[Ruff](https://docs.astral.sh/ruff/) checks and formats the code:

```bash
ruff check
ruff format
```

GitHub does all of this for every push, with several versions of QGIS on Linux, Windows and macOS. If everything is
fine, it attaches the plugin as a ZIP file, so changes can be tried out without cloning anything.

## How it works

The panel, the window for many images and the Processing algorithm all take the same steps:

1. **Where to look.** The user moves the map, or `core/locations.py` finds something: a `Location`.
2. **Matching.** `match_image()` in `core/georeferencer.py` hands the image and the reference maps to an `Aligner`. It
   shifts the image over the maps in many sizes and rotations until it fits somewhere, and then single parts of it. The
   result is a `Match`: hundreds of pairs of points, each in the image and on the map.
3. **Writing.** `Match.write()` fits a transformation to these points, estimates how far to trust it, and has GDAL warp
   the image. This is quick, and can be repeated with other options.

| Module | Task |
| -- | -- |
| `plugin.py`, `processing_provider.py` | The connection to QGIS: menus, toolbar, log, Processing toolbox |
| `core/georeferencer.py` | One image from start to finish. The best place to start reading |
| `core/aligner.py`, `core/correlation.py` | The search for the place of an image, and the shifting it is based on |
| `core/robust.py`, `core/transforms.py`, `core/imaging.py` | Telling good matches from bad ones, transformations, resampling |
| `core/basemaps.py`, `config/tile_sources.json` | Drawing reference maps. The first map and the first imagery in the file are the "best online map" |
| `core/raster.py` | Reading and writing images |
| `core/locations.py`, `core/vision.py` | Rough positions from tables, GPS tracks, image files and vision models |
| `core/batch.py` | Many images, and the report about them |
| `core/runtime.py`, `core/network.py` | Downloading, loading and running the network |
| `core/web.py` | Requests to servers |
| `ui/` | The panel, the window for many images, and what they have in common |

The aligner and what it is based on know nothing of QGIS, only of NumPy arrays.

## Why it is like this

**Only the first stage of the network.** MatchAnything is made for pairing single points of two pictures. But these are
often ambiguous: in a regular grid of roads, all crossings look the same, and on old maps, hardly any point is certain.
So the plugin only lets the network describe what each spot looks like, and shifts the whole image over the map until
hundreds of spots fit at once. This finds most of the images that the complete network missed, and is simpler.

**An own version of it.** The usual way to run the network, Hugging Face Transformers, takes gigabytes of PyTorch. It
also returns wrong matches (checked up to version 5.27): it pairs the points of one image with the wrong ones of the
other, unless both show almost exactly the same area. The small file `core/network.onnx` describes the network as its
authors published it. It contains no weights, but refers to places in the authors' file, which the plugin downloads.
`tools/build_graph.py` creates it.

**ONNX Runtime instead of NumPy.** What is left of the network could be written in 100 lines of NumPy. But it would take
twice as long, and 15 times as long with the NumPy of Ubuntu's own packages, which has no fast library for matrices.

**No Python packages.** Installing packages into the Python of QGIS can break QGIS and other plugins. So the plugin gets
along with what comes with QGIS (NumPy, GDAL), and with ONNX Runtime, which it unpacks into a folder of its own. Please
don't add dependencies.

**An old ONNX Runtime on Windows.** From version 1.21 on, it needs a newer C++ runtime than many versions of QGIS bring
along, and QGIS crashes as soon as it is imported.

**Everything is matched in Web Mercator**, whatever the project uses. Online maps come in it, and it hardly distorts
shapes. The final transformation is fitted in the coordinate system of the result.

**Reference maps are drawn four times too large**, and scaled down. QGIS displaces raster layers by up to one pixel, and
the plugin is more precise than that. The resolution (DPI) is only three times as high, because QGIS picks the tiles of
online maps by it. Otherwise it often takes coarse ones and enlarges them, and many images aren't found on such maps.

**GDAL gets a grid of control points** instead of the matches, because it can't be handed a transformation. It
reproduces ours from them.

**Threads.** Work runs in the background, but projects, layers and widgets belong to the main thread. Jobs therefore get
everything they need when they are created, including copies of the layers.

**Errors in Processing algorithms** are raised where nothing else is known. QGIS never releases them, nor anything that
can be reached from them, such as open files and large images.

**Python 3.9 and both versions of Qt.** QGIS 3.22 comes with Python 3.9, so there is no `match` and no `X | None`.
Import Qt from `qgis.PyQt`, and write enums in full, such as `Qt.Orientation.Horizontal`.

## Measuring quality

How well images are found can't be seen from the tests, nor from a few examples. `tools/benchmark.py` takes old maps and
aerial photos from the web, expects them in more or less wrong places, and compares the results with the truth. Please
use it before and after every change to the matching. All of it takes many hours, but words select a part:

```bash
micromamba run -n qgis python tools/benchmark.py tuning rough
```

Some images are cut out of larger maps, and matched with stored pictures of today's online maps. The others are complete
sheets, with margins and legends. For these, the online maps are drawn as in the plugin. So only the word `sheet` shows
whether it is better to draw them in another way.

Improve the matching with the images called `tuning`. In the end, those called `control` show whether it has also become
better for images that you haven't looked at. The README shows the results of version 2.0.0.

## Releasing a version

1. Set `version` in `magic_georeferencer/metadata.txt`, and replace "not released yet" in `CHANGELOG.md` by the date.
2. Push a tag with the same number, such as `v2.0.0`. When the tests have passed, GitHub creates a release with the ZIP
   file and this section of the changelog.
3. For the plugin manager of QGIS, upload the ZIP file to [plugins.qgis.org](https://plugins.qgis.org). This needs an
   OSGeo account, and an e-mail address in `metadata.txt` at which you can be reached. New plugins are reviewed first.
   If someone asks about the binary file `network.onnx`: it only describes the network and contains no code.
   `tools/build_graph.py` shows how it was made.
