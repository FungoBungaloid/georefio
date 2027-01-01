# Magic Georeferencer

A plugin for [QGIS](https://qgis.org) that georeferences scanned maps, plans and aerial photos by itself. You show it
roughly where an image belongs. A neural network then finds hundreds of points that the image has in common with an
online map, and you get a georeferenced copy, without clicking a single control point.

| Move the map beneath the image … | … and press *Georeference* |
| -- | -- |
| ![An old map of Lucerne, roughly placed above OpenStreetMap](docs/images/position.jpg) | ![The same map in its exact place](docs/images/result.jpg) |

- **It isn't picky.** Maps from the 19th century, other map styles, aerial photos on street maps, photos taken at an
  angle, images that are turned or twice too large: roughly the right place is enough.
- **It is honest.** You see how much of the image matches and where, and you are told when to take a closer look.
  Control points can be corrected in QGIS's own Georeferencer.
- **It works for whole collections.** Positions can come from tables, map indexes, GPS tracks or the images themselves.
  If you have no idea where an image was made, a vision model may know.
- **It runs on your computer**, which needs no special graphics card. Images are only sent somewhere if you ask a vision
  model about them.
- **It fits into QGIS**, with a panel, a layer menu, and algorithms for the Processing toolbox, models, scripts and the
  command line.

## Installation

You need QGIS 3.22 or later (QGIS 4 works, too) on Windows, macOS or Linux.

1. Download `magic_georeferencer.zip` from the
   [latest release](https://github.com/FungoBungaloid/georefio/releases/latest).
2. In QGIS, choose *Plugins > Manage and Install Plugins… > Install from ZIP*, and then this file.
3. Click the new button in the toolbar. The panel offers to download the matching model (about 90 MB, once).

The [user guide](docs/user-guide.md) explains everything else.

## How well does it work?

We took 67 images from Switzerland and the USA: 43 pieces of maps from 1870 to 1990 and of aerial photos from 1946 to
today, and 24 complete map sheets from 1889 to 1957, with margins and legends. Then we placed them more and more
wrongly, and let the plugin match them with today's OpenStreetMap or imagery. This is how many ended up in the right
place, with an error below 3% of the width:

| Placed … | Pieces | Complete sheets |
| -- | -- | -- |
| exactly | 42 of 43 | 24 of 24 |
| off by 18% of the width, and 30% too large | 41 of 43 | 23 of 24 |
| off by 16%, and 40% too small | 42 of 43 | 23 of 24 |
| off by 37%, and 90% too large | 42 of 43 | 21 of 24 |
| turned by 25°, and off by 13% | 42 of 43 | 19 of 24 |
| turned by 90°, and off by 13% | 43 of 43 | 21 of 24 |
| upside down, and off by 11% | 41 of 43 | 21 of 24 |
| off by 13%, and photographed at an angle | 38 of 43 | not tested |

The typical error was 0.2% of the width, and 1% for Swiss maps from before 1930, which aren't more accurate themselves.

In the other cases, the plugin found nothing or asked to check the result. It also did so with all 67 images when we
placed them in another town. Most failures were due to two old maps that mainly show mountains, and to three sheets with
a regular grid of roads, which looks the same everywhere. We improved the plugin with 36 of the images, and it gets 98%
of those right. With the others, it's 90%.

It doesn't work if there is nothing to recognize: in places that have changed completely, in forests and mountains
without roads, for maps of whole countries, for sketches that aren't to scale, and for photos that show the horizon.

## Contributing

Bug reports are welcome, best with the image that caused trouble. [CONTRIBUTING.md](CONTRIBUTING.md) explains how the
code is organized and tested. What has changed is in [CHANGELOG.md](CHANGELOG.md).

## Credits

- The matching network is [MatchAnything](https://zju3dv.github.io/MatchAnything/) by Xingyi He et al.
  ([paper](https://arxiv.org/abs/2501.07556)), in the version based on EfficientLoFTR. Its weights come from
  [Hugging Face](https://huggingface.co/zju-community/matchanything_eloftr) and are under the Apache License 2.0.
- [ONNX Runtime](https://onnxruntime.ai) runs it.
- Maps and imagery: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright); Esri, Maxar, Earthstar
  Geographics, and the GIS User Community. The old maps in the pictures: © [swisstopo](https://www.swisstopo.admin.ch).
- Developed with the help of [Claude Code](https://claude.com/claude-code).

The plugin is under the [Apache License 2.0](LICENSE).
