# Magic Georeferencer

A plugin for [QGIS](https://qgis.org) that georeferences scanned maps, plans and aerial photos by itself. You show it
roughly where an image belongs. A neural network then finds hundreds of points that the image has in common with an
online map, and you get a georeferenced copy, without clicking a single control point.

| Move the map beneath the image … | … and press *Georeference* |
| -- | -- |
| ![An old map of Lucerne, roughly placed above OpenStreetMap](docs/images/position.jpg) | ![The same map in its exact place](docs/images/result.jpg) |

- **It isn't picky.** Maps from the 19th century, other map styles, aerial photos on street maps, images that are turned
  or twice too large: roughly the right place is enough.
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

We cut 24 images out of maps from 1870 to 1990 and aerial photos from 1946 to today, from Switzerland and the USA. Then
we placed them more and more wrongly, and let the plugin match them with today's OpenStreetMap or imagery:

| Placed … | Correct |
| -- | -- |
| exactly | 24 of 24 |
| off by 18% of the width, and 30% too large | 24 of 24 |
| off by 16%, and 40% too small | 24 of 24 |
| off by 37%, and 90% too large | 22 of 24 |
| turned by 25°, and off by 13% | 22 of 24 |
| turned by 90°, and off by 13% | 24 of 24 |
| upside down, and off by 11% | 24 of 24 |

Modern maps and photos end up within a few pixels of their true place. For older ones, the accuracy of the old survey is
the limit.

It doesn't work if there is nothing to recognize: in places that have changed completely, in forests and mountains
without roads, for maps of whole countries, and for sketches that aren't to scale.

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
