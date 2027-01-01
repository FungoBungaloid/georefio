# Changelog

## 2.0.0 (not released yet)

The plugin has been rewritten. It finds images far more reliably, is easier to install and to use, and runs in QGIS 4 as
well.

**Please check results of version 1.** The library it used for matching mixes up which points belong together, unless
the image is almost in the right place already. Of 43 test images that we placed roughly right, version 1 georeferenced
8 correctly and 15 wrongly. Version 2 does 41 correctly, finds nothing for one, and asks to check the other.

### Matching

- Images can be off by a third of their width, up to twice too large or too small, and turned in any direction.
- Photos that were taken at an angle are straightened, be it of paper maps or from the air.
- The plugin tries OpenStreetMap as well as aerial imagery, and takes what matches better.
- Any layer can be the reference: the web map service of an authority, or a map that is georeferenced already.
- You are told how much of the image matches, how far image and map are apart on average, and when to take a closer
  look. The settings for match quality are gone, because they are no longer needed.
- Large scans are matched in detail, not just as a small copy.

### Installation

- One download of about 90 MB replaces several gigabytes of Python packages, and QGIS doesn't have to be restarted.
- Nothing is installed into the Python of QGIS any more, so neither GDAL nor other plugins can break
  ([#55](https://github.com/FungoBungaloid/georefio/issues/55)).
- The download works again ([#53](https://github.com/FungoBungaloid/georefio/issues/53)), can be cancelled
  ([#52](https://github.com/FungoBungaloid/georefio/issues/52)), and can wait until later
  ([#54](https://github.com/FungoBungaloid/georefio/issues/54)).
- The [user guide](https://github.com/FungoBungaloid/georefio/blob/main/docs/user-guide.md#if-something-doesnt-work)
  explains how to get rid of the packages of version 1.

### Use

- A panel takes the place of several windows. QGIS stays usable while images are matched in the background.
- Many images in one go ([#36](https://github.com/FungoBungaloid/georefio/issues/36)): their positions come from tables,
  vector layers, GPS tracks, or the images themselves. Large jobs can be interrupted and continued later.
- Images can be in any format that QGIS opens, including PDF.
- Control points are saved together with their coordinate system
  ([#51](https://github.com/FungoBungaloid/georefio/issues/51)), and QGIS's own Georeferencer finds them by itself.
- Results are cloud optimized GeoTIFFs with transparent surroundings.
- Vision models can also run on your own computer. Keys for online services are stored encrypted. The unencrypted ones
  of version 1 are deleted once you have used the new version with the same service.
- New algorithms in the Processing toolbox, for models, scripts and the command line.

Thanks to everyone who has reported problems, and to chaoranxie
([#56](https://github.com/FungoBungaloid/georefio/pull/56)), MrChebur
([#57](https://github.com/FungoBungaloid/georefio/pull/57)) and jeaneric
([#58](https://github.com/FungoBungaloid/georefio/pull/58)). Their pull requests would have repaired the download in
version 1, and brought it to the Processing toolbox and to QGIS 4.

## 1.0.0

First version.
