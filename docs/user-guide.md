# User guide

- [Georeferencing an image](#georeferencing-an-image)
- [Checking the result](#checking-the-result)
- [Many images](#many-images)
- [Asking a vision model](#asking-a-vision-model)
- [Processing toolbox, scripts and command line](#processing-toolbox-scripts-and-command-line)
- [If something doesn't work](#if-something-doesnt-work)
- [What is sent where, and what is kept](#what-is-sent-where-and-what-is-kept)

## Georeferencing an image

![The panel, and an old map of Lucerne above OpenStreetMap](images/position.jpg)

*Old map: © [swisstopo](https://www.swisstopo.admin.ch); background: ©
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright). This applies to the other pictures, too.*

1. **Open the panel** with the button in the toolbar or with *Raster > Magic Georeferencer > Georeference an Image…* The
   first time, it offers to download what it needs.
2. **Choose an image** in any format that QGIS can open. From a PDF file, the plugin takes the first page. You can also
   drop the image on the panel, or right-click a layer that is already in the project and choose *Georeference with
   Magic Georeferencer*. The image itself is never changed.
3. **Move the map beneath the image** until both show the same place. Links in the panel add OpenStreetMap if the map is
   still empty, and search for a place by name. Roughly is enough: the image may be off by a third of its width and
   appear up to twice too large or too small. If it lies on its side, turn it with ↺ and ↻. That isn't necessary, but
   saves time. If the image comes with a position, such as the GPS position of a photo, *Go there* does this step for
   you.
4. **Press *Georeference*.** This takes ten seconds in easy cases and a few minutes in hard ones. QGIS stays usable
   meanwhile.

*Match with* determines what the image is compared to:

| Choice | Good for |
| -- | -- |
| Best online map | Most images. They are compared with OpenStreetMap and Esri World Imagery at the same time. |
| One of the online maps | Saving time if you know which one suits the image. |
| Visible layers of the map | What you see in the map window, for example the web map service of your local authority. |
| A raster layer | An image that you have georeferenced already. Often the best choice for a very old map: a slightly younger one resembles it more than a modern map does. |

The *Options* are for special cases:

- **Transformation.** *Automatic* takes the simplest one that fits well. Any other choice is only for the current image:
  *Thin plate spline* bends it to follow paper that has shrunk or been folded, *Projective* is for photos taken at an
  angle, and *Similarity* never distorts.
- **Coordinate system** of the result. Usually that of the project.
- **Resampling.** *Nearest neighbour* keeps the exact colours of scans with few colours.
- **Compression.** *JPEG* makes files several times smaller, with hardly visible losses. What it can't store, such as
  images with 16 bits per colour, is still compressed without losses.

Results are cloud optimized GeoTIFFs with transparent surroundings, so you can put neighbouring sheets side by side and
zoom quickly even in large scans.

## Checking the result

![The georeferenced map with its matches](images/matches.jpg)

The panel tells you what the result is based on, for example: *100% of the image matches OpenStreetMap. Average
deviation: 23 m (3.2 pixels).*

- **How much of the image matches** is the best sign of a good result. Above 70%, the plugin says *Done*, unless the
  matches are vague. Otherwise, it asks you to check: the result can still be right, but parts without matches may be
  off. Wide margins count as such parts, too, and so does the table in a photo of a paper map.
- **The average deviation** is how far image and map typically are apart now. For old maps, this also shows how accurate
  the old survey was.

Then look for yourself: fade the result in and out with the *Opacity* slider, and see where the matches are with *Show
matches*. If you aren't satisfied:

- **Try another transformation** under *Options*. It is applied at once, without matching again.
- ***Position again*** goes back one step, to try another place, size or reference map.
- ***Save control points…*** writes the matches to a file that QGIS's own Georeferencer (*Layer > Georeferencer…*) loads
  when you open the image there. You can move, delete and add points by hand.

## Many images

![The window for many images](images/batch.png)

*Raster > Magic Georeferencer > Georeference Many Images…* works through a list of images. Add files or whole folders,
and the window shows for each image what is known about its position. You can close the window and go on working while
it runs. A double click on an image shows it on the map.

### Where the images are

The plugin needs to know roughly where each image belongs. It looks in this order:

1. **In a list** that you choose under *Positions*
2. **In the image file:** GeoTIFF tags, control points, or a world file. If there is no `.prj` file with it, coordinates
   that can be longitude and latitude are taken as such, others as belonging to the coordinate system of the project.
3. **In the GPS position** of a photo. For drone photos, newer versions of QGIS also read height and direction. If you
   have photographed *paper maps* with a phone, their position is that of the archive. Remove it first, for example with
   [ExifTool](https://exiftool.org): `exiftool -gps:all= *.jpg`

For all others, choose what to do under *If the position is unknown*: leave them out, search what the map window shows
(good for many images of one town), or [ask a vision model](#asking-a-vision-model).

A list can be a table or anything else that QGIS can open as a vector layer:

- **A table** (CSV, Excel, OpenDocument) with one row per image. One column has the names of the images, with or without
  extension; it can have any title. If images in several folders have the same names, list them with their folders. The
  other columns are recognized by their titles:

  | Column | Titles |  |
  | -- | -- | -- |
  | Longitude | `lon`, `lng`, `long`, `longitude`, `x`, `gps_lon`, `center_lon` | centre of the image |
  | Latitude | `lat`, `latitude`, `y`, `gps_lat`, `center_lat` | centre of the image |
  | Width | `width_m`, `extent_m`, `footprint_m`, `coverage_m`, `width`, `extent` | optional: metres on the ground along the longer side |
  | Rotation | `rotation`, `heading`, `yaw`, `bearing`, `azimuth` | optional: direction of the upper edge, in degrees clockwise from north |
  | Outline | `wkt`, `geometry`, `geom` | instead of all the others: a polygon as text (WKT), as QGIS exports it |

  ```csv
  image,lon,lat,width_m
  sheet 12.jpg,7.4474,46.9480,2500
  sheet 13.jpg,7.4802,46.9480,2500
  ```

  Coordinates too large for longitude and latitude are taken to be in the coordinate system of the project.

- **A vector layer** (GeoPackage, shapefile, GeoJSON, KML, …), such as the index of a map series. Polygons mark the
  extent of an image, points its centre. One of the columns has the names of the images.

- **A GPS track** (GPX) that was recorded while taking photos. They are found by the time they were taken, which may be
  up to ten minutes before or after the track. If a camera doesn't record its time zone, the plugin takes its times as
  UTC. Correct them first if that is wrong: `exiftool "-AllDates+=1:00" *.jpg` makes them one hour later.

If only the centre is known, *Assumed size of images* tells the plugin how much of the ground they show. It copes with a
quarter to four times the true size.

### Results

The results get the names of the images with `_georef` at the end. They are all saved to one folder, or next to the
images if you leave *Save to* empty. That is better if images in several folders have the same names. A file called
`georeferencing.csv` next to the results records for each image whether it worked, how well, and if not, why.

If you start again, images that have a result already are left out unless you tick *Replace existing results*. So you
can cancel a large job at any time and continue later, or correct the list of positions and try again.

A click on the title *Result* brings the images to the top that you should check or that failed. *Position by hand…*
opens them in the panel, and what you do there counts as the result.

### Large jobs

Matching one image takes between 100 and 400 tiles of online maps. The servers of OpenStreetMap are paid for by
donations, and [their rules](https://operations.osmfoundation.org/policies/tiles/) don't allow heavy use. If there are
more than 100 images, the window reminds you of that. Then please match with a layer of your own: a map service that you
may use for this purpose, or a map that is stored on your computer.

## Asking a vision model

If you have no idea where an image was made, a large AI model often does: it reads place names and recognizes coasts and
rivers. *Ask a vision model* in the panel moves the map to the place it suggests. In the window for many images, it is
one of the choices *If the position is unknown*.

You need an account with a provider, and an *API key* from their website. They usually charge a few cents or less per
image.

| Service | Key | Notes |
| -- | -- | -- |
| Anthropic | [platform.claude.com](https://platform.claude.com) |  |
| OpenAI or compatible | [platform.openai.com](https://platform.openai.com) | Many other providers and programs understand the same protocol. Enter their address and model. To keep images on your computer, run a model there, for example with Ollama (`http://localhost:11434/v1`) or LM Studio (`http://localhost:1234/v1`). It must understand images. |

Every time, the plugin tells you how many images are about to be sent and asks for your consent. It keeps keys encrypted
in the authentication database of QGIS. It also finds them in the environment variables `ANTHROPIC_API_KEY` and
`OPENAI_API_KEY`.

## Processing toolbox, scripts and command line

The Processing toolbox has two algorithms under *Magic Georeferencer*: one for georeferencing an image, which can also
run as a batch process or be part of a model, and one that downloads the matching model.

In Python:

```python
import processing

result = processing.run(
    "magic_georeferencer:georeference",
    {
        "IMAGE": "/maps/sheet 12.jpg",
        "EXTENT": "7.42,7.48,46.92,46.97 [EPSG:4326]",
        "OUTPUT": "/maps/sheet 12_georef.tif",
    },
)
print(result["COVERAGE"])  # part of the image that matches; better check what is below 0.7
```

`EXTENT` is where to look: the image should roughly fill it. Instead, `POSITIONS` takes a [list](#where-the-images-are).
Without either, the position must be in the image file.

On a computer without a screen, use `qgis_process`:

```bash
qgis_process plugins enable magic_georeferencer
```

```bash
qgis_process run magic_georeferencer:download
```

```bash
qgis_process run magic_georeferencer:georeference -- IMAGE="sheet 12.jpg" POSITIONS=positions.csv OUTPUT="sheet 12_georef.tif"
```

This command lists all parameters:

```bash
qgis_process help magic_georeferencer:georeference
```

## If something doesn't work

**“The image and the map don't match.”**

- Do they really show the same place? Look for a river, a railway line or a crossing that is in both.
- Bring the image closer to its true place, size and direction.
- Try another reference map: imagery for photos, OpenStreetMap for maps, and for very old maps one from their time.
- Forests, mountains and fields without landmarks give the network little to go by, as do places that have changed
  completely. Then control points set by hand are the better way.
- If a map fills only a small part of the scan, crop the scan first.
- Photos from the air can be taken at up to about 45 degrees from straight down. If it was more, crop the upper half.

**The result is off in some places.** Look at the matches: where there are none, it is only a guess. If there are
matches everywhere, *Thin plate spline* may follow them better.

**“The reference map is empty here.”** The chosen layer doesn't cover this place, or QGIS can't reach the map server. If
*Loading the map* takes minutes, a server doesn't answer, for example because of a firewall. Then choose another map.

**The download fails.** It uses the network settings of QGIS (*Settings > Options > Network*), including the proxy.
Firewalls have to let it reach `pypi.org`, `files.pythonhosted.org`, `huggingface.co` and `*.hf.co`. For a computer
without internet access, do the download on another one with the same system and version of QGIS. Then copy the folder
`magic_georeferencer` from the user profile (*Settings > User Profiles > Open Active Profile Folder*) to the same place
on the other computer.

**It is slow.** Matching takes all the power of the processor, for a few minutes in hard cases. It is quicker if the
image lies the right way round from the start, and with only one reference map. On Windows, *Options* has a switch for
using the graphics card. This is experimental: if the card gives wrong results, the plugin goes back to the processor.

**You have used version 1 of the plugin.** It installed several gigabytes of Python packages that are no longer needed,
and a version of NumPy that can break other plugins. To get rid of them, open the *OSGeo4W Shell* on Windows, or a
terminal elsewhere, and see what is there:

```bash
python -m pip list --user
```

If you don't need them for anything else, remove those of the following packages **that are in this list**. The others
belong to QGIS.

```bash
python -m pip uninstall torch torchvision transformers huggingface-hub opencv-python scipy numpy
```

**Something else.** Please [report it](https://github.com/FungoBungaloid/georefio/issues). Include what is in the tab
*Magic Georeferencer* under *View > Panels > Log Messages* and, if possible, the image.

## What is sent where, and what is kept

- **Images** stay on your computer, unless you ask a vision model. Then a copy with at most 2048 × 2048 pixels goes to
  the provider that you have chosen.
- **Online maps** are loaded by QGIS like any other map, so their servers can see which places you look at.
- **Names of places** that you search for go to nominatim.qgis.org, which is what QGIS uses for this.
- **The download**, once: ONNX Runtime from pypi.org and the matching model from huggingface.co. It is kept in the
  folder `magic_georeferencer` in your QGIS profile. If you uninstall the plugin, you can delete this folder.
