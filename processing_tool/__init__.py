"""
Processing Toolbox integration for Magic Georeferencer.

Adds a "Magic Georeferencer" provider group with a batch georeferencing
algorithm that matches target images against a local georeferenced raster
(GeoTIFF or image + world file) instead of online basemap tiles.

All heavy dependencies (torch, transformers, cv2, plugin core modules) are
imported lazily inside the algorithm so that plugin startup stays fast and
never fails when optional dependencies are missing.
"""
