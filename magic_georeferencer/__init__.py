"""Magic Georeferencer: a QGIS plugin that georeferences images by matching them with maps."""


def classFactory(iface):  # the name QGIS looks for
    from .plugin import Plugin

    return Plugin(iface)
