"""Magic Georeferencer: a QGIS plugin that georeferences images by matching them with maps."""

HELP_URL = "https://github.com/FungoBungaloid/georefio/blob/main/docs/user-guide.md"


def classFactory(iface):  # the name QGIS looks for
    from .plugin import Plugin

    return Plugin(iface)
