"""
Compatibility shim for a QGIS Processing core bug.

Symptom
-------
Running an algorithm from the Processing *history* (or anything else that
calls ``processing.execAlgorithmDialog``) occasionally ends with::

    RuntimeError: wrapped C/C++ object of type AlgorithmDialog has been deleted

The traceback points at ``processing/tools/general.py`` (``execAlgorithmDialog``),
not at this plugin. It is a long-standing QGIS core issue (QGIS bug #16858 and
duplicates) and is still present in the 3.44.x series.

Root cause (QGIS core, NOT this plugin)
---------------------------------------
``processing.tools.general.execAlgorithmDialog`` does, in essence::

    dlg.show()
    dlg.exec()
    ... restore previous map tool ...
    results = dlg.results()      # <-- raises if dlg was already deleted
    dlg.close()
    return results

When an algorithm finishes successfully and the "Keep dialog open after
executing algorithm" option is off, ``AlgorithmDialog.finish()`` calls
``self.close()``. The C++ base class ``QgsProcessingAlgorithmDialogBase`` then
schedules ``deleteLater()`` (from ``closeEvent`` / ``algExecuted``). Depending on
event-loop timing, that deferred deletion can be processed before
``execAlgorithmDialog`` reads ``dlg.results()``. The still-live Python wrapper
then points at a destroyed C++ object and the call raises ``RuntimeError``.

Nothing here is caused by the Magic Georeferencer algorithm: by the time the
dialog closes, ``handleAlgorithmResults`` (called inside ``finish()``) has
already loaded the output layers, and the history runner ignores the return
value of ``execAlgorithmDialog``.

Fix
---
A plugin cannot patch QGIS core files, so while Magic Georeferencer is loaded we
wrap ``execAlgorithmDialog`` (in every place it is exposed) with a guard that:

  * calls the original implementation unchanged;
  * if it raises the specific "wrapped C/C++ object ... has been deleted"
    ``RuntimeError``, restores the previous map tool (the cleanup core skipped)
    and returns an empty result dict instead of propagating the crash;
  * re-raises any other exception untouched.

The wrapper is installed when the provider is loaded and removed when the
provider is unloaded. On QGIS versions / runs where the bug does not occur the
wrapper is a transparent pass-through, so behaviour is unchanged.
"""

from qgis.core import Qgis, QgsMessageLog

_LOG_TAG = 'Magic Georeferencer'

# Marker attributes used to recognise (and safely re-base) our own wrappers,
# including wrappers left behind by a previous plugin load / reload.
_GUARD_MARKER = '_magic_georeferencer_guard'
_ORIGINAL_ATTR = '_magic_georeferencer_original'

# (module, attribute) -> the genuine original callable we replaced.
_originals = {}
_installed = False


def _is_deleted_object_error(exc):
    """True for the sip "wrapped C/C++ object ... has been deleted" error."""
    return isinstance(exc, RuntimeError) and 'has been deleted' in str(exc)


def _restore_map_tool(canvas, prev_map_tool):
    """Mirror the map-tool cleanup that execAlgorithmDialog skips on error."""
    if canvas is None or prev_map_tool is None:
        return
    try:
        if canvas.mapTool() != prev_map_tool:
            try:
                canvas.mapTool().reset()
            except Exception:
                pass
            canvas.setMapTool(prev_map_tool)
    except RuntimeError:
        # The canvas / tool itself may already be gone; nothing to restore.
        pass


def _make_guarded(original):
    """Build a pass-through wrapper that tolerates the deleted-dialog bug."""

    def guarded(*args, **kwargs):
        try:
            from qgis.utils import iface
        except Exception:
            iface = None
        canvas = iface.mapCanvas() if iface is not None else None
        prev_map_tool = canvas.mapTool() if canvas is not None else None
        try:
            return original(*args, **kwargs)
        except RuntimeError as exc:
            if not _is_deleted_object_error(exc):
                raise
            # QGIS destroyed the AlgorithmDialog before its results were read.
            # Outputs (if any) were already loaded by the dialog itself, and the
            # history runner ignores this return value, so an empty dict is a
            # safe fallback. Perform the map-tool cleanup core skipped.
            _restore_map_tool(canvas, prev_map_tool)
            QgsMessageLog.logMessage(
                'Suppressed QGIS Processing bug: the AlgorithmDialog was '
                'deleted before execAlgorithmDialog could read its results. '
                'Any output layers were already loaded.',
                _LOG_TAG,
                Qgis.Info,
            )
            return {}

    setattr(guarded, _GUARD_MARKER, True)
    setattr(guarded, _ORIGINAL_ATTR, original)
    guarded.__name__ = getattr(original, '__name__', 'execAlgorithmDialog')
    guarded.__doc__ = getattr(original, '__doc__', None)
    return guarded


def _targets():
    """All modules that expose execAlgorithmDialog (history uses processing.*)."""
    targets = []
    try:
        import processing.tools.general as general
        targets.append((general, 'execAlgorithmDialog'))
    except Exception:
        pass
    try:
        import processing
        targets.append((processing, 'execAlgorithmDialog'))
    except Exception:
        pass
    try:
        import qgis.processing as qgis_processing
        targets.append((qgis_processing, 'execAlgorithmDialog'))
    except Exception:
        pass
    return targets


def install():
    """Wrap execAlgorithmDialog with the deleted-dialog guard (idempotent)."""
    global _installed
    if _installed:
        return
    for module, attr in _targets():
        current = getattr(module, attr, None)
        if current is None:
            continue
        # If a previous plugin load already wrapped this attribute, re-base on
        # the genuine original rather than stacking wrappers on reload.
        original = getattr(current, _ORIGINAL_ATTR, current)
        wrapper = _make_guarded(original)
        _originals[(module, attr)] = original
        setattr(module, attr, wrapper)
    _installed = True


def uninstall():
    """Restore the original execAlgorithmDialog implementations."""
    global _installed
    for (module, attr), original in list(_originals.items()):
        try:
            current = getattr(module, attr, None)
            # Only restore if our wrapper is still the installed one.
            if getattr(current, _GUARD_MARKER, False):
                setattr(module, attr, original)
        except Exception:
            pass
    _originals.clear()
    _installed = False
