"""
Logging bridge for the Processing tools.

Routes everything the batch pipeline writes to stdout/stderr (verbose
debug prints from the vendored MatchAnything inference code, torch /
transformers warnings, tqdm progress bars, tracebacks) to the QGIS
"Log Messages" panel under a dedicated "Magic Georeferencer" tab,
instead of the Python console.

Design notes:
  * capture_prints() installs tee objects on sys.stdout / sys.stderr.
    Only threads registered by capture_prints() are intercepted; any
    other thread (QGIS internals, other plugins, the Python console)
    keeps writing to the original streams untouched.
  * The context manager is re-entrant, may be used from several threads
    at once, and always restores the original streams when the last
    capturing thread leaves.
  * QgsMessageLog.logMessage() is thread-safe, so it is called directly
    from the Processing worker thread.
  * Logging failures never propagate into the pipeline.
"""

import sys
import threading
from contextlib import contextmanager

from qgis.core import Qgis, QgsMessageLog

PLUGIN_LOG_TAG = 'Magic Georeferencer'

_ERROR_MARKERS = ('error', 'traceback', 'exception', 'failed', '\u2717')
_WARNING_MARKERS = ('warning', 'deprecated', '\u26a0')

_lock = threading.Lock()
_active_threads = {}            # thread id -> nesting depth
_original_stdout = None
_original_stderr = None
_stdout_tee = None
_stderr_tee = None


def log_message(message, level=Qgis.Info):
    """Write one message to the plugin tab of the QGIS Log Messages panel."""
    try:
        QgsMessageLog.logMessage(str(message), PLUGIN_LOG_TAG, level)
    except Exception:
        pass


def _classify(line, default_level):
    """Guess a message level from the line content (best effort)."""
    lowered = line.lower()
    for marker in _ERROR_MARKERS:
        if marker in lowered:
            return Qgis.Critical
    for marker in _WARNING_MARKERS:
        if marker in lowered:
            return Qgis.Warning
    return default_level


class _LogTee:
    """File-like stream: capturing threads -> log tab, others -> original."""

    def __init__(self, original, default_level):
        self._original = original
        self._default_level = default_level
        self._buffer = ''

    # -- minimal text-stream protocol ------------------------------------

    def write(self, text):
        if threading.get_ident() not in _active_threads:
            if self._original is not None:
                return self._original.write(text)
            return len(text)
        if not text:
            return 0
        # Normalize line endings; a lone \r (tqdm bars) also ends a line.
        self._buffer += text.replace('\r\n', '\n').replace('\r', '\n')
        while '\n' in self._buffer:
            line, self._buffer = self._buffer.split('\n', 1)
            self._emit(line)
        return len(text)

    def flush(self):
        if threading.get_ident() in _active_threads:
            self.drain()
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def writable(self):
        return True

    def fileno(self):
        if self._original is not None and hasattr(self._original, 'fileno'):
            return self._original.fileno()
        raise OSError('log tee has no file descriptor')

    @property
    def encoding(self):
        return getattr(self._original, 'encoding', None) or 'utf-8'

    def __getattr__(self, name):
        # Delegate anything else (buffer, errors, newlines, ...) so exotic
        # stream consumers keep working.
        original = self.__dict__.get('_original')
        if original is not None:
            return getattr(original, name)
        raise AttributeError(name)

    # -- internals --------------------------------------------------------

    def drain(self):
        """Emit a pending partial line (no trailing newline)."""
        if self._buffer:
            line, self._buffer = self._buffer, ''
            self._emit(line)

    def _emit(self, line):
        line = line.rstrip()
        if not line.strip():
            return
        log_message(line, _classify(line, self._default_level))


@contextmanager
def capture_prints():
    """Redirect stdout/stderr of the current thread to the plugin log tab.

    Usage::

        with capture_prints():
            run_batch(...)   # every print() inside lands in the log tab
    """
    global _original_stdout, _original_stderr, _stdout_tee, _stderr_tee
    tid = threading.get_ident()
    with _lock:
        if _stdout_tee is None:
            _original_stdout = sys.stdout
            _original_stderr = sys.stderr
            _stdout_tee = _LogTee(_original_stdout, Qgis.Info)
            _stderr_tee = _LogTee(_original_stderr, Qgis.Warning)
            sys.stdout = _stdout_tee
            sys.stderr = _stderr_tee
        _active_threads[tid] = _active_threads.get(tid, 0) + 1
    try:
        yield
    finally:
        with _lock:
            depth = _active_threads.get(tid, 1) - 1
            if depth > 0:
                _active_threads[tid] = depth
            else:
                _active_threads.pop(tid, None)
                if not _active_threads and _stdout_tee is not None:
                    _stdout_tee.drain()
                    _stderr_tee.drain()
                    if sys.stdout is _stdout_tee:
                        sys.stdout = _original_stdout
                    if sys.stderr is _stderr_tee:
                        sys.stderr = _original_stderr
                    _stdout_tee = None
                    _stderr_tee = None


class LoggedFeedback:
    """QgsProcessingFeedback wrapper mirroring messages to the plugin tab.

    Progress/cancellation calls pass through unchanged; informational,
    warning and error messages additionally appear in the "Magic
    Georeferencer" log tab, so the tab holds the complete batch history
    (pipeline messages + captured third-party prints).
    """

    def __init__(self, feedback):
        self._feedback = feedback

    def __getattr__(self, name):
        feedback = self.__dict__.get('_feedback')
        if feedback is None:
            raise AttributeError(name)
        return getattr(feedback, name)

    def pushInfo(self, message):
        self._feedback.pushInfo(message)
        log_message(message, Qgis.Info)

    def pushDebugInfo(self, message):
        self._feedback.pushDebugInfo(message)
        log_message(message, Qgis.NoLevel)

    def pushWarning(self, message):
        self._feedback.pushWarning(message)
        log_message(message, Qgis.Warning)

    def reportError(self, message, fatalError=False):
        self._feedback.reportError(message, fatalError)
        log_message(message, Qgis.Critical)

    def setProgressText(self, text):
        self._feedback.setProgressText(text)
        log_message(text, Qgis.Info)
