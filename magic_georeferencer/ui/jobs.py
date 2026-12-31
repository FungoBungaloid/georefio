"""Work that happens in the background while QGIS stays usable."""

from functools import partial
from typing import Any, Callable, ClassVar, Optional

from qgis.core import QgsApplication, QgsTask
from qgis.PyQt.QtCore import Qt, pyqtBoundSignal, pyqtSignal
from qgis.PyQt.QtWidgets import QProgressBar, QVBoxLayout, QWidget

from ..core.errors import Cancelled, explain
from .widgets import button, row, text_label


class Job(QgsTask):
    """Calls `work(job)` in a background thread and reports the outcome in the main thread.

    The work has to call `job.check()` or `job.report()` often, which is where cancelling takes effect.
    """

    message = pyqtSignal(str)  # what is being done
    interim = pyqtSignal(object)  # for the work to hand over results before it is finished
    succeeded = pyqtSignal(object)  # with the result of the work
    failed = pyqtSignal(str)  # with an explanation; empty if cancelled

    _unfinished: ClassVar[set["Job"]] = set()  # Python would delete them otherwise

    def __init__(self, description: str, work: Callable[["Job"], Any]):
        super().__init__(description, QgsTask.Flag.CanCancel)
        self._work = work
        self._result: Any = None
        self._error = ""
        self._message = ""

    def start(self) -> None:
        self._unfinished.add(self)
        QgsApplication.taskManager().addTask(self)

    def check(self) -> None:
        if self.isCanceled():
            raise Cancelled

    def report(self, fraction: float, message: str = "") -> None:
        self.check()
        self.setProgress(100 * fraction)
        if message and message != self._message:
            self._message = message
            self.message.emit(message)

    def run(self) -> bool:
        try:
            self._result = self._work(self)
            return True
        except Cancelled:
            return False
        except Exception as error:
            if not self.isCanceled():
                self._error = explain(error)
            return False

    def finished(self, successful: bool) -> None:
        self._unfinished.discard(self)
        if successful:
            self.succeeded.emit(self._result)
        else:
            self.failed.emit(self._error)


class JobBox(QWidget):
    """Runs one job at a time, and tells the user how it is going and what went wrong."""

    changed = pyqtSignal()  # a job has started or ended

    def __init__(self):
        super().__init__()
        self._job: Optional[Job] = None
        self._text = text_label()
        self._text.setTextFormat(Qt.TextFormat.PlainText)  # some of it comes from servers and vision models
        self._bar = QProgressBar()
        self._progress = row(self._bar, button("Cancel", self.cancel))
        self._progress.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._text)
        layout.addWidget(self._progress)

    @property
    def busy(self) -> bool:
        return self._job is not None

    def say(self, text: str) -> None:
        self._text.setText(text)

    def warn(self, text: str) -> None:
        self._text.setText(text and f"⚠ {text}")

    def cancel(self) -> None:
        if self._job:
            self.say("Cancelling…")  # this can take a while, such as if a map server is slow
            self._job.cancel()

    def run(
        self,
        description: str,
        work: Callable[[Job], Any],
        done: Callable[[Any], None],
        interim: Callable[[Any], None] = lambda result: None,
        failed: Callable[[], None] = lambda: None,
    ) -> None:
        """Start a job. If another one is still running, it is cancelled and ignored from now on."""
        self.cancel()
        job = self._job = Job(description, work)

        def listen(signal: pyqtBoundSignal, handler: Callable[[Any], Any]) -> None:
            signal.connect(lambda value: handler(value) if job is self._job else None)

        def fail(error: str) -> None:
            failed()
            if error:
                self.warn(error)

        listen(job.progressChanged, lambda percent: self._bar.setValue(int(percent)))
        listen(job.message, self.say)
        listen(job.interim, interim)
        listen(job.succeeded, partial(self._end, done))
        listen(job.failed, partial(self._end, fail))
        self.say(description)
        self._bar.setValue(0)
        self._progress.show()
        job.start()
        self.changed.emit()

    def unload(self) -> None:
        self.cancel()
        self._job = None  # so that nothing it still reports gets here

    def _end(self, handler: Callable[[Any], Any], outcome: Any) -> None:
        self._job = None
        self.say("")
        self._progress.hide()
        self.changed.emit()
        handler(outcome)
