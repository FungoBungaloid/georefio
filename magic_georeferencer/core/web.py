"""Requests to servers, with the proxy and other network settings of QGIS."""

from typing import Callable, Optional

from qgis.core import QgsBlockingNetworkRequest, QgsFeedback
from qgis.PyQt.QtCore import QByteArray, QTimer, QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest


def fetch(
    url: str,
    headers: dict[str, str],
    data: Optional[bytes] = None,
    progress: Callable[[int], None] = lambda received: None,
) -> tuple[bytes, str]:
    """Download something or, if there is `data`, post it. Returns the answer, and what went wrong or "".

    `progress(received)` is called several times a second with the number of bytes; raise an exception from it to stop.
    """
    request = QNetworkRequest(QUrl(url))
    for name, value in headers.items():
        request.setRawHeader(name.encode(), value.encode())
    client, feedback, timer = QgsBlockingNetworkRequest(), QgsFeedback(), QTimer()
    received = 0
    stopped: list[BaseException] = []

    def count(so_far: int, _total: int) -> None:
        nonlocal received
        received = so_far

    def check() -> None:
        try:
            progress(received)
        except BaseException as error:  # must not pass through Qt
            stopped.append(error)
            feedback.cancel()

    client.downloadProgress.connect(count)
    # QGIS overlooks a feedback that is cancelled before it waits for the answer, or even waits forever. The timer
    # only ticks while it waits.
    timer.timeout.connect(check)
    timer.start(100)
    if data is None:
        outcome = client.get(request, True, feedback)
    else:
        outcome = client.post(request, QByteArray(data), True, feedback)
    timer.stop()
    if stopped:
        raise stopped.pop()
    content = bytes(client.reply().content())
    progress(len(content))
    return content, "" if outcome == QgsBlockingNetworkRequest.ErrorCode.NoError else client.errorMessage()
