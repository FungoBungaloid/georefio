"""Requests to servers, played by one in this file."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from magic_georeferencer.core.web import fetch
from magic_georeferencer.ui.jobs import Job


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/silent":
            time.sleep(60)
        elif self.path == "/endless":
            self.send_response(200)
            self.end_headers()
            while True:
                self.wfile.write(bytes(100_000))
        else:
            self.reply(b"for " + self.headers["Accept"].encode())

    def do_POST(self):
        self.reply(b"got " + self.rfile.read(int(self.headers["Content-Length"])))

    def reply(self, content):
        self.send_response(404 if self.path == "/missing" else 200)
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    def handle_error(self, *_):
        pass  # clients that hang up are what this is about


@pytest.fixture(scope="module")
def address():
    server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=[0.01], daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_download(address):
    progress = []
    assert fetch(f"{address}/file", {"Accept": "me"}, progress=progress.append) == (b"for me", "")
    assert progress[-1] == len(b"for me")


def test_post(address):
    assert fetch(address, {}, b"data") == (b"got data", "")


def test_problem(address):
    content, problem = fetch(f"{address}/missing", {"Accept": "me"})
    assert content == b"for me"
    assert "not found" in problem.lower()


@pytest.mark.parametrize("path", ["silent", "endless"])
def test_cancelling_at_any_moment(path, address, wait):
    """If this happens just before QGIS waits for the answer, it would miss it, or even wait forever."""
    for milliseconds in 0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 30, 50, 80, 150, 300:
        ended: list[tuple] = []
        job = Job(
            "Download",
            lambda job: fetch(f"{address}/{path}", {}, progress=lambda _: job.check()),
            lambda job, *outcome, ended=ended: ended.append(outcome),
        )
        job.start()
        moment = time.monotonic() + milliseconds / 1000
        wait(lambda moment=moment: time.monotonic() > moment)
        job.cancel()
        wait(lambda ended=ended: ended)
        assert ended == [(False, "")]
