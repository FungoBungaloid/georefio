"""Asking vision models, played by a server in this file."""

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import town
from qgis.core import QgsSettings
from qgis.PyQt.QtGui import QImage
from ui import choose, press, text_of

from magic_georeferencer.core import vision
from magic_georeferencer.core.errors import GeoreferencingError
from magic_georeferencer.core.vision import SERVICES, Assistant
from magic_georeferencer.ui.vision_dialog import VisionDialog

ANSWER = {"explanation": "The loop of the Aare in “Bern”.", "known": True, "heading": 0, "kind": "map"}
ANSWER.update(west=7.4, south=46.9, east=7.5, north=47.0)


class Server(HTTPServer):
    """Streams an answer the way the services do."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server_port}/v1"
        self.answer = json.dumps(ANSWER)
        self.stop = {"anthropic": "end_turn", "openai": "stop"}
        self.error = None  # (status, message)
        self.requests = []

    def events(self, path: str) -> list[dict]:
        pieces = [self.answer[i : i + 25] for i in range(0, len(self.answer), 25)]
        if path == "/v1/messages":
            thinking = {"type": "content_block_delta", "delta": {"type": "signature_delta", "signature": "abc"}}
            texts = [{"type": "content_block_delta", "delta": {"text": piece}} for piece in pieces]
            end = {"type": "message_delta", "delta": {"stop_reason": self.stop["anthropic"]}}
            return [{"type": "ping"}, thinking, *texts, end]
        texts = [{"choices": [{"delta": {"content": piece}}]} for piece in pieces]
        end = {"choices": [{"delta": {}, "finish_reason": self.stop["openai"]}]}
        return [*texts, end, {"choices": [], "usage": {}}]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, {name.lower(): value for name, value in self.headers.items()}, body))
        if self.server.error:
            status, message = self.server.error
            content = json.dumps({"error": {"message": message}})
        else:
            status = 200
            content = "".join(f"event: x\ndata: {json.dumps(event)}\n\n" for event in self.server.events(self.path))
        self.send_response(status)
        self.end_headers()
        self.wfile.write(content.encode() + b"data: [DONE]\n\n" * (status == 200))

    def log_message(self, *_):
        pass


@pytest.fixture
def server():
    server = Server()
    threading.Thread(target=server.serve_forever, args=[0.01], daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def image(tmp_path):
    pixels = np.zeros((300, 400, 3), np.uint8)
    pixels[:50, :50] = 255
    return town.save(pixels, tmp_path / "a.png")


@pytest.mark.parametrize("service", SERVICES)
def test_answer(service, server, image):
    location = Assistant(service, server.address, "some-model", "secret").locate(image)
    assert (location.view.x, location.view.y) == pytest.approx((829_330, 5_933_920), abs=1)
    assert location.source == "some-model: The loop of the Aare in “Bern”."
    assert location.reference == "map"


@pytest.mark.parametrize("service", SERVICES)
def test_request(service, server, image):
    Assistant(service, server.address, "some-model", "secret").locate(image)
    ((path, headers, body),) = server.requests
    picture, _prompt = body["messages"][0]["content"]
    if service == "anthropic":
        assert path == "/v1/messages"
        assert headers["x-api-key"] == "secret"
        data = picture["source"]["data"]
    else:
        assert path == "/v1/chat/completions"
        assert headers["authorization"] == "Bearer secret"
        data = picture["image_url"]["url"].partition("base64,")[2]
    assert base64.b64decode(data).startswith(b"\xff\xd8")  # JPEG
    assert body["model"] == "some-model"
    assert image.name not in json.dumps(body)  # names of files are nobody's business


def test_picture_with_east_at_the_top(server, image):
    server.answer = json.dumps({**ANSWER, "east": 7.6, "heading": 90})
    view = Assistant("openai", server.address, "some-model", "").locate(image).view
    assert view.rotation == pytest.approx(90)
    assert view.height > view.width  # the area is wider than high, so the picture is higher than wide


def test_photo_with_a_turned_camera(server, image, monkeypatch):
    """The model gets to see it upright, and the place is still that of the image as it is stored."""
    monkeypatch.setattr(vision, "camera_rotation", lambda _: 90)
    server.answer = json.dumps({**ANSWER, "heading": 10})
    view = Assistant("anthropic", server.address, "some-model", "").locate(image).view
    assert view.rotation == pytest.approx(100)
    ((_, _, body),) = server.requests
    sent = QImage.fromData(base64.b64decode(body["messages"][0]["content"][0]["source"]["data"]))
    assert (sent.width(), sent.height()) == (300, 400)
    assert sent.pixelColor(290, 10).red() > 200  # the top left corner has moved to the right


@pytest.mark.parametrize("service", SERVICES)
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"answer": json.dumps({**ANSWER, "known": False})}, "doesn't know where this is: The loop"),
        ({"answer": json.dumps({**ANSWER, "north": 91.5, "south": 90})}, "not a place on Earth"),
        ({"answer": json.dumps({**ANSWER, "west": "far"})}, "makes no sense"),
        ({"answer": "I think it is Bern."}, "makes no sense"),
        ({"stop": {"anthropic": "refusal", "openai": "content_filter"}}, "declined"),
        ({"stop": {"anthropic": "max_tokens", "openai": "length"}}, "incomplete"),
        ({"error": (401, "invalid key")}, "invalid key"),
        ({"error": (404, "")}, "(?i)not found"),
    ],
)
def test_problems(service, change, message, server, image):
    vars(server).update(change)
    with pytest.raises(GeoreferencingError, match=message):
        Assistant(service, server.address, "some-model", "").locate(image)


def test_no_server(image):
    with pytest.raises(GeoreferencingError, match="Anthropic: "):
        Assistant("anthropic", "http://127.0.0.1:9", "some-model", "").locate(image)


def test_settings(monkeypatch):
    monkeypatch.setattr(vision, "_session_keys", {})
    monkeypatch.setenv("OPENAI_API_KEY", "from environment")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assistant = Assistant.from_settings()
    assert (assistant.service, assistant.key) == ("anthropic", "")
    assert Assistant.from_settings("openai").key == "from environment"

    default = SERVICES["openai"]
    Assistant("openai", "http://localhost:11434/v1/", default.model, "new key").save()
    assistant = Assistant.from_settings()
    assert vars(assistant) == {
        "service": "openai",
        "url": "http://localhost:11434/v1",
        "model": default.model,
        "key": "new key",
    }
    saved = [QgsSettings().value(name) for name in QgsSettings().allKeys() if name.startswith("magic_georeferencer")]
    assert "new key" not in saved
    assert default.model not in saved  # so that later versions of the plugin can come with a newer one
    vision._session_keys.clear()  # as if QGIS was started again
    assert Assistant.from_settings().key == "new key"


def test_unencrypted_keys_of_earlier_versions_are_taken_over_once(monkeypatch):
    monkeypatch.setattr(vision, "_session_keys", {})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    QgsSettings().setValue(vision.OLD_KEYS + "anthropic", "old key")
    assistant = Assistant.from_settings("anthropic")
    assert assistant.key == "old key"
    assistant.save()
    assert not QgsSettings().contains(vision.OLD_KEYS + "anthropic")
    assert Assistant.from_settings("anthropic").key == "old key"


def test_nothing_is_sent_or_kept_without_consent(monkeypatch):
    monkeypatch.setattr(vision, "_session_keys", {})
    answers, seen = ["Cancel", "Send"], []

    def answer(dialog):
        dialog.show()
        seen.append(text_of(dialog))
        choose(dialog, SERVICES["openai"].label)
        dialog._key.setText("my key")
        press(dialog, answers.pop(0))
        return dialog.result()

    monkeypatch.setattr(VisionDialog, "exec", answer)
    assert VisionDialog.ask([Path("a.jpg")]) is None
    assert "copy of a.jpg is sent" in seen[0]
    assert Assistant.from_settings().service == "anthropic"
    assert Assistant.from_settings("openai").key != "my key"

    assistant = VisionDialog.ask([Path("a.jpg"), Path("b.jpg")])
    assert "copy of 2 images is sent" in seen[1]
    assert (assistant.url, assistant.model, assistant.key) == (*SERVICES["openai"][1:3], "my key")
    assert vars(Assistant.from_settings()) == vars(assistant)
