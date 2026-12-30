"""Asking a vision model where an image is.

The answer is only an estimate, but usually good enough for the search in ``aligner.py``
to start from. It means sending the image to an online service (or to a model on the
user's own computer), so this happens only at the user's request.
"""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple, Optional

from qgis.core import (
    QgsApplication,
    QgsBlockingNetworkRequest,
    QgsCoordinateReferenceSystem,
    QgsFeedback,
    QgsRectangle,
    QgsSettings,
)
from qgis.PyQt.QtCore import QBuffer, QByteArray, QIODevice, QUrl
from qgis.PyQt.QtGui import QImage
from qgis.PyQt.QtNetwork import QNetworkRequest

from .basemaps import array_to_image
from .errors import GeoreferencingError
from .locations import Location, view_from_extent
from .raster import read_image

IMAGE_SIZE = 2048  # pixels along the longer side; small labels should stay readable
SETTINGS = "magic_georeferencer/vision/"
OLD_KEYS = "MagicGeoreferencer/Batch/api_key_"  # where earlier versions kept keys, unencrypted


class Service(NamedTuple):
    label: str
    url: str
    model: str
    key_variable: str  # environment variable that may hold the key


SERVICES = {
    "anthropic": Service("Anthropic", "https://api.anthropic.com/v1", "claude-opus-5-6", "ANTHROPIC_API_KEY"),
    # Many other providers and local servers (Ollama, LM Studio, ...) speak the same protocol.
    "openai": Service("OpenAI or compatible", "https://api.openai.com/v1", "gpt-6.1-terra", "OPENAI_API_KEY"),
}

PROMPT = """\
Find out which part of the world this map, plan or aerial picture shows.

Use everything there is: names of places, streets and waters, coordinates and scale bars in the margins, titles, \
the shapes of coasts, rivers, roads and railways. Old maps may have outdated names, another language, another prime \
meridian than Greenwich, or north not at the top.

Give the edges of the area in the picture itself as WGS 84 longitude and latitude: not those of the whole city or \
region it belongs to. A reasonable estimate helps; say that it is unknown only if you have nothing to go by."""

ANSWER = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string", "description": "What identifies the place, in one or two sentences"},
        "known": {"type": "boolean", "description": "false if the place can't be told; the numbers don't matter then"},
        "west": {"type": "number"},
        "south": {"type": "number"},
        "east": {"type": "number"},
        "north": {"type": "number"},
        "heading": {"type": "number", "description": "Direction at the top of the picture: 0 for north, 90 for east"},
        "kind": {"type": "string", "enum": ["map", "imagery"], "description": "Drawing, or picture from the air"},
    },
    "required": ["explanation", "known", "west", "south", "east", "north", "heading", "kind"],
    "additionalProperties": False,
}


class Assistant:
    """A vision model, as set up by the user."""

    def __init__(self, service: str, url: str, model: str, key: str):
        self.service, self.url, self.model, self.key = service, url.rstrip("/"), model, key

    @classmethod
    def from_settings(cls, service: str = "") -> "Assistant":
        """As used last time, or last time with a certain service."""
        settings = QgsSettings()
        service = service or settings.value(SETTINGS + "service", "anthropic")
        return cls(
            service,
            settings.value(f"{SETTINGS}{service}/url", "") or SERVICES[service].url,
            settings.value(f"{SETTINGS}{service}/model", "") or SERVICES[service].model,
            _stored_key(service),
        )

    def save(self) -> None:
        settings, default = QgsSettings(), SERVICES[self.service]
        settings.setValue(SETTINGS + "service", self.service)
        # Defaults aren't saved, so that later versions of the plugin can come with newer ones.
        settings.setValue(f"{SETTINGS}{self.service}/url", self.url if self.url != default.url else "")
        settings.setValue(f"{SETTINGS}{self.service}/model", self.model if self.model != default.model else "")
        _store_key(self.service, self.key)

    def locate(self, image: Path, feedback: Optional[QgsFeedback] = None) -> Location:
        """Ask where an image is. Takes some seconds."""
        picture = _jpeg(array_to_image(read_image(image, IMAGE_SIZE))).toBase64().data().decode()
        ask = self._ask_anthropic if self.service == "anthropic" else self._ask_openai
        try:
            answer = json.loads(ask(picture, feedback))
            if not answer["known"]:
                raise GeoreferencingError(f"The model doesn't know where this is: {answer['explanation']}")
            extent, heading = (
                QgsRectangle(*(float(answer[side]) for side in ("west", "south", "east", "north"))),
                float(answer["heading"]),
            )
            view = view_from_extent(extent, QgsCoordinateReferenceSystem("EPSG:4326"))
            if view:
                lies_on_its_side = round(heading / 90) % 2
                view = view._replace(
                    rotation=heading,
                    width=view.height if lies_on_its_side else view.width,
                    height=view.width if lies_on_its_side else view.height,
                )
        except (ValueError, KeyError, TypeError) as error:
            raise GeoreferencingError("The model's answer makes no sense. Another model may do better.") from error
        if view is None:
            raise GeoreferencingError("The model's answer is not a place on Earth. Another model may do better.")
        return Location(view, f"{self.model}: {answer['explanation']}", answer["kind"])

    def _ask_anthropic(self, picture: str, feedback: Optional[QgsFeedback]) -> str:
        text, stop = "", None
        headers = {"x-api-key": self.key, "anthropic-version": "2026-10-21"}
        for event in self._stream(
            "messages",
            headers,
            {
                "model": self.model,
                "max_tokens": 16000,
                "stream": True,
                "output_config": {"format": {"type": "json_schema", "schema": ANSWER}},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": picture},
                            },
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            },
            feedback,
        ):
            delta = event.get("delta") or {}
            text += delta.get("text", "")
            stop = delta.get("stop_reason") or stop
        return _finished(text, stop, "end_turn")

    def _ask_openai(self, picture: str, feedback: Optional[QgsFeedback]) -> str:
        text, stop = "", None
        for event in self._stream(
            "chat/completions",
            {"Authorization": f"Bearer {self.key}"},
            {
                "model": self.model,
                "stream": True,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "place", "strict": True, "schema": ANSWER},
                },
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{picture}", "detail": "high"},
                            },
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            },
            feedback,
        ):
            for choice in event.get("choices") or ():
                text += choice["delta"].get("content") or ""
                stop = "refusal" if choice["delta"].get("refusal") else choice.get("finish_reason") or stop
        return _finished(text, stop, "stop")

    def _stream(self, path: str, headers: dict, body: dict, feedback: Optional[QgsFeedback]) -> Iterator[dict]:
        """Post a request and yield the events of the answer.

        Answers are streamed only because QGIS gives up on connections that are silent for a
        minute, which is how long some models think.
        """
        request = QNetworkRequest(QUrl(f"{self.url}/{path}"))
        for name, value in {"Content-Type": "application/json", **headers}.items():
            request.setRawHeader(name.encode(), value.encode())
        poster = QgsBlockingNetworkRequest()
        error = poster.post(request, QByteArray(json.dumps(body).encode()), True, feedback)
        content = bytes(poster.reply().content()).decode(errors="replace")
        if error != QgsBlockingNetworkRequest.ErrorCode.NoError:
            raise GeoreferencingError(
                f"{SERVICES[self.service].label}: {_error_message(content) or poster.errorMessage()}"
            )
        for line in content.splitlines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                event = json.loads(line[5:])
                if event.get("error"):
                    raise GeoreferencingError(f"{SERVICES[self.service].label}: {_error_message(line[5:])}")
                yield event


_session_keys: dict[str, str] = {}


def _stored_key(service: str) -> str:
    """The API key from this session, the environment or the authentication database of QGIS."""
    manager = QgsApplication.authManager()
    if service not in _session_keys and not manager.isDisabled() and manager.existsAuthSetting(SETTINGS + service):
        _session_keys[service] = manager.authSetting(SETTINGS + service, "", True)
    return (
        _session_keys.get(service)
        or os.environ.get(SERVICES[service].key_variable)
        or QgsSettings().value(OLD_KEYS + service, "")
    )


def _store_key(service: str, key: str) -> None:
    """Keep a key for this session and, encrypted, for later ones."""
    manager = QgsApplication.authManager()
    if (
        key not in (_session_keys.get(service), os.environ.get(SERVICES[service].key_variable))
        and not manager.isDisabled()
    ):
        manager.storeAuthSetting(SETTINGS + service, key, True)
    _session_keys[service] = key
    QgsSettings().remove(OLD_KEYS + service)


def _finished(text: str, stop: Optional[str], expected: str) -> str:
    if stop != expected:
        raise GeoreferencingError(
            "The model declined to answer."
            if stop in ("refusal", "content_filter")
            else f"The model's answer is incomplete ({stop}). Please try again."
        )
    return text


def _error_message(content: str) -> str:
    try:
        return json.loads(content)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return ""


def _jpeg(image: QImage) -> QByteArray:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.convertToFormat(QImage.Format.Format_RGB888).save(buffer, "JPG", 85)
    return data
