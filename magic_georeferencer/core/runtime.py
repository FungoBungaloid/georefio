"""Downloading and loading what the network needs: ONNX Runtime and the model weights.

Neither ships with the plugin. Both are fetched once, after the user agreed, through the
network stack of QGIS (so its proxy settings apply) into the user profile (so they
survive plugin updates). Nothing is installed into Python: ONNX Runtime is unpacked into
a folder of its own that comes last on ``sys.path``, so it can't disturb QGIS or other
plugins. An ``onnxruntime`` that is already installed is used instead.
"""

import hashlib
import importlib
import importlib.util
import json
import logging
import platform
import re
import shutil
import sys
import sysconfig
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from qgis.core import QgsApplication, QgsBlockingNetworkRequest, QgsFeedback
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest

from ..matchanything.network import GRAPH_DIR, GRAPHS, Network
from .errors import GeoreferencingError

logger = logging.getLogger(__name__)

WEIGHTS = "model.safetensors"
WEIGHTS_URL = (
    "https://huggingface.co/zju-community/matchanything_eloftr/resolve/"
    "7bd52a4d5e2ca0f7c4edfaa518a25fb1cd6eea47/model.safetensors"
)
WEIGHTS_SIZE = 64263488
WEIGHTS_SHA256 = "2f9fab3e87396a9de84488cb08b1cc54c82ab9ba510c737cf0a0945c6354b859"

# On Windows the DirectML build runs on the CPU as well as on any graphics card.
PACKAGE = "onnxruntime-directml" if sys.platform == "win32" else "onnxruntime"
INDEX_URL = f"https://pypi.org/simple/{PACKAGE}/"
# From this version on, ONNX Runtime needs a C++ runtime from 2024 or later. QGIS for Windows brings its own,
# and if that is older, importing ONNX Runtime makes QGIS crash.
WINDOWS_LIMIT = (1, 21)
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")

Progress = Callable[[float, str], None]


class Wheel(NamedTuple):
    """A Python package file on PyPI."""

    version: tuple[int, ...]
    name: str
    url: str
    size: int
    sha256: str


def home() -> Path:
    """The plugin's folder in the user profile."""
    return Path(QgsApplication.qgisSettingsDirPath()) / "magic_georeferencer"


def is_installed() -> bool:
    return _runtime_available() and _weights_available()


def gpu_available() -> bool:
    """Whether ONNX Runtime could use a graphics card. Whether that works turns out when loading the network."""
    return is_installed() and not set(GPU_PROVIDERS).isdisjoint(
        importlib.import_module("onnxruntime").get_available_providers()
    )


def install(progress: Progress = lambda fraction, message: None, feedback: Optional[QgsFeedback] = None) -> None:
    """Download whatever is missing. Safe to repeat after a failure."""
    shutil.rmtree(home() / "tiles", ignore_errors=True)  # the map tiles that version 1 kept
    wheel = None if _runtime_available() else choose_wheel(_fetch_index(feedback))
    sizes = [wheel.size if wheel else 0, 0 if _weights_available() else WEIGHTS_SIZE]

    def report(message: str, before: int) -> Callable[[int], None]:
        return lambda received: progress((before + received) / sum(sizes), message)

    if wheel:
        message = f"Downloading ONNX Runtime ({wheel.size / 1e6:.0f} MB)"
        _unpack(_download(wheel.url, wheel.sha256, report(message, 0), feedback), _packages_dir())
        logger.info("Unpacked %s to %s", wheel.name, _packages_dir())
    if sizes[1]:
        message = f"Downloading the matching model ({WEIGHTS_SIZE / 1e6:.0f} MB)"
        content = _download(WEIGHTS_URL, WEIGHTS_SHA256, report(message, sizes[0]), feedback)
        _model_dir().mkdir(parents=True, exist_ok=True)
        partial = _model_dir() / (WEIGHTS + ".part")
        partial.write_bytes(content)
        partial.replace(_model_dir() / WEIGHTS)
        logger.info("Saved the model to %s", _model_dir())


_network: Optional[Network] = None
_network_uses_gpu = False


def load_network(use_gpu: bool = False) -> Network:
    """The network, ready to use. Loading takes a second; later calls return the same one."""
    global _network, _network_uses_gpu
    if _network is None or _network_uses_gpu != use_gpu:
        _network, _network_uses_gpu = _load(use_gpu), use_gpu
    return _network


def unload_network() -> None:
    global _network
    _network = None


def _load(use_gpu: bool) -> Network:
    if not is_installed():
        raise GeoreferencingError(
            "The matching model has not been downloaded yet. The panel of the plugin offers to do so, "
            "and so does the algorithm “Download the matching model” in the Processing toolbox."
        )
    for name in GRAPHS:  # ONNX Runtime wants them in the same folder as the weights
        shutil.copyfile(GRAPH_DIR / name, _model_dir() / name)
    try:
        available = importlib.import_module("onnxruntime").get_available_providers()
        for provider in GPU_PROVIDERS if use_gpu else ():
            if provider in available:
                try:
                    network = Network(_model_dir(), [provider, "CPUExecutionProvider"])
                    network.check()
                    return network
                except Exception as error:  # drivers fail in many ways; the CPU always works
                    logger.warning("Can't use the graphics card (%s), falling back to the CPU: %s", provider, error)
        network = Network(_model_dir())
        network.check()
        return network
    except Exception as error:
        raise GeoreferencingError(f"ONNX Runtime could not be started: {error}") from error


# --- what is there ---


def _packages_dir() -> Path:
    """Where ONNX Runtime for the running Python version is unpacked to."""
    return home() / f"packages-{sys.implementation.cache_tag}-{sysconfig.get_platform()}"


def _model_dir() -> Path:
    return home() / "model"


def _runtime_available() -> bool:
    packages = str(_packages_dir())
    if packages not in sys.path and (_packages_dir() / "onnxruntime").is_dir():
        sys.path.append(packages)
        importlib.invalidate_caches()
    return importlib.util.find_spec("onnxruntime") is not None


def _weights_available() -> bool:
    weights = _model_dir() / WEIGHTS
    return weights.is_file() and weights.stat().st_size == WEIGHTS_SIZE


# --- downloading ---


def _fetch_index(feedback: Optional[QgsFeedback]) -> dict:
    return json.loads(_download(INDEX_URL, feedback=feedback, accept="application/vnd.pypi.simple.v1+json"))


def choose_wheel(index: dict) -> Wheel:
    """The newest release in a PyPI index that works with this Python version and system."""
    python = "cp{}{}".format(*sys.version_info)
    wheels: list[Wheel] = []
    for file in index["files"]:
        match = re.fullmatch(r"[^-]+-([\d.]+)-(\w+)-(\w+)-([\w.]+)\.whl", file["filename"])
        if match and not file.get("yanked") and match[2] == match[3] == python and _platform_tag_matches(match[4]):
            version = tuple(int(part) for part in match[1].split("."))
            wheels.append(Wheel(version, file["filename"], file["url"], file["size"], file["hashes"]["sha256"]))
    if not wheels:
        raise GeoreferencingError(
            f"There is no {PACKAGE} for Python {platform.python_version()} on {platform.platform()}."
        )
    if sys.platform == "win32":
        wheels = [wheel for wheel in wheels if wheel.version < WINDOWS_LIMIT] or wheels
    return max(wheels)


def _platform_tag_matches(tag: str) -> bool:
    """Whether a platform tag such as ``manylinux_2_28_x86_64`` fits this system."""
    if sys.platform == "win32":
        return tag == re.sub(r"\W", "_", sysconfig.get_platform())
    if sys.platform == "darwin":
        match = re.fullmatch(r"macosx_(\d+)_(\d+)_(\w+)", tag)
        return (
            match is not None
            and _version(match[1], match[2]) <= _version(*platform.mac_ver()[0].split(".")[:2])
            and match[3] in (platform.machine(), "universal2")
        )
    libc, libc_version = platform.libc_ver()
    return libc == "glibc" and any(
        match[3] == platform.machine() and _version(match[1], match[2]) <= _version(*libc_version.split(".")[:2])
        for match in re.finditer(r"manylinux_(\d+)_(\d+)_(\w+)", tag.replace(".", " "))
    )


def _version(*parts: str) -> tuple[int, ...]:
    return tuple(int(part) for part in parts)


def _download(
    url: str,
    sha256: Optional[str] = None,
    progress: Callable[[int], None] = lambda received: None,
    feedback: Optional[QgsFeedback] = None,
    accept: str = "*/*",
) -> bytes:
    request = QNetworkRequest(QUrl(url))
    request.setRawHeader(b"Accept", accept.encode())
    downloader = QgsBlockingNetworkRequest()
    downloader.downloadProgress.connect(lambda received, total: progress(received))
    if downloader.get(request, True, feedback) != QgsBlockingNetworkRequest.ErrorCode.NoError:
        raise GeoreferencingError(f"Download from {QUrl(url).host()} failed: {downloader.errorMessage()}")
    content = bytes(downloader.reply().content())
    if sha256 and hashlib.sha256(content).hexdigest() != sha256:
        raise GeoreferencingError(f"The download from {QUrl(url).host()} was incomplete or damaged. Please try again.")
    return content


def _unpack(wheel: bytes, target: Path) -> None:
    partial = target.parent / (target.name + ".part")
    shutil.rmtree(partial, ignore_errors=True)
    with zipfile.ZipFile(BytesIO(wheel)) as archive:
        archive.extractall(partial)
    shutil.rmtree(target, ignore_errors=True)
    partial.rename(target)
