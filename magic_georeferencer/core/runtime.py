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
import threading
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from qgis.core import QgsApplication
from qgis.PyQt.QtCore import QUrl

from .errors import GeoreferencingError
from .network import GRAPH, Network
from .web import fetch

logger = logging.getLogger(__name__)

WEIGHTS = "model.safetensors"
WEIGHTS_URL = (
    "https://huggingface.co/zju-community/matchanything_eloftr/resolve/"
    "7bd52a4d5e2ca0f7c4edfaa518a25fb1cd6eea47/model.safetensors"
)
WEIGHTS_SIZE = 64263488
WEIGHTS_SHA256 = "2f9fab3e87396a9de84488cb08b1cc54c82ab9ba510c737cf0a0945c6354b859"  # pragma: allowlist secret

# On Windows the DirectML build runs on the CPU as well as on any graphics card.
PACKAGE = "onnxruntime-directml" if sys.platform == "win32" else "onnxruntime"
INDEX_URL = f"https://pypi.org/simple/{PACKAGE}/"
# From this version on, ONNX Runtime needs a C++ runtime from 2024 or later. QGIS for Windows brings its own,
# and if that is older, importing ONNX Runtime makes QGIS crash.
WINDOWS_LIMIT = (1, 21)
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")
LAST_FILE = "onnxruntime/__init__.py"  # to be unpacked. Without it, there is no package that could be imported.

Progress = Callable[[float, str], None]

_lock = threading.Lock()  # because several windows may want to download or load the network at the same time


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


def install(progress: Progress = lambda fraction, message: None) -> None:
    """Download whatever is missing. Safe to repeat after a failure."""
    while not _lock.acquire(timeout=0.1):
        progress(0, "Waiting for another window")
    try:
        _install(progress)
    finally:
        _lock.release()


def _install(progress: Progress) -> None:
    shutil.rmtree(home() / "tiles", ignore_errors=True)  # the map tiles that version 1 kept
    wheel = None if _runtime_available() else choose_wheel(_fetch_index(progress))
    sizes = [wheel.size if wheel else 0, 0 if _weights_available() else WEIGHTS_SIZE]

    def report(message: str, before: int) -> Callable[[int], None]:
        return lambda received: progress((before + received) / sum(sizes), message)

    if wheel:
        message = f"Downloading ONNX Runtime ({wheel.size / 1e6:.0f} MB)"
        _unpack(_download(wheel.url, wheel.sha256, report(message, 0)))
        logger.info("Unpacked %s to %s", wheel.name, _packages_dir())
    if sizes[1]:
        message = f"Downloading the matching model ({WEIGHTS_SIZE / 1e6:.0f} MB)"
        content = _download(WEIGHTS_URL, WEIGHTS_SHA256, report(message, sizes[0]))
        _model_dir().mkdir(parents=True, exist_ok=True)
        (_model_dir() / WEIGHTS).write_bytes(content)  # if this is interrupted, its size shows it
        logger.info("Saved the model to %s", _model_dir())


def load_network(use_gpu: bool = False) -> Network:
    """The network, ready to use. Loading takes a second; later calls return the same one."""
    with _lock:
        return _load(use_gpu)


@lru_cache(maxsize=1)
def _load(use_gpu: bool) -> Network:
    if not is_installed():
        raise GeoreferencingError(
            "The matching model has not been downloaded yet. The panel of the plugin offers to do so, "
            "and so does the algorithm “Download the matching model” in the Processing toolbox."
        )
    shutil.copyfile(GRAPH, _model_dir() / GRAPH.name)  # ONNX Runtime wants it in the same folder as the weights
    try:
        available = importlib.import_module("onnxruntime").get_available_providers()
        for provider in GPU_PROVIDERS if use_gpu else ():
            if provider in available:
                try:
                    return _start(provider, "CPUExecutionProvider")
                except Exception as error:  # drivers fail in many ways; the CPU always works
                    logger.warning("Can't use the graphics card (%s), falling back to the CPU: %s", provider, error)
        return _start("CPUExecutionProvider")
    except Exception as error:
        raise GeoreferencingError(f"ONNX Runtime could not be started: {error}") from error


def _start(*providers: str) -> Network:
    network = Network(_model_dir(), providers)
    network.check()
    version = importlib.import_module("onnxruntime").__version__
    logger.info("ONNX Runtime %s runs on %s", version, network.device)  # which it may have chosen by itself
    return network


# --- what is there ---


def _packages_dir() -> Path:
    """Where ONNX Runtime for the running Python version is unpacked to."""
    return home() / f"packages-{sys.implementation.cache_tag}-{sysconfig.get_platform()}"


def _model_dir() -> Path:
    return home() / "model"


def _runtime_available() -> bool:
    packages = _packages_dir()
    if str(packages) not in sys.path and (packages / LAST_FILE).is_file():
        sys.path.append(str(packages))
        importlib.invalidate_caches()
    return importlib.util.find_spec("onnxruntime") is not None


def _weights_available() -> bool:
    weights = _model_dir() / WEIGHTS
    return weights.is_file() and weights.stat().st_size == WEIGHTS_SIZE


# --- downloading ---


def _fetch_index(progress: Progress) -> dict:
    accept = "application/vnd.pypi.simple.v1+json"
    return json.loads(_download(INDEX_URL, None, lambda _: progress(0, "Looking for ONNX Runtime"), accept))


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
        # If QGIS was built for older versions of macOS, all newer ones pretend to be 10.16. But the kernel
        # doesn't: it has version 24 in macOS 15, and 25 in the next one, which is macOS 26.
        kernel = int(platform.release().split(".")[0])
        system = kernel - 9 if kernel < 25 else kernel + 1
        match = re.fullmatch(r"macosx_(\d+)_\d+_(\w+)", tag)
        return match is not None and int(match[1]) <= system and match[2] in (platform.machine(), "universal2")
    libc, libc_version = platform.libc_ver()
    return libc == "glibc" and any(
        match[3] == platform.machine() and _version(match[1], match[2]) <= _version(*libc_version.split(".")[:2])
        for match in re.finditer(r"manylinux_(\d+)_(\d+)_(\w+)", tag.replace(".", " "))
    )


def _version(*parts: str) -> tuple[int, ...]:
    return tuple(int(part) for part in parts)


def _download(url: str, sha256: Optional[str], progress: Callable[[int], None], accept: str = "*/*") -> bytes:
    content, problem = fetch(url, {"Accept": accept}, progress=progress)
    if problem:
        raise GeoreferencingError(f"Download from {QUrl(url).host()} failed: {problem}")
    if sha256 and hashlib.sha256(content).hexdigest() != sha256:
        raise GeoreferencingError(f"The download from {QUrl(url).host()} was incomplete or damaged. Please try again.")
    return content


def _unpack(wheel: bytes) -> None:
    shutil.rmtree(_packages_dir(), ignore_errors=True)  # what is left of an interrupted attempt
    with zipfile.ZipFile(BytesIO(wheel)) as archive:
        # Nothing here needs the tools for developers, and some of their names can be too long for Windows.
        needed = [name for name in archive.namelist() if not name.startswith("onnxruntime/tools/")]
        archive.extractall(_packages_dir(), sorted(needed, key=lambda name: name == LAST_FILE))
