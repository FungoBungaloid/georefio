"""Downloading and unpacking what the network needs. Nothing is really downloaded here."""

import hashlib
import io
import json
import platform
import sys
import sysconfig
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from magic_georeferencer.core import runtime
from magic_georeferencer.core.errors import GeoreferencingError

PYTHON = "cp{}{}".format(*sys.version_info)


def index(*files: str) -> dict:
    """What PyPI says about these files."""
    entries = [{"filename": name, "url": f"https://x/{name}", "size": 1, "hashes": {"sha256": ""}} for name in files]
    return {"files": entries}


def wheels(*versions: str, tag: str) -> list[str]:
    return [f"onnxruntime-{version}-{PYTHON}-{PYTHON}-{tag}.whl" for version in versions]


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "libc_ver", lambda: ("glibc", "2.28"))


def test_newest_version_that_runs_on_this_linux(linux):
    files = index(
        *wheels("1.9.0", "1.20.1", "1.16.3", tag="manylinux_2_27_x86_64.manylinux_2_28_x86_64"),
        *wheels("1.24.0", tag="manylinux_2_34_x86_64"),
        *wheels("1.25.0", tag="manylinux_2_28_aarch64"),
        *wheels("1.26.0", tag="win_amd64"),
        "onnxruntime-1.27.0-cp27-cp27m-manylinux_2_28_x86_64.whl",
        f"onnxruntime-1.28.0-{PYTHON}-{PYTHON}t-manylinux_2_28_x86_64.whl",
        f"onnxruntime-1.29.0rc1-{PYTHON}-{PYTHON}-manylinux_2_28_x86_64.whl",
        "onnxruntime-1.30.0.tar.gz",
    )
    assert runtime.choose_wheel(files).version == (1, 20, 1)


def test_withdrawn_versions_are_left_out(linux):
    files = index(*wheels("1.20.1", "1.20.2", tag="manylinux_2_28_x86_64"))
    files["files"][1]["yanked"] = "broken"
    assert runtime.choose_wheel(files).version == (1, 20, 1)


def test_windows_gets_a_version_that_does_not_crash_older_releases_of_qgis(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "win-amd64")
    files = index(*wheels("1.20.0", "1.20.1", "1.21.0", "1.24.4", tag="win_amd64"))
    assert runtime.choose_wheel(files).version == (1, 20, 1)
    files = index(*wheels("1.24.1", "1.24.4", tag="win_amd64"))  # there is nothing older for the newest Python
    assert runtime.choose_wheel(files).version == (1, 24, 4)


@pytest.mark.parametrize(
    ("kernel", "version"),  # of macOS 13, 14, 15 and 26
    [("22.6.0", (1, 21, 0)), ("23.0.0", (1, 24, 0)), ("24.6.0", (1, 24, 0)), ("25.0.0", (1, 26, 0))],
)
def test_mac(monkeypatch, kernel, version):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(platform, "release", lambda: kernel)
    files = index(
        *wheels("1.21.0", tag="macosx_13_0_universal2"),
        *wheels("1.24.0", tag="macosx_14_0_arm64"),
        *wheels("1.25.0", tag="macosx_10_15_x86_64"),
        *wheels("1.26.0", tag="macosx_26_0_arm64"),
    )
    assert runtime.choose_wheel(files).version == version


def test_unsupported_system(linux):
    with pytest.raises(GeoreferencingError, match="There is no onnxruntime"):
        runtime.choose_wheel(index(*wheels("1.20.1", tag="win_amd64")))


# --- installing ---


@pytest.fixture
def internet(monkeypatch, tmp_path):
    """A folder for the plugin, a very small version of everything it downloads, and a list of what it has."""
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w") as archive:
        for name in "onnxruntime/__init__.py", "onnxruntime/library.so", "onnxruntime/tools/a_very_long_name.py":
            archive.writestr(name, "content")
    files, requests = {"weights": b"weights"}, []
    offer(files, package.getvalue())

    def fetch(url, _headers, progress):
        requests.append(url)
        content = files.get(url, b"")
        progress(len(content))
        return content, "" if content else "no connection"

    monkeypatch.setattr(runtime, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(runtime, "fetch", fetch)
    monkeypatch.setattr(runtime, "_platform_tag_matches", lambda tag: tag == "any")
    monkeypatch.setattr(runtime, "WEIGHTS_URL", "weights")
    monkeypatch.setattr(runtime, "WEIGHTS_SIZE", len(files["weights"]))
    monkeypatch.setattr(runtime, "WEIGHTS_SHA256", hash_of(files["weights"]))
    # The real one may be there, too.
    runtime._load.cache_clear()
    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(sys, "path", [folder for folder in sys.path if not Path(folder, "onnxruntime").exists()])
    yield files, requests
    runtime._load.cache_clear()


def offer(files: dict, package: bytes) -> None:
    """On PyPI."""
    entry = index(*wheels("1.20.1", tag="any"))["files"][0]
    entry.update(url="package", size=len(package), hashes={"sha256": hash_of(package)})
    files.update({"package": package, runtime.INDEX_URL: json.dumps({"files": [entry]}).encode()})


def hash_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def test_install(internet):
    _, requests = internet
    assert not runtime.is_installed()
    left_over = runtime.home() / "tiles" / "17_1_2.png"
    left_over.parent.mkdir(parents=True)
    left_over.touch()
    progress = []
    runtime.install(lambda fraction, message: progress.append((fraction, message)))
    assert runtime.is_installed()
    assert sys.path[-1].startswith(str(runtime.home()))  # last, so that it doesn't get in the way of anything
    assert [fraction for fraction, _ in progress] == sorted(fraction for fraction, _ in progress)
    assert progress[-1][0] == 1
    assert not left_over.exists()
    assert not list(runtime.home().rglob("a_very_long_name.py"))

    requests.clear()
    runtime.install()
    assert not requests


def test_only_what_is_missing_is_downloaded_after_a_failure(internet):
    files, requests = internet
    weights = files.pop("weights")
    with pytest.raises(GeoreferencingError, match="failed: no connection"):
        runtime.install()
    assert not runtime.is_installed()
    files["weights"] = weights
    requests.clear()
    runtime.install()
    assert requests == ["weights"]
    assert runtime.is_installed()


def test_failing_to_unpack(internet):
    """Files that were unpacked before must not be mistaken for a complete ONNX Runtime."""
    files, requests = internet
    good = files["package"]
    library = good.index(b"onnxruntime/library.so") + len("onnxruntime/library.so")
    offer(files, good[:library] + good[library:].replace(b"content", b"damaged", 1))
    with pytest.raises(zipfile.BadZipFile):
        runtime.install()
    offer(files, good)
    requests.clear()
    runtime.install()
    assert "package" in requests


def test_two_downloads_at_the_same_time(internet, monkeypatch):
    """Two windows offer it. The files of one download must not get in the way of the other."""
    _, requests = internet
    fetch, started, waiting = runtime.fetch, threading.Event(), threading.Event()

    def slow_fetch(*arguments, **options):
        started.set()
        waiting.wait(5)
        return fetch(*arguments, **options)

    monkeypatch.setattr(runtime, "fetch", slow_fetch)
    first = threading.Thread(target=runtime.install)
    first.start()
    started.wait(5)
    runtime.install(lambda *_: waiting.set())
    first.join()
    assert requests == [runtime.INDEX_URL, "package", "weights"]


@pytest.mark.parametrize("damaged", ["package", "weights"])
def test_damaged_downloads_are_not_kept(internet, damaged):
    files, _ = internet
    files[damaged] = files[damaged][:-1]
    with pytest.raises(GeoreferencingError, match="incomplete or damaged"):
        runtime.install()
    assert not runtime.is_installed()


def test_using_the_network_without_the_download(internet):
    with pytest.raises(GeoreferencingError, match="not been downloaded yet"):
        runtime.load_network()


@pytest.fixture
def onnxruntime(internet, monkeypatch):
    """Takes the place of ONNX Runtime and the network, which gives wrong results on graphics cards."""

    class Network:
        def __init__(self, _folder, providers):
            time.sleep(0.1)
            self.device = providers[0]

        def check(self):
            if self.device != "CPUExecutionProvider":
                raise RuntimeError("wrong results")

    runtime.install()
    providers = [*runtime.GPU_PROVIDERS, "CPUExecutionProvider"]
    module = SimpleNamespace(__version__="1.20.1", get_available_providers=lambda: providers)
    monkeypatch.setattr(runtime, "is_installed", lambda: True)
    monkeypatch.setattr(runtime, "Network", Network)
    monkeypatch.setitem(sys.modules, "onnxruntime", module)


def test_graphics_card_that_gives_wrong_results(onnxruntime, caplog):
    assert runtime.load_network(use_gpu=True).device == "CPUExecutionProvider"
    assert "wrong results" in caplog.text


def test_two_windows_share_the_network(onnxruntime):
    with ThreadPoolExecutor() as threads:
        first, second = threads.map(runtime.load_network, [False, False])
    assert first is second
