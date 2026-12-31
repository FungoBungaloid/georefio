"""The MatchAnything-ELoFTR image matching network, run with ONNX Runtime.

The three ``.onnx`` files next to this module describe the network without its
weights; ``tools/build_graphs.py`` documents how they were made. Loading needs a
directory that holds copies of them together with the official weights file, see
``core/runtime.py``.
"""

import ctypes
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

GRAPHS = ("backbone.onnx", "coarse.onnx", "fine.onnx")
GRAPH_DIR = Path(__file__).parent
STRIDE = 32  # image sides must be multiples of this
CELL = 8  # the coarse stage matches cells of 8 x 8 pixels


class Features(NamedTuple):
    """What the network needs to know about one image. Reuse it to match the image repeatedly."""

    coarse: np.ndarray
    quarter: np.ndarray
    half: np.ndarray


class Matches(NamedTuple):
    """Corresponding points in pixels; (0, 0) is the outer corner of the top left pixel."""

    first: np.ndarray  # [n, 2] x, y in the first image
    second: np.ndarray  # [n, 2] x, y in the second image
    score: np.ndarray  # [n] confidence, 0-1


class Network:
    """Finds corresponding points in two images of the same place."""

    def __init__(self, model_dir: Path, providers: Sequence[str] = ("CPUExecutionProvider",)):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3  # errors only
        # Without the arena, memory goes back to the system after each run instead of
        # staying reserved (more than a gigabyte) for as long as QGIS is open.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        if sys.platform == "darwin":
            options.intra_op_num_threads = _fast_cores()
        self._backbone, self._coarse, self._fine = (
            onnxruntime.InferenceSession(str(Path(model_dir) / name), options, providers=list(providers))
            for name in GRAPHS
        )

    @property
    def device(self) -> str:
        return self._backbone.get_providers()[0].replace("ExecutionProvider", "")

    def features(self, gray: np.ndarray) -> Features:
        """Analyse a uint8 image [h, w] whose sides are multiples of STRIDE."""
        return Features(*self._backbone.run(["c", "f4", "f2"], {"image": gray}))

    def match(self, first: Features, second: Features, min_score: float = 0.1, precise: bool = True) -> Matches:
        """Match two images. Without `precise`, positions are only good to about 8 pixels, but that is much faster."""
        cells1, cells2, score, attended1, attended2 = self._coarse.run(
            ["cells0", "cells1", "scores", "attended0", "attended1"],
            {"c0": first.coarse, "c1": second.coarse, "min_score": np.array(min_score, np.float32)},
        )
        if not precise or len(score) == 0:
            return Matches(_cell_positions(cells1, first), _cell_positions(cells2, second), score)
        points1, points2 = self._fine.run(
            ["keypoints0", "keypoints1"],
            {
                "attended0": attended1,
                "f4_0": first.quarter,
                "f2_0": first.half,
                "cells0": cells1,
                "attended1": attended2,
                "f4_1": second.quarter,
                "f2_1": second.half,
                "cells1": cells2,
            },
        )
        return Matches(points1.astype(float), points2.astype(float), score)

    def check(self) -> None:
        """Raise an error if the network does not find a known shift in a random drawing."""
        drawing = np.full((288, 288), 255, np.uint8)
        for x, y, w, h, gray in np.random.default_rng(0).integers((0, 0, 8, 8, 0), (270, 270, 60, 60, 255), (60, 5)):
            drawing[y : y + h, x : x + w] = gray
        matches = self.match(self.features(drawing[:256, :256]), self.features(drawing[16:272, 24:280]))
        error = np.abs(matches.first - matches.second - (24, 16)).max(axis=1)
        if (error < 1).sum() < 100:
            raise RuntimeError("The matching network gives wrong results on this computer.")


def _fast_cores() -> int:
    """The number of fast cores of a Mac. ONNX Runtime would just take half of all cores."""
    count, size, nothing = ctypes.c_int(0), ctypes.c_size_t(4), ctypes.c_size_t(0)
    for name in b"hw.perflevel0.physicalcpu", b"hw.physicalcpu":  # Intel processors only know the second one
        if ctypes.CDLL(None).sysctlbyname(name, ctypes.byref(count), ctypes.byref(size), None, nothing) == 0:
            break
    return count.value


def _cell_positions(cells: np.ndarray, features: Features) -> np.ndarray:
    rows, columns = np.divmod(cells, features.coarse.shape[3])
    return np.stack([columns, rows], axis=1) * float(CELL)
