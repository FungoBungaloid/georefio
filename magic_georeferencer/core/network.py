"""The network that describes what can be seen in a picture, run with ONNX Runtime.

It is the first stage of MatchAnything-ELoFTR, which has learned to recognize the same place in very different
pictures. The other stages would pair single points of two pictures; ``correlation.py`` does without them.

``network.onnx`` describes the network without its weights, see ``tools/build_graph.py``. To load it, there has to be a
copy of it in the same folder as the official file with the weights, see ``runtime.py``.
"""

import ctypes
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .correlation import distinctive, shift_parts

GRAPH = Path(__file__).with_name("network.onnx")
CELL = 8  # pixels along each side of what is described as a whole


class Network:
    """Describes the cells of a picture by vectors, which are similar for cells that show similar things."""

    def __init__(self, folder: Path, providers: Sequence[str] = ("CPUExecutionProvider",)):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3  # errors only
        # Without the arena, memory goes back to the system after each run instead of
        # staying reserved (up to a gigabyte) for as long as QGIS is open.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        if sys.platform == "darwin":
            options.intra_op_num_threads = _fast_cores()
        self._session = onnxruntime.InferenceSession(str(folder / GRAPH.name), options, providers=list(providers))

    @property
    def device(self) -> str:
        return self._session.get_providers()[0].replace("ExecutionProvider", "")

    def describe(self, gray: np.ndarray) -> np.ndarray:
        """Vectors [256, rows, columns] for the cells of a uint8 picture whose sides are multiples of CELL."""
        return self._session.run(None, {"image": gray})[0][0]

    def check(self) -> None:
        """Raise an error if a known shift of a random drawing is not found."""
        drawing = np.full((288, 288), 255, np.uint8)
        for x, y, w, h, gray in np.random.default_rng(0).integers((0, 0, 8, 8, 0), (270, 270, 60, 60, 255), (60, 5)):
            drawing[y : y + h, x : x + w] = gray
        everywhere = np.ones((32, 32), bool)
        first, second = (
            distinctive(self.describe(part), everywhere) for part in (drawing[:256, :256], drawing[16:272, 24:280])
        )
        centres, shifted, _ = shift_parts(first, everywhere, second, 4)
        error = np.abs(shifted * CELL - centres * CELL + (24, 16)).max(axis=1)
        if not (error < 1).mean() > 0.9:
            raise RuntimeError("The matching network gives wrong results on this computer.")


def _fast_cores() -> int:
    """The number of fast cores of a Mac. ONNX Runtime would just take half of all cores."""
    count, size, nothing = ctypes.c_int(0), ctypes.c_size_t(4), ctypes.c_size_t(0)
    for name in b"hw.perflevel0.physicalcpu", b"hw.physicalcpu":  # Intel processors only know the second one
        if ctypes.CDLL(None).sysctlbyname(name, ctypes.byref(count), ctypes.byref(size), None, nothing) == 0:
            break
    return count.value
