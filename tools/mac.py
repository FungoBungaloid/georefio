# ruff: noqa
"""Temporary: finds out why QGIS 3.44 crashes at its end on macOS, and why matching is slow there."""

import glob
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")


def reports(folder):
    for name in sorted(glob.glob(folder + "/*.ips")):
        with open(name) as file:
            _, body = file.read().split("\n", 1)
        report = json.loads(body)
        print("=====", os.path.basename(name), report.get("exception"), report.get("termination"), flush=True)
        for thread in report["threads"]:
            if thread.get("triggered"):
                print("thread", thread.get("name"), thread.get("queue"))
                for frame in thread["frames"][:40]:
                    image = report["usedImages"][frame["imageIndex"]]
                    print(
                        "   ",
                        image.get("name"),
                        frame.get("symbol"),
                        "+",
                        frame.get("symbolLocation"),
                        hex(frame["imageOffset"]),
                    )


def load():
    from qgis.core import QgsApplication

    application = QgsApplication([], False)
    application.initQgis()
    from magic_georeferencer.core import runtime

    runtime.home = lambda: Path("tests/.model").resolve()
    runtime.install()
    return application, runtime.load_network()


def sessions(folder, names, **settings):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = options.enable_mem_pattern = settings.pop("arena", False)
    options.enable_profiling = settings.pop("profile", False)
    options.intra_op_num_threads = settings.pop("threads", 0)
    providers = settings.pop("providers", ["CPUExecutionProvider"])
    for key, value in settings.items():
        options.add_session_config_entry(key.replace("__", "."), str(value))
    return [onnxruntime.InferenceSession(str(folder / name), options, providers=providers) for name in names]


def measure():
    import numpy as np

    application, network = load()
    import onnxruntime

    from magic_georeferencer.core import runtime
    from magic_georeferencer.matchanything.network import GRAPHS, Network

    folder = runtime.home() / "model"
    print(
        "ONNX Runtime",
        onnxruntime.__version__,
        onnxruntime.get_available_providers(),
        platform.platform(),
        os.cpu_count(),
        "cores",
        flush=True,
    )
    a = np.random.default_rng(0).random((3000, 3000), np.float32)
    a @ a
    start = time.perf_counter()
    a @ a
    print(
        f"NumPy multiplies matrices with {2 * 3000**3 / (time.perf_counter() - start) / 1e9:.0f} billion operations per second",
        flush=True,
    )
    b = np.empty(0)
    start = time.perf_counter()
    for _ in range(10):
        b = np.ones(200_000_000 // 4, np.float32)
    del b
    print(f"filling 200 MB of new memory takes {(time.perf_counter() - start) * 100:.0f} ms", flush=True)

    rng = np.random.default_rng(1)
    picture = np.full((1000, 1000), 255, np.uint8)
    for x, y, w, h, gray in rng.integers((0, 0, 8, 8, 0), (960, 960, 90, 90, 255), (900, 5)):
        picture[y : y + h, x : x + w] = gray
    first, second = picture[:832, :832], picture[40:872, 60:892]

    def times(label, network, repeat=2):
        try:
            for _ in range(repeat):
                t = [time.perf_counter()]
                one = network.features(first)
                t.append(time.perf_counter())
                two = network.features(second)
                t.append(time.perf_counter())
                network.match(one, two, precise=False)
                t.append(time.perf_counter())
                matches = network.match(one, two)
                t.append(time.perf_counter())
            seconds = np.diff(t)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
            print(
                f"{label:44} features {seconds[0]:6.2f} {seconds[1]:6.2f}   coarse {seconds[2]:6.2f}   all of match {seconds[3]:6.2f}   {len(matches.score)} matches, peak {peak:.1f} GB",
                flush=True,
            )
        except Exception as error:
            print(label, "failed:", str(error)[:300], flush=True)

    def variant(label, **settings):
        network = Network.__new__(Network)
        network._backbone, network._coarse, network._fine = sessions(folder, GRAPHS, **settings)
        times(label, network)

    times("as in the plugin", network)
    variant("with arena", arena=True)
    for threads in 1, 2, 3, 4:
        variant(f"{threads} threads", threads=threads)
    variant("no spinning", session__intra_op__allow_spinning=0)
    variant("3 threads, no spinning, arena", threads=3, arena=True, session__intra_op__allow_spinning=0)
    variant("fast math", mlas__enable_gemm_fastmath_arm64_bfloat16=1)

    network = Network.__new__(Network)
    network._backbone, network._coarse, network._fine = profiled = sessions(folder, GRAPHS, profile=True)
    times("profiled", network, 1)
    for name, session in zip(GRAPHS, profiled):
        with open(session.end_profiling()) as file:
            events = json.load(file)
        totals = {}
        for event in events:
            if event.get("cat") == "Node" and event["name"].endswith("_kernel_time"):
                key = event["args"].get("op_name")
                n, d = totals.get(key, (0, 0))
                totals[key] = n + 1, d + event["dur"]
        print(
            name,
            ", ".join(
                f"{key} x{n}: {d / 1e6:.2f} s"
                for key, (n, d) in sorted(totals.items(), key=lambda item: -item[1][1])[:12]
            ),
            flush=True,
        )
        slow = sorted(
            (e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")),
            key=lambda e: -e["dur"],
        )[:8]
        for e in slow:
            print("   ", e["name"], f"{e['dur'] / 1e6:.3f} s", e["args"].get("input_type_shape"), flush=True)
    if "CoreMLExecutionProvider" in onnxruntime.get_available_providers():
        for units in "ALL", "CPUAndGPU":
            variant(
                f"Core ML, {units}",
                providers=[
                    (
                        "CoreMLExecutionProvider",
                        {"ModelFormat": "MLProgram", "MLComputeUnits": units, "RequireStaticInputShapes": "0"},
                    ),
                    "CPUExecutionProvider",
                ],
            )


if __name__ == "__main__":
    if sys.argv[1] == "reports":
        reports(sys.argv[2])
    elif sys.argv[1] == "load":
        application, network = load()
        application.exitQgis()
    else:
        measure()
