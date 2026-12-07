"""Build a TensorRT engine for release (runs on the build machine, not the device).

The engine is "version compatible": the device runs it with TensorRT's lean runtime
(about 180 MB) instead of the full library (3 GB), which is only needed to build.
EXCLUDE_LEAN_RUNTIME keeps the runtime out of the engine file itself, since every
device image already has it.

TensorRT 11 has no FP16 flag: precision comes from the model, so pass an FP16 ONNX
(exported with half=True). Engines still depend on the GPU's compute capability,
so build on the same kind of GPU as the devices (here: another Orin, SM 8.7).

Run with JetPack's full TensorRT, outside the week 1 venv:
    /usr/bin/python3 build_engine.py build/yolo11n.onnx build/yolo11n.engine
Writes the engine and a .json beside it (checksum, TensorRT version, board); for a
release, name the engine model.engine so the .json is model.json (release/build.sh).
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import tensorrt as trt


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("engine")
    p.add_argument("--no-version-compatible", action="store_true",
                   help="plain engine for the full runtime (for comparison only)")
    p.add_argument("--workspace-mb", type=int, default=1024)
    p.add_argument("--model-version", default="dev", help="recorded in the engine's .json")
    args = p.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(args.onnx):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mb << 20)
    vc = not args.no_version_compatible
    if vc:
        config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)
        config.set_flag(trt.BuilderFlag.EXCLUDE_LEAN_RUNTIME)

    t0 = time.time()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise SystemExit("engine build failed")
    Path(args.engine).write_bytes(bytes(plan))
    took = time.time() - t0

    io = []
    for i in range(network.num_inputs):
        t = network.get_input(i)
        io.append({"name": t.name, "mode": "input", "shape": list(t.shape), "dtype": str(t.dtype)})
    for i in range(network.num_outputs):
        t = network.get_output(i)
        io.append({"name": t.name, "mode": "output", "shape": list(t.shape), "dtype": str(t.dtype)})
    try:
        board = Path("/proc/device-tree/model").read_text().strip("\x00")
    except OSError:
        board = platform.machine()
    info = {
        "model_version": args.model_version,
        "engine_sha256": sha256(args.engine),
        "engine_bytes": Path(args.engine).stat().st_size,
        "onnx_sha256": sha256(args.onnx),
        "tensorrt_builder": trt.__version__,
        "version_compatible": vc,
        "lean_runtime_excluded": vc,
        "built_on": board,
        "build_seconds": round(took, 1),
        "io": io,
    }
    Path(args.engine).with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
