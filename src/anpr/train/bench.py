"""Measure speed and the accuracy cost of lower precision, on this machine's GPU.

Numbers describe the GPU they ran on, which is recorded with them. They are
not Orin measurements: what transfers is the method, the relative cost of each
precision, and the accuracy budget (at most 1 point lost).

Every step is independent: one that fails is recorded as an error, not hidden.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import traceback
from pathlib import Path

import torch

from anpr.data.ocr_input import INPUT_HEIGHT, INPUT_WIDTH
from anpr.models import STEPS, PlateRecognizer
from anpr.postprocess.text import ALPHABET
from anpr.train.detector import data_yaml
from anpr.train.ocr import encode_rows, greedy_texts, read_folder


def timed(run, count: int, batch: int, warmup: int = 20) -> dict:
    """Latency of ``run()`` in ms, with the GPU synchronised around every call."""
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(count):
        started = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    mean = statistics.fmean(times)
    return {
        "batch": batch,
        "runs": count,
        "mean_ms": round(mean, 3),
        "p50_ms": round(times[len(times) // 2], 3),
        "p99_ms": round(times[min(len(times) - 1, int(len(times) * 0.99))], 3),
        "per_second": round(1000 * batch / mean, 1),
    }


def build_engine(onnx: Path, max_batch: int = 32, fp16: bool = True, strongly_typed: bool = False):
    """Build a TensorRT engine from the OCR ONNX file; return ``run(images)``.

    ``strongly_typed`` takes the precision from the ONNX file itself (export it
    in FP16): newer TensorRT has dropped the FP16 builder flag for this.
    """
    import tensorrt as trt  # pylint: disable=import-error,import-outside-toplevel

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 0
    for name in ("EXPLICIT_BATCH", "STRONGLY_TYPED" if strongly_typed else ""):
        flag = getattr(trt.NetworkDefinitionCreationFlag, name, None) if name else None
        if flag is not None:
            flags |= 1 << int(flag)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx.read_bytes()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if fp16 and not strongly_typed:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    shape = (1, INPUT_HEIGHT, INPUT_WIDTH)
    profile.set_shape("image", (1, *shape), (8, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    runtime = trt.Runtime(logger)
    blob = builder.build_serialized_network(network, config)
    engine = runtime.deserialize_cuda_engine(blob)
    context = engine.create_execution_context()

    dtype = torch.float16 if strongly_typed else torch.float32

    def run(images: torch.Tensor, _keep=(engine, runtime)) -> torch.Tensor:
        images = images.to(dtype).contiguous()
        context.set_input_shape("image", tuple(images.shape))
        output = torch.empty(
            (images.shape[0], STEPS, len(ALPHABET) + 1), device="cuda", dtype=dtype
        )
        context.set_tensor_address("image", images.data_ptr())
        context.set_tensor_address("logits", output.data_ptr())
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        torch.cuda.synchronize()
        return output.float()

    return run


def export_half_onnx(model: torch.nn.Module, path: Path) -> Path:
    """Export an FP16 copy of the recognizer, for a strongly typed engine."""
    dummy = torch.zeros(1, 1, INPUT_HEIGHT, INPUT_WIDTH, device="cuda", dtype=torch.float16)
    options = {
        "input_names": ["image"],
        "output_names": ["logits"],
        "opset_version": 17,
        "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
    }
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **options)
    except TypeError:  # older PyTorch has no ``dynamo`` argument
        torch.onnx.export(model, dummy, str(path), **options)
    return path


@torch.no_grad()
def bench_ocr(folder: Path, bundle: Path, count: int) -> dict:
    """Speed and exact match of the recognizer at FP32, FP16 and TensorRT FP16."""
    state = torch.load(folder / "best.pt", map_location="cuda")
    model = PlateRecognizer(width=state["width"]).cuda().eval()
    model.load_state_dict(state["model"])
    half = PlateRecognizer(width=state["width"]).cuda().eval()
    half.load_state_dict(state["model"])
    half = half.half()
    runs = {"pytorch_fp32": model, "pytorch_fp16": lambda x: half(x.half()).float()}
    results: dict = {}
    try:
        import tensorrt as trt  # pylint: disable=import-error,import-outside-toplevel

        if hasattr(trt.BuilderFlag, "FP16"):
            runs["tensorrt_fp16"] = build_engine(folder / "ocr.onnx")
        else:
            onnx = export_half_onnx(half, folder / "ocr_fp16.onnx")
            runs["tensorrt_fp16"] = build_engine(onnx, strongly_typed=True)
    except Exception as error:  # pylint: disable=broad-except
        results["tensorrt_fp16"] = {"error": f"{type(error).__name__}: {error}"}
    rows = read_folder(bundle / "ocr" / "ccpd_val") + read_folder(bundle / "ocr" / "synth_val")
    rows = rows[:: max(1, len(rows) // 2000)]
    images = encode_rows(rows)
    for name, run in runs.items():
        texts: list[str] = []
        for start in range(0, len(rows), 32):
            texts += greedy_texts(run(images[start : start + 32].cuda().float() / 255.0))
        entry = {
            "exact_match": sum(t == r["text"] for t, r in zip(texts, rows, strict=True))
            / len(rows),
            "plates_scored": len(rows),
            "speed": [],
        }
        for batch in (1, 8):
            sample = torch.rand(batch, 1, INPUT_HEIGHT, INPUT_WIDTH, device="cuda")
            entry["speed"].append(timed(lambda r=run, s=sample: r(s), count, batch))
        results[name] = entry
    return results


def bench_detector(weights: Path, bundle: Path, out: Path, int8: bool) -> dict:
    """Speed and test AP of the detector as PyTorch and TensorRT engines."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    data = str(data_yaml(bundle, out))
    variants = {"pytorch_fp32": None, "tensorrt_fp16": {"half": True}}
    if int8:
        variants["tensorrt_int8"] = {"int8": True, "data": data}
    results: dict = {}
    for name, options in variants.items():
        try:
            path = str(weights)
            if options is not None:
                copy = out / f"{name}.pt"  # exports land next to the weights
                copy.write_bytes(weights.read_bytes())
                path = YOLO(str(copy)).export(format="engine", imgsz=640, device=0, **options)
            metrics = YOLO(path, task="pose").val(
                data=data,
                split="test",
                imgsz=640,
                batch=1,
                device=0,
                plots=False,
                verbose=False,
                project=str(out),
                name=name,
                exist_ok=True,
            )
            results[name] = {
                "box_ap50": float(metrics.box.map50),
                "box_ap50_95": float(metrics.box.map),
                "corner_ap50_95": float(metrics.pose.map),
                "ms_per_image": {k: round(v, 3) for k, v in metrics.speed.items()},
            }
        except Exception as error:  # pylint: disable=broad-except
            traceback.print_exc()
            results[name] = {"error": f"{type(error).__name__}: {error}"}
    return results


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, required=True, help="OCR run folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "note": "measured on this GPU, not on an Orin",
    }
    for name, run in (
        ("ocr", lambda: bench_ocr(args.ocr, args.bundle, args.count)),
        ("detector", lambda: bench_detector(args.detector, args.bundle, out, args.int8)),
    ):
        try:
            results[name] = run()
        except Exception as error:  # pylint: disable=broad-except
            traceback.print_exc()
            results[name] = {"error": f"{type(error).__name__}: {error}"}
        (out / "bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
