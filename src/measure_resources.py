"""Measure per-model inference memory in isolated processes and available energy.

This resource-only benchmark uses deterministic synthetic inputs. It does not
evaluate classification accuracy or download data. Run from the project root:

    .venv/Scripts/python.exe src/measure_resources.py
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_SPECS = {
    "teacher_resnet18": {"size": 224, "kind": "teacher"},
    "student_mobilenetv2_ce": {"size": 96, "kind": "student"},
}


def _rapl_package_counters():
    """Return readable Linux powercap CPU package energy counters, if exposed."""
    if not sys.platform.startswith("linux"):
        return [], "Linux powercap RAPL counters are not exposed on this platform."
    base = Path("/sys/class/powercap")
    counters = []
    for energy_file in base.rglob("energy_uj"):
        try:
            name_file = energy_file.parent / "name"
            name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else ""
            if name.lower().startswith("package"):
                maximum_file = energy_file.parent / "max_energy_range_uj"
                maximum = int(maximum_file.read_text(encoding="utf-8").strip())
                counters.append((energy_file, maximum, name))
        except (OSError, ValueError):
            continue
    if counters:
        return counters, None
    return [], "No readable CPU package energy counter was found under /sys/class/powercap."


def _read_rapl(counters):
    readings = []
    for energy_file, maximum, name in counters:
        readings.append((int(energy_file.read_text(encoding="utf-8").strip()), maximum, name))
    return readings


def _worker(model_key, inference_runs, threads):
    import gc

    import psutil
    import torch

    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key: {model_key}")
    torch.set_num_threads(threads)
    spec = MODEL_SPECS[model_key]
    device = torch.device("cpu")
    process = psutil.Process(os.getpid())
    rapl, rapl_note = _rapl_package_counters()

    # Capture a per-process baseline after the shared inference runtime is loaded.
    gc.collect()
    baseline = process.memory_full_info()

    if spec["kind"] == "teacher":
        from transformers import AutoModelForImageClassification

        model = AutoModelForImageClassification.from_pretrained(
            str(ROOT / "models" / "teacher"), local_files_only=True
        ).to(device).eval()
        forward = lambda batch: model(pixel_values=batch).logits
        artifact = ROOT / "models" / "teacher" / "model.safetensors"
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from student_model import build_student

        artifact = ROOT / "models" / "student_mobilenet_v2" / "ce_checkpoint.pt"
        checkpoint = torch.load(artifact, map_location="cpu", weights_only=True)
        model = build_student()
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        forward = lambda batch: model(batch)

    input_tensor = torch.zeros((1, 3, spec["size"], spec["size"]), dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(10):
            forward(input_tensor)

        before_energy = _read_rapl(rapl) if rapl else []
        started = time.perf_counter()
        for _ in range(inference_runs):
            forward(input_tensor)
        elapsed_seconds = time.perf_counter() - started
        after_energy = _read_rapl(rapl) if rapl else []

    gc.collect()
    current = process.memory_full_info()
    peak = process.memory_info()
    mib = 1024 * 1024
    energy = {"status": "not_measured", "scope": None, "inference_runs": inference_runs}
    if before_energy and after_energy:
        total_uj = 0
        for (before, maximum, _), (after, _, _) in zip(before_energy, after_energy):
            total_uj += (after - before) % maximum
        energy = {
            "status": "measured",
            "scope": "CPU package energy (RAPL); excludes display and other system power",
            "energy_joules": total_uj / 1_000_000,
            "energy_millijoules_per_inference": total_uj / inference_runs / 1000,
            "inference_runs": inference_runs,
            "sensor_domains": [item[2] for item in before_energy],
            "measurement_window_seconds": elapsed_seconds,
        }

    return {
        "status": "measured",
        "model": model_key,
        "device": "cpu",
        "input_size": [spec["size"], spec["size"]],
        "inference_runs": inference_runs,
        "runtime_threads": threads,
        "memory": {
            "baseline_rss_mib": round(baseline.rss / mib, 2),
            "post_inference_rss_mib": round(current.rss / mib, 2),
            "post_inference_uss_mib": round(getattr(current, "uss", 0) / mib, 2),
            "uss_increase_over_runtime_baseline_mib": round(
                (getattr(current, "uss", current.rss) - getattr(baseline, "uss", baseline.rss)) / mib, 2
            ),
            "peak_working_set_mib": round(getattr(peak, "peak_wset", peak.rss) / mib, 2),
            "method": "One fresh process per model; peak working set is the Windows process peak and includes Python/PyTorch runtime plus model/inference allocations. USS delta is private memory above the post-PyTorch-import baseline.",
        },
        "latency_ms_per_inference": round(elapsed_seconds * 1000 / inference_runs, 3),
        "energy": energy if energy["status"] == "measured" else {
            **energy,
            "reason": rapl_note or "No supported energy sensor was readable.",
        },
        "artifact_size_mib": round(artifact.stat().st_size / mib, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--inference-runs", type=int, default=1000)
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), help="Measure one model; omit to measure both.")
    parser.add_argument("--meter-net-energy-wh", type=float, help="Net energy for this run from a plug-in meter, after subtracting an idle baseline.")
    parser.add_argument("--meter-inference-count", type=int, help="Inference count covered by --meter-net-energy-wh.")
    parser.add_argument("--output", type=Path, default=ROOT / "vercel-site" / "results" / "resource_measurement.json")
    parser.add_argument("--worker", choices=tuple(MODEL_SPECS), help=argparse.SUPPRESS)
    if "--worker" in sys.argv:
        args, _ = parser.parse_known_args()
        print(json.dumps(_worker(args.worker, args.inference_runs, args.threads)))
        return
    args = parser.parse_args()
    if args.threads < 1 or args.inference_runs < 1:
        parser.error("--threads and --inference-runs must be positive")
    if args.meter_net_energy_wh is not None and (
        args.meter_net_energy_wh < 0 or not args.model or not args.meter_inference_count
        or args.meter_inference_count != args.inference_runs
    ):
        parser.error("External energy requires --model, non-negative --meter-net-energy-wh, and --meter-inference-count")
    if args.meter_net_energy_wh is None and args.meter_inference_count is not None:
        parser.error("--meter-inference-count requires --meter-net-energy-wh")

    models = {}
    selected_models = [args.model] if args.model else list(MODEL_SPECS)
    for model_key in selected_models:
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker", model_key,
            "--threads", str(args.threads), "--inference-runs", str(args.inference_runs),
        ]
        print(f"Measuring {model_key} in a fresh process…", flush=True)
        completed = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
        if completed.returncode == 0:
            models[model_key] = json.loads(completed.stdout.strip().splitlines()[-1])
        else:
            models[model_key] = {
                "status": "unavailable",
                "reason": completed.stderr.strip().splitlines()[-1:] or ["Worker failed"],
            }

    if args.model and args.output.is_file():
        try:
            previous = json.loads(args.output.read_text(encoding="utf-8"))
            models = {**previous.get("models", {}), **models}
        except (OSError, json.JSONDecodeError):
            pass

    energy_values = [item.get("energy", {}).get("status") == "measured"
                     for item in models.values() if item.get("status") == "measured"]
    energy_status = (
        "measured" if energy_values and all(energy_values)
        else "partially_measured" if any(energy_values)
        else "not_measured"
    )
    if args.meter_net_energy_wh is not None:
        item = models.get(args.model, {})
        if item.get("status") != "measured":
            parser.error("The selected model did not complete; external energy cannot be attached to its result")
        item["energy"] = {
            "status": "measured",
            "scope": "whole-device wall energy, net of the user's idle-baseline subtraction",
            "source": "external plug-in power meter",
            "energy_wh": args.meter_net_energy_wh,
            "energy_millijoules_per_inference": round(
                args.meter_net_energy_wh * 3_600_000 / args.meter_inference_count, 4
            ),
            "inference_runs": args.meter_inference_count,
        }
        energy_status = "partially_measured_by_external_meter"
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "machine": platform.platform(),
        "method": "Each classifier was loaded and run in its own fresh process with deterministic zero-valued input at its deployed input size. This resource-only test does not measure classification accuracy.",
        "energy_status": energy_status,
        "energy_note": "External-meter values are recorded only when the user supplies a measured net Wh value after idle-baseline subtraction. Hardware counters, when available, report CPU package energy only.",
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.output), "models": models, "energy_status": energy_status}, indent=2))


if __name__ == "__main__":
    main()

