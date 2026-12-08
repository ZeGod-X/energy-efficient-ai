"""Reproducibly benchmark the saved CIFAR-10 teacher and student on CPU."""

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def evaluate(model, forward, dataset_root, size, classes, artifact_bytes, threads):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.CIFAR10(
        root=str(dataset_root), train=False, download=False, transform=transform
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    model.eval().cpu()
    confusion = torch.zeros((len(classes), len(classes)), dtype=torch.int64)
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = forward(model, images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.numel()
            indices = labels * len(classes) + predictions
            confusion += torch.bincount(
                indices, minlength=len(classes) ** 2
            ).reshape(len(classes), len(classes))

    sample, _ = next(iter(loader))
    sample = sample[:1]
    with torch.inference_mode():
        for _ in range(10):
            forward(model, sample)
        timings = []
        for _ in range(100):
            started = time.perf_counter()
            forward(model, sample)
            timings.append((time.perf_counter() - started) * 1000)

    class_accuracy = {}
    for index, name in enumerate(classes):
        class_total = confusion[index].sum().item()
        class_accuracy[name] = (
            confusion[index, index].item() / class_total if class_total else None
        )
    return {
        "device": "cpu",
        "input_size": [size, size],
        "test_images": total,
        "correct": correct,
        "test_accuracy": correct / total,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "artifact_size_bytes": artifact_bytes,
        "artifact_size_mib": artifact_bytes / (1024 * 1024),
        "latency_ms_batch1_mean": statistics.mean(timings),
        "latency_ms_batch1_median": statistics.median(timings),
        "torch_threads": threads,
        "per_class_accuracy": class_accuracy,
        "confusion_matrix": confusion.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_root = root / "data"
    test_batch = data_root / "cifar-10-batches-py" / "test_batch"
    if not test_batch.is_file():
        parser.error(f"Local CIFAR-10 test batch not found: {test_batch}; no download attempted.")

    classes = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
    torch.set_num_threads(max(1, torch.get_num_threads()))
    threads = torch.get_num_threads()
    sys.path.insert(0, str(root / "src"))
    from student_model import build_student
    from transformers import AutoModelForImageClassification

    teacher_dir = root / "models" / "teacher"
    teacher_file = teacher_dir / "model.safetensors"
    student_file = root / "models" / "student_mobilenet_v2" / "ce_checkpoint.pt"
    for path in (teacher_file, student_file):
        if not path.is_file():
            parser.error(f"Required local model artifact not found: {path}")

    print("Loading local ResNet-18 teacher", flush=True)
    teacher = AutoModelForImageClassification.from_pretrained(
        str(teacher_dir), local_files_only=True
    ).cpu().eval()

    print("Loading local MobileNetV2 student", flush=True)
    bundle = torch.load(student_file, map_location="cpu", weights_only=True)
    student = build_student()
    student.load_state_dict(bundle["state_dict"])
    student.cpu().eval()

    teacher_forward = lambda model, images: model(pixel_values=images).logits
    student_forward = lambda model, images: model(images)
    print("Evaluating both models on the same 10,000 CIFAR-10 test images", flush=True)
    teacher_result = evaluate(
        teacher, teacher_forward, data_root, 224, classes,
        teacher_file.stat().st_size, threads,
    )
    student_result = evaluate(
        student, student_forward, data_root, 96, classes,
        student_file.stat().st_size, threads,
    )

    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "CIFAR-10 official test split",
        "classes": classes,
        "test_images": 10000,
        "preprocessing": {
            "resize": "square to each model input size",
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
            "downloaded_during_run": False,
        },
        "method": {
            "runtime": f"PyTorch {torch.__version__}",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "warmup_iterations": 10,
            "timed_batch1_iterations": 100,
            "accuracy_batch_size": 128,
            "latency_note": "CPU PyTorch only; browser ONNX/WASM latency is a separate measure.",
        },
        "energy": {
            "status": "not_measured",
            "value_wh": None,
            "reason": "No compatible hardware energy sensor or meter was available to this run.",
        },
        "memory": {
            "status": "not_reported_per_model",
            "reason": "Both checkpoints were loaded in one process; their RSS values are not comparable per model.",
        },
        "models": {"teacher_resnet18": teacher_result, "student_mobilenetv2_ce": student_result},
    }
    resource_path = root / "vercel-site" / "results" / "resource_measurement.json"
    if resource_path.is_file():
        try:
            resource_report = json.loads(resource_path.read_text(encoding="utf-8"))
            resource_models = resource_report.get("models", {})
            memory_models = {}
            energy_models = {}
            for key in ("teacher_resnet18", "student_mobilenetv2_ce"):
                measurement = resource_models.get(key, {})
                if measurement.get("status") != "measured":
                    continue
                memory = measurement.get("memory", {})
                if "peak_working_set_mib" in memory:
                    result["models"][key]["peak_working_set_mib"] = memory["peak_working_set_mib"]
                    result["models"][key]["uss_increase_over_runtime_baseline_mib"] = memory.get(
                        "uss_increase_over_runtime_baseline_mib"
                    )
                    memory_models[key] = {
                        "peak_working_set_mib": memory["peak_working_set_mib"],
                        "uss_increase_over_runtime_baseline_mib": memory.get(
                            "uss_increase_over_runtime_baseline_mib"
                        ),
                    }
                energy = measurement.get("energy", {})
                if energy.get("status") == "measured":
                    energy_models[key] = energy
            if memory_models:
                result["memory"] = {
                    "status": "measured_in_isolated_processes",
                    "method": resource_report.get("method"),
                    "models": memory_models,
                }
            if energy_models:
                result["energy"] = {
                    "status": "measured" if len(energy_models) == 2 else "partially_measured",
                    "models": energy_models,
                }
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    output = args.output.resolve() if args.output else root / "results" / "model_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(output),
        "teacher_accuracy": teacher_result["test_accuracy"],
        "student_accuracy": student_result["test_accuracy"],
        "energy": result["energy"]["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
