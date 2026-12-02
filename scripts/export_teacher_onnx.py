"""Export the saved ResNet-18 teacher for browser-side ONNX inference."""

import json
import argparse
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForImageClassification


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


class LogitsOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model(pixel_values=pixel_values).logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-adapted", action="store_true",
                        help="Export models/ camera_adapted/teacher_camera instead of the base teacher")
    args = parser.parse_args()
    source = ROOT / "models" / "teacher"
    if args.camera_adapted:
        source = ROOT / "models" / "camera_adapted" / "teacher_camera"
    # Keep the browser-ready artifacts in the single canonical Vercel folder.
    output_dir = ROOT / "vercel-site" / "model"
    output_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageClassification.from_pretrained(
        str(source), local_files_only=True
    ).cpu().eval()
    wrapper = LogitsOnly(model).eval()
    destination = output_dir / "resnet18_teacher.onnx"
    example = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(
        wrapper, (example,), str(destination),
        input_names=["pixel_values"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )
    camera_validation_accuracy = None
    metrics_path = ROOT / "models" / "camera_adapted" / "teacher_camera_metrics.json"
    if args.camera_adapted and metrics_path.is_file():
        camera_validation_accuracy = json.loads(metrics_path.read_text(encoding="utf-8")).get(
            "best_camera_validation_accuracy"
        )
    benchmark = {}
    comparison_path = ROOT / "results" / "model_comparison.json"
    if not args.camera_adapted and comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        benchmark = comparison.get("models", {}).get("teacher_resnet18", {})
    manifest = {
        "model": destination.name,
        "architecture": "transformers.ResNetForImageClassification",
        "inputName": "pixel_values", "outputName": "logits",
        "inputShape": [1, 3, 224, 224], "inputSize": 224,
        "classes": CLASSES,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "benchmark": {
            "cifar10Accuracy": benchmark.get("test_accuracy"),
            "parameters": benchmark.get("parameters"),
            "sizeMiB": benchmark.get("artifact_size_mib"),
            "cpuLatencyMs": benchmark.get("latency_ms_batch1_mean"),
            "cpuLatencyMedianMs": benchmark.get("latency_ms_batch1_median"),
        } if benchmark else None,
        "cameraValidationAccuracy": camera_validation_accuracy,
    }
    (output_dir / "teacher_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Teacher ONNX model exported: {destination}")
    print(f"Manifest written: {output_dir / 'teacher_manifest.json'}")


if __name__ == "__main__":
    main()
