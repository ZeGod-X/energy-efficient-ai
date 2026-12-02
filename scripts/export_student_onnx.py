r"""Export the trained MobileNetV2 student to ONNX for browser-side inference.

Usage from the project root:
  .\venv\Scripts\python.exe -m pip install onnx onnxscript
  .\venv\Scripts\python.exe .\scripts\export_student_onnx.py --checkpoint ce
"""

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=("ce", "distill", "camera"), default="ce")
    args = parser.parse_args()
    if args.checkpoint == "camera":
        source = ROOT / "models" / "camera_adapted" / "student_camera.pt"
    else:
        source = ROOT / "models" / "student_mobilenet_v2" / f"{args.checkpoint}_checkpoint.pt"
    if not source.is_file():
        parser.error(f"Student checkpoint not found: {source}")

    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from student_model import build_student

    bundle = torch.load(source, map_location="cpu", weights_only=True)
    metadata = bundle["metadata"]
    model = build_student()
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    evaluation = {}
    if args.checkpoint == "ce":
        comparison_path = ROOT / "results" / "model_comparison.json"
        evaluation_path = ROOT / "models" / "student_mobilenet_v2" / "ce_evaluation.json"
        if comparison_path.is_file():
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            evaluation = comparison.get("models", {}).get("student_mobilenetv2_ce", {})
        elif evaluation_path.is_file():
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))

    # Keep the browser-ready artifacts in the single canonical Vercel folder.
    output_dir = ROOT / "vercel-site" / "model"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / "mobilenet_v2.onnx"
    example = torch.zeros(1, 3, 96, 96)
    torch.onnx.export(
        model,
        (example,),
        str(output),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    manifest = {
        "model": output.name,
        "checkpoint": source.name,
        "mode": metadata.get("mode", args.checkpoint),
        "architecture": metadata.get("architecture", "torchvision.mobilenet_v2"),
        "inputName": "input",
        "outputName": "logits",
        "inputShape": [1, 3, 96, 96],
        "layout": "NCHW",
        "inputSize": 96,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "classes": metadata.get("class_names", [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ]),
        "cameraValidationAccuracy": metadata.get("camera_validation_accuracy"),
        "benchmark": {
            "cifar10Accuracy": evaluation.get("test_accuracy"),
            "parameters": evaluation.get("parameters"),
            "sizeMiB": evaluation.get("artifact_size_mib", evaluation.get("checkpoint_size_mb")),
            "cpuLatencyMs": evaluation.get("latency_ms_batch1_mean", evaluation.get("mean_latency_ms_batch1")),
            "cpuLatencyMedianMs": evaluation.get("latency_ms_batch1_median", evaluation.get("p50_latency_ms_batch1")),
        } if evaluation else None,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ONNX model exported: {output}")
    print(f"Browser manifest written: {output_dir / 'manifest.json'}")
    print("The ONNX model can be run in the Vercel UI with ONNX Runtime Web.")


if __name__ == "__main__":
    main()
