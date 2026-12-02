"""Evaluate a saved MobileNetV2 student on the CIFAR-10 test set."""

import argparse
import json
import time
from pathlib import Path

import psutil
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from student_model import PROJECT_ROOT, STUDENT_PATH, build_student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=("ce", "distill"), required=True)
    args = parser.parse_args()
    checkpoint_path = STUDENT_PATH / f"{args.checkpoint}_checkpoint.pt"
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    size = int(metadata["image_size"])
    transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.CIFAR10(str(PROJECT_ROOT / "data"), train=False,
                               download=False, transform=transform)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    model = build_student().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            correct += (logits.argmax(1).cpu() == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total

    sample, _ = next(iter(loader))
    sample = sample[:1].to(device)
    with torch.inference_mode():
        for _ in range(10):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)

    model_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    result = {
        "checkpoint": checkpoint_path.name,
        "mode": metadata["mode"], "device": str(device),
        "test_accuracy": accuracy, "correct": correct, "total": total,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_size_mb": model_size_mb,
        "mean_latency_ms_batch1": sum(timings) / len(timings),
        "p50_latency_ms_batch1": sorted(timings)[len(timings) // 2],
        "process_ram_mb_after_eval": psutil.Process().memory_info().rss / (1024 * 1024),
        "input_size": f"{size}x{size}",
    }
    result_path = STUDENT_PATH / f"{args.checkpoint}_evaluation.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved metrics: {result_path}")


if __name__ == "__main__":
    main()
