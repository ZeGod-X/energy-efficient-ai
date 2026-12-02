"""Train a MobileNetV2 CIFAR-10 student, with optional teacher distillation."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from student_model import PROJECT_ROOT, STUDENT_PATH, build_student, distillation_loss, load_teacher


def get_loaders(batch_size, image_size, seed):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train = datasets.CIFAR10(str(PROJECT_ROOT / "data"), train=True,
                             download=False, transform=transform)
    test = datasets.CIFAR10(str(PROJECT_ROOT / "data"), train=False,
                            download=False, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                   generator=generator),
        DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ce", "distill"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.7,
                        help="Weight on teacher KL loss; remaining weight is label CE")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs/batch-size must be positive and image-size at least 32")
    if args.temperature <= 0 or not 0 <= args.alpha <= 1:
        parser.error("temperature must be positive and alpha must be in [0, 1]")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _ = get_loaders(args.batch_size, args.image_size, args.seed)
    student = build_student().to(device)
    teacher = load_teacher(device) if args.mode == "distill" else None
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []
    started = time.perf_counter()

    print(f"Mode: {args.mode}; device: {device}; train images: {len(train_loader.dataset)}")
    print(f"MobileNetV2 input: {args.image_size}x{args.image_size}; epochs: {args.epochs}")
    for epoch in range(args.epochs):
        student.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            student_logits = student(images)
            if teacher is None:
                loss = criterion(student_logits, labels)
            else:
                # Teacher is evaluated on the same normalized pixels resized to 224.
                teacher_images = nn.functional.interpolate(
                    images, size=(224, 224), mode="bilinear", align_corners=False
                )
                with torch.no_grad():
                    teacher_logits = teacher(pixel_values=teacher_images).logits
                loss = distillation_loss(student_logits, teacher_logits, labels,
                                         args.temperature, args.alpha)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (student_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        record = {"epoch": epoch + 1, "loss": loss_sum / total,
                  "train_accuracy": correct / total}
        history.append(record)
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={record['loss']:.4f}, "
              f"train_accuracy={record['train_accuracy'] * 100:.2f}%")

    STUDENT_PATH.mkdir(parents=True, exist_ok=True)
    output = STUDENT_PATH / f"{args.mode}_checkpoint.pt"
    metadata = {
        "architecture": "torchvision.mobilenet_v2", "num_classes": 10,
        "mode": args.mode, "epochs": args.epochs, "batch_size": args.batch_size,
        "image_size": args.image_size, "learning_rate": args.learning_rate,
        "temperature": args.temperature if teacher else None,
        "alpha": args.alpha if teacher else None, "seed": args.seed,
        "device": str(device), "training_seconds": time.perf_counter() - started,
        "class_names": train_loader.dataset.classes, "history": history,
    }
    torch.save({"state_dict": student.cpu().state_dict(), "metadata": metadata}, output)
    (STUDENT_PATH / f"{args.mode}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved checkpoint: {output}")
    print("Next: run evaluate_student.py with this checkpoint.")


if __name__ == "__main__":
    main()
