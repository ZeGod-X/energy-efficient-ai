"""Fine-tune a CIFAR-10 model on labeled photos from the target camera.

Expected folders:
  data/camera_dataset/train/<class_name>/*.jpg
  data/camera_dataset/val/<class_name>/*.jpg

Use the same ten class folder names as CIFAR-10. Keep validation photos from
different captures/scenes than the training photos for a useful estimate.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("student", "teacher"), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")

    size = 96 if args.model == "student" else 224
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    base = ROOT / "data" / "camera_dataset"
    train_set = datasets.ImageFolder(str(base / "train"), transform=train_transform)
    val_set = datasets.ImageFolder(str(base / "val"), transform=val_transform)
    if train_set.classes != CLASSES or val_set.classes != CLASSES:
        parser.error("Both train and val need all ten CIFAR-10 class folders with exact class names.")
    train_counts = [train_set.targets.count(index) for index in range(len(CLASSES))]
    val_counts = [val_set.targets.count(index) for index in range(len(CLASSES))]
    if min(train_counts) < 5 or min(val_counts) < 2:
        parser.error("Add at least 5 training and 2 validation images to every class folder before fine-tuning.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=0)

    if args.model == "student":
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from student_model import build_student
        source = ROOT / "models" / "student_mobilenet_v2" / "ce_checkpoint.pt"
        if not source.is_file():
            parser.error(f"Base student checkpoint not found: {source}")
        bundle = torch.load(source, map_location="cpu", weights_only=True)
        model = build_student()
        model.load_state_dict(bundle["state_dict"])
        def forward(batch):
            return model(batch)
    else:
        from transformers import AutoModelForImageClassification
        source = ROOT / "models" / "teacher"
        model = AutoModelForImageClassification.from_pretrained(str(source), local_files_only=True)
        def forward(batch):
            return model(pixel_values=batch).logits

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    output_dir = ROOT / "models" / "camera_adapted"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{args.model}_camera.pt"
    history = []
    started = time.perf_counter()

    print(f"Fine-tuning {args.model} on {len(train_set)} camera training images; "
          f"validating on {len(val_set)} separate images; device={device}")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = train_total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        model.eval()
        val_correct = val_total = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = forward(images.to(device))
                val_correct += (logits.argmax(1).cpu() == labels).sum().item()
                val_total += labels.size(0)
        val_accuracy = val_correct / val_total
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss / train_total,
            "train_accuracy": train_correct / train_total,
            "camera_validation_accuracy": val_accuracy,
        }
        history.append(record)
        print(f"Epoch {epoch + 1}/{args.epochs}: train={record['train_accuracy']:.1%}, "
              f"camera validation={val_accuracy:.1%}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            artifact = {"metadata": {
                "model": args.model, "classes": CLASSES, "input_size": size,
                "epochs_completed": epoch + 1, "seed": args.seed,
                "camera_validation_accuracy": val_accuracy,
                "history": history,
            }}
            if args.model == "student":
                artifact["state_dict"] = model.cpu().state_dict()
                model.to(device)
            else:
                model.save_pretrained(output_dir / "teacher_camera")
                artifact["teacher_directory"] = str(output_dir / "teacher_camera")
            torch.save(artifact, checkpoint_path)

    summary = {
        "model": args.model, "train_images": len(train_set),
        "validation_images": len(val_set), "best_camera_validation_accuracy": best_accuracy,
        "seed": args.seed, "device": str(device),
        "training_seconds": time.perf_counter() - started,
        "history": history, "checkpoint": str(checkpoint_path),
    }
    (output_dir / f"{args.model}_camera_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Best camera-validation checkpoint: {checkpoint_path}")
    print(f"Metrics: {output_dir / f'{args.model}_camera_metrics.json'}")


if __name__ == "__main__":
    main()
