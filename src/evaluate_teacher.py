import torch
from transformers import AutoModelForImageClassification
from dataset import get_dataloaders

MODEL_PATH = "./models/teacher"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("====================================")
print("       TEACHER MODEL EVALUATION")
print("====================================")
print("Device:", DEVICE)

_, test_loader = get_dataloaders(batch_size=64)

model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

correct = 0
total = 0

print()
print("Evaluating CIFAR-10 test dataset...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(
            pixel_values=images
        )

        predictions = outputs.logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

accuracy = 100 * correct / total

print()
print("====================================")
print("       TEACHER BASELINE ACCURACY")
print("====================================")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Correct: {correct}")
print(f"Total: {total}")
print("====================================")
