import os
import time
import psutil
import torch
from transformers import AutoModelForImageClassification
from dataset import get_dataloaders

MODEL_PATH = "./models/teacher"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("====================================")
print("       TEACHER BASELINE BENCHMARK")
print("====================================")
print("Device:", DEVICE)

model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# ------------------------------------
# Parameters
# ------------------------------------

parameters = sum(
    p.numel()
    for p in model.parameters()
)

# ------------------------------------
# Model size
# ------------------------------------

model_size = 0

for filename in os.listdir(MODEL_PATH):

    filepath = os.path.join(
        MODEL_PATH,
        filename
    )

    if os.path.isfile(filepath):
        model_size += os.path.getsize(filepath)

model_size_mb = model_size / (1024 * 1024)

# ------------------------------------
# Accuracy
# ------------------------------------

_, test_loader = get_dataloaders(
    batch_size=1
)

correct = 0
total = 0

print()
print("Calculating accuracy...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(
            pixel_values=images
        )

        predictions = outputs.logits.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

accuracy = 100 * correct / total

# ------------------------------------
# Latency
# ------------------------------------

images, _ = next(iter(test_loader))

images = images.to(DEVICE)

print("Measuring inference latency...")

# Warm-up
with torch.no_grad():

    for _ in range(10):
        model(pixel_values=images)

if DEVICE == "cuda":
    torch.cuda.synchronize()

# Measurement
start = time.perf_counter()

with torch.no_grad():

    for _ in range(100):
        model(pixel_values=images)

if DEVICE == "cuda":
    torch.cuda.synchronize()

end = time.perf_counter()

average_latency = (
    (end - start) / 100
) * 1000

# ------------------------------------
# RAM
# ------------------------------------

process = psutil.Process(
    os.getpid()
)

memory_mb = (
    process.memory_info().rss
    / (1024 * 1024)
)

# ------------------------------------
# Results
# ------------------------------------

print()
print("====================================")
print("       OFFICIAL TEACHER BASELINE")
print("====================================")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Parameters: {parameters:,}")
print(f"Model size: {model_size_mb:.2f} MB")
print(f"Average latency: {average_latency:.2f} ms")
print(f"Process RAM: {memory_mb:.2f} MB")
print("====================================")

print()
print("These values will be compared")
print("against the optimized student model.")
