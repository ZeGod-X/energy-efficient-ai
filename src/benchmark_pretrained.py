import os
import time
import psutil
import torch
from transformers import AutoModelForImageClassification

MODEL_PATH = "./models/teacher"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("====================================")
print("   PRETRAINED MODEL MEASUREMENT")
print("====================================")
print("Device:", DEVICE)

model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# Number of parameters
parameters = sum(p.numel() for p in model.parameters())

# Model size on disk
model_size = 0

for filename in os.listdir(MODEL_PATH):
    filepath = os.path.join(MODEL_PATH, filename)

    if os.path.isfile(filepath):
        model_size += os.path.getsize(filepath)

model_size_mb = model_size / (1024 * 1024)

# Dummy input
dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

print()
print("Measuring inference latency...")

# Warm-up
with torch.no_grad():
    for _ in range(10):
        model(pixel_values=dummy_input)

if DEVICE == "cuda":
    torch.cuda.synchronize()

# Actual measurement
start = time.perf_counter()

with torch.no_grad():
    for _ in range(100):
        model(pixel_values=dummy_input)

if DEVICE == "cuda":
    torch.cuda.synchronize()

end = time.perf_counter()

average_latency = ((end - start) / 100) * 1000

# RAM
process = psutil.Process(os.getpid())
memory_mb = process.memory_info().rss / (1024 * 1024)

print()
print("====================================")
print(" PRETRAINED RESOURCE MEASUREMENTS")
print("====================================")
print(f"Parameters: {parameters:,}")
print(f"Model size: {model_size_mb:.2f} MB")
print(f"Average latency: {average_latency:.2f} ms")
print(f"Process RAM: {memory_mb:.2f} MB")
print("====================================")

print()
print("NOTE:")
print("These are resource measurements only.")
print("Do NOT use this model's CIFAR-10 accuracy")
print("as the main project baseline.")
