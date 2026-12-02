from transformers import AutoModelForImageClassification

MODEL_NAME = "microsoft/resnet-18"
MODEL_PATH = "./models/teacher"

print("====================================")
print("Downloading pretrained ResNet-18")
print("====================================")
print()

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=10,
    ignore_mismatched_sizes=True
)

model.save_pretrained(MODEL_PATH)

print()
print("Model downloaded successfully!")
print("Saved at:", MODEL_PATH)
