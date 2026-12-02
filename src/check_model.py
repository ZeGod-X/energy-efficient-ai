from transformers import AutoModelForImageClassification

MODEL_PATH = "./models/teacher"

print("Loading teacher model...")

model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)

print()
print("Teacher model loaded successfully!")
print("Number of parameters:", sum(p.numel() for p in model.parameters()))
print("Number of classes:", model.config.num_labels)
