import torch
from transformers import AutoModelForImageClassification
from dataset import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "./models/teacher"

EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

print("====================================")
print("       TEACHER MODEL TRAINING")
print("====================================")
print("Device:", DEVICE)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print()

train_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)

print("Training images:", len(train_loader.dataset))
print("Testing images:", len(test_loader.dataset))
print()

print("Loading ResNet-18...")

model = AutoModelForImageClassification.from_pretrained(
    MODEL_PATH
)

model.to(DEVICE)

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    print()
    print("------------------------------------")
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("------------------------------------")

    for batch_number, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(
            pixel_values=images
        )

        loss = criterion(
            outputs.logits,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if batch_number % 100 == 0:
            print(
                f"Batch {batch_number}/{len(train_loader)} "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(train_loader)

    print()
    print(f"Epoch {epoch + 1} completed")
    print(f"Average Loss: {average_loss:.4f}")

print()
print("Saving trained teacher model...")

model.save_pretrained(MODEL_PATH)

print()
print("====================================")
print("Teacher training completed!")
print("Model saved at:", MODEL_PATH)
print("====================================")
