from dataset import get_dataloaders

print("Downloading/checking CIFAR-10...")

train_loader, test_loader = get_dataloaders()

print()
print("===== CIFAR-10 CHECK =====")
print("Training images:", len(train_loader.dataset))
print("Testing images:", len(test_loader.dataset))

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
