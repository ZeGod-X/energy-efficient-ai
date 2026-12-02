import torch
import torchvision
import transformers
import huggingface_hub

print("===== ENERGY EFFICIENT AI =====")
print()

print("Python environment: OK")
print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("Hugging Face Hub:", huggingface_hub.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Device: CPU")

print()
print("SETUP SUCCESSFUL!")
