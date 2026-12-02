"""MobileNetV2 student model and teacher-logit distillation helpers."""

from pathlib import Path

import torch
from torch import nn
from torchvision import models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_PATH = PROJECT_ROOT / "models" / "student_mobilenet_v2"


def build_student(num_classes=10, pretrained=False):
    """Create a MobileNetV2 classifier; pretrained weights require a download."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0,
                      alpha=0.7):
    """Blend label loss with temperature-scaled teacher/student KL loss."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    hard_loss = nn.functional.cross_entropy(student_logits, labels)
    soft_loss = nn.functional.kl_div(
        nn.functional.log_softmax(student_logits / temperature, dim=1),
        nn.functional.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature ** 2)
    return alpha * soft_loss + (1.0 - alpha) * hard_loss


def load_teacher(device):
    """Load the saved Hugging Face teacher as a frozen inference model."""
    from transformers import AutoModelForImageClassification

    teacher_dir = PROJECT_ROOT / "models" / "teacher"
    model = AutoModelForImageClassification.from_pretrained(
        str(teacher_dir), local_files_only=True
    )
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def save_student(model, metadata):
    """Save the student state and run metadata without touching the teacher."""
    STUDENT_PATH.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.cpu().state_dict(), "metadata": metadata},
        STUDENT_PATH / "checkpoint.pt",
    )
    model.to(metadata["device"])

