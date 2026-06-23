"""
model.py
Definisi Student dan Teacher model untuk Mean Teacher SSL.
Arsitektur: UNet++ dengan EfficientNet-B4 encoder (segmentation-models-pytorch).
Teacher adalah EMA copy dari Student — TIDAK dilatih secara langsung.
"""

import copy

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from src.config import cfg


# ─── Model Factory ────────────────────────────────────────────────────────────

def build_model() -> nn.Module:
    """
    Buat satu instance UNet++ dengan EfficientNet-B4 encoder.
    Digunakan untuk membuat student dan teacher.
    """
    model = smp.UnetPlusPlus(
        encoder_name=cfg.ENCODER,
        encoder_weights=cfg.ENCODER_WEIGHTS,
        in_channels=cfg.IN_CHANNELS,
        classes=cfg.NUM_CLASSES,
        activation=None,   # output raw logits, sigmoid di loss
    )
    return model


def build_student_teacher(device: str):
    """
    Buat pasangan student-teacher.
    - Student: dilatih dengan gradient
    - Teacher: EMA copy dari student, tidak menerima gradient
    Returns: (student, teacher)
    """
    student = build_model().to(device)

    teacher = build_model().to(device)
    teacher.load_state_dict(copy.deepcopy(student.state_dict()))

    # Teacher tidak pernah diupdate oleh optimizer
    for param in teacher.parameters():
        param.requires_grad_(False)

    return student, teacher


# ─── EMA Update ───────────────────────────────────────────────────────────────

@torch.no_grad()
def update_teacher_ema(student: nn.Module, teacher: nn.Module, alpha: float):
    """
    Exponential Moving Average update:
        θ_teacher = alpha * θ_teacher + (1 - alpha) * θ_student

    Args:
        student : model student (source)
        teacher : model teacher (destination)
        alpha   : EMA decay (biasanya 0.999)
    """
    for t_param, s_param in zip(teacher.parameters(), student.parameters()):
        t_param.data.mul_(alpha).add_(s_param.data, alpha=1.0 - alpha)

    # Update juga running stats dari BatchNorm (jika ada)
    for t_buf, s_buf in zip(teacher.buffers(), student.buffers()):
        t_buf.data.copy_(s_buf.data)


# ─── Consistency Ramp-up ──────────────────────────────────────────────────────

def sigmoid_rampup(current_epoch: int, rampup_epochs: int) -> float:
    """
    Ramp-up weight untuk consistency loss.
    Mulai dari 0, meningkat sigmoid ke 1 selama rampup_epochs pertama.
    Ini mencegah model terlambat belajar karena terlalu awal dipaksa konsisten.
    """
    if rampup_epochs == 0:
        return 1.0
    progress = max(0.0, min(1.0, current_epoch / rampup_epochs))
    import math
    return float(math.exp(-5.0 * (1.0 - progress) ** 2))


# ─── Model Info ───────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> str:
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total:,} | Trainable: {trainable:,}"


if __name__ == "__main__":
    # Sanity check: pastikan model bisa forward pass
    device = cfg.DEVICE
    print(f"Device: {device}")

    student, teacher = build_student_teacher(device)
    print(f"Student params → {count_parameters(student)}")

    dummy = torch.randn(2, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
    with torch.no_grad():
        out = student(dummy)
    print(f"Output shape: {out.shape}")   # [2, 1, H, W]

    # Test EMA update
    update_teacher_ema(student, teacher, alpha=0.999)
    print("EMA update: OK")

    print(f"Consistency rampup(epoch=20, total=40): {sigmoid_rampup(20, 40):.4f}")
    print("Model sanity check: PASSED ✓")
