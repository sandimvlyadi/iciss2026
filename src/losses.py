"""
losses.py
Loss functions untuk Mean Teacher SSL:
  - Supervised : DiceLoss + BCEWithLogitsLoss (untuk labeled data)
  - Consistency: MSELoss (student prediction vs teacher pseudo-mask)
  - Total      : L_sup + λ * L_cons

Catatan: semua input ke loss dalam bentuk LOGITS (sebelum sigmoid).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Dice Loss ────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss untuk segmentasi biner.
    Lebih stabil dari Dice biasa karena menggunakan sigmoid pada logits.
    smooth = 1 untuk menghindari division by zero.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds   = torch.sigmoid(logits)
        preds   = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            preds.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


# ─── Combined Supervised Loss ─────────────────────────────────────────────────

class SupervisedLoss(nn.Module):
    """
    Kombinasi Dice + BCE untuk supervised segmentation.
    L_sup = 0.5 * Dice + 0.5 * BCE
    Ini standar dalam medical image segmentation.
    """

    def __init__(self, dice_weight: float = None, bce_weight: float = None,
                 pos_weight: float = None):
        super().__init__()
        from src.config import cfg
        self.dice       = DiceLoss(smooth=1.0)
        self.w_dice     = cfg.DICE_WEIGHT if dice_weight is None else dice_weight
        self.w_bce      = cfg.BCE_WEIGHT  if bce_weight  is None else bce_weight
        # pos_weight menyeimbangkan kelas positif (erosi) yang sangat jarang
        self.pos_weight = cfg.POS_WEIGHT  if pos_weight  is None else pos_weight

    def forward(
        self,
        logits: torch.Tensor,   # (B, 1, H, W) raw output student
        targets: torch.Tensor,  # (B, 1, H, W) ground truth mask {0, 1}
    ) -> torch.Tensor:
        l_dice = self.dice(logits, targets)
        pw     = torch.as_tensor(self.pos_weight, device=logits.device,
                                 dtype=logits.dtype)
        l_bce  = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        return self.w_dice * l_dice + self.w_bce * l_bce


# ─── Consistency Loss ─────────────────────────────────────────────────────────

class ConsistencyLoss(nn.Module):
    """
    MSE antara prediksi student dan pseudo-mask teacher.
    Keduanya dalam bentuk probabilitas (setelah sigmoid).

    Kenapa MSE bukan Dice?
    → Teacher menghasilkan soft probability, bukan binary mask.
      MSE lebih natural untuk mengukur jarak distribusi dua probability map.
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(
        self,
        student_logits: torch.Tensor,  # (B, 1, H, W) student output (logits)
        teacher_probs:  torch.Tensor,  # (B, 1, H, W) teacher output (sigmoid)
    ) -> torch.Tensor:
        student_probs = torch.sigmoid(student_logits)
        return self.mse(student_probs, teacher_probs.detach())
        # .detach() penting: gradien tidak boleh mengalir ke teacher


# ─── Mean Teacher Total Loss ──────────────────────────────────────────────────

class MeanTeacherLoss(nn.Module):
    """
    Wrapper yang menggabungkan supervised dan consistency loss.

    L_total = L_sup + lambda_cons * L_cons

    lambda_cons di-rampup dari 0 ke consistency_weight selama training.
    """

    def __init__(self):
        super().__init__()
        self.supervised   = SupervisedLoss()
        self.consistency  = ConsistencyLoss()

    def forward(
        self,
        student_labeled_logits:   torch.Tensor,   # dari labeled batch
        labeled_masks:            torch.Tensor,   # GT mask labeled
        student_unlabeled_logits: torch.Tensor,   # dari unlabeled batch
        teacher_unlabeled_probs:  torch.Tensor,   # teacher pseudo-mask
        consistency_weight:       float,          # λ (rampup)
    ) -> dict:

        l_sup  = self.supervised(student_labeled_logits, labeled_masks)
        l_cons = self.consistency(student_unlabeled_logits, teacher_unlabeled_probs)
        total  = l_sup + consistency_weight * l_cons

        return {
            "total":       total,
            "supervised":  l_sup,
            "consistency": l_cons,
        }
