"""
metrics.py
Metrik evaluasi segmentasi sesuai standar paper medis:
  - DSC  (Dice Similarity Coefficient)
  - IoU  (Intersection over Union / Jaccard Index)
  - HD95 (Hausdorff Distance 95th percentile)
  - Precision & Recall (bonus untuk analisis)

Input: binary mask numpy array atau torch tensor.
"""

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import directed_hausdorff


# ─── Konversi Tensor → Numpy ──────────────────────────────────────────────────

def to_binary_numpy(
    logits_or_mask: torch.Tensor,
    threshold: float = 0.5,
    is_logit: bool = True,
) -> np.ndarray:
    """
    Konversi output model ke binary numpy mask.
    Args:
        logits_or_mask: (B, 1, H, W) atau (1, H, W) atau (H, W)
        threshold: threshold sigmoid
        is_logit: True jika input adalah raw logits, False jika sudah sigmoid
    """
    if is_logit:
        probs = torch.sigmoid(logits_or_mask)
    else:
        probs = logits_or_mask

    binary = (probs > threshold).squeeze().cpu().numpy().astype(np.uint8)
    return binary


# ─── DSC ──────────────────────────────────────────────────────────────────────

def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Dice Similarity Coefficient.
    DSC = 2 * |P ∩ T| / (|P| + |T|)
    Range: [0, 1], semakin tinggi semakin baik.
    """
    pred   = pred.flatten().astype(bool)
    target = target.flatten().astype(bool)

    intersection = (pred & target).sum()
    return float(2.0 * intersection + smooth) / float(pred.sum() + target.sum() + smooth)


# ─── IoU ──────────────────────────────────────────────────────────────────────

def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Intersection over Union (Jaccard Index).
    IoU = |P ∩ T| / |P ∪ T|
    Range: [0, 1], semakin tinggi semakin baik.
    """
    pred   = pred.flatten().astype(bool)
    target = target.flatten().astype(bool)

    intersection = (pred & target).sum()
    union        = (pred | target).sum()
    return float(intersection + smooth) / float(union + smooth)


# ─── HD95 ─────────────────────────────────────────────────────────────────────

def hausdorff_distance_95(
    pred: np.ndarray, target: np.ndarray
) -> float:
    """
    Hausdorff Distance 95th percentile (HD95).
    Mengukur jarak maksimum antara dua kontur segmentasi (percentile 95).
    Lebih robust dari max HD karena tidak sensitif outlier.
    Range: [0, ∞), semakin kecil semakin baik.

    Jika salah satu mask kosong, return -1 (undefined).
    """
    pred   = pred.astype(bool)
    target = target.astype(bool)

    if not pred.any() and not target.any():
        return 0.0   # keduanya kosong → perfect match
    if not pred.any() or not target.any():
        return -1.0  # salah satu kosong → undefined

    # Ambil koordinat pixel positif
    pred_pts   = np.argwhere(pred)
    target_pts = np.argwhere(target)

    # Hitung directed Hausdorff distances
    d_fwd = directed_hausdorff(pred_pts, target_pts)[0]
    d_bwd = directed_hausdorff(target_pts, pred_pts)[0]

    # HD95: ambil 95th percentile dari semua jarak
    from scipy.spatial.distance import cdist
    if len(pred_pts) > 1000 or len(target_pts) > 1000:
        # Subsample untuk efisiensi
        rng = np.random.default_rng(42)
        if len(pred_pts) > 1000:
            pred_pts = pred_pts[rng.choice(len(pred_pts), 1000, replace=False)]
        if len(target_pts) > 1000:
            target_pts = target_pts[rng.choice(len(target_pts), 1000, replace=False)]

    dist_matrix = cdist(pred_pts, target_pts)
    d_fwd_all = dist_matrix.min(axis=1)
    d_bwd_all = dist_matrix.min(axis=0)

    hd95 = np.percentile(np.concatenate([d_fwd_all, d_bwd_all]), 95)
    return float(hd95)


# ─── Precision & Recall ───────────────────────────────────────────────────────

def precision_recall(
    pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6
) -> tuple:
    """
    Returns (precision, recall).
    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)
    """
    pred   = pred.flatten().astype(bool)
    target = target.flatten().astype(bool)

    tp = (pred & target).sum()
    fp = (pred & ~target).sum()
    fn = (~pred & target).sum()

    precision = float(tp + smooth) / float(tp + fp + smooth)
    recall    = float(tp + smooth) / float(tp + fn + smooth)
    return precision, recall


# ─── Aggregate Evaluation ────────────────────────────────────────────────────

class MetricTracker:
    """
    Akumulasi metrik selama epoch untuk di-rata-rata di akhir.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._scores = {
            "dsc":       [],
            "iou":       [],
            "hd95":      [],
            "precision": [],
            "recall":    [],
        }

    def update(
        self,
        pred_logits: torch.Tensor,
        target_mask: torch.Tensor,
        threshold: float = 0.5,
    ):
        """
        Tambahkan satu sample ke tracker.
        pred_logits dan target_mask bisa (1, 1, H, W) atau (1, H, W).
        """
        pred_bin   = to_binary_numpy(pred_logits, threshold, is_logit=True)
        target_bin = target_mask.squeeze().cpu().numpy().astype(np.uint8)

        self._scores["dsc"].append(dice_score(pred_bin, target_bin))
        self._scores["iou"].append(iou_score(pred_bin, target_bin))

        hd = hausdorff_distance_95(pred_bin, target_bin)
        if hd >= 0:
            self._scores["hd95"].append(hd)

        prec, rec = precision_recall(pred_bin, target_bin)
        self._scores["precision"].append(prec)
        self._scores["recall"].append(rec)

    def compute(self) -> dict:
        """Return mean semua metrik."""
        result = {}
        for key, vals in self._scores.items():
            result[key] = float(np.mean(vals)) if vals else 0.0
        return result

    def summary(self) -> str:
        m = self.compute()
        return (
            f"DSC={m['dsc']:.4f} | IoU={m['iou']:.4f} | "
            f"HD95={m['hd95']:.2f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f}"
        )
