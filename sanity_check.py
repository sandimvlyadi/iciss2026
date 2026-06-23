"""
sanity_check.py
Jalankan ini SEBELUM train.py untuk memastikan semua komponen berjalan.
Tidak butuh GPU, tidak butuh semua data terload.

Cara pakai:
  python sanity_check.py

Output yang diharapkan:
  [PASS] semua item, tidak ada [FAIL]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import traceback
import torch
import numpy as np


def check(name, fn):
    try:
        result = fn()
        print(f"  [PASS] {name}" + (f" → {result}" if result else ""))
    except Exception as e:
        print(f"  [FAIL] {name}")
        print(f"         {e}")
        traceback.print_exc()


print("=" * 55)
print("SANITY CHECK — Mean Teacher SSL Pipeline")
print("=" * 55)

# ── 1. Config ─────────────────────────────────────────────────────────────────
print("\n[1] Config")
def test_config():
    from src.config import cfg
    assert cfg.TRAIN_DIR.exists(), f"TRAIN_DIR tidak ada: {cfg.TRAIN_DIR}"
    assert cfg.TEST_DIR.exists(),  f"TEST_DIR tidak ada: {cfg.TEST_DIR}"
    annot = cfg.TRAIN_DIR / cfg.ANNOT_FILE
    assert annot.exists(), f"Annotation tidak ada: {annot}"
    return f"device={cfg.DEVICE}, img_size={cfg.IMG_SIZE}"
check("Config & paths", test_config)

# ── 2. Imports ────────────────────────────────────────────────────────────────
print("\n[2] Imports")
check("torch",             lambda: f"v{torch.__version__}")
check("segmentation_models_pytorch", lambda: __import__("segmentation_models_pytorch").__version__)
check("albumentations",    lambda: __import__("albumentations").__version__)
check("pycocotools",       lambda: __import__("pycocotools") and "OK")
check("scipy",             lambda: __import__("scipy").__version__)
check("cv2",               lambda: __import__("cv2").__version__)
check("PIL",               lambda: __import__("PIL").__version__)

# ── 3. Augmentation ───────────────────────────────────────────────────────────
print("\n[3] Augmentation")
def test_aug():
    from src.config import cfg
    from src.augmentation import get_weak_aug, get_strong_aug, get_val_aug
    dummy_img  = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    dummy_mask = np.random.randint(0, 2, (512, 512), dtype=np.uint8)

    for aug_fn, name in [(get_weak_aug, "weak"), (get_strong_aug, "strong"), (get_val_aug, "val")]:
        aug = aug_fn(cfg.IMG_SIZE)
        out = aug(image=dummy_img, mask=dummy_mask)
        assert out["image"].shape == (cfg.IMG_SIZE, cfg.IMG_SIZE, 3), f"{name}: wrong image shape"
        assert out["mask"].shape  == (cfg.IMG_SIZE, cfg.IMG_SIZE),    f"{name}: wrong mask shape"
    return "weak / strong / val OK"
check("Augmentation pipeline", test_aug)

# ── 4. COCO RLE Decoder ───────────────────────────────────────────────────────
print("\n[4] COCO RLE Decoder")
def test_rle():
    from pycocotools import mask as M
    import numpy as np
    # Buat dummy RLE
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    dummy_mask[10:20, 10:20] = 1
    rle = M.encode(np.asfortranarray(dummy_mask))
    decoded = M.decode(rle)
    assert (decoded == dummy_mask).all(), "RLE decode tidak match"
    return "encode → decode OK"
check("COCO RLE encode/decode", test_rle)

# ── 5. Dataset (ambil 1 sample) ───────────────────────────────────────────────
print("\n[5] Dataset (1 sample)")
def test_dataset():
    from src.config import cfg
    from src.dataset import RAMSegDataset
    from src.augmentation import get_val_aug
    ds = RAMSegDataset(
        img_dir    = cfg.TEST_DIR,
        annot_file = cfg.ANNOT_FILE,
        indices    = [0],   # hanya 1 sampel
        transform  = get_val_aug(cfg.IMG_SIZE),
        img_size   = cfg.IMG_SIZE,
    )
    img, mask, fname = ds[0]
    assert img.shape  == (3, cfg.IMG_SIZE, cfg.IMG_SIZE), f"Image shape: {img.shape}"
    assert mask.shape == (1, cfg.IMG_SIZE, cfg.IMG_SIZE), f"Mask shape: {mask.shape}"
    assert img.dtype  == torch.float32, f"Image dtype: {img.dtype}"
    assert mask.dtype == torch.float32, f"Mask dtype: {mask.dtype}"
    return f"file={fname} | img={img.shape} | mask={mask.shape} | mask_sum={mask.sum().item():.0f}"
check("RAMSegDataset __getitem__", test_dataset)

# ── 6. DataLoaders ────────────────────────────────────────────────────────────
print("\n[6] DataLoaders (DEBUG mode)")
def test_dataloaders():
    from src.config import cfg
    from src.dataset import make_dataloaders
    cfg.DEBUG = True   # paksa debug mode
    loaders = make_dataloaders(cfg)
    assert "labeled"   in loaders, "labeled loader hilang"
    assert "unlabeled" in loaders, "unlabeled loader hilang"
    assert "test"      in loaders, "test loader hilang"

    # Ambil 1 batch labeled
    imgs, masks, fnames = next(iter(loaders["labeled"]))
    assert imgs.shape[1]  == 3, f"img channels: {imgs.shape}"
    assert masks.shape[1] == 1, f"mask channels: {masks.shape}"

    # Ambil 1 batch unlabeled
    weak, strong, fnames_u = next(iter(loaders["unlabeled"]))
    assert weak.shape == strong.shape, "weak/strong shape mismatch"

    return f"labeled={len(loaders['labeled'])} batches | unlabeled={len(loaders['unlabeled'])} batches"
check("make_dataloaders", test_dataloaders)

# ── 7. Model ──────────────────────────────────────────────────────────────────
print("\n[7] Model")
def test_model():
    from src.config import cfg
    from src.model import build_student_teacher, update_teacher_ema, count_parameters
    device = cfg.DEVICE
    student, teacher = build_student_teacher(device)
    dummy = torch.randn(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE).to(device)
    with torch.no_grad():
        out = student(dummy)
    assert out.shape == (1, 1, cfg.IMG_SIZE, cfg.IMG_SIZE), f"Output shape: {out.shape}"
    update_teacher_ema(student, teacher, 0.999)
    return f"output={out.shape} | {count_parameters(student)}"
check("Student-Teacher forward + EMA", test_model)

# ── 8. Loss ───────────────────────────────────────────────────────────────────
print("\n[8] Loss")
def test_loss():
    from src.losses import MeanTeacherLoss
    criterion = MeanTeacherLoss()
    B, H = 2, 64
    s_labeled   = torch.randn(B, 1, H, H)
    masks_l     = (torch.rand(B, 1, H, H) > 0.5).float()
    s_unlabeled = torch.randn(B, 1, H, H)
    t_probs     = torch.sigmoid(torch.randn(B, 1, H, H))

    losses = criterion(s_labeled, masks_l, s_unlabeled, t_probs, consistency_weight=0.5)
    for k, v in losses.items():
        assert not torch.isnan(v), f"Loss {k} is NaN!"
        assert not torch.isinf(v), f"Loss {k} is Inf!"
    return f"total={losses['total'].item():.4f} | sup={losses['supervised'].item():.4f} | cons={losses['consistency'].item():.4f}"
check("MeanTeacherLoss (no NaN/Inf)", test_loss)

# ── 9. Metrics ────────────────────────────────────────────────────────────────
print("\n[9] Metrics")
def test_metrics():
    from src.metrics import dice_score, iou_score, hausdorff_distance_95, MetricTracker
    pred   = np.array([[1,1,0,0],[1,1,0,0],[0,0,0,0],[0,0,0,0]], dtype=np.uint8)
    target = np.array([[1,1,0,0],[1,0,0,0],[0,0,0,0],[0,0,0,0]], dtype=np.uint8)

    dsc = dice_score(pred, target)
    iou = iou_score(pred, target)
    hd  = hausdorff_distance_95(pred, target)
    assert 0 <= dsc <= 1, f"DSC out of range: {dsc}"
    assert 0 <= iou <= 1, f"IoU out of range: {iou}"

    # MetricTracker
    tracker = MetricTracker()
    logits = torch.randn(1, 1, 64, 64)
    mask   = (torch.rand(1, 1, 64, 64) > 0.5).float()
    tracker.update(logits, mask)
    results = tracker.compute()
    assert "dsc" in results and "iou" in results
    return f"DSC={dsc:.4f} | IoU={iou:.4f} | HD95={hd:.2f}"
check("Metrics (DSC, IoU, HD95)", test_metrics)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("Semua check selesai. Jika semua [PASS], jalankan:")
print("  python train.py")
print("=" * 55)
