"""
config.py
Semua hyperparameter dan path di satu tempat.
Ubah DATA_ROOT sesuai lokasi dataset RAM-H1200 kamu.
"""

import os
from pathlib import Path
import torch


class Config:
    # ── Paths ─────────────────────────────────────────────────────────────────
    DATA_ROOT   = Path("../ICISS2026/data/RAM-H1200/Segmentation")
    TRAIN_DIR   = DATA_ROOT / "train"
    VAL_DIR     = DATA_ROOT / "val"
    TEST_DIR    = DATA_ROOT / "test"

    # Target annotation: bone erosion (be) untuk paper ICISS
    # Ganti ke "_annotations_bone_rle.coco.json" jika ingin bone boundary
    ANNOT_FILE  = "_annotations_be_rle.coco.json"

    CKPT_DIR    = Path("checkpoints")
    LOG_DIR     = Path("logs")

    # ── Model ─────────────────────────────────────────────────────────────────
    ENCODER         = "efficientnet-b4"
    ENCODER_WEIGHTS = "imagenet"   # None jika tidak ada internet
    IN_CHANNELS     = 3
    NUM_CLASSES     = 1            # binary: erosion / no erosion

    # ── Image ─────────────────────────────────────────────────────────────────
    # Local CPU sanity check → 256
    # Local GPU (RTX 3060 dst.) → 384
    # RunPod RTX 4090 / A100   → 512
    IMG_SIZE    = 256

    # ── SSL Split ─────────────────────────────────────────────────────────────
    LABELED_RATIO   = 0.20   # 20% dari train dipakai sebagai labeled
    RANDOM_SEED     = 42

    # Jumlah step per epoch:
    #   "labeled"   → satu pass data labeled (default, perilaku lama = min loader)
    #   "unlabeled" → satu pass data unlabeled (semua unlabeled terpakai/epoch)
    #   <int>       → jumlah step tetap
    STEPS_PER_EPOCH = "labeled"

    # ── Negative samples (gambar train TANPA anotasi erosi) ──────────────────
    # False → dibuang (perilaku lama). True → diikutkan dgn mask kosong.
    INCLUDE_NEGATIVES = False
    # Negatives mau dimasukkan ke pool mana:
    #   "unlabeled" → data gratis utk consistency, tak ubah balance labeled
    #   "labeled"   → supervised negative, langsung tekan false positive (precision)
    NEGATIVE_AS       = "unlabeled"

    # ── Training ──────────────────────────────────────────────────────────────
    # Untuk local sanity check: EPOCHS=3, BATCH_SIZE=2
    # Untuk RunPod full training: EPOCHS=150, BATCH_SIZE=8
    EPOCHS          = 10       # ← ubah ke 150 untuk RunPod
    BATCH_SIZE      = 2       # ← ubah ke 8 untuk RunPod
    LR              = 1e-4
    WEIGHT_DECAY    = 1e-5
    NUM_WORKERS     = 0       # ← ubah ke 4 untuk RunPod

    # ── Mixed Precision (AMP) ─────────────────────────────────────────────────
    # True → forward FP16 di GPU: VRAM ~2x lebih hemat + lebih cepat (Tensor Core).
    # Bobot model tetap FP32, EMA & BatchNorm tak terpengaruh. False = full FP32.
    USE_AMP   = False        # ← True untuk unlock IMG512/batch4 di RTX 3060
    AMP_DTYPE = "float16"    # "float16" (perlu GradScaler) | "bfloat16" (lebih anti-overflow)

    # ── Supervised Loss (class imbalance handling) ───────────────────────────
    # Erosi sangat kecil (~0.02% piksel positif) → Dice diberi bobot lebih besar
    # dan BCE diberi pos_weight agar tidak kolaps memprediksi "semua background".
    DICE_WEIGHT     = 0.7
    BCE_WEIGHT      = 0.3
    POS_WEIGHT      = 100.0   # bobot kelas positif (erosi) pada BCE; imbalance ~5000:1

    # ── Mean Teacher ──────────────────────────────────────────────────────────
    # EMA_DECAY 0.999 dirancang untuk run panjang (150 epoch). Untuk sanity run
    # pendek (10 epoch) teacher hampir tak bergerak dari init → pakai 0.99.
    EMA_DECAY               = 0.99    # ← 0.999 untuk full run 150 epoch
    CONSISTENCY_WEIGHT      = 1.0     # bobot consistency loss maksimum
    CONSISTENCY_RAMPUP      = 40      # epoch ramp-up consistency weight

    # Model yang dipakai untuk evaluasi + seleksi checkpoint terbaik.
    # "student" → progres langsung terlihat di sanity run pendek.
    # "teacher" → lebih stabil untuk full run (EMA sudah matang).
    EVAL_MODEL              = "student"   # ← ganti "teacher" untuk full run 150 epoch

    # ── Device ────────────────────────────────────────────────────────────────
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Debug mode ────────────────────────────────────────────────────────────
    # True → pakai hanya 10 gambar untuk cek pipeline cepat
    DEBUG = False   # ← ganti False untuk training beneran


cfg = Config()


# ─── Profiles (pilih lewat env var ICISS_PROFILE) ─────────────────────────────
# Nilai default Config = profil "sanity". Profil lain hanya meng-override field
# yang disebut. Pakai:  ICISS_PROFILE=runpod python train.py
PROFILES = {
    # Sanity cek cepat di PC lokal — progres langsung terlihat (eval student).
    "sanity": {
        "EPOCHS": 10, "IMG_SIZE": 256, "BATCH_SIZE": 2, "NUM_WORKERS": 0,
        "EMA_DECAY": 0.99, "EVAL_MODEL": "student", "USE_AMP": False,
        "DEBUG": False,
    },
    # Full run optimal di PC ini: RTX 3060 12GB, 12-core. AMP fp16 → IMG512/bs4.
    "local": {
        "EPOCHS": 150, "IMG_SIZE": 512, "BATCH_SIZE": 4, "NUM_WORKERS": 8,
        "LR": 1.5e-4, "EMA_DECAY": 0.999, "EVAL_MODEL": "teacher",
        "USE_AMP": True, "AMP_DTYPE": "float16",
        "STEPS_PER_EPOCH": "unlabeled", "DEBUG": False,
    },
    # Full run optimal di RunPod RTX 5090 32GB, 15 vCPU, 60GB RAM. AMP bf16.
    "runpod": {
        "EPOCHS": 150, "IMG_SIZE": 512, "BATCH_SIZE": 16, "NUM_WORKERS": 12,
        "LR": 3e-4, "EMA_DECAY": 0.999, "EVAL_MODEL": "teacher",
        "USE_AMP": True, "AMP_DTYPE": "bfloat16",
        "STEPS_PER_EPOCH": "unlabeled", "DEBUG": False,
    },
}


def _coerce(old, val: str):
    """Konversi string env var ke tipe field aslinya."""
    if isinstance(old, bool):
        return val.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(old, Path):
        return Path(val)
    if isinstance(old, int) and not isinstance(old, bool):
        return int(val)
    if isinstance(old, float):
        return float(val)
    return val


# 1) Terapkan profil
PROFILE = os.environ.get("ICISS_PROFILE", "sanity").lower()
if PROFILE not in PROFILES:
    raise ValueError(f"ICISS_PROFILE='{PROFILE}' tidak dikenal. Pilihan: {list(PROFILES)}")
for k, v in PROFILES[PROFILE].items():
    setattr(cfg, k, v)

# 2) Override per-field opsional, mis. ICISS_BATCH_SIZE=8 ICISS_IMG_SIZE=384
for k in [a for a in dir(cfg) if a.isupper()]:
    env_val = os.environ.get(f"ICISS_{k}")
    if env_val is not None:
        setattr(cfg, k, _coerce(getattr(cfg, k), env_val))

cfg.PROFILE = PROFILE

# 3) Turunkan ulang path split kalau DATA_ROOT di-override (mis. path mount RunPod)
cfg.TRAIN_DIR = cfg.DATA_ROOT / "train"
cfg.VAL_DIR   = cfg.DATA_ROOT / "val"
cfg.TEST_DIR  = cfg.DATA_ROOT / "test"
