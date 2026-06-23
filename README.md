# Mean Teacher SSL — RA Bone Erosion Segmentation (ICISS 2026)

Pipeline semi-supervised learning untuk segmentasi erosi tulang pada radiografi RA.
Dataset: RAM-H1200 | Conference target: ICISS 2026 (IEEE Xplore + Scopus)

## Struktur
```
iciss2026/
├── src/
│   ├── config.py          ← Hyperparameter + PROFILES (sanity/local/runpod)
│   ├── dataset.py         ← DataLoader RAM-H1200 + COCO RLE decoder (+ negatives)
│   ├── augmentation.py    ← Weak/Strong augmentation untuk Mean Teacher
│   ├── model.py           ← UNet++ EfficientNet-B4, student-teacher, EMA
│   ├── losses.py          ← Dice+BCE (pos_weight) supervised + MSE consistency
│   └── metrics.py         ← DSC, IoU, HD95, Precision, Recall
├── train.py               ← Main training script (AMP-ready)
├── sanity_check.py        ← Jalankan ini dulu sebelum training!
└── requirements.txt
```

## Cara Pakai

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Sanity check
```bash
python sanity_check.py
```
Pastikan semua [PASS] sebelum lanjut.

### 3. Training — pilih profil lewat environment variable

Tidak perlu edit `config.py` tiap pindah mesin. Pilih profil dengan `ICISS_PROFILE`:

```bash
# PC lokal — sanity cek cepat (default, eval=student biar progres langsung kelihatan)
python train.py

# PC lokal — full run optimal RTX 3060 12GB (AMP fp16, IMG512/batch4)
ICISS_PROFILE=local python train.py

# RunPod — RTX 5090 32GB / 15 vCPU (AMP bf16, IMG512/batch16)
ICISS_PROFILE=runpod python train.py
```

### 4. Evaluasi checkpoint
```bash
python train.py --eval-only --checkpoint checkpoints/best_model.pth
```

## Profil (didefinisikan di `src/config.py` → `PROFILES`)

| Field            | `sanity` (default) | `local` (RTX 3060) | `runpod` (RTX 5090) |
|------------------|--------------------|--------------------|---------------------|
| EPOCHS           | 10                 | 150                | 150                 |
| IMG_SIZE         | 256                | 512                | 512                 |
| BATCH_SIZE       | 2                  | 4                  | 16                  |
| NUM_WORKERS      | 0                  | 8                  | 12                  |
| LR               | 1e-4               | 1.5e-4             | 3e-4                |
| EMA_DECAY        | 0.99               | 0.999              | 0.999               |
| EVAL_MODEL       | student            | teacher            | teacher             |
| USE_AMP / dtype  | off                | fp16               | bf16                |
| STEPS_PER_EPOCH  | labeled            | unlabeled          | unlabeled           |

`sanity` = nilai default `Config` (cocok untuk cek pipeline cepat di PC tanpa GPU besar).

## Override per-field (tanpa ubah profil)

Format: `ICISS_<NAMA_FIELD>=<nilai>`. Tipe dikonversi otomatis (bool/int/float/Path).

```bash
# Path dataset di RunPod beda saat di-mount (TRAIN/VAL/TEST_DIR ikut menyesuaikan)
ICISS_PROFILE=runpod ICISS_DATA_ROOT=/workspace/RAM-H1200/Segmentation python train.py

# Dorong batch lebih tinggi di 5090 (32GB)
ICISS_PROFILE=runpod ICISS_BATCH_SIZE=24 python train.py

# Ablation: ikutkan gambar tanpa erosi sebagai negative sample
ICISS_PROFILE=local ICISS_INCLUDE_NEGATIVES=true ICISS_NEGATIVE_AS=labeled python train.py
```

## Knob penting di `config.py`

| Knob                  | Arti                                                                 |
|-----------------------|----------------------------------------------------------------------|
| `POS_WEIGHT`          | Bobot kelas positif (erosi) di BCE; tangani imbalance ~5000:1 (default 100). |
| `DICE_WEIGHT/BCE_WEIGHT` | Komposisi supervised loss (default 0.7 / 0.3).                    |
| `STEPS_PER_EPOCH`     | `"labeled"` \| `"unlabeled"` \| int. `"unlabeled"` = semua data unlabeled terpakai tiap epoch. |
| `INCLUDE_NEGATIVES` / `NEGATIVE_AS` | Ikutkan gambar tanpa erosi (mask kosong) ke pool `"unlabeled"` / `"labeled"`. |
| `EVAL_MODEL`          | Model untuk eval + seleksi checkpoint: `"student"` (run pendek) / `"teacher"` (full run). |
| `EMA_DECAY`           | 0.99 untuk run pendek (teacher cepat menyusul), 0.999 untuk full run. |
| `USE_AMP` / `AMP_DTYPE` | Mixed precision. `fp16` perlu GradScaler (otomatis), `bfloat16` tidak. ~2× hemat VRAM. |

> Catatan: val/test selalu dievaluasi pada gambar beranotasi saja (positif), supaya negatives tidak meng-inflasi DSC.

## Checklist sebelum RunPod
- [ ] `python sanity_check.py` semua PASS di lokal
- [ ] Pilih profil: `ICISS_PROFILE=runpod` (atau override field sesuai GPU)
- [ ] Dataset RAM-H1200 sudah di-upload/mount, set `ICISS_DATA_ROOT` jika path-nya beda
- [ ] `pip install -r requirements.txt` di environment RunPod
- [ ] GPU mendukung bf16 (RTX 30xx/40xx/50xx, A100). Kalau ragu, pakai `ICISS_AMP_DTYPE=float16`.
