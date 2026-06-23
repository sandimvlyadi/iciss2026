"""
train.py
Main training script Mean Teacher Semi-Supervised Learning
untuk segmentasi erosi tulang RA (RAM-H1200).

Cara pakai:
  # Sanity check lokal (DEBUG=True di config.py, 3 epoch saja):
  python train.py

  # Full training (ubah DEBUG=False, EPOCHS=150, BATCH_SIZE=8 di config.py):
  python train.py

  # Hanya evaluasi checkpoint:
  python train.py --eval-only --checkpoint checkpoints/best_model.pth

  # Lanjut setelah crash/mati mendadak (resume dari checkpoints/last.pth):
  python train.py --resume
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# ── Import local modules ───────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.config import cfg
from src.dataset import make_dataloaders
from src.losses import MeanTeacherLoss
from src.metrics import MetricTracker
from src.model import (
    build_student_teacher,
    count_parameters,
    sigmoid_rampup,
    update_teacher_ema,
)


# ─── Logging ──────────────────────────────────────────────────────────────────

def setup_dirs():
    cfg.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.LOG_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ─── Durable / atomic writes (tahan mati mendadak) ──────────────────────────────
# Tulis ke file .tmp di direktori yang sama, fsync, lalu os.replace (atomik di OS).
# Kalau power dicabut di tengah penulisan, file lama tetap utuh — bukan 0 byte/korup.

def atomic_save_json(obj, path: Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_save_torch(obj, path: Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ─── One Training Epoch ───────────────────────────────────────────────────────

def train_one_epoch(
    student, teacher, loaders, optimizer, criterion, epoch, device, scaler=None
) -> dict:
    student.train()
    teacher.eval()   # teacher selalu eval mode

    amp_dtype = getattr(torch, getattr(cfg, "AMP_DTYPE", "float16"))

    labeled_iter   = iter(loaders["labeled"])
    unlabeled_iter = iter(loaders["unlabeled"])

    # Hitung berapa step per epoch sesuai kebijakan config.
    policy = getattr(cfg, "STEPS_PER_EPOCH", "labeled")
    if policy == "unlabeled":
        n_steps = len(loaders["unlabeled"])
    elif isinstance(policy, int):
        n_steps = policy
    else:  # "labeled" (default) = perilaku lama (min, krn labeled selalu lebih pendek)
        n_steps = len(loaders["labeled"])

    # Rampup weight consistency
    cons_w = sigmoid_rampup(epoch, cfg.CONSISTENCY_RAMPUP) * cfg.CONSISTENCY_WEIGHT

    epoch_losses = {"total": 0.0, "supervised": 0.0, "consistency": 0.0}

    pbar = tqdm(range(n_steps), desc=f"Epoch {epoch+1}/{cfg.EPOCHS}", leave=False)

    for step in pbar:
        # ── Ambil batch ───────────────────────────────────────────────────
        try:
            imgs_l, masks_l, _ = next(labeled_iter)
        except StopIteration:
            labeled_iter = iter(loaders["labeled"])
            imgs_l, masks_l, _ = next(labeled_iter)

        try:
            imgs_weak, imgs_strong, _ = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(loaders["unlabeled"])
            imgs_weak, imgs_strong, _ = next(unlabeled_iter)

        imgs_l      = imgs_l.to(device)
        masks_l     = masks_l.to(device)
        imgs_weak   = imgs_weak.to(device)
        imgs_strong = imgs_strong.to(device)

        # ── Forward + loss (autocast jika AMP aktif) ──────────────────────
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=amp_dtype,
                            enabled=cfg.USE_AMP):
            # Teacher → pseudo-mask dari weak augmentation
            with torch.no_grad():
                teacher_logits = teacher(imgs_weak)
                teacher_probs  = torch.sigmoid(teacher_logits)  # soft pseudo-mask

            # Student forward
            student_labeled_logits   = student(imgs_l)
            student_unlabeled_logits = student(imgs_strong)  # strong aug

            loss_dict = criterion(
                student_labeled_logits   = student_labeled_logits,
                labeled_masks            = masks_l,
                student_unlabeled_logits = student_unlabeled_logits,
                teacher_unlabeled_probs  = teacher_probs,
                consistency_weight       = cons_w,
            )

        # ── Backward (lewat GradScaler jika AMP fp16) ─────────────────────
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_dict["total"]).backward()
            scaler.unscale_(optimizer)   # unscale dulu sebelum clip
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict["total"].backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()

        # ── EMA update teacher ────────────────────────────────────────────
        update_teacher_ema(student, teacher, alpha=cfg.EMA_DECAY)

        # ── Akumulasi loss ────────────────────────────────────────────────
        for k in epoch_losses:
            epoch_losses[k] += loss_dict[k].item()

        pbar.set_postfix({
            "sup":  f"{loss_dict['supervised'].item():.4f}",
            "cons": f"{loss_dict['consistency'].item():.4f}",
            "λ":    f"{cons_w:.3f}",
        })

    # Rata-rata loss per epoch
    for k in epoch_losses:
        epoch_losses[k] /= n_steps

    return epoch_losses


# ─── Evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, desc="Eval") -> dict:
    model.eval()
    tracker = MetricTracker()

    amp_dtype = getattr(torch, getattr(cfg, "AMP_DTYPE", "float16"))
    for imgs, masks, _ in tqdm(loader, desc=desc, leave=False):
        imgs  = imgs.to(device)
        masks = masks.to(device)

        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=cfg.USE_AMP):
            logits = model(imgs)
        tracker.update(logits, masks)

    return tracker.compute()


# ─── Training Loop ────────────────────────────────────────────────────────────

def train(args=None):
    setup_dirs()

    log(f"Profile: {getattr(cfg, 'PROFILE', 'sanity')}")
    log(f"Device : {cfg.DEVICE}")
    log(f"IMG_SIZE: {cfg.IMG_SIZE} | BATCH: {cfg.BATCH_SIZE} | EPOCHS: {cfg.EPOCHS}")
    log(f"DEBUG mode: {cfg.DEBUG}")
    log(f"LABELED_RATIO: {cfg.LABELED_RATIO} | EMA_DECAY: {cfg.EMA_DECAY}")

    # ── Data ──────────────────────────────────────────────────────────────────
    log("Loading dataset...")
    loaders = make_dataloaders(cfg)

    # ── Model ─────────────────────────────────────────────────────────────────
    log("Building model...")
    student, teacher = build_student_teacher(cfg.DEVICE)
    log(f"Parameters → {count_parameters(student)}")

    if args and args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=cfg.DEVICE)
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        log(f"Loaded checkpoint: {args.checkpoint}")

    if args and args.eval_only:
        log(f"Eval-only mode (model: {cfg.EVAL_MODEL})...")
        eval_net = {"student": student, "teacher": teacher}[cfg.EVAL_MODEL]
        split = "val" if "val" in loaders else "test"
        metrics = evaluate(eval_net, loaders[split], cfg.DEVICE, desc=split.upper())
        log(f"Results [{split}]: DSC={metrics['dsc']:.4f} | IoU={metrics['iou']:.4f} | HD95={metrics['hd95']:.2f}")
        return

    # ── Optimizer & Scheduler ─────────────────────────────────────────────────
    optimizer = optim.AdamW(
        student.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = MeanTeacherLoss()

    # ── Mixed precision (AMP) ──────────────────────────────────────────────────
    # GradScaler hanya diperlukan untuk fp16; bf16 aman tanpa scaler.
    use_scaler = cfg.USE_AMP and cfg.AMP_DTYPE == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    log(f"AMP: {cfg.USE_AMP} (dtype={cfg.AMP_DTYPE}, scaler={use_scaler})")

    # ── Pilih model untuk evaluasi & seleksi checkpoint (configurable) ─────────
    eval_models = {"student": student, "teacher": teacher}
    eval_net    = eval_models[cfg.EVAL_MODEL]
    log(f"Eval model: {cfg.EVAL_MODEL}")

    # ── History ───────────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_dsc": [], "val_iou": [], "val_hd95": []}
    best_dsc = 0.0
    start_epoch = 0
    last_path = cfg.CKPT_DIR / "last.pth"

    # ── Resume dari last.pth (jika diminta) ─────────────────────────────────────
    if args and getattr(args, "resume", False):
        if last_path.exists():
            ck = torch.load(last_path, map_location=cfg.DEVICE)
            student.load_state_dict(ck["student"])
            teacher.load_state_dict(ck["teacher"])
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            if ck.get("scaler") is not None and scaler is not None:
                scaler.load_state_dict(ck["scaler"])
            history     = ck.get("history", history)
            best_dsc    = ck.get("best_dsc", 0.0)
            start_epoch = ck.get("epoch", 0)        # epoch terakhir yg SELESAI
            # Pulihkan RNG state agar augmentasi/shuffle deterministik lanjut
            rng = ck.get("rng")
            if rng:
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                if rng.get("cuda") is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(rng["cuda"])
            log(f"Resumed from {last_path} → lanjut dari epoch {start_epoch+1} (best_dsc={best_dsc:.4f})")
        else:
            log(f"--resume diminta tapi {last_path} tidak ada; mulai dari awal.")

    # ── Main Loop ─────────────────────────────────────────────────────────────
    log("Starting training...")
    for epoch in range(start_epoch, cfg.EPOCHS):
        t_start = time.time()

        # Train
        train_losses = train_one_epoch(
            student, teacher, loaders, optimizer, criterion, epoch, cfg.DEVICE, scaler
        )
        scheduler.step()

        # Evaluate (model sesuai cfg.EVAL_MODEL)
        eval_split  = "val" if "val" in loaders else "test"
        eval_loader = loaders[eval_split]
        metrics = evaluate(eval_net, eval_loader, cfg.DEVICE, desc=eval_split.upper())

        elapsed = time.time() - t_start

        # Log
        log(
            f"Epoch {epoch+1:03d}/{cfg.EPOCHS} | "
            f"Loss: {train_losses['total']:.4f} "
            f"(sup={train_losses['supervised']:.4f}, cons={train_losses['consistency']:.4f}) | "
            f"{eval_split.upper()}: DSC={metrics['dsc']:.4f} IoU={metrics['iou']:.4f} "
            f"HD95={metrics['hd95']:.2f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        # History
        history["train_loss"].append(train_losses["total"])
        history["val_dsc"].append(metrics["dsc"])
        history["val_iou"].append(metrics["iou"])
        history["val_hd95"].append(metrics["hd95"])

        # ── Durable: tulis history tiap epoch (atomic) ───────────────────────
        atomic_save_json(history, cfg.LOG_DIR / "training_history.json")

        # ── Resume checkpoint: last.pth tiap epoch (state lengkap, atomic) ────
        atomic_save_torch({
            "epoch":     epoch + 1,            # jumlah epoch yg sudah SELESAI
            "student":   student.state_dict(),
            "teacher":   teacher.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict() if scaler is not None else None,
            "best_dsc":  best_dsc,
            "history":   history,
            "rng": {
                "python": random.getstate(),
                "numpy":  np.random.get_state(),
                "torch":  torch.get_rng_state(),
                "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }, last_path)

        # Simpan checkpoint terbaik
        if metrics["dsc"] > best_dsc:
            best_dsc = metrics["dsc"]
            ckpt_path = cfg.CKPT_DIR / "best_model.pth"
            atomic_save_torch({
                "epoch":    epoch + 1,
                "student":  student.state_dict(),
                "teacher":  teacher.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_dsc": best_dsc,
                "metrics":  metrics,
                "cfg": {
                    "IMG_SIZE":       cfg.IMG_SIZE,
                    "ENCODER":        cfg.ENCODER,
                    "LABELED_RATIO":  cfg.LABELED_RATIO,
                    "EMA_DECAY":      cfg.EMA_DECAY,
                }
            }, ckpt_path)
            log(f"  → Best model saved (DSC={best_dsc:.4f})")

        # Simpan checkpoint setiap 10 epoch (backup)
        if (epoch + 1) % 10 == 0:
            backup_path = cfg.CKPT_DIR / f"epoch_{epoch+1:03d}.pth"
            atomic_save_torch({
                "epoch":   epoch + 1,
                "student": student.state_dict(),
                "teacher": teacher.state_dict(),
            }, backup_path)

    # ── Final Test Evaluation ─────────────────────────────────────────────────
    log("\n" + "="*60)
    log(f"FINAL EVALUATION ON TEST SET (menggunakan {cfg.EVAL_MODEL.capitalize()} model)")
    log("="*60)

    # Load best model (bobot model evaluasi sesuai cfg.EVAL_MODEL)
    best_ckpt = torch.load(cfg.CKPT_DIR / "best_model.pth", map_location=cfg.DEVICE)
    eval_net.load_state_dict(best_ckpt[cfg.EVAL_MODEL])

    test_metrics = evaluate(eval_net, loaders["test"], cfg.DEVICE, desc="TEST")
    log(f"TEST RESULTS:")
    log(f"  DSC       : {test_metrics['dsc']:.4f}")
    log(f"  IoU       : {test_metrics['iou']:.4f}")
    log(f"  HD95      : {test_metrics['hd95']:.4f}")
    log(f"  Precision : {test_metrics['precision']:.4f}")
    log(f"  Recall    : {test_metrics['recall']:.4f}")

    # Simpan history (atomic)
    history_path = cfg.LOG_DIR / "training_history.json"
    history["test_metrics"] = test_metrics
    atomic_save_json(history, history_path)
    log(f"History saved: {history_path}")

    return history, test_metrics


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mean Teacher SSL Training")
    parser.add_argument("--eval-only",   action="store_true",
                        help="Hanya evaluasi, tidak training")
    parser.add_argument("--checkpoint",  type=str, default=None,
                        help="Path checkpoint untuk di-load")
    parser.add_argument("--resume",      action="store_true",
                        help="Lanjut training dari checkpoints/last.pth (epoch, optimizer, scheduler, RNG)")
    args = parser.parse_args()

    train(args)
