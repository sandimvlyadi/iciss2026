"""
dataset.py
DataLoader untuk RAM-H1200 Segmentation task.
Support: BMP images + COCO RLE annotations (be / bone).
Menghasilkan dua loader: labeled dan unlabeled untuk Mean Teacher.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask_util
from torch.utils.data import DataLoader, Dataset

from src.augmentation import get_strong_aug, get_val_aug, get_weak_aug
from src.config import cfg


# ─── COCO RLE Utilities ───────────────────────────────────────────────────────

def load_coco_json(json_path: Path) -> Dict:
    """Load dan index COCO JSON by image filename."""
    with open(json_path, "r") as f:
        data = json.load(f)

    # Index images: id → filename
    id_to_filename = {img["id"]: img["file_name"] for img in data["images"]}
    id_to_hw      = {img["id"]: (img["height"], img["width"]) for img in data["images"]}

    # Index annotations: filename → list of annotations
    filename_to_annots: Dict[str, List] = {}
    for ann in data["annotations"]:
        fname = id_to_filename[ann["image_id"]]
        filename_to_annots.setdefault(fname, []).append(ann)

    return filename_to_annots, id_to_hw


def decode_rle_to_mask(annotation: Dict, height: int, width: int) -> np.ndarray:
    """
    Decode satu annotation COCO RLE menjadi binary mask (H, W) uint8.
    Support: compressed RLE dict {"counts": ..., "size": ...}
    """
    seg = annotation["segmentation"]

    if isinstance(seg, dict):
        # Compressed RLE (format RAM-H1200)
        rle = {
            "counts": seg["counts"],
            "size":   seg["size"],   # [H, W]
        }
        # pycocotools expects bytes counts jika string
        if isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode()
        mask = coco_mask_util.decode(rle)   # (H, W) uint8
    elif isinstance(seg, list):
        # Polygon format (fallback)
        rles = coco_mask_util.frPyObjects(seg, height, width)
        mask = coco_mask_util.decode(coco_mask_util.merge(rles))
    else:
        mask = np.zeros((height, width), dtype=np.uint8)

    return mask.astype(np.uint8)


def build_combined_mask(annots: List[Dict], height: int, width: int) -> np.ndarray:
    """
    Gabungkan semua annotation untuk satu gambar menjadi satu binary mask.
    Pixel = 1 jika ada erosion di lokasi tersebut.
    Beberapa annotation punya 'size' yang tidak konsisten satu sama lain
    (data RAM-H1200), jadi setiap mask individual disamakan ke (height, width)
    sebelum digabung.
    """
    combined = np.zeros((height, width), dtype=np.uint8)
    for ann in annots:
        seg = ann["segmentation"]
        if isinstance(seg, dict) and "size" in seg:
            ann_h, ann_w = seg["size"][0], seg["size"][1]
        else:
            ann_h, ann_w = height, width
        m = decode_rle_to_mask(ann, ann_h, ann_w)
        if m.shape != (height, width):
            m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        combined = np.maximum(combined, m)
    return combined


# ─── Dataset Base ─────────────────────────────────────────────────────────────

class RAMSegDataset(Dataset):
    """
    Dataset untuk satu split (train / val / test).
    Mengembalikan (image_tensor, mask_tensor, filename).
    """

    def __init__(
        self,
        img_dir: Path,
        annot_file: str,
        indices: Optional[List[int]] = None,
        filenames: Optional[List[str]] = None,
        transform=None,
        img_size: int = 256,
    ):
        self.img_dir   = img_dir
        self.transform = transform
        self.img_size  = img_size

        annot_path = img_dir / annot_file

        if not annot_path.exists():
            raise FileNotFoundError(f"Annotation tidak ditemukan: {annot_path}")

        self.annot_map, self.hw_map = load_coco_json(annot_path)

        # Prioritas: daftar filename eksplisit (boleh berisi gambar negatif tanpa
        # anotasi → mask kosong). Jika tidak, fallback ke gambar yg punya anotasi.
        if filenames is not None:
            self.filenames = list(filenames)
        else:
            all_fnames = sorted(self.annot_map.keys())
            if indices is not None:
                self.filenames = [all_fnames[i] for i in indices]
            else:
                self.filenames = all_fnames

    def __len__(self) -> int:
        return len(self.filenames)

    def _load_image(self, fname: str) -> np.ndarray:
        img_path = self.img_dir / fname
        # BMP → RGB via PIL (aman untuk semua bit depth)
        img = Image.open(img_path).convert("RGB")
        img = np.array(img)   # (H, W, 3) uint8
        return img

    def _load_mask(self, fname: str, target_hw: Tuple[int, int]) -> np.ndarray:
        # Kanvas mask harus selalu mengikuti dimensi gambar asli — beberapa
        # annotation di RAM-H1200 punya 'size' yang tidak konsisten dengan
        # gambar atau dengan annotation lain untuk gambar yang sama.
        # Gambar negatif (tak ada di annot_map) → mask kosong otomatis.
        annots = self.annot_map.get(fname, [])
        h, w = target_hw
        mask = build_combined_mask(annots, h, w)
        return mask   # (H, W) uint8 {0, 1}

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        fname = self.filenames[idx]
        image = self._load_image(fname)   # (H, W, 3) uint8
        mask  = self._load_mask(fname, image.shape[:2])    # (H, W) uint8

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]   # sudah ter-normalisasi (A.Normalize)
            mask  = augmented["mask"]
            # Image sudah di-skala oleh A.Normalize → JANGAN bagi 255 lagi.
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        else:
            # Path tanpa augmentasi: image masih uint8 [0,255] → perlu /255.
            image = cv2.resize(image, (self.img_size, self.img_size))
            mask  = cv2.resize(mask,  (self.img_size, self.img_size),
                               interpolation=cv2.INTER_NEAREST)
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        mask = torch.from_numpy(mask).unsqueeze(0).float()  # (1, H, W)

        return image, mask, fname


# ─── Unlabeled Dataset (tanpa mask) ─────────────────────────────────────────

class RAMUnlabeledDataset(Dataset):
    """
    Dataset untuk data unlabeled — hanya gambar, tanpa mask.
    Digunakan oleh Mean Teacher (teacher branch).
    Mengembalikan weak aug dan strong aug dari gambar yang sama.
    """

    def __init__(
        self,
        img_dir: Path,
        annot_file: str,
        indices: Optional[List[int]] = None,
        filenames: Optional[List[str]] = None,
        img_size: int = 256,
    ):
        self.img_dir  = img_dir
        self.img_size = img_size

        # Unlabeled tak butuh mask → boleh berisi gambar negatif juga.
        if filenames is not None:
            self.filenames = list(filenames)
        else:
            annot_path = img_dir / annot_file
            annot_map, _ = load_coco_json(annot_path)
            all_fnames    = sorted(annot_map.keys())
            self.filenames = [all_fnames[i] for i in indices]

        self.weak_aug   = get_weak_aug(img_size)
        self.strong_aug = get_strong_aug(img_size)

    def __len__(self) -> int:
        return len(self.filenames)

    def _load_image(self, fname: str) -> np.ndarray:
        img_path = self.img_dir / fname
        img = Image.open(img_path).convert("RGB")
        return np.array(img)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        fname = self.filenames[idx]
        image = self._load_image(fname)

        # Teacher mendapat weak augmentation
        weak   = self.weak_aug(image=image)["image"]
        # Student mendapat strong augmentation (gambar yang SAMA)
        strong = self.strong_aug(image=image)["image"]

        # weak/strong aug sudah memanggil A.Normalize → JANGAN bagi 255 lagi.
        def to_tensor(x):
            return torch.from_numpy(x).permute(2, 0, 1).float()

        return to_tensor(weak), to_tensor(strong), fname


# ─── Factory Function ─────────────────────────────────────────────────────────

def make_dataloaders(cfg) -> Dict[str, DataLoader]:
    """
    Buat semua DataLoader sekaligus.
    Returns dict: {labeled, unlabeled, val, test}
    """
    annot_path = cfg.TRAIN_DIR / cfg.ANNOT_FILE
    annot_map, _ = load_coco_json(annot_path)
    pos_fnames = sorted(annot_map.keys())   # gambar yang punya erosi

    # Negatives: gambar .bmp yang tidak punya anotasi erosi
    neg_fnames: List[str] = []
    if getattr(cfg, "INCLUDE_NEGATIVES", False):
        annot_set  = set(pos_fnames)
        all_imgs   = sorted(p.name for p in cfg.TRAIN_DIR.glob("*.bmp"))
        neg_fnames = [f for f in all_imgs if f not in annot_set]

    # Debug mode: pakai sedikit gambar saja
    if cfg.DEBUG:
        pos_fnames = pos_fnames[:min(10, len(pos_fnames))]
        neg_fnames = neg_fnames[:min(4, len(neg_fnames))]
        print(f"[DEBUG] Menggunakan {len(pos_fnames)} positif + {len(neg_fnames)} negatif.")

    # Split positif → labeled / unlabeled
    random.seed(cfg.RANDOM_SEED)
    idx = list(range(len(pos_fnames)))
    random.shuffle(idx)
    n_labeled        = max(1, int(len(pos_fnames) * cfg.LABELED_RATIO))
    labeled_fnames   = [pos_fnames[i] for i in idx[:n_labeled]]
    unlabeled_fnames = [pos_fnames[i] for i in idx[n_labeled:]]

    # Routing negatives sesuai config
    if neg_fnames:
        if getattr(cfg, "NEGATIVE_AS", "unlabeled") == "labeled":
            labeled_fnames = labeled_fnames + neg_fnames
        else:
            unlabeled_fnames = unlabeled_fnames + neg_fnames

    print(f"[DataLoader] Train positif: {len(pos_fnames)} | Negatif: {len(neg_fnames)} "
          f"(as {getattr(cfg, 'NEGATIVE_AS', 'unlabeled')}) | "
          f"Labeled: {len(labeled_fnames)} | Unlabeled: {len(unlabeled_fnames)}")

    # Dataset
    train_weak_aug = get_weak_aug(cfg.IMG_SIZE)
    val_aug        = get_val_aug(cfg.IMG_SIZE)

    labeled_ds   = RAMSegDataset(cfg.TRAIN_DIR, cfg.ANNOT_FILE,
                                 filenames=labeled_fnames, transform=train_weak_aug,
                                 img_size=cfg.IMG_SIZE)
    unlabeled_ds = RAMUnlabeledDataset(cfg.TRAIN_DIR, cfg.ANNOT_FILE,
                                       filenames=unlabeled_fnames, img_size=cfg.IMG_SIZE)

    # Val & Test (pakai semua)
    # Cek apakah val dir ada
    val_ds = None
    if cfg.VAL_DIR.exists() and (cfg.VAL_DIR / cfg.ANNOT_FILE).exists():
        val_ds = RAMSegDataset(cfg.VAL_DIR, cfg.ANNOT_FILE,
                               transform=val_aug, img_size=cfg.IMG_SIZE)
        print(f"[DataLoader] Val: {len(val_ds)} gambar")
    else:
        print("[DataLoader] Val dir tidak ditemukan, skip.")

    test_ds = RAMSegDataset(cfg.TEST_DIR, cfg.ANNOT_FILE,
                            transform=val_aug, img_size=cfg.IMG_SIZE)
    print(f"[DataLoader] Test: {len(test_ds)} gambar")

    loaders = {
        "labeled": DataLoader(labeled_ds, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, num_workers=cfg.NUM_WORKERS,
                              drop_last=True),
        "unlabeled": DataLoader(unlabeled_ds, batch_size=cfg.BATCH_SIZE,
                                shuffle=True, num_workers=cfg.NUM_WORKERS,
                                drop_last=True),
        "test": DataLoader(test_ds, batch_size=1,
                           shuffle=False, num_workers=cfg.NUM_WORKERS),
    }

    if val_ds:
        loaders["val"] = DataLoader(val_ds, batch_size=1,
                                    shuffle=False, num_workers=cfg.NUM_WORKERS)

    return loaders
