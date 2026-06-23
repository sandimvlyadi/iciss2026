"""
augmentation.py
Weak augmentation (teacher) dan Strong augmentation (student) untuk Mean Teacher SSL.
Prinsip: teacher selalu dapat transformasi ringan → pseudo-label lebih stabil.
         student dapat transformasi berat → model harus lebih robust.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_weak_aug(img_size: int) -> A.Compose:
    """
    Weak augmentation: digunakan untuk labeled training dan teacher inference.
    Hanya flip + rotasi kecil + normalize.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet stats
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_strong_aug(img_size: int) -> A.Compose:
    """
    Strong augmentation: digunakan untuk student pada unlabeled data.
    Lebih agresif untuk memaksa model belajar fitur invariant.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=30, p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.2, rotate_limit=20, p=0.5
        ),
        A.OneOf([
            A.ElasticTransform(alpha=80, sigma=10, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
        ], p=0.3),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.3),
        # Coarse Dropout (seperti Cutout) — untuk melatih robustness
        A.CoarseDropout(
            max_holes=8, max_height=img_size // 8, max_width=img_size // 8,
            min_holes=4, fill_value=0, p=0.3
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_val_aug(img_size: int) -> A.Compose:
    """
    Val/Test augmentation: hanya resize dan normalize.
    Tidak ada randomness — untuk evaluasi yang reproducible.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
