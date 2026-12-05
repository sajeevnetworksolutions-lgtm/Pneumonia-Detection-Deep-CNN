"""
Data Preprocessing, Augmentation & PyTorch Dataset Engine
Implements Section 7 of the M.Tech Dissertation Synopsis:
- ITU-R BT.601 Luminance Grayscale Conversion: I_gray = 0.299*R + 0.587*G + 0.114*B
- Bicubic Spatial Rescaling to 150 x 150 x 1 (or 224 x 224 x 1 for ablation)
- Floating-point Min-Max Normalization: X_hat = I / 255.0 in [0.0, 1.0]
- Affine Geometric Data Augmentation (Training split only):
    * Random Rotation: theta in [-20 deg, +20 deg]
    * Random Scaling (Zoom): scale in [0.8, 1.2]
    * Width & Height Shift: dx, dy in [-10%, +10%]
    * Horizontal Flip: 50% probability
"""

import hashlib
import io
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def rgb_to_clinical_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """
    Computes ITU-R BT.601 standard single-channel luminance array:
    I_gray(x, y) = 0.299 * R + 0.587 * G + 0.114 * B
    """
    if len(image_rgb.shape) == 2:
        return image_rgb.astype(np.float32)

    r = image_rgb[:, :, 0].astype(np.float32)
    g = image_rgb[:, :, 1].astype(np.float32)
    b = image_rgb[:, :, 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def load_image_grayscale(path_or_bytes) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Loads an image from path, bytes, PIL Image, or ndarray into float32 grayscale [0, 255]."""
    if isinstance(path_or_bytes, str):
        with Image.open(path_or_bytes) as pil_img:
            raw_np = np.array(pil_img.convert("RGB"))
    elif isinstance(path_or_bytes, (bytes, bytearray)):
        with Image.open(io.BytesIO(path_or_bytes)) as pil_img:
            raw_np = np.array(pil_img.convert("RGB"))
    elif isinstance(path_or_bytes, Image.Image):
        raw_np = np.array(path_or_bytes.convert("RGB"))
    elif isinstance(path_or_bytes, np.ndarray):
        if len(path_or_bytes.shape) == 2:
            raw_np = np.stack([path_or_bytes] * 3, axis=-1)
        elif path_or_bytes.shape[2] == 4:
            raw_np = path_or_bytes[:, :, :3]
        else:
            raw_np = path_or_bytes
    else:
        raise ValueError(f"Unsupported image input type: {type(path_or_bytes)}")

    orig_h, orig_w = raw_np.shape[:2]
    gray_full = rgb_to_clinical_grayscale(raw_np)
    return gray_full, (orig_h, orig_w)


def preprocess_radiograph(image_input, target_size: Tuple[int, int] = (150, 150)) -> dict:
    """
    Standardizes raw heterogeneous radiographs:
    1. Converts to ITU-R BT.601 grayscale luminance array.
    2. Performs bicubic spatial resizing to target_size (default 150 x 150).
    3. Clips overshoot and normalizes pixel intensities to [0.0, 1.0].

    Returns:
        dict with 'tensor' (1, 1, H, W), 'normalized_np' (H, W),
        'display_np' uint8 (orig_H, orig_W), and 'original_shape'.
    """
    gray_full, (orig_h, orig_w) = load_image_grayscale(image_input)

    # Bicubic spatial rescaling (clipped to [0, 255] to avoid bicubic ringing overshoot)
    resized_gray = cv2.resize(gray_full, target_size, interpolation=cv2.INTER_CUBIC)
    resized_gray = np.clip(resized_gray, 0.0, 255.0)

    # Min-max normalization to [0.0, 1.0]
    normalized_img = (resized_gray / 255.0).astype(np.float32)

    tensor = torch.from_numpy(normalized_img).unsqueeze(0).unsqueeze(0)
    display_img = np.clip(gray_full, 0, 255).astype(np.uint8)

    return {
        "tensor": tensor,
        "normalized_np": normalized_img,
        "display_np": display_img,
        "original_shape": (orig_h, orig_w),
    }


def apply_affine_augmentation(img_norm: np.ndarray, rng: Optional[np.random.Generator] = None, seed: Optional[int] = None) -> np.ndarray:
    """
    Applies composite affine geometric transformations per Section 7.B & Objective 2:
    - Horizontal Flip: 50% probability
    - Random Rotation: [-20 deg, +20 deg]
    - Random Scaling (Zoom): [0.8, 1.2]
    - Width & Height Shift: [-10%, +10%]
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    h, w = img_norm.shape[:2]

    out = img_norm
    if rng.random() > 0.5:
        out = cv2.flip(out, 1)

    angle = float(rng.uniform(-20.0, 20.0))
    scale = float(rng.uniform(0.8, 1.2))
    dx = float(rng.uniform(-0.10 * w, 0.10 * w))
    dy = float(rng.uniform(-0.10 * h, 0.10 * h))

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, scale)
    rot_mat[0, 2] += dx
    rot_mat[1, 2] += dy

    augmented = cv2.warpAffine(
        out,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return np.clip(augmented, 0.0, 1.0).astype(np.float32)


class CXRDataset(Dataset):
    """
    Memory-cached PyTorch Dataset for Chest Radiographs.
    Loads and bicubic-resizes images once into uint8 arrays (or float32 normalized),
    applying affine augmentation strictly when `augment=True` (training split only).
    """

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        target_size: Tuple[int, int] = (150, 150),
        augment: bool = False,
        seed: int = 42,
        cache_dir: Optional[str] = None,
    ):
        assert len(image_paths) == len(labels)
        self.image_paths = list(image_paths)
        self.labels = np.array(labels, dtype=np.float32)
        self.target_size = target_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        cache_file = None
        if cache_dir and len(self.image_paths) > 50:
            os.makedirs(cache_dir, exist_ok=True)
            key_str = f"{target_size[0]}x{target_size[1]}|" + "|".join(self.image_paths)
            cache_hash = hashlib.md5(key_str.encode("utf-8")).hexdigest()[:16]
            cache_file = os.path.join(cache_dir, f"resized_{target_size[0]}x{target_size[1]}_{len(self.image_paths)}_{cache_hash}.npy")

        if cache_file and os.path.exists(cache_file):
            self.images_uint8 = np.load(cache_file)
        else:
            cached = []
            for p in self.image_paths:
                gray_full, _ = load_image_grayscale(p)
                resized = cv2.resize(gray_full, target_size, interpolation=cv2.INTER_CUBIC)
                cached.append(np.clip(resized, 0, 255).astype(np.uint8))
            self.images_uint8 = np.stack(cached, axis=0) if cached else np.zeros((0, *target_size), dtype=np.uint8)
            if cache_file and len(cached) > 0:
                np.save(cache_file, self.images_uint8)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images_uint8[idx].astype(np.float32) / 255.0
        if self.augment:
            img = apply_affine_augmentation(img, rng=self.rng)
        tensor = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return tensor, label
