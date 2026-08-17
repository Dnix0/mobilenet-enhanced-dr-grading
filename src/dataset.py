from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False


CLASS_NAME_TO_LABEL = {
    "0_normal": 0,
    "0_healthy": 0,
    "1_mild": 1,
    "2_moderate": 2,
    "3_severe": 3,
    "3_sever": 3,
    "4_proliferative": 4,
    "4_proliferate": 4,
    "healthy": 0,
    "normal": 0,
    "no_dr": 0,
    "mild": 1,
    "moderate": 2,
    "severe": 3,
    "sever": 3,
    "proliferative": 4,
    "proliferate": 4,
    "proliferative_dr": 4,
}

DEFAULT_CLASS_NAMES = [
    "Healthy",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative",
]

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class SplitConfig:
    val_size: float = 0.1
    test_size: float = 0.1
    seed: int = 42


class DRFolderDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        except Exception as e:
            print(f"[WARN] CUDA seed 설정 실패: {e}")


# =========================
# CLAHE
# =========================
def apply_clahe(
    img: Image.Image,
    clip_limit: float = 2.0,
    tile_grid_size=(8, 8),
) -> Image.Image:
    img_np = np.array(img.convert("RGB"))
    if CV2_AVAILABLE:
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_clahe = clahe.apply(l_channel)
        lab_clahe = cv2.merge((l_clahe, a_channel, b_channel))
        img_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img_clahe)
    return ImageOps.autocontrast(img.convert("RGB"))


class CLAHETransform:
    def __init__(self, p: float = 0.5, clip_limit: float = 2.0, tile_grid_size=(8, 8)):
        self.p = p
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        if random.random() < self.p:
            return apply_clahe(
                img,
                clip_limit=self.clip_limit,
                tile_grid_size=self.tile_grid_size,
            )
        return img


# =========================
# Ben Graham
# =========================
def apply_ben_graham(
    img: Image.Image,
    sigma: float = 10.0,
    alpha: float = 4.0,
    beta: float = -4.0,
    gamma: float = 128.0,
) -> Image.Image:
    img_np = np.array(img.convert("RGB"))
    if CV2_AVAILABLE:
        blur = cv2.GaussianBlur(img_np, (0, 0), sigmaX=sigma)
        processed = cv2.addWeighted(img_np, alpha, blur, beta, gamma)
        processed = np.clip(processed, 0, 255).astype(np.uint8)
        return Image.fromarray(processed)
    return ImageOps.autocontrast(img.convert("RGB"))


class BenGrahamTransform:
    def __init__(
        self,
        sigma: float = 10.0,
        alpha: float = 4.0,
        beta: float = -4.0,
        gamma: float = 128.0,
    ):
        self.sigma = sigma
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def __call__(self, img):
        return apply_ben_graham(
            img,
            sigma=self.sigma,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
        )


# =========================
# Transform
# =========================
def get_transforms(
    img_size: int = 384,
    use_clahe: bool = False,
    clahe_p: float = 0.5,
    use_ben_graham: bool = False,
    ben_graham_sigma: float = 10.0,
):
    # CropWeak 실험 버전
    # 기존 scale=(0.85, 1.0), ratio=(0.95, 1.05)보다 약하게 설정
    # 목적: 주변부/미세 병변이 crop 과정에서 잘리는 위험 완화
    train_ops = [
        transforms.RandomResizedCrop(
            size=img_size,
            scale=(0.90, 1.0),
            ratio=(0.97, 1.03),
        ),
    ]

    if use_ben_graham:
        train_ops.append(BenGrahamTransform(sigma=ben_graham_sigma))

    if use_clahe:
        train_ops.append(
            CLAHETransform(
                p=clahe_p,
                clip_limit=2.0,
                tile_grid_size=(8, 8),
            )
        )

    train_ops.extend([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.03, 0.03),
            scale=(0.95, 1.05),
        ),
        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.15,
            hue=0.03,
        ),
        transforms.ToTensor(),
    ])

    train_tf = transforms.Compose(train_ops)

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    return train_tf, eval_tf


# =========================
# Dataset Utility
# =========================
def _infer_label_from_dirname(dirname: str) -> int:
    key = dirname.lower().strip()
    if key in CLASS_NAME_TO_LABEL:
        return CLASS_NAME_TO_LABEL[key]
    if key and key[0].isdigit():
        digit = int(key[0])
        if digit in [0, 1, 2, 3, 4]:
            return digit
    raise ValueError(f"클래스 폴더 이름을 해석할 수 없습니다: {dirname}")


def _collect_samples_from_class_dirs(root: Path) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    if not root.exists():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {root}")

    class_dirs = [p for p in root.iterdir() if p.is_dir()]
    if not class_dirs:
        raise ValueError(f"클래스 폴더를 찾지 못했습니다: {root}")

    for class_dir in sorted(class_dirs):
        label = _infer_label_from_dirname(class_dir.name)
        for img_path in class_dir.rglob("*"):
            if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                samples.append((str(img_path), label))

    return samples


def _split_samples_stratified(samples: List[Tuple[str, int]], config: SplitConfig):
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=config.test_size,
        random_state=config.seed,
        stratify=labels,
    )

    val_ratio = config.val_size / (1.0 - config.test_size)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths,
        train_labels,
        test_size=val_ratio,
        random_state=config.seed,
        stratify=train_labels,
    )

    return (
        list(zip(train_paths, train_labels)),
        list(zip(val_paths, val_labels)),
        list(zip(test_paths, test_labels)),
    )


# =========================
# Main Loader
# =========================
def create_dataloaders_from_folders(
    data_root: str,
    batch_size: int = 8,
    num_workers: int = 0,
    img_size: int = 384,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
    class_names: Optional[List[str]] = None,
    use_clahe: bool = False,
    clahe_p: float = 0.5,
    use_ben_graham: bool = False,
    ben_graham_sigma: float = 10.0,
):
    set_seed(seed)
    data_root = Path(data_root)

    train_tf, eval_tf = get_transforms(
        img_size=img_size,
        use_clahe=use_clahe,
        clahe_p=clahe_p,
        use_ben_graham=use_ben_graham,
        ben_graham_sigma=ben_graham_sigma,
    )

    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    if train_dir.exists() and val_dir.exists() and test_dir.exists():
        train_samples = _collect_samples_from_class_dirs(train_dir)
        val_samples = _collect_samples_from_class_dirs(val_dir)
        test_samples = _collect_samples_from_class_dirs(test_dir)
    else:
        all_samples = _collect_samples_from_class_dirs(data_root)
        train_samples, val_samples, test_samples = _split_samples_stratified(
            all_samples,
            SplitConfig(val_size=val_size, test_size=test_size, seed=seed),
        )

    train_ds = DRFolderDataset(train_samples, transform=train_tf)
    val_ds = DRFolderDataset(val_samples, transform=eval_tf)
    test_ds = DRFolderDataset(test_samples, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    class_names = class_names or DEFAULT_CLASS_NAMES
    split_counts = {
        "train": len(train_samples),
        "val": len(val_samples),
        "test": len(test_samples),
    }

    return train_loader, val_loader, test_loader, class_names, split_counts
