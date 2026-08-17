"""
train.py

5-class DR grading 학습 스크립트.

지원 모델:
- EnhancedMobileNet
- RETFoundClassifier 또는 timm ViT wrapper

지원 Loss:
- CrossEntropyLoss(label_smoothing 지원)
- FocalLoss
- OrdinalLoss = CrossEntropyLoss(label_smoothing 지원) + ordinal distance penalty
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

# dataset.py 또는 dr_dataset.py 둘 다 대응
try:
    from src.dataset import create_dataloaders_from_folders
except Exception:
    from src.dataset import create_dataloaders_from_folders

from src.model import EnhancedMobileNet, get_optimizer, get_scheduler

try:
    from retfound_model import RETFoundClassifier
except Exception:
    RETFoundClassifier = None


def get_class_names(num_classes: int) -> List[str]:
    if num_classes == 2:
        return ["Normal", "Abnormal"]
    if num_classes == 4:
        return ["Mild", "Moderate", "Severe", "Proliferative"]
    if num_classes == 5:
        return ["Healthy", "Mild", "Moderate", "Severe", "Proliferative"]
    return [f"Class_{i}" for i in range(num_classes)]


def extract_labels_from_dataset(dataset) -> List[int]:
    if hasattr(dataset, "samples"):
        return [int(label) for _, label in dataset.samples]
    if hasattr(dataset, "df") and "label" in dataset.df.columns:
        return dataset.df["label"].astype(int).tolist()
    if hasattr(dataset, "targets"):
        return [int(x) for x in dataset.targets]
    raise ValueError("dataset에서 labels를 추출할 수 없습니다.")


def compute_class_weights(labels: List[int], num_classes: int = 5) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        weights.append(0.0 if cnt == 0 else total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels: List[int], num_classes: int = 5) -> WeightedRandomSampler:
    class_weights = compute_class_weights(labels, num_classes=num_classes).numpy()
    sample_weights = [float(class_weights[int(label)]) for label in labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def make_train_loader_with_sampler(train_dataset, batch_size: int, num_workers: int, num_classes: int = 5):
    labels = extract_labels_from_dataset(train_dataset)
    sampler = make_weighted_sampler(labels, num_classes=num_classes)
    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_weighted_criterion(train_dataset, num_classes: int, device):
    labels = extract_labels_from_dataset(train_dataset)
    class_weights = compute_class_weights(labels, num_classes=num_classes).to(device)
    return torch.nn.CrossEntropyLoss(weight=class_weights), class_weights


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = torch.nn.functional.cross_entropy(
            logits,
            targets,
            weight=self.alpha,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class OrdinalLoss(torch.nn.Module):
    """
    CrossEntropyLoss(label_smoothing 지원) + ordinal distance penalty.

    label_smoothing=0.05를 주면 CE 부분에만 smoothing이 적용되고,
    ordinal penalty는 기존과 동일하게 유지됩니다.
    """
    def __init__(
        self,
        class_weights=None,
        num_classes: int = 5,
        ordinal_lambda: float = 0.5,
        power: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ordinal_lambda = ordinal_lambda
        self.power = power
        self.label_smoothing = label_smoothing
        self.ce = torch.nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
        )

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=1)
        class_indices = torch.arange(
            self.num_classes,
            device=logits.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        target_values = targets.float().unsqueeze(1)
        distances = torch.abs(class_indices - target_values) ** self.power
        ordinal_penalty = (probs * distances).sum(dim=1).mean()
        return ce_loss + self.ordinal_lambda * ordinal_penalty


class MetricEarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_metric = -float("inf")
        self.counter = 0
        self.stop = False

    def step(self, metric_value: float):
        if metric_value > self.best_metric + self.min_delta:
            self.best_metric = metric_value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


def build_model(args, device):
    model_name = getattr(args, "model_name", "mobilenet")
    if model_name == "retfound":
        if RETFoundClassifier is None:
            raise ImportError("retfound_model.py를 찾지 못했거나 import 중 오류가 발생했습니다.")
        model = RETFoundClassifier(
            num_classes=args.num_classes,
            checkpoint_path=getattr(args, "retfound_checkpoint", None),
            timm_model_name=getattr(args, "retfound_timm_model", "vit_large_patch16_224"),
            pretrained=getattr(args, "retfound_timm_pretrained", False),
            freeze_backbone=getattr(args, "freeze_backbone", False),
            drop_rate=getattr(args, "retfound_drop_rate", 0.0),
        )
    else:
        model = EnhancedMobileNet(num_classes=args.num_classes, dropout=args.dropout)
    return model.to(device)


def build_optimizer_and_scheduler(args, model):
    model_name = getattr(args, "model_name", "mobilenet")
    if model_name == "retfound":
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=getattr(args, "lr", 1e-5),
            weight_decay=getattr(args, "weight_decay", 0.05),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )
        return optimizer, scheduler
    optimizer = get_optimizer(model)
    scheduler = get_scheduler(optimizer)
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    acc = total_correct / total_count
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    qwk = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return total_loss / total_count, acc, macro_f1, qwk


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    acc = total_correct / total_count
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    qwk = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return total_loss / total_count, acc, macro_f1, qwk


@torch.no_grad()
def evaluate_model(model, loader, device, class_names: List[str]) -> Dict:
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    labels_range = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "macro_precision": float(precision_score(all_labels, all_preds, average="macro", zero_division=0, labels=labels_range)),
        "macro_recall": float(recall_score(all_labels, all_preds, average="macro", zero_division=0, labels=labels_range)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0, labels=labels_range)),
        "qwk": float(cohen_kappa_score(all_labels, all_preds, weights="quadratic")),
        "classification_report": classification_report(
            all_labels,
            all_preds,
            labels=labels_range,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix": confusion_matrix(all_labels, all_preds, labels=labels_range).tolist(),
    }


def save_json(obj: Dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] model_name: {getattr(args, 'model_name', 'mobilenet')}")
    print(f"[INFO] num_classes: {args.num_classes}")
    print(f"[INFO] best_metric 기준: {args.best_metric}")

    dataloader_kwargs = dict(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    try:
        train_loader, val_loader, test_loader, class_names, split_counts = create_dataloaders_from_folders(
            **dataloader_kwargs,
            use_clahe=getattr(args, "use_clahe", False),
            clahe_p=getattr(args, "clahe_p", 0.5),
            use_ben_graham=getattr(args, "use_ben_graham", False),
            ben_graham_sigma=getattr(args, "ben_graham_sigma", 10.0),
        )
    except TypeError:
        train_loader, val_loader, test_loader, class_names, split_counts = create_dataloaders_from_folders(**dataloader_kwargs)

    class_names = get_class_names(args.num_classes)
    print(f"[INFO] class_names: {class_names}")
    print(f"[INFO] split_counts: {split_counts}")

    if args.use_weighted_sampler:
        train_loader = make_train_loader_with_sampler(
            train_loader.dataset,
            args.batch_size,
            args.num_workers,
            args.num_classes,
        )

    model = build_model(args, device)
    optimizer, scheduler = build_optimizer_and_scheduler(args, model)

    if args.use_class_weights:
        _, class_weights = get_weighted_criterion(train_loader.dataset, args.num_classes, device)
        print("Using class weights:", class_weights.detach().cpu().numpy().round(4).tolist())
    else:
        class_weights = None

    if getattr(args, "use_ordinal_loss", False):
        criterion = OrdinalLoss(
            class_weights=class_weights,
            num_classes=args.num_classes,
            ordinal_lambda=getattr(args, "ordinal_lambda", 0.5),
            power=getattr(args, "ordinal_power", 2.0),
            label_smoothing=getattr(args, "label_smoothing", 0.0),
        )
        print(
            f"Using Ordinal Loss "
            f"(lambda={getattr(args, 'ordinal_lambda', 0.5)}, "
            f"power={getattr(args, 'ordinal_power', 2.0)}, "
            f"label_smoothing={getattr(args, 'label_smoothing', 0.0)})"
        )
    elif getattr(args, "use_focal_loss", False):
        gamma = getattr(args, "focal_gamma", 2.0)
        criterion = FocalLoss(alpha=class_weights, gamma=gamma)
        print(f"Using Focal Loss (gamma={gamma})")
    else:
        ls = getattr(args, "label_smoothing", 0.0)
        criterion = torch.nn.CrossEntropyLoss(
            weight=class_weights if args.use_class_weights else None,
            label_smoothing=ls,
        )
        print(f"Using CrossEntropy Loss (label_smoothing={ls})")

    stopper = MetricEarlyStopping(patience=args.patience, min_delta=args.min_delta)
    history = {
        "train_loss": [], "train_acc": [], "train_macro_f1": [], "train_qwk": [],
        "val_loss": [], "val_acc": [], "val_macro_f1": [], "val_qwk": [],
        "split_counts": split_counts,
        "class_names": class_names,
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        "best_metric": args.best_metric,
        "num_classes": args.num_classes,
        "model_name": getattr(args, "model_name", "mobilenet"),
        "use_weighted_sampler": bool(args.use_weighted_sampler),
        "use_focal_loss": bool(getattr(args, "use_focal_loss", False)),
        "use_ordinal_loss": bool(getattr(args, "use_ordinal_loss", False)),
        "ordinal_lambda": float(getattr(args, "ordinal_lambda", 0.0)),
        "ordinal_power": float(getattr(args, "ordinal_power", 0.0)),
        "label_smoothing": float(getattr(args, "label_smoothing", 0.0)),
        "use_clahe": bool(getattr(args, "use_clahe", False)),
        "use_ben_graham": bool(getattr(args, "use_ben_graham", False)),
    }

    best_metric_value = -float("inf")
    best_model_path = save_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1, tr_qwk = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc, va_f1, va_qwk = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)

        history["train_loss"].append(float(tr_loss))
        history["train_acc"].append(float(tr_acc))
        history["train_macro_f1"].append(float(tr_f1))
        history["train_qwk"].append(float(tr_qwk))
        history["val_loss"].append(float(va_loss))
        history["val_acc"].append(float(va_acc))
        history["val_macro_f1"].append(float(va_f1))
        history["val_qwk"].append(float(va_qwk))

        if args.best_metric == "qwk":
            current_metric = va_qwk
        elif args.best_metric == "macro_f1":
            current_metric = va_f1
        else:
            current_metric = va_acc

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} train_f1={tr_f1:.4f} train_qwk={tr_qwk:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f} val_qwk={va_qwk:.4f}"
        )

        if current_metric > best_metric_value:
            best_metric_value = current_metric
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> best model saved to: {best_model_path} (best {args.best_metric}={best_metric_value:.4f})")

        stopper.step(current_metric)
        if stopper.stop:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    save_json(history, str(save_dir / "history.json"))
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    metrics = evaluate_model(model, test_loader, device, class_names)
    save_json(metrics, str(save_dir / "test_metrics.json"))

    print("\n=== Test Summary ===")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Macro F1  : {metrics['macro_f1']:.4f}")
    print(f"QWK       : {metrics['qwk']:.4f}")
    print(f"Saved dir : {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./outputs_5class")
    parser.add_argument("--img_size", type=int, default=384)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.55)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_class_weights", action="store_true", default=False)
    parser.add_argument("--use_weighted_sampler", action="store_true", default=False)
    parser.add_argument("--best_metric", type=str, default="macro_f1", choices=["qwk", "macro_f1", "accuracy"])
    parser.add_argument("--use_focal_loss", action="store_true", default=False)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--use_ordinal_loss", action="store_true", default=False)
    parser.add_argument("--ordinal_lambda", type=float, default=0.35)
    parser.add_argument("--ordinal_power", type=float, default=2.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min_delta", type=float, default=0.0)

    parser.add_argument("--model_name", type=str, default="mobilenet", choices=["mobilenet", "retfound"])
    parser.add_argument("--retfound_checkpoint", type=str, default=None)
    parser.add_argument("--retfound_timm_model", type=str, default="vit_large_patch16_224")
    parser.add_argument("--retfound_timm_pretrained", action="store_true", default=False)
    parser.add_argument("--freeze_backbone", action="store_true", default=False)
    parser.add_argument("--retfound_drop_rate", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)

    parser.add_argument("--use_clahe", action="store_true", default=False)
    parser.add_argument("--clahe_p", type=float, default=0.5)
    parser.add_argument("--use_ben_graham", action="store_true", default=False)
    parser.add_argument("--ben_graham_sigma", type=float, default=10.0)

    args = parser.parse_args()
    main(args)
