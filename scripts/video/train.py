"""Обучение «своей» модели-детектора дипфейков (timm) с экспортом .pth.

Веса сохраняются как state_dict, который читает app/detectors/timm_classifier.py.
Данные — ImageFolder с кропами лиц (см. scripts/video/extract_faces.py):

    <data>/real/*.jpg
    <data>/fake/*.jpg

Пример (Kaggle GPU):
    python scripts/video/train.py \
        --data /kaggle/working/faces_celebdf \
        --arch efficientnet_b4 \
        --image-size 224 --epochs 15 --batch-size 32 \
        --out data/video/weights/effnet_b4_celebd_fake.pth

Скрипт печатает Accuracy / ROC-AUC / EER на валидации и сохраняет лучший по AUC
state_dict. Итоговые метрики и порядок классов выводятся в конце — по ним
заполняется fake_index в config/models.yaml.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    import timm
except ImportError:  # pragma: no cover
    raise SystemExit("Установите timm: pip install timm")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(data: Path, image_size: int, batch_size: int, val_frac: float,
                  seed: int, workers: int):
    normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])

    base = datasets.ImageFolder(str(data))
    targets = np.array(base.targets)
    rng = np.random.default_rng(seed)
    val_idx, train_idx = [], []
    for cls in np.unique(targets):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * val_frac)
        val_idx.extend(idx[:cut].tolist())
        train_idx.extend(idx[cut:].tolist())

    train_ds = datasets.ImageFolder(str(data), transform=train_tf)
    val_ds = datasets.ImageFolder(str(data), transform=eval_tf)
    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=batch_size,
                              shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=batch_size,
                            shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, base.class_to_idx


def eer_score(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def run_epoch(model, loader, criterion, optimizer, device, train: bool, fake_index: int):
    model.train(train)
    losses, labels_all, scores_all = [], [], []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
        probs = torch.softmax(logits.detach(), dim=-1)[:, fake_index]
        scores_all.extend(probs.cpu().tolist())
        labels_all.extend(labels.cpu().tolist())

    labels_arr = np.array(labels_all)
    scores_arr = np.array(scores_all)
    # метрики считаем относительно класса "fake"
    fake_mask = (labels_arr == fake_index).astype(int)
    acc = float(((scores_arr >= 0.5).astype(int) == fake_mask).mean())
    try:
        auc = float(roc_auc_score(fake_mask, scores_arr))
    except ValueError:
        auc = float("nan")
    return float(np.mean(losses)), acc, auc, eer_score(fake_mask, scores_arr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучение timm-детектора дипфейков")
    parser.add_argument("--data", required=True, help="ImageFolder с кропами лиц")
    parser.add_argument("--arch", default="efficientnet_b4")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", required=True, help="куда сохранить .pth")
    parser.add_argument("--metrics-out", default="", help="JSON с метриками (опционально)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    if device == "cpu":
        print("ВНИМАНИЕ: обучение на CPU будет очень медленным — используйте GPU (Kaggle/Colab).")

    train_loader, val_loader, class_to_idx = build_loaders(
        Path(args.data), args.image_size, args.batch_size, args.val_frac, args.seed, args.workers
    )
    print(f"Классы: {class_to_idx}")
    fake_index = class_to_idx.get("fake", 0)
    print(f"Индекс класса fake: {fake_index} (используйте его в config/models.yaml)")

    model = timm.create_model(args.arch, pretrained=True, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_auc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, True, fake_index)
        va_loss, va_acc, va_auc, va_eer = run_epoch(model, val_loader, criterion, optimizer, device, False, fake_index)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_acc": va_acc,
                        "val_auc": va_auc, "val_eer": va_eer})
        print(f"[{epoch:02d}/{args.epochs}] loss={tr_loss:.4f} "
              f"val_acc={va_acc:.4f} val_auc={va_auc:.4f} val_eer={va_eer:.4f} "
              f"({time.time() - start:.1f}s)")
        if va_auc > best_auc:
            best_auc = va_auc
            torch.save(model.state_dict(), str(out_path))
            print(f"  сохранён лучший чекпоинт (auc={best_auc:.4f}) -> {out_path}")

    summary = {"arch": args.arch, "image_size": args.image_size, "class_to_idx": class_to_idx,
               "fake_index": fake_index, "best_val_auc": best_auc, "history": history,
               "weights": str(out_path)}
    print("ИТОГ:", json.dumps({k: summary[k] for k in ("best_val_auc", "fake_index", "weights")}, ensure_ascii=False))
    if args.metrics_out:
        Path(args.metrics_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
