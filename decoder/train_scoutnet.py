"""
decoder/train_scoutnet.py
--------------------------
Train ScoutNet on labelled domain frames extracted from your videos.

Step 1 — Extract frames from each domain video using FFmpeg:

    ffmpeg -i bunny.mp4    -vf "select=not(mod(n\\,30))" -vsync 0 scoutnet_data/train/bunny/frame_%04d.png
    ffmpeg -i sports.mp4   -vf "select=not(mod(n\\,30))" -vsync 0 scoutnet_data/train/sports/frame_%04d.png
    ffmpeg -i news.mp4     -vf "select=not(mod(n\\,30))" -vsync 0 scoutnet_data/train/news/frame_%04d.png

    # Repeat for val/ with different frames (e.g. mod 31 offset)

Expected folder structure:
    scoutnet_data/
        train/
            bunny/      animation/
            sports/     nature/
            news/       mixed/
        val/
            bunny/ ...

Step 2 — Run training:

    python decoder/train_scoutnet.py \\
        --data-dir scoutnet_data \\
        --num-domains 5 \\
        --epochs 30 \\
        --output decoder/scoutnet_weights.pth

Training takes ~5 minutes on CPU for typical dataset sizes.
"""

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from scoutnet import ScoutNet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def build_loaders(data_dir, batch_size):
    train_tf = transforms.Compose([
        transforms.Resize((80, 80)),
        transforms.RandomCrop(64),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(Path(data_dir) / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(Path(data_dir) / "val",   transform=val_tf)
    log.info("Classes found: %s", train_ds.classes)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2),
        len(train_ds.classes),
    )


def train_epoch(model, loader, opt, crit, device):
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        opt.zero_grad()
        logits = model(imgs)
        loss = crit(logits, labels)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * len(imgs)
        correct  += (logits.argmax(1) == labels).sum().item()
        n        += len(imgs)
    return loss_sum / n, correct / n


@torch.no_grad()
def evaluate(model, loader, crit, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss_sum += crit(logits, labels).item() * len(imgs)
        correct  += (logits.argmax(1) == labels).sum().item()
        n        += len(imgs)
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",    required=True)
    ap.add_argument("--num-domains", type=int,   default=5)
    ap.add_argument("--epochs",      type=int,   default=30)
    ap.add_argument("--batch-size",  type=int,   default=64)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--output",      default="decoder/scoutnet_weights.pth")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s", device)

    train_dl, val_dl, n_classes = build_loaders(args.data_dir, args.batch_size)
    assert n_classes == args.num_domains, \
        f"Found {n_classes} classes but --num-domains={args.num_domains}"

    model     = ScoutNet(num_domains=args.num_domains).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_l, tr_a = train_epoch(model, train_dl, optimizer, criterion, device)
        vl_l, vl_a = evaluate(model, val_dl, criterion, device)
        scheduler.step()
        log.info("Ep %3d/%d | train loss=%.4f acc=%.3f | val loss=%.4f acc=%.3f",
                 epoch, args.epochs, tr_l, tr_a, vl_l, vl_a)
        if vl_a > best_acc:
            best_acc = vl_a
            torch.save(model.state_dict(), args.output)
            log.info("  → Best val acc=%.3f saved to %s", vl_a, args.output)

    log.info("Done. Best val acc=%.3f", best_acc)


if __name__ == "__main__":
    main()
