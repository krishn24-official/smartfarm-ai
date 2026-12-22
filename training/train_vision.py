"""Fine-tune a pretrained CNN on an ImageFolder dataset (works on a 4 GB GPU).

Usage:
  python -m training.train_vision --data data/processed/plantvillage --name leaf_disease
  python -m training.train_vision --data data/processed/produce --name produce

Expects <data>/train/<class>/*.jpg and <data>/val/<class>/*.jpg (and optionally test/).
Outputs models/<name>.pt and reports/<name>_metrics.json + confusion matrix.
"""
import argparse
import json
import time

import matplotlib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from smartfarm.config import MODELS_DIR, REPORTS_DIR
from smartfarm.vision import build_model, eval_transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        # strong colour/blur jitter so lab photos generalise to phone photos in the field
        transforms.ColorJitter(0.4, 0.4, 0.3, 0.05),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        ps.append(out.argmax(1).cpu())
        ys.append(y)
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return y, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    from pathlib import Path
    root = Path(args.data)
    train_ds = datasets.ImageFolder(root / "train", train_transform(args.img_size))
    val_ds = datasets.ImageFolder(root / "val", eval_transform(args.img_size))
    classes = train_ds.classes
    assert val_ds.classes == classes
    dl_kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                 persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **dl_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **dl_kw)
    print(f"{len(classes)} classes | train {len(train_ds)} | val {len(val_ds)}")

    model = build_model(args.arch, len(classes), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl),
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_f1, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if i % 100 == 0:
                print(f"  epoch {epoch} step {i}/{len(train_dl)} loss {loss.item():.3f}", flush=True)
        y, p = evaluate(model, val_dl, device)
        acc, f1 = float((y == p).mean()), float(f1_score(y, p, average="macro"))
        history.append({"epoch": epoch, "train_loss": running / len(train_dl), "val_acc": acc, "val_f1": f1})
        print(f"epoch {epoch}: loss {running / len(train_dl):.3f} val acc {acc:.4f} f1 {f1:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"arch": args.arch, "classes": classes, "img_size": args.img_size,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                       MODELS_DIR / f"{args.name}.pt")

    # Final evaluation of the best checkpoint on test (or val) split
    ckpt = torch.load(MODELS_DIR / f"{args.name}.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    split = "test" if (root / "test").exists() else "val"
    eval_ds = datasets.ImageFolder(root / split, eval_transform(args.img_size))
    y, p = evaluate(model, DataLoader(eval_ds, shuffle=False, **dl_kw), device)
    report = classification_report(y, p, target_names=classes, digits=4, output_dict=True)
    print(classification_report(y, p, target_names=classes, digits=4))

    cm = confusion_matrix(y, p, normalize="true")
    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.35),) * 2)
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_title(f"{args.name}: normalized confusion matrix ({split})")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"{args.name}_confusion_matrix.png", dpi=130)

    (REPORTS_DIR / f"{args.name}_metrics.json").write_text(json.dumps({
        "arch": args.arch, "img_size": args.img_size, "split": split,
        "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
        "history": history, "per_class": {c: report[c] for c in classes},
    }, indent=2))
    print(f"Saved models/{args.name}.pt | {split} acc {report['accuracy']:.4f}")


if __name__ == "__main__":
    np.random.seed(0)
    torch.manual_seed(0)
    main()
