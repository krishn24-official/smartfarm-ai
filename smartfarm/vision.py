"""Image classifier inference shared by Leaf Doctor and Produce Check."""
from __future__ import annotations

from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms

from .config import MODELS_DIR


def build_model(arch: str, num_classes: int, pretrained: bool = False):
    import timm
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def eval_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@lru_cache(maxsize=4)
def load(name: str):
    """name: 'leaf_disease' or 'produce'. Returns (model, meta) or raises FileNotFoundError."""
    path = MODELS_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{name} model not trained yet (expected {path}).")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.inference_mode()
def predict(name: str, image: Image.Image, top_k: int = 3) -> list[dict]:
    model, meta = load(name)
    x = eval_transform(meta["img_size"])(image.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.topk(min(top_k, len(probs)))
    return [{"label": meta["classes"][i], "confidence": float(c)} for c, i in zip(conf, idx)]


@torch.inference_mode()
def produce_check(image: Image.Image) -> dict:
    """Fresh/rotten verdict using the *total* probability of all rotten classes, so the
    fruit-type identification can't hide spoilage (e.g. 'fresh apple 45%, rotten apple 40%')."""
    model, meta = load("produce")
    x = eval_transform(meta["img_size"])(image.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    p_rotten = float(sum(p for p, c in zip(probs, meta["classes"]) if c.startswith("rotten")))
    top = meta["classes"][int(probs.argmax())]
    return {"fruit": top.partition("_")[2].replace("_", " "), "p_rotten": p_rotten,
            # thresholds chosen on the validation set (see README)
            "verdict": "spoiled" if p_rotten >= 0.3 else "inspect" if p_rotten >= 0.1 else "fresh"}
