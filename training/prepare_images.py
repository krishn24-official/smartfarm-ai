"""Extract and split the image datasets into ImageFolder layout.

PlantVillage (leaf disease): uses the official colour train/test split lists; 10% of train
becomes validation.
Fresh & Rotten fruits (produce): raw photos from Hugging Face (Project-AgML), resized to
384 px, with classes such as fresh_apple / rotten_banana, split ~70/15/15 by image-id hash.

Usage:  python -m training.prepare_images [--only leaf|produce]
"""
import argparse
import io
import random
import zipfile
from collections import defaultdict

from PIL import Image

from smartfarm.config import PROCESSED_DIR, RAW_DIR

SEED = 0


def prepare_plantvillage():
    out = PROCESSED_DIR / "plantvillage"
    zpath = RAW_DIR / "plantvillage.zip"
    train_list = (RAW_DIR / "pv_color_train.txt").read_text().split("\n")
    test_list = set((RAW_DIR / "pv_color_test.txt").read_text().split("\n"))
    train_list = [p.strip() for p in train_list if p.strip()]
    rng = random.Random(SEED)
    rng.shuffle(train_list)
    n_val = len(train_list) // 10
    split_of = {p: "val" for p in train_list[:n_val]}
    split_of.update({p: "train" for p in train_list[n_val:]})
    split_of.update({p.strip(): "test" for p in test_list if p.strip()})

    counts = defaultdict(int)
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.startswith("raw/color/"):
                continue
            split = split_of.get(name)
            if split is None:
                continue
            cls, fname = name.split("/")[2], name.split("/")[-1]
            dest = out / split / cls / fname
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
            counts[split] += 1
    print("PlantVillage:", dict(counts), "->", out)


def prepare_produce():
    import hashlib

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = "Project-AgML/fresh_rotten_fruit_classification"
    out = PROCESSED_DIR / "produce"
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith("raw/") and f.endswith(".parquet")]
    counts, classes = defaultdict(int), set()
    for f in files:
        path = hf_hub_download(repo, f, repo_type="dataset", cache_dir=str(RAW_DIR / "hf"))
        # stream small batches: the raw photos are large, and loading a whole file needs several GB of RAM
        i = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["image", "label", "fruit_type"]):
            for row in batch.to_pylist():
                label = "fresh" if row["label"] == 0 else "rotten"
                cls = f"{label}_{str(row['fruit_type']).strip().lower().replace(' ', '_')}"
                uid = f"{f.split('/')[-1][:12]}_{i}"
                i += 1
                # deterministic ~70/15/15 split from a hash of the image id
                u = int(hashlib.md5(uid.encode()).hexdigest(), 16) % 1000 / 1000
                split = "train" if u < 0.7 else "val" if u < 0.85 else "test"
                dest = out / split / cls / f"{uid}.jpg"
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                    img.thumbnail((384, 384))
                    img.save(dest, quality=92)
                counts[split] += 1
                classes.add(cls)
        print(f"  processed {f}: {i} images", flush=True)
    print("Produce:", dict(counts), "classes:", sorted(classes), "->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["leaf", "produce"])
    a = ap.parse_args()
    if a.only in (None, "leaf"):
        prepare_plantvillage()
    if a.only in (None, "produce"):
        prepare_produce()
