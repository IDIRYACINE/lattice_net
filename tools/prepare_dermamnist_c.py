#!/usr/bin/env python3
"""Build data/dermamnist_c_224: DermaMNIST on a lesion-grouped split, used as a lesion-grouped control.

Reviewer comment 4: "The official DermaMNIST split is an image-level random split of HAM10000,
which contains several images of the same lesion, so lesion-level leakage between training and
test sets should be discussed or removed with a lesion-grouped split."

HAM10000 holds 10015 images of 7470 lesions, several images per lesion, and MedMNIST split them
by image, so the same lesion appears on both sides of the training/test boundary. Abhishek, Jain
and Hamarneh (Sci Data 12:196, 2025) regrouped the split by lesion_id and released the result as
DermaMNIST-C; this script turns their 224x224 archive into the image_folder layout the rest of
the repo uses, with the SAME seven class folders as data/dermamnist_224 holding the same classes, so the label indices,
the config and every arm are unchanged and only the split differs.

    python tools/prepare_dermamnist_c.py                  # download (1.1 GB) and extract
    python tools/prepare_dermamnist_c.py --npz PATH       # use an archive already downloaded
    python tools/prepare_dermamnist_c.py --check          # verify an extracted dataset and stop

The official-split dataset is NOT touched and the official-split results stay in the paper: they
are what the published results of the literature comparison use, and the leakage inflates every
arm's absolute number equally, so it never biased a paired comparison between arms. These runs
are the robustness check that says so.

Verified after extraction: 10015 images, the split sizes Abhishek et al. report (8215 train,
573 val, 1227 test), seven classes in the same order as the official dataset, and -- read from
their metadata CSV -- that no lesion has images in more than one split.

Source: Zenodo record 11101338 (CC BY 4.0). The archive is downloaded into raw/ and read with
allow_pickle=False; nothing in it is executed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(REPO, "raw")
OUT = os.path.join(REPO, "data", "dermamnist_c_224")
OFFICIAL = os.path.join(REPO, "data", "dermamnist_224")

ZENODO = "https://zenodo.org/api/records/11101338/files"
NPZ_URL = f"{ZENODO}/dermamnist_corrected_224.npz/content"
CSV_URL = f"{ZENODO}/DermaMNIST-C.csv/content"
NPZ_NAME = "dermamnist_corrected_224.npz"
CSV_NAME = "DermaMNIST-C.csv"

# Class folders, alphabetical as in data/dermamnist_224 (ImageFolder indices follow this order).
CLASSES = ["actinic_keratoses_and_intraepithelial_carcinoma", "basal_cell_carcinoma",
           "benign_keratosis-like_lesions", "dermatofibroma", "melanocytic_nevi", "melanoma",
           "vascular_lesions"]
# MedMNIST label -> folder. MedMNIST numbers melanoma 4 and melanocytic nevi 5, which is NOT the
# alphabetical order of the folder names, so the label cannot index CLASSES directly.
LABEL_TO_FOLDER = ["actinic_keratoses_and_intraepithelial_carcinoma", "basal_cell_carcinoma",
                   "benign_keratosis-like_lesions", "dermatofibroma", "melanoma", "melanocytic_nevi",
                   "vascular_lesions"]
# Before 2026-12-05 this script wrote CLASSES[label], i.e. melanoma images into melanocytic_nevi/
# and nevi into melanoma/. Folder names do not affect training, but the class index order does:
# runs made on that layout have melanoma at index 4. --legacy-order reproduces it, so the training
# prior read from the folders matches those runs' saved predictions.
LEGACY_LABEL_TO_FOLDER = CLASSES
# the sizes Abhishek et al. report for the corrected split
EXPECT = {"train": 8215, "val": 573, "test": 1227}


def fetch(url: str, path: str) -> str:
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        print(f"have {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"downloading {os.path.basename(path)} ...")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, path)
    return path


def extract(npz_path: str, legacy: bool = False) -> None:
    folder = LEGACY_LABEL_TO_FOLDER if legacy else LABEL_TO_FOLDER
    from PIL import Image
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        need = {f"{s}_{w}" for s in ("train", "val", "test") for w in ("images", "labels")}
        missing = need - keys
        if missing:
            raise SystemExit(f"{npz_path} does not look like a MedMNIST archive; missing {sorted(missing)}")
        for split in ("train", "val", "test"):
            imgs, labs = z[f"{split}_images"], z[f"{split}_labels"].reshape(-1)
            if imgs.shape[1:3] != (224, 224):
                raise SystemExit(f"expected 224x224 images, got {imgs.shape[1:3]} -- wrong archive")
            for c in CLASSES:
                os.makedirs(os.path.join(OUT, split, c), exist_ok=True)
            print(f"{split}: {len(imgs)} images")
            for i, (im, y) in enumerate(zip(imgs, labs)):
                p = os.path.join(OUT, split, folder[int(y)], f"{split}_{i:05d}.png")
                if not os.path.isfile(p):
                    Image.fromarray(im).save(p)
            got = sum(len(os.listdir(os.path.join(OUT, split, c))) for c in CLASSES)
            print(f"  wrote {got}")


def check(csv_path: str | None) -> None:
    counts = {}
    for split in ("train", "val", "test"):
        d = os.path.join(OUT, split)
        if not os.path.isdir(d):
            raise SystemExit(f"missing {d}: run without --check first")
        names = sorted(os.listdir(d))
        if names != CLASSES:
            raise SystemExit(f"{split}: class folders {names} != {CLASSES}")
        counts[split] = sum(len(os.listdir(os.path.join(d, c))) for c in CLASSES)
    print("split sizes:", counts, "total", sum(counts.values()))
    if counts != EXPECT:
        raise SystemExit(f"split sizes {counts} != the published {EXPECT}")
    if os.path.isdir(OFFICIAL):
        off = sorted(os.listdir(os.path.join(OFFICIAL, "train")))
        if off != CLASSES:
            raise SystemExit(f"class folders differ from the official dataset: {off}")
        print("class folders match data/dermamnist_224, so (without --legacy-order) the label indices are the same")
    if csv_path and os.path.isfile(csv_path):
        rows = list(csv.DictReader(open(csv_path)))
        by = {}
        for r in rows:
            by.setdefault(r["lesion_id"], set()).add(r["split"])
        spanning = sum(1 for v in by.values() if len(v) > 1)
        sizes = {}
        for r in rows:
            sizes[r["split"]] = sizes.get(r["split"], 0) + 1
        print(f"metadata: {len(rows)} images, {len(by)} lesions, {spanning} lesions in more than "
              f"one split, split sizes {sizes}")
        if spanning:
            raise SystemExit("the corrected split still shares lesions between splits")
        if sizes != EXPECT:
            raise SystemExit(f"metadata split sizes {sizes} != extracted {EXPECT}")
    print("dermamnist_c_224 OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="an already downloaded dermamnist_corrected_224.npz")
    ap.add_argument("--check", action="store_true", help="only verify what is already extracted")
    ap.add_argument("--legacy-order", action="store_true",
                    help="the pre-2026-12-05 layout (melanoma at index 4), to reanalyse runs made on it")
    a = ap.parse_args()
    csv_path = os.path.join(RAW, CSV_NAME)
    if not a.check:
        npz = a.npz or fetch(NPZ_URL, os.path.join(RAW, NPZ_NAME))
        fetch(CSV_URL, csv_path)
        extract(npz, a.legacy_order)
    check(csv_path)
    print(f"\nready: {OUT}\nrun it with  ./conv_lattice.sh dermac")


if __name__ == "__main__":
    main()
