#!/usr/bin/env python3
"""ONE script: download, extract, measure and configure new MedMNIST datasets.

    python tools/prepare_medmnist.py                 # organsmnist + pneumoniamnist
    python tools/prepare_medmnist.py organsmnist     # one of them

For each dataset it
  1. downloads <flag>_224.npz via the medmnist package (installs it if absent)
     into ./raw/, verified against the package's md5;
  2. extracts it to ./data/<flag>_224/{train,val,test}/<class name>/*.png,
     the image_folder layout every other dataset here uses;
  3. computes the per-channel mean/std of the TRAIN split (grayscale is
     replicated to three channels, exactly as the loader will see it);
  4. writes configs/patch_<key>.yml from the derma config as template,
     changing ONLY num_classes, mean and std. Optimiser settings stay
     identical across datasets on purpose -- that is what makes the
     comparison a comparison.

Idempotent: a verified npz (md5) is not re-downloaded, a corrupt one is replaced, an extracted split is not
re-extracted, and configs are rewritten from scratch every time (they are
derived, not edited by hand).
"""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np

# key (launcher name) -> medmnist flag.  Add a line here to add a dataset.
DATASETS = {"organs": "organsmnist", "pneumonia": "pneumoniamnist",
            "patho": "pathmnist"}
# The four datasets whose configs are written by hand and kept in git. They are extracted the same
# way, but their config is NEVER rewritten: the train-split statistics are only compared with it.
HAND_CONFIGS = {"derma": "dermamnist", "breast": "breastmnist", "retina": "retinamnist",
                "blood": "bloodmnist"}
DATASETS.update(HAND_CONFIGS)
# Per-dataset deviations from the shared template, applied after it. Keep this
# list short and justified: every entry is a difference a reviewer can ask about.
#
#   organs: horizontal flip OFF. Six of OrganSMNIST's eleven classes form three
#   laterality pairs (femur-left/right, kidney-left/right, lung-left/right), so
#   a horizontal flip maps one class onto another and trains the network to
#   ignore the very distinction it is scored on. Every other dataset here is
#   flip-invariant with respect to its labels.
OVERRIDES = {
    "organs": {"hflip": "0.0"},
}
OVERRIDE_WHY = {
    "organs": "hflip disabled: 6 of 11 classes form 3 left/right pairs, so a flip relabels the image",
}

RAW, DATA, CFG = "raw", "data", "configs"
TEMPLATE = os.path.join(CFG, "patch_derma.yml")


def medmnist_module():
    try:
        return importlib.import_module("medmnist")
    except ImportError:
        print("medmnist package missing -- installing")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "medmnist"])
        return importlib.import_module("medmnist")


def _valid_npz(mm, flag: str, path: str) -> bool:
    """A partial download is a real file that is not a zip. Check the md5 the
    medmnist package ships when it has one, otherwise at least the zip header."""
    if not os.path.exists(path):
        return False
    want = mm.INFO[flag].get("MD5_224")
    if want:
        h = hashlib.md5()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest() == want
    return zipfile.is_zipfile(path)


def download(mm, flag: str) -> str:
    """Return the npz path, (re)downloading through medmnist if absent or corrupt."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{flag}_224.npz")
    if _valid_npz(mm, flag, path):
        print(f"[{flag}] npz present and verified: {path}")
        return path
    if os.path.exists(path):
        print(f"[{flag}] npz present but CORRUPT (partial download) -- deleting and re-downloading")
        os.remove(path)
    cls = getattr(mm, mm.INFO[flag]["python_class"])
    # instantiating with download=True fetches <flag>_224.npz into root and checks its md5
    cls(split="train", download=True, size=224, root=RAW)
    assert _valid_npz(mm, flag, path), f"download of {path} failed verification; rerun"
    print(f"[{flag}] downloaded and verified {path}")
    return path


def safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", label).strip("_")


def extract(mm, flag: str, npz: str) -> tuple[int, np.ndarray, np.ndarray]:
    """Write PNGs per split/class. Return (num_classes, train mean, train std).

    Self-repairing, because ImageFolder derives the labels from this tree and a
    wrong tree is a wrong label, not an error. A split is accepted only when its
    class folders are EXACTLY this dataset's labels and each holds exactly as
    many files as the npz says. Anything else is removed and rewritten:

      - a folder that is not one of this dataset's labels is deleted. A second
        extraction under a different naming scheme (class_0, class_1, ...)
        leaves the images present twice and pushes every label index up, which
        is what happened to pneumoniamnist;
      - a split whose file counts do not match the npz is wiped and redone,
        which covers an extraction interrupted part-way.

    Only ./data/<flag>_224 is touched, and it is fully reproducible from the
    npz in ./raw, so nothing that is not regenerable is at risk.
    """
    from PIL import Image
    info = mm.INFO[flag]
    names = {int(k): safe_name(v) for k, v in info["label"].items()}
    n_cls = len(names)
    expected = set(names.values())
    out = os.path.join(DATA, f"{flag}_224")
    data = np.load(npz)
    mean = std = None

    for split in ("train", "val", "test"):
        imgs, labels = data[f"{split}_images"], data[f"{split}_labels"][:, 0].astype(int)
        if imgs.dtype != np.uint8:
            imgs = imgs.astype(np.uint8)
        if split == "train":
            x = imgs.astype(np.float64) / 255.0
            if x.ndim == 3:                       # grayscale -> the loader replicates to RGB
                m = float(x.mean()); sd = float(x.std())
                mean, std = np.array([m] * 3), np.array([sd] * 3)
            else:
                mean, std = x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))
            del x

        sdir = os.path.join(out, split)
        want = {names[c]: int((labels == c).sum()) for c in range(n_cls)}

        if os.path.isdir(sdir):
            for e in os.scandir(sdir):
                if e.is_dir() and e.name not in expected:
                    print(f"[{flag}] {split}: REMOVING stale folder {e.name!r} -- "
                          f"not a {flag} label; it would shift every class index")
                    shutil.rmtree(e.path)
                elif e.is_file():
                    os.remove(e.path)             # stray marker/file, not a class
            have = {e.name: sum(1 for f in os.scandir(e.path) if f.is_file())
                    for e in os.scandir(sdir) if e.is_dir()}
            if have == want:
                print(f"[{flag}] {split}: already extracted and verified "
                      f"({len(imgs)} images, {n_cls} classes)")
                continue
            print(f"[{flag}] {split}: contents do not match the npz -- re-extracting")
            print(f"           on disk {dict(sorted(have.items()))}")
            print(f"           wanted  {dict(sorted(want.items()))}")
            shutil.rmtree(sdir)

        for name in names.values():               # every class, even if empty in this split
            os.makedirs(os.path.join(sdir, name), exist_ok=True)
        counts = np.zeros(n_cls, dtype=int)
        for i in range(len(imgs)):
            c = labels[i]
            Image.fromarray(imgs[i]).save(
                os.path.join(sdir, names[c], f"{split}_{counts[c]:05d}.png"))
            counts[c] += 1
        print(f"[{flag}] {split}: {len(imgs)} images -> {sdir}  counts {counts.tolist()}")
    data.close()

    # Final agreement check, the same one patch_run.sh runs before training.
    for split in ("train", "val", "test"):
        got = sorted(e.name for e in os.scandir(os.path.join(out, split)) if e.is_dir())
        assert got == sorted(names.values()), (
            f"{flag}/{split}: class folders {got} do not match the {n_cls} MedMNIST "
            f"labels {sorted(names.values())}; delete {out} and rerun")
    print(f"[{flag}] verified: {n_cls} class folders, identical in all three splits")
    return n_cls, mean, std


def set_field(text: str, key: str, value: str) -> str:
    new, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", text, flags=re.M)
    assert n == 1, f"template must have exactly one '{key}:' line (found {n})"
    return new


def check_config(key: str, n_cls: int, mean, std) -> None:
    """Compare an existing config with the freshly extracted data; never write it."""
    path = os.path.join(CFG, f"patch_{key}.yml")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: it is a hand-written config and must come from git")
    text = open(path).read()
    got_n = int(re.search(r"^num_classes:\s*(\d+)", text, re.M).group(1))
    got_m = np.array(eval(re.search(r"^mean:\s*(\[.*\])", text, re.M).group(1)), dtype=float)
    got_s = np.array(eval(re.search(r"^std:\s*(\[.*\])", text, re.M).group(1)), dtype=float)
    assert got_n == n_cls, f"{path}: num_classes {got_n}, data has {n_cls}"
    dm, ds_ = float(np.abs(got_m - mean).max()), float(np.abs(got_s - std).max())
    flag = "ok" if max(dm, ds_) < 1e-3 else "MISMATCH (config kept; check the data)"
    print(f"[{key}] {path}: {flag}  max |mean diff| {dm:.2e}, max |std diff| {ds_:.2e}")


def write_config(key: str, n_cls: int, mean, std, title: str) -> None:
    tpl = open(TEMPLATE).read()
    body = tpl[tpl.index("dataset:"):]                  # drop the template's header comment
    body = set_field(body, "num_classes", str(n_cls))
    body = set_field(body, "mean", "[" + ", ".join(f"{v:.8f}" for v in mean) + "]")
    body = set_field(body, "std", "[" + ", ".join(f"{v:.8f}" for v in std) + "]")
    for field, value in OVERRIDES.get(key, {}).items():
        body = set_field(body, field, value)
    why = OVERRIDE_WHY.get(key)
    head = (f"# PatchNet family, {title} @ 224. From scratch.\n"
            f"# GENERATED by tools/prepare_medmnist.py -- do not edit; rerun the script.\n"
            f"# Optimiser settings are IDENTICAL to every other patch_*.yml: only\n"
            f"# num_classes and the pixel statistics (train split) differ"
            + (".\n" if not why else f",\n# plus one deliberate exception:\n#   {why}\n"))
    # Stamp the template this file was generated from. patch_run.sh refuses to
    # train when the stamp is stale, because a generated config silently left
    # behind by a template change is invisible until the results are already
    # wrong -- which has happened twice (hflip, then amp).
    stamp = hashlib.sha256(open(TEMPLATE, "rb").read()).hexdigest()[:12]
    path = os.path.join(CFG, f"patch_{key}.yml")
    open(path, "w").write(head + body.rstrip("\n") + f"\n# template-sha: {stamp}\n")
    print(f"wrote {path}  (num_classes {n_cls}, mean {np.round(mean, 4).tolist()})")



def main(argv: list[str]) -> int:
    for d in (RAW, DATA, CFG):
        os.makedirs(d, exist_ok=True)
    assert os.path.exists(TEMPLATE), f"template {TEMPLATE} missing"
    # --extract-only: download and extract, compare every config, write none (used by
    # conv_lattice.sh to rebuild deleted data under the configs the published runs used).
    extract_only = "--extract-only" in argv
    argv = [a for a in argv if a != "--extract-only"]
    wanted = argv or [f for k, f in DATASETS.items() if k not in HAND_CONFIGS]
    mm = medmnist_module()
    for key, flag in DATASETS.items():
        if flag not in wanted:
            continue
        npz = download(mm, flag)
        n_cls, mean, std = extract(mm, flag, npz)
        if extract_only or key in HAND_CONFIGS:
            check_config(key, n_cls, mean, std)
        else:
            write_config(key, n_cls, mean, std, mm.INFO[flag]["python_class"])
    print("\nready. run ./conv_lattice.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
