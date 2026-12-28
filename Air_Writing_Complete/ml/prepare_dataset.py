"""Phase 2: automatic EMNIST ByClass acquisition + preprocessing.

Run:  python3 ml/prepare_dataset.py
Idempotent: skips download/extraction when verified files already exist.
"""
from __future__ import annotations
import gzip, hashlib, json, shutil, struct, sys, time, urllib.request, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "emnist_byclass"
PROC = DATA / "processed"
META = DATA / "metadata"
REPORTS = ROOT / "reports"

SOURCE_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
ZIP_PATH = RAW / "gzip.zip"
WANTED = [
    "emnist-byclass-train-images-idx3-ubyte.gz",
    "emnist-byclass-train-labels-idx1-ubyte.gz",
    "emnist-byclass-test-images-idx3-ubyte.gz",
    "emnist-byclass-test-labels-idx1-ubyte.gz",
    "emnist-byclass-mapping.txt",
]
# Published sizes (Cohen et al., 2017, EMNIST paper Table II).
EXPECTED_TRAIN, EXPECTED_TEST = 697_932, 116_323
SEED = 42
SPLITS = {"train": 0.8, "validation": 0.1, "test": 0.1}
EXPECTED_CHARS = [chr(c) for c in range(48, 58)] + [chr(c) for c in range(65, 91)] + [chr(c) for c in range(97, 123)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEADERS = {"User-Agent": "Mozilla/5.0 (air-writing-dataset-pipeline)"}


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def download() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    cached = False
    if ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH):
        with zipfile.ZipFile(ZIP_PATH) as z:
            cached = z.testzip() is None and set(WANTED).issubset({Path(n).name for n in z.namelist()})
    if cached:
        log(f"Archive already present ({ZIP_PATH.stat().st_size:,} bytes) - skipping download")
    else:
        try:
            expected = remote_size(SOURCE_URL)
        except (OSError, ValueError):
            expected = None
        size = f"{expected:,} bytes" if expected is not None else "unknown size"
        log(f"Downloading {SOURCE_URL} ({size})")
        tmp = ZIP_PATH.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(SOURCE_URL, headers=HEADERS), timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        if expected is not None and tmp.stat().st_size != expected:
            raise RuntimeError(f"Download size mismatch: {tmp.stat().st_size} != {expected}")
        if not zipfile.is_zipfile(tmp):
            raise RuntimeError("Downloaded file is not a valid ZIP archive")
        tmp.rename(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt member in archive: {bad}")
        names = {Path(n).name: n for n in z.namelist()}
        for w in WANTED:
            if w not in names:
                raise RuntimeError(f"Archive is missing {w}")
            out = RAW / w
            if not out.exists() or out.stat().st_size != z.getinfo(names[w]).file_size:
                log(f"Extracting {w}")
                with z.open(names[w]) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    return {"url": SOURCE_URL, "bytes": ZIP_PATH.stat().st_size, "sha256": sha256(ZIP_PATH)}


def read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    zero, dtype, ndim = struct.unpack(">HBB", data[:4])
    if zero != 0 or dtype != 0x08:
        raise RuntimeError(f"{path.name}: bad IDX header")
    dims = struct.unpack(">" + "I" * ndim, data[4 : 4 + 4 * ndim])
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    if arr.size != int(np.prod(dims)):
        raise RuntimeError(f"{path.name}: payload size {arr.size} != header {dims}")
    return arr.reshape(dims)


def load_mapping() -> dict[int, str]:
    mapping = {}
    for line in (RAW / "emnist-byclass-mapping.txt").read_text().split("\n"):
        if line.strip():
            label, code = line.split()
            mapping[int(label)] = chr(int(code))
    if len(mapping) != 62 or sorted(mapping) != list(range(62)):
        raise RuntimeError("Mapping file does not contain labels 0..61")
    if sorted(mapping.values()) != sorted(EXPECTED_CHARS):
        raise RuntimeError("Mapping characters are not exactly 0-9, A-Z, a-z")
    return mapping


def split_indices(labels: np.ndarray, hashes: np.ndarray) -> dict[str, np.ndarray]:
    """Stratified 80/10/10 split; exact-duplicate images are kept together so none leak across splits."""
    rng = np.random.default_rng(SEED)
    uniq, inverse = np.unique(hashes, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inverse))]
    group_members = [order[bounds[g] : bounds[g + 1]] for g in range(len(uniq))]
    group_label = np.array([labels[m[0]] for m in group_members])
    out = {k: [] for k in SPLITS}
    for c in range(62):
        gids = np.flatnonzero(group_label == c)
        rng.shuffle(gids)
        sizes = np.array([len(group_members[g]) for g in gids])
        cum = np.cumsum(sizes) / sizes.sum()
        cut1, cut2 = SPLITS["train"], SPLITS["train"] + SPLITS["validation"]
        parts = {"train": gids[cum <= cut1], "validation": gids[(cum > cut1) & (cum <= cut2)], "test": gids[cum > cut2]}
        for k, g in parts.items():
            if len(g) == 0:
                raise RuntimeError(f"Class {c} has no samples in {k}")
            out[k].extend(np.concatenate([group_members[i] for i in g]))
    return {k: np.sort(np.array(v)) for k, v in out.items()}


def save_visualization(images: np.ndarray, labels: np.ndarray, mapping: dict[int, str]) -> Path:
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(SEED)
    per, cell, pad, lab_w = 8, 32, 2, 28
    rows = [list(range(0, 10)), list(range(10, 36)), list(range(36, 62))]
    order = [c for r in rows for c in r]
    W = lab_w + per * (cell + pad)
    H = len(order) * (cell + pad) + 2 * 12
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    y = 0
    for ri, r in enumerate(rows):
        for c in r:
            d.text((6, y + 10), mapping[c], fill=0)
            idx = rng.choice(np.flatnonzero(labels == c), per, replace=False)
            for j, i in enumerate(idx):
                tile = Image.fromarray(255 - images[i]).resize((cell, cell), Image.NEAREST)
                img.paste(tile, (lab_w + j * (cell + pad), y))
            y += cell + pad
        y += 12
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / "emnist_byclass_samples.png"
    img.save(path)
    return path


def main() -> None:
    for p in (PROC, META):
        p.mkdir(parents=True, exist_ok=True)
    provenance = download()
    mapping = load_mapping()
    log("Mapping verified: 62 classes (0-9, A-Z, a-z)")

    tr_x, tr_y = read_idx(RAW / WANTED[0]), read_idx(RAW / WANTED[1])
    te_x, te_y = read_idx(RAW / WANTED[2]), read_idx(RAW / WANTED[3])
    checks = {}
    checks["official_counts_match_paper"] = len(tr_y) == EXPECTED_TRAIN and len(te_y) == EXPECTED_TEST
    checks["image_label_counts_match"] = len(tr_x) == len(tr_y) and len(te_x) == len(te_y)
    if not (checks["official_counts_match_paper"] and checks["image_label_counts_match"]):
        raise RuntimeError(f"Unexpected sample counts: {len(tr_x)}/{len(tr_y)} {len(te_x)}/{len(te_y)}")

    images = np.concatenate([tr_x, te_x])
    labels = np.concatenate([tr_y, te_y]).astype(np.int64)
    # EMNIST binaries are stored transposed relative to normal viewing; fix orientation.
    images = np.ascontiguousarray(images.transpose(0, 2, 1))
    checks["shape_28x28_grayscale"] = images.shape[1:] == (28, 28) and images.dtype == np.uint8
    checks["labels_in_range"] = bool(labels.min() == 0 and labels.max() == 61)
    blank = np.flatnonzero(images.reshape(len(images), -1).max(axis=1) == 0)
    checks["no_blank_or_corrupt_images"] = len(blank) == 0
    keep = np.setdiff1d(np.arange(len(images)), blank)
    images, labels = images[keep], labels[keep]

    hashes = np.array([hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in images.reshape(len(images), -1)])
    uniq, first, counts = np.unique(hashes, return_index=True, return_counts=True)
    conflict = 0
    if (counts > 1).any():
        for h in uniq[counts > 1]:
            if len(set(labels[hashes == h])) > 1:
                conflict += 1
    log(f"{len(images):,} samples, {int((counts > 1).sum()):,} duplicate groups, {conflict} with conflicting labels")

    splits = split_indices(labels, hashes)
    sets = {k: set(hashes[v]) for k, v in splits.items()}
    checks["no_leakage_between_splits"] = not (sets["train"] & sets["test"] or sets["train"] & sets["validation"] or sets["validation"] & sets["test"])
    checks["every_class_in_every_split"] = all(len(np.unique(labels[v])) == 62 for v in splits.values())
    checks["splits_cover_all_samples"] = sum(len(v) for v in splits.values()) == len(images)

    stats = {}
    for k, idx in splits.items():
        x = images[idx].astype(np.float32) / 255.0
        y = labels[idx]
        (PROC / k).mkdir(exist_ok=True)
        np.save(PROC / k / "images.npy", x)
        np.save(PROC / k / "labels.npy", y)
        checks[f"{k}_pixels_in_0_1"] = bool(x.min() >= 0.0 and x.max() <= 1.0 and np.isfinite(x).all())
        stats[k] = {"samples": int(len(y)), "fraction": round(len(y) / len(images), 4),
                    "per_class": {mapping[c]: int(n) for c, n in enumerate(np.bincount(y, minlength=62))}}
        log(f"Saved {k}: {len(y):,}")
        del x

    viz = save_visualization(images, labels, mapping)
    dist = np.bincount(labels, minlength=62)
    (META / "class_mapping.json").write_text(json.dumps(
        {"source": "emnist-byclass-mapping.txt (official)", "label_to_char": {str(k): v for k, v in mapping.items()},
         "char_to_label": {v: k for k, v in mapping.items()}}, indent=2))
    manifest = {
        "dataset": "EMNIST ByClass", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": provenance, "num_classes": 62,
        "official_split": {"train": int(len(tr_y)), "test": int(len(te_y))},
        "total_samples_after_cleaning": int(len(images)), "removed_blank_images": int(len(blank)),
        "exact_duplicate_groups": int((counts > 1).sum()), "duplicate_groups_with_conflicting_labels": conflict,
        "preprocessing": {"orientation": "transposed (EMNIST raw is stored transposed)", "color": "grayscale, white ink on black (EMNIST native)",
                          "size": [28, 28], "dtype": "float32", "range": [0.0, 1.0], "normalization": "pixel / 255"},
        "split": {"method": "stratified per class over exact-duplicate groups (official train+test pooled, then re-split)",
                  "seed": SEED, "ratios": SPLITS},
        "class_distribution": {mapping[c]: int(n) for c, n in enumerate(dist)},
        "class_distribution_summary": {"min": int(dist.min()), "min_class": mapping[int(dist.argmin())],
                                       "max": int(dist.max()), "max_class": mapping[int(dist.argmax())]},
        "splits": stats, "checks": checks, "all_checks_passed": all(checks.values()),
        "visualization": str(viz.relative_to(ROOT)),
    }
    (META / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"Checks: {json.dumps(checks, indent=1)}")
    if not manifest["all_checks_passed"]:
        sys.exit("Some validation checks failed - see manifest")
    log("Done.")


if __name__ == "__main__":
    main()
