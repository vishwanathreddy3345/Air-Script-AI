"""Phase 3: train CharacterCNN on the Phase 2 EMNIST ByClass splits. Run: python3 ml/train.py"""
from __future__ import annotations
import json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from model import CharacterCNN

ROOT = Path(__file__).resolve().parent
PROC, META = ROOT / "data" / "processed", ROOT / "data" / "metadata"
OUT = ROOT / "models" / "character_cnn"
SEED = 42
CFG = {"batch_size": 512, "lr": 1e-3, "weight_decay": 1e-4, "max_epochs": 24, "samples_per_epoch": 217_000, "early_stop_patience": 4,
       "lr_plateau_patience": 1, "lr_factor": 0.3, "optimizer": "Adam", "loss": "cross-entropy",
       "augmentation": {"rotation_deg": 10, "translate_px": 2, "scale": [0.9, 1.1], "brightness": 0.15, "contrast": [0.85, 1.15]}}


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def verify_dataset() -> dict:
    man = json.loads((META / "dataset_manifest.json").read_text())
    mapping = json.loads((META / "class_mapping.json").read_text())["label_to_char"]
    assert man["all_checks_passed"], "Phase 2 manifest reports failed checks"
    expected = [chr(c) for c in [*range(48, 58), *range(65, 91), *range(97, 123)]]
    assert sorted(mapping.values()) == sorted(expected) and len(mapping) == 62
    hashes = {}
    for k in ("train", "validation", "test"):
        x = np.load(PROC / k / "images.npy", mmap_mode="r"); y = np.load(PROC / k / "labels.npy")
        assert x.shape[1:] == (28, 28) and x.dtype == np.float32, f"{k}: bad shape/dtype"
        assert len(x) == len(y) == man["splits"][k]["samples"], f"{k}: count differs from manifest"
        assert len(np.unique(y)) == 62
        s = x[:20000]; assert s.min() >= 0 and s.max() <= 1
        hashes[k] = {hash(r.tobytes()) for r in np.asarray(x).reshape(len(x), -1)}
    assert not (hashes["train"] & hashes["test"]) and not (hashes["train"] & hashes["validation"]) and not (hashes["validation"] & hashes["test"]), "leakage"
    # Orientation check: uppercase 'L' should have its ink in the left column region and bottom rows.
    x = np.load(PROC / "train" / "images.npy", mmap_mode="r"); y = np.load(PROC / "train" / "labels.npy")
    L = np.asarray(x[np.flatnonzero(y == int({v: k for k, v in mapping.items()}["L"]))[:2000]]).mean(0)
    assert L[:, :14].sum() > L[:, 14:].sum() and L[14:].sum() > L[:14].sum() * 0.8, "orientation looks wrong"
    log("Dataset verified: 62 labels, 28x28 float32 in [0,1], upright, splits match manifest, no leakage")
    return {"manifest_created": man["created_utc"], "source_sha256": man["source"]["sha256"],
            "splits": {k: man["splits"][k]["samples"] for k in ("train", "validation", "test")}}


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Batched version of ml/augment.py: small rotation/translation/scale + brightness/contrast. Works on copies."""
    a = CFG["augmentation"]; n = x.shape[0]
    r = lambda lo, hi: torch.rand(n, generator=g) * (hi - lo) + lo
    ang = torch.deg2rad(r(-a["rotation_deg"], a["rotation_deg"])); s = r(*a["scale"])
    t = a["translate_px"] / 14.0
    tx, ty = r(-t, t), r(-t, t)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    mean = out.mean((1, 2, 3), keepdim=True)
    out = (out - mean) * r(*a["contrast"]).view(n, 1, 1, 1) + mean + r(-a["brightness"], a["brightness"]).view(n, 1, 1, 1)
    return out.clamp(0, 1)


@torch.no_grad()
def evaluate(model, x, y, bs=4096):
    model.eval(); loss = correct = 0
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.asarray(x[i:i + bs])).unsqueeze(1); yb = torch.from_numpy(y[i:i + bs])
        out = model(xb); loss += F.cross_entropy(out, yb, reduction="sum").item(); correct += (out.argmax(1) == yb).sum().item()
    return loss / len(x), correct / len(x)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(16)
    OUT.mkdir(parents=True, exist_ok=True)
    data_info = verify_dataset()
    xtr = torch.from_numpy(np.load(PROC / "train" / "images.npy")).unsqueeze(1)
    ytr = torch.from_numpy(np.load(PROC / "train" / "labels.npy"))
    xva, yva = np.load(PROC / "validation" / "images.npy"), np.load(PROC / "validation" / "labels.npy")
    model = CharacterCNN()
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=CFG["lr_factor"], patience=CFG["lr_plateau_patience"])
    g = torch.Generator().manual_seed(SEED)
    hist, best, bad, t0 = [], math.inf, 0, time.time()
    for ep in range(1, CFG["max_epochs"] + 1):
        model.train(); perm = torch.randperm(len(xtr), generator=g)[: CFG["samples_per_epoch"]]; tl = tc = 0; te = time.time()
        for i in range(0, len(perm), CFG["batch_size"]):
            idx = perm[i:i + CFG["batch_size"]]; xb = augment(xtr[idx], g); yb = ytr[idx]
            out = model(xb); loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
        vl, va = evaluate(model, xva, yva)
        sched.step(vl)
        h = {"epoch": ep, "train_loss": tl / len(perm), "train_acc": tc / len(perm), "val_loss": vl, "val_acc": va,
             "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - te, 1)}
        hist.append(h); log(json.dumps(h))
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save({"state_dict": model.state_dict(), "epoch": ep}, OUT / "best_model.pt")
        else:
            bad += 1
            if bad >= CFG["early_stop_patience"]:
                log("Early stopping"); break
        (OUT / "training_history.json").write_text(json.dumps({"config": CFG, "seed": SEED, "history": hist}, indent=2))
    ck = torch.load(OUT / "best_model.pt")
    meta = {"model": "CharacterCNN", "framework": f"PyTorch {torch.__version__}", "input": "float32 [N,1,28,28], white ink on black, values 0..1, upright",
            "output": "62 logits -> softmax", "params": sum(p.numel() for p in model.parameters()),
            "best_epoch": ck["epoch"], "best_val_loss": best, "epochs_run": len(hist),
            "training_seconds": round(time.time() - t0), "seed": SEED, "config": CFG, "dataset": data_info}
    (OUT / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    (OUT / "training_history.json").write_text(json.dumps({"config": CFG, "seed": SEED, "history": hist}, indent=2))
    log("Training finished")


if __name__ == "__main__":
    main()
