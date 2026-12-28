"""Phase 3: evaluate the best model on the held-out test split and produce reports/plots."""
from __future__ import annotations
import json, shutil
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F
from model import CharacterCNN

ROOT = Path(__file__).resolve().parent
PROC, META, OUT, REP = ROOT / "data/processed", ROOT / "data/metadata", ROOT / "models/character_cnn", ROOT / "reports"
PAIRS = [("0", "O"), ("1", "l"), ("2", "Z"), ("5", "S"), ("6", "G"), ("8", "B"), ("C", "c"), ("P", "p"), ("X", "x")]


@torch.no_grad()
def main():
    shutil.copy(META / "class_mapping.json", OUT / "class_mapping.json")
    mapping = json.loads((OUT / "class_mapping.json").read_text())["label_to_char"]
    ch = [mapping[str(i)] for i in range(62)]; idx = {c: i for i, c in enumerate(ch)}
    model = CharacterCNN(); model.load_state_dict(torch.load(OUT / "best_model.pt")["state_dict"]); model.eval()
    x, y = np.load(PROC / "test/images.npy"), np.load(PROC / "test/labels.npy")
    probs, loss = [], 0.0
    for i in range(0, len(x), 4096):
        o = model(torch.from_numpy(x[i:i + 4096]).unsqueeze(1))
        loss += F.cross_entropy(o, torch.from_numpy(y[i:i + 4096]), reduction="sum").item(); probs.append(torch.softmax(o, 1).numpy())
    P = np.concatenate(probs); pred = P.argmax(1)
    cm = np.zeros((62, 62), np.int64); np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12); sup = cm.sum(1)
    top3 = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    hist = json.loads((OUT / "training_history.json").read_text())["history"]
    best_ep = json.loads((OUT / "model_metadata.json").read_text())["best_epoch"]
    bh = hist[best_ep - 1]
    pairs = {}
    for a, b in PAIRS:
        ia, ib = idx[a], idx[b]
        pairs[f"{a}/{b}"] = {f"{a}_correct": int(cm[ia, ia]), f"{a}_as_{b}": int(cm[ia, ib]), f"{b}_correct": int(cm[ib, ib]),
                             f"{b}_as_{a}": int(cm[ib, ia]), f"{a}_total": int(sup[ia]), f"{b}_total": int(sup[ib])}
    off = cm.copy(); np.fill_diagonal(off, 0)
    worst = [{"true": ch[i], "predicted": ch[j], "count": int(off[i, j])} for i, j in zip(*np.unravel_index(np.argsort(-off, None)[:15], off.shape))]
    report = {
        "test_samples": int(len(y)), "test_loss": loss / len(y), "test_accuracy": float((pred == y).mean()), "test_top3_accuracy": top3,
        "best_epoch_train_accuracy_augmented": bh["train_acc"], "best_epoch_val_accuracy": bh["val_acc"],
        "macro": {"precision": float(prec.mean()), "recall": float(rec.mean()), "f1": float(f1.mean())},
        "weighted": {k: float((v * sup).sum() / sup.sum()) for k, v in {"precision": prec, "recall": rec, "f1": f1}.items()},
        "per_class": {ch[i]: {"accuracy": rec[i], "precision": prec[i], "recall": rec[i], "f1": f1[i], "support": int(sup[i])} for i in range(62)},
        "confusing_pairs": pairs, "top_confusions": worst, "confusion_matrix": {"labels": ch, "matrix": cm.tolist()},
        "note": "EMNIST is pen-on-paper handwriting; this accuracy does not equal real air-writing accuracy (evaluated in Phase 4).",
    }
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=1))

    # Training curves
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_acc"] for h in hist], "o-", label="train (augmented)"); ax[0].plot(ep, [h["val_acc"] for h in hist], "o-", label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["train_loss"] for h in hist], "o-", label="train (augmented)"); ax[1].plot(ep, [h["val_loss"] for h in hist], "o-", label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REP / "training_curves.png", dpi=120); plt.close(fig)
    # Confusion matrix (row-normalised, log colour)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, a = plt.subplots(figsize=(14, 13)); im = a.imshow(np.log10(cmn + 1e-4), cmap="viridis")
    a.set_xticks(range(62), ch, fontsize=7); a.set_yticks(range(62), ch, fontsize=7); a.set_xlabel("predicted"); a.set_ylabel("true")
    a.set_title("Test confusion matrix (row-normalised, log10)"); fig.colorbar(im, fraction=.04); fig.tight_layout()
    fig.savefig(REP / "confusion_matrix.png", dpi=110); plt.close(fig)
    # Prediction examples
    rng = np.random.default_rng(0); ok = rng.choice(np.flatnonzero(pred == y), 24, replace=False); bad = rng.choice(np.flatnonzero(pred != y), 24, replace=False)
    fig, axs = plt.subplots(6, 8, figsize=(12, 10))
    for k, i in enumerate(np.r_[ok, bad]):
        a = axs.flat[k]; a.imshow(x[i], cmap="gray_r"); a.axis("off")
        a.set_title(f"true {ch[y[i]]} → {ch[pred[i]]} {P[i, pred[i]]:.0%}", fontsize=8, color="green" if pred[i] == y[i] else "red")
    fig.suptitle("Test predictions: top 3 rows correct (green), bottom 3 rows incorrect (red)"); fig.tight_layout()
    fig.savefig(REP / "prediction_examples.png", dpi=110); plt.close(fig)
    print(json.dumps({k: report[k] for k in ["test_accuracy", "test_loss", "test_top3_accuracy", "best_epoch_train_accuracy_augmented", "best_epoch_val_accuracy", "macro", "weighted"]}, indent=1))
    print(json.dumps(pairs, indent=0)); print(worst[:10])


if __name__ == "__main__":
    main()
