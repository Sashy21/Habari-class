"""Shared helpers: data loading and metric/plot reporting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


def load_splits():
    label2id = json.loads((PROC / "label_map.json").read_text())
    id2label = {v: k for k, v in label2id.items()}
    tr, va, te = (pd.read_csv(PROC / f"{s}.csv") for s in ("train", "validation", "test"))
    return tr, va, te, label2id, id2label


def metrics_dict(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def save_report(tag, y_true, y_pred, id2label):
    """Write metrics JSON, per-class report CSV and confusion-matrix PNG for a model `tag`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RES.mkdir(exist_ok=True)
    names = [id2label[i] for i in range(len(id2label))]
    m = metrics_dict(y_true, y_pred)
    (RES / f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    rep = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(RES / f"per_class_{tag}.csv")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - {tag}")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(RES / f"confusion_{tag}.png", dpi=160); plt.close(fig)
    print(f"[{tag}]", json.dumps(m))
    return m
