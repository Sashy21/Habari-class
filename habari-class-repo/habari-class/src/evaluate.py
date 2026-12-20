"""Evaluation utilities.

python src/evaluate.py --compare                 # comparison table, bootstrap CIs, significance tests, chart
python src/evaluate.py --model models/habari-class-afroxlmr --errors   # error analysis + robustness

--compare reads results/ only (no GPU needed):
  * seeds_<tag>.json            -> mean +/- sd over seeds (transformers)
  * metrics_tfidf_logreg.json   -> baseline
  * test_predictions_<tag>.csv  -> 95 % bootstrap CI of macro-F1 and a paired bootstrap
                                   test of each model against the baseline
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from utils import RES, ROOT, load_splits

N_BOOT = 2000


def _macro_f1(y, p, labels):
    return f1_score(y, p, average="macro", labels=labels, zero_division=0)


def bootstrap(y, p, labels, base=None, n=N_BOOT, seed=0):
    """95 % CI of macro-F1; if `base` predictions are given, also the paired one-sided p-value
    that the model is NOT better than the baseline (share of resamples where delta <= 0)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    scores = np.array([_macro_f1(y[i], p[i], labels) for i in idx])
    out = {"macro_f1_ci95": [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]}
    if base is not None:
        deltas = scores - np.array([_macro_f1(y[i], base[i], labels) for i in idx])
        out["delta_vs_baseline"] = float(_macro_f1(y, p, labels) - _macro_f1(y, base, labels))
        out["delta_ci95"] = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]
        out["p_value_vs_baseline"] = float((deltas <= 0).mean())
    return out


def compare():
    rows = []
    base = RES / "metrics_tfidf_logreg.json"
    if base.exists():
        m = json.loads(base.read_text())
        rows.append({"model": "tfidf_logreg", "accuracy": m["accuracy"], "accuracy_sd": 0.0,
                     "macro_f1": m["macro_f1"], "macro_f1_sd": 0.0,
                     "weighted_f1": m["weighted_f1"], "weighted_f1_sd": 0.0, "n_seeds": 1})
    for p in sorted(RES.glob("seeds_*.json")):
        d = json.loads(p.read_text())
        agg = d["aggregate"]
        rows.append({"model": p.stem.replace("seeds_", ""),
                     "accuracy": agg["test_accuracy"]["mean"], "accuracy_sd": agg["test_accuracy"]["std"],
                     "macro_f1": agg["test_macro_f1"]["mean"], "macro_f1_sd": agg["test_macro_f1"]["std"],
                     "weighted_f1": agg["test_weighted_f1"]["mean"], "weighted_f1_sd": agg["test_weighted_f1"]["std"],
                     "n_seeds": len(d["per_seed"])})
    if not rows:
        print("No results found in results/. Run baseline.py / finetune.py first.")
        return
    df = pd.DataFrame(rows)

    # bootstrap CIs + paired significance from saved test predictions
    # (transformers: predictions of the seed selected on validation)
    preds = {p.stem.replace("test_predictions_", ""): pd.read_csv(p) for p in RES.glob("test_predictions_*.csv")}
    labels = sorted(set().union(*(set(x["true"]) for x in preds.values()))) if preds else []
    base_pred = preds.get("tfidf_logreg")
    stats = {}
    for tag, pr in preds.items():
        y, p = pr["true"].to_numpy(), pr["pred"].to_numpy()
        b = None
        if base_pred is not None and tag != "tfidf_logreg":
            if len(base_pred) == len(pr) and (base_pred["text"].to_numpy() == pr["text"].to_numpy()).all():
                b = base_pred["pred"].to_numpy()
            else:   # e.g. a --limit smoke-test run
                print(f"[warn] {tag}: test predictions not aligned with baseline; skipping paired test")
        stats[tag] = {"selected_seed_macro_f1": float(_macro_f1(y, p, labels)), **bootstrap(y, p, labels, b)}
    (RES / "significance.json").write_text(json.dumps(stats, indent=2))
    df["selected_macro_f1_ci95"] = df["model"].map(
        lambda t: "[{:.4f}, {:.4f}]".format(*stats[t]["macro_f1_ci95"]) if t in stats else "")
    df["p_vs_baseline"] = df["model"].map(lambda t: stats.get(t, {}).get("p_value_vs_baseline", np.nan))
    df.round(4).to_csv(RES / "model_comparison.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"\nBootstrap: {N_BOOT} test-set resamples. p_vs_baseline = share of resamples where the model's "
          "macro-F1 is not higher than the baseline's (paired).")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (col, c) in enumerate([("accuracy", "#1B5E3B"), ("macro_f1", "#E0A526"), ("weighted_f1", "#C4552D")]):
        ax.bar(x + (k - 1) * 0.26, df[col], 0.26, yerr=df[f"{col}_sd"], capsize=3, label=col, color=c)
    ax.set_xticks(x); ax.set_xticklabels(df["model"])
    ax.set_ylim(max(0, df[["accuracy", "macro_f1", "weighted_f1"]].min().min() - 0.1), 1.0)
    ax.set_title("Test-set performance (error bars: sd over seeds)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(RES / "model_comparison.png", dpi=160); plt.close(fig)


def errors_and_robustness(model_dir, max_len):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _, _, te, label2id, id2label = load_splits()
    tok = AutoTokenizer.from_pretrained(model_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval().to(dev)
    # use the model's own label mapping (guards against a mismatched label_map.json)
    model_l2i = {k: int(v) for k, v in model.config.label2id.items()}
    assert model_l2i == label2id, f"label mismatch: {model_l2i} vs {label2id}"

    def predict(texts, max_len, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with torch.inference_mode():
                out.extend(model(**enc).logits.argmax(-1).cpu().tolist())
        return np.array(out)

    y = te.label_id.values
    full = predict(te.headline_text.tolist(), max_len)
    head = predict(te.headline.fillna("").astype(str).tolist(), 64)
    first50 = predict([" ".join(t.split()[:50]) for t in te.headline_text], max_len)
    res = {"max_len": max_len,
           "headline_plus_text_macro_f1": float(f1_score(y, full, average="macro")),
           "headline_only_macro_f1": float(f1_score(y, head, average="macro")),
           "first_50_words_macro_f1": float(f1_score(y, first50, average="macro"))}
    med = te.n_words.median()
    for name, mask in [("short_articles", te.n_words <= med), ("long_articles", te.n_words > med)]:
        res[f"{name}_macro_f1"] = float(f1_score(y[mask], full[mask], average="macro"))
    (RES / "robustness.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    err = te.assign(pred=[id2label[i] for i in full])
    err = err[err.label != err.pred][["label", "pred", "headline", "n_words"]]
    err.to_csv(RES / "error_analysis.csv", index=False)
    print(f"{len(err)} errors / {len(te)} test articles")
    print(err.groupby(["label", "pred"]).size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--model", default="models/habari-class-afroxlmr")
    ap.add_argument("--max_len", type=int, default=512, help="must match the max_len used in finetune.py")
    ap.add_argument("--errors", action="store_true")
    a = ap.parse_args()
    if not (a.compare or a.errors):
        ap.error("pass --compare and/or --errors")
    if a.compare:
        compare()
    if a.errors:
        mp = Path(a.model)
        if not mp.is_absolute() and not mp.exists() and (ROOT / mp).exists():
            mp = ROOT / mp                      # allow running from any working directory
        errors_and_robustness(str(mp), a.max_len)
