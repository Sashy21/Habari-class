"""Evaluation utilities.

python src/evaluate.py --compare                 # model comparison table + chart from results/
python src/evaluate.py --model models/habari-class-afroxlmr --errors   # error analysis + robustness
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from utils import RES, load_splits


def compare():
    rows = []
    for p in sorted(RES.glob("seeds_*.json")):
        d = json.loads(p.read_text())["aggregate"]
        rows.append({"model": p.stem.replace("seeds_", ""),
                     "accuracy": f"{d['test_accuracy']['mean']:.4f} +/- {d['test_accuracy']['std']:.4f}",
                     "macro_f1": f"{d['test_macro_f1']['mean']:.4f} +/- {d['test_macro_f1']['std']:.4f}",
                     "weighted_f1": f"{d['test_weighted_f1']['mean']:.4f} +/- {d['test_weighted_f1']['std']:.4f}"})
    base = RES / "metrics_tfidf_logreg.json"
    if base.exists():
        m = json.loads(base.read_text())
        rows.insert(0, {"model": "tfidf_logreg", "accuracy": f"{m['accuracy']:.4f}",
                        "macro_f1": f"{m['macro_f1']:.4f}", "weighted_f1": f"{m['weighted_f1']:.4f}"})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "model_comparison.csv", index=False)
    print(df.to_string(index=False))


def errors_and_robustness(model_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _, _, te, label2id, id2label = load_splits()
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    def predict(texts, max_len=256, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out.extend(model(**enc).logits.argmax(-1).cpu().tolist())
        return np.array(out)

    y = te.label_id.values
    full = predict(te.headline_text.tolist())
    head = predict(te.headline.fillna("").tolist(), max_len=64)
    res = {"headline_plus_text_macro_f1": float(f1_score(y, full, average="macro")),
           "headline_only_macro_f1": float(f1_score(y, head, average="macro"))}
    med = te.n_words.median()
    for name, mask in [("short_articles", te.n_words <= med), ("long_articles", te.n_words > med)]:
        res[f"{name}_macro_f1"] = float(f1_score(y[mask], full[mask], average="macro"))
    (RES / "robustness.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    err = te.assign(pred=[id2label[i] for i in full])
    err = err[err.label != err.pred][["label", "pred", "headline", "n_words"]]
    err.to_csv(RES / "error_analysis.csv", index=False)
    print(err.groupby(["label", "pred"]).size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--model", default="models/habari-class-afroxlmr")
    ap.add_argument("--errors", action="store_true")
    a = ap.parse_args()
    if a.compare:
        compare()
    if a.errors:
        errors_and_robustness(a.model)
