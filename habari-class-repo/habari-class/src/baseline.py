"""Classical baseline: TF-IDF (word + char n-grams) + Logistic Regression.

Usage:  python src/baseline.py
"""
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from utils import RES, ROOT, load_splits, save_report


def logreg(c):
    """LogisticRegression with inverse regularisation strength c (sklearn >=1.10 uses alpha = 1/C)."""
    kw = dict(max_iter=3000, class_weight="balanced")
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, **kw)
    return LogisticRegression(C=c, **kw)


def main():
    tr, va, te, label2id, id2label = load_splits()
    word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
    char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000)
    Xtr = hstack([word.fit_transform(tr.headline_text), char.fit_transform(tr.headline_text)]).tocsr()
    tf = lambda d: hstack([word.transform(d.headline_text), char.transform(d.headline_text)]).tocsr()

    # tune C on the validation split only
    best_c, best_f1 = None, -1
    for c in (1, 3, 10, 30, 100, 300, 1000):
        clf = logreg(c).fit(Xtr, tr.label_id)
        f1 = f1_score(va.label_id, clf.predict(tf(va)), average="macro")
        print(f"C={c}: validation macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    print("Best C:", best_c)
    clf = logreg(best_c).fit(Xtr, tr.label_id)
    pred = clf.predict(tf(te))
    save_report("tfidf_logreg", te.label_id.values, pred, id2label)
    pd.DataFrame({"text": te.headline_text, "true": te.label, "pred": [id2label[i] for i in pred]}
                 ).to_csv(RES / "test_predictions_tfidf_logreg.csv", index=False)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"word": word, "char": char, "clf": clf, "id2label": id2label}, ROOT / "models" / "tfidf_logreg.joblib")


if __name__ == "__main__":
    main()
