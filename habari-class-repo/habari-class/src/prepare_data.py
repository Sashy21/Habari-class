"""Download and prepare the Kiswahili portion of MasakhaNEWS.

Steps: download raw TSVs -> schema check -> build headline_text -> clean ->
de-duplicate / leakage check -> label-encode -> export CSVs + summary + chart.

Usage:  python src/prepare_data.py
"""
import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
BASE = "https://raw.githubusercontent.com/masakhane-io/masakhane-news/main/data/swa"
SPLITS = {"train": "train", "validation": "dev", "test": "test"}  # our name -> file name


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for f in SPLITS.values():
        dest = RAW / f"swa_{f}.tsv"
        if not dest.exists():
            print(f"Downloading {f}.tsv ...")
            urllib.request.urlretrieve(f"{BASE}/{f}.tsv", dest)


URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"<[^>]+>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
ESC_NL_RE = re.compile(r"\\[nrt]")  # literal "\n" sequences left by the scraper


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = ESC_NL_RE.sub(" ", s)
    s = CTRL_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    download()
    PROC.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    frames, summary = {}, {"dropped_missing": {}, "dropped_duplicates": {}}
    for name, f in SPLITS.items():
        # The TSVs use standard CSV quoting (quoted fields may contain tabs and "" escapes);
        # QUOTE_NONE would split one train article into 11 columns and keep stray quote marks.
        df = pd.read_csv(RAW / f"swa_{f}.tsv", sep="\t", dtype=str, keep_default_na=False,
                         na_values=[""], on_bad_lines="error")
        assert {"category", "headline", "text"} <= set(df.columns), df.columns
        n0 = len(df)
        df = df.dropna(subset=["category", "text"]).copy()
        df["headline"] = df["headline"].fillna("")
        summary["dropped_missing"][name] = n0 - len(df)
        df["headline_text"] = (df["headline"].map(clean_text) + ". " + df["text"].map(clean_text)).str.strip(". ")
        df = df[df["headline_text"].str.len() > 20]
        n1 = len(df)
        df = df.drop_duplicates(subset="headline_text")
        summary["dropped_duplicates"][name] = n1 - len(df)
        df["label"] = df["category"].str.strip().str.lower()
        df["hash"] = df["headline_text"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
        frames[name] = df.reset_index(drop=True)

    # leakage check: remove from train/validation any article found in test (and train from val),
    # matching on identical cleaned text OR identical source URL
    keys = {n: set(frames[n]["hash"]) | set(frames[n]["url"].dropna()) for n in ("validation", "test")}
    leaks = {}
    for name, other in [("train", keys["test"] | keys["validation"]), ("validation", keys["test"])]:
        mask = frames[name]["hash"].isin(other) | frames[name]["url"].isin(other)
        leaks[name] = int(mask.sum())
        frames[name] = frames[name][~mask].reset_index(drop=True)
    summary["removed_for_leakage"] = leaks

    labels = sorted(frames["train"]["label"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    (PROC / "label_map.json").write_text(json.dumps(label2id, indent=2, ensure_ascii=False))
    for name, df in frames.items():
        df = df[df["label"].isin(label2id)].copy()
        df["label_id"] = df["label"].map(label2id)
        df["n_words"] = df["headline_text"].str.split().map(len)
        df[["label", "label_id", "headline", "text", "headline_text", "n_words", "url"]].to_csv(
            PROC / f"{name}.csv", index=False)
        frames[name] = df

    summary["labels"] = labels
    summary["n_records"] = {k: len(v) for k, v in frames.items()}
    summary["class_counts"] = {k: v["label"].value_counts().to_dict() for k, v in frames.items()}
    summary["words_per_article"] = {k: v["n_words"].describe().round(1).to_dict() for k, v in frames.items()}
    (RES / "data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # class distribution chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ct = pd.DataFrame({k: v["label"].value_counts() for k, v in frames.items()}).reindex(labels)[["train", "validation", "test"]]
    ax = ct.plot(kind="bar", figsize=(9, 4.5), color=["#1B5E3B", "#E0A526", "#C4552D"])
    ax.set_title("MasakhaNEWS Kiswahili: articles per topic and split")
    ax.set_ylabel("Articles"); ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(RES / "class_distribution.png", dpi=160)


if __name__ == "__main__":
    main()
