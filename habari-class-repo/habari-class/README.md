# Habari-Class: Kiswahili News Topic Classification

NLP Mini Project 2026 · MSc Information Technology, Strathmore University
Group: _Mongare · Gitonga · Odoyo_

Fine-tunes an African-language pre-trained transformer (**AfroXLMR-base**) to classify Kiswahili news into
seven topics: *business, entertainment, health, politics, religion, sports, technology*.
A TF-IDF + Logistic Regression baseline and a general multilingual model (XLM-RoBERTa-base) are used for comparison,
and the best model is served in a small Gradio web app.

## Problem
Kiswahili newsrooms, media-monitoring teams and digital archives need automatic topic labels to search,
route and recommend content, but most tooling targets English. Habari-Class provides a reproducible
Kiswahili topic classifier and a demo application.

## Dataset
**MasakhaNEWS, Kiswahili (`swa`)** — Adelani et al. (2023), https://github.com/masakhane-io/masakhane-news
(also on the Hugging Face Hub as `masakhane/masakhanews`). 

| Split | Articles | | Topic | Train | Val | Test |
|---|---|---|---|---|---|---|
| train | 1,658 | | business | 221 | 31 | 64 |
| validation | 237 | | entertainment | 68 | 10 | 20 |
| test | 476 | | health | 350 | 50 | 100 |
| | | | politics | 350 | 50 | 100 |
| | | | religion | 204 | 29 | 59 |
| | | | sports | 350 | 50 | 100 |
| | | | technology | 115 | 17 | 33 |

(Counts after cleaning, produced by `src/prepare_data.py`; see `results/data_summary.json`.)

**Preparation** (`src/prepare_data.py`): parse the TSVs with standard CSV quoting → drop rows without label/text →
`headline_text = headline + ". " + text` → Unicode NFKC normalisation, removal of HTML tags, URLs, escaped newlines and
control characters, whitespace collapsing → drop texts ≤ 20 characters and exact duplicates → **leakage check** (remove
train/validation articles whose text or URL also appears in a later split) → label encoding (`label_map.json`).
The official MasakhaNEWS train/dev/test split is kept so results are comparable with the literature.

## Project structure
```
habari-class/
├── data/
│   ├── raw/            original MasakhaNEWS Kiswahili TSV files (unchanged)
│   └── processed/      train.csv, validation.csv, test.csv, label_map.json
├── src/
│   ├── prepare_data.py download, clean, de-duplicate, leakage check, export
│   ├── baseline.py     TF-IDF + Logistic Regression
│   ├── finetune.py     transformer fine-tuning (multi-seed), saves best model
│   ├── evaluate.py     model comparison, error analysis, robustness checks
│   ├── app.py          Gradio demo
│   └── utils.py        shared data/metric/plot helpers
├── notebooks/finetune_colab.ipynb   end-to-end run on a free Colab GPU
├── models/             tfidf_logreg.joblib (baseline) + habari-class-afroxlmr/ (after training)
├── results/            metrics, per-class reports, confusion matrices, curves, summaries
├── requirements.txt
└── README.md
```

## Installation
```bash
git clone https://github.com/Sashy21/Habari-class.git
cd Habari-class/habari-class-repo/habari-class
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10+ recommended. A GPU is strongly recommended for fine-tuning (free Colab T4 is enough).

## How to run
```bash
python src/prepare_data.py            # 1. data -> data/processed/ , results/data_summary.json
python src/baseline.py                # 2. baseline -> results/metrics_tfidf_logreg.json
python src/finetune.py --model_name Davlan/afro-xlmr-base --tag afroxlmr --save_best   # 3. main model (3 seeds)
python src/finetune.py --model_name xlm-roberta-base --tag xlmr                         # 4. comparison model
python src/evaluate.py --compare                                                         # 5. comparison table + bootstrap CIs/significance
python src/evaluate.py --model models/habari-class-afroxlmr --errors                    # 6. error analysis
python src/app.py                     # 7. demo at http://127.0.0.1:7860
```
Or open `notebooks/finetune_colab.ipynb` in Google Colab and run all cells.

### Training configuration
Max length 512 tokens (articles average ~560 words) · AdamW (weight decay 0.01) · LR 2e-5, linear decay, 10 % warm-up ·
batch 16 · up to 10 epochs with early stopping (patience 3) · best epoch and best seed chosen by **validation** macro-F1 ·
seeds 42/43/44 · bf16 (Ampere+) or fp16 (T4) on GPU. The test set is used only for final reporting.
If you run out of GPU memory: `--bs 8 --grad_accum 2`. Quick CPU smoke test: `--limit 32 --epochs 1 --seeds 42 --max_len 64`.

### Evaluation
* Primary metric **macro-F1** (classes are imbalanced: 68 vs 350 training articles), plus accuracy and weighted-F1.
* Transformers: mean ± sample sd over 3 seeds (`results/seeds_<tag>.json`).
* `evaluate.py --compare` adds a 95 % bootstrap CI (2,000 test resamples) for each model's macro-F1 and a paired
  bootstrap test against the baseline → `results/model_comparison.csv`, `results/significance.json`, `results/model_comparison.png`.
* `evaluate.py --errors` gives error analysis (`results/error_analysis.csv`) and robustness checks
  (headline-only, first-50-words, short vs long articles → `results/robustness.json`).

## Results
Test set (476 articles), Colab Tesla T4 run, outputs saved in `notebooks/finetune_colab.ipynb`. Primary metric: **macro-F1**.

| Model | Accuracy | Macro-F1 | Weighted-F1 | 95 % CI macro-F1 (selected seed) | p vs baseline |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.8256 | 0.7851 | 0.8257 | 0.737–0.826 | – |
| XLM-RoBERTa-base (mean ± sd, 3 seeds) | 0.8550 ± 0.0092 | 0.8106 ± 0.0115 | 0.8564 ± 0.0074 | 0.770–0.856 | 0.095 |
| **AfroXLMR-base (mean ± sd, 3 seeds)** | **0.8768 ± 0.0074** | **0.8510 ± 0.0124** | **0.8774 ± 0.0071** | 0.799–0.881 | **0.006** |

**Key findings**
* Fine-tuned **AfroXLMR beats the baseline by +6.6 macro-F1 points** (mean over seeds); the paired bootstrap test shows this
  is significant (p = 0.006). XLM-R's +2.6 point gain is not significant at the 5 % level (p = 0.095).
* The African-language-adapted model beats the general multilingual model of the same size (XLM-R) by +4.0 points on average,
  with similar seed variance, showing the benefit of African-language adaptive pre-training.
* Per-class F1 (AfroXLMR, selected seed): sports 0.975, religion 0.923, health 0.908, politics 0.863, business 0.762,
  technology 0.762, entertainment 0.711. The weakest classes are the smallest ones (entertainment: 68 training articles).
* Most common errors: politics ↔ business (15 of 59 errors) and technology → entertainment (4), which are genuinely overlapping topics.
* Robustness (`results/robustness.json`): headline only 0.738, first 50 words 0.791, full text 0.843 macro-F1. The model uses
  article body context, not just the headline. Short articles 0.860 vs long 0.808: content beyond 512 tokens is truncated.

Files: `results/seeds_*.json` (per-seed scores), `results/metrics_*.json` (seed selected on validation), `results/per_class_*.csv`,
`results/confusion_*.png`, `results/curves_afroxlmr.png`, `results/model_comparison.{csv,png}`, `results/significance.json`,
`results/robustness.json`, `results/error_top_confusions_afroxlmr.csv`.

> **Provenance.** The transformer result files were restored from the printed output of that Colab run (the notebook
> keeps the full logs). Per-class CSVs are computed from the confusion matrices and reproduce the logged accuracy and
> macro/weighted-F1 exactly. Not restored: per-article transformer test predictions and the full per-article error list;
> re-running the notebook regenerates them. The curve plot shows one extra point at the last epoch (the final evaluation
> of the reloaded best checkpoint); `finetune.py` now omits it.

## Trained model
The fine-tuned model (`models/habari-class-afroxlmr/`, ~1.1 GB) is larger than GitHub's 100 MB file limit, so it is not
stored in this repository. **Download:** [link to be added]. To regenerate it, run the Colab notebook (about 30 min on a
free T4 for 3 seeds); `finetune.py --save_best` writes it to `models/habari-class-afroxlmr/`. Load it with:
```python
from transformers import pipeline
clf = pipeline("text-classification", model="models/habari-class-afroxlmr", truncation=True, max_length=512)
clf("Wizara ya Afya imetoa tahadhari kuhusu ongezeko la visa vya malaria.")   # -> health
```
The TF-IDF baseline model (`models/tfidf_logreg.joblib`) is included, and `src/app.py` falls back to it automatically.

## Limitations
Trained on formal news text (BBC Swahili / VOA Swahili style); may degrade on social media, code-switched (Sheng) or
very short text. Small test set, so differences of 1–2 points can be within seed noise. Source data is non-commercial.

## Citation
Adelani et al. (2023) *MasakhaNEWS: News Topic Classification for African Languages*, IJCNLP-AACL ·
Alabi et al. (2022) *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning*, COLING ·
Conneau et al. (2020) *Unsupervised Cross-lingual Representation Learning at Scale*, ACL.
