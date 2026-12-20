# Habari-Class: Kiswahili News Topic Classification

NLP Mini Project 2026 · MSc Information Technology, Strathmore University
Group: _[Member 1] · [Member 2] · [Member 3]_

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
(also on the Hugging Face Hub as `masakhane/masakhanews`). Non-commercial research licence: check the dataset card.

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
Test set (476 articles). Primary metric: **macro-F1**.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Source |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (95 % CI macro-F1 0.737–0.826) | 0.8256 | 0.7851 | 0.8257 | `results/metrics_tfidf_logreg.json` |
| XLM-RoBERTa-base (mean ± sd, 3 seeds) | _fill in after run_ | _…_ | _…_ | `results/seeds_xlmr.json` |
| **AfroXLMR-base (mean ± sd, 3 seeds)** | _fill in after run_ | _…_ | _…_ | `results/seeds_afroxlmr.json` |

> The baseline row was produced by running `src/baseline.py`. Transformer rows must be filled in with the numbers
> from your own GPU run (`python src/evaluate.py --compare` prints the table).
> Per-class scores: `results/per_class_*.csv`; confusion matrices: `results/confusion_*.png`.

## Submitting the model
`models/habari-class-afroxlmr/` is ~1 GB (>100 MB GitHub file limit). Either use **Git LFS**
(`git lfs install && git lfs track "*.safetensors"`) or push the model to the Hugging Face Hub
(see the last cell of the notebook) and paste the Hub link here: **[HF model link]**.

## Limitations
Trained on formal news text (BBC Swahili / VOA Swahili style); may degrade on social media, code-switched (Sheng) or
very short text. Small test set, so differences of 1–2 points can be within seed noise. Source data is non-commercial.

## Citation
Adelani et al. (2023) *MasakhaNEWS: News Topic Classification for African Languages*, IJCNLP-AACL ·
Alabi et al. (2022) *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning*, COLING ·
Conneau et al. (2020) *Unsupervised Cross-lingual Representation Learning at Scale*, ACL.
