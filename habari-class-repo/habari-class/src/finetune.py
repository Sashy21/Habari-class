"""Fine-tune a pre-trained transformer for Kiswahili news topic classification.

Examples
--------
# Primary model (African-language adapted), 3 seeds, save best model to models/
python src/finetune.py --model_name Davlan/afro-xlmr-base --tag afroxlmr --save_best

# General multilingual comparison model
python src/finetune.py --model_name xlm-roberta-base --tag xlmr

# Optional small African-language model
python src/finetune.py --model_name castorini/afriberta_base --tag afriberta --lr 5e-5

The TEST split is evaluated once per seed *after* training; model selection
(best epoch, best seed) uses the VALIDATION split only.
"""
import argparse
import inspect
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments, set_seed)

from utils import ROOT, RES, load_splits, save_report


class TextDS(Dataset):
    def __init__(self, df, tok, max_len):
        self.enc = tok(df.headline_text.tolist(), truncation=True, max_length=max_len)
        self.labels = df.label_id.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro")}


class WeightedTrainer(Trainer):
    weights = None

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = self.weights.to(out.logits.device) if self.weights is not None else None
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss


def make_args(**kw):
    params = inspect.signature(TrainingArguments.__init__).parameters
    key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kw[key] = "epoch"
    if "save_only_model" in params:    # skip optimizer state in checkpoints: ~1.1 GB instead of ~3.3 GB/epoch
        kw["save_only_model"] = True
    if "warmup_ratio" not in params:   # transformers >=5: float warmup_steps in [0, 1) is a ratio
        kw["warmup_steps"] = kw.pop("warmup_ratio")
    return TrainingArguments(**kw)


def make_trainer(cls, model, args, tr, va, tok):
    kw = dict(model=model, args=args, train_dataset=tr, eval_dataset=va,
              data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    params = inspect.signature(Trainer.__init__).parameters
    kw["processing_class" if "processing_class" in params else "tokenizer"] = tok
    return cls(**kw)


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # keep only entries logged during training (drop the extra evaluate() call after it ends)
    end = next((i for i, h in enumerate(history) if "train_runtime" in h), len(history))
    history = history[:end]
    tl = [(h["epoch"], h["loss"]) for h in history if "loss" in h]
    vl = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
    vf = [(h["epoch"], h["eval_macro_f1"]) for h in history if "eval_macro_f1" in h]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    if tl: ax[0].plot(*zip(*tl), label="train loss")
    if vl: ax[0].plot(*zip(*vl), marker="o", label="validation loss")
    ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_title("Loss")
    if vf: ax[1].plot(*zip(*vf), marker="o", color="#1B5E3B")
    ax[1].set_xlabel("epoch"); ax[1].set_title("Validation macro-F1")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Davlan/afro-xlmr-base")
    ap.add_argument("--tag", default="afroxlmr")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=10, help="max epochs (early stopping on validation macro-F1)")
    ap.add_argument("--patience", type=int, default=3, help="early-stopping patience in epochs (0 = off)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1, help="gradient accumulation steps (use bs 8 + 2 if OOM)")
    ap.add_argument("--max_len", type=int, default=512,
                    help="articles average ~560 words, so 512 tokens keeps far more context than 256")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/val/test rows (smoke test)")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--class_weights", action="store_true", help="use class-weighted cross-entropy")
    ap.add_argument("--save_best", action="store_true", help="save best-seed model to models/habari-class-<tag>/")
    a = ap.parse_args()

    train, val, test, label2id, id2label = load_splits()
    if a.limit:
        train, val, test = (d.sample(min(a.limit, len(d)), random_state=0).reset_index(drop=True)
                            for d in (train, val, test))
    cuda = torch.cuda.is_available()
    # native bf16 needs compute capability >= 8.0 (A100/L4). is_bf16_supported() also returns True on a
    # T4 (7.5), where bf16 is emulated and ~2x slower than fp16, so check the capability directly.
    bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8
    print(f"device={'cuda:' + torch.cuda.get_device_name(0) if cuda else 'cpu'} bf16={bf16} fp16={cuda and not bf16}")
    tok = AutoTokenizer.from_pretrained(a.model_name)
    ds = {n: TextDS(d, tok, a.max_len) for n, d in [("train", train), ("val", val), ("test", test)]}
    weights = None
    if a.class_weights:
        w = compute_class_weight("balanced", classes=np.arange(len(label2id)), y=train.label_id.values)
        weights = torch.tensor(w, dtype=torch.float)

    RES.mkdir(exist_ok=True)
    out_model = ROOT / "models" / f"habari-class-{a.tag}"
    tmp = ROOT / "models" / f"_tmp_{a.tag}"
    per_seed, best_val = [], -1.0

    for seed in a.seeds:
        set_seed(seed)
        t0 = time.time()
        model = AutoModelForSequenceClassification.from_pretrained(
            a.model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id)
        args = make_args(output_dir=str(tmp), learning_rate=a.lr, num_train_epochs=a.epochs,
                         per_device_train_batch_size=a.bs, per_device_eval_batch_size=32,
                         gradient_accumulation_steps=a.grad_accum,
                         weight_decay=a.weight_decay, warmup_ratio=0.1, lr_scheduler_type="linear",
                         save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
                         metric_for_best_model="macro_f1", greater_is_better=True,
                         bf16=bf16, fp16=cuda and not bf16, seed=seed, data_seed=seed,
                         report_to="none", logging_steps=20)
        trainer = make_trainer(WeightedTrainer if weights is not None else Trainer, model, args, ds["train"], ds["val"], tok)
        if a.patience:
            trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=a.patience))
        if weights is not None:
            trainer.weights = weights
        trainer.train()
        val_m = trainer.evaluate(ds["val"])
        pred = trainer.predict(ds["test"]).predictions.argmax(-1)
        y = test.label_id.values
        m = {"seed": seed, "val_macro_f1": float(val_m["eval_macro_f1"]),
             "best_epoch": float(trainer.state.epoch if trainer.state.best_model_checkpoint is None else
                                 next((h["epoch"] for h in trainer.state.log_history
                                       if h.get("eval_macro_f1") == trainer.state.best_metric), trainer.state.epoch)),
             "train_minutes": round((time.time() - t0) / 60, 2),
             "test_accuracy": float(accuracy_score(y, pred)),
             "test_macro_f1": float(f1_score(y, pred, average="macro")),
             "test_weighted_f1": float(f1_score(y, pred, average="weighted"))}
        per_seed.append(m)
        print(m)
        if m["val_macro_f1"] > best_val:        # best seed chosen on VALIDATION only
            best_val = m["val_macro_f1"]
            save_report(f"{a.tag}", y, pred, id2label)
            pd.DataFrame({"text": test.headline_text, "true": test.label, "pred": [id2label[i] for i in pred]}
                         ).to_csv(RES / f"test_predictions_{a.tag}.csv", index=False)
            plot_curves(trainer.state.log_history, RES / f"curves_{a.tag}.png")
            if a.save_best:
                trainer.save_model(str(out_model)); tok.save_pretrained(str(out_model))
        del trainer, model
        torch.cuda.empty_cache()

    shutil.rmtree(tmp, ignore_errors=True)
    df = pd.DataFrame(per_seed)
    agg = {c: {"mean": float(df[c].mean()), "std": float(df[c].std(ddof=1)) if len(df) > 1 else 0.0}
           for c in df.columns if c != "seed"}
    (RES / f"seeds_{a.tag}.json").write_text(json.dumps({"config": vars(a), "per_seed": per_seed, "aggregate": agg}, indent=2))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
