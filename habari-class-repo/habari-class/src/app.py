"""Habari-Class demo: paste Kiswahili news text, get the predicted topic.

python src/app.py                                   # uses models/habari-class-afroxlmr if present
HABARI_MODEL=<hf-hub-id-or-path> python src/app.py  # use a Hub model
Falls back to the TF-IDF baseline if no transformer model is available.
"""
import os
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("HABARI_MODEL", str(ROOT / "models" / "habari-class-afroxlmr"))

EXAMPLES = [
    "Timu ya taifa ya soka imeshinda mechi ya kirafiki dhidi ya wenyeji wao kwa mabao mawili kwa moja.",
    "Wizara ya Afya imetoa tahadhari kuhusu ongezeko la visa vya malaria katika maeneo ya pwani.",
    "Benki Kuu imepandisha kiwango cha riba ili kudhibiti mfumuko wa bei nchini.",
    "Rais amewahutubia wabunge kuhusu mswada mpya wa fedha utakaojadiliwa wiki ijayo.",
    "Kampuni ya teknolojia imezindua simu mpya yenye uwezo wa kutumia mtandao wa 5G.",
    "Waumini wamekusanyika msikitini na kanisani kuombea amani wakati wa sikukuu.",
]

MAX_LEN = int(os.environ.get("HABARI_MAX_LEN", 512))   # must match finetune.py --max_len


def _use_transformer(m: str) -> bool:
    """Local model dir with a config, or an explicitly set Hub id (e.g. user/habari-class-afroxlmr)."""
    return (Path(m) / "config.json").exists() or ("HABARI_MODEL" in os.environ and not Path(m).exists())


if _use_transformer(MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval().to(DEV)
    id2label = model.config.id2label
    SOURCE = f"fine-tuned transformer ({MODEL})"

    def predict(text):
        if not text or not text.strip():
            return {}
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            p = torch.softmax(model(**enc).logits, -1)[0].tolist()
        return {id2label[i]: p[i] for i in range(len(p))}
else:  # baseline fallback
    SOURCE = "TF-IDF + Logistic Regression baseline (no fine-tuned model found)"
    import joblib
    from scipy.sparse import hstack
    b = joblib.load(ROOT / "models" / "tfidf_logreg.joblib")

    def predict(text):
        if not text or not text.strip():
            return {}
        X = hstack([b["word"].transform([text]), b["char"].transform([text])]).tocsr()
        p = b["clf"].predict_proba(X)[0]
        return {b["id2label"][i]: float(p[i]) for i in range(len(p))}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=8, label="Habari / Kiswahili news text"),
    outputs=gr.Label(num_top_classes=7, label="Predicted topic"),
    examples=EXAMPLES,
    title="Habari-Class: Kiswahili News Topic Classifier",
    description="Paste a Kiswahili headline or article. The model predicts its topic "
                "(business, entertainment, health, politics, religion, sports, technology).\n\n"
                f"Model: {SOURCE}",
)

if __name__ == "__main__":
    demo.launch()
