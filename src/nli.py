"""
Loads the fine-tuned NLI model (step 3) and predicts
P(entailment), P(neutral), P(contradiction) for (premise, hypothesis) pairs.
"""
import numpy as np

import config

_cache = {}


def available(model_dir=None):
    d = model_dir or config.NLI_MODEL_DIR
    return (d / "config.json").exists()


def _load(model_dir=None):
    d = str(model_dir or config.NLI_MODEL_DIR)
    if d not in _cache:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).eval()
        _cache[d] = (tok, model, torch)
    return _cache[d]


def predict(premises, hypotheses, model_dir=None, batch_size=16):
    """Returns array (n, 3) in order [entailment, neutral, contradiction]."""
    if not premises:
        return np.zeros((0, 3))
    tok, model, torch = _load(model_dir)
    out = []
    with torch.no_grad():
        for i in range(0, len(premises), batch_size):
            enc = tok(premises[i:i + batch_size], hypotheses[i:i + batch_size],
                      truncation=True, max_length=256, padding=True, return_tensors="pt")
            out.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return np.vstack(out)
