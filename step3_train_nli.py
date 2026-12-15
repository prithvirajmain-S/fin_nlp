"""
STEP 3 - Fine-tune a small transformer for Natural Language Inference
(entailment / neutral / contradiction). Used for contradiction detection
and for answer verification.

Data  : MultiNLI (public, licensed for research). Train = random subset of
        the train split; test = 'validation_mismatched' subset (other genres
        than training, so it measures generalisation).
Model : distilroberta-base (82M params) by default. Cross-encoder = premise
        and hypothesis are read TOGETHER, so attention can compare words of
        both sentences directly (better than encoding them separately).
Baselines: majority class, and TF-IDF + logistic regression.

Run:   python step3_train_nli.py                       (about 15-30 min on CPU)
Fast:  python step3_train_nli.py --n_train 5000
Size experiment (step 6 / section G):
       python step3_train_nli.py --base google/electra-small-discriminator --out models/nli_small
GPU (Google Colab) is much faster but not required.
"""
import argparse
import json
import time

import numpy as np
import torch
from datasets import load_dataset
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import config


def load_data(n_train, n_test, seed=42):
    ds = load_dataset("nyu-mll/multi_nli")
    tr = ds["train"].shuffle(seed=seed).select(range(n_train))
    te = ds["validation_mismatched"].shuffle(seed=seed).select(range(n_test))
    pick = lambda d: (list(d["premise"]), list(d["hypothesis"]), np.array(d["label"]))
    return pick(tr), pick(te)


def baselines(train, test):
    (p, h, y), (pt, ht, yt) = train, test
    maj = np.bincount(y).argmax()
    res = {"majority_accuracy": float(np.mean(yt == maj))}
    vp = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    vh = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    X = hstack([vp.fit_transform(p), vh.fit_transform(h)])
    Xt = hstack([vp.transform(pt), vh.transform(ht)])
    clf = LogisticRegression(max_iter=2000, C=2.0).fit(X, y)
    pred = clf.predict(Xt)
    res["tfidf_lr_accuracy"] = float(accuracy_score(yt, pred))
    res["tfidf_lr_macro_f1"] = float(f1_score(yt, pred, average="macro"))
    return res


def finetune(base, train, test, out_dir, epochs, bs, lr, max_len):
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=3, id2label=dict(enumerate(config.NLI_LABELS)),
        label2id={l: i for i, l in enumerate(config.NLI_LABELS)})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    p, h, y = train
    idx = list(range(len(y)))

    def collate(batch):
        enc = tok([p[i] for i in batch], [h[i] for i in batch], truncation=True,
                  max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([int(y[i]) for i in batch])
        return enc

    loader = DataLoader(idx, batch_size=bs, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss          # cross-entropy over 3 labels
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"  epoch {ep + 1} step {step}/{steps} loss {loss.item():.3f} "
                      f"({time.time() - t0:.0f}s)")
    train_time = time.time() - t0

    model.eval()
    pt, ht, yt = test
    preds, t1 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(yt), 64):
            enc = tok(pt[i:i + 64], ht[i:i + 64], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            preds.extend(model(**enc).logits.argmax(-1).cpu().tolist())
    infer_ms = (time.time() - t1) / len(yt) * 1000
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    n_params = sum(x.numel() for x in model.parameters())
    return {"model": base, "params_millions": round(n_params / 1e6, 1),
            "accuracy": float(accuracy_score(yt, preds)),
            "macro_f1": float(f1_score(yt, preds, average="macro")),
            "train_seconds": round(train_time, 1), "inference_ms_per_pair": round(infer_ms, 2),
            "device": device,
            "report": classification_report(yt, preds, target_names=config.NLI_LABELS, output_dict=True)}


def main():
    ap = argparse.ArgumentParser()                             
    ap.add_argument("--base", default=config.NLI_BASE_MODEL)
    ap.add_argument("--out", default=str(config.NLI_MODEL_DIR))
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=128) #token
    a = ap.parse_args()

    print("Loading MultiNLI ...")
    train, test = load_data(a.n_train, a.n_test)
    print("Baselines ...")
    base_res = baselines(train, test)
    print(base_res)
    print(f"Fine-tuning {a.base} on {a.n_train} pairs ...")
    res = finetune(a.base, train, test, a.out, a.epochs, a.bs, a.lr, a.max_len)
    res.update({"baselines": base_res, "n_train": a.n_train, "n_test": a.n_test,
                "epochs": a.epochs, "lr": a.lr, "batch_size": a.bs, "max_len": a.max_len})
    from pathlib import Path
    name = Path(a.out).name
    (config.RESULTS / f"nli_{name}.json").write_text(json.dumps(res, indent=2))
    print(f"\nTest accuracy {res['accuracy']:.3f} (macro-F1 {res['macro_f1']:.3f}) vs "
          f"TF-IDF baseline {base_res['tfidf_lr_accuracy']:.3f}, majority {base_res['majority_accuracy']:.3f}")
    print(f"Saved model to {a.out}")


if __name__ == "__main__":
    main()
