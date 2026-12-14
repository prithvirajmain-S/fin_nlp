"""
Automatic document classification: annual_report / quarterly_report /
press_release / other.

Two methods so we can compare:
* RuleClassifier  (baseline): keyword rules.
* TfidfClassifier (ML): TF-IDF (word 1-2 grams) of the first 4,000 words +
  logistic regression. Trained on the documents in the corpus (labels from
  SEC metadata), then used for new uploads that have no label.
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LABELS = ["annual_report", "quarterly_report", "press_release", "other"]


def _head(text, n=4000):
    return " ".join(text.split()[:n])


class RuleClassifier:
    def predict_one(self, text):
        t = _head(text, 1500).lower()
        if re.search(r"form\s+10-k\b|annual report pursuant", t):
            return "annual_report"
        if re.search(r"form\s+10-q\b|quarterly report pursuant", t):
            return "quarterly_report"
        if re.search(r"announces|reports? (?:financial )?results|press release|"
                     r"(?:first|second|third|fourth) quarter .{0,30}results", t):
            return "press_release"
        return "other"

    def predict(self, texts):
        return [self.predict_one(t) for t in texts]


class TfidfClassifier:
    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000,
                                   sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.fitted = False

    def fit(self, texts, labels):
        if len(set(labels)) < 2:
            return self
        X = self.vec.fit_transform([_head(t) for t in texts])
        self.clf.fit(X, labels)
        self.fitted = True
        return self

    def predict(self, texts):
        if not self.fitted:
            return RuleClassifier().predict(texts)
        return list(self.clf.predict(self.vec.transform([_head(t) for t in texts])))

    def predict_proba_one(self, text):
        if not self.fitted:
            return {RuleClassifier().predict_one(text): 1.0}
        p = self.clf.predict_proba(self.vec.transform([_head(text)]))[0]
        return dict(zip(self.clf.classes_, np.round(p, 3)))


def leave_one_out_accuracy(texts, labels):
    """Compare rules vs TF-IDF with leave-one-document-out evaluation."""
    rule_pred = RuleClassifier().predict(texts)
    ml_pred = []
    for i in range(len(texts)):
        tr_t = texts[:i] + texts[i + 1:]
        tr_l = labels[:i] + labels[i + 1:]
        ml_pred.append(TfidfClassifier().fit(tr_t, tr_l).predict([texts[i]])[0])
    acc = lambda p: float(np.mean([a == b for a, b in zip(p, labels)]))
    return {"rule_accuracy": acc(rule_pred), "tfidf_lr_accuracy": acc(ml_pred), "n_docs": len(texts)}
