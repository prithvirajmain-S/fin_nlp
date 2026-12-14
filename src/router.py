"""
Query analysis and adaptive strategy selection.

1. Intent classification (transformer task): MiniLM sentence embeddings +
   logistic regression, trained on data/intent_train.csv (hand-written,
   separate from the evaluation queries). Baseline: keyword rules.
2. Query features: companies, periods, metrics, quoted exact terms.
3. Routing table: intent + features -> which retrievers, with which weights,
   which filters, and whether the query must be decomposed (multi-step).
"""
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import config
from .dense import embed
from .textutils import find_companies, find_metrics, find_periods, find_unknown_companies

INTENTS = ["lookup", "explanation", "temporal", "relationship", "comparison", "conflict"]


class RuleIntent:
    def predict_one(self, q):
        l = q.lower()
        if re.search(r"\b(contradict|conflict|disagree|inconsistent|differ(ent)? figures|"
                     r"why do .* (show|report) different)", l):
            return "conflict"
        if re.search(r"\b(compare|versus|vs\.?|which (company|one|of)|higher|lower|more than|less than)\b", l):
            return "comparison"
        if re.search(r"\b(change|grow|growth|increase|decrease|trend|between .* and|from .* to|over time)\b", l):
            return "temporal"
        if re.search(r"\b(who|ceo|cfo|officer|director|subsidiar|supplier|customer|partner|acquire)\w*", l):
            return "relationship"
        if re.search(r"\b(why|how|explain|reason|risk|describe|what drove|impact)\b", l):
            return "explanation"
        return "lookup"

    def predict(self, qs):
        return [self.predict_one(q) for q in qs]


class EmbeddingIntent:
    def __init__(self):
        self.clf = LogisticRegression(max_iter=3000, C=4.0)

    def fit(self, queries, labels):
        self.clf.fit(embed(queries), labels)
        return self

    def predict(self, qs):
        return list(self.clf.predict(embed(qs)))

    def predict_one(self, q):
        return self.predict([q])[0]


def train_intent_classifier():
    df = pd.read_csv(config.DATA / "intent_train.csv")
    model = EmbeddingIntent().fit(df["query"].tolist(), df["intent"].tolist())
    with open(config.MODELS / "intent_clf.pkl", "wb") as f:
        pickle.dump(model.clf, f)
    return model


_intent_model = None


def get_intent_model():
    global _intent_model
    if _intent_model is None:
        p = config.MODELS / "intent_clf.pkl"
        if p.exists():
            m = EmbeddingIntent()
            with open(p, "rb") as f:
                m.clf = pickle.load(f)
            _intent_model = m
        else:
            _intent_model = RuleIntent()
    return _intent_model


ROUTES = {  # intent -> retriever weights, filters, decomposition
    "lookup":       {"bm25": 1.0, "dense": 0.5, "graph": 0.0, "period_filter": True,  "decompose": False, "k_mult": 1},
    "explanation":  {"bm25": 0.4, "dense": 1.0, "graph": 0.0, "period_filter": True,  "decompose": False, "k_mult": 1},
    "temporal":     {"bm25": 1.0, "dense": 0.6, "graph": 0.0, "period_filter": True,  "decompose": True,  "k_mult": 1},
    "relationship": {"bm25": 0.6, "dense": 0.6, "graph": 1.0, "period_filter": False, "decompose": False, "k_mult": 1},
    "comparison":   {"bm25": 1.0, "dense": 0.6, "graph": 0.0, "period_filter": True,  "decompose": True,  "k_mult": 1},
    "conflict":     {"bm25": 1.0, "dense": 0.6, "graph": 0.0, "period_filter": False, "decompose": False, "k_mult": 2},
}


def analyse(query: str, use_model=True):
    intent = (get_intent_model() if use_model else RuleIntent()).predict_one(query)
    companies, periods, metrics = find_companies(query), find_periods(query), find_metrics(query)
    # query characteristics can override the classifier (they are more reliable)
    if len(companies) >= 2 and metrics and intent not in ("conflict",):
        intent = "comparison"
    elif len(periods) >= 2 and metrics and intent in ("lookup", "explanation"):
        intent = "temporal"
    route = dict(ROUTES[intent])
    low = query.lower()
    if re.search(r"\b(quarter|three months|q[1-4])\b", low):
        want_type = "3M"
    elif "six months" in low or "first half" in low:
        want_type = "6M"
    elif "nine months" in low:
        want_type = "9M"
    elif re.search(r"\b(fiscal year|full year|annual|year ended|for the year)\b", low) or \
            any(p["kind"] == "year" for p in periods):
        want_type = "12M"
    else:
        want_type = None
    quoted = re.findall(r'"([^"]+)"', query)
    if quoted or re.search(r"\b(exact|exactly|term|phrase)\b", query.lower()):
        route["bm25"] += 0.5  # exact terminology -> trust lexical matching more
    return {"query": query, "intent": intent, "route": route,
            "companies": companies, "periods": periods, "metrics": metrics, "quoted": quoted,
            "want_type": want_type,
            "unknown_companies": [] if companies else find_unknown_companies(query)}


def intent_scores(queries, gold):
    """Accuracy of rules vs embedding classifier (for the report)."""
    rule = RuleIntent().predict(queries)
    model = get_intent_model().predict(queries)
    acc = lambda p: float(np.mean([a == b for a, b in zip(p, gold)]))
    return {"rule_accuracy": acc(rule), "embedding_lr_accuracy": acc(model), "n": len(gold)}
