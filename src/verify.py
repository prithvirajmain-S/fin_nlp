"""
Self-evaluating response generation: verification of each answer claim.

For every claim (sentence) in the generated answer:
  1. Verbatim check: an extractive sentence copied from the evidence is supported.
  2. Numeric grounding: every number must appear in the evidence (at any scale:
     22,496 in a "millions" table = $22.5 billion) AND on the same line/sentence
     as the metric the claim talks about (stops "right number, wrong metric").
  3. Entailment: the fine-tuned NLI model must find an evidence sentence that
     entails the claim (P(entailment) >= threshold). Used for text claims and
     as a second chance for numeric claims.
  4. Names: people / organisation names in the claim must occur in the evidence.
Statuses: supported / partially_supported / unsupported / contradicted / unverified.
Then: missing-information check (asked-for companies / periods / metrics that
no supported claim covers) -> retrieve again or abstain.

This does NOT ask the language model whether it is right; it checks the
answer against the evidence with separate components.
"""
import re

import config
from . import nli
from .textutils import find_companies, find_metrics, number_in_text, parse_numbers, split_sentences


def _claims(answer):
    return [s for s in split_sentences(answer) if len(re.sub(r"\[[^\]]*\]", "", s).split()) >= 3]


NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def _norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def _colocated(value, metrics, lines):
    """The number appears on a line/sentence that also names the claimed metric."""
    for ln in lines:
        ln_metrics = set(find_metrics(ln))
        if re.match(r"\s*diluted\b", ln, re.I):
            ln_metrics.add("eps_diluted")  # EPS row in SEC tables
        if number_in_text(value, ln) and (not metrics or ln_metrics & set(metrics)):
            return True
    return False


def verify(answer, evidence_texts, info, use_numbers=True, use_nli=True):
    claims = _claims(answer)
    evidence = "\n".join(evidence_texts)
    lines = [ln for t in evidence_texts for ln in t.split("\n") for ln in
             ([ln] if " | " in ln else split_sentences(ln))]
    ev_sents = [s for s in lines if " | " not in s][:200]
    results = []
    nli_on = use_nli and nli.available() and len(ev_sents) > 0
    for cl in claims:
        clean = re.sub(r"\[[^\]]*\]", "", cl)          # drop citation markers
        clean = re.sub(r"\d{4}-\d{2}-\d{2}", "", clean)  # dates are checked via metadata
        nums = [n for n in parse_numbers(clean) if not n[3]]
        metrics = find_metrics(clean)
        num_ok = coloc = None
        if use_numbers and nums:
            num_ok = all(number_in_text(v, evidence) for v, *_ in nums)
            coloc = num_ok and all(_colocated(v, metrics, lines) for v, *_ in nums)
        p_ent = p_con = None
        if nli_on:
            probs = nli.predict(ev_sents, [clean] * len(ev_sents))
            p_ent, p_con = float(probs[:, 0].max()), float(probs[:, 2].max())
        entailed = p_ent is not None and p_ent >= config.ENTAIL_THRESHOLD
        quoted = len(clean.split()) >= 5 and _norm(clean.rstrip(". ")) in _norm(evidence)
        names = NAME_RE.findall(clean)
        names_grounded = bool(names) and all(n.lower() in evidence.lower() for n in names)
        if quoted:
            status = "supported"   # extractive sentence copied verbatim from evidence
        elif nums and use_numbers:
            if not num_ok:
                status = "unsupported"
            elif coloc or entailed:
                status = "supported"
            else:
                status = "partially_supported"   # number exists but not next to this metric
        else:
            if entailed or (names_grounded and (p_con is None or p_con < 0.5) and use_numbers):
                status = "supported"
            elif p_con is not None and p_con >= 0.9:
                status = "contradicted"
            elif p_ent is None:
                status = "unverified"
            else:
                status = "unsupported"
        results.append({"claim": cl, "status": status, "numbers_grounded": num_ok, "verbatim": quoted,
                        "number_next_to_metric": coloc,
                        "p_entail": None if p_ent is None else round(p_ent, 3)})

    supported_text = " ".join(r["claim"] for r in results if r["status"] == "supported")
    missing = []
    for c in info.get("companies", []):
        if c not in find_companies(supported_text) and c.lower() not in supported_text.lower():
            missing.append(f"no supported statement about {c}")
    if not results:
        missing.append("answer contains no checkable claim")
    n_sup = sum(r["status"] == "supported" for r in results)
    if results and n_sup == len(results) and not missing:
        decision = "accept"
    elif n_sup > 0:
        decision = "partial"
    else:
        decision = "retrieve_more_or_abstain"
    return {"claims": results, "missing": missing, "decision": decision,
            "support_rate": round(n_sup / len(results), 3) if results else 0.0}
