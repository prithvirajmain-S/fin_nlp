"""
Named entity recognition + relation extraction.

* NER: spaCy en_core_web_sm (ORG, PERSON, MONEY, DATE, PERCENT, GPE, PRODUCT).
* Relations:
  1. role relations  PERSON --[CEO/CFO/...]--> COMPANY (patterns over NER output)
  2. financial relations  COMPANY --[reported revenue]--> VALUE (from claims.py)
  3. co-mention relations  ORG -- ORG in the same sentence (e.g. customers, suppliers)
These feed the entity graph used for relationship-oriented retrieval.
"""
import re

import config

ROLE_RE = re.compile(r"(chief executive officer|ceo|chief financial officer|cfo|"
                     r"chief accounting officer|chief operating officer|coo|president|"
                     r"chairman|director|treasurer|secretary)", re.I)
ROLE_NORMAL = {"ceo": "chief executive officer", "cfo": "chief financial officer",
               "coo": "chief operating officer"}

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load(config.SPACY_MODEL, exclude=["parser", "lemmatizer"])
        if "senter" in _nlp.pipe_names:
            _nlp.enable_pipe("senter")
        else:
            _nlp.add_pipe("sentencizer")
        _nlp.max_length = 2_000_000
    return _nlp


KEEP = {"ORG", "PERSON", "GPE", "PRODUCT", "MONEY", "DATE", "PERCENT", "LAW"}


def extract(texts, company_of_text):
    """Run NER over many chunks. Returns list of (entities, relations) per chunk."""
    nlp = get_nlp()
    results = []
    for doc, company in zip(nlp.pipe(texts, batch_size=32), company_of_text):
        ents = sorted({(e.text.strip(), e.label_) for e in doc.ents
                       if e.label_ in KEEP and len(e.text.strip()) > 1})
        rels = []
        for sent in doc.sents:
            persons = [e for e in sent.ents if e.label_ == "PERSON"]
            orgs = [e.text.strip() for e in sent.ents if e.label_ == "ORG"]
            for p in persons:
                window = sent.text[max(0, p.start_char - sent.start_char - 5):
                                   p.end_char - sent.start_char + 80]
                for m in ROLE_RE.finditer(window):
                    role = ROLE_NORMAL.get(m.group(1).lower(), m.group(1).lower())
                    rels.append((p.text.strip(), role, company))
            for i in range(len(orgs)):
                for j in range(i + 1, len(orgs)):
                    if orgs[i].lower() != orgs[j].lower():
                        rels.append((orgs[i], "mentioned_with", orgs[j]))
        results.append(([list(e) for e in ents], [list(r) for r in rels[:30]]))
    return results
