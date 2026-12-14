"""
STEP 7 - Demo app for the examiner.
  * upload new documents (HTML, PDF, TXT, DOCX, JSON) -> added incrementally
  * ask any question -> answer split into facts / conflicts / inferences / missing
  * inspect evidence with sources
  * compare the 5 retrieval strategies side by side

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import config
from src.pipeline import QA
from src.retrieval import STRATEGIES
from src.store import DocumentStore

st.set_page_config(page_title="Financial Filing Investigator", layout="wide")


@st.cache_resource
def load():
    store = DocumentStore.load()
    return store, QA(store)


store, qa = load()

# ---------------- sidebar: corpus + upload ----------------
with st.sidebar:
    st.header("Corpus")
    st.write(f"{len(store.docs)} documents | {len(store.chunks)} chunks | {len(store.claims)} claims")
    with st.expander("Documents and metadata"):
        st.dataframe(pd.DataFrame([{"doc_id": d, "type": m.get("doc_type"), "company": m.get("company"),
                                    "period_end": m.get("period_end"), "fiscal": f"{m.get('fiscal_year') or ''} {m.get('fiscal_period') or ''}",
                                    "filed": m.get("filing_date"), "format": m.get("format"),
                                    "words": m.get("n_words"), "most_similar": m.get("most_similar"),
                                    "jaccard": m.get("most_similar_jaccard"), "source": m.get("source_url")}
                                   for d, m in store.docs.items()]), hide_index=True)
    st.header("Upload documents")
    files = st.file_uploader("HTML / PDF / TXT / DOCX / JSON", accept_multiple_files=True,
                             type=["html", "htm", "pdf", "txt", "docx", "json", "md"])
    company = st.selectbox("Company (optional)", ["auto-detect"] + list(config.COMPANIES))
    if st.button("Add to index") and files:
        items = []
        for f in files:
            path = config.UPLOADS / f.name
            path.write_bytes(f.getbuffer())
            it = {"path": str(path), "doc_id": f"upload_{path.stem}", "format": path.suffix[1:],
                  "source_url": f"uploaded:{f.name}"}
            if company != "auto-detect":
                it["company"] = company
            items.append(it)
        with st.spinner("Checking duplicates, chunking, embedding, NER ..."):
            report = store.add_documents(items, verbose=False)
            store.save()
            qa.refresh()
        st.dataframe(pd.DataFrame(report), hide_index=True)

# ---------------- main: question ----------------
st.title("Financial Filing Investigator")
st.caption("Tesla, NVIDIA, Apple | SEC filings 2025-2026 | every fact links to its source")
examples = ["What was Tesla's total revenues for the quarter ended June 30, 2025?",
            "How did NVIDIA's revenue change from the quarter ended April 27, 2025 to the quarter ended July 27, 2025?",
            "Which company reported higher net income: Apple for the quarter ended June 28, 2025 or NVIDIA for the quarter ended July 27, 2025?",
            "Why do Apple's filings report different net sales figures for the period ending June 28, 2025?",
            "Who is the chief financial officer of Tesla?",
            "What does NVIDIA say about export controls and China?"]
q = st.text_input("Your question", value=examples[0])
st.caption("Examples: " + " | ".join(examples[1:]))
c1, c2, c3 = st.columns(3)
strategy = c1.selectbox("Retrieval strategy", STRATEGIES, index=STRATEGIES.index("adaptive"))
k = c2.slider("Top-k", 1, 20, config.TOP_K)
verify_on = c3.checkbox("Verification", value=True)

if st.button("Ask", type="primary") and q:
    with st.spinner("Retrieving, answering and verifying ..."):
        out = qa.answer(q, strategy=strategy, k=k, use_verification=verify_on)
    st.subheader("Answer")
    (st.warning if out["abstained"] else st.success)(out["answer"])
    st.caption(f"intent: {out['intent']} | attempts: {out['attempts']} | {out['latency_s']} s | "
               f"uncertainty: {out['uncertainty']}")
    for n in out.get("notes", []):
        st.info(n)

    tabs = st.tabs(["Supported facts", "Conflicting evidence", "Inferences", "Missing info",
                    "Evidence", "Compare strategies", "Debug"])
    with tabs[0]:
        for f in out["facts"]:
            icon = {"supported": "OK", "partially_supported": "PARTIAL"}.get(f["status"], "NO")
            st.write(f"[{icon}] {f['claim']}")
            if f.get("p_entail") is not None or f.get("numbers_grounded") is not None:
                st.caption(f"status={f['status']} numbers_grounded={f.get('numbers_grounded')} "
                           f"next_to_metric={f.get('number_next_to_metric')} p_entail={f.get('p_entail')}")
    with tabs[1]:
        if not out["conflicts"]:
            st.write("No conflicting values among the retrieved evidence.")
        for c in out["conflicts"]:
            st.markdown(f"**{c['label'].replace('_', ' ')}** - {c['explanation']}")
            st.caption(f"A: {c['a'].get('value', '')} [{c['a']['doc_id']}] {c['a']['sentence'][:200]}")
            st.caption(f"B: {c['b'].get('value', '')} [{c['b']['doc_id']}] {c['b']['sentence'][:200]}")
    with tabs[2]:
        st.write(out["inferences"] or "No inferences (answer is a direct fact).")
        if out["sub_queries"]:
            st.write("Multi-step sub-queries:")
            st.dataframe(pd.DataFrame(out["sub_queries"]), hide_index=True)
        if out.get("evidence_dependency"):
            d = out["evidence_dependency"]
            st.write(f"Combined evidence from {len(d['documents_used'])} document(s): {d['documents_used']}. "
                     f"Single passage containing all values: {'yes' if d['single_passage_sufficient'] else 'no'}")
    with tabs[3]:
        st.write(out["missing"] or "Nothing missing.")
    with tabs[4]:
        for e in out["evidence"]:
            with st.expander(f"{e['doc_id']} | {e['doc_type']} | period {e['period_end']} | score {e['score']}"):
                st.text(e["text"][:3000])
                st.caption(e.get("source_url") or "")
    with tabs[5]:
        cols = st.columns(len(STRATEGIES))
        for col, s in zip(cols, STRATEGIES):
            res = qa.retriever.search(q, s, k=k)
            col.markdown(f"**{s}** ({res['latency_s'] * 1000:.0f} ms)")
            for h in res["hits"]:
                col.caption(f"{h['doc_id']} #{h['chunk_id'].split('#')[-1]}")
    with tabs[6]:
        st.json({k_: v for k_, v in out.items() if k_ not in ("evidence",)})
