"""
apps/ui/app.py
──────────────
Streamlit UI for nomos-ai Greek Tax Law RAG system.

Panels:
  - Main Q&A panel with citation display
  - Expandable retrieval trace ("Why was this retrieved?")
  - Corpus status sidebar
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="nomos-ai — Greek Tax Law Q&A",
    page_icon="⚖️",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.citation-box {
    background-color: #f0f4f8;
    border-left: 4px solid #2563eb;
    padding: 10px 14px;
    margin: 6px 0;
    border-radius: 0 6px 6px 0;
    font-size: 0.9em;
}
.stale-warning {
    background-color: #fef3c7;
    border-left: 4px solid #d97706;
    padding: 8px 12px;
    border-radius: 0 4px 4px 0;
}
.disclaimer {
    color: #6b7280;
    font-size: 0.85em;
    font-style: italic;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def ask_api(query: str, pillar: str | None = None) -> dict | None:
    payload: dict = {"query": query}
    if pillar:
        payload["pillar"] = pillar
    try:
        resp = httpx.post(f"{API_BASE}/ask", json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        st.error(f"API error: {e.response.status_code} — {e.response.text}")
        return None
    except httpx.ConnectError:
        st.error(
            f"Cannot connect to API at {API_BASE}. "
            "Make sure the API is running: `uvicorn apps.api.main:app --reload`"
        )
        return None


def get_health() -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def get_sources() -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE}/sources", timeout=5)
        return resp.json()
    except Exception:
        return None


# ── Sidebar: Corpus Status ─────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚖️ nomos-ai")
    st.caption("Greek Tax Law — RAG Q&A System")
    st.divider()

    health = get_health()
    if health:
        status_color = {"ok": "🟢", "degraded": "🟡", "unavailable": "🔴"}.get(
            health.get("status", ""), "⚪"
        )
        st.markdown(f"**API Status:** {status_color} `{health.get('status', 'unknown')}`")
        st.markdown(f"**Database:** {'✅' if health.get('database') else '❌'}")
        st.markdown(f"**Corpus Loaded:** {'✅' if health.get('corpus_loaded') else '❌'}")

        if health.get("corpus_stale"):
            st.markdown(
                '<div class="stale-warning">⚠️ Corpus may be outdated. '
                'A newer codified edition may be available.</div>',
                unsafe_allow_html=True,
            )
    else:
        st.warning("API unavailable")

    st.divider()
    st.subheader("📚 Indexed Laws")
    sources = get_sources()
    if sources and sources.get("sources"):
        for src in sources["sources"]:
            with st.expander(f"**{src['pillar']}** — {src['law_id']}"):
                st.write(f"**Law:** {src['title']}")
                st.write(f"**Codified Edition:** {src['codified_as_of']}")
                st.write(f"**Articles:** {src.get('chunk_count', '—')}")
                if src.get("source_url"):
                    st.markdown(f"[Source ↗]({src['source_url']})")
    else:
        st.info("No laws indexed yet.\nRun: `python scripts/ingest.py --law KFE`")

    st.divider()
    st.caption("v0.1.0 · [GitHub](https://github.com/your-repo/nomos-ai)")


# ── Main Panel ─────────────────────────────────────────────────────────────────

st.title("🏛️ Greek Tax Law — AI-Powered Q&A")
st.markdown(
    "Ask questions about **KFE, KFD, VAT, ENFIA** with mandatory citations "
    "to specific law articles. Answers reference the official codified edition."
)

# Pillar filter
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_area(
        "Question",
        placeholder="e.g. What are the income tax rates for individuals under the KFE?",
        height=100,
        label_visibility="collapsed",
    )
with col2:
    pillar = st.selectbox(
        "Law",
        options=["(All)", "KFE", "KFD", "VAT", "ENFIA"],
        index=0,
    )
    selected_pillar = None if pillar == "(All)" else pillar

ask_button = st.button("🔍 Search", type="primary", use_container_width=True)

# Example questions
with st.expander("💡 Example Questions"):
    examples = [
        "What are the income tax rates for individuals? (Φορολογικοί συντελεστές εισοδήματος)",
        "When must a legal entity file an income tax return? (Υποβολή δήλωσης νομικού προσώπου)",
        "What deductions does the KFE provide for medical expenses? (Εκπτώσεις ιατρικών δαπανών)",
        "What is the definition of taxable income under the KFE? (Ορισμός φορολογητέου εισοδήματος)",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            query = ex
            ask_button = True

# ── Process query ───────────────────────────────────────────────────────────────
if ask_button and query.strip():
    with st.spinner("Searching legislation …"):
        result = ask_api(query.strip(), pillar=selected_pillar)

    if result:
        # Corpus staleness warning
        if result.get("corpus_stale"):
            st.warning("⚠️ The corpus may not reflect the latest codified edition.")

        # Hallucination warning
        if result.get("hallucinated_citations"):
            st.error(
                f"⚠️ Potentially ungrounded citations detected: "
                f"{', '.join(result['hallucinated_citations'])}"
            )

        # Clarification request
        if result.get("clarification_needed"):
            st.info(f"ℹ️ {result['clarification_needed']}")

        # Main answer
        st.subheader("📋 Answer")
        answer_text = result.get("answer", "")
        # Split off disclaimer if present
        if "---" in answer_text:
            main_answer, disclaimer_text = answer_text.rsplit("---", 1)
        else:
            main_answer = answer_text
            disclaimer_text = ""

        st.markdown(main_answer)

        if disclaimer_text:
            st.markdown(
                f'<div class="disclaimer">{disclaimer_text.strip()}</div>',
                unsafe_allow_html=True,
            )

        # Citations
        citations = result.get("citations", [])
        if citations:
            st.subheader("📌 Referenced Articles")
            for citation in citations:
                url = citation.get("source_url", "#")
                st.markdown(
                    f'<div class="citation-box">'
                    f'📖 <strong><a href="{url}" target="_blank">{citation["formatted"]}</a></strong>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Retrieval trace (explainability)
        traces = result.get("retrieval_traces", [])
        if traces:
            with st.expander(f"🔬 Retrieval Details ({len(traces)} articles)"):
                st.caption(
                    "See why each article was retrieved "
                    "(BM25 = lexical match, Vector = semantic similarity, RRF = fused score)"
                )
                for trace in traces:
                    cols = st.columns([2, 1, 1, 1])
                    cols[0].write(f"**Article {trace['article_number']}**")
                    cols[1].metric(
                        "BM25",
                        f"{trace['bm25_score']:.2f}" if trace.get("bm25_score") else "—",
                        delta=f"rank #{trace['bm25_rank']}" if trace.get("bm25_rank") is not None else None,
                    )
                    cols[2].metric(
                        "Vector",
                        f"{trace['vector_score']:.3f}" if trace.get("vector_score") else "—",
                        delta=f"rank #{trace['vector_rank']}" if trace.get("vector_rank") is not None else None,
                    )
                    cols[3].metric("RRF Score", f"{trace['rrf_score']:.4f}")
                    if trace.get("bm25_matched_terms"):
                        st.caption(f"BM25 matched terms: `{', '.join(trace['bm25_matched_terms'][:8])}`")
                    st.divider()

        st.caption(f"Model: `{result.get('model_id', '—')}` · Query ID: `{result.get('query_id', '—')}`")

elif ask_button:
    st.warning("Please enter a question.")
