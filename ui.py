import tempfile
import streamlit as st
from rag_engine import ingest_pdf, answer_question

st.set_page_config(page_title="Hybrid RAG Doc & Resume Matcher", layout="wide")
st.title("Hybrid RAG Technical Docs & Resume Matcher")
st.caption("Dense Vector (ChromaDB) + Sparse Keyword (BM25) + Reciprocal Rank Fusion + Groq LLM")

with st.sidebar:
    st.header("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload technical docs, job descriptions, or resumes",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Index Uploaded PDFs") and uploaded_files:
        for f in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.read())
                count = ingest_pdf(tmp.name, source_name=f.name)
            st.success(f"Indexed {f.name} ({count} chunks)")

st.header("2. Ask Grounded Questions")
question = st.text_input(
    "Example: What AI frameworks match the job requirements, and on which page are they listed?"
)
if st.button("Ask") and question:
    with st.spinner("Running Hybrid Retrieval + Groq Inference..."):
        result = answer_question(question)
    st.markdown("### Answer")
    st.write(result["answer"])
    if result["citations"]:
        st.markdown("### Retrieved Sources")
        for c in result["citations"]:
            st.write(f"- **{c['source']}** — Page {c['page']}")