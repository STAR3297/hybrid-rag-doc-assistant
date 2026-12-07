\# Hybrid RAG Technical Docs \& Resume Matcher



A \*\*Hybrid Retrieval-Augmented Generation (RAG)\*\* application combining \*\*dense vector embeddings (ChromaDB + `all-MiniLM-L6-v2`)\*\*, \*\*sparse lexical keyword search (`BM25Okapi`)\*\*, and \*\*Reciprocal Rank Fusion (RRF)\*\* with \*\*Groq LLM inference (`openai/gpt-oss-120b`)\*\* for citation-grounded document and resume Q\&A.



\## Key Features

\- \*\*Hybrid Retrieval + RRF:\*\* Merges semantic similarity (ChromaDB) with exact keyword matching (BM25) via Reciprocal Rank Fusion so exact technical acronyms, model names, and semantic concepts are both retrieved accurately.

\- \*\*Page-Level Citations \& Grounding:\*\* Tracks source filenames and page numbers across overlapping chunks and enforces strict context-only generation with explicit refusal when evidence is missing.

\- \*\*Dual Interfaces:\*\* Includes both a \*\*FastAPI\*\* REST service (`/health`, `/ingest`, `/ask`) and an interactive \*\*Streamlit\*\* UI (`ui.py`).



\## System Architecture

```text

\[PDF Upload (Streamlit UI / FastAPI /ingest)]

&#x20;      │  (Chunking: 800 chars, 120 overlap + Page Metadata)

&#x20;      ├──► ChromaDB Persistent Vector Store (all-MiniLM-L6-v2)

&#x20;      └──► BM25Okapi Sparse Index

&#x20;                  │

&#x20;           \[Query Execution]

&#x20;                  ▼

&#x20;    Reciprocal Rank Fusion (Top-K Chunks)

&#x20;                  │

&#x20;                  ▼

&#x20;  Groq Chat Completions (Temperature 0.0 + Citations)

