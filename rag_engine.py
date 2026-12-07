import os
import re
from typing import List, Dict
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(
    name="hybrid_docs", embedding_function=embed_fn
)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def ingest_pdf(file_path: str, source_name: str, chunk_size: int = 800, overlap: int = 120) -> int:
    reader = PdfReader(file_path)
    docs, metas, ids = [], [], []
    chunk_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            chunk = text[start : start + chunk_size].strip()
            if chunk:
                docs.append(chunk)
                metas.append({"source": source_name, "page": page_num})
                ids.append(f"{source_name}_p{page_num}_c{chunk_idx}")
                chunk_idx += 1
            start += chunk_size - overlap

    if docs:
        collection.upsert(documents=docs, metadatas=metas, ids=ids)
    return len(docs)


def hybrid_retrieve(query: str, top_k: int = 5) -> List[Dict]:
    all_data = collection.get(include=["documents", "metadatas"])
    all_docs = all_data.get("documents") or []
    all_metas = all_data.get("metadatas") or []
    all_ids = all_data.get("ids") or []

    if not all_docs:
        return []

    # 1. Dense vector search (ChromaDB)
    n_results = min(top_k * 2, len(all_docs))
    dense_res = collection.query(query_texts=[query], n_results=n_results)
    dense_ids = dense_res["ids"][0]

    # 2. Sparse keyword search (BM25)
    tokenized_corpus = [_tokenize(d) for d in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_ranked_indices = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:n_results]
    bm25_ids = [all_ids[i] for i in bm25_ranked_indices if bm25_scores[i] > 0]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: Dict[str, float] = {}
    k = 60
    for rank, doc_id in enumerate(dense_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    id_to_item = {
        doc_id: {"id": doc_id, "text": doc, "meta": meta}
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
    }
    ranked_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    return [id_to_item[i] for i in ranked_ids if i in id_to_item]


def answer_question(question: str, top_k: int = 5) -> Dict:
    chunks = hybrid_retrieve(question, top_k=top_k)
    if not chunks:
        return {
            "answer": "No documents indexed yet. Please upload at least one PDF first.",
            "citations": [],
        }

    context = "\n\n".join(
        f"[{c['meta']['source']} | Page {c['meta']['page']}]\n{c['text']}"
        for c in chunks
    )
    system_prompt = (
        "You are a precise technical document and resume analyst. "
        "Answer ONLY using the provided context. Cite [Source | Page X] after every claim. "
        "If the answer is not explicitly supported by the context, respond with: "
        "'Insufficient information in the uploaded documents.'"
    )
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.0,
    )
    return {
        "answer": response.choices[0].message.content.strip(),
        "citations": [c["meta"] for c in chunks],
    }