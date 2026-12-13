import chromadb
import re
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.index import CHROMA_PATH, COLLECTION, MODEL_NAME, QUERY_PREFIX

# Small and fast (~90 MB). Later you can try "BAAI/bge-reranker-base" as an experiment.
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None
_col = None
_reranker = None


def _load():
    global _model, _col
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
        _col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION)
    return _model, _col


def _load_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_NAME)
    return _reranker

# The three dividend documents are near-identical, so route by bank type.
DIVIDEND_DOCS = {
    r"small finance bank|\bSFBs?\b": "sfb_dividend_2026.pdf",
    r"payments? banks?|\bPBs?\b": "payments_banks_dividend_2026.pdf",
    r"regional rural bank|\bRRBs?\b": "rrb_dividend_2026.pdf",
}


def route(query: str):
    """Return one source file to restrict the search to, or None."""
    if not re.search(r"dividend", query, re.I):
        return None
    matches = [src for pat, src in DIVIDEND_DOCS.items() if re.search(pat, query, re.I)]
    return matches[0] if len(matches) == 1 else None



def retrieve(query: str, k: int = 5, rerank: bool = True, candidates: int = 30) -> list[dict]:
    model, col = _load()
    n = candidates if rerank else k
    src = route(query)
    kwargs = {}
    if src:
        kwargs["where"] = {"source": src}
        n = min(n, 15)  # each of these documents has only about 16 chunks
    q = model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    res = col.query(
        query_embeddings=q,
        n_results=n,
        include=["documents", "metadatas", "distances"],
        **kwargs,
    )

    results = [
        {"text": d, **m, "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]

    if rerank:
        reranker = _load_reranker()
        pairs = [(query, f"{r['doc_title']}\n{r['text']}") for r in results]
        scores = reranker.predict(pairs)
        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)
        results.sort(key=lambda r: r["rerank_score"], reverse=True)

    return results[:k]


# (question, expected source file, a page the answer is on)
TESTS = [
    ("What is the maximum per-transaction limit for contactless card payments without extra authentication?",
     "card_transactions_directions_2026.pdf", 6),
    ("What is the maximum MDR for debit cards at small merchants on physical POS?",
     "card_transactions_directions_2026.pdf", 12),
    ("What is the maximum dividend as a share of PAT for regional rural banks?",
     "rrb_dividend_2026.pdf", 3),
    ("What is the minimum net worth for a small finance bank to become a universal bank?",
     "universal_banks_licensing_amendment_2026.pdf", 2),
    ("What is the tenure of an Internal Ombudsman?",
     "commercial_banks_internal_ombudsman_2026.pdf", 5),
    ("At what level should rejection of SC/ST loan applications be decided?",
     "sc_st_credit_master_circular_2026.pdf", 4),
]