"""Dual-index retrieval layer for EmpathyRAG.

Two Chroma collections are kept separate:

* ``empathy_styles``  – conversational empathy examples (Empathetic Dialogues,
  CounselChat).  These show *how* a supportive reply can sound.
* ``clinical_evidence`` – FAQ and PubMed evidence.  This is the default source
  for the RAG arm, so a dialogue example is never presented as a guideline.

The retriever adds the P1 requirements: source filtering, source weights,
deduplication, a similarity threshold, MMR, optional cross-encoder reranking,
history-based query enrichment, and a structured trace of every retrieval.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import config

# Import torch (via config) and the embedding backend before langchain_core /
# chromadb.  On this Windows environment, loading these native libraries in a
# different order can segfault.
from embedding_backend import SentenceTransformerEmbeddings
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def normalize_content(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_content(text).encode("utf-8")).hexdigest()


def document_id(document: Document) -> str:
    metadata = document.metadata or {}
    for key in ("chunk_uid", "source_id", "id", "doc_id"):
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return content_hash(document.page_content)[:16]


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _collection_name(store: Any) -> str:
    collection = getattr(store, "_collection", None)
    return str(getattr(collection, "name", "") or "")


def _embedding_function(store: Any):
    for attribute in ("embeddings", "_embedding_function"):
        candidate = getattr(store, attribute, None)
        if candidate is not None and hasattr(candidate, "embed_query"):
            return candidate
    return None


def _space(store: Any) -> str:
    collection = getattr(store, "_collection", None)
    metadata = getattr(collection, "metadata", None) or {}
    space = metadata.get("hnsw:space")
    if not space and isinstance(metadata.get("hnsw"), dict):
        space = metadata["hnsw"].get("space")
    # Chroma's legacy default is L2.  New EmpathyRAG collections explicitly use
    # cosine, so an unknown value is treated as L2 rather than guessed.
    return str(space or "l2").lower()


def _distance_to_similarity(distance: float, space: str) -> float:
    distance = float(distance)
    if space in {"cosine", "ip"}:
        return max(-1.0, min(1.0, 1.0 - distance))
    return 1.0 / (1.0 + max(distance, 0.0))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


# ---------------------------------------------------------------------------
# Candidate search
# ---------------------------------------------------------------------------

def _search_store(
    store: Any,
    query: str,
    fetch_k: int,
    where: Optional[dict] = None,
) -> List[dict]:
    """Return candidate dicts from a LangChain Chroma store or a test double."""
    collection = getattr(store, "_collection", None)
    embedding_function = _embedding_function(store)
    space = _space(store)
    candidates: List[dict] = []

    if collection is not None and embedding_function is not None:
        query_embedding = embedding_function.embed_query(query)
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": fetch_k,
            "include": ["documents", "metadatas", "distances", "embeddings"],
        }
        if where:
            kwargs["where"] = where
        result = collection.query(**kwargs)
        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        embeddings = result.get("embeddings")
        if embeddings is None:
            embeddings = []
        elif isinstance(embeddings, np.ndarray):
            embeddings = embeddings[0] if embeddings.ndim == 3 else embeddings
        elif len(embeddings):
            embeddings = embeddings[0]
        else:
            embeddings = []
        for index, text in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = distances[index] if index < len(distances) else 1.0
            vector = embeddings[index] if index < len(embeddings) else None
            candidates.append(
                {
                    "text": str(text),
                    "metadata": dict(metadata or {}),
                    "distance": float(distance),
                    "similarity": _distance_to_similarity(distance, space),
                    "embedding": np.asarray(vector, dtype=float) if vector is not None else None,
                    "store": _collection_name(store),
                }
            )
        return candidates

    # Generic LangChain retriever / test double.
    pairs = store.similarity_search_with_score(query, k=fetch_k)
    for document, distance in pairs:
        candidates.append(
            {
                "text": document.page_content,
                "metadata": dict(document.metadata or {}),
                "distance": float(distance),
                "similarity": _distance_to_similarity(distance, space),
                "embedding": None,
                "store": _collection_name(store),
            }
        )
    return candidates


def _embed_candidates(candidates: List[dict], store: Any, query: str) -> None:
    """Fill missing candidate embeddings for MMR when the backend omits them."""
    missing = [c for c in candidates if c.get("embedding") is None]
    if not missing:
        return
    embedding_function = _embedding_function(store)
    if embedding_function is None:
        return
    texts = [c["text"] for c in missing]
    try:
        vectors = embedding_function.embed_documents(texts)
    except Exception:
        vectors = [embedding_function.embed_query(text) for text in texts]
    for candidate, vector in zip(missing, vectors):
        candidate["embedding"] = np.asarray(vector, dtype=float)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class DualIndexRetriever:
    """Retriever over a clinical-evidence index and an optional style index."""

    def __init__(
        self,
        evidence_store: Any,
        style_store: Any = None,
        k: Optional[int] = None,
        fetch_k: Optional[int] = None,
        min_score: Optional[float] = None,
        mmr_lambda: Optional[float] = None,
        enable_mmr: Optional[bool] = None,
        enable_reranker: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        source_weights: Optional[dict] = None,
        include_style: Optional[bool] = None,
    ):
        if evidence_store is None:
            raise ValueError("evidence_store is required")
        self.evidence_store = evidence_store
        self.style_store = style_store
        self.k = int(k if k is not None else config.RETRIEVER_K)
        self.fetch_k = int(fetch_k if fetch_k is not None else config.RETRIEVER_FETCH_K)
        self.min_score = float(min_score if min_score is not None else config.RETRIEVAL_MIN_SCORE)
        self.mmr_lambda = float(
            mmr_lambda if mmr_lambda is not None else config.RETRIEVAL_MMR_LAMBDA
        )
        self.enable_mmr = bool(
            enable_mmr if enable_mmr is not None else config.RETRIEVAL_ENABLE_MMR
        )
        self.enable_reranker = bool(
            enable_reranker if enable_reranker is not None else config.RETRIEVAL_ENABLE_RERANKER
        )
        self.reranker_model = reranker_model or config.RETRIEVAL_RERANKER_MODEL
        self.source_weights = dict(source_weights or config.SOURCE_WEIGHTS)
        self.include_style = bool(
            include_style if include_style is not None else config.RETRIEVAL_INCLUDE_STYLE
        )
        self.max_chunks_per_doc = int(
            getattr(config, "RETRIEVAL_MAX_CHUNKS_PER_DOC", 1)
        )
        self.last_trace: Dict[str, Any] = {}
        self._reranker = None

    # -- query enrichment -------------------------------------------------

    @staticmethod
    def _history_turns(history: Optional[Iterable[Any]]) -> List[Tuple[str, str]]:
        turns: List[Tuple[str, str]] = []
        for item in history or []:
            if isinstance(item, dict):
                role = str(item.get("role", ""))
                content = item.get("content", "")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                role, content = str(item[0]), item[1]
            else:
                continue
            if isinstance(content, list):
                content = " ".join(
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict)
                )
            turns.append((role, str(content or "")))
        return turns

    def enrich_query(
        self,
        query: str,
        history: Optional[Iterable[Any]] = None,
        max_turns: Optional[int] = None,
    ) -> str:
        """Prepend recent user turns when the current message is short."""
        query = str(query or "").strip()
        turns = self._history_turns(history)
        if not turns:
            return query
        # A long, self-contained message does not need historical context.
        if len(query.split()) >= 12:
            return query

        max_turns = int(max_turns if max_turns is not None else config.RETRIEVAL_HISTORY_TURNS)
        previous = [
            content.strip()
            for role, content in turns
            if role == "user" and content.strip() and normalize_content(content) != normalize_content(query)
        ][-max_turns:]
        if not previous:
            return query
        enriched = " ".join(previous[-max_turns:] + [query]).strip()
        return enriched[:1200]

    # -- source filtering -------------------------------------------------

    @staticmethod
    def _where(source_filter: Optional[Sequence[str]]) -> Optional[dict]:
        sources = _as_list(source_filter)
        if not sources:
            return None
        if len(sources) == 1:
            return {"source": sources[0]}
        return {"source": {"$in": sources}}

    # -- MMR --------------------------------------------------------------

    def _mmr(
        self,
        query: str,
        candidates: List[dict],
        k: int,
        store: Any,
    ) -> List[dict]:
        if len(candidates) <= k:
            return candidates
        _embed_candidates(candidates, store, query)
        if any(c.get("embedding") is None for c in candidates):
            return candidates[:k]

        selected: List[int] = []
        remaining = list(range(len(candidates)))
        while remaining and len(selected) < k:
            best_index = None
            best_value = -math.inf
            for index in remaining:
                relevance = float(candidates[index].get("weighted_score", candidates[index]["similarity"]))
                if selected:
                    redundancy = max(
                        _cosine(candidates[index]["embedding"], candidates[j]["embedding"])
                        for j in selected
                    )
                else:
                    redundancy = 0.0
                value = self.mmr_lambda * relevance - (1.0 - self.mmr_lambda) * redundancy
                if value > best_value:
                    best_value = value
                    best_index = index
            selected.append(best_index)
            remaining.remove(best_index)
        return [candidates[i] for i in selected]

    # -- optional reranker ------------------------------------------------

    def _rerank(self, query: str, candidates: List[dict], k: int) -> List[dict]:
        if not candidates:
            return candidates
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model)
        pairs = [(query, candidate["text"]) for candidate in candidates]
        scores = np.asarray(self._reranker.predict(pairs), dtype=float).reshape(-1)
        order = np.argsort(-scores)
        for index, score in zip(order, scores[order]):
            candidates[int(index)]["rerank_score"] = float(score)
        return [candidates[int(index)] for index in order[:k]]

    # -- retrieval --------------------------------------------------------

    def retrieve_with_trace(
        self,
        query: str,
        history: Optional[Iterable[Any]] = None,
        k: Optional[int] = None,
        fetch_k: Optional[int] = None,
        source_filter: Optional[Sequence[str]] = None,
        include_style: Optional[bool] = None,
        min_score: Optional[float] = None,
        use_mmr: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        store: Optional[str] = None,
    ) -> Tuple[List[Document], Dict[str, Any]]:
        """Retrieve documents and return a JSON-serialisable trace.

        ``store`` selects the index explicitly: ``"evidence"``, ``"style"`` or
        ``"both"``.  When it is omitted the historical ``include_style`` flag is
        used (evidence, optionally with style appended).  Evaluation uses the
        explicit selector to keep the two indexes separate.
        """
        k = int(k if k is not None else self.k)
        fetch_k = int(fetch_k if fetch_k is not None else self.fetch_k)
        fetch_k = max(fetch_k, k * 4)
        include_style = self.include_style if include_style is None else bool(include_style)
        if store is None:
            selected = "both" if include_style else "evidence"
        else:
            selected = str(store).strip().lower()
            if selected not in {"evidence", "style", "both"}:
                raise ValueError(
                    f"store must be 'evidence', 'style' or 'both', got {store!r}"
                )
        store_infos = []
        if selected in {"evidence", "both"} and self.evidence_store is not None:
            store_infos.append(("evidence", self.evidence_store))
        if selected in {"style", "both"} and self.style_store is not None:
            store_infos.append(("style", self.style_store))
        if not store_infos:
            raise RuntimeError(f"No vector store available for selection {selected!r}")

        retrieval_query = self.enrich_query(query, history)
        where = self._where(source_filter)
        sources = set(_as_list(source_filter))
        candidates: List[dict] = []
        per_store_counts: Dict[str, int] = {}

        for store_name, store in store_infos:
            if store is None:
                continue
            found = _search_store(store, retrieval_query, fetch_k, where)
            per_store_counts[store_name] = len(found)
            for candidate in found:
                metadata = candidate["metadata"]
                source = str(metadata.get("source", ""))
                if sources and source not in sources:
                    continue
                weight = float(self.source_weights.get(source, 1.0))
                candidate["metadata"] = metadata
                candidate["source"] = source
                candidate["weight"] = weight
                candidate["weighted_score"] = candidate["similarity"] * weight
                candidates.append(candidate)

        # Deduplicate by normalised content, keeping the strongest copy.
        deduped: Dict[str, dict] = {}
        duplicates = 0
        for candidate in candidates:
            key = content_hash(candidate["text"])
            current = deduped.get(key)
            if current is None or candidate["weighted_score"] > current["weighted_score"]:
                if current is not None:
                    duplicates += 1
                deduped[key] = candidate
            else:
                duplicates += 1
        candidates = list(deduped.values())

        threshold = self.min_score if min_score is None else float(min_score)
        before_threshold = len(candidates)
        candidates = [c for c in candidates if c["similarity"] >= threshold]
        after_threshold = len(candidates)
        candidates.sort(key=lambda c: c["weighted_score"], reverse=True)

        # Prefer diverse sources: cap the number of chunks from one document.
        # Without this, two passages from the same long PubMed review can fill
        # most of a top-4 context window.
        document_duplicates = 0
        if self.max_chunks_per_doc > 0:
            per_document: Dict[str, int] = {}
            kept = []
            for candidate in candidates:
                metadata = candidate.get("metadata") or {}
                key = str(
                    metadata.get("doc_id")
                    or metadata.get("source_id")
                    or content_hash(candidate["text"])
                )
                count = per_document.get(key, 0)
                if count >= self.max_chunks_per_doc:
                    document_duplicates += 1
                    continue
                per_document[key] = count + 1
                kept.append(candidate)
            candidates = kept

        use_mmr = self.enable_mmr if use_mmr is None else bool(use_mmr)
        use_reranker = self.enable_reranker if use_reranker is None else bool(use_reranker)

        if use_reranker and candidates:
            # The reranker is the final selection stage: it scores the whole
            # fetched candidate pool and then the best k are kept.  Running MMR
            # first would hide most candidates from the reranker and limit it to
            # reordering an already truncated list.
            candidates = self._rerank(
                retrieval_query, candidates, len(candidates)
            )[: max(k, 1)]
        elif use_mmr:
            # Embeddings must come from the store that produced the candidates;
            # the style and evidence collections share a model today but the
            # selector keeps the two indexes independent if that changes.
            mmr_store = (
                self.evidence_store
                if selected in {"evidence", "both"}
                else self.style_store
            )
            candidates = self._mmr(retrieval_query, candidates, max(k, 1), mmr_store)
        else:
            candidates = candidates[: max(k, 1)]

        documents: List[Document] = []
        result_trace: List[dict] = []
        for rank, candidate in enumerate(candidates[: max(k, 0)], start=1):
            metadata = dict(candidate["metadata"])
            metadata.update(
                {
                    "retrieval_score": round(float(candidate["weighted_score"]), 6),
                    "similarity": round(float(candidate["similarity"]), 6),
                    "retrieval_rank": rank,
                    "retrieval_query": retrieval_query,
                    "source_weight": float(candidate.get("weight", 1.0)),
                }
            )
            if "rerank_score" in candidate:
                metadata["rerank_score"] = round(float(candidate["rerank_score"]), 6)
            documents.append(Document(page_content=candidate["text"], metadata=metadata))
            result_trace.append(
                {
                    "rank": rank,
                    "id": str(metadata.get("chunk_uid") or metadata.get("source_id") or ""),
                    "source": metadata.get("source", ""),
                    "title": metadata.get("title", ""),
                    "url": metadata.get("url", ""),
                    "score": round(float(candidate["weighted_score"]), 6),
                    "similarity": round(float(candidate["similarity"]), 6),
                    "source_weight": round(float(candidate.get("weight", 1.0)), 4),
                    **(
                        {"rerank_score": round(float(candidate["rerank_score"]), 6)}
                        if "rerank_score" in candidate
                        else {}
                    ),
                }
            )

        self.last_trace = {
            "query": str(query),
            "retrieval_query": retrieval_query,
            "k": k,
            "fetch_k": fetch_k,
            "store": selected,
            "include_style": include_style,
            "source_filter": sorted(sources),
            "stores": per_store_counts,
            "candidates_fetched": sum(per_store_counts.values()),
            "duplicates_removed": duplicates,
            "document_duplicates_removed": document_duplicates,
            "before_threshold": before_threshold,
            "after_threshold": after_threshold,
            "after_document_dedupe": len(candidates),
            "returned": len(documents),
            "min_score": threshold,
            "mmr": use_mmr,
            "reranker": use_reranker,
            "results": result_trace,
        }
        return documents, self.last_trace

    def retrieve(self, query: str, **kwargs) -> List[Document]:
        documents, _ = self.retrieve_with_trace(query, **kwargs)
        return documents

    # LangChain-compatible surface used by the unified chat chain.
    def invoke(self, input: Any, **kwargs) -> List[Document]:
        if isinstance(input, dict):
            query = input.get("query") or input.get("question", "")
            history = input.get("history")
            kwargs = {
                "history": history,
                "k": input.get("k"),
                "source_filter": input.get("source_filter"),
                "include_style": input.get("include_style"),
                **kwargs,
            }
        else:
            query = str(input)
        return self.retrieve(query, **kwargs)

    def get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        return self.invoke(query, **kwargs)

    # -- placebo sampling -------------------------------------------------

    def random_documents(
        self,
        k: int = 4,
        seed: int = 42,
        source_filter: Optional[Sequence[str]] = None,
    ) -> List[Document]:
        """Sample random evidence chunks for the placebo condition."""
        collection = getattr(self.evidence_store, "_collection", None)
        if collection is None:
            return []
        result = collection.get(include=["documents", "metadatas"])
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        ids = result.get("ids") or []
        sources = set(_as_list(source_filter))
        rows = []
        for index, text in enumerate(documents):
            metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
            if sources and str(metadata.get("source", "")) not in sources:
                continue
            rows.append((str(text), metadata, str(ids[index]) if index < len(ids) else ""))
        if not rows:
            return []
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(rows), size=min(k, len(rows)), replace=False)
        documents_out = []
        for index in chosen:
            text, metadata, identifier = rows[int(index)]
            metadata = dict(metadata)
            metadata.update(
                {
                    "retrieval_score": 0.0,
                    "similarity": 0.0,
                    "retrieval_rank": len(documents_out) + 1,
                    "retrieval_type": "placebo",
                    "chunk_uid": metadata.get("chunk_uid", identifier),
                }
            )
            documents_out.append(Document(page_content=text, metadata=metadata))
        return documents_out

    def collection_stats(self) -> dict:
        stats = {}
        for name, store in (("evidence", self.evidence_store), ("style", self.style_store)):
            if store is None:
                continue
            collection = getattr(store, "_collection", None)
            stats[name] = {
                "collection": _collection_name(store),
                "count": int(collection.count()) if collection is not None else 0,
                "space": _space(store),
            }
        return stats


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

def format_context_documents(documents: Sequence[Document], include_labels: bool = True) -> str:
    """Format retrieved passages with compact source labels for the prompt."""
    parts = []
    for index, document in enumerate(documents, start=1):
        text = str(document.page_content or "").strip()
        if not text:
            continue
        if include_labels:
            metadata = document.metadata or {}
            source = metadata.get("source", "unknown")
            title = str(metadata.get("title", "") or "").strip()
            label = f"[{index}] {source}"
            if title:
                label += f" | {title[:120]}"
            parts.append(f"{label}\n{text}")
        else:
            parts.append(text)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = {str(item) for item in relevant_ids}
    if not relevant:
        return 0.0
    return 1.0 if any(str(item) in relevant for item in list(retrieved_ids)[:k]) else 0.0


def reciprocal_rank_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = {str(item) for item in relevant_ids}
    for rank, item in enumerate(list(retrieved_ids)[:k], start=1):
        if str(item) in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(gains: Sequence[float], k: int) -> float:
    """Normalised discounted cumulative gain for graded relevance."""
    gains = [float(g) for g in list(gains)[:k]]
    if not gains or max(gains) <= 0:
        return 0.0
    dcg = sum((2 ** gain - 1) / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum((2 ** gain - 1) / math.log2(index + 2) for index, gain in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def retrieval_metrics_for_ranking(
    retrieved_ids: Sequence[str],
    gains: Sequence[float],
    k_values: Sequence[int] = config.RETRIEVAL_KS,
    relevance_threshold: float = 0.0,
) -> dict:
    """Compute hit rate, MRR, and nDCG at several cut-offs for one query.

    All three metrics use the same binary relevant/not-relevant judgement at
    ``relevance_threshold`` so hit rate, MRR and nDCG tell one consistent
    story.  Graded gains remain available through ``ndcg_at_k`` when a study
    explicitly wants graded relevance.
    """
    threshold = float(relevance_threshold)
    relevant = {
        identifier
        for identifier, gain in zip(retrieved_ids, gains)
        if float(gain) >= threshold
    }
    binary_gains = [1.0 if float(gain) >= threshold else 0.0 for gain in gains]
    output = {}
    for k in k_values:
        output[f"hit_rate@{k}"] = hit_rate_at_k(retrieved_ids, relevant, k)
        output[f"mrr@{k}"] = reciprocal_rank_at_k(retrieved_ids, relevant, k)
        output[f"ndcg@{k}"] = ndcg_at_k(binary_gains, k)
    return output


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _existing_collections(client) -> set[str]:
    names = set()
    for collection in client.list_collections():
        names.add(getattr(collection, "name", str(collection)))
    return names


def load_retriever(
    persist_dir: Optional[str] = None,
    embedding_model_name: Optional[str] = None,
    device: Optional[str] = None,
    include_style: Optional[bool] = None,
    require_evidence: bool = True,
) -> DualIndexRetriever:
    """Load the two Chroma collections and return a configured retriever.

    If the new ``clinical_evidence`` collection is missing but the legacy
    ``empathy_rag`` collection exists, the legacy index is used as a temporary
    fallback.  A warning makes the fallback visible in every run.
    """
    import chromadb
    from langchain_chroma import Chroma

    persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
    embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL
    device = device or config.DEVICE

    print(f"Loading embeddings on device: {device}")
    embedding_model = SentenceTransformerEmbeddings(
        model_name=embedding_model_name,
        device=device,
    )

    client = chromadb.PersistentClient(path=persist_dir)
    names = _existing_collections(client)
    evidence_name = config.CHROMA_COLLECTION_EVIDENCE
    style_name = config.CHROMA_COLLECTION_STYLES

    if evidence_name not in names:
        if "empathy_rag" in names:
            print(
                " WARNING: clinical_evidence collection not found; "
                "using legacy empathy_rag index. Rebuild with 02_knowledge_base.py."
            )
            evidence_name = "empathy_rag"
        elif require_evidence:
            raise FileNotFoundError(
                f"No '{config.CHROMA_COLLECTION_EVIDENCE}' collection in {persist_dir}. "
                "Run 02_knowledge_base.py first."
            )
        else:
            return None

    evidence_store = Chroma(
        client=client,
        collection_name=evidence_name,
        embedding_function=embedding_model,
    )
    style_store = None
    if style_name in names:
        style_store = Chroma(
            client=client,
            collection_name=style_name,
            embedding_function=embedding_model,
        )
    elif include_style:
        print(f" WARNING: '{style_name}' collection not found; style retrieval disabled.")

    retriever = DualIndexRetriever(
        evidence_store=evidence_store,
        style_store=style_store,
        include_style=include_style,
    )
    print(
        " Retriever loaded: "
        f"evidence={evidence_store._collection.count()} chunks"
        + (f", style={style_store._collection.count()} chunks" if style_store is not None else "")
    )
    return retriever
