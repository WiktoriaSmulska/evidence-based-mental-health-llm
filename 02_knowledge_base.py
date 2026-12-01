"""Build the two EmpathyRAG indexes.

``clinical_evidence`` contains FAQ and targeted PubMed records.  ``empathy_styles``
contains Empathetic Dialogues and CounselChat examples.  Keeping the indexes
separate prevents a conversational example from being retrieved as if it were a
clinical guideline.  The legacy ``empathy_rag`` collection is left untouched.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Import the embedding backend before chromadb/langchain vector-store modules.
from embedding_backend import SentenceTransformerEmbeddings

import chromadb
import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm.auto import tqdm

import config
from data_quality import content_hash, ensure_metadata_columns, is_low_quality
from retrieval import DualIndexRetriever
from run_logging import RunContext


REQUIRED_COLUMNS = {"document", "source", "doc_type"}


def _normalize_content(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def _reset_collection(client, collection_name):
    existing = {getattr(collection, "name", str(collection)) for collection in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"   Deleted existing collection: {collection_name}")


def _count_unique_collection_contents(collection, page_size=1000):
    total = collection.count()
    seen = set()
    offset = 0
    while offset < total:
        page = collection.get(include=["documents"], limit=page_size, offset=offset)
        documents = page.get("documents") or []
        if not documents:
            break
        seen.update(content_hash(document) for document in documents)
        offset += len(documents)
    return len(seen)


def _safe_metadata(value):
    """Convert pandas/numpy values to types Chroma accepts."""
    if value is None:
        return ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return ""
    return str(value)


def _metadata_for_row(row: pd.Series, index_name: str, doc_id: str, chunk_id: int) -> dict:
    metadata = {
        "source": _safe_metadata(row.get("source", "")),
        "doc_type": _safe_metadata(row.get("doc_type", "")),
        "source_id": _safe_metadata(row.get("source_id", doc_id)),
        "title": _safe_metadata(row.get("title", "")),
        "url": _safe_metadata(row.get("url", "")),
        "topic": _safe_metadata(row.get("topic", "")),
        "license": _safe_metadata(row.get("license", "")),
        "authors": _safe_metadata(row.get("authors", "")),
        "year": _safe_metadata(row.get("year", "")),
        "pub_types": _safe_metadata(row.get("pub_types", "")),
        "index_name": index_name,
        "doc_id": str(doc_id),
        "chunk_id": int(chunk_id),
        "chunk_uid": f"{index_name}:{doc_id}:{chunk_id}",
        "source_weight": float(config.SOURCE_WEIGHTS.get(str(row.get("source", "")), 1.0)),
    }
    return {key: value for key, value in metadata.items() if value is not None}


def _apply_quotas(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Deterministically cap each source at its configured quota."""
    selected = []
    summary = {}
    for source, group in frame.groupby("source"):
        quota = int(config.SOURCE_QUOTAS.get(source, len(group)))
        chosen = group.sample(n=min(quota, len(group)), random_state=42) if len(group) > quota else group
        selected.append(chosen)
        summary[str(source)] = {
            "before": int(len(group)),
            "after": int(len(chosen)),
            "quota": quota,
        }
    if not selected:
        return frame.copy(), summary
    return pd.concat(selected, ignore_index=True), summary


def _chunk_frame(
    frame: pd.DataFrame,
    index_name: str,
    splitter: RecursiveCharacterTextSplitter,
    seen_content: set,
) -> tuple[list[Document], dict]:
    chunks = []
    duplicates = 0
    skipped = 0
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc=f"Chunking {index_name}"):
        text = str(row.get("document", "")).strip()
        if is_low_quality(text, min_chars=40):
            skipped += 1
            continue
        source_id = str(row.get("source_id", "")).strip() or content_hash(text)[:12]
        doc_id = f"{row.get('source', 'unknown')}:{source_id}"
        for chunk_id, chunk in enumerate(splitter.split_text(text)):
            text_hash = content_hash(chunk)
            if text_hash in seen_content:
                duplicates += 1
                continue
            seen_content.add(text_hash)
            chunks.append(
                Document(
                    page_content=chunk,
                    metadata=_metadata_for_row(row, index_name, doc_id, chunk_id),
                )
            )
    return chunks, {
        "documents": int(len(frame)),
        "chunks": int(len(chunks)),
        "duplicates_removed": int(duplicates),
        "skipped_documents": int(skipped),
    }


def _build_collection(client, collection_name, chunks, embedding_model):
    _reset_collection(client, collection_name)
    if not chunks:
        print(f"   WARNING: no chunks for {collection_name}; creating an empty collection")
        return client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": config.CHROMA_SPACE},
        )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": config.CHROMA_SPACE},
    )
    batch_size = 500
    for start in tqdm(range(0, len(chunks), batch_size), desc=f"Embedding {collection_name}"):
        batch = chunks[start:start + batch_size]
        collection.upsert(
            ids=[document.metadata["chunk_uid"] for document in batch],
            documents=[document.page_content for document in batch],
            metadatas=[document.metadata for document in batch],
            embeddings=embedding_model.embed_documents([document.page_content for document in batch]),
        )
    return collection


def _verify_collection(collection, expected_chunks: int):
    count = collection.count()
    unique = _count_unique_collection_contents(collection)
    if count != expected_chunks:
        raise RuntimeError(
            f"Collection {collection.name}: count ({count}) != expected chunks ({expected_chunks})."
        )
    if unique != count:
        raise RuntimeError(
            f"Collection {collection.name}: unique contents ({unique}) != count ({count})."
        )
    return {"count": int(count), "unique_contents": int(unique)}


def _test_retrieval(client, embedding_model, report):
    print("\n═══ Step 5: Retrieval smoke test ═══")
    evidence = Chroma(
        client=client,
        collection_name=config.CHROMA_COLLECTION_EVIDENCE,
        embedding_function=embedding_model,
    )
    style = Chroma(
        client=client,
        collection_name=config.CHROMA_COLLECTION_STYLES,
        embedding_function=embedding_model,
    )
    retriever = DualIndexRetriever(evidence_store=evidence, style_store=style)
    queries = [
        "I feel really anxious and I don't know what to do",
        "What are the symptoms of depression?",
        "How can I cope with grief after losing someone?",
        "I'm having trouble sleeping because of stress",
        "How do I build self-esteem?",
    ]
    for query in queries:
        documents, trace = retriever.retrieve_with_trace(query, k=config.RETRIEVER_K)
        seen = set()
        for document in documents:
            key = content_hash(document.page_content)
            if key in seen:
                raise RuntimeError(f"Duplicate fragment returned for query: {query}")
            seen.add(key)
        style_sources = {"empathetic_dialogues", "counsel_chat"}
        if any(document.metadata.get("source") in style_sources for document in documents):
            raise RuntimeError("Style examples leaked into the default evidence retrieval")
        print(f"\n Query: {query}")
        print(
            f"   returned={trace['returned']}, fetched={trace['candidates_fetched']}, "
            f"duplicates={trace['duplicates_removed']}, min_score={trace['min_score']}"
        )
        for result in trace["results"]:
            print(
                f"   [{result['rank']}] {result['source']} | "
                f"score={result['score']:.3f} | {result['title'][:70]}"
            )

    style_documents, style_trace = retriever.retrieve_with_trace(
        "I feel really anxious and I don't know what to do",
        k=3,
        include_style=True,
    )
    print(
        "\n Style-inclusive probe: "
        f"evidence={style_trace['stores'].get('evidence', 0)}, "
        f"style={style_trace['stores'].get('style', 0)}, returned={len(style_documents)}"
    )
    report["retrieval_smoke_test"] = {
        "queries": len(queries),
        "default_evidence_only": True,
        "style_inclusive_returned": len(style_documents),
    }


def main():
    print("=" * 50)
    print(" EmpathyRAG — Knowledge Base Builder (P1)")
    print("=" * 50)

    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
    run = RunContext(
        kind="knowledge_base",
        output_dir=config.PROCESSED_DIR,
        prefix="kb",
        argv=sys.argv[1:],
        manifest_name="knowledge_base_run.json",
    )
    run.start()

    print("\n═══ Step 1: Loading prepared documents ═══")
    csv_path = os.path.join(config.PROCESSED_DIR, "all_documents.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}; run 01_data_preparation.py first.")
    frame = pd.read_csv(csv_path, dtype=str).fillna("")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"all_documents.csv is missing columns: {sorted(missing)}")
    frame = ensure_metadata_columns(
        frame,
        ("source_id", "title", "url", "topic", "license", "authors", "year", "pub_types"),
    )
    print(f"Total documents: {len(frame)}")
    print(f"Source breakdown:\n{frame['source'].value_counts().to_string()}")

    frame["index_name"] = ""
    frame.loc[frame["source"].isin(config.STYLE_SOURCES), "index_name"] = "styles"
    frame.loc[frame["source"].isin(config.EVIDENCE_SOURCES), "index_name"] = "evidence"
    unknown = frame[frame["index_name"] == ""]
    if not unknown.empty:
        print(f"WARNING: ignoring {len(unknown)} documents from unknown sources: {unknown['source'].unique().tolist()}")
        frame = frame[frame["index_name"] != ""].copy()

    if frame.empty:
        raise RuntimeError("No documents belong to the style or evidence indexes.")

    frame = frame[~frame["document"].map(lambda text: is_low_quality(text, min_chars=40))].copy()
    print(f"Usable documents after quality filter: {len(frame)}")

    print("\n═══ Step 2: Applying source quotas ═══")
    frame, quota_summary = _apply_quotas(frame)
    for source, summary in quota_summary.items():
        print(
            f"   {source}: {summary['before']} -> {summary['after']} "
            f"(quota {summary['quota']})"
        )

    print("\n═══ Step 3: Chunking and deduplicating ═══")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    seen_content = set()
    chunk_report = {}
    chunks_by_index = {}
    # Evidence first so that, if a text ever appears in both indexes, the
    # clinical version wins the global deduplication.
    for index_name in ("evidence", "styles"):
        subset = frame[frame["index_name"] == index_name]
        chunks, report = _chunk_frame(subset, index_name, splitter, seen_content)
        chunks_by_index[index_name] = chunks
        chunk_report[index_name] = report
        print(
            f"   {index_name}: {report['documents']} documents -> "
            f"{report['chunks']} chunks, duplicates={report['duplicates_removed']}, "
            f"skipped={report['skipped_documents']}"
        )

    if not chunks_by_index["evidence"]:
        raise RuntimeError("The evidence index would be empty; refusing to build it.")

    print(f"\n═══ Step 4: Building ChromaDB (device: {config.DEVICE}) ═══")
    print(f"Loading embedding model: {config.EMBEDDING_MODEL} ...")
    embedding_model = SentenceTransformerEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        device=config.DEVICE,
        batch_size=64,
    )
    print(" Embedding model loaded!")

    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    collections = {}
    verification = {}
    for index_name, collection_name in (
        ("styles", config.CHROMA_COLLECTION_STYLES),
        ("evidence", config.CHROMA_COLLECTION_EVIDENCE),
    ):
        print(f"\n Building {collection_name}...")
        collection = _build_collection(
            client,
            collection_name,
            chunks_by_index[index_name],
            embedding_model,
        )
        collections[index_name] = collection
        verification[index_name] = _verify_collection(
            collection, len(chunks_by_index[index_name])
        )
        print(
            f"   {collection_name}: {verification[index_name]['count']} chunks, "
            f"{verification[index_name]['unique_contents']} unique contents"
        )

    print("\n Verification passed: count == unique contents for both collections")

    report = {
        "persist_directory": config.CHROMA_PERSIST_DIR,
        "embedding_model": config.EMBEDDING_MODEL,
        "chroma_space": config.CHROMA_SPACE,
        "collections": {
            "evidence": config.CHROMA_COLLECTION_EVIDENCE,
            "styles": config.CHROMA_COLLECTION_STYLES,
        },
        "legacy_collection_preserved": "empathy_rag",
        "source_weights": config.SOURCE_WEIGHTS,
        "source_quotas": config.SOURCE_QUOTAS,
        "quota_summary": quota_summary,
        "chunking": {
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            **chunk_report,
        },
        "verification": verification,
        "source_counts": {
            source: int(count)
            for source, count in frame["source"].value_counts().items()
        },
        "retrieval_defaults": {
            "k": config.RETRIEVER_K,
            "fetch_k": config.RETRIEVER_FETCH_K,
            "min_score": config.RETRIEVAL_MIN_SCORE,
            "mmr": config.RETRIEVAL_ENABLE_MMR,
            "mmr_lambda": config.RETRIEVAL_MMR_LAMBDA,
            "include_style": config.RETRIEVAL_INCLUDE_STYLE,
        },
    }
    _test_retrieval(client, embedding_model, report)

    info_path = os.path.join(config.PROCESSED_DIR, "vectorstore_info.json")
    report["run_id"] = run.run_id
    with open(info_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print("\n Vector stores ready!")
    print(f"   Evidence: {verification['evidence']['count']} chunks")
    print(f"   Styles:   {verification['styles']['count']} chunks")
    print(f"   Info:     {info_path}")
    run.finish(
        status="complete",
        outputs=[info_path],
        chunks={
            "evidence": verification["evidence"]["count"],
            "styles": verification["styles"]["count"],
        },
    )
    print("\nNext: python 03_rag_pipeline.py")


if __name__ == "__main__":
    main()
