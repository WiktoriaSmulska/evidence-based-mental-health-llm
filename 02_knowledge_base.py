
import os
import sys
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from tqdm.auto import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

import config

def main():
    print("=" * 50)
    print(" EmpathyRAG — Knowledge Base Builder")
    print("=" * 50)

    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)

    print("\n═══ Step 1: Loading preprocessed documents ═══")
    csv_path = os.path.join(config.PROCESSED_DIR, "all_documents.csv")
    combined_df = pd.read_csv(csv_path)
    print(f"Total documents: {len(combined_df)}")
    print(f"\nSource breakdown:\n{combined_df['source'].value_counts()}")
    print(f"\nDoc type breakdown:\n{combined_df['doc_type'].value_counts()}")

    print("\n═══ Step 2: Chunking documents ═══")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    for idx, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc="Chunking"):
        text = str(row["document"])
        if len(text) < 20:
            continue
        chunks = text_splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(Document(
                page_content=chunk,
                metadata={"source": row["source"], "doc_type": row["doc_type"],
                           "doc_id": idx, "chunk_id": i}
            ))

    print(f"\n Created {len(all_chunks)} chunks from {len(combined_df)} documents")
    print(f"Average chunk length: {sum(len(c.page_content) for c in all_chunks)/len(all_chunks):.0f} chars")

    print(f"\n═══ Step 3: Building ChromaDB (device: {config.DEVICE}) ═══")
    print(f"Loading embedding model: {config.EMBEDDING_MODEL} ...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.DEVICE},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
    )
    print(" Embedding model loaded!")

    test_emb = embedding_model.embed_query("I feel anxious about my future")
    print(f"Embedding dimension: {len(test_emb)}")

    print(f"\nBuilding ChromaDB with {len(all_chunks)} chunks...")
    print("This may take a few minutes...\n")

    BATCH_SIZE = 500
    vectorstore = None

    for i in tqdm(range(0, len(all_chunks), BATCH_SIZE), desc="Indexing"):
        batch = all_chunks[i:i+BATCH_SIZE]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embedding_model,
                persist_directory=config.CHROMA_PERSIST_DIR,
                collection_name=config.CHROMA_COLLECTION
            )
        else:
            vectorstore.add_documents(batch)

    print(f"\n ChromaDB built! Collection size: {vectorstore._collection.count()}")

    print("\n═══ Step 4: Testing retrieval ═══")
    test_queries = [
        "I feel really anxious and I don't know what to do",
        "What are the symptoms of depression?",
        "How can I cope with grief after losing someone?",
        "I'm having trouble sleeping because of stress",
        "How do I build self-esteem?",
    ]

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f" Query: {query}")
        docs = retriever.invoke(query)
        for j, doc in enumerate(docs):
            print(f"\n   Result {j+1} [{doc.metadata['source']}]:")
            print(f"     {doc.page_content[:200]}...")

    print("\n═══ Step 5: Saving metadata ═══")
    info = {
        "persist_directory": config.CHROMA_PERSIST_DIR,
        "collection_name": config.CHROMA_COLLECTION,
        "embedding_model": config.EMBEDDING_MODEL,
        "total_chunks": len(all_chunks),
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "sources": combined_df["source"].value_counts().to_dict()
    }
    info_path = os.path.join(config.PROCESSED_DIR, "vectorstore_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n Vector store ready!")
    print(f"   Persist dir: {config.CHROMA_PERSIST_DIR}")
    print(f"   Total chunks: {len(all_chunks)}")
    print("\nNext: python 03_rag_pipeline.py")

if __name__ == "__main__":
    main()
