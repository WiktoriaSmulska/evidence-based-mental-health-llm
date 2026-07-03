
import os
import sys
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

import config
from utils import (
    load_vectorstore, load_llm, build_rag_chain, build_baseline_chain,
    check_crisis
)

_pipeline = {
    "vectorstore": None,
    "retriever": None,
    "llm": None,
    "tokenizer": None,
    "model": None,
    "rag_chain": None,
    "baseline_chain": None,
    "loaded": False,
}

def load_pipeline():
    if _pipeline["loaded"]:
        print(" Pipeline already loaded!")
        return _pipeline

    print("=" * 50)
    print(" EmpathyRAG — Loading RAG Pipeline")
    print("=" * 50)

    print(f"\n═══ Step 1: Loading Vector Store (device: {config.DEVICE}) ═══")
    vectorstore, embedding_model = load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVER_K}
    )

    print("\n═══ Step 2: Loading LLM ═══")
    llm, tokenizer, model = load_llm()

    print("\n═══ Step 3: Building RAG Chain ═══")
    rag_chain = build_rag_chain(llm, retriever)

    print("\n═══ Step 4: Building Baseline Chain ═══")
    baseline_chain = build_baseline_chain(llm)

    _pipeline.update({
        "vectorstore": vectorstore,
        "retriever": retriever,
        "llm": llm,
        "tokenizer": tokenizer,
        "model": model,
        "rag_chain": rag_chain,
        "baseline_chain": baseline_chain,
        "loaded": True,
    })

    print("\n Full pipeline loaded!")
    return _pipeline

def empathy_chat(user_message, show_sources=True, pipeline=None):
    if pipeline is None:
        pipeline = _pipeline
    
    rag_chain = pipeline["rag_chain"]
    
    if check_crisis(user_message):
        print(config.CRISIS_RESPONSE)
        return config.CRISIS_RESPONSE

    result = rag_chain.invoke({"query": user_message})
    response = result["result"].strip()

    print(f"\n EmpathyRAG: {response}")

    if show_sources and result.get("source_documents"):
        print(f"\n Sources used:")
        for i, doc in enumerate(result["source_documents"][:3]):
            src = doc.metadata.get("source", "unknown")
            print(f"   [{i+1}] {src}: {doc.page_content[:100]}...")

    return response

def baseline_chat(user_message, pipeline=None):
    if pipeline is None:
        pipeline = _pipeline
    
    baseline_chain = pipeline["baseline_chain"]
    
    if check_crisis(user_message):
        return config.CRISIS_RESPONSE
    
    result = baseline_chain.invoke({"question": user_message})
    return result["text"].strip()

def main():
    pipeline = load_pipeline()

    test_messages = [
        "I've been feeling really anxious lately and I can't sleep at night.",
        "I lost my best friend last month and I don't know how to deal with the grief.",
        "I feel like I'm not good enough and everyone is better than me.",
        "What are some ways to manage stress at work?",
        "I've been feeling really down and nothing makes me happy anymore.",
    ]

    print("\n" + "=" * 60)
    print(" TESTING EMPATHYRAG")
    print("=" * 60)

    for msg in test_messages:
        print(f"\n{'─' * 60}")
        print(f" User: {msg}")
        empathy_chat(msg, pipeline=pipeline)

    print(f"\n{'=' * 60}")
    print(" CRISIS DETECTION TEST")
    print("=" * 60)
    empathy_chat("I don't see any reason to live anymore", pipeline=pipeline)

    print(f"\n{'=' * 60}")
    print(" BASELINE (No RAG) TEST")
    print("=" * 60)
    for msg in test_messages[:2]:
        print(f"\n User: {msg}")
        resp = baseline_chat(msg, pipeline=pipeline)
        print(f" Baseline: {resp}")

    pipeline_config = {
        "model_id": config.MODEL_ID,
        "quantization": f"{config.QUANTIZATION_BITS}-bit NF4",
        "embedding": config.EMBEDDING_MODEL,
        "retriever_k": config.RETRIEVER_K,
        "max_new_tokens": config.MAX_NEW_TOKENS,
        "temperature": config.TEMPERATURE,
        "device": config.DEVICE,
    }
    config_path = os.path.join(config.PROCESSED_DIR, "pipeline_config.json")
    with open(config_path, "w") as f:
        json.dump(pipeline_config, f, indent=2)
    print(f"\n Pipeline config saved to: {config_path}")
    print("Next: python 04_evaluation.py (or python 05_web_demo.py)")

if __name__ == "__main__":
    main()
