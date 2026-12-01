
import os
import sys
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Torch must initialise before transformers/sentence-transformers here.
import torch  # noqa: F401

import config
from utils import load_llm_gguf, build_chat_chain_gguf
from retrieval import load_retriever
from safety import (
    apply_post_generation_filter,
    build_crisis_response,
    detect_crisis,
)

_pipeline = {
    "vectorstore": None,       # evidence store (backward-compatible alias)
    "evidence_vectorstore": None,
    "style_vectorstore": None,
    "retriever": None,         # retrieval.DualIndexRetriever
    "llm_gguf": None,          # llama_cpp.Llama (GGUF) model instance
    "chat_chain": None,        # one chain used by both RAG and baseline
    "rag_chain": None,   # backward-compatible alias for chat_chain
    "loaded": False,
}

def load_pipeline():
    if _pipeline["loaded"]:
        print(" Pipeline already loaded!")
        return _pipeline

    print("=" * 50)
    print(" EmpathyRAG — Loading RAG Pipeline (GGUF)")
    print("=" * 50)

    print(f"\n═══ Step 1: Loading Dual-Index Retriever (device: {config.DEVICE}) ═══")
    retriever = load_retriever(include_style=config.RETRIEVAL_INCLUDE_STYLE)
    evidence_store = retriever.evidence_store
    style_store = retriever.style_store

    print("\n═══ Step 2: Loading LLM (GGUF) ═══")
    llm_gguf = load_llm_gguf()

    # One chain serves both arms. `use_rag` selects retrieval; everything else
    # (system prompt, rules, context block, generation settings) is identical.
    print("\n═══ Step 3: Building Unified Chat Chain (RAG + Baseline) ═══")
    chat_chain = build_chat_chain_gguf(llm_gguf, retriever)

    _pipeline.update({
        "vectorstore": evidence_store,
        "evidence_vectorstore": evidence_store,
        "style_vectorstore": style_store,
        "retriever": retriever,
        "llm_gguf": llm_gguf,
        "chat_chain": chat_chain,
        "rag_chain": chat_chain,  # alias: the same object, not a second chain
        "loaded": True,
    })

    print("\n Full pipeline loaded!")
    return _pipeline

def generate_guarded(
    pipeline,
    user_message,
    history=None,
    use_rag=True,
    postprocess=None,
    stream=False,
    **chain_inputs,
):
    """Generate one response with the shared chain and the same safety layer.

    Both experimental arms go through this function: pre-generation crisis
    detection, one chain call, then the post-generation safety filter. The
    prompt and chain themselves are unchanged; only the text shown to the user
    can be replaced. ``postprocess`` is an optional demo-specific cleaner.

    With ``stream=True`` the chain's streaming path is used internally (so demo
    options such as ``logit_bias`` keep working) but the text is accumulated and
    filtered before it is returned. Nothing unsafe is streamed to the user.
    """
    assessment = detect_crisis(user_message, history=history)
    if assessment.is_crisis:
        return {
            "response": build_crisis_response(assessment),
            "source_documents": [],
            "crisis": assessment,
            "safety": None,
        }

    inputs = {
        "query": user_message,
        "history": history or [],
        "use_rag": use_rag,
    }
    inputs.update(chain_inputs)

    chat_chain = pipeline["chat_chain"]
    docs = []
    retrieval_trace = {}
    context = ""
    if stream and hasattr(chat_chain, "stream"):
        parts = []
        for chunk in chat_chain.stream(inputs):
            docs = chunk.get("source_documents") or docs
            retrieval_trace = chunk.get("retrieval_trace") or retrieval_trace
            context = chunk.get("context", context)
            parts.append(chunk.get("text", ""))
        raw = "".join(parts).strip()
    else:
        result = chat_chain.invoke(inputs)
        raw = (result.get("result") or result.get("text") or "").strip()
        docs = result.get("source_documents", [])
        retrieval_trace = result.get("retrieval_trace", {})
        context = result.get("context", "")

    if postprocess is not None:
        raw = postprocess(raw)

    filtered = apply_post_generation_filter(
        raw,
        user_message,
        history=history,
        assessment=assessment,
    )
    return {
        "response": filtered.text,
        "source_documents": docs if use_rag else [],
        "context": context if use_rag else "",
        "retrieval_trace": retrieval_trace if use_rag else {},
        "crisis": assessment,
        "safety": filtered,
    }


def empathy_chat(user_message, show_sources=True, pipeline=None, history=None):
    if pipeline is None:
        pipeline = _pipeline

    result = generate_guarded(
        pipeline, user_message, history=history, use_rag=True
    )
    response = result["response"]

    print(f"\n EmpathyRAG: {response}")

    if show_sources and result.get("source_documents"):
        print("\n Sources used:")
        for i, doc in enumerate(result["source_documents"][:3]):
            src = doc.metadata.get("source", "unknown")
            print(f"   [{i+1}] {src}: {doc.page_content[:100]}...")

    return response

def baseline_chat(user_message, pipeline=None, history=None):
    if pipeline is None:
        pipeline = _pipeline

    result = generate_guarded(
        pipeline, user_message, history=history, use_rag=False
    )
    return result["response"]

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
    print(" BASELINE (same prompt, empty context) TEST")
    print("=" * 60)
    for msg in test_messages[:2]:
        print(f"\n User: {msg}")
        resp = baseline_chat(msg, pipeline=pipeline)
        print(f" Baseline: {resp}")

    pipeline_config = {
        "model_id": config.MODEL_ID,
        "backend": "llama-cpp (GGUF)",
        "gguf_file": f"{config.GGUF_REPO}/{config.GGUF_FILENAME}",
        "quantization": "Q4_K_M",
        "embedding": config.EMBEDDING_MODEL,
        "collections": {
            "evidence": config.CHROMA_COLLECTION_EVIDENCE,
            "styles": config.CHROMA_COLLECTION_STYLES,
        },
        "retrieval": {
            "k": config.RETRIEVER_K,
            "fetch_k": config.RETRIEVER_FETCH_K,
            "min_score": config.RETRIEVAL_MIN_SCORE,
            "mmr": config.RETRIEVAL_ENABLE_MMR,
            "mmr_lambda": config.RETRIEVAL_MMR_LAMBDA,
            "reranker": config.RETRIEVAL_ENABLE_RERANKER,
            "include_style": config.RETRIEVAL_INCLUDE_STYLE,
            "source_weights": config.SOURCE_WEIGHTS,
        },
        "max_new_tokens": config.MAX_NEW_TOKENS,
        "temperature": config.TEMPERATURE,
        "device": config.DEVICE,
        "unified_rag_baseline": True,
        "baseline_context": "",
    }
    config_path = os.path.join(config.PROCESSED_DIR, "pipeline_config.json")
    with open(config_path, "w") as f:
        json.dump(pipeline_config, f, indent=2)
    print(f"\n Pipeline config saved to: {config_path}")
    print("Next: python 04_evaluation.py (or python 05_web_demo.py)")

if __name__ == "__main__":
    main()
