
import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

def main():
    print("=" * 50)
    print(" EmpathyRAG — Local Environment Setup")
    print("=" * 50)

    print("\n═══ Step 1: Checking GPU ═══")
    import torch

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f" GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print(" NO CUDA GPU detected — will run on CPU (slower)")
        print("  Model inference will be significantly slower without GPU.")

    print("\n═══ Step 2: Creating directories ═══")
    import config
    from utils import setup_directories
    setup_directories()

    print("\n═══ Step 3: Running smoke tests ═══")

    print("\n  Testing embedding model...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    emb = model.encode("I feel anxious about the future")
    print(f"   Embedding model: dim={len(emb)}")
    del model

    print("  Testing ChromaDB...")
    import chromadb
    client = chromadb.Client()
    col = client.create_collection("test")
    col.add(documents=["test doc"], ids=["1"])
    assert col.count() == 1
    client.delete_collection("test")
    print("   ChromaDB: working")

    print("  Testing LangChain...")
    from langchain_core.prompts import PromptTemplate
    pt = PromptTemplate(input_variables=["x"], template="Hello {x}")
    assert pt.format(x="world") == "Hello world"
    print("   LangChain: working")

    print("  Testing HuggingFace Datasets...")
    from datasets import load_dataset
    ds = load_dataset("tolu07/Mental_Health_FAQ", split="train[:1]")
    assert len(ds) == 1
    print("   HuggingFace Datasets: working")

    if torch.cuda.is_available():
        print("  Testing bitsandbytes...")
        try:
            import bitsandbytes as bnb
            print(f"   bitsandbytes: v{bnb.__version__}")
        except ImportError:
            print("   bitsandbytes not installed — quantized model won't work")
            print("     Install with: pip install bitsandbytes")

    print("\n" + "=" * 50)
    print(" ALL TESTS PASSED! Ready to run pipeline.")
    print("=" * 50)
    print("\nNext: python 01_data_preparation.py")

if __name__ == "__main__":
    main()
