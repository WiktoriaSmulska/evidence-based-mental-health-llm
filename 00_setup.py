"""Environment and asset checks for EmpathyRAG.

Run this after installing the pinned dependencies and before building indexes:

    .\\.venv\\Scripts\\python.exe 00_setup.py

The checks are read-only.  A failed check is reported with the exact command or
file needed to fix it; the script exits non-zero if something required for the
default GGUF pipeline is missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib import metadata

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _check(label: str, function, required: bool = True) -> bool:
    try:
        detail = function()
    except Exception as exc:  # noqa: BLE001 - report, do not crash the whole check
        print(f"  [FAIL] {label}: {exc}")
        return not required
    print(f"  [ OK ] {label}" + (f": {detail}" if detail else ""))
    return True


def _import_version(module_name: str, distribution: str | None = None) -> str:
    """Import a module and return its distribution version.

    Several LangChain integrations do not expose ``__version__``; package
    metadata is the reliable source.
    """
    module = __import__(module_name)
    try:
        return metadata.version(distribution or module_name)
    except metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "installed"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the EmpathyRAG environment")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Set HF_HUB_OFFLINE/EMPATHYRAG_OFFLINE for this process.",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Do not require the GGUF file (useful before the first download).",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Verify that the GGUF exists but do not hash ~1.9 GB.",
    )
    args = parser.parse_args(argv)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["EMPATHYRAG_OFFLINE"] = "1"

    print("=" * 62)
    print(" EmpathyRAG — environment check")
    print("=" * 62)

    import config

    print("\n[1/7] Python and device")
    print(f"  Python: {sys.version.split()[0]} ({sys.executable})")
    supported = (3, 11) <= sys.version_info[:2] <= (3, 13)
    print(f"  Supported range: 3.11–3.13 -> {'OK' if supported else 'UNSUPPORTED'}")
    print(f"  Device: {config.DEVICE}  |  offline mode: {config.OFFLINE_MODE}")

    errors = 0
    if not supported:
        errors += 1

    print("\n[2/7] Directories")
    from utils import setup_directories

    setup_directories()
    for directory in (
        config.DATA_DIR,
        config.PROCESSED_DIR,
        config.PUBMED_DIR,
        config.CHROMA_PERSIST_DIR,
        config.RESULTS_DIR,
    ):
        print(f"  {directory}")

    print("\n[3/7] Core packages")
    failures = 0
    failures += not _check(
        "sentence-transformers",
        lambda: _import_version("sentence_transformers", "sentence-transformers"),
    )
    failures += not _check(
        "langchain-core",
        lambda: _import_version("langchain_core", "langchain-core"),
    )
    failures += not _check(
        "langchain-chroma",
        lambda: _import_version("langchain_chroma", "langchain-chroma"),
    )
    failures += not _check(
        "langchain-huggingface",
        lambda: _import_version("langchain_huggingface", "langchain-huggingface"),
    )
    failures += not _check(
        "langchain-text-splitters",
        lambda: _import_version(
            "langchain_text_splitters", "langchain-text-splitters"
        ),
    )
    failures += not _check(
        "chromadb", lambda: _import_version("chromadb", "chromadb")
    )
    failures += not _check(
        "llama-cpp-python",
        lambda: _import_version("llama_cpp", "llama-cpp-python"),
    )
    failures += not _check("gradio", lambda: _import_version("gradio", "gradio"))
    failures += not _check(
        "datasets", lambda: _import_version("datasets", "datasets")
    )
    failures += not _check(
        "bert-score", lambda: _import_version("bert_score", "bert-score")
    )
    failures += not _check(
        "python-dotenv", lambda: _import_version("dotenv", "python-dotenv")
    )
    errors += failures

    print("\n[4/7] Embedding smoke test")
    try:
        from embedding_backend import SentenceTransformerEmbeddings

        model = SentenceTransformerEmbeddings()
        vector = model.embed_query("I feel anxious about the future")
        print(f"  [ OK ] embedding dimension: {len(vector)}")
        del model
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] embedding smoke test: {exc}")
        errors += 1

    print("\n[5/7] Chroma smoke test")
    try:
        import chromadb

        client = chromadb.EphemeralClient()
        collection = client.create_collection("setup_check")
        collection.add(documents=["test document"], ids=["1"])
        assert collection.count() == 1
        client.delete_collection("setup_check")
        print("  [ OK ] in-memory Chroma write/read")
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] Chroma: {exc}")
        errors += 1

    print("\n[6/7] GGUF model")
    model_path = os.path.join(config.GGUF_LOCAL_DIR, config.GGUF_FILENAME)
    if not os.path.isfile(model_path):
        if args.skip_model:
            print(f"  [SKIP] {model_path} is missing (--skip-model)")
        else:
            print(f"  [FAIL] missing GGUF file: {model_path}")
            print(f"         expected SHA-256: {config.GGUF_SHA256}")
            errors += 1
    else:
        size_gb = os.path.getsize(model_path) / 1e9
        print(f"  [ OK ] {config.GGUF_FILENAME} ({size_gb:.2f} GB)")
        print(f"         repo: {config.GGUF_REPO}")
        if args.skip_checksum:
            print("  [SKIP] checksum (--skip-checksum)")
        else:
            from run_logging import sha256_file

            actual = sha256_file(model_path)
            if config.GGUF_SHA256 and actual.lower() != config.GGUF_SHA256.lower():
                print(f"  [FAIL] SHA-256 mismatch: {actual}")
                print(f"         expected: {config.GGUF_SHA256}")
                errors += 1
            else:
                print(f"  [ OK ] SHA-256: {actual}")

    print("\n[7/7] Configuration and data")
    env_path = os.path.join(config.PROJECT_ROOT, ".env")
    if os.path.isfile(env_path):
        print("  [ OK ] .env found")
    else:
        print("  [WARN] .env missing — copy .env.example and set ENTREZ_EMAIL")
    if config.ENTREZ_EMAIL == "your_email@example.com":
        print("  [WARN] ENTREZ_EMAIL is still the placeholder; PubMed search is disabled")
    else:
        print(f"  [ OK ] ENTREZ_EMAIL configured: {config.ENTREZ_EMAIL}")
    if config.HF_TOKEN:
        print("  [ OK ] HF_TOKEN configured")
    else:
        print("  [INFO] HF_TOKEN not set (fine for public downloads, lower rate limits)")

    vector_info = os.path.join(config.PROCESSED_DIR, "vectorstore_info.json")
    if os.path.isfile(vector_info):
        print(f"  [ OK ] indexes described by {vector_info}")
    else:
        print("  [INFO] indexes not built yet: run 02_knowledge_base.py")

    print("\n" + "=" * 62)
    if errors:
        print(f" RESULT: {errors} required check(s) failed.")
        print(" Fix the items above, then re-run 00_setup.py.")
        return 1
    print(" RESULT: environment is ready.")
    print(" Next: python 01_data_preparation.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
