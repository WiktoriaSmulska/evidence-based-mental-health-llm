"""Reproducibility helpers for EmpathyRAG.

Every script that produces a result should call :class:`RunContext`.  It
creates a run directory, configures file logging, and writes ``run.json`` with
everything needed to explain how the numbers were produced:

* run ID, UTC timestamps, command line, seeds;
* Python/platform and exact package versions;
* SHA-256 hashes of the prompt blocks and of every corpus file used;
* a JSON-safe snapshot of ``config.py``.

The manifest deliberately contains no user data and no model weights, only
metadata.  It is written next to the results, so a result directory is
self-describing even after the terminal output is gone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

import config


PACKAGE_NAMES = (
    "torch",
    "transformers",
    "sentence-transformers",
    "llama_cpp_python",
    "chromadb",
    "langchain-core",
    "langchain-chroma",
    "langchain-huggingface",
    "langchain-text-splitters",
    "huggingface-hub",
    "datasets",
    "biopython",
    "beautifulsoup4",
    "requests",
    "lxml",
    "bert-score",
    "scipy",
    "statsmodels",
    "matplotlib",
    "seaborn",
    "pandas",
    "numpy",
    "gradio",
    "tqdm",
    "python-dotenv",
)

# Corpus and test-set files whose exact bytes define an experiment.
CORPUS_FILES = (
    "data/processed/all_documents.csv",
    "data/processed/empathetic_dialogues_test.csv",
    "data/processed/test_set/clinical_accuracy_test.csv",
    "data/processed/test_set/empathy_test.csv",
    "data/processed/data_quality_report.json",
    "data/pubmed_articles/curated_sources.csv",
)

LOGGER_NAME = "empathyrag"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_run_id(prefix: str = "run") -> str:
    """Human-readable, collision-resistant ID: ``prefix-YYYYmmddTHHMMSSZ-abcdef``."""
    stamp = utc_stamp()
    salt = f"{os.getpid()}-{datetime.now(timezone.utc).timestamp()}"
    suffix = hashlib.sha256(salt.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}-{stamp}-{suffix}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def package_versions(names: tuple[str, ...] = PACKAGE_NAMES) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def prompt_hashes() -> dict[str, str]:
    blocks = {
        "system_prompt": config.SYSTEM_PROMPT,
        "context_block": config.CONTEXT_BLOCK,
        "context_usage_note": config.CONTEXT_USAGE_NOTE,
    }
    hashes = {name: sha256_text(text) for name, text in blocks.items()}
    hashes["combined"] = sha256_text("\n".join(blocks.values()))
    return hashes


def corpus_hashes(
    files: tuple[str, ...] = CORPUS_FILES,
    project_root: str | None = None,
) -> dict[str, dict[str, str | int]]:
    root = project_root or config.PROJECT_ROOT
    result = {}
    for relative in files:
        path = os.path.join(root, relative)
        if not os.path.isfile(path):
            result[relative] = {"status": "missing"}
            continue
        result[relative] = {
            "status": "present",
            "sha256": sha256_file(path),
            "bytes": os.path.getsize(path),
        }
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def config_snapshot() -> dict:
    """Subset of ``config.py`` that changes experiment behaviour."""
    keys = (
        "MODEL_ID",
        "GGUF_REPO",
        "GGUF_FILENAME",
        "GGUF_SHA256",
        "EMBEDDING_MODEL",
        "CHROMA_COLLECTION_EVIDENCE",
        "CHROMA_COLLECTION_STYLES",
        "CHROMA_SPACE",
        "SOURCE_WEIGHTS",
        "SOURCE_QUOTAS",
        "RETRIEVER_K",
        "RETRIEVER_FETCH_K",
        "RETRIEVAL_MIN_SCORE",
        "RETRIEVAL_MMR_LAMBDA",
        "RETRIEVAL_ENABLE_MMR",
        "RETRIEVAL_ENABLE_RERANKER",
        "RETRIEVAL_RERANKER_MODEL",
        "RETRIEVAL_HISTORY_TURNS",
        "RETRIEVAL_INCLUDE_STYLE",
        "RETRIEVAL_MAX_CHUNKS_PER_DOC",
        "RETRIEVAL_RELEVANCE_THRESHOLD",
        "AUTO_EVAL_SEEDS",
        "AUTO_EVAL_SCENARIOS_PER_EMOTION",
        "AUTO_EVAL_MAX_SCENARIOS",
        "AUTO_EVAL_RAG_K",
        "RAG_EVAL_CONDITIONS",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "MAX_NEW_TOKENS",
        "TEMPERATURE",
        "TOP_P",
        "REPETITION_PENALTY",
        "N_CTX",
        "N_THREADS",
        "DEVICE",
        "OFFLINE_MODE",
        "PUBMED_MIN_YEAR",
        "MAX_TOTAL_ARTICLES",
    )
    snapshot = {}
    for key in keys:
        if hasattr(config, key):
            snapshot[key] = _json_safe(getattr(config, key))
    return snapshot


def environment_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "device": config.DEVICE,
        "offline_mode": bool(config.OFFLINE_MODE),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "packages": package_versions(),
    }


def _git(args: list[str]) -> str:
    """Return ``git <args>`` output, or an empty string outside a repository."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip()


def configure_logging(
    log_path: str | None = None,
    level: int = logging.INFO,
    logger: logging.Logger | None = None,
) -> logging.Logger:
    """Configure a console logger and, optionally, a run-specific log file."""
    logger = logger or logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    )

    if not any(isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
               for handler in logger.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    if log_path:
        absolute = os.path.abspath(log_path)
        existing = {
            os.path.abspath(handler.baseFilename)
            for handler in logger.handlers
            if isinstance(handler, logging.FileHandler)
        }
        if absolute not in existing:
            os.makedirs(os.path.dirname(absolute), exist_ok=True)
            file_handler = logging.FileHandler(absolute, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def write_manifest(run_dir: str, manifest: dict, filename: str = "run.json") -> str:
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, filename)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(manifest), handle, ensure_ascii=False, indent=2)
    return path


def read_manifest(path: str) -> dict:
    if os.path.isdir(path):
        path = os.path.join(path, "run.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class RunContext:
    """Create a self-describing result directory and log to it."""

    def __init__(
        self,
        kind: str,
        output_dir: str,
        seeds: list[int] | None = None,
        argv: list[str] | None = None,
        prefix: str | None = None,
        manifest_name: str = "run.json",
        extra: dict | None = None,
    ):
        self.kind = kind
        self.output_dir = output_dir
        self.seeds = list(seeds or [])
        self.argv = list(argv if argv is not None else sys.argv[1:])
        self.run_id = make_run_id(prefix or kind)
        self.manifest_name = manifest_name
        self.extra = dict(extra or {})
        self.started_at = utc_now()
        self.logger = logging.getLogger(LOGGER_NAME)
        self.manifest: dict = {}

    def start(self) -> dict:
        os.makedirs(self.output_dir, exist_ok=True)
        self.logger = configure_logging(
            os.path.join(self.output_dir, "run.log")
        )
        self.manifest = {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": "running",
            "started_at": self.started_at,
            "finished_at": None,
            "output_dir": os.path.abspath(self.output_dir),
            "argv": self.argv,
            "seeds": self.seeds,
            "environment": environment_info(),
            "config": config_snapshot(),
            "prompt_hashes": prompt_hashes(),
            "corpus_hashes": corpus_hashes(),
            **self.extra,
        }
        write_manifest(self.output_dir, self.manifest, self.manifest_name)
        self.logger.info("run %s started (%s)", self.run_id, self.kind)
        self.logger.info("output: %s", os.path.abspath(self.output_dir))
        return self.manifest

    def update(self, **fields) -> dict:
        self.manifest.update(_json_safe(fields))
        write_manifest(self.output_dir, self.manifest, self.manifest_name)
        return self.manifest

    def finish(
        self,
        status: str = "complete",
        outputs: list[str] | None = None,
        **extra,
    ) -> dict:
        manifest = self.update(
            status=status,
            finished_at=utc_now(),
            outputs=outputs or [],
            **extra,
        )
        self.logger.info("run %s finished (%s)", self.run_id, status)
        self.close()
        return manifest

    def close(self) -> None:
        """Flush and close this run's file handlers (important on Windows)."""
        output_dir = os.path.abspath(self.output_dir)
        for handler in list(self.logger.handlers):
            if not isinstance(handler, logging.FileHandler):
                continue
            if not os.path.abspath(handler.baseFilename).startswith(output_dir):
                continue
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)
