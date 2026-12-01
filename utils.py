
import os
import re
import time
import pandas as pd
from tqdm.auto import tqdm

import config
from data_quality import build_pubmed_document, normalize_for_compare

def setup_directories():
    dirs = [
        config.DATA_DIR,
        config.PROCESSED_DIR,
        config.PUBMED_DIR,
        config.CHROMA_PERSIST_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(" Directories created!")

def check_crisis(text, crisis_keywords=None, history=None):
    """Backwards-compatible crisis check.

    The full detector lives in ``safety.py``. ``crisis_keywords`` is kept for
    callers that pass a custom list; the built-in detector always runs as well
    so a custom list cannot accidentally disable the safety layer.
    """
    from safety import detect_crisis

    return detect_crisis(
        text, history=history, extra_keywords=crisis_keywords
    ).is_crisis

def count_empathy_markers(text, markers=None):
    if markers is None:
        markers = config.EMPATHY_MARKERS
    text_lower = text.lower()
    return sum(1 for m in markers if m in text_lower)

def load_llm_gguf(gguf_repo=None, gguf_filename=None, gguf_local_dir=None,
                  n_ctx=None, n_threads=None, max_new_tokens=None,
                  temperature=None, top_p=None, repetition_penalty=None,
                  verify_checksum=True):
    """Load a GGUF-quantized model via llama-cpp-python (CPU-friendly).

    In offline mode (``EMPATHYRAG_OFFLINE=1``/``HF_HUB_OFFLINE=1``) a missing
    file is a hard error rather than a silent download.  The frozen model's
    SHA-256 is verified before loading so a corrupted or swapped file cannot
    quietly change every result.
    """
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    from run_logging import sha256_file

    gguf_repo = gguf_repo if gguf_repo is not None else config.GGUF_REPO
    gguf_filename = (
        gguf_filename if gguf_filename is not None else config.GGUF_FILENAME
    )
    gguf_local_dir = (
        gguf_local_dir if gguf_local_dir is not None else config.GGUF_LOCAL_DIR
    )
    n_ctx = n_ctx if n_ctx is not None else config.N_CTX
    n_threads = n_threads if n_threads is not None else config.N_THREADS
    max_new_tokens = (
        max_new_tokens if max_new_tokens is not None else config.MAX_NEW_TOKENS
    )
    # Temperature 0.0 is a valid deterministic setting, so do not use `or`.
    temperature = temperature if temperature is not None else config.TEMPERATURE
    top_p = top_p if top_p is not None else config.TOP_P
    repetition_penalty = (
        repetition_penalty
        if repetition_penalty is not None
        else config.REPETITION_PENALTY
    )

    os.makedirs(gguf_local_dir, exist_ok=True)

    # Download all GGUF shard files (the 7B model is split into 2 parts)
    gguf_filenames = getattr(config, "GGUF_FILENAMES", [gguf_filename])
    for fname in gguf_filenames:
        fpath = os.path.join(gguf_local_dir, fname)
        if not os.path.exists(fpath):
            if config.OFFLINE_MODE:
                raise FileNotFoundError(
                    f"Offline mode is enabled but {fpath} is missing. "
                    "Download the GGUF file first or unset EMPATHYRAG_OFFLINE."
                )
            print(f" Downloading {fname} from {gguf_repo}...")
            print("   (One-time download)")
            hf_hub_download(
                repo_id=gguf_repo,
                filename=fname,
                local_dir=gguf_local_dir,
                token=config.HF_TOKEN,
            )
            print(f" Downloaded: {fname}")
        else:
            print(f" Using cached: {fname}")

    # Point llama-cpp at the first shard — it auto-loads the rest
    model_path = os.path.join(gguf_local_dir, gguf_filename)

    if verify_checksum and config.GGUF_SHA256:
        print(" Verifying GGUF checksum...")
        actual = sha256_file(model_path)
        if actual.lower() != config.GGUF_SHA256.lower():
            raise ValueError(
                "GGUF checksum mismatch: expected "
                f"{config.GGUF_SHA256}, got {actual}. "
                "Delete the file and re-download, or update GGUF_SHA256."
            )
        print(" Checksum OK")

    print(f" Loading GGUF model (n_ctx={n_ctx}, n_threads={n_threads})...")
    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=0,  # CPU only
        # mmap fails on Windows with "PrefetchVirtualMemory unavailable"
        # (llama-cpp-python 0.3.8) — load the model fully into RAM instead.
        use_mmap=False,
        verbose=False,
    )
    print(" GGUF model loaded!")

    # Store generation defaults alongside the model object
    llm._gen_kwargs = {
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repeat_penalty": repetition_penalty,
    }

    return llm

_QWEN_STOP = ["<|im_end|>", "<|im_start|>"]


def _gguf_generate(llm_gguf, prompt, **overrides):
    """Run a single completion on a llama-cpp model with its stored defaults."""
    gen_kwargs = getattr(llm_gguf, "_gen_kwargs", {})
    kwargs = {
        "max_tokens": gen_kwargs.get("max_tokens", config.MAX_NEW_TOKENS),
        "temperature": gen_kwargs.get("temperature", config.TEMPERATURE),
        "top_p": gen_kwargs.get("top_p", config.TOP_P),
        "repeat_penalty": gen_kwargs.get("repeat_penalty", config.REPETITION_PENALTY),
        "stop": _QWEN_STOP,
        "echo": False,
    }
    kwargs.update({key: value for key, value in overrides.items() if value is not None})
    out = llm_gguf(prompt, **kwargs)
    return out["choices"][0]["text"].strip()


def system_prefix():
    """Static Qwen system prefix shared by the RAG and baseline arms."""
    return f"<|im_start|>system\n{config.SYSTEM_PROMPT}<|im_end|>\n"


def _render_context_block(context):
    """Fill the shared context block without interpreting braces in retrieved text."""
    return re.sub(
        r"\{context\}",
        lambda match: context or "",
        config.CONTEXT_BLOCK,
    )


def build_chat_prompt(llm, message, turns=None, context="", notes=""):
    """Build the single Qwen chat prompt used by both arms.

    The system prompt and the multi-turn scaffold are identical for RAG and
    baseline. The only arm-dependent input is `context`: retrieved knowledge
    for RAG, an empty string for baseline.

    Background knowledge goes into the *user* turn immediately before the
    question, not into a second system turn.  The citation instruction follows
    the question in the same user turn: Qwen 3B ignored evidence placed in a
    second system message and often ignored an instruction placed before the
    question, but followed the same instruction reliably when it came last.
    """
    turns = list(turns or [])
    user_parts = []
    has_context = bool(str(context or "").strip())
    if has_context:
        user_parts.append(_render_context_block(context))
    user_parts.append(f"USER MESSAGE: {message}")
    if str(notes or "").strip():
        user_parts.append(str(notes))
    if has_context:
        user_parts.append(config.CONTEXT_USAGE_NOTE)
    user_content = "\n\n".join(user_parts)
    tail = (
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    gen_kwargs = getattr(llm, "_gen_kwargs", {})
    max_tokens = gen_kwargs.get("max_tokens", config.MAX_NEW_TOKENS)
    try:
        n_ctx = llm.n_ctx()
    except Exception:
        n_ctx = config.N_CTX
    budget = n_ctx - max_tokens - 16

    def n_tokens(text):
        try:
            return len(llm.tokenize(text.encode("utf-8"), special=True))
        except TypeError:
            return len(llm.tokenize(text.encode("utf-8")))

    prefix = system_prefix()
    fixed = n_tokens(prefix) + n_tokens(tail)

    # Add history from newest to oldest until the context budget is used up.
    recent = turns[-12:]
    history_parts = []
    used = 0
    for role, content in reversed(recent):
        part = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        cost = n_tokens(part)
        if fixed + used + cost > budget:
            break
        history_parts.insert(0, part)
        used += cost
    # Don't start the history with a dangling assistant turn.
    while history_parts and history_parts[0].startswith("<|im_start|>assistant"):
        history_parts.pop(0)

    return prefix + "".join(history_parts) + tail


def build_chat_chain_gguf(llm_gguf, retriever=None):
    """One chat chain for both experimental arms.

    ``invoke``/``stream`` accept:
      - query: the current user message
      - history: [(role, content), ...] multi-turn scaffold (identical in both arms)
      - use_rag: True for RAG, False for baseline
      - retrieval_query: optional enriched query used only for retrieval
      - k / source_filter / include_style: retrieval controls
      - context_override: pre-computed context for placebo and oracle conditions
      - context_documents: documents that correspond to context_override
      - seed: optional generation seed for multi-seed evaluation
      - notes: optional per-turn notes (identical in both arms)
      - logit_bias / generation overrides for the streaming demo

    Baseline differs only by passing an empty context to the shared prompt.
    """

    class ChatChainGGUF:
        def prepare(self, inputs):
            query = inputs.get("query") or inputs.get("question", "")
            history = inputs.get("history") or []
            use_rag = bool(inputs.get("use_rag", True))
            docs = []
            context = ""
            trace = {}

            if use_rag:
                context_override = inputs.get("context_override", None)
                if context_override is not None:
                    context = str(context_override)
                    docs = list(inputs.get("context_documents") or [])
                    trace = {
                        "override": True,
                        "returned": len(docs),
                        "results": [
                            {
                                "id": str((doc.metadata or {}).get("chunk_uid", "")),
                                "source": (doc.metadata or {}).get("source", ""),
                                "title": (doc.metadata or {}).get("title", ""),
                            }
                            for doc in docs
                        ],
                    }
                elif retriever is not None:
                    retrieval_query = inputs.get("retrieval_query")
                    # An explicitly enriched query is already complete; do not
                    # prepend the same history a second time.
                    history_for_retrieval = [] if retrieval_query else history
                    request_query = retrieval_query or query
                    k = inputs.get("k")
                    source_filter = inputs.get("source_filter")
                    include_style = inputs.get("include_style")
                    if hasattr(retriever, "retrieve_with_trace"):
                        docs, trace = retriever.retrieve_with_trace(
                            request_query,
                            history=history_for_retrieval,
                            k=k,
                            source_filter=source_filter,
                            include_style=include_style,
                        )
                    else:  # legacy LangChain retriever
                        docs = retriever.invoke(request_query)
                        trace = getattr(retriever, "last_trace", {})
                    from retrieval import format_context_documents

                    context = format_context_documents(
                        docs, config.CONTEXT_INCLUDE_SOURCE_LABELS
                    )

            prompt = build_chat_prompt(
                llm_gguf,
                query,
                history,
                context,
                inputs.get("notes", ""),
            )
            return prompt, docs, trace, context

        @staticmethod
        def _generation_overrides(inputs):
            keys = ("max_tokens", "temperature", "top_p", "repeat_penalty", "seed")
            return {key: inputs.get(key) for key in keys if inputs.get(key) is not None}

        def invoke(self, inputs):
            prompt, docs, trace, context = self.prepare(inputs)
            text = _gguf_generate(llm_gguf, prompt, **self._generation_overrides(inputs))
            return {
                "result": text,
                "text": text,
                "source_documents": docs,
                "retrieval_trace": trace,
                "context": context,
            }

        def stream(self, inputs):
            prompt, docs, trace, context = self.prepare(inputs)
            gen_kwargs = getattr(llm_gguf, "_gen_kwargs", {})
            kwargs = dict(
                max_tokens=inputs.get(
                    "max_tokens", gen_kwargs.get("max_tokens", config.MAX_NEW_TOKENS)
                ),
                temperature=inputs.get(
                    "temperature", gen_kwargs.get("temperature", config.TEMPERATURE)
                ),
                top_p=inputs.get("top_p", gen_kwargs.get("top_p", config.TOP_P)),
                repeat_penalty=inputs.get(
                    "repeat_penalty",
                    gen_kwargs.get("repeat_penalty", config.REPETITION_PENALTY),
                ),
                stop=_QWEN_STOP,
                echo=False,
                stream=True,
            )
            if inputs.get("seed") is not None:
                kwargs["seed"] = int(inputs["seed"])
            if inputs.get("logit_bias") is not None:
                kwargs["logit_bias"] = inputs["logit_bias"]
            for chunk in llm_gguf(prompt, **kwargs):
                yield {
                    "text": chunk["choices"][0]["text"],
                    "source_documents": docs,
                    "retrieval_trace": trace,
                    "context": context,
                }

    print(" Unified chat chain (GGUF) built!")
    return ChatChainGGUF()


def _pubmed_date_filter(min_year=None):
    year = int(min_year if min_year is not None else config.PUBMED_MIN_YEAR)
    return f'("{year}"[PDAT] : "3000"[PDAT])'


def search_pubmed(query, max_results=20, min_year=None):
    """Search PubMed (not PMC) so publication types are reliable."""
    from Bio import Entrez

    term = f"({query}) AND {_pubmed_date_filter(min_year)}"
    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=term,
            retmax=max_results,
            sort="relevance",
        )
        results = Entrez.read(handle)
        handle.close()
        return results["IdList"]
    except Exception as e:
        print(f"   Search error: {e}")
        return []


def _text_of(tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(separator=" ", strip=True)).strip() if tag else ""


def _element_text(element) -> str:
    if element is None:
        return ""
    return re.sub(r"\s+", " ", " ".join(element.itertext())).strip()


def _abstract_and_conclusions(soup):
    """Extract the abstract and the conclusion-like section of an article."""
    abstract_tag = soup.find("abstract")
    abstract_parts = []
    conclusion_parts = []
    if abstract_tag:
        abstract_parts.append(_text_of(abstract_tag))
        for section in abstract_tag.find_all("sec"):
            title = _text_of(section.find("title")).lower()
            body = " ".join(_text_of(p) for p in section.find_all("p"))
            if any(word in title for word in ("conclusion", "interpretation", "implication")):
                conclusion_parts.append(body)

    body = soup.find("body")
    if body:
        for section in body.find_all("sec"):
            title = _text_of(section.find("title")).lower()
            if not any(word in title for word in ("conclusion", "interpretation", "implication")):
                continue
            body_text = " ".join(_text_of(p) for p in section.find_all("p"))
            if body_text:
                conclusion_parts.append(body_text)
            if len(" ".join(conclusion_parts)) >= 1200:
                break

    abstract = " ".join(part for part in abstract_parts if part).strip()
    conclusions = " ".join(part for part in conclusion_parts if part).strip()
    # If the abstract has no labelled conclusion, use its final sentences as a
    # conservative fallback only when no body conclusion was found.
    if not conclusions and abstract:
        sentences = re.split(r"(?<=[.!?])\s+", abstract)
        conclusions = " ".join(sentences[-2:]).strip()
    return abstract[:4000], conclusions[:2000]


def _pub_types(soup):
    """PMC subject headings (used only when PubMed publication types are absent)."""
    values = []
    for tag in soup.find_all("subject"):
        text = _text_of(tag)
        if text:
            values.append(text)
    return list(dict.fromkeys(value.lower() for value in values))


def _matches_target_publication_type(pub_types, title, abstract):
    """Require a guideline/review/meta-analysis, with a title/abstract fallback."""
    if pub_types:
        lowered = " | ".join(pub_types).lower()
        if any(target in lowered for target in config.PUBMED_PUB_TYPES):
            return True
    combined = f"{title} {abstract}".lower()
    return any(
        phrase in combined
        for phrase in (
            "systematic review",
            "meta-analysis",
            "meta analysis",
            "clinical guideline",
            "practice guideline",
            "clinical practice guideline",
            "consensus statement",
        )
    )


def _license_text(soup):
    for tag in soup.find_all("license"):
        text = _text_of(tag)
        if text:
            return text[:300]
    permissions = soup.find("permissions")
    if permissions:
        text = _text_of(permissions)
        if text:
            return text[:300]
    return ""


def _article_year(soup):
    for tag in soup.find_all("pub-date"):
        year = tag.find("year")
        if year and _text_of(year).isdigit():
            return int(_text_of(year))
    return None


def _pubmed_record(pmid):
    """Fetch metadata, abstract, and publication types from PubMed."""
    from Bio import Entrez
    import xml.etree.ElementTree as ET

    try:
        handle = Entrez.efetch(db="pubmed", id=str(pmid), rettype="xml", retmode="xml")
        xml = handle.read()
        handle.close()
        root = ET.fromstring(xml)
        article = root.find(".//PubmedArticle")
        if article is None:
            return None

        title = _element_text(article.find("./MedlineCitation/Article/ArticleTitle"))
        abstract_parts = []
        for node in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
            label = (node.get("Label") or "").strip()
            text = _element_text(node)
            if text:
                abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(abstract_parts).strip()

        pub_types = [
            _element_text(node)
            for node in article.findall(
                "./MedlineCitation/Article/PublicationTypeList/PublicationType"
            )
            if _element_text(node)
        ]
        # Only the article's own IDs; `.//ArticleIdList` also matches the
        # reference list and can return a cited paper's PMCID.
        ids = {}
        for node in article.findall("./PubmedData/ArticleIdList/ArticleId"):
            ids[(node.get("IdType") or "").strip()] = (node.text or "").strip()

        year = None
        for path in (
            "./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year",
            "./MedlineCitation/Article/ArticleDate/Year",
        ):
            value = article.findtext(path)
            if value and value.isdigit():
                year = int(value)
                break
        if year is None:
            medline = article.findtext(
                "./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate"
            ) or ""
            match = re.search(r"\d{4}", medline)
            year = int(match.group()) if match else None

        authors = []
        for node in article.findall("./MedlineCitation/Article/AuthorList/Author")[:3]:
            collective = _element_text(node.find("CollectiveName"))
            if collective:
                authors.append(collective)
                continue
            last = _element_text(node.find("LastName"))
            first = _element_text(node.find("ForeName")) or _element_text(node.find("Initials"))
            if last:
                authors.append(f"{last} {first}".strip())

        return {
            "pmid": str(pmid),
            "pmcid": ids.get("pmc", "").replace("PMC", ""),
            "doi": ids.get("doi", ""),
            "title": title,
            "abstract": abstract,
            "journal": _element_text(article.find(".//Journal/Title")),
            "year": year,
            "pub_types": pub_types,
            "authors": authors,
        }
    except Exception:
        return None


def _pmc_details(pmcid):
    """Fetch full-text-derived abstract, conclusions, and license from PMC."""
    from Bio import Entrez
    from bs4 import BeautifulSoup

    try:
        handle = Entrez.efetch(db="pmc", id=str(pmcid), rettype="xml", retmode="xml")
        xml = handle.read()
        handle.close()
        soup = BeautifulSoup(xml, "xml")
        abstract, conclusions = _abstract_and_conclusions(soup)
        return {
            "title": _text_of(soup.find("article-title")),
            "abstract": abstract,
            "conclusions": conclusions,
            "license": _license_text(soup),
            "subjects": _pub_types(soup),
        }
    except Exception:
        return None


def fetch_pubmed_article(identifier, id_type="pmid"):
    """Fetch one guideline/review and return abstract/conclusion-focused evidence.

    ``id_type='pmid'`` performs the reliable two-step lookup: PubMed metadata
    (which contains the real publication types) followed by PMC full text
    (which contains the license and conclusion section).  ``id_type='pmc'`` is
    used for manually curated PMC records that have no PMID.
    """
    identifier = str(identifier).replace("PMC", "").strip()
    if not identifier:
        return None

    pubmed = _pubmed_record(identifier) if id_type == "pmid" else None
    if id_type == "pmid" and pubmed is None:
        return None

    pmcid = pubmed.get("pmcid", "") if pubmed else identifier
    pmc = _pmc_details(pmcid) if pmcid else None

    title = (pmc or {}).get("title") or (pubmed or {}).get("title", "")
    abstract = (pubmed or {}).get("abstract", "")
    conclusions = ""
    if pmc:
        # Prefer the structured PMC abstract when it is longer, but keep the
        # PubMed abstract as a fallback for records without open full text.
        if len(pmc.get("abstract", "")) > len(abstract):
            abstract = pmc["abstract"]
        conclusions = pmc.get("conclusions", "")

    pub_types = list((pubmed or {}).get("pub_types") or [])
    if not pub_types and pmc:
        pub_types = list(pmc.get("subjects") or [])
    if not _matches_target_publication_type(pub_types, title, abstract):
        return None

    evidence_text = build_pubmed_document(title, abstract, conclusions)
    if len(evidence_text) < 120:
        return None

    if pmcid:
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/"
    else:
        url = f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/"

    return {
        "pmc_id": str(pmcid),
        "pmid": str((pubmed or {}).get("pmid", "")),
        "doi": str((pubmed or {}).get("doi", "")),
        "title": title[:500],
        "abstract": abstract,
        "conclusions": conclusions,
        "full_text": evidence_text,
        "source_url": url,
        "url": url,
        "license": (pmc or {}).get("license") or "not stated in PubMed record",
        "journal": str((pubmed or {}).get("journal", ""))[:300],
        "year": (pubmed or {}).get("year"),
        "pub_types": "; ".join(pub_types),
        "authors": "; ".join((pubmed or {}).get("authors", [])),
    }


def _curated_source_ids(path):
    """Read a curated CSV and return (id_type, identifier) pairs in row order."""
    if not path or not os.path.exists(path):
        return []
    frame = pd.read_csv(path, dtype=str).fillna("")
    rows = []
    for _, row in frame.iterrows():
        pmid = str(row.get("pmid", "")).strip()
        pmcid = str(row.get("pmc_id", "")).strip().replace("PMC", "")
        url = str(row.get("url", "")).strip()
        if pmid:
            rows.append(("pmid", pmid))
        elif pmcid:
            rows.append(("pmc", pmcid))
        elif url:
            pmc_match = re.search(r"PMC(\d{4,})", url, flags=re.I)
            pubmed_match = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{4,})", url)
            if pmc_match:
                rows.append(("pmc", pmc_match.group(1)))
            elif pubmed_match:
                rows.append(("pmid", pubmed_match.group(1)))
    return list(dict.fromkeys(rows))


def scrape_pubmed_articles(queries=None, max_per_query=None,
                           max_total=None, email=None, min_year=None,
                           curation_file=None):
    """Collect targeted guidelines/reviews/meta-analyses from PubMed/PMC.

    A manually curated CSV can be supplied at ``data/pubmed_articles/
    curated_sources.csv``.  It should contain a ``pmid`` or ``pmc_id`` column
    (a PMC/PubMed ``url`` is also accepted).  When present, the curated list
    takes precedence over search.
    """
    from Bio import Entrez

    queries = queries if queries is not None else config.PUBMED_QUERIES
    max_per_query = (
        max_per_query if max_per_query is not None else config.MAX_ARTICLES_PER_QUERY
    )
    max_total = max_total if max_total is not None else config.MAX_TOTAL_ARTICLES
    email = email if email is not None else config.ENTREZ_EMAIL
    curation_file = (
        curation_file if curation_file is not None else config.PUBMED_CURATION_FILE
    )
    min_year = min_year if min_year is not None else config.PUBMED_MIN_YEAR

    if not email or email == "your_email@example.com":
        raise ValueError(
            "Set ENTREZ_EMAIL in .env (or pass --email) to a real contact "
            "address before querying PubMed; NCBI requires it."
        )
    Entrez.email = email

    curated = _curated_source_ids(curation_file)
    if curated:
        print(f" Using curated PubMed list: {len(curated)} records from {curation_file}")
        candidates = curated
    else:
        print(f" Searching PubMed ({len(queries)} targeted queries, >= {min_year})...")
        ordered = {}
        for query in queries:
            for identifier in search_pubmed(query, max_per_query, min_year=min_year):
                ordered.setdefault(identifier, None)
            time.sleep(0.5)
        candidates = [("pmid", identifier) for identifier in ordered]
        print(f" Unique PubMed IDs: {len(candidates)}")

    articles = []
    seen_titles = set()
    filtered = 0
    # Allow some rejected records so the final count can still reach max_total.
    candidate_cap = max(max_total * 2, max_total + 20)
    for index, (id_type, identifier) in enumerate(tqdm(candidates[:candidate_cap], desc="Fetching")):
        article = fetch_pubmed_article(identifier, id_type=id_type)
        if article:
            key = normalize_for_compare(article["title"])
            if key not in seen_titles:
                seen_titles.add(key)
                articles.append(article)
        else:
            filtered += 1
        if len(articles) >= max_total:
            break
        if (index + 1) % 3 == 0:
            time.sleep(1.0)

    print(f" Fetched {len(articles)} targeted articles ({filtered} rejected by type/length filters)")
    return pd.DataFrame(articles) if articles else pd.DataFrame()
