
import os
import json
import time
import pandas as pd
from tqdm.auto import tqdm

import config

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

def check_crisis(text, crisis_keywords=None):
    if crisis_keywords is None:
        crisis_keywords = config.CRISIS_KEYWORDS
    text_lower = text.lower()
    return any(kw in text_lower for kw in crisis_keywords)

def count_empathy_markers(text, markers=None):
    if markers is None:
        markers = config.EMPATHY_MARKERS
    text_lower = text.lower()
    return sum(1 for m in markers if m in text_lower)

def load_vectorstore(persist_dir=None, collection_name=None,
                     embedding_model_name=None, device=None):
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings

    persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
    collection_name = collection_name or config.CHROMA_COLLECTION
    embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL
    device = device or config.DEVICE

    print(f"Loading embeddings on device: {device}")
    embedding_model = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True}
    )
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
        collection_name=collection_name
    )
    print(f" Vector store loaded! Chunks: {vectorstore._collection.count()}")
    return vectorstore, embedding_model

def load_llm(model_id=None, quantization_bits=None, max_new_tokens=None,
             temperature=None, top_p=None, repetition_penalty=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
    from langchain_huggingface import HuggingFacePipeline

    model_id = model_id or config.MODEL_ID
    quantization_bits = quantization_bits or config.QUANTIZATION_BITS
    max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
    temperature = temperature or config.TEMPERATURE
    top_p = top_p or config.TOP_P
    repetition_penalty = repetition_penalty or config.REPETITION_PENALTY

    device = config.DEVICE

    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=(quantization_bits == 4),
            load_in_8bit=(quantization_bits == 8),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        print(f"Loading {model_id} in {quantization_bits}-bit quantization on CUDA...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    else:
        print(f" No CUDA GPU detected. Loading {model_id} on CPU (will be slow)...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cpu",
            torch_dtype=torch.float32,
        )

    print(f" Model loaded! Memory: {model.get_memory_footprint()/1e9:.1f} GB")

    text_gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=True,
        return_full_text=False,
    )
    llm = HuggingFacePipeline(pipeline=text_gen_pipeline)
    print(" LLM pipeline ready!")
    return llm, tokenizer, model

def build_rag_chain(llm, retriever, prompt_template_str=None):
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough, RunnableLambda

    if prompt_template_str is None:
        prompt_template_str = config.SYSTEM_PROMPT_RAG

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template_str
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    class RAGChain:
        def __init__(self, retriever, prompt, llm):
            self._retriever = retriever
            self._chain = prompt | llm | StrOutputParser()

        def invoke(self, inputs):
            query = inputs.get("query") or inputs.get("question", "")
            docs = self._retriever.invoke(query)
            context = format_docs(docs)
            result = self._chain.invoke({"context": context, "question": query})
            return {"result": result, "source_documents": docs}

    rag_chain = RAGChain(retriever, prompt, llm)
    print(" RAG chain built!")
    return rag_chain

def build_baseline_chain(llm, prompt_template_str=None):
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    if prompt_template_str is None:
        prompt_template_str = config.SYSTEM_PROMPT_BASELINE

    prompt = PromptTemplate(
        input_variables=["question"],
        template=prompt_template_str
    )

    chain = prompt | llm | StrOutputParser()

    class BaselineChain:
        def __init__(self, chain):
            self._chain = chain

        def invoke(self, inputs):
            result = self._chain.invoke(inputs)
            return {"text": result}

    wrapper = BaselineChain(chain)
    print(" Baseline chain built!")
    return wrapper

def format_evaluation_summary(results_df):
    summary = pd.DataFrame({
        "Metric": ["BERTScore F1", "Empathy Markers", "Response Length"],
        "RAG (mean ± std)": [
            f"{results_df['bertscore_rag'].mean():.4f} ± {results_df['bertscore_rag'].std():.4f}",
            f"{results_df['empathy_rag'].mean():.2f} ± {results_df['empathy_rag'].std():.2f}",
            f"{results_df['rag_len'].mean():.0f} ± {results_df['rag_len'].std():.0f}",
        ],
        "Baseline (mean ± std)": [
            f"{results_df['bertscore_baseline'].mean():.4f} ± {results_df['bertscore_baseline'].std():.4f}",
            f"{results_df['empathy_baseline'].mean():.2f} ± {results_df['empathy_baseline'].std():.2f}",
            f"{results_df['base_len'].mean():.0f} ± {results_df['base_len'].std():.0f}",
        ],
    })
    return summary

def search_pubmed(query, max_results=20):
    from Bio import Entrez
    try:
        handle = Entrez.esearch(
            db="pmc",
            term=query + " AND open access[filter]",
            retmax=max_results,
            sort="relevance"
        )
        results = Entrez.read(handle)
        handle.close()
        return results["IdList"]
    except Exception as e:
        print(f"   Search error: {e}")
        return []

def fetch_pubmed_article(pmc_id):
    from Bio import Entrez
    from bs4 import BeautifulSoup
    try:
        handle = Entrez.efetch(db="pmc", id=pmc_id, rettype="xml", retmode="xml")
        xml = handle.read()
        handle.close()

        soup = BeautifulSoup(xml, "xml")
        title_tag = soup.find("article-title")
        title = title_tag.get_text(strip=True) if title_tag else "Unknown"

        abstract_tag = soup.find("abstract")
        abstract = abstract_tag.get_text(separator=" ", strip=True) if abstract_tag else ""

        body = soup.find("body")
        body_text = ""
        if body:
            body_text = " ".join(
                p.get_text(separator=" ", strip=True) for p in body.find_all("p")
            )

        full_text = f"{abstract}\n\n{body_text}"[:5000]

        return {
            "pmc_id": pmc_id,
            "title": title,
            "abstract": abstract[:1000],
            "full_text": full_text,
            "source_url": f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmc_id}/"
        }
    except Exception:
        return None

def scrape_pubmed_articles(queries=None, max_per_query=None,
                           max_total=None, email=None):
    from Bio import Entrez

    queries = queries or config.PUBMED_QUERIES
    max_per_query = max_per_query or config.MAX_ARTICLES_PER_QUERY
    max_total = max_total or config.MAX_TOTAL_ARTICLES
    email = email or config.ENTREZ_EMAIL

    Entrez.email = email

    print(f" Searching PubMed Central ({len(queries)} queries)...")
    all_ids = set()
    for q in queries:
        ids = search_pubmed(q, max_per_query)
        all_ids.update(ids)
        time.sleep(0.5)

    all_ids = list(all_ids)[:max_total]
    print(f" Unique PMC IDs: {len(all_ids)}")

    articles = []
    for i, pid in enumerate(tqdm(all_ids, desc="Fetching")):
        art = fetch_pubmed_article(pid)
        if art and len(art["full_text"]) > 100:
            articles.append(art)
        if (i + 1) % 3 == 0:
            time.sleep(1.0)

    print(f" Fetched {len(articles)} articles")
    return pd.DataFrame(articles) if articles else pd.DataFrame()
