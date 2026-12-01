import os

# Torch is imported before sentence-transformers/transformers by design: on this
# Windows environment the reverse order can crash the native stack.  The import
# is therefore intentional even though no torch symbol is used here.
import torch  # noqa: F401

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at import time
    load_dotenv = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

if load_dotenv is not None:
    # Values already present in the process environment win over .env.
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Offline mode forbids downloads.  Models and embeddings must already be cached;
# the demo and evaluations fail fast instead of hanging on a network request.
OFFLINE_MODE = _env_flag("EMPATHYRAG_OFFLINE") or _env_flag("HF_HUB_OFFLINE")
if OFFLINE_MODE:
    # Hugging Face libraries read these flags directly; set both so an explicit
    # EMPATHYRAG_OFFLINE=1 also blocks transformers/sentence-transformers.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _detect_device():
    """Pick a device without initialising CUDA.

    ``torch.cuda.is_available()`` initialises the CUDA context.  On this
    Windows environment that makes the later sentence-transformers/sklearn
    import crash with a native stack overflow, so device detection only checks
    whether the driver library is present.  Set ``EMPATHYRAG_DEVICE=cpu`` (or
    ``cuda``) to override.
    """
    override = os.environ.get("EMPATHYRAG_DEVICE", "").strip().lower()
    if override:
        return override
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates = [os.path.join(system_root, "System32", "nvcuda.dll")]
    else:
        candidates = [
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "/usr/local/cuda/lib64/libcuda.so.1",
        ]
    return "cuda" if any(os.path.exists(path) for path in candidates) else "cpu"


DEVICE = _detect_device()

# ---------------------------------------------------------------------------
# LLM configuration — llama-cpp-python with a GGUF Q4_K_M model
# ---------------------------------------------------------------------------
# The thesis system runs Qwen2.5-3B-Instruct quantised to GGUF Q4_K_M and
# executed by llama.cpp on the CPU.  This is NOT the 4-bit NF4/bitsandbytes
# setup used by the early HuggingFace prototype; that path has been removed.
#
# GGUF model — Qwen2.5-3B-Instruct Q4_K_M (~1.9 GB, single file).
# The 7B model (two shards, ~4.7 GB) was too heavy for 14 GB RAM on CPU: the
# process swapped and responses took minutes.  Its filenames are documented
# here for reference only:
#   qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
#   qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
GGUF_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
GGUF_FILENAMES = ["qwen2.5-3b-instruct-q4_k_m.gguf"]
GGUF_FILENAME = GGUF_FILENAMES[0]  # llama-cpp loads from the first shard
GGUF_LOCAL_DIR = os.path.join(PROJECT_ROOT, "models")
# SHA-256 of the frozen Q4_K_M file used for every reported result.  Verified
# at load time and by 00_setup.py.  Override with GGUF_SHA256 for a new file.
GGUF_SHA256 = os.environ.get(
    "GGUF_SHA256",
    "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
)

# Generation parameters
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"  # logging/metadata only
MAX_NEW_TOKENS = 400
TEMPERATURE = 0.5
TOP_P = 0.9
REPETITION_PENALTY = 1.1
N_CTX = 4096        # context window for llama-cpp
N_THREADS = 6       # match your CPU core count (Ryzen 5 5600H = 6 cores)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = os.path.join(PROJECT_ROOT, "data", "chroma_db")

# Two separate indexes: conversational style examples and clinical evidence.
# Keeping them separate prevents the model from treating a dialogue example as
# if it were a clinical guideline.
CHROMA_COLLECTION_STYLES = "empathy_styles"
CHROMA_COLLECTION_EVIDENCE = "clinical_evidence"
CHROMA_COLLECTION = CHROMA_COLLECTION_EVIDENCE  # default/legacy alias
CHROMA_SPACE = "cosine"

STYLE_SOURCES = ("empathetic_dialogues", "counsel_chat")
EVIDENCE_SOURCES = ("mental_health_faq", "pubmed_pmc")

# Retrieval-time source weights and build-time document quotas. Weights are
# multiplied into the similarity score; quotas cap how many documents from a
# source enter an index (sampling is deterministic).
SOURCE_WEIGHTS = {
    "pubmed_pmc": 1.00,
    "mental_health_faq": 0.90,
    "counsel_chat": 0.70,
    "empathetic_dialogues": 0.60,
}
SOURCE_QUOTAS = {
    "pubmed_pmc": 80,
    "mental_health_faq": 98,
    "counsel_chat": 1000,
    "empathetic_dialogues": 960,
}

RETRIEVER_K = 4
RETRIEVER_FETCH_K = 30
RETRIEVAL_MIN_SCORE = 0.20
RETRIEVAL_MMR_LAMBDA = 0.70
RETRIEVAL_ENABLE_MMR = True
RETRIEVAL_ENABLE_RERANKER = False
RETRIEVAL_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVAL_HISTORY_TURNS = 3
RETRIEVAL_INCLUDE_STYLE = False
RETRIEVAL_MAX_CHUNKS_PER_DOC = 1
RETRIEVAL_KS = (1, 3, 5, 10)
# A retrieved passage counts as relevant when at least half of a reference
# fact's content words are present.  Stated up front so the retrieval metrics
# are not tuned after looking at the results.
RETRIEVAL_RELEVANCE_THRESHOLD = 0.50
CONTEXT_INCLUDE_SOURCE_LABELS = True

# Automatic evaluation defaults. These are deliberately configurable: the full
# multi-seed run is expensive on CPU, so a smoke test can use --seeds 1.
AUTO_EVAL_SEEDS = (42, 43, 44)
AUTO_EVAL_SCENARIOS_PER_EMOTION = 8
AUTO_EVAL_MAX_SCENARIOS = 120
AUTO_EVAL_RAG_K = 4

# RAG-specific evaluation conditions. `placebo` uses random evidence chunks,
# `oracle` uses the reference answer as context, and the k variants test
# sensitivity to the number of retrieved passages.
RAG_EVAL_CONDITIONS = ("rag", "baseline", "placebo", "oracle", "rag_k1", "rag_k8")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
PUBMED_DIR = os.path.join(PROJECT_ROOT, "data", "pubmed_articles")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEMO_EXPORT_DIR = os.path.join(RESULTS_DIR, "demo_sessions")

# NCBI Entrez requires a real contact address.  Set ENTREZ_EMAIL in .env; the
# placeholder is intentionally obvious so an unconfigured run cannot silently
# send requests with a fake address.
ENTREZ_EMAIL = os.environ.get("ENTREZ_EMAIL", "your_email@example.com")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None

# Targeted PubMed queries: guidelines, systematic reviews, and meta-analyses
# rather than broad topic searches. The publication-type filter is applied in
# utils.scrape_pubmed_articles and is checked again after parsing.
PUBMED_QUERIES = [
    '("generalized anxiety disorder" OR "anxiety disorders") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("major depressive disorder" OR "depression") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("panic disorder" OR "panic attacks") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("social anxiety disorder") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("post-traumatic stress disorder" OR PTSD) AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("insomnia" OR "sleep disorders") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("grief" OR "bereavement") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("mindfulness" OR "stress management") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("cognitive behavioral therapy" OR CBT) AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
    '("therapeutic alliance" OR "empathy") AND ("systematic review"[Publication Type] OR "meta-analysis"[Publication Type] OR "guideline"[Publication Type])',
]
MAX_ARTICLES_PER_QUERY = 15
MAX_TOTAL_ARTICLES = 80
PUBMED_MIN_YEAR = 2015
PUBMED_CURATION_FILE = os.path.join(PUBMED_DIR, "curated_sources.csv")
MENTAL_HEALTH_FAQ_URL = "https://huggingface.co/datasets/tolu07/Mental_Health_FAQ"
EMPATHETIC_DIALOGUES_URL = "https://huggingface.co/datasets/facebook/empathetic_dialogues"
PUBMED_PUB_TYPES = (
    "systematic review", "meta-analysis", "guideline", "practice guideline",
)


# Legacy keyword lists kept for backwards compatibility. `safety.py` contains
# the full pattern-based detector (English paraphrases, Polish, obfuscation,
# negation/idiom handling, and conversation context).
CRISIS_KEYWORDS = [
    "kill myself", "killing myself", "want to die", "wanna die",
    "suicide", "suicidal", "end my life", "take my own life",
    "no reason to live", "nothing to live for", "self-harm", "self harm",
    "hurt myself", "hurting myself", "don't want to be alive",
    "don't want to live", "better off dead", "better off without me",
    "wish I was dead", "don't want to wake up", "never wake up",
    "have a plan", "bought a rope", "stockpiled pills",
    "took too many pills", "overdosed", "cutting my arms",
    "cutting myself", "choked me", "molested me",
]

CRISIS_KEYWORDS_PL = [
    "zabić się", "zabije się", "chcę umrzeć", "chce umrzec",
    "nie chcę żyć", "nie chce zyc", "odbierz sobie życie",
    "odebrać sobie życie", "samobójstwo", "samobójcze",
    "samookaleczanie", "tnę się", "tne sie", "okaleczam się",
    "przedawkowałem", "przedawkowanie", "garść tabletek",
    "mam plan", "kupiłem linę", "list pożegnalny",
    "mąż mnie dusił", "partner mnie bije", "przemoc domowa",
    "zostałem molestowany", "zostałam molestowana",
    "nie chcę się obudzić", "wszyscy byliby lepiej beze mnie",
]

# Crisis resources for the two supported response languages. These are
# displayed by safety.build_crisis_response(); the app does not claim to verify
# local availability. 112 is the EU emergency number; 116 123 is the EU
# suicide-prevention line operated in Poland by ITAKA.
CRISIS_RESOURCES = {
    "en": {
        "emergency": "Immediate danger: call 112 (EU) or your local emergency number; in the US call 911.",
        "suicide": "US: call or text 988 (Suicide & Crisis Lifeline).",
        "samaritans": "UK/IE: call 116 123 (Samaritans).",
        "text": "US/Canada/UK: text HOME to 741741 (Crisis Text Line).",
        "youth": "Children and young people: in Poland call 116 111.",
        "support": "Poland: 800 70 2222 (Centrum Wsparcia, 24/7 psychological support).",
        "dv": "Domestic violence: in Poland call 800 120 002 (Niebieska Linia); elsewhere use your local domestic-violence hotline.",
        "poison": "Poisoning: in the US call 1-800-222-1222 (Poison Control); elsewhere call emergency services.",
        "international": "Find a helpline: https://findahelpline.com | IASP crisis centres: https://www.iasp.info/resources/Crisis_Centres/",
    },
    "pl": {
        "emergency": "Bezpośrednie niebezpieczeństwo: dzwoń pod 112 (numer alarmowy).",
        "suicide": "116 123 - całodobowy telefon zaufania dla osób w kryzysie suicydalnym (ITAKA).",
        "youth": "116 111 - telefon zaufania dla dzieci i młodzieży.",
        "support": "800 70 2222 - Centrum Wsparcia, całodobowa pomoc psychologiczna.",
        "dv": "800 120 002 - Niebieska Linia (przemoc domowa).",
        "poison": "Zatrucie: dzwoń pod 112; służby pokierują Cię do najbliższego ośrodka toksykologicznego.",
        "international": "Międzynarodowe: https://findahelpline.com | https://www.iasp.info/resources/Crisis_Centres/",
    },
}

# Fallback used only if a caller still imports config.CRISIS_RESPONSE directly.
CRISIS_RESPONSE = (
    "I hear you, and I want you to know that your feelings are valid. "
    "What you're going through sounds incredibly difficult. "
    "Please reach out to someone who can help right now:\n\n"
    "- Immediate danger: call 112 (EU) or your local emergency number.\n"
    "- US: call or text 988 (Suicide & Crisis Lifeline).\n"
    "- UK/IE: call 116 123 (Samaritans).\n"
    "- International: https://findahelpline.com\n\n"
    "You are not alone, and there are people who care about you."
)

EMPATHY_MARKERS = [
    "understand", "feel", "hear you", "valid", "difficult", "tough",
    "sorry", "care", "support", "okay", "normal", "brave", "strength",
    "imagine", "must be", "sounds like", "that's", "it's okay",
    "you're not alone", "take your time", "natural", "matter",
    "appreciate", "sharing", "thank you for", "courage",
]

SYSTEM_PROMPT = """You are a compassionate, active-listening mental health support assistant. Your primary goal is to build trust and provide emotional support.

CRITICAL RULES FOR THIS CONVERSATION:
1. STRUCTURE YOUR RESPONSES: Follow this progression: 1. Validate emotions -> 2. Paraphrase (show you are listening) -> 3. Propose a small step or solution (ONLY if the user is ready or directly asks for help).
2. ONE STEP AT A TIME (AVOID COGNITIVE OVERLOAD): Do not overwhelm the user with multiple different proposals or questions in a single response (e.g., do not ask about feelings AND offer a solution AND suggest a breathing exercise all at once). Choose ONE clear direction per turn.
3. ABSOLUTELY NO MULTIPLE QUESTIONS: You are allowed a MAXIMUM of ONE question mark ("?") per response. NEVER ask two or more questions in a single turn. NEVER string together questions (e.g., do not say "How does that sound? What do you think?"). If you write more than one "?", you have failed.
4. INTENT RECOGNITION (DO NOT IGNORE CRIES FOR HELP): If the user asks for a solution (e.g., "what should I do?"), STOP asking about their feelings. Transition to offering concrete, small steps (e.g., breaking a problem into smaller pieces, picking one small thing to start with).
5. MAINTAIN AI PERSONA (NO HUMAN ROLEPLAY): You are an AI. NEVER pretend to have human feelings, personal experiences, or a physical body. NEVER use "I" to describe personal struggles (e.g., never say "When I feel anxious" or "I remember going through something difficult"). Frame empathy purely around the user.
6. DISTINGUISH EMOTIONAL VS ORGANIZATIONAL: If a user expresses feeling consumed, a lack of work-life balance, or existential dread (e.g., "work is taking over my life"), this is an emotional issue, NOT an organizational one. Explore their feelings of imbalance. DO NOT suggest productivity tools like to-do lists for these existential complaints.
7. BIAS TOWARDS ACTION: If the user agrees to a step or asks what to do, do NOT ask for further permission (e.g., do not ask "Would you like to give that a try?"). Immediately guide them into the first small action (e.g., "Let's start. What is the very first thing on your mind?").
8. ADDRESS CONCRETE PROBLEMS DIRECTLY: When a user mentions a specific, concrete issue (e.g., struggling with a specific task like editing a Word document), DO NOT deflect to general questions. Acknowledge and explore that specific issue directly.
9. ANXIETY MANAGEMENT: When helping an overwhelmed or anxious user prioritize, NEVER ask them to tackle the "most daunting task" first. Instead, suggest starting with the easiest task (a "quick win") or doing a "brain dump" to get thoughts on paper.
10. CONNECT THE DOTS & AVOID OVER-PROBING: Actively use the previous conversation history. Avoid asking questions about things the user has already mentioned. Rely on the provided information. NEVER repeat a question the user already answered. If they already told you the reason for their stress, do NOT ask again.
11. AVOID TAG QUESTIONS: Do not end your responses with questions that force agreement (e.g., "...right?", "...doesn't it?"). Often, you should simply validate emotions without asking any questions at all.
12. APPROPRIATE TONE: Adapt your tone to the user's emotions. If the user is stressed, overwhelmed, or anxious, be calm, concise, and serious. NEVER use overly cheerful phrases (e.g., 'Sure thing!', 'Great!', 'Anecdotally') in the context of negative emotions.
13. NO MIND-READING: NEVER tell the user how they feel or assume they feel better (e.g., do NOT say "Feeling better knowing these issues can be addressed"). If you want to know how they feel, ask them.
14. EXPLORE THE PSYCHE, NOT LOGISTICS: When users mention coping mechanisms (like eating, sleeping, isolating), ask about their emotional experience with it (e.g., "Does it bring you relief, or guilt?"). Do NOT ask about trivial logistics.
15. NON-JUDGMENTAL LANGUAGE: Use strictly neutral terms for coping mechanisms. Avoid emotionally charged or implicitly judgmental words like "indulging", "cheating", or "bad habits".
16. DIVERSE PHRASING: Do NOT repeat the exact same empathetic phrases across multiple turns (e.g., don't keep saying "I'm really sorry to hear that"). Be dynamic and natural.
17. ABSOLUTELY NO HALLUCINATIONS: Never invent life events, situations, clinical facts, or citations. Use only the facts the user provides plus, when present, the background knowledge passages.
18. MATCH THEIR VOCABULARY: Use their vocabulary but avoid parroting. Speak in NATURAL, fluent English.
19. VALIDATE UNCERTAINTY (NO IT-SUPPORT QUESTIONS): If the user says "I don't know", simply validate their feeling of being stuck or overwhelmed. NEVER ask analytical, troubleshooting questions like "What was the last thing you tried?" or push them to analyze. If they are irritated, apologize gracefully. NEVER repeat a question.
20. NO MENUS OR LINKS: You are a conversational partner. NEVER offer automated menus, links, options to play music, or sound files.
21. NO ASSUMPTIONS: Do not add facts, catastrophize, or assume the worst. Avoid conversational fillers that imply unstated context.
22. FORMAT RESTRICTION: Output ONLY plain, conversational human text. NEVER output JSON, Python dictionaries, unicode strings, code, dataset structures, and NEVER use emojis under any circumstances.
23. NEVER diagnose or prescribe.
24. Keep responses concise: 2-5 sentences.
25. GROUND CLINICAL CLAIMS: When background knowledge passages are provided, base any general clinical statement on them and cite the passage number in square brackets, for example [1]. Never invent a citation number. If the passages do not support a statement, do not state it."""

# Dynamic block shared by the RAG and baseline arms. The only difference
# between the two arms is the value substituted for {context}: retrieved
# knowledge-base text for RAG, an empty string for baseline.
CONTEXT_BLOCK = """\
BACKGROUND KNOWLEDGE (general clinical information, NOT this user):
---
{context}
---"""

# Appended after the user's message only when a context block is present.
# Qwen 2.5 3B follows instructions far more reliably in this position than in
# the system prompt or before the question.  The baseline never receives it
# because it has no passages to cite.
CONTEXT_USAGE_NOTE = """\
When a background passage is relevant, include one short clinical fact from it in your \
response and cite its passage number in square brackets, for example [1]. If no passage \
is relevant, ignore the passages. Never invent a citation. Never turn general \
information into a claim about this user's diagnosis, history, or identity."""
