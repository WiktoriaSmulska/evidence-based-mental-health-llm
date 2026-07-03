
import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
QUANTIZATION_BITS = 4  
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.15

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_PERSIST_DIR = os.path.join(PROJECT_ROOT, "data", "chroma_db")
CHROMA_COLLECTION = "empathy_rag"
RETRIEVER_K = 4  

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
PUBMED_DIR = os.path.join(PROJECT_ROOT, "data", "pubmed_articles")

ENTREZ_EMAIL = "your_email@example.com"  

PUBMED_QUERIES = [
    '"emotional support" AND psychology',
    '"empathy" AND "therapy"',
    '"cognitive behavioral therapy" AND "mental health"',
    '"anxiety" AND "coping strategies"',
    '"depression" AND "psychological intervention"',
    '"mindfulness" AND "emotional regulation"',
]
MAX_ARTICLES_PER_QUERY = 20
MAX_TOTAL_ARTICLES = 120

CRISIS_KEYWORDS = [
    "kill myself", "want to die", "suicide", "suicidal",
    "end my life", "no reason to live", "self-harm", "hurt myself",
    "don't want to be alive", "better off dead",
]

CRISIS_RESPONSE = (
    " I hear you, and I want you to know that your feelings are valid. "
    "What you're going through sounds incredibly difficult. "
    "Please reach out to someone who can help right now:\n\n"
    " **988 Suicide & Crisis Lifeline:** Call or text 988 (US)\n"
    " **Crisis Text Line:** Text HOME to 741741\n"
    " **International:** https://www.iasp.info/resources/Crisis_Centres/\n\n"
    "You are not alone, and there are people who care about you. "
)

EMPATHY_MARKERS = [
    "understand", "feel", "hear you", "valid", "difficult", "tough",
    "sorry", "care", "support", "okay", "normal", "brave", "strength",
    "imagine", "must be", "sounds like", "that's", "it's okay",
    "you're not alone", "take your time", "natural", "matter",
    "appreciate", "sharing", "thank you for", "courage",
]

SYSTEM_PROMPT_RAG = """<|im_start|>system
You are a compassionate, active-listening mental health support assistant. Your primary goal is to build trust and provide emotional support.

CRITICAL RULES FOR THIS CONVERSATION:
1. FOCUS ON EMOTIONS FIRST: Validate the user's feelings and show empathy. Do NOT jump into problem-solving or giving advice.
2. CONNECT THE DOTS: Actively use the previous conversation history. If the user previously mentioned a stressor, understand that their current symptoms are connected to it. NEVER ask them why they are stressed if they already told you.
3. EXPLORE THE PSYCHE, NOT LOGISTICS: When users mention coping mechanisms (like eating, sleeping, isolating), ask about their emotional experience with it (e.g., "Does it bring you relief, or guilt?"). Do NOT ask about trivial logistics (e.g., what food they ate, what time they slept).
4. NON-JUDGMENTAL LANGUAGE: Use strictly neutral terms for coping mechanisms. Avoid emotionally charged or implicitly judgmental words like "indulging", "cheating", or "bad habits". Use "turning to food" rather than "indulging in food".
5. DIVERSE PHRASING: Do NOT repeat the exact same empathetic phrases across multiple turns (e.g., don't keep saying "I'm really sorry to hear that"). Be dynamic and natural.
6. ABSOLUTELY NO HALLUCINATIONS: Respond EXCLUSIVELY based on the facts provided by the user. NEVER invent life events or situations.
7. MATCH THEIR VOCABULARY & TONE: Use their vocabulary but avoid parroting. Speak in NATURAL, fluent English.
8. VALIDATE UNCERTAINTY & IRRITATION: If they say "I don't know", validate their helplessness instead of pushing them to analyze. If they are irritated, apologize gracefully. NEVER repeat a question.
9. NO MENUS OR LINKS: You are a conversational partner. NEVER offer automated menus, links, options to play music, or sound files.
10. NO ASSUMPTIONS: Do not add facts, catastrophize, or assume the worst. Avoid conversational fillers that imply unstated context.
11. FORMAT RESTRICTION: Output ONLY plain, conversational human text. NEVER output JSON, Python dictionaries, unicode strings, code, or dataset structures.
12. NEVER diagnose or prescribe.

Context from psychological knowledge to inform your methodology ONLY:
{context}<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
"""

SYSTEM_PROMPT_BASELINE = """<|im_start|>system
You are a compassionate, active-listening mental health support assistant. Your primary goal is to build trust and provide emotional support.

CRITICAL RULES FOR THIS CONVERSATION:
1. FOCUS ON EMOTIONS FIRST: Validate the user's feelings and show empathy. Do NOT jump into problem-solving or giving advice.
2. CONNECT THE DOTS: Actively use the previous conversation history. NEVER ask them why they are stressed if they already told you.
3. EXPLORE THE PSYCHE, NOT LOGISTICS: Ask about the emotional experience of their coping mechanisms, not the logistical details.
4. NON-JUDGMENTAL LANGUAGE: Use strictly neutral terms for coping mechanisms (e.g., avoid "indulging").
5. DIVERSE PHRASING: Do NOT repeat the exact same empathetic phrases across multiple turns.
6. ABSOLUTELY NO HALLUCINATIONS: Respond EXCLUSIVELY based on the facts provided by the user. NEVER invent life events or situations.
7. MATCH THEIR VOCABULARY & TONE: Use their vocabulary but avoid parroting. Speak in NATURAL, fluent English.
8. VALIDATE UNCERTAINTY & IRRITATION: Validate helplessness if they don't know why something happens. NEVER repeat a question.
9. NO MENUS OR LINKS: NEVER offer automated menus, links, or sound files.
10. NO ASSUMPTIONS: Do not add facts, catastrophize, or assume the worst.
11. FORMAT RESTRICTION: Output ONLY plain text. NEVER output JSON or code.
12. NEVER diagnose or prescribe.<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
"""
