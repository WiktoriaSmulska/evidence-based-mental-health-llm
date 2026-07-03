
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr

import config
from utils import check_crisis

from importlib import import_module
rag_module = import_module("03_rag_pipeline")

def chat_with_empathy(message, history):
    if not message.strip():
        return ""

    if check_crisis(message):
        return config.CRISIS_RESPONSE

    history_context = ""
    if history:
        history_context = "Previous conversation:\n"
        
        for item in history[-6:]:  
            if isinstance(item, dict):
                role = item.get("role", "")
                content = item.get("content", "")
                if role == "user":
                    history_context += f"User: {content}\n"
                elif role == "assistant":
                    history_context += f"Assistant: {content}\n"
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                user_msg, bot_msg = item
                history_context += f"User: {user_msg}\nAssistant: {bot_msg}\n"
        history_context += "\nCurrent "

    import json
    import ast

    try:
        
        full_query = f"{history_context}User's message: {message}"
        result = pipeline["rag_chain"].invoke({"query": full_query})
        response = result["result"].strip()

        if response.startswith("[") and response.endswith("]"):
            try:
                parsed = json.loads(response)
                if isinstance(parsed, list) and len(parsed) > 0 and "text" in parsed[0]:
                    response = parsed[0]["text"]
            except Exception:
                try:
                    parsed = ast.literal_eval(response)
                    if isinstance(parsed, list) and len(parsed) > 0 and "text" in parsed[0]:
                        response = parsed[0]["text"]
                except Exception:
                    pass

        import re
        
        response = response.strip(" _*\"'")
        
        response = re.split(r"(?i)\n?\s*sources?:", response)[0].strip(" _*\"'")

        sources = result.get("source_documents", [])
        if sources:
            src_names = set(d.metadata.get("source", "unknown") for d in sources)
            response += f"\n\n_Sources: {', '.join(src_names)}_"

    except Exception as e:
        response = f"I'm sorry, I encountered an issue. Please try rephrasing. (Error: {str(e)[:100]})"

    return response

DESCRIPTION = """
#  EmpathyRAG — Mental Health Support Chat

> An empathetic AI assistant powered by Retrieval-Augmented Generation (RAG),
> grounded in psychological research and mental health knowledge.

** Disclaimer:** This is a research prototype for educational purposes only.
It is NOT a substitute for professional mental health care.

---
**How it works:**
-  Your message is matched against a knowledge base of psychology articles and therapeutic resources
-  An AI model generates an empathetic, evidence-informed response
-  The system validates your emotions and provides supportive guidance
"""

EXAMPLES = [
    "I've been feeling really anxious lately and I can't seem to calm down.",
    "I lost my job last week and I feel like a failure.",
    "My relationship just ended and I don't know how to cope with the loneliness.",
    "I'm struggling with low self-esteem. How can I feel better about myself?",
    "I've been having trouble sleeping because I keep worrying about everything.",
    "What are some healthy ways to deal with anger?",
    "I feel overwhelmed by my responsibilities and don't know where to start.",
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 800px !important;
    margin: auto !important;
}
.message.user {
    background-color: #e0f2f1 !important;
}
.message.bot {
    background-color: #e8f5e9 !important;
}
footer { display: none !important; }
"""

def main():
    global pipeline

    print("Loading RAG pipeline...")
    pipeline = rag_module.load_pipeline()

    demo = gr.ChatInterface(
        fn=chat_with_empathy,
        title="Evidence-Based Mental Health LLM",
        description=DESCRIPTION,
        examples=EXAMPLES,
    )

    print("\n Starting Gradio server...")
    print("   Open http://localhost:7860 in your browser")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="green",
            neutral_hue="gray",
        ),
        css=CUSTOM_CSS,
    )

if __name__ == "__main__":
    main()
