# EmpathyRAG - Empathetic Mental Health Support Chatbot

**Master's Thesis Project**

> An empathetic conversational AI system based on Retrieval-Augmented Generation (RAG) architecture, designed to provide compassionate mental health support through evidence-based psychological knowledge.

## Research Question

"To what extent does augmenting an LLM with psychological knowledge via RAG improve the perceived empathy and clinical relevance of generated responses compared to a baseline LLM without retrieval?"

## Architecture

- **Base Model:** Qwen/Qwen2.5-3B-Instruct (4-bit quantized)
- **Embedding:** sentence-transformers/all-MiniLM-L6-v2
- **Vector Store:** ChromaDB
- **Framework:** LangChain
- **UI:** Gradio
- **Environment:** Local Execution on Windows (CUDA/CPU)

## Knowledge Sources

1. Mental Health FAQ — 98 Q&A pairs
2. Empathetic Dialogues — 25k dialogues with 32 emotion labels
3. CounselChat — ~3k therapeutic Q&A pairs
4. PubMed Central Articles — Psychology research papers (Open Access)

## Scripts

| Script | Description |
|--------|-------------|
| `01_data_preparation.py` | Load, explore, and preprocess all datasets |
| `02_knowledge_base.py` | Build vector store with ChromaDB |
| `03_rag_pipeline.py` | RAG chain with empathetic LLM |
| `04_evaluation.py` | Baseline vs RAG evaluation experiments |
| `05_web_demo.py` | Gradio web interface |

## Quick Start

1. Create a virtual environment and install dependencies from `requirements.txt`.
2. Run the scripts in sequence (1 through 5).
3. The final script `05_web_demo.py` will launch a Gradio interface accessible via localhost:7860.

## Disclaimer

This system is designed for educational and research purposes only. It is NOT a substitute for professional mental health care. If you are experiencing a mental health crisis, please contact a professional or call a crisis helpline.
