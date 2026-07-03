
import os
import sys
import json
import time

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from datasets import load_dataset
import requests
from bs4 import BeautifulSoup
from Bio import Entrez
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

import config
from utils import setup_directories, scrape_pubmed_articles

def load_mental_health_faq():
    print("\n Loading Mental Health FAQ...")
    mh_faq = load_dataset("tolu07/Mental_Health_FAQ")
    mh_faq_df = mh_faq["train"].to_pandas()
    print(f"   Shape: {mh_faq_df.shape}, Columns: {mh_faq_df.columns.tolist()}")

    col_names = mh_faq_df.columns.tolist()
    if "Questions" in col_names:
        mh_faq_df = mh_faq_df.rename(columns={"Questions": "question", "Answers": "answer"})
    elif "Question" in col_names:
        mh_faq_df = mh_faq_df.rename(columns={"Question": "question", "Answer": "answer"})

    mh_faq_df["document"] = mh_faq_df.apply(
        lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}", axis=1)
    mh_faq_df["source"] = "mental_health_faq"
    mh_faq_df["doc_type"] = "faq"
    print(f"    Mental Health FAQ: {len(mh_faq_df)} documents")
    return mh_faq_df

def load_empathetic_dialogues():
    print("\n Loading Empathetic Dialogues...")
    emp_dialogues = load_dataset("facebook/empathetic_dialogues", revision="refs/convert/parquet")
    for split in emp_dialogues:
        print(f"   {split}: {len(emp_dialogues[split])} utterances")

    emp_train_df = emp_dialogues["train"].to_pandas()
    emp_train_df["utterance"] = emp_train_df["utterance"].str.replace("_comma_", ",", regex=False)
    emp_train_df["prompt"] = emp_train_df["prompt"].str.replace("_comma_", ",", regex=False)

    emotion_counts = emp_train_df["context"].value_counts()
    print(f"   Unique emotions: {len(emotion_counts)}")
    fig, ax = plt.subplots(figsize=(12, 7))
    emotion_counts.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Emotion Distribution in Empathetic Dialogues")
    plt.tight_layout()
    plot_path = os.path.join(config.PROCESSED_DIR, "emotion_distribution.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"    Plot saved to: {plot_path}")

    dialogues = []
    for conv_id, group in tqdm(emp_train_df.groupby("conv_id"), desc="Reconstructing dialogues"):
        group = group.sort_values("utterance_idx")
        turns = [{"role": "speaker" if r["speaker_idx"] == 0 else "listener",
                  "text": r["utterance"]} for _, r in group.iterrows()]
        dialogues.append({"conv_id": conv_id, "emotion": group["context"].iloc[0],
                          "situation": group["prompt"].iloc[0], "turns": turns})

    print(f"    Reconstructed {len(dialogues)} dialogues")

    listener_responses = []
    for d in dialogues:
        for i, t in enumerate(d["turns"]):
            if t["role"] == "listener":
                speaker_msg = d["turns"][i-1]["text"] if i > 0 and d["turns"][i-1]["role"] == "speaker" else ""
                listener_responses.append({
                    "emotion": d["emotion"], "situation": d["situation"],
                    "speaker_message": speaker_msg, "empathetic_response": t["text"],
                })
    listener_df = pd.DataFrame(listener_responses)
    listener_df["document"] = listener_df.apply(
        lambda r: f"Emotion: {r['emotion']}\nUser: {r['speaker_message']}\nEmpathetic response: {r['empathetic_response']}", axis=1)
    listener_df["source"] = "empathetic_dialogues"
    listener_df["doc_type"] = "empathetic_example"

    sampled = listener_df.groupby("emotion").apply(
        lambda x: x.sample(min(30, len(x)), random_state=42)
    ).reset_index(drop=True)
    print(f"    Empathetic responses sampled: {len(sampled)}")

    return sampled, dialogues, emp_dialogues

def load_counsel_chat():
    print("\n Loading CounselChat...")
    try:
        counsel_chat = load_dataset("nbertagnolli/counsel-chat")
        counsel_df = counsel_chat["train"].to_pandas()
        col_map = {c: "question" for c in counsel_df.columns if "question" in c.lower()}
        col_map.update({c: "answer" for c in counsel_df.columns if "answer" in c.lower()})
        counsel_df = counsel_df.rename(columns=col_map)
        counsel_df["document"] = counsel_df.apply(
            lambda r: f"Therapy Q: {r['question']}\nCounselor: {r['answer']}", axis=1)
        counsel_df["source"] = "counsel_chat"
        counsel_df["doc_type"] = "therapeutic_qa"
        counsel_df = counsel_df.dropna(subset=["document"])
        print(f"    CounselChat: {len(counsel_df)} documents")
        return counsel_df
    except Exception as e:
        print(f"    CounselChat unavailable: {e}")
        return pd.DataFrame()

def load_pubmed_articles():
    print("\n Loading PubMed Central Articles...")
    pubmed_df = scrape_pubmed_articles()
    if not pubmed_df.empty:
        pubmed_df["document"] = pubmed_df.apply(
            lambda r: f"Title: {r['title']}\n\n{r['full_text']}", axis=1)
        pubmed_df["source"] = "pubmed_pmc"
        pubmed_df["doc_type"] = "research_article"
        csv_path = os.path.join(config.PUBMED_DIR, "articles.csv")
        pubmed_df.to_csv(csv_path, index=False)
    print(f"    PubMed: {len(pubmed_df)} articles")
    return pubmed_df

def main():
    print("=" * 50)
    print(" EmpathyRAG — Data Preparation")
    print("=" * 50)

    setup_directories()

    mh_faq_df = load_mental_health_faq()
    sampled, dialogues, emp_dialogues = load_empathetic_dialogues()
    counsel_df = load_counsel_chat()
    pubmed_df = load_pubmed_articles()

    print("\n═══ Combining datasets ═══")
    parts = []
    for name, df in [("FAQ", mh_faq_df), ("Empathetic", sampled),
                      ("Counsel", counsel_df), ("PubMed", pubmed_df)]:
        if not df.empty:
            parts.append(df[["document", "source", "doc_type"]])
            print(f"   {name}: {len(df)} docs")

    combined_df = pd.concat(parts, ignore_index=True)
    combined_path = os.path.join(config.PROCESSED_DIR, "all_documents.csv")
    combined_df.to_csv(combined_path, index=False)

    emp_test = emp_dialogues["test"].to_pandas()
    emp_test["utterance"] = emp_test["utterance"].str.replace("_comma_", ",", regex=False)
    test_path = os.path.join(config.PROCESSED_DIR, "empathetic_dialogues_test.csv")
    emp_test.to_csv(test_path, index=False)

    dialogues_path = os.path.join(config.PROCESSED_DIR, "dialogues_full.json")
    with open(dialogues_path, "w", encoding="utf-8") as f:
        json.dump(dialogues[:500], f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 50}")
    print(f" TOTAL: {len(combined_df)} documents")
    print(f" Data saved to: {config.PROCESSED_DIR}")
    print(f"{'=' * 50}")
    print("\nNext: python 02_knowledge_base.py")

if __name__ == "__main__":
    main()
