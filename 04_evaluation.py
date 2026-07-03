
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import config
from utils import count_empathy_markers

from importlib import import_module
rag_module = import_module("03_rag_pipeline")

def main():
    print("=" * 50)
    print(" EmpathyRAG — Evaluation (RAG vs Baseline)")
    print("=" * 50)

    print("\n═══ Step 1: Loading pipeline ═══")
    pipeline = rag_module.load_pipeline()

    print("\n═══ Step 2: Preparing test set ═══")
    test_path = os.path.join(config.PROCESSED_DIR, "empathetic_dialogues_test.csv")
    emp_test = pd.read_csv(test_path)
    emp_test["utterance"] = emp_test["utterance"].str.replace("_comma_", ",", regex=False)
    emp_test["prompt"] = emp_test["prompt"].str.replace("_comma_", ",", regex=False)
    print(f"Test utterances: {len(emp_test)}")

    test_scenarios = []
    emotions_to_test = emp_test["context"].value_counts().head(15).index.tolist()

    for emotion in emotions_to_test:
        emotion_data = emp_test[
            (emp_test["context"] == emotion) &
            (emp_test["speaker_idx"] == 0) &
            (emp_test["utterance"].str.len() > 30)
        ]
        
        sampled = emotion_data.sample(min(5, len(emotion_data)), random_state=42)
        for _, row in sampled.iterrows():
            test_scenarios.append({
                "emotion": emotion,
                "user_message": row["utterance"],
                "situation": row["prompt"],
            })

    test_df = pd.DataFrame(test_scenarios)
    print(f"\n Test scenarios: {len(test_df)}")
    print(f"Emotions covered: {test_df['emotion'].nunique()}")
    print(f"\nEmotion distribution:\n{test_df['emotion'].value_counts()}")

    print("\n═══ Step 3: Generating responses (RAG vs Baseline) ═══")
    print(f"Total scenarios: {len(test_df)}\n")

    results = []
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Generating"):
        msg = row["user_message"]

        try:
            rag_result = pipeline["rag_chain"].invoke({"query": msg})
            rag_response = rag_result["result"].strip()
            rag_sources = [d.metadata.get("source", "") for d in rag_result.get("source_documents", [])]
        except Exception as e:
            rag_response = f"[ERROR: {e}]"
            rag_sources = []

        try:
            base_response = rag_module.baseline_chat(msg, pipeline=pipeline)
        except Exception as e:
            base_response = f"[ERROR: {e}]"

        results.append({
            "emotion": row["emotion"],
            "user_message": msg,
            "rag_response": rag_response,
            "baseline_response": base_response,
            "rag_sources": json.dumps(rag_sources),
        })

        if (idx + 1) % 10 == 0:
            time.sleep(1)

    results_df = pd.DataFrame(results)
    results_path = os.path.join(config.PROCESSED_DIR, "evaluation_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\n Generated {len(results_df)} response pairs!")

    print("\n═══ Step 4: Computing metrics ═══")

    print("\n--- 4.1 Response Length ---")
    results_df["rag_len"] = results_df["rag_response"].str.len()
    results_df["base_len"] = results_df["baseline_response"].str.len()

    print(f"\n  RAG:      mean={results_df['rag_len'].mean():.0f}, median={results_df['rag_len'].median():.0f}")
    print(f"  Baseline: mean={results_df['base_len'].mean():.0f}, median={results_df['base_len'].median():.0f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(results_df["rag_len"], bins=30, alpha=0.7, color="steelblue", label="RAG")
    axes[0].hist(results_df["base_len"], bins=30, alpha=0.7, color="coral", label="Baseline")
    axes[0].set_title("Response Length Distribution")
    axes[0].legend()
    axes[0].set_xlabel("Characters")

    sns.boxplot(data=results_df[["rag_len", "base_len"]], ax=axes[1], palette=["steelblue", "coral"])
    axes[1].set_xticklabels(["RAG", "Baseline"])
    axes[1].set_title("Response Length Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(config.PROCESSED_DIR, "length_comparison.png"), dpi=150)
    plt.close()

    print("\n--- 4.2 BERTScore ---")
    from bert_score import score as bert_score_fn

    device_bs = config.DEVICE
    print(f"Computing BERTScore on {device_bs} (this may take a few minutes)...")

    P_rag, R_rag, F1_rag = bert_score_fn(
        results_df["rag_response"].tolist(),
        results_df["user_message"].tolist(),
        lang="en", verbose=True, device=device_bs
    )
    P_base, R_base, F1_base = bert_score_fn(
        results_df["baseline_response"].tolist(),
        results_df["user_message"].tolist(),
        lang="en", verbose=True, device=device_bs
    )

    results_df["bertscore_rag"] = F1_rag.numpy()
    results_df["bertscore_baseline"] = F1_base.numpy()

    print(f"\nBERTScore F1 (relevance to user query):")
    print(f"  RAG:      {results_df['bertscore_rag'].mean():.4f} ± {results_df['bertscore_rag'].std():.4f}")
    print(f"  Baseline: {results_df['bertscore_baseline'].mean():.4f} ± {results_df['bertscore_baseline'].std():.4f}")

    t_stat, p_value = stats.ttest_rel(results_df["bertscore_rag"], results_df["bertscore_baseline"])
    print(f"\n  Paired t-test: t={t_stat:.3f}, p={p_value:.4f}")
    print(f"  {' Significant!' if p_value < 0.05 else ' Not significant'} (α=0.05)")

    print("\n--- 4.3 Empathy Markers ---")
    results_df["empathy_rag"] = results_df["rag_response"].apply(count_empathy_markers)
    results_df["empathy_baseline"] = results_df["baseline_response"].apply(count_empathy_markers)

    print(f"  RAG:      {results_df['empathy_rag'].mean():.2f} ± {results_df['empathy_rag'].std():.2f}")
    print(f"  Baseline: {results_df['empathy_baseline'].mean():.2f} ± {results_df['empathy_baseline'].std():.2f}")

    t_stat, p_value = stats.wilcoxon(results_df["empathy_rag"], results_df["empathy_baseline"],
                                      alternative="greater", zero_method="zsplit")
    print(f"\n  Wilcoxon test: statistic={t_stat:.1f}, p={p_value:.4f}")

    print("\n--- 4.4 Source Diversity ---")
    all_sources = []
    for s in results_df["rag_sources"]:
        all_sources.extend(json.loads(s))

    source_counts = pd.Series(all_sources).value_counts()
    print(f"RAG Source Distribution:\n{source_counts}")

    fig, ax = plt.subplots(figsize=(8, 5))
    source_counts.plot(kind="bar", ax=ax, color=["steelblue", "coral", "green", "purple"])
    ax.set_title("Retrieved Source Distribution")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(config.PROCESSED_DIR, "source_distribution.png"), dpi=150)
    plt.close()

    print("\n═══ Step 5: Results by Emotion ═══")
    emotion_scores = results_df.groupby("emotion").agg({
        "bertscore_rag": "mean",
        "bertscore_baseline": "mean",
        "empathy_rag": "mean",
        "empathy_baseline": "mean"
    }).round(4)

    emotion_scores["rag_advantage_bert"] = emotion_scores["bertscore_rag"] - emotion_scores["bertscore_baseline"]
    emotion_scores["rag_advantage_empathy"] = emotion_scores["empathy_rag"] - emotion_scores["empathy_baseline"]
    emotion_scores = emotion_scores.sort_values("rag_advantage_bert", ascending=False)

    print(f"\n{emotion_scores.to_string()}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    emotion_scores[["bertscore_rag", "bertscore_baseline"]].plot(
        kind="barh", ax=axes[0], color=["steelblue", "coral"])
    axes[0].set_title("BERTScore by Emotion")
    axes[0].set_xlabel("BERTScore F1")

    emotion_scores[["empathy_rag", "empathy_baseline"]].plot(
        kind="barh", ax=axes[1], color=["steelblue", "coral"])
    axes[1].set_title("Empathy Markers by Emotion")
    axes[1].set_xlabel("Avg Empathy Markers")

    plt.tight_layout()
    plt.savefig(os.path.join(config.PROCESSED_DIR, "emotion_comparison.png"), dpi=150)
    plt.close()

    print("\n" + "=" * 60)
    print(" EVALUATION SUMMARY")
    print("=" * 60)

    summary = pd.DataFrame({
        "Metric": ["BERTScore F1", "Empathy Markers", "Response Length (chars)"],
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
    print(summary.to_string(index=False))

    results_df.to_csv(os.path.join(config.PROCESSED_DIR, "evaluation_results_final.csv"), index=False)
    summary.to_csv(os.path.join(config.PROCESSED_DIR, "evaluation_summary.csv"), index=False)
    print("\n Evaluation complete! Proceed to python 05_web_demo.py")

if __name__ == "__main__":
    main()
