"""Interactively summarize the latest automatic evaluation results.

All inferential tests are two-sided.  Directional claims should be based on the
pre-registered human-evaluation protocol, not on a post-hoc one-sided test.
"""

import json

import pandas as pd

from stats_utils import format_p, paired_tests


df = pd.read_csv("data/processed/evaluation_results_final.csv")

print("=" * 60)
print("AUTOMATIC EVALUATION SUMMARY")
print("=" * 60)

print(f"\nScenarios: {len(df)}")
if "seed" in df.columns:
    print(f"Seeds: {sorted(df['seed'].unique().tolist())}")
print(f"Item types: {df['item_type'].value_counts().to_dict() if 'item_type' in df.columns else 'n/a'}")

print("\n--- OVERALL ---")
print(f"BERTScore RAG:      {df['bertscore_rag'].mean():.4f} ± {df['bertscore_rag'].std():.4f}")
print(f"BERTScore Baseline: {df['bertscore_baseline'].mean():.4f} ± {df['bertscore_baseline'].std():.4f}")
print(f"Empathy RAG:        {df['empathy_rag'].mean():.2f} ± {df['empathy_rag'].std():.2f}")
print(f"Empathy Baseline:   {df['empathy_baseline'].mean():.2f} ± {df['empathy_baseline'].std():.2f}")
print(f"Length RAG:          {df['rag_len'].mean():.0f} ± {df['rag_len'].std():.0f}")
print(f"Length Baseline:     {df['base_len'].mean():.0f} ± {df['base_len'].std():.0f}")

print("\n--- TWO-SIDED PAIRED TESTS ---")
for label, a, b in (
    ("BERTScore", "bertscore_rag", "bertscore_baseline"),
    ("Empathy markers", "empathy_rag", "empathy_baseline"),
    ("Response length", "rag_len", "base_len"),
):
    if a not in df.columns or df[a].isna().all():
        continue
    report = paired_tests(df[a], df[b])
    print(
        f"{label}: delta={report['mean_diff']:+.4f}, "
        f"95% CI [{report['ci_low']:+.4f}, {report['ci_high']:+.4f}], "
        f"d={report['cohens_d']:+.3f}, "
        f"t-test p={format_p(report['p_ttest'])}, "
        f"Wilcoxon p={format_p(report['p_wilcoxon'])}"
    )

print("\n--- PER EMOTION ---")
key = "emotion" if "emotion" in df.columns else "item_type"
emotion_stats = df.groupby(key).agg(
    {
        "bertscore_rag": "mean",
        "bertscore_baseline": "mean",
        "empathy_rag": "mean",
        "empathy_baseline": "mean",
        "rag_len": "mean",
        "base_len": "mean",
    }
).round(4)
emotion_stats["delta_bert"] = (emotion_stats["bertscore_rag"] - emotion_stats["bertscore_baseline"]).round(4)
emotion_stats["delta_empathy"] = (emotion_stats["empathy_rag"] - emotion_stats["empathy_baseline"]).round(2)
print(emotion_stats.sort_values("delta_bert", ascending=False).to_string())

print("\n--- RAG SOURCES ---")
all_sources = []
for value in df["rag_sources"]:
    try:
        all_sources.extend(json.loads(value))
    except Exception:
        pass

source_counts = pd.Series(all_sources).value_counts()
print(source_counts)
if all_sources:
    print(f"\nTotal fragments: {len(all_sources)}")
    for source, count in source_counts.items():
        print(f"  {source}: {count} ({count / len(all_sources) * 100:.1f}%)")

print("\n--- EXAMPLES ---")
for _, row in df.head(3).iterrows():
    print(f"\nEmotion/topic: {row.get('emotion', row.get('item_type', ''))}")
    print(f"User: {row['user_message'][:100]}...")
    print(f"RAG:  {row['rag_response'][:160]}...")
    print(f"BASE: {row['baseline_response'][:160]}...")
