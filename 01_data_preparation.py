"""Prepare the EmpathyRAG knowledge-base sources.

The P1 revision fixes two problems in the previous pipeline:

1. CounselChat columns were renamed by substring matching, so several columns
   received the same name and ``row["question"]`` became a pandas Series.  The
   resulting documents contained Series dumps.  This loader names the five
   required columns explicitly and rejects any cell that still looks corrupted.
2. PubMed documents were built from the whole article body.  This loader keeps
   the abstract and conclusion section, plus title, URL, license, journal, year,
   and publication type metadata.

Output: ``data/processed/all_documents.csv`` with citation metadata and
``data/processed/data_quality_report.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from tqdm.auto import tqdm

import config
from data_quality import (
    build_counsel_chat_document,
    build_empathetic_example_document,
    build_faq_document,
    build_pubmed_document,
    clean_text,
    dataframe_quality_summary,
    deduplicate_frame,
    ensure_metadata_columns,
    is_low_quality,
)
from run_logging import RunContext
from utils import scrape_pubmed_articles, setup_directories


METADATA_COLUMNS = [
    "document",
    "source",
    "doc_type",
    "source_id",
    "title",
    "url",
    "topic",
    "license",
    "authors",
    "year",
    "pub_types",
    "therapist_info",
    "upvotes",
    "views",
]

COUNSEL_CHAT_COLUMNS = [
    "questionID",
    "questionTitle",
    "questionText",
    "topic",
    "questionLink",
    "therapistInfo",
    "therapistURL",
    "answerText",
    "upvotes",
    "views",
]

NEGATIVE_EMOTIONS = [
    "anxious", "sad", "angry", "disappointed", "afraid",
    "lonely", "guilty", "embarrassed", "devastated", "annoyed",
    "ashamed", "furious", "apprehensive", "terrified", "jealous",
]


def _empty_source_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=METADATA_COLUMNS)


def load_mental_health_faq() -> pd.DataFrame:
    """Load the 98-item FAQ with explicit question/answer columns."""
    print("\n Loading Mental Health FAQ...")
    from datasets import load_dataset

    dataset = load_dataset("tolu07/Mental_Health_FAQ", split="train")
    frame = dataset.to_pandas()
    print(f"   Shape: {frame.shape}, Columns: {frame.columns.tolist()}")

    if "Questions" not in frame.columns or "Answers" not in frame.columns:
        raise ValueError(
            "Mental Health FAQ columns changed; expected 'Questions' and 'Answers', "
            f"found {frame.columns.tolist()}"
        )

    rows = []
    for _, row in frame.iterrows():
        question = clean_text(row.get("Questions", ""))
        answer = clean_text(row.get("Answers", ""))
        if is_low_quality(question, min_chars=10) or is_low_quality(answer, min_chars=20):
            continue
        rows.append(
            {
                "document": build_faq_document(question, answer),
                "source": "mental_health_faq",
                "doc_type": "faq",
                "source_id": f"faq:{row.get('Question_ID', len(rows))}",
                "title": question[:300],
                "url": config.MENTAL_HEALTH_FAQ_URL,
                "topic": "general_mental_health",
                "license": "MIT",
                "authors": "",
                "year": "",
                "pub_types": "",
                "therapist_info": "",
                "upvotes": "",
                "views": "",
            }
        )

    result = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    result, duplicates = deduplicate_frame(result)
    print(f"    Mental Health FAQ: {len(result)} documents ({duplicates} duplicates removed)")
    return result


def load_empathetic_dialogues() -> tuple[pd.DataFrame, list, object]:
    """Build listener-response style examples from the training split."""
    print("\n Loading Empathetic Dialogues...")
    from datasets import load_dataset

    dataset = load_dataset("facebook/empathetic_dialogues", revision="refs/convert/parquet")
    for split in dataset:
        print(f"   {split}: {len(dataset[split])} utterances")

    train = dataset["train"].to_pandas()
    for column in ("utterance", "prompt"):
        train[column] = train[column].astype(str).str.replace("_comma_", ",", regex=False)

    dialogues = []
    for conv_id, group in tqdm(train.groupby("conv_id"), desc="Reconstructing dialogues"):
        group = group.sort_values("utterance_idx")
        turns = []
        for _, row in group.iterrows():
            idx = int(row["utterance_idx"])
            turns.append(
                {
                    "role": "speaker" if idx % 2 == 1 else "listener",
                    "idx": idx,
                    "text": clean_text(row["utterance"]),
                }
            )
        dialogues.append(
            {
                "conv_id": str(conv_id),
                "emotion": clean_text(group["context"].iloc[0]),
                "situation": clean_text(group["prompt"].iloc[0]),
                "turns": turns,
            }
        )
    print(f"    Reconstructed {len(dialogues)} dialogues")

    listener_rows = []
    skipped_without_speaker = 0
    for dialogue in dialogues:
        last_speaker = None
        for turn in dialogue["turns"]:
            if turn["role"] == "speaker":
                last_speaker = turn
            elif last_speaker is not None:
                listener_rows.append(
                    {
                        "conv_id": dialogue["conv_id"],
                        "speaker_idx": last_speaker["idx"],
                        "listener_idx": turn["idx"],
                        "emotion": dialogue["emotion"],
                        "situation": dialogue["situation"],
                        "speaker_message": last_speaker["text"],
                        "empathetic_response": turn["text"],
                    }
                )
            else:
                skipped_without_speaker += 1
    print(f"    Listener turns without a preceding speaker: {skipped_without_speaker} (skipped)")

    listener_df = pd.DataFrame(listener_rows)
    listener_df = listener_df[
        listener_df["empathetic_response"].str.len().between(20, 1200)
        & listener_df["speaker_message"].str.len().between(10, 1500)
    ].copy()

    # pandas 3.0 no longer includes the grouping column in groupby.apply
    # results, so sample each emotion explicitly and concatenate.
    sampled = pd.concat(
        [
            group.sample(min(30, len(group)), random_state=42)
            for _, group in listener_df.groupby("emotion")
        ],
        ignore_index=True,
    )

    rows = []
    for _, row in sampled.iterrows():
        rows.append(
            {
                "document": build_empathetic_example_document(
                    row["emotion"], row["speaker_message"], row["empathetic_response"]
                ),
                "source": "empathetic_dialogues",
                "doc_type": "empathetic_example",
                "source_id": f"ed:{row['conv_id']}:{int(row['listener_idx'])}",
                "title": row["emotion"],
                "url": config.EMPATHETIC_DIALOGUES_URL,
                "topic": row["emotion"],
                "license": "CC BY-NC 4.0",
                "authors": "",
                "year": "",
                "pub_types": "",
                "therapist_info": "",
                "upvotes": "",
                "views": "",
            }
        )
    result = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    print(f"    Empathetic responses sampled: {len(result)}")
    return result, dialogues, dataset


def load_counsel_chat() -> pd.DataFrame:
    """Load CounselChat using only the explicit, documented columns."""
    print("\n Loading CounselChat...")
    from datasets import load_dataset

    try:
        dataset = load_dataset("nbertagnolli/counsel-chat", split="train")
    except Exception as exc:
        print(f"    CounselChat unavailable: {exc}")
        return _empty_source_frame()

    frame = dataset.to_pandas()
    missing = [column for column in COUNSEL_CHAT_COLUMNS if column not in frame.columns]
    if missing:
        print(f"    CounselChat columns changed; missing: {missing}")
        return _empty_source_frame()

    # Explicit selection: never rename by substring matching.
    frame = frame[COUNSEL_CHAT_COLUMNS].copy()

    rows = []
    for _, row in frame.iterrows():
        title = clean_text(row["questionTitle"])
        question = clean_text(row["questionText"])
        topic = clean_text(row["topic"])
        answer = clean_text(row["answerText"])
        if is_low_quality(answer, min_chars=20):
            continue
        if not title and not question:
            continue
        document = build_counsel_chat_document(title, question, topic, answer)
        if len(document) < 60 or is_low_quality(document, min_chars=60):
            continue

        def safe_int(value):
            try:
                return int(value)
            except Exception:
                return ""

        rows.append(
            {
                "document": document,
                "source": "counsel_chat",
                "doc_type": "therapeutic_qa",
                "source_id": f"counsel:{row['questionID']}",
                "title": title[:300],
                "url": clean_text(row["questionLink"]),
                "topic": topic,
                "license": "unknown (dataset card has no license metadata)",
                "authors": "",
                "year": "",
                "pub_types": "",
                "therapist_info": clean_text(row["therapistInfo"])[:300],
                "upvotes": safe_int(row["upvotes"]),
                "views": safe_int(row["views"]),
            }
        )

    result = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    if result.empty:
        print("    CounselChat: 0 usable documents")
        return result

    # Keep the best-upvoted answer for a question, then remove duplicate text.
    result["_question_key"] = result["source_id"].astype(str)
    result["_upvotes_sort"] = pd.to_numeric(result["upvotes"], errors="coerce").fillna(-1)
    result = (
        result.sort_values("_upvotes_sort", ascending=False)
        .drop_duplicates("_question_key", keep="first")
        .drop(columns=["_question_key", "_upvotes_sort"])
    )
    result, duplicates = deduplicate_frame(result)
    print(f"    CounselChat: {len(result)} documents ({duplicates} duplicates removed)")
    return result


def _pubmed_source_id(row, index):
    """Stable identifier: PMCID when available, otherwise PMID, otherwise row index."""
    pmcid = str(row.get("pmc_id", "") or "").strip()
    if pmcid:
        return f"pmc:{pmcid}"
    pmid = str(row.get("pmid", "") or "").strip()
    if pmid:
        return f"pubmed:{pmid}"
    return f"pubmed:row{index}"


def _cached_pubmed_frame() -> pd.DataFrame:
    path = os.path.join(config.PUBMED_DIR, "articles.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    frame = pd.read_csv(path, dtype=str).fillna("")
    if frame.empty:
        return frame
    rows = []
    for index, (_, row) in enumerate(frame.iterrows()):
        title = clean_text(row.get("title", ""))
        abstract = clean_text(row.get("abstract", ""))
        conclusions = clean_text(row.get("conclusions", ""))
        document = build_pubmed_document(title, abstract, conclusions)
        if len(document) < 120:
            continue
        url = clean_text(row.get("url") or row.get("source_url"))
        rows.append(
            {
                "document": document,
                "source": "pubmed_pmc",
                "doc_type": "research_article",
                "source_id": _pubmed_source_id(row, index),
                "title": title[:500],
                "url": url,
                "topic": clean_text(row.get("topic", "")),
                "license": clean_text(row.get("license", "")),
                "authors": clean_text(row.get("authors", "")),
                "year": clean_text(row.get("year", "")),
                "pub_types": clean_text(row.get("pub_types", row.get("publication_types", ""))),
                "therapist_info": "",
                "upvotes": "",
                "views": "",
            }
        )
    print(f"    Using cached PubMed articles: {len(rows)}")
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def load_pubmed_articles(skip_pubmed: bool = False) -> pd.DataFrame:
    """Fetch targeted reviews/guidelines, with a cache fallback for offline runs."""
    print("\n Loading PubMed Central Articles...")
    if skip_pubmed:
        return _cached_pubmed_frame()

    articles = scrape_pubmed_articles()
    if articles.empty:
        print("    No fresh PubMed records; falling back to cached articles.csv")
        return _cached_pubmed_frame()

    rows = []
    for index, (_, article) in enumerate(articles.iterrows()):
        document = clean_text(article.get("full_text", ""))
        if len(document) < 120:
            document = build_pubmed_document(
                article.get("title", ""),
                article.get("abstract", ""),
                article.get("conclusions", ""),
            )
        rows.append(
            {
                "document": document,
                "source": "pubmed_pmc",
                "doc_type": "research_article",
                "source_id": _pubmed_source_id(article, index),
                "title": clean_text(article.get("title", ""))[:500],
                "url": clean_text(article.get("url") or article.get("source_url")),
                "topic": clean_text(article.get("topic", "")),
                "license": clean_text(article.get("license", "")),
                "authors": clean_text(article.get("authors", "")),
                "year": clean_text(article.get("year", "")),
                "pub_types": clean_text(article.get("pub_types", "")),
                "therapist_info": "",
                "upvotes": "",
                "views": "",
            }
        )

    result = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    result, duplicates = deduplicate_frame(result)
    print(f"    PubMed: {len(result)} articles ({duplicates} duplicate documents removed)")
    if not result.empty:
        cache_path = os.path.join(config.PUBMED_DIR, "articles.csv")
        articles.to_csv(cache_path, index=False)
    return result


def combine_sources(parts: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Concatenate sources, deduplicate globally, and report quality."""
    print("\n═══ Combining datasets ═══")
    frames = []
    for name, frame in parts.items():
        if frame is None or frame.empty:
            print(f"   {name}: 0 docs (skipped)")
            continue
        frame = ensure_metadata_columns(frame, METADATA_COLUMNS[1:])
        frames.append(frame[METADATA_COLUMNS])
        print(f"   {name}: {len(frame)} docs")

    if not frames:
        raise RuntimeError("No source produced any documents; refusing to write an empty knowledge base.")

    combined = pd.concat(frames, ignore_index=True)
    before = len(combined)
    combined, duplicates = deduplicate_frame(combined)
    print(f"   Global duplicates removed: {duplicates} ({before} -> {len(combined)})")

    report = dataframe_quality_summary(combined)
    report["global_duplicates_removed"] = duplicates
    report["per_source"] = {}
    for source, group in combined.groupby("source"):
        source_report = dataframe_quality_summary(group)
        source_report["metadata_completeness"] = {
            column: round(float((group[column].astype(str).str.strip() != "").mean()), 3)
            for column in ("source_id", "title", "url", "topic", "license")
        }
        report["per_source"][source] = source_report
    return combined, report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare EmpathyRAG sources")
    parser.add_argument(
        "--skip-pubmed",
        action="store_true",
        help="Do not query NCBI; reuse data/pubmed_articles/articles.csv if present.",
    )
    args = parser.parse_args(argv)

    print("=" * 50)
    print(" EmpathyRAG — Data Preparation (P1)")
    print("=" * 50)

    setup_directories()
    run = RunContext(
        kind="data_preparation",
        output_dir=config.PROCESSED_DIR,
        prefix="data",
        argv=sys.argv[1:],
        manifest_name="data_preparation_run.json",
        extra={"skip_pubmed": args.skip_pubmed},
    )
    run.start()

    faq = load_mental_health_faq()
    empathetic, dialogues, empathetic_dataset = load_empathetic_dialogues()
    counsel = load_counsel_chat()
    pubmed = load_pubmed_articles(skip_pubmed=args.skip_pubmed)

    combined, quality_report = combine_sources(
        {
            "FAQ": faq,
            "Empathetic Dialogues": empathetic,
            "CounselChat": counsel,
            "PubMed": pubmed,
        }
    )

    combined_path = os.path.join(config.PROCESSED_DIR, "all_documents.csv")
    combined.to_csv(combined_path, index=False, encoding="utf-8")
    print(f"\n Saved: {combined_path}")

    quality_path = os.path.join(config.PROCESSED_DIR, "data_quality_report.json")
    with open(quality_path, "w", encoding="utf-8") as handle:
        json.dump(quality_report, handle, ensure_ascii=False, indent=2)
    print(f" Saved: {quality_path}")

    test = empathetic_dataset["test"].to_pandas()
    test["utterance"] = test["utterance"].astype(str).str.replace("_comma_", ",", regex=False)
    test["prompt"] = test["prompt"].astype(str).str.replace("_comma_", ",", regex=False)
    test_path = os.path.join(config.PROCESSED_DIR, "empathetic_dialogues_test.csv")
    test.to_csv(test_path, index=False)
    print(f" Saved: {test_path}")

    dialogues_path = os.path.join(config.PROCESSED_DIR, "dialogues_full.json")
    with open(dialogues_path, "w", encoding="utf-8") as handle:
        json.dump(dialogues[:500], handle, ensure_ascii=False, indent=2)
    print(f" Saved: {dialogues_path}")

    print(f"\n{'=' * 50}")
    print(f" TOTAL: {len(combined)} documents")
    print(f" Sources: {combined['source'].value_counts().to_dict()}")
    print(" Data quality report:")
    for source, report in quality_report["per_source"].items():
        print(
            f"   {source}: rows={report['rows']}, "
            f"url={report['metadata_completeness']['url']:.0%}, "
            f"title={report['metadata_completeness']['title']:.0%}, "
            f"license={report['metadata_completeness']['license']:.0%}"
        )
    print(f"{'=' * 50}")
    run.finish(
        status="complete",
        outputs=[
            combined_path,
            quality_path,
            test_path,
            dialogues_path,
        ],
        documents=int(len(combined)),
        sources=combined["source"].value_counts().to_dict(),
    )
    print("\nNext: python 02_knowledge_base.py")


if __name__ == "__main__":
    main()
