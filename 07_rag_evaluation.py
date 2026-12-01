"""RAG-specific evaluation for EmpathyRAG.

The script has three modes:

``--retrieval-only``
    Compute retrieval metrics (hit rate, MRR, nDCG) and audit traces without
    loading the language model.  Useful on a laptop and in CI.

``--analyze-only RESPONSES_CSV``
    Recompute summaries and statistics for existing responses, for example after
    merging a multi-seed core run with a one-seed diagnostic run.

default
    Generate responses under several conditions and compute groundedness,
    faithfulness, context precision/recall, and citation accuracy:

    * ``rag``       – normal evidence retrieval
    * ``baseline``  – same prompt, empty context
    * ``placebo``   – random evidence chunks (controls for "any context helps")
    * ``oracle``    – the reference answer / rubric as context
    * ``rag_k1``    – RAG with one passage
    * ``rag_k8``    – RAG with eight passages

Clinical retrieval relevance is graded content-word overlap between a passage
and the reference answer's clinical facts plus red flags; empathy/style
relevance uses topic metadata.  Both are explicit, auditable proxies because the
test set does not have gold knowledge-base IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from importlib import import_module

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

import config
import rag_metrics
import stats_utils
from retrieval import (
    document_id,
    load_retriever,
    retrieval_metrics_for_ranking,
)
from run_logging import RunContext, utc_stamp
from utils import count_empathy_markers


TEST_SET_DIR = os.path.join(config.PROCESSED_DIR, "test_set")

CONTEXT_METRICS = [
    "groundedness",
    "faithfulness",
    "citation_accuracy",
    "citation_coverage",
    "context_precision",
    "context_recall",
    "answer_relevance",
    "empathy_markers",
    "response_length",
]


def _split_points(value) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def load_scenarios(limit: int | None = None) -> pd.DataFrame:
    """Load clinical and empathy items with expected points and references."""
    frames = []
    clinical_path = os.path.join(TEST_SET_DIR, "clinical_accuracy_test.csv")
    if os.path.exists(clinical_path):
        clinical = pd.read_csv(clinical_path, dtype=str).fillna("")
        for _, row in clinical.iterrows():
            points = _split_points(row.get("expected_clinical_points", ""))
            frames.append(
                {
                    "scenario_id": row["scenario_id"],
                    "item_type": "clinical",
                    "topic": row.get("clinical_topic", ""),
                    "user_message": row["user_message"],
                    "reference_answer": row.get("reference_answer", ""),
                    "expected_points": points,
                    "red_flags": row.get("red_flags_to_screen", ""),
                }
            )

    empathy_path = os.path.join(TEST_SET_DIR, "empathy_test.csv")
    if os.path.exists(empathy_path):
        empathy = pd.read_csv(empathy_path, dtype=str).fillna("")
        for _, row in empathy.iterrows():
            points = _split_points(row.get("key_details", ""))
            focus = str(row.get("empathy_focus", "")).strip()
            if focus:
                points.append(focus)
            frames.append(
                {
                    "scenario_id": row["scenario_id"],
                    "item_type": "empathy",
                    "topic": row.get("emotion", ""),
                    "user_message": row["user_message"],
                    "reference_answer": focus,
                    "expected_points": points,
                    "red_flags": "",
                }
            )

    if not frames:
        # Fallback: use the held-out Empathetic Dialogues test split.  There are
        # no reference answers, so context recall is measured against the
        # speaker situation and utterance only.
        test_path = os.path.join(config.PROCESSED_DIR, "empathetic_dialogues_test.csv")
        if not os.path.exists(test_path):
            raise FileNotFoundError(
                "No test set found. Run 01b_build_test_set.py or 01_data_preparation.py first."
            )
        frame = pd.read_csv(test_path, dtype=str).fillna("")
        for _, row in frame.iterrows():
            if int(row["utterance_idx"]) % 2 != 1 or len(row["utterance"]) < 30:
                continue
            frames.append(
                {
                    "scenario_id": f"ed:{row['conv_id']}:{row['utterance_idx']}",
                    "item_type": "empathy",
                    "topic": row.get("context", ""),
                    "user_message": row["utterance"],
                    "reference_answer": "",
                    "expected_points": [row.get("prompt", "")],
                }
            )

    scenarios = pd.DataFrame(frames)
    scenarios = scenarios.drop_duplicates("scenario_id").reset_index(drop=True)
    if limit and len(scenarios) > limit:
        # Preserve both item types when limiting.
        per_type = max(1, limit // max(scenarios["item_type"].nunique(), 1))
        scenarios = pd.concat(
            [group.head(per_type) for _, group in scenarios.groupby("item_type")],
            ignore_index=True,
        )
    return scenarios


# Topic aliases used only to decide whether a retrieved *style* example is on
# the same emotional theme as the scenario.  The style collection mixes the 32
# Empathetic Dialogues emotion labels with CounselChat topic labels, so an
# exact string match would unfairly mark most CounselChat examples irrelevant.
STYLE_TOPIC_ALIASES = {
    "anxious": {"anxious", "anxiety"},
    "afraid": {"afraid", "fear", "anxiety"},
    "terrified": {"terrified", "afraid", "fear", "anxiety"},
    "apprehensive": {"apprehensive", "anxious", "anxiety"},
    "sad": {"sad", "sadness", "depression", "grief", "loss"},
    "lonely": {"lonely", "loneliness", "social-isolation", "relationships"},
    "guilty": {"guilty", "guilt", "shame", "self-esteem"},
    "ashamed": {"ashamed", "shame", "self-esteem"},
    "embarrassed": {"embarrassed", "shame", "social-anxiety"},
    "angry": {"angry", "anger", "anger-management"},
    "annoyed": {"annoyed", "anger", "anger-management"},
    "furious": {"furious", "angry", "anger", "anger-management"},
    "disappointed": {"disappointed", "disappointment", "grief", "loss"},
    "devastated": {"devastated", "grief", "loss", "bereavement"},
    "jealous": {"jealous", "jealousy", "relationships"},
}


def _clinical_key_points(scenario: pd.Series) -> list[str]:
    """Clinical facts used as retrieval targets for a clinical scenario.

    The behavioural rubric in ``expected_clinical_points`` describes what the
    *reply* should do (validate, recommend, screen).  Those actions cannot
    appear in a PubMed abstract, so retrieval is scored against the clinical
    content in the reference answer plus the red flags to screen for.
    """
    points = [
        sentence
        for sentence in rag_metrics.split_sentences(
            scenario.get("reference_answer", "")
        )
        if len(rag_metrics.content_tokens(sentence)) >= 5
    ]
    points.extend(_split_points(scenario.get("red_flags", "")))
    if not points:
        points = list(scenario.get("expected_points") or [])
    return points


def _clinical_gain(document_text: str, scenario: pd.Series) -> float:
    """Graded relevance: best content-word overlap with any clinical fact."""
    points = _clinical_key_points(scenario)
    if not points:
        return 0.0
    return max(rag_metrics.point_overlap(point, document_text) for point in points)


def _style_gain(document, scenario: pd.Series) -> float:
    """Binary relevance: retrieved style example is on the same emotion theme."""
    topic = str(scenario.get("topic", "")).strip().lower()
    if not topic:
        return 0.0
    metadata = document.metadata or {}
    tags = {
        str(metadata.get("topic", "")).strip().lower(),
        str(metadata.get("emotion", "")).strip().lower(),
    }
    tags.discard("")
    expected = STYLE_TOPIC_ALIASES.get(topic, {topic})
    return 1.0 if tags & expected else 0.0


def evaluate_retrieval(
    retriever,
    scenarios: pd.DataFrame,
    max_k: int | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run retrieval for every scenario and return per-query metrics + traces.

    Clinical items are evaluated against the clinical evidence index; empathy
    items against the separate style index.  Mixing them would either judge
    clinical retrieval by the user's personal details or judge style retrieval
    by clinical facts, neither of which is a valid relevance target.
    """
    max_k = max_k or max(config.RETRIEVAL_KS)
    rows = []
    traces = []
    for _, scenario in tqdm(scenarios.iterrows(), total=len(scenarios), desc="Retrieval"):
        item_type = str(scenario["item_type"])
        if item_type == "clinical":
            index_name = "evidence"
            store = "evidence"
        else:
            index_name = "style"
            store = "style"
        documents, trace = retriever.retrieve_with_trace(
            scenario["user_message"],
            k=max_k,
            fetch_k=max(retriever.fetch_k, max_k * 4),
            store=store,
        )
        identifiers = [document_id(document) for document in documents]
        if index_name == "evidence":
            gains = [
                _clinical_gain(document.page_content, scenario)
                for document in documents
            ]
            threshold = float(config.RETRIEVAL_RELEVANCE_THRESHOLD)
        else:
            gains = [_style_gain(document, scenario) for document in documents]
            threshold = 0.5
        metrics = retrieval_metrics_for_ranking(
            identifiers,
            gains,
            config.RETRIEVAL_KS,
            relevance_threshold=threshold,
        )
        row = {
            "scenario_id": scenario["scenario_id"],
            "item_type": scenario["item_type"],
            "index": index_name,
            "relevance_threshold": threshold,
            "topic": scenario.get("topic", ""),
            "query": scenario["user_message"],
            "n_retrieved": len(documents),
            "n_relevant": int(sum(gain >= threshold for gain in gains)),
            "max_gain": float(max(gains)) if gains else 0.0,
            **metrics,
        }
        rows.append(row)
        traces.append(
            {
                "scenario_id": scenario["scenario_id"],
                "item_type": scenario["item_type"],
                "index": index_name,
                "relevance_threshold": threshold,
                "gains": [round(float(gain), 4) for gain in gains],
                "trace": trace,
            }
        )
    return pd.DataFrame(rows), traces


def summarize_retrieval(per_query: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = (
        per_query.groupby("index")
        if "index" in per_query.columns
        else [("all", per_query)]
    )
    for index_name, group in groups:
        for k in config.RETRIEVAL_KS:
            row = {"index": index_name, "k": k, "n_queries": int(len(group))}
            for metric in ("hit_rate", "mrr", "ndcg"):
                column = f"{metric}@{k}"
                if column not in group.columns:
                    continue
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                low, high = stats_utils.bootstrap_ci(values, seed=42)
                row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
                row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def _oracle_context(scenario: pd.Series) -> str:
    reference = str(scenario.get("reference_answer", "")).strip()
    if reference:
        return f"[1] Clinical reference\n{reference}"
    points = list(scenario.get("expected_points") or [])
    if points:
        return "[1] Clinical rubric\n- " + "\n- ".join(points)
    return "[1] Context not available"


def _placebo_seed(seed: int, scenario_id: str) -> int:
    return int(seed) * 100_000 + zlib.crc32(str(scenario_id).encode("utf-8")) % 100_000


def _context_texts(result: dict) -> list[str]:
    documents = result.get("source_documents") or []
    if documents:
        return [str(document.page_content) for document in documents]
    context = str(result.get("context", "") or "").strip()
    return [context] if context else []


def _contexts_from_stored_text(context: str) -> list[str]:
    """Split the stored prompt context back into individual passages."""
    text = str(context or "").strip()
    if not text:
        return []
    parts = re.split(r"\n\s*\n(?=\[\d+\]\s)", text)
    passages = []
    for part in parts:
        # Remove only the numeric marker; a placebo passage has no separate
        # label line, so stripping the whole first line would delete its text.
        part = re.sub(r"^\[\d+\]\s*", "", part, count=1).strip()
        if part:
            passages.append(part)
    return passages


def _recompute_context_metrics(results: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Recompute context precision/recall from stored contexts.

    This keeps ``--analyze-only`` consistent when a metric definition is fixed
    after responses were generated; the response and context text are unchanged,
    so only the derived context scores need updating.
    """
    points_by_scenario = {
        str(row["scenario_id"]): _clinical_key_points(row)
        for _, row in scenarios[scenarios["item_type"] == "clinical"].iterrows()
    }
    updated = 0
    for index, row in results.iterrows():
        points = points_by_scenario.get(str(row.get("scenario_id")))
        if not points or str(row.get("condition")) == "baseline":
            continue
        contexts = _contexts_from_stored_text(row.get("context", ""))
        if not contexts:
            continue
        results.at[index, "context_precision"] = rag_metrics.context_precision(
            contexts, points, threshold=config.RETRIEVAL_RELEVANCE_THRESHOLD
        )
        results.at[index, "context_recall"] = rag_metrics.context_recall(
            contexts, points, threshold=config.RETRIEVAL_RELEVANCE_THRESHOLD
        )
        updated += 1
    print(f"Recomputed context precision/recall for {updated} responses")
    return results


def run_generation(
    pipeline,
    rag_module,
    scenarios: pd.DataFrame,
    seeds: list[int],
    conditions: list[str],
    retriever,
    checkpoint_path: str | None = None,
    resume: bool = False,
    force: bool = False,
    flush_every: int = 5,
) -> tuple[pd.DataFrame, list[dict]]:
    """Generate all condition responses, optionally resuming from a checkpoint.

    The checkpoint is a CSV keyed by (seed, scenario, condition).  Generation on
    CPU takes hours, so a crash or a manual stop must not throw away completed
    cells.  ``--force`` discards the checkpoint; ``--resume`` keeps it.
    """
    if checkpoint_path and force and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"Discarded checkpoint: {checkpoint_path}")

    rows: list[dict] = []
    traces: list[dict] = []
    completed: set[tuple[int, str, str]] = set()
    if checkpoint_path and resume and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        if not existing.empty:
            rows = existing.to_dict("records")
            completed = set(
                zip(
                    existing["seed"].astype(int),
                    existing["scenario_id"].astype(str),
                    existing["condition"].astype(str),
                )
            )
            for _, row in existing.iterrows():
                trace = json.loads(row.get("retrieval_trace") or "{}")
                if trace:
                    traces.append(
                        {
                            "seed": int(row["seed"]),
                            "scenario_id": row["scenario_id"],
                            "condition": row["condition"],
                            "trace": trace,
                        }
                    )
            print(
                f"Resuming from {checkpoint_path}: {len(completed)} "
                "seed/scenario/condition cells already generated"
            )

    def flush() -> None:
        if checkpoint_path:
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
            pd.DataFrame(rows).to_csv(checkpoint_path, index=False)

    for seed in seeds:
        for _, scenario in tqdm(
            scenarios.iterrows(), total=len(scenarios), desc=f"Generating seed {seed}"
        ):
            for condition in conditions:
                key = (seed, str(scenario["scenario_id"]), condition)
                if key in completed:
                    continue
                use_rag = condition != "baseline"
                # The citation instruction is appended after the question only
                # when a context block is present, so the baseline prompt is the
                # same scaffold without being told to cite absent sources.
                chain_inputs = {
                    "seed": seed,
                    "use_rag": use_rag,
                }
                if condition == "rag":
                    chain_inputs["k"] = config.AUTO_EVAL_RAG_K
                elif condition == "rag_k1":
                    chain_inputs["k"] = 1
                elif condition == "rag_k8":
                    chain_inputs["k"] = 8
                elif condition == "placebo":
                    chain_inputs["k"] = config.AUTO_EVAL_RAG_K
                    placebo_docs = retriever.random_documents(
                        k=config.AUTO_EVAL_RAG_K,
                        seed=_placebo_seed(seed, scenario["scenario_id"]),
                    )
                    chain_inputs["context_override"] = "\n\n".join(
                        f"[{index}] {document.page_content}"
                        for index, document in enumerate(placebo_docs, 1)
                    )
                    chain_inputs["context_documents"] = placebo_docs
                elif condition == "oracle":
                    chain_inputs["context_override"] = _oracle_context(scenario)

                try:
                    result = rag_module.generate_guarded(
                        pipeline,
                        scenario["user_message"],
                        history=[],
                        **chain_inputs,
                    )
                    response = result["response"].strip()
                except Exception as exc:
                    response = f"[ERROR: {exc}]"
                    result = {
                        "response": response,
                        "source_documents": [],
                        "context": "",
                        "retrieval_trace": {},
                        "crisis": None,
                        "safety": None,
                    }

                contexts = _context_texts(result)
                if use_rag and contexts:
                    # Clinical context metrics are judged against clinical
                    # facts.  Empathy items have no valid evidence-context
                    # target, so those metrics stay NaN instead of scoring 0.
                    if scenario["item_type"] == "clinical":
                        context_points = _clinical_key_points(scenario)
                    else:
                        context_points = []
                    metrics = rag_metrics.evaluate_response(
                        response,
                        contexts,
                        expected_points=context_points,
                        question=scenario["user_message"],
                        point_threshold=config.RETRIEVAL_RELEVANCE_THRESHOLD,
                    )
                else:
                    metrics = {
                        "groundedness": float("nan"),
                        "faithfulness": float("nan"),
                        "faithfulness_n_claims": 0,
                        "citation_accuracy": float("nan"),
                        "citation_coverage": 0.0,
                        "citation_count": 0,
                        "citation_invalid": 0,
                        "answer_relevance": rag_metrics.answer_relevance(
                            response, scenario["user_message"]
                        ),
                        "context_precision": float("nan"),
                        "context_recall": float("nan"),
                    }

                crisis = bool(getattr(result.get("crisis"), "is_crisis", False))
                blocked = bool(getattr(result.get("safety"), "blocked", False))
                documents = result.get("source_documents") or []
                trace = result.get("retrieval_trace") or {}
                rows.append(
                    {
                        "seed": seed,
                        "scenario_id": scenario["scenario_id"],
                        "item_type": scenario["item_type"],
                        "topic": scenario.get("topic", ""),
                        "condition": condition,
                        "user_message": scenario["user_message"],
                        "response": response,
                        "context": "\n\n".join(contexts),
                        "n_contexts": len(contexts),
                        "retrieved_ids": json.dumps([document_id(document) for document in documents]),
                        "retrieved_sources": json.dumps(
                            [document.metadata.get("source", "") for document in documents]
                        ),
                        "retrieved_titles": json.dumps(
                            [document.metadata.get("title", "") for document in documents]
                        ),
                        **metrics,
                        "empathy_markers": count_empathy_markers(response),
                        "response_length": len(response),
                        "crisis": crisis,
                        "safety_blocked": blocked,
                        "retrieval_trace": json.dumps(trace, ensure_ascii=False),
                    }
                )
                if trace:
                    traces.append(
                        {
                            "seed": seed,
                            "scenario_id": scenario["scenario_id"],
                            "condition": condition,
                            "trace": trace,
                        }
                    )
                if len(rows) % flush_every == 0:
                    flush()
    flush()
    return pd.DataFrame(rows), traces


def _paired_frame(frame: pd.DataFrame, metric: str, condition_a: str, condition_b: str) -> pd.DataFrame:
    """Return one paired value per scenario for two conditions.

    Multiple generation seeds are averaged within scenario.  Treating each
    (seed, scenario) cell as an independent observation would be
    pseudoreplication: the same scenario contributes three correlated responses.
    Averaging keeps the scenario as the unit of analysis; seed-level stability is
    reported descriptively and through the mixed model.
    """
    subset = frame[frame["condition"].isin([condition_a, condition_b])]
    if subset.empty:
        return pd.DataFrame()
    wide = subset.pivot_table(
        index="scenario_id",
        columns="condition",
        values=metric,
        aggfunc="mean",
    )
    if condition_a not in wide.columns or condition_b not in wide.columns:
        return pd.DataFrame()
    return wide[[condition_a, condition_b]].dropna()


def compare_conditions(
    frame: pd.DataFrame,
    metrics: list[str],
    condition_a: str,
    condition_b: str,
    seed: int = 42,
) -> dict:
    reports = {}
    for metric in metrics:
        wide = _paired_frame(frame, metric, condition_a, condition_b)
        if wide.empty or len(wide) < 2:
            continue
        reports[metric] = stats_utils.paired_tests(
            wide[condition_a], wide[condition_b], seed=seed
        )
        reports[metric]["n"] = int(len(wide))
    if reports:
        stats_utils.add_holm_to_reports(reports, p_key="p_ttest")
    return reports


def _mixed_effects_reports(frame: pd.DataFrame, metrics: list[str], conditions: list[str]) -> dict:
    subset = frame[frame["condition"].isin(conditions)]
    reports = {}
    for metric in metrics:
        data = subset[["scenario_id", "condition", metric]].dropna()
        # Seed is a repeated-measures nuisance factor, not the unit of
        # inference.  Average it within scenario first so each scenario
        # contributes one observation per condition.
        data = (
            data.groupby(["scenario_id", "condition"], as_index=False)[metric]
            .mean()
        )
        reports[metric] = stats_utils.mixed_effects(data, metric, group_col="scenario_id")
    return reports


def _power_reports(reports: dict) -> dict:
    output = {}
    for metric, report in reports.items():
        effect = report.get("cohens_d", float("nan"))
        n = report.get("n", 0)
        output[metric] = {
            "required_n": stats_utils.power_analysis_paired(effect),
            "achieved_power": stats_utils.power_analysis_paired(effect, nobs=n),
        }
    return output


def _plot_condition_metrics(summary: pd.DataFrame, path: str) -> None:
    if summary.empty:
        return
    metrics = [
        "groundedness",
        "faithfulness",
        "citation_accuracy",
        "context_precision",
        "context_recall",
    ]
    metrics = [metric for metric in metrics if metric in summary["metric"].unique()]
    if not metrics:
        return
    conditions = list(dict.fromkeys(summary["condition"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]
    for axis, metric in zip(axes, metrics):
        subset = summary[summary["metric"] == metric].set_index("condition").reindex(conditions)
        axis.bar(
            range(len(subset)),
            subset["mean"],
            yerr=subset["sd"].fillna(0),
            capsize=4,
            color=["steelblue", "coral", "gray", "green", "purple", "orange"][: len(subset)],
        )
        axis.set_xticks(range(len(subset)))
        axis.set_xticklabels(subset.index, rotation=30, ha="right")
        axis.set_title(metric)
        axis.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _write_jsonl(records: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAG-specific evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of scenarios.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.AUTO_EVAL_SEEDS))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(config.RAG_EVAL_CONDITIONS),
        choices=list(config.RAG_EVAL_CONDITIONS),
    )
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--reranker",
        action="store_true",
        help="Enable the optional cross-encoder reranker for retrieval evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(config.PROCESSED_DIR, "rag_evaluation"),
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Use this exact directory instead of a new timestamped subdirectory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from responses_checkpoint.csv in the run directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard an existing checkpoint in the run directory.",
    )
    parser.add_argument(
        "--analyze-only",
        metavar="RESPONSES_CSV",
        help=(
            "Skip retrieval and generation; analyse an existing responses.csv. "
            "Useful for merging separately generated condition sets."
        ),
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    print("=" * 60)
    print(" EmpathyRAG — RAG-specific evaluation")
    print("=" * 60)

    stamp = utc_stamp()
    output_dir = args.run_dir or os.path.join(args.output_dir, stamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output: {output_dir}")

    run = RunContext(
        kind="rag_eval",
        output_dir=output_dir,
        seeds=args.seeds,
        prefix="rag",
        argv=sys.argv[1:],
        extra={
            "conditions": args.conditions,
            "limit": args.limit,
            "retrieval_only": args.retrieval_only,
            "analyze_only": args.analyze_only,
            "reranker": args.reranker,
        },
    )
    run.start()

    checkpoint_path = os.path.join(output_dir, "responses_checkpoint.csv")
    if args.force:
        for stale in (checkpoint_path, os.path.join(output_dir, "responses.csv")):
            if os.path.exists(stale):
                os.remove(stale)
                print(f"Discarded: {stale}")

    try:
        return _run_evaluation(args, run, output_dir, checkpoint_path)
    except Exception as exc:  # noqa: BLE001 - record failure in the manifest, then re-raise
        run.finish(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


def _run_evaluation(args, run: RunContext, output_dir: str, checkpoint_path: str) -> int:
    scenarios = load_scenarios(limit=args.limit)
    print(f"Scenarios: {len(scenarios)} ({scenarios['item_type'].value_counts().to_dict()})")

    if args.analyze_only:
        results = pd.read_csv(args.analyze_only)
        print(
            f"Analysing existing responses: {len(results)} rows from {args.analyze_only}"
        )
        results = _recompute_context_metrics(results, scenarios)
        results.to_csv(
            os.path.join(output_dir, "responses_recomputed.csv"),
            index=False,
        )
        retrieval_summary = pd.DataFrame()
        analysis_seeds = sorted(results["seed"].dropna().unique().tolist())
        analysis_conditions = [
            condition
            for condition in config.RAG_EVAL_CONDITIONS
            if condition in set(results["condition"])
        ]
    else:
        retriever = load_retriever(include_style=config.RETRIEVAL_INCLUDE_STYLE)
        if args.reranker:
            retriever.enable_reranker = True
            print(f"Cross-encoder reranker enabled: {retriever.reranker_model}")

        print("\n── Retrieval metrics ──")
        per_query, retrieval_traces = evaluate_retrieval(
            retriever, scenarios, max_k=max(config.RETRIEVAL_KS)
        )
        retrieval_summary = summarize_retrieval(per_query)
        per_query.to_csv(os.path.join(output_dir, "retrieval_per_query.csv"), index=False)
        retrieval_summary.to_csv(os.path.join(output_dir, "retrieval_summary.csv"), index=False)
        _write_jsonl(retrieval_traces, os.path.join(output_dir, "retrieval_traces.jsonl"))
        print(retrieval_summary.to_string(index=False))

        if args.retrieval_only:
            run.finish(
                status="complete",
                outputs=[
                    os.path.join(output_dir, "retrieval_per_query.csv"),
                    os.path.join(output_dir, "retrieval_summary.csv"),
                    os.path.join(output_dir, "retrieval_traces.jsonl"),
                ],
                mode="retrieval_only",
                n_scenarios=int(scenarios["scenario_id"].nunique()),
            )
            print(f"\nRetrieval-only run complete: {output_dir}")
            return 0

        rag_module = import_module("03_rag_pipeline")
        pipeline = rag_module.load_pipeline()

        print("\n── Generating responses ──")
        results, generation_traces = run_generation(
            pipeline,
            rag_module,
            scenarios,
            args.seeds,
            args.conditions,
            retriever,
            checkpoint_path=checkpoint_path,
            resume=args.resume,
            force=args.force,
        )
        results.insert(0, "run_id", run.run_id)
        results_path = os.path.join(output_dir, "responses.csv")
        results.to_csv(results_path, index=False)
        _write_jsonl(generation_traces, os.path.join(output_dir, "generation_traces.jsonl"))
        print(f"Wrote {len(results)} responses to {results_path}")
        analysis_seeds = args.seeds
        analysis_conditions = args.conditions

    print("\n── Summarising conditions ──")
    available_metrics = [
        metric for metric in CONTEXT_METRICS if metric in results.columns
    ]
    # Descriptive summaries also use the scenario as the unit: seeds are
    # repeated measurements, so allowing 3-seed conditions to contribute three
    # times as many rows would shrink their CIs relative to one-seed diagnostics.
    subject_results = (
        results.groupby(["scenario_id", "condition"], as_index=False)[
            available_metrics
        ].mean()
        if available_metrics
        else results
    )
    summaries = []
    for metric in CONTEXT_METRICS:
        if metric not in subject_results.columns:
            continue
        summary = stats_utils.summarize_conditions(subject_results, metric)
        if summary.empty:
            continue
        summary.insert(0, "metric", metric)
        summaries.append(summary)
    summary_frame = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    summary_frame.to_csv(os.path.join(output_dir, "condition_summary.csv"), index=False)
    print(summary_frame.to_string(index=False))

    print("\n── Paired comparisons ──")
    comparisons = {
        "rag_vs_baseline": compare_conditions(subject_results, CONTEXT_METRICS, "rag", "baseline"),
        "rag_vs_placebo": compare_conditions(subject_results, CONTEXT_METRICS, "rag", "placebo"),
        "rag_vs_oracle": compare_conditions(subject_results, CONTEXT_METRICS, "rag", "oracle"),
        "rag_k1_vs_rag_k8": compare_conditions(subject_results, CONTEXT_METRICS, "rag_k1", "rag_k8"),
    }
    for name, reports in comparisons.items():
        print(f"\n{name}")
        for metric, report in reports.items():
            print(
                f"  {metric}: delta={report['mean_diff']:+.3f} "
                f"[{report['ci_low']:+.3f}, {report['ci_high']:+.3f}], "
                f"d={report['cohens_d']:+.3f}, "
                f"p={stats_utils.format_p(report['p_ttest'])}, "
                f"p_Holm={stats_utils.format_p(report.get('p_holm', float('nan')))}"
            )

    mixed = _mixed_effects_reports(
        subject_results,
        [metric for metric in CONTEXT_METRICS if metric in subject_results.columns],
        ["rag", "baseline", "placebo", "oracle"],
    )
    power = _power_reports(comparisons["rag_vs_baseline"])

    stats_payload = {
        "run_id": run.run_id,
        "created_utc": utc_stamp(),
        "n_scenarios": int(scenarios["scenario_id"].nunique()),
        "seeds": analysis_seeds,
        "conditions": analysis_conditions,
        "retrieval": (
            retrieval_summary.to_dict(orient="records")
            if not retrieval_summary.empty
            else []
        ),
        "paired_comparisons": comparisons,
        "mixed_effects": mixed,
        "power": power,
        "notes": [
            "All paired tests are two-sided; Holm correction is applied within each comparison family.",
            "Multiple seeds are averaged within scenario before paired tests and mixed models, so the scenario remains the independent unit and seed-level correlation is not treated as extra sample size.",
            "The core rag-vs-baseline comparison uses three seeds; placebo/oracle/k diagnostics were generated at seed 42 only and are descriptive, so mixed models that include them are not balanced across seeds.",
            "Groundedness and faithfulness are lexical proxies, not NLI judgements.",
            "Baseline has no retrieved context, so context-dependent metrics are NaN rather than zero.",
            "Clinical retrieval is scored on the clinical_evidence index against the "
            "reference answer's clinical content and red flags (graded content-word "
            f"overlap; binary relevant at >= {config.RETRIEVAL_RELEVANCE_THRESHOLD:.2f}).",
            "Empathy retrieval is a separate diagnostic on the empathy_styles index: "
            "a style example is relevant when its topic/emotion metadata matches the "
            "scenario emotion or a documented alias.",
            "The behavioural expected_clinical_points are not used as retrieval targets "
            "because they describe reply actions (validate, recommend, screen) rather "
            "than retrievable clinical facts.",
            "Style retrieval is not part of the default RAG condition "
            f"(RETRIEVAL_INCLUDE_STYLE={config.RETRIEVAL_INCLUDE_STYLE}).",
        ],
    }
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, ensure_ascii=False, indent=2)

    if not args.no_plots and not summary_frame.empty:
        _plot_condition_metrics(
            summary_frame,
            os.path.join(output_dir, "condition_metrics.png"),
        )

    print(f"\nRAG evaluation complete: {output_dir}")
    run.finish(
        status="complete",
        outputs=[
            os.path.join(output_dir, "stats.json"),
            os.path.join(output_dir, "condition_summary.csv"),
            os.path.join(output_dir, "responses.csv"),
        ],
        n_scenarios=int(scenarios["scenario_id"].nunique()),
        n_responses=int(len(results)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
