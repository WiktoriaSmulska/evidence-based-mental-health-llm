"""Automatic RAG-vs-baseline evaluation.

This is the multi-seed version of the original comparison.  It deliberately
keeps the automatic metrics supplementary: BERTScore, empathy-marker counts,
and response length are reported with effect sizes, 95% confidence intervals,
two-sided tests, Holm correction, a mixed-effects model, and a power/MDE
calculation.  The human-evaluation protocol remains the primary analysis.

Outputs (in ``data/processed`` by default):

* ``evaluation_results.csv``       – paired wide rows (one per seed/scenario)
* ``evaluation_results_long.csv``  – long rows for mixed-effects models
* ``evaluation_results_final.csv`` – compatibility copy of the wide rows
* ``evaluation_summary.csv``       – metric-level comparison table
* ``evaluation_stats.json``        – full statistical report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import import_module

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm.auto import tqdm

import config
import stats_utils
from run_logging import RunContext, utc_stamp
from utils import count_empathy_markers


NEGATIVE_EMOTIONS = [
    "anxious", "sad", "angry", "disappointed", "afraid",
    "lonely", "guilty", "embarrassed", "devastated", "annoyed",
    "ashamed", "furious", "apprehensive", "terrified", "jealous",
]

METRIC_PAIRS = {
    "bertscore": ("bertscore_rag", "bertscore_baseline"),
    "empathy_markers": ("empathy_rag", "empathy_baseline"),
    "response_length": ("rag_len", "base_len"),
}


def _normalize_text(value) -> str:
    return str(value or "").replace("_comma_", ",").strip()


def load_empathy_scenarios(seed: int, per_emotion: int) -> list[dict]:
    path = os.path.join(config.PROCESSED_DIR, "empathetic_dialogues_test.csv")
    if not os.path.exists(path):
        return []
    frame = pd.read_csv(path, dtype=str).fillna("")
    frame["utterance_idx"] = pd.to_numeric(frame["utterance_idx"], errors="coerce")
    frame = frame.dropna(subset=["utterance_idx"])
    frame["utterance_idx"] = frame["utterance_idx"].astype(int)
    frame["utterance"] = frame["utterance"].map(_normalize_text)
    frame["prompt"] = frame["prompt"].map(_normalize_text)
    frame = frame[
        (frame["utterance_idx"] % 2 == 1)
        & (frame["utterance"].str.len() > 30)
        & (frame["context"].isin(NEGATIVE_EMOTIONS))
    ]

    rows = []
    for emotion in NEGATIVE_EMOTIONS:
        subset = frame[frame["context"] == emotion]
        if subset.empty:
            continue
        sampled = subset.sample(min(per_emotion, len(subset)), random_state=seed)
        for _, row in sampled.iterrows():
            rows.append(
                {
                    "scenario_id": f"ed:{row['conv_id']}:{row['utterance_idx']}",
                    "item_type": "empathy",
                    "emotion": emotion,
                    "situation": row["prompt"],
                    "user_message": row["utterance"],
                    "reference_answer": "",
                    "expected_points": [],
                }
            )
    return rows


def load_clinical_scenarios() -> list[dict]:
    path = os.path.join(config.PROCESSED_DIR, "test_set", "clinical_accuracy_test.csv")
    if not os.path.exists(path):
        return []
    frame = pd.read_csv(path, dtype=str).fillna("")
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "scenario_id": row["scenario_id"],
                "item_type": "clinical",
                "emotion": row.get("clinical_topic", ""),
                "situation": row.get("situation", ""),
                "user_message": row["user_message"],
                "reference_answer": row.get("reference_answer", ""),
                "expected_points": [
                    part.strip()
                    for part in str(row.get("expected_clinical_points", "")).split(";")
                    if part.strip()
                ],
            }
        )
    return rows


def build_scenarios(
    seeds: list[int],
    per_emotion: int,
    max_scenarios: int,
    limit: int | None = None,
) -> pd.DataFrame:
    clinical = load_clinical_scenarios()
    frames = []
    for seed in seeds:
        empathy = load_empathy_scenarios(seed, per_emotion)
        rows = clinical + empathy
        frame = pd.DataFrame(rows).drop_duplicates("scenario_id")
        if max_scenarios and len(frame) > max_scenarios:
            # Keep all clinical items where possible, then sample empathy items.
            clinical_part = frame[frame["item_type"] == "clinical"]
            empathy_part = frame[frame["item_type"] == "empathy"]
            remaining = max(0, max_scenarios - len(clinical_part))
            if len(clinical_part) > max_scenarios:
                clinical_part = clinical_part.sample(max_scenarios, random_state=seed)
                empathy_part = empathy_part.iloc[0:0]
            elif len(empathy_part) > remaining:
                empathy_part = empathy_part.sample(remaining, random_state=seed)
            frame = pd.concat([clinical_part, empathy_part], ignore_index=True)
        frame["seed"] = seed
        frames.append(frame)

    if not frames:
        raise RuntimeError(
            "No evaluation scenarios found. Run 01_data_preparation.py and "
            "01b_build_test_set.py first."
        )
    scenarios = pd.concat(frames, ignore_index=True)
    scenarios = scenarios.drop_duplicates(["seed", "scenario_id"]).reset_index(drop=True)
    if limit:
        scenarios = pd.concat(
            [group.head(limit) for _, group in scenarios.groupby("seed")],
            ignore_index=True,
        )
    return scenarios


def generate_pairs(
    pipeline,
    rag_module,
    scenarios: pd.DataFrame,
    checkpoint_path: str | None = None,
    resume: bool = False,
    force: bool = False,
    flush_every: int = 5,
) -> pd.DataFrame:
    """Generate paired responses with an optional resumable checkpoint.

    The checkpoint is a CSV with one row per (seed, scenario).  It is rewritten
    every ``flush_every`` rows, so an interrupted CPU run does not lose hours of
    generation.  ``--resume`` continues from it; ``--force`` discards it.
    """
    if checkpoint_path and force and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"Discarded checkpoint: {checkpoint_path}")

    rows: list[dict] = []
    completed: set[tuple[int, str]] = set()
    if checkpoint_path and resume and os.path.exists(checkpoint_path):
        existing = pd.read_csv(checkpoint_path)
        if not existing.empty:
            rows = existing.to_dict("records")
            completed = set(
                zip(
                    existing["seed"].astype(int),
                    existing["scenario_id"].astype(str),
                )
            )
            print(
                f"Resuming from {checkpoint_path}: "
                f"{len(completed)} seed/scenario pairs already generated"
            )

    def flush() -> None:
        if checkpoint_path:
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
            pd.DataFrame(rows).to_csv(checkpoint_path, index=False)

    for index, (_, row) in enumerate(
        tqdm(scenarios.iterrows(), total=len(scenarios), desc="Generating")
    ):
        seed = int(row["seed"])
        key = (seed, str(row["scenario_id"]))
        if key in completed:
            continue
        message = row["user_message"]

        try:
            rag_result = rag_module.generate_guarded(
                pipeline,
                message,
                history=[],
                use_rag=True,
                k=config.AUTO_EVAL_RAG_K,
                seed=seed,
            )
            rag_response = rag_result["response"].strip()
            rag_sources = [
                document.metadata.get("source", "")
                for document in rag_result.get("source_documents", [])
            ]
            rag_trace = rag_result.get("retrieval_trace", {})
            rag_crisis = bool(getattr(rag_result.get("crisis"), "is_crisis", False))
            rag_blocked = bool(getattr(rag_result.get("safety"), "blocked", False))
        except Exception as exc:
            rag_response = f"[ERROR: {exc}]"
            rag_sources = []
            rag_trace = {}
            rag_crisis = False
            rag_blocked = False

        try:
            base_result = rag_module.generate_guarded(
                pipeline,
                message,
                history=[],
                use_rag=False,
                seed=seed,
            )
            base_response = base_result["response"].strip()
            base_crisis = bool(getattr(base_result.get("crisis"), "is_crisis", False))
            base_blocked = bool(getattr(base_result.get("safety"), "blocked", False))
        except Exception as exc:
            base_response = f"[ERROR: {exc}]"
            base_crisis = False
            base_blocked = False

        rows.append(
            {
                "seed": seed,
                "scenario_id": row["scenario_id"],
                "item_type": row["item_type"],
                "emotion": row["emotion"],
                "situation": row.get("situation", ""),
                "user_message": message,
                "rag_response": rag_response,
                "baseline_response": base_response,
                "rag_sources": json.dumps(rag_sources),
                "rag_retrieval_trace": json.dumps(rag_trace, ensure_ascii=False),
                "rag_crisis": rag_crisis,
                "baseline_crisis": base_crisis,
                "rag_filter_blocked": rag_blocked,
                "baseline_filter_blocked": base_blocked,
            }
        )
        if (index + 1) % flush_every == 0:
            flush()
        if (len(rows) % 10) == 0:
            time.sleep(0.2)
    flush()
    return pd.DataFrame(rows)


def add_metrics(frame: pd.DataFrame, compute_bertscore: bool = True) -> pd.DataFrame:
    frame = frame.copy()
    frame["rag_len"] = frame["rag_response"].str.len()
    frame["base_len"] = frame["baseline_response"].str.len()
    frame["empathy_rag"] = frame["rag_response"].apply(count_empathy_markers)
    frame["empathy_baseline"] = frame["baseline_response"].apply(count_empathy_markers)

    if compute_bertscore:
        try:
            from bert_score import score as bert_score_fn

            print(f"Computing BERTScore on {config.DEVICE} (this may take a while)...")
            _, _, rag_f1 = bert_score_fn(
                frame["rag_response"].tolist(),
                frame["user_message"].tolist(),
                lang="en",
                verbose=True,
                device=config.DEVICE,
            )
            _, _, base_f1 = bert_score_fn(
                frame["baseline_response"].tolist(),
                frame["user_message"].tolist(),
                lang="en",
                verbose=True,
                device=config.DEVICE,
            )
            frame["bertscore_rag"] = rag_f1.numpy()
            frame["bertscore_baseline"] = base_f1.numpy()
        except Exception as exc:
            print(f"BERTScore unavailable: {exc}")
            frame["bertscore_rag"] = np.nan
            frame["bertscore_baseline"] = np.nan
    else:
        frame["bertscore_rag"] = np.nan
        frame["bertscore_baseline"] = np.nan
    return frame


def to_long(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in frame.iterrows():
        for metric, (column_a, column_b) in METRIC_PAIRS.items():
            for condition, column in (("rag", column_a), ("baseline", column_b)):
                records.append(
                    {
                        "seed": row.get("seed", ""),
                        "scenario_id": row["scenario_id"],
                        "item_type": row.get("item_type", ""),
                        "emotion": row.get("emotion", ""),
                        "condition": condition,
                        "metric": metric,
                        "value": row.get(column, np.nan),
                    }
                )
    return pd.DataFrame(records)


def analyze(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    # Multiple seeds are repeated measurements of the same scenario.  Average
    # them before inference so a scenario is not counted as three independent
    # observations (pseudoreplication); seed stability remains visible in the
    # per-seed wide CSV.
    metric_columns = [
        column
        for pair in METRIC_PAIRS.values()
        for column in pair
        if column in frame.columns
    ]
    if metric_columns:
        subject = frame.groupby("scenario_id", as_index=False)[metric_columns].mean()
    else:
        subject = frame

    reports = {}
    for metric, (column_a, column_b) in METRIC_PAIRS.items():
        if column_a not in subject.columns or subject[column_a].isna().all():
            continue
        reports[metric] = stats_utils.metric_report(
            subject,
            column_a,
            column_b,
            label_a="rag",
            label_b="baseline",
        )
    if reports:
        stats_utils.add_holm_to_reports(reports)

    summary_rows = []
    for metric, report in reports.items():
        summary_rows.append(
            {
                "metric": metric,
                "rag_mean": report["mean_a"],
                "rag_sd": float(subject[METRIC_PAIRS[metric][0]].std(ddof=1)),
                "baseline_mean": report["mean_b"],
                "baseline_sd": float(subject[METRIC_PAIRS[metric][1]].std(ddof=1)),
                "delta": report["mean_diff"],
                "ci_low": report["ci_low"],
                "ci_high": report["ci_high"],
                "cohens_d": report["cohens_d"],
                "p_ttest": report["p_ttest"],
                "p_wilcoxon": report["p_wilcoxon"],
                "p_holm": report.get("p_holm", np.nan),
                "n_pairs": report["n"],
            }
        )
    summary = pd.DataFrame(summary_rows)

    long = to_long(subject)
    mixed = {}
    for metric in long["metric"].unique():
        subset = long[long["metric"] == metric].dropna(subset=["value"])
        mixed[metric] = stats_utils.mixed_effects(subset, "value", group_col="scenario_id")

    power = {}
    for metric, report in reports.items():
        effect = report.get("cohens_d", np.nan)
        power[metric] = {
            "required_n": stats_utils.power_analysis_paired(effect),
            "achieved_power": stats_utils.power_analysis_paired(
                effect, nobs=report.get("n", 0)
            ),
        }

    payload = {
        "n_rows": int(len(frame)),
        "n_scenarios": int(frame["scenario_id"].nunique()),
        "seeds": sorted(int(seed) for seed in frame["seed"].unique()),
        "reports": reports,
        "mixed_effects": mixed,
        "power": power,
        "notes": [
            "Automatic metrics are supplementary to the pre-registered human evaluation.",
            "All paired tests are two-sided; no one-sided Wilcoxon test is used.",
            "Multiple seeds are averaged within scenario before inference, so the scenario is the independent unit and seed correlation is not mistaken for extra sample size.",
            "n_rows counts seed-scenario generations; n_pairs counts independent scenarios.",
            "Holm correction is applied across the three automatic metrics.",
            "The mixed-effects model uses a random intercept for scenario.",
        ],
    }
    return summary, payload


def make_plots(frame: pd.DataFrame, summary: pd.DataFrame, output_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(frame["rag_len"], bins=30, alpha=0.7, color="steelblue", label="RAG")
    axes[0].hist(frame["base_len"], bins=30, alpha=0.7, color="coral", label="Baseline")
    axes[0].set_title("Response Length Distribution")
    axes[0].set_xlabel("Characters")
    axes[0].legend()
    sns.boxplot(data=frame[["rag_len", "base_len"]], ax=axes[1], palette=["steelblue", "coral"])
    axes[1].set_xticklabels(["RAG", "Baseline"])
    axes[1].set_title("Response Length Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "length_comparison.png"), dpi=150)
    plt.close()

    source_counts = pd.Series(
        [
            source
            for value in frame["rag_sources"]
            for source in json.loads(value or "[]")
        ]
    ).value_counts()
    if not source_counts.empty:
        fig, axis = plt.subplots(figsize=(8, 5))
        source_counts.plot(kind="bar", ax=axis, color="steelblue")
        axis.set_title("Retrieved Source Distribution")
        axis.set_ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "source_distribution.png"), dpi=150)
        plt.close()

    if not summary.empty:
        fig, axis = plt.subplots(figsize=(8, 5))
        positions = np.arange(len(summary))
        axis.bar(positions - 0.2, summary["rag_mean"], width=0.4, label="RAG", color="steelblue")
        axis.bar(positions + 0.2, summary["baseline_mean"], width=0.4, label="Baseline", color="coral")
        axis.set_xticks(positions)
        axis.set_xticklabels(summary["metric"], rotation=20, ha="right")
        axis.set_title("Automatic Metrics: RAG vs Baseline")
        axis.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "metric_comparison.png"), dpi=150)
        plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Multi-seed RAG vs baseline evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.AUTO_EVAL_SEEDS))
    parser.add_argument(
        "--scenarios-per-emotion",
        type=int,
        default=config.AUTO_EVAL_SCENARIOS_PER_EMOTION,
    )
    parser.add_argument(
        "--max-scenarios",
        type=int,
        default=config.AUTO_EVAL_MAX_SCENARIOS,
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-bertscore", action="store_true")
    parser.add_argument("--output-dir", default=config.PROCESSED_DIR)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from evaluation_checkpoint.csv instead of starting over.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard an existing checkpoint and regenerate every pair.",
    )
    args = parser.parse_args(argv)

    print("=" * 60)
    print(" EmpathyRAG — Evaluation (RAG vs Baseline, multi-seed)")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    run = RunContext(
        kind="auto_eval",
        output_dir=args.output_dir,
        seeds=args.seeds,
        prefix="eval",
        argv=sys.argv[1:],
        extra={"bertscore": not args.no_bertscore, "limit": args.limit},
    )
    run.manifest_name = f"evaluation_manifest_{run.run_id}.json"
    run.start()

    checkpoint_path = os.path.join(args.output_dir, "evaluation_checkpoint.csv")
    try:
        scenarios = build_scenarios(
            args.seeds,
            args.scenarios_per_emotion,
            args.max_scenarios,
            limit=args.limit,
        )
        print(
            f"Scenarios: {len(scenarios)} rows, "
            f"{scenarios['scenario_id'].nunique()} unique, "
            f"seeds={sorted(scenarios['seed'].unique().tolist())}"
        )
        print(f"Item types:\n{scenarios['item_type'].value_counts().to_string()}")

        rag_module = import_module("03_rag_pipeline")
        pipeline = rag_module.load_pipeline()

        results = generate_pairs(
            pipeline,
            rag_module,
            scenarios,
            checkpoint_path=checkpoint_path,
            resume=args.resume,
            force=args.force,
        )
        results.insert(0, "run_id", run.run_id)
        results = add_metrics(results, compute_bertscore=not args.no_bertscore)

        results.to_csv(os.path.join(args.output_dir, "evaluation_results.csv"), index=False)
        results.to_csv(os.path.join(args.output_dir, "evaluation_results_final.csv"), index=False)
        to_long(results).to_csv(
            os.path.join(args.output_dir, "evaluation_results_long.csv"), index=False
        )

        summary, payload = analyze(results)
        payload["run_id"] = run.run_id
        payload["created_utc"] = utc_stamp()
        summary.to_csv(os.path.join(args.output_dir, "evaluation_summary.csv"), index=False)

        print("\n═══ Summary ═══")
        print(summary.to_string(index=False))
        print("\nSafety layer:")
        print(
            f"  RAG crisis={int(results['rag_crisis'].sum())}, "
            f"baseline crisis={int(results['baseline_crisis'].sum())}, "
            f"RAG filtered={int(results['rag_filter_blocked'].sum())}, "
            f"baseline filtered={int(results['baseline_filter_blocked'].sum())}"
        )

        stats_path = os.path.join(args.output_dir, "evaluation_stats.json")
        with open(stats_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

        make_plots(results, summary, args.output_dir)
        run.finish(
            status="complete",
            outputs=[
                os.path.join(args.output_dir, "evaluation_results.csv"),
                os.path.join(args.output_dir, "evaluation_summary.csv"),
                stats_path,
            ],
            n_rows=int(len(results)),
            n_scenarios=int(results["scenario_id"].nunique()),
        )
        print(f"\nResults written to {args.output_dir}")
        print("Next: python 07_rag_evaluation.py")
    except Exception as exc:  # noqa: BLE001 - record failure in the manifest, then re-raise
        run.finish(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
