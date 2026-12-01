"""Merge separately generated RAG-evaluation response sets.

The final automatic scope is split into a three-seed core run and a one-seed
diagnostic run.  Both files have the same schema; this utility concatenates them,
refuses to double-count a (seed, scenario, condition) cell, and writes one CSV
that can be passed to ``07_rag_evaluation.py --analyze-only``.

Usage::

    python 08_merge_rag_responses.py \
        results/rag_eval_core/20260101T000000Z/responses.csv \
        results/rag_eval_diagnostics/20260101T010000Z/responses.csv \
        --output results/rag_eval_final/merged_responses.csv

The merge writes a run manifest next to the output, so the provenance of a
merged result file (input hashes, row counts, command line) is preserved.  An
existing output is not overwritten unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from run_logging import RunContext, sha256_file

CONDITION_ORDER = ("rag", "baseline", "placebo", "oracle", "rag_k1", "rag_k8")
KEY = ["seed", "scenario_id", "condition"]


def _resolve(path: str) -> str:
    """Accept a CSV path or a run directory containing responses.csv."""
    if os.path.isfile(path):
        return path
    candidate = os.path.join(path, "responses.csv")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(f"No responses.csv at {path!r}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Merge RAG evaluation response sets")
    parser.add_argument("inputs", nargs="+", help="responses.csv files or run directories")
    parser.add_argument("--output", required=True, help="Destination merged CSV")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing merged CSV.",
    )
    args = parser.parse_args(argv)

    output_path = os.path.abspath(args.output)
    if os.path.exists(output_path) and not args.force:
        raise FileExistsError(
            f"{output_path} already exists; pass --force to overwrite it."
        )

    output_dir = os.path.dirname(output_path)
    run = RunContext(
        kind="merge_responses",
        output_dir=output_dir,
        prefix="merge",
        argv=sys.argv[1:],
        extra={"output": output_path},
    )
    run.manifest_name = f"merge_manifest_{run.run_id}.json"
    run.start()
    logger = run.logger
    logger.info("merging %d response file(s)", len(args.inputs))

    try:
        frames = []
        inputs = []
        for path in args.inputs:
            resolved = _resolve(path)
            frame = pd.read_csv(resolved)
            missing = [column for column in KEY if column not in frame.columns]
            if missing:
                raise ValueError(f"{resolved} is missing key columns {missing}")
            frame["source_run"] = os.path.basename(
                os.path.dirname(os.path.abspath(resolved))
            )
            frames.append(frame)
            inputs.append(
                {
                    "path": os.path.abspath(resolved),
                    "sha256": sha256_file(resolved),
                    "rows": int(len(frame)),
                }
            )
            logger.info("%s: %d rows", resolved, len(frame))

        merged = pd.concat(frames, ignore_index=True)
        duplicated = merged.duplicated(KEY, keep=False)
        if duplicated.any():
            sample = merged.loc[duplicated, KEY].drop_duplicates().head(10)
            raise ValueError(
                "Duplicate (seed, scenario_id, condition) rows across inputs:\n"
                f"{sample.to_string(index=False)}"
            )

        merged["_condition_order"] = merged["condition"].map(
            {condition: index for index, condition in enumerate(CONDITION_ORDER)}
        ).fillna(len(CONDITION_ORDER))
        merged = (
            merged.sort_values(["seed", "scenario_id", "_condition_order"])
            .drop(columns=["_condition_order"])
            .reset_index(drop=True)
        )

        os.makedirs(output_dir, exist_ok=True)
        merged.to_csv(output_path, index=False, encoding="utf-8")
        logger.info("wrote %s: %d rows", output_path, len(merged))
        print(f"\nWrote {output_path}: {len(merged)} rows")
        print("Conditions:", merged["condition"].value_counts().to_dict())
        print("Seeds:", sorted(merged["seed"].unique().tolist()))
        run.finish(
            status="complete",
            outputs=[output_path],
            inputs=inputs,
            rows=int(len(merged)),
            conditions=sorted(merged["condition"].unique().tolist()),
            seeds=sorted(int(seed) for seed in merged["seed"].unique().tolist()),
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - record failure in the manifest, then re-raise
        run.finish(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
