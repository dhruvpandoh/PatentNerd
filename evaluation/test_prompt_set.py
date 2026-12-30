
#!/usr/bin/env python3
"""Run multiple independent prompt files on training patents.

Each prompt is invoked separately on every selected patent.
The script reports individual prompt metrics and the metrics
of their deduplicated union against the same ground truth.

No held-out test files are used.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from analyze_false_negatives import extract_false_negatives
from flag_analysis import criterion_map, capture_flags, export_reports, REPORT_FILES

from run_prompt_type_training import (
    build_request,
    clean_text,
    load_lawsuit,
    load_patent_docs,
    metric_row,
    normalize_claim,
    normalize_patent_id,
    parse_json_response,
)

from test_custom_prompt import call_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DEFAULT_PATENT_DIR = HERE / "prompt_training_patent_docs"
DEFAULT_GROUND_TRUTH = HERE / "data" / "lawsuit_normalized.csv"
DEFAULT_OUTPUT_DIR = HERE / "output_prompt_set"

COLUMNS = [
    "patent",
    "patent_id",
    "patent_id_key",
    "prompt_type",
    "claim",
    "phrase_within_claim",
]

UNION_COLUMNS = [
    "patent",
    "patent_id",
    "patent_id_key",
    "claim",
    "phrase_within_claim",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--prompts",
        nargs="+",
        type=Path,
        required=True,
        help=(
            "Individual prompt text files, each invoked "
            "separately on every selected patent"
        ),
    )

    parser.add_argument(
        "--patent-dir",
        type=Path,
        default=DEFAULT_PATENT_DIR,
    )

    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument("--model", default=None)
    parser.add_argument("--trace-flags", action="store_true")

    parser.add_argument(
        "--patent-ids",
        default=None,
        help="Optional comma-separated patent IDs",
    )

    args = parser.parse_args()

    if len(args.prompts) < 2:
        parser.error(
            "Provide at least two separate prompt files."
        )

    if len({
        path.resolve() for path in args.prompts
    }) != len(args.prompts):
        parser.error(
            "Each prompt file must be unique."
        )

    if len({
        path.stem for path in args.prompts
    }) != len(args.prompts):
        parser.error(
            "Prompt file base names must be unique."
        )

    if not args.patent_dir.is_dir():
        raise FileNotFoundError(
            f"Training patent directory not found: {args.patent_dir}"
        )

    if not args.ground_truth.is_file():
        raise FileNotFoundError(
            f"Training ground truth not found: {args.ground_truth}"
        )

    prompt_texts = {}

    for path in args.prompts:
        if not path.is_file():
            raise FileNotFoundError(
                f"Prompt file not found: {path}"
            )

        content = path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            raise ValueError(
                f"Empty prompt file: {path}"
            )

        prompt_texts[path.stem] = content

    if args.trace_flags:
        for text in prompt_texts.values():
            criterion_map(text)

    docs = load_patent_docs(args.patent_dir)

    if args.patent_ids:
        selected = {
            normalize_patent_id(value)
            for value in args.patent_ids.split(",")
            if value.strip()
        }

        absent = selected - {
            doc.patent_id_key for doc in docs
        }

        if absent:
            raise ValueError(
                f"Patent IDs not present: {sorted(absent)}"
            )

        docs = [
            doc for doc in docs
            if doc.patent_id_key in selected
        ]

    if not docs:
        raise ValueError(
            "No patent documents selected."
        )

    gt = load_lawsuit(args.ground_truth)

    keys = {
        doc.patent_id_key for doc in docs
    }

    gt_eval = gt[
        gt["patent_id_key"].isin(keys)
    ].copy()

    missing_gt = keys - set(
        gt_eval["patent_id_key"]
    )

    if missing_gt:
        raise ValueError(
            "Selected patents without ground truth: "
            f"{sorted(missing_gt)}"
        )

    print(f"Ground truth source: {args.ground_truth}")
    print(f"Selected patents: {len(docs)}")
    print(f"Ground-truth terms: {len(gt_eval)}")
    print(f"Number of prompts: {len(prompt_texts)}")

    print(
        f"Total model calls: "
        f"{len(prompt_texts) * len(docs)}"
    )

    load_dotenv(ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing from repo-root .env"
        )

    model = args.model or os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini",
    )

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "OPENAI_API_BASE",
            "https://api.openai.com/v1",
        ),
    )

    rows = []
    manifest = []
    trace_rows = []

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove stale outputs before beginning a new experiment.
    for filename in [
        *REPORT_FILES,
        "metrics.csv",
        "combined_matches.csv",
        "matches_by_prompt.csv",
        "combined_predictions.csv",
        "predictions_by_prompt.csv",
        "run_manifest.csv",
        "false_negatives_by_prompt.csv",
        "combined_false_negatives.csv",
    ]:
        (args.output_dir / filename).unlink(
            missing_ok=True
        )

    for label, prompt_text in prompt_texts.items():
        for index, doc in enumerate(docs, start=1):
            print(
                f"{label}: [{index}/{len(docs)}] "
                f"{doc.patent} {doc.patent_id}",
                flush=True,
            )

            try:
                request_text = build_request(
                    prompt_text,
                    doc.text,
                    trace_flags=args.trace_flags,
                )

                raw = call_model(
                    client,
                    model,
                    request_text,
                )

                findings = parse_json_response(raw)
                valid = 0

                for finding in findings:
                    if not isinstance(finding, dict):
                        continue

                    claim = normalize_claim(
                        finding.get("claim", "")
                    )

                    phrase = clean_text(
                        finding.get("phrase", "")
                    )

                    if not claim or not phrase:
                        continue

                    rows.append({
                        "patent": doc.patent,
                        "patent_id": doc.patent_id,
                        "patent_id_key": doc.patent_id_key,
                        "prompt_type": label,
                        "claim": claim,
                        "phrase_within_claim": phrase,
                    })

                    if args.trace_flags:
                        trace_rows.extend(capture_flags(rows[-1], finding, criterion_map(prompt_text), doc.text))
                    valid += 1

                manifest.append({
                    "prompt_type": label,
                    "patent": doc.patent,
                    "patent_id": doc.patent_id,
                    "patent_id_key": doc.patent_id_key,
                    "valid_findings": valid,
                    "status": "ok",
                })

            except Exception as exc:
                manifest.append({
                    "prompt_type": label,
                    "patent": doc.patent,
                    "patent_id": doc.patent_id,
                    "patent_id_key": doc.patent_id_key,
                    "valid_findings": 0,
                    "status": (
                        f"error: {type(exc).__name__}: {exc}"
                    ),
                })

                print(
                    f"  ERROR: {exc}",
                    flush=True,
                )

            # Save partial progress for diagnostics.
            pd.DataFrame(
                rows,
                columns=COLUMNS,
            ).drop_duplicates().to_csv(
                args.output_dir / "predictions_by_prompt.csv",
                index=False,
            )

            pd.DataFrame(manifest).to_csv(
                args.output_dir / "run_manifest.csv",
                index=False,
            )

    manifest_df = pd.DataFrame(manifest)

    errors = manifest_df[
        manifest_df["status"] != "ok"
    ]

    if not errors.empty:
        raise RuntimeError(
            f"{len(errors)} model calls failed. "
            "Check run_manifest.csv; "
            "metrics not reported for incomplete runs."
        )

    by_prompt = (
        pd.DataFrame(rows, columns=COLUMNS)
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Remove identical predictions across different prompts.
    union = (
        by_prompt[UNION_COLUMNS]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    metric_rows = []
    audits = []
    false_negative_frames = []

    # Score each prompt against the same ground truth.
    for label in prompt_texts:
        predictions = by_prompt[
            by_prompt["prompt_type"] == label
        ].reset_index(drop=True)

        metrics, audit, matched_gt = metric_row(
            label,
            gt_eval,
            predictions,
        )

        metric_rows.append(metrics)
        audits.extend(audit)

        # Extract false negatives for this individual prompt.
        false_negatives = extract_false_negatives(
            gt_eval,
            predictions,
            matched_gt,
            label,
        )

        if len(false_negatives) != metrics["missed_ground_truth"]:
            raise RuntimeError(
                f"False-negative count mismatch for prompt {label}."
            )

        false_negative_frames.append(
            false_negatives
        )

    # Score the deduplicated union.
    union_for_match = union.assign(
        prompt_type="union"
    )

    combined_metrics, union_audit, matched_gt = metric_row(
        "union_of_prompts",
        gt_eval,
        union_for_match,
    )

    metric_rows.append(combined_metrics)

    # Extract false negatives for the entire prompt set.
    combined_false_negatives = extract_false_negatives(
        gt_eval,
        union_for_match,
        matched_gt,
        "union_of_prompts",
    )

    if len(combined_false_negatives) != combined_metrics[
        "missed_ground_truth"
    ]:
        raise RuntimeError(
            "Combined false-negative count does not match metrics."
        )

    # Export false negatives for every individual prompt.
    pd.concat(
        false_negative_frames,
        ignore_index=True,
    ).to_csv(
        args.output_dir / "false_negatives_by_prompt.csv",
        index=False,
    )

    # Export false negatives remaining after combining all prompts.
    combined_false_negatives.to_csv(
        args.output_dir / "combined_false_negatives.csv",
        index=False,
    )

    by_prompt.to_csv(
        args.output_dir / "predictions_by_prompt.csv",
        index=False,
    )

    union.to_csv(
        args.output_dir / "combined_predictions.csv",
        index=False,
    )

    pd.DataFrame(audits).to_csv(
        args.output_dir / "matches_by_prompt.csv",
        index=False,
    )

    pd.DataFrame(union_audit).to_csv(
        args.output_dir / "combined_matches.csv",
        index=False,
    )

    pd.DataFrame(metric_rows).to_csv(
        args.output_dir / "metrics.csv",
        index=False,
    )

    manifest_df.to_csv(
        args.output_dir / "run_manifest.csv",
        index=False,
    )

    export_reports(audits, trace_rows, args.output_dir, args.trace_flags, by_prompt=True)
    export_reports(union_audit, trace_rows, args.output_dir, args.trace_flags, combined=True)

    print("\nPROMPT SET METRICS\n")
    print(f"Model:              {model}")
    print(f"Patents:            {len(docs)}")
    print(f"Ground-truth terms: {len(gt_eval)}")
    print(f"Prompts:            {len(prompt_texts)}")

    for metrics in metric_rows:
        print(f"\n{metrics['prompt_type']}")
        print(f"  Predictions:     {metrics['predictions']}")
        print(f"  True positives:  {metrics['matched_predictions']}")
        print(f"  False positives: {metrics['false_positives']}")
        print(f"  False negatives: {metrics['missed_ground_truth']}")
        print(f"  Precision:       {metrics['precision']:.2%}")
        print(f"  Recall:          {metrics['recall']:.2%}")
        print(f"  F1:              {metrics['f1']:.2%}")

    print("\nFalse-negative reports:")

    print(
        f"  {args.output_dir / 'false_negatives_by_prompt.csv'}"
    )

    print(
        f"  {args.output_dir / 'combined_false_negatives.csv'}"
    )

    print(f"\nSaved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
