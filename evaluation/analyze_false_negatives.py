
#!/usr/bin/env python3
"""Extract individual false-negative cases from PatentNerd evaluations.

Uses saved predictions and the existing ground-truth matching methodology.
No LLM calls are made.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from run_prompt_type_training import (
    clean_text,
    explicit_claim_numbers,
    load_lawsuit,
    metric_row,
    normalize_claim,
    normalize_patent_id,
)

HERE = Path(__file__).resolve().parent

DEFAULT_GROUND_TRUTH = HERE / "data" / "lawsuit_normalized.csv"
DEFAULT_OUTPUT_DIR = HERE / "output_false_negative_analysis"

OUTPUT_COLUMNS = [
    "prompt_type",
    "patent",
    "patent_id",
    "patent_id_key",
    "claim",
    "missed_ground_truth_phrase",
    "same_claim_prediction_count",
    "same_claim_predictions",
    "analysis_category",
    "review_notes",
]

UNION_COLUMNS = [
    "patent",
    "patent_id",
    "patent_id_key",
    "claim",
    "phrase_within_claim",
]


def extract_false_negatives(
    gt: pd.DataFrame,
    predictions: pd.DataFrame,
    matched_gt: set,
    label: str,
) -> pd.DataFrame:
    """Export unmatched ground-truth entries and relevant predictions."""

    missed = gt.loc[
        ~gt.index.isin(matched_gt)
    ]

    rows = []

    for _, row in missed.iterrows():
        patent_key = row["patent_id_key"]
        claim_numbers = explicit_claim_numbers(row["claim"])

        patent_predictions = predictions[
            predictions["patent_id_key"] == patent_key
        ]

        same_claim_mask = patent_predictions["claim"].map(
            lambda value: bool(
                explicit_claim_numbers(value) & claim_numbers
            )
        )

        same_claim = patent_predictions[same_claim_mask]

        same_claim_items = [
            {
                "claim": str(p["claim"]),
                "phrase": p["phrase_within_claim"],
            }
            for _, p in same_claim.iterrows()
        ]

        if not claim_numbers:
            category = "Unresolved claim reference"
        elif patent_predictions.empty:
            category = "No predictions for patent"
        elif same_claim.empty:
            category = "No predictions for relevant claims"
        else:
            category = (
                "Relevant claim predicted; review phrase matching"
            )

        rows.append({
            "prompt_type": label,
            "patent": row["patent"],
            "patent_id": row["patent_id"],
            "patent_id_key": patent_key,
            "claim": row["claim"],
            "missed_ground_truth_phrase": row[
                "phrase_within_claim"
            ],
            "same_claim_prediction_count": len(same_claim),
            "same_claim_predictions": json.dumps(
                same_claim_items,
                ensure_ascii=False,
            ),
            "analysis_category": category,
            "review_notes": "",
        })

    return pd.DataFrame(
        rows,
        columns=OUTPUT_COLUMNS,
    )


def load_predictions(path: Path) -> pd.DataFrame:
    pred = pd.read_csv(
        path,
        dtype=str,
    ).fillna("")

    required = {
        "patent",
        "patent_id",
        "claim",
        "phrase_within_claim",
    }

    missing = required - set(pred.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    pred["patent_id_key"] = pred["patent_id"].map(
        normalize_patent_id
    )

    pred["claim"] = pred["claim"].map(normalize_claim)

    pred["phrase_within_claim"] = pred[
        "phrase_within_claim"
    ].map(clean_text)

    if "prompt_type" not in pred.columns:
        pred["prompt_type"] = "custom_prompt"

    pred = pred[
        (pred["claim"] != "")
        & (pred["phrase_within_claim"] != "")
    ]

    return pred.drop_duplicates(
        subset=UNION_COLUMNS + ["prompt_type"]
    ).reset_index(drop=True)


def analyze(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
    label: str,
):
    """Calculate metrics and extract individual false negatives."""

    metrics, _, matched_gt = metric_row(
        label,
        gt,
        pred,
    )

    false_negatives = extract_false_negatives(
        gt,
        pred,
        matched_gt,
        label,
    )

    if len(false_negatives) != metrics["missed_ground_truth"]:
        raise RuntimeError(
            "False-negative count does not match evaluation metrics."
        )

    return metrics, false_negatives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH,
    )

    parser.add_argument(
        "--patent-ids",
        required=True,
        help="Comma-separated IDs of all evaluated patents",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional run manifest; "
            "defaults to adjacent run_manifest.csv"
        ),
    )

    args = parser.parse_args()

    selected = {
        normalize_patent_id(value)
        for value in args.patent_ids.split(",")
        if value.strip()
    }

    if not selected:
        raise ValueError("No patent IDs supplied.")

    gt = load_lawsuit(args.ground_truth)

    gt_eval = gt[
        gt["patent_id_key"].isin(selected)
    ].copy()

    missing_gt = selected - set(
        gt_eval["patent_id_key"]
    )

    if missing_gt:
        raise ValueError(
            f"Patents without ground truth: {sorted(missing_gt)}"
        )

    pred = load_predictions(args.predictions)

    pred = pred[
        pred["patent_id_key"].isin(selected)
    ].reset_index(drop=True)

    manifest_path = (
        args.manifest
        or args.predictions.parent / "run_manifest.csv"
    )

    manifest = None

    if manifest_path.is_file():
        manifest = pd.read_csv(
            manifest_path,
            dtype=str,
        ).fillna("")

        if "patent_id" not in manifest.columns:
            raise ValueError(
                "Manifest has no patent_id column."
            )

        manifest["patent_id_key"] = manifest[
            "patent_id"
        ].map(normalize_patent_id)

        manifest = manifest[
            manifest["patent_id_key"].isin(selected)
        ]

        if "status" not in manifest.columns:
            raise ValueError(
                "Manifest has no status column."
            )

        failed = manifest[
            manifest["status"] != "ok"
        ]

        if not failed.empty:
            raise RuntimeError(
                "The experiment contains failed model calls. "
                "Resolve incomplete runs before analyzing "
                "false negatives."
            )

        missing = selected - set(
            manifest["patent_id_key"]
        )

        if missing:
            raise RuntimeError(
                f"Patents missing from manifest: {sorted(missing)}"
            )

        if "prompt_type" in manifest.columns:
            for label, group in manifest.groupby("prompt_type"):
                missing = selected - set(
                    group["patent_id_key"]
                )

                if missing:
                    raise RuntimeError(
                        f"Prompt {label} has missing patent calls: "
                        f"{sorted(missing)}"
                    )

    else:
        print(
            "WARNING: No run manifest found. "
            "Experiment completeness cannot be verified."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels = list(
        pred["prompt_type"].unique()
    )

    if manifest is not None and "prompt_type" in manifest.columns:
        manifest_labels = list(
            manifest["prompt_type"].unique()
        )

        labels = list(
            dict.fromkeys(labels + manifest_labels)
        )

    if not labels:
        labels = ["custom_prompt"]

    metrics_rows = []
    false_negative_frames = []

    # Analyze each individual prompt.
    for label in labels:
        subset = pred[
            pred["prompt_type"] == label
        ].reset_index(drop=True)

        metrics, false_negatives = analyze(
            gt_eval,
            subset,
            label,
        )

        metrics_rows.append(metrics)
        false_negative_frames.append(false_negatives)

    by_prompt = pd.concat(
        false_negative_frames,
        ignore_index=True,
    )

    by_prompt.to_csv(
        args.output_dir / "false_negatives_by_prompt.csv",
        index=False,
    )

    # Analyze the deduplicated union of predictions.
    union = pred[UNION_COLUMNS].drop_duplicates(
    ).reset_index(drop=True)

    combined_metrics, combined_fn = analyze(
        gt_eval,
        union,
        "union_of_prompts",
    )

    combined_fn.to_csv(
        args.output_dir / "combined_false_negatives.csv",
        index=False,
    )

    metrics_rows.append(combined_metrics)

    pd.DataFrame(metrics_rows).to_csv(
        args.output_dir / "metrics.csv",
        index=False,
    )

    # Summarize false negatives by patent.
    summary = combined_fn.groupby(
        ["patent", "patent_id"],
        dropna=False,
    ).size().reset_index(
        name="false_negatives"
    )

    summary.to_csv(
        args.output_dir / "false_negatives_by_patent.csv",
        index=False,
    )

    # Summarize preliminary diagnostic categories.
    categories = combined_fn.groupby(
        "analysis_category"
    ).size().reset_index(
        name="count"
    )

    categories.to_csv(
        args.output_dir / "error_category_summary.csv",
        index=False,
    )

    print("\nFALSE NEGATIVE ANALYSIS")
    print(f"Selected patents: {len(selected)}")
    print(f"Ground-truth terms: {len(gt_eval)}")
    print(f"Combined predictions: {len(union)}")
    print(
        f"True positives: "
        f"{combined_metrics['matched_predictions']}"
    )
    print(f"False negatives: {len(combined_fn)}")
    print(
        f"Recall: {combined_metrics['recall']:.2%}"
    )

    print("\nFalse negatives by patent:")
    print(summary.to_string(index=False))

    print("\nPreliminary error categories:")
    print(categories.to_string(index=False))

    print(f"\nSaved reports to: {args.output_dir}")
    print("No LLM calls were made.")


if __name__ == "__main__":
    main()
