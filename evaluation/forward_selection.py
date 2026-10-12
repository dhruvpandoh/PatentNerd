#!/usr/bin/env python3
"""Greedy forward-selection analysis for the nine PatentNerd prompts.

Uses existing per-prompt predictions; it makes no model/API calls.
At each step it adds the remaining prompt that produces the highest recall.
Ties are broken by precision, then F1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_prompt_type_training import (
    PROMPTS,
    clean_text,
    load_lawsuit,
    metric_row,
    normalize_claim,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PREDICTIONS = HERE / "output_prompt_training" / "prompt_predictions.csv"
DEFAULT_GROUND_TRUTH = HERE / "data" / "lawsuit_normalized.csv"
DEFAULT_OUTPUT = HERE / "output_prompt_training" / "forward_selection.csv"

UNION_COLUMNS = [
    "patent",
    "patent_id",
    "patent_id_key",
    "claim",
    "phrase_within_claim",
]


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = set(UNION_COLUMNS + ["prompt_type"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")

    for col in ["patent", "patent_id", "prompt_type", "claim", "phrase_within_claim"]:
        df[col] = df[col].map(clean_text)

    df["patent_id_key"] = df["patent_id_key"].astype(str)
    df["claim"] = df["claim"].map(normalize_claim)
    return df.drop_duplicates().reset_index(drop=True)


def score_set(gt: pd.DataFrame, predictions: pd.DataFrame, prompt_names: list[str]):
    subset = (
        predictions[predictions["prompt_type"].isin(prompt_names)][UNION_COLUMNS]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    row, _, _ = metric_row(" + ".join(prompt_names), gt, subset)
    return row


def run_forward_selection(gt: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    patent_keys = set(predictions["patent_id_key"].astype(str))
    gt_eval = gt[gt["patent_id_key"].astype(str).isin(patent_keys)].copy()

    remaining = list(PROMPTS.keys())
    selected: list[str] = []
    results = []
    previous_recall = 0.0

    while remaining:
        candidates = []

        for candidate in remaining:
            trial = selected + [candidate]
            metrics = score_set(gt_eval, predictions, trial)
            candidates.append((
                metrics["recall"],
                metrics["precision"],
                metrics["f1"],
                candidate,
                metrics,
            ))

        candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        _, _, _, chosen, metrics = candidates[0]

        selected.append(chosen)
        remaining.remove(chosen)

        results.append({
            "step": len(selected),
            "added_prompt": chosen,
            "selected_prompts": " | ".join(selected),
            "predictions": metrics["predictions"],
            "matched_predictions": metrics["matched_predictions"],
            "false_positives": metrics["false_positives"],
            "ground_truth_terms": metrics["ground_truth_terms"],
            "ground_truth_retrieved": metrics["ground_truth_retrieved"],
            "missed_ground_truth": metrics["missed_ground_truth"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "recall_gain": metrics["recall"] - previous_recall,
        })
        previous_recall = metrics["recall"]

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)
    gt = load_lawsuit(args.ground_truth)
    result = run_forward_selection(gt, predictions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    display = result[[
        "step",
        "added_prompt",
        "precision",
        "recall",
        "f1",
        "recall_gain",
    ]].copy()
    for col in ["precision", "recall", "f1", "recall_gain"]:
        display[col] = (100 * display[col]).round(2)

    print("\nFORWARD SELECTION (percent)\n")
    print(display.to_string(index=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
