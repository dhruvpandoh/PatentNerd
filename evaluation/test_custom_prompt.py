
#!/usr/bin/env python3
"""Run one editable prompt against ONLY the PatentNerd training patents.

This is intended for prompt development. It does not use the held-out test set.
The script reads the OpenAI settings from the repository-root .env file.
"""

from __future__ import annotations

import argparse
import json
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

DEFAULT_PROMPT = HERE / "custom_prompts" / "claim_construction_prompt.txt"
DEFAULT_PATENT_DIR = HERE / "prompt_training_patent_docs"
DEFAULT_GROUND_TRUTH = HERE / "data" / "lawsuit_normalized.csv"
DEFAULT_OUTPUT_DIR = HERE / "output_custom_prompt"

COLUMNS = [
    "patent",
    "patent_id",
    "patent_id_key",
    "prompt_type",
    "claim",
    "phrase_within_claim",
]


def call_model(
    client: OpenAI,
    model: str,
    request_text: str,
) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Return strict JSON only.",
            },
            {
                "role": "user",
                "content": request_text,
            },
        ],
        temperature=0.0,
        seed=42,
        max_completion_tokens=16384,
        response_format={"type": "json_object"},
    )

    choice = response.choices[0]
    content = choice.message.content

    if choice.finish_reason != "stop":
        raise ValueError(
            f"Incomplete model response: {choice.finish_reason}"
        )

    if not content or not content.strip():
        raise ValueError(
            "Model returned an empty response."
        )

    result = json.loads(content)

    if not isinstance(result, dict) or not isinstance(
        result.get("findings"), list
    ):
        raise ValueError(
            "Invalid model response structure."
        )

    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROMPT,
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

    if not args.prompt_file.is_file():
        raise FileNotFoundError(
            f"Prompt file not found: {args.prompt_file}"
        )

    if not args.patent_dir.is_dir():
        raise FileNotFoundError(
            f"Training patent directory not found: {args.patent_dir}"
        )

    if not args.ground_truth.is_file():
        raise FileNotFoundError(
            f"Training ground truth not found: {args.ground_truth}"
        )

    prompt_text = args.prompt_file.read_text(
        encoding="utf-8"
    ).strip()

    if not prompt_text:
        raise ValueError(
            "The custom prompt file is empty."
        )

    if args.trace_flags:
        criterion_map(prompt_text)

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

    training_keys = {
        doc.patent_id_key for doc in docs
    }

    gt_eval = gt[
        gt["patent_id_key"].isin(training_keys)
    ].copy()

    missing_gt = training_keys - set(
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

    load_dotenv(REPO_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")

    api_base = os.getenv(
        "OPENAI_API_BASE",
        "https://api.openai.com/v1",
    )

    model = args.model or os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini",
    )

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Create a repository-root "
            ".env file from .env.example and add the real key."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=api_base,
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
        "matches.csv",
        "predictions.csv",
        "run_manifest.csv",
        "false_negatives.csv",
    ]:
        (args.output_dir / filename).unlink(
            missing_ok=True
        )

    for index, doc in enumerate(docs, start=1):
        print(
            f"[{index}/{len(docs)}] "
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
                    "prompt_type": "custom_claim_construction",
                    "claim": claim,
                    "phrase_within_claim": phrase,
                })

                if args.trace_flags:
                    trace_rows.extend(capture_flags(rows[-1], finding, criterion_map(prompt_text), doc.text))
                valid += 1

            manifest.append({
                "patent": doc.patent,
                "patent_id": doc.patent_id,
                "patent_id_key": doc.patent_id_key,
                "valid_findings": valid,
                "status": "ok",
            })

        except Exception as exc:
            manifest.append({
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
            args.output_dir / "predictions.csv",
            index=False,
        )

        pd.DataFrame(manifest).to_csv(
            args.output_dir / "run_manifest.csv",
            index=False,
        )

    errors = [
        row for row in manifest
        if row["status"] != "ok"
    ]

    if errors:
        raise RuntimeError(
            f"{len(errors)} model calls failed. "
            "Check run_manifest.csv; "
            "metrics not reported for incomplete runs."
        )

    predictions = (
        pd.DataFrame(rows, columns=COLUMNS)
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Score the predictions.
    metrics, audit, matched_gt = metric_row(
        "custom_claim_construction",
        gt_eval,
        predictions,
    )

    # Extract individual false negatives.
    false_negatives = extract_false_negatives(
        gt_eval,
        predictions,
        matched_gt,
        "custom_claim_construction",
    )

    if len(false_negatives) != metrics["missed_ground_truth"]:
        raise RuntimeError(
            "False-negative count does not match evaluation metrics."
        )

    false_negatives.to_csv(
        args.output_dir / "false_negatives.csv",
        index=False,
    )

    predictions.to_csv(
        args.output_dir / "predictions.csv",
        index=False,
    )

    pd.DataFrame(audit).to_csv(
        args.output_dir / "matches.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        args.output_dir / "metrics.csv",
        index=False,
    )

    pd.DataFrame(manifest).to_csv(
        args.output_dir / "run_manifest.csv",
        index=False,
    )

    export_reports(audit, trace_rows, args.output_dir, args.trace_flags)

    print("\nCUSTOM PROMPT METRICS\n")
    print(f"Model:              {model}")
    print(f"Patents:            {len(docs)}")
    print(f"Ground-truth terms: {len(gt_eval)}")
    print(f"Predictions:        {metrics['predictions']}")
    print(f"True positives:     {metrics['matched_predictions']}")
    print(f"False positives:    {metrics['false_positives']}")
    print(f"False negatives:    {metrics['missed_ground_truth']}")
    print(f"Precision:          {metrics['precision']:.2%}")
    print(f"Recall:             {metrics['recall']:.2%}")
    print(f"F1:                 {metrics['f1']:.2%}")

    print(
        "\nFalse-negative report: "
        f"{args.output_dir / 'false_negatives.csv'}"
    )

    print(f"\nSaved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
