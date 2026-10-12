#!/usr/bin/env python3
"""Run one editable prompt against ONLY the PatentNerd training patents.

This is intended for prompt development. It does not use the held-out test set.
The script reads the OpenAI settings from the repository-root .env file.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from run_prompt_type_training import (
    build_request,
    clean_text,
    load_lawsuit,
    load_patent_docs,
    metric_row,
    normalize_claim,
    parse_json_response,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_PROMPT = HERE / "custom_prompts" / "claim_construction_prompt.txt"
DEFAULT_PATENT_DIR = HERE / "prompt_training_patent_docs"
DEFAULT_GROUND_TRUTH = HERE / "data" / "lawsuit_normalized.csv"
DEFAULT_OUTPUT_DIR = HERE / "output_custom_prompt"


def call_model(client: OpenAI, model: str, request_text: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": request_text},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content or '{"findings": []}'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--patent-dir", type=Path, default=DEFAULT_PATENT_DIR)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Create a repository-root .env file "
            "from .env.example and add the real key."
        )

    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")
    if not args.patent_dir.exists():
        raise FileNotFoundError(f"Training patent directory not found: {args.patent_dir}")
    if not args.ground_truth.exists():
        raise FileNotFoundError(f"Training ground truth not found: {args.ground_truth}")

    prompt_text = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt_text:
        raise ValueError("The custom prompt file is empty.")

    docs = load_patent_docs(args.patent_dir)
    gt = load_lawsuit(args.ground_truth)

    # Restrict the GT explicitly to the patents present in the training directory.
    training_keys = {doc.patent_id_key for doc in docs}
    gt_eval = gt[gt["patent_id_key"].astype(str).isin(training_keys)].copy()

    client = OpenAI(api_key=api_key, base_url=api_base)
    rows = []
    manifest = []

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index, doc in enumerate(docs, start=1):
        print(f"[{index}/{len(docs)}] {doc.patent} {doc.patent_id}")
        request_text = build_request(prompt_text, doc.text)

        try:
            raw = call_model(client, model, request_text)
            findings = parse_json_response(raw)
            valid = 0

            for finding in findings:
                if not isinstance(finding, dict):
                    continue
                claim = normalize_claim(finding.get("claim", ""))
                phrase = clean_text(finding.get("phrase", ""))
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
                "status": f"error: {type(exc).__name__}: {exc}",
            })
            print(f"  ERROR: {exc}")

        pd.DataFrame(rows).drop_duplicates().to_csv(
            args.output_dir / "predictions.csv", index=False
        )
        pd.DataFrame(manifest).to_csv(
            args.output_dir / "run_manifest.csv", index=False
        )

    columns = [
        "patent",
        "patent_id",
        "patent_id_key",
        "prompt_type",
        "claim",
        "phrase_within_claim",
    ]
    predictions = pd.DataFrame(rows, columns=columns).drop_duplicates().reset_index(drop=True)

    # Score only against the training patents.
    metrics, audit, _ = metric_row(
        "custom_claim_construction",
        gt_eval,
        predictions,
    )

    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    pd.DataFrame(audit).to_csv(args.output_dir / "matches.csv", index=False)
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(manifest).to_csv(args.output_dir / "run_manifest.csv", index=False)

    print("\nCUSTOM PROMPT METRICS\n")
    print(f"Model:     {model}")
    print(f"Patents:   {len(docs)} training patents")
    print(f"Predictions: {metrics['predictions']}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1:        {metrics['f1']:.2%}")
    print(f"\nSaved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
