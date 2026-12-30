#!/usr/bin/env python3
"""Run the nine PatentNerd prompts independently and score them."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


PROMPTS: Dict[str, str] = {
    "clarity_and_sufficiency": """
You are an expert in reviewing patent applications for clarity and
sufficiency of disclosure.

Examine the claims for technical nouns and verbs.

Flag:
1. Any that could be interpreted differently across fields.
2. Any field-specific jargon which could confuse non-expert readers.
3. Any process verbs that are so vague that they might have multiple
   interpretations.

Suggest qualitative clarifications, definitions, embodiments, or examples.
Do not propose specific numeric values or thresholds.
""",

    "antecedent_issues": """
You are an expert in analyzing patent claim language for antecedent terms
without prior definitions.

Identify:
- Terms or elements used without first being defined.
- Acronyms or abbreviations not explained at first mention.
- Inconsistent acronym or terminology usage.

Suggest properly introducing or defining the term before use.
""",

    "semantic_ambiguity": """
You are an expert in analyzing patent claim language for semantic ambiguity.

Identify:
- Nouns or verbs with multiple possible meanings.
- Vague or relative terms of degree.
- Inconsistent synonyms.
- Unclear demonstrative pronouns.
- Ambiguous or implicit quantifiers.
- Indirect or compound negations.

Recommend clarification without inventing numeric thresholds.
""",

    "technology_evolution": """
You are an expert in analyzing patent claim language to anticipate
technological evolution.

Identify references tied to outdated or era-specific technology that may lose
relevance or meaning over time.

Suggest technology-neutral alternatives where appropriate.
""",

    "process_explanation_and_enabling_detail": """
You are an expert in analyzing patent claim language for sufficiency of
disclosure.

Check whether processes or operations are described in enough detail for a
technically trained reader to understand and implement them.

Flag:
- Missing or vague process steps.
- Result-only descriptions without mechanisms.
- Actions described as automatically, dynamically, intelligently, or without
  user intervention when the mechanism or trigger is not explained.

Suggest qualitative or procedural additions, not specific numerical values.
""",

    "structural_ambiguity": """
You are an expert in analyzing patent claim language for structural ambiguity.

Detect ambiguous word choices describing structural components or
hierarchical relationships between elements.

Identify potentially confusing structural relationships and suggest clearer
language.
""",

    "glossary_recommendation": """
You are an expert in reviewing patent applications for clarity and
sufficiency of disclosure.

Identify technical or definitional terms that may require glossary entries.

Review the claims and:
1. Extract nouns or noun phrases denoting systems, components, data
   structures, processes, or conceptual entities.
2. Flag terms without explicit definitions, clear context, or prior
   introduction.
3. Identify recurring terms whose definitions are only implied.
4. Highlight inconsistent or interchangeable terminology.
""",

    "level_of_skill_in_art": """
You are an expert in reviewing patent applications for clarity and
sufficiency of disclosure.

Check whether the application defines what a person of ordinary skill in the
art would know at the time of invention.

Flag missing or incomplete descriptions of the relevant training, systems
knowledge, or tools.
""",

    "agency_and_control": """
You are a linguist analyzing agency and control in patent writing.

Identify:
1. Actions or processes happening without explicit human initiation or
   control.
2. Internal or self-caused actions whose actor or trigger is not expressed.
3. Self-initiated or unattended processes where the normal initiator is
   unclear.

Flag expressions that are semantically or pragmatically underspecified.
""",
}


STOP_WORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "of",
    "to",
    "in",
    "on",
    "for",
    "from",
    "by",
    "with",
    "as",
    "at",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
    "which",
    "where",
    "when",
    "who",
    "whom",
    "whose",
    "there",
    "here",
    "such",
    "not",
    "all",
}


@dataclass
class PatentDoc:
    patent: str
    patent_id: str
    patent_id_key: str
    path: Path
    text: str


def clean_text(value) -> str:
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip(),
    )


def normalize_patent_id(value) -> str:
    value = clean_text(value).lower()
    value = re.sub(r"^us\s*", "", value)
    value = re.sub(r"^(\d+)\.0$", r"\1", value)

    key = re.sub(r"[^a-z0-9]", "", value)

    return re.sub(
        r"^((?:re)?\d+)(?:a\d?|b[12]?|e)$",
        r"\1",
        key,
    )


def normalize_claim(value) -> str:
    value = clean_text(value)

    match = re.search(
        r"\d+",
        value,
    )

    return (
        match.group(0)
        if match
        else value
    )

def explicit_claim_numbers(value) -> frozenset[str]:
    """
    Parse explicitly numbered claims, lists,
    and inclusive ranges.
    """
    text = clean_text(value).lower()

    text = re.sub(
        r"\s+and dependent claims$",
        "",
        text,
    )

    text = text.replace("，", ",")
    text = re.sub(r"[–—~]", "-", text)
    text = re.sub(r"\.0$", "", text)

    if not re.fullmatch(
        r"\d+(?:\s*-\s*\d+)?"
        r"(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*",
        text,
    ):
        return frozenset()

    result = set()

    for part in text.split(","):
        bounds = [int(n) for n in part.split("-")]
        first, last = bounds[0], bounds[-1]

        if first < 1 or last < first or last - first > 1000:
            return frozenset()

        result.update(
            str(n) for n in range(first, last + 1)
        )

    return frozenset(result)

def normalize_token(token: str) -> str:
    token = token.lower().strip()

    # Preserve the normalization used in the earlier evaluation.
    if token.startswith("configur"):
        return "configur"

    # Basic trailing-s singularization.
    if (
        len(token) > 3
        and token.endswith("s")
    ):
        token = token[:-1]

    return token


def meaningful_tokens(value) -> set[str]:
    raw = re.findall(
        r"[a-z0-9]+",
        clean_text(value).lower(),
    )

    return {
        normalize_token(token)
        for token in raw
        if token not in STOP_WORDS
    }


def normalized_phrase(value) -> str:
    """
    Normalize a phrase for exact/contiguous containment checking.
    """
    tokens = re.findall(
        r"[a-z0-9]+",
        clean_text(value).lower(),
    )

    normalized = [
        normalize_token(token)
        for token in tokens
        if token not in STOP_WORDS
    ]

    return " ".join(normalized)


def load_lawsuit(
    path: Path,
    *,
    deduplicate: bool = True,
) -> pd.DataFrame:

    excel = path.suffix.lower() != ".csv"

    if excel:
        df = pd.read_excel(path)

        aliases = {
            "patent": "patent",
            "patent id": "patent_id",
            "patent_id": "patent_id",
            "patent no.": "patent_id",
            "patent no": "patent_id",
            "claim": "claim",
            "claim no.": "claim",
            "claim no": "claim",
            "phrase": "phrase_within_claim",
            "phrase within claim": "phrase_within_claim",
            "phrase_within_claim": "phrase_within_claim",
            "terms in claim construction": "phrase_within_claim",
        }

        df = df.rename(
            columns={
                column: aliases[str(column).strip().lower()]
                for column in df.columns
                if str(column).strip().lower() in aliases
            }
        )

    else:
        df = pd.read_csv(path)

    required = [
        "patent",
        "patent_id",
        "claim",
        "phrase_within_claim",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Ground truth missing columns: {sorted(missing)}"
        )

    df = df[required].copy()

    # Excel workbooks may group multiple terms under
    # a single patent name and patent number.
    if excel:
        df[["patent", "patent_id"]] = (
            df[["patent", "patent_id"]]
            .replace(r"^\s*$", pd.NA, regex=True)
            .ffill()
        )

    df["patent"] = df["patent"].map(clean_text)

    df["patent_id"] = df["patent_id"].map(clean_text)

    df["patent_id_key"] = (
        df["patent_id"].map(normalize_patent_id)
    )

    # Preserve multiple claim numbers from Excel.
    # Retain the previous behavior for normalized CSVs.
    if excel:
        df["claim"] = df["claim"].map(clean_text)
    else:
        df["claim"] = df["claim"].map(normalize_claim)

    df["phrase_within_claim"] = (
        df["phrase_within_claim"].map(clean_text)
    )

    df = df[df["phrase_within_claim"] != ""].copy()

    if excel:
        invalid_ids = ~df["patent_id_key"].str.fullmatch(
            r"(?:re)?\d+"
        )

        if invalid_ids.any():
            raise ValueError(
                "Invalid patent IDs: "
                f"{df.loc[invalid_ids, 'patent_id'].tolist()}"
            )

    if deduplicate:
        df = df.drop_duplicates()

    return df.reset_index(drop=True)


def looks_synthetic_reason_doc(
    text: str,
) -> bool:
    markers = [
        (
            "This document is a local evaluation "
            "document created from the normalized "
            "PatentNerd and litigation datasets."
        ),
        "=== PATENTNERD CLAIM-PHRASE COMPLAINTS ===",
    ]

    return any(
        marker in text
        for marker in markers
    )


def parse_doc_identity(
    text: str,
    path: Path,
) -> Tuple[str, str]:
    patent = ""
    patent_id = ""

    for line in text.splitlines()[:30]:
        lower = line.lower()

        if lower.startswith(
            "patent short name:"
        ):
            patent = (
                line.split(":", 1)[1]
                .strip()
            )

        elif (
            lower.startswith("patent:")
            and not patent
        ):
            patent = (
                line.split(":", 1)[1]
                .strip()
            )

        elif lower.startswith(
            "patent id original:"
        ):
            patent_id = (
                line.split(":", 1)[1]
                .strip()
            )

        elif (
            lower.startswith("patent id:")
            and not patent_id
        ):
            patent_id = (
                line.split(":", 1)[1]
                .strip()
            )

    if not patent_id:
        patent_id = path.stem

    if not patent:
        patent = path.stem

    return patent, patent_id


def load_patent_docs(
    patent_dir: Path,
) -> List[PatentDoc]:
    docs = []
    synthetic = []

    for path in sorted(
        patent_dir.glob("*.txt")
    ):
        text = path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

        if looks_synthetic_reason_doc(text):
            synthetic.append(
                path.name
            )
            continue

        patent, patent_id = (
            parse_doc_identity(
                text,
                path,
            )
        )

        docs.append(
            PatentDoc(
                patent=patent,
                patent_id=patent_id,
                patent_id_key=normalize_patent_id(
                    patent_id
                ),
                path=path,
                text=text,
            )
        )

    if synthetic and not docs:
        raise RuntimeError(
            f"All {len(synthetic)} files in "
            f"{patent_dir} are synthetic "
            f"evaluation documents rather than "
            f"raw patent documents."
        )

    if not docs:
        raise RuntimeError(
            f"No usable patent documents "
            f"found in {patent_dir}"
        )

    return docs


def build_request(
    prompt_text: str,
    document: str,
    *,
    trace_flags: bool = False,
) -> str:
    extra_fields = (
        ',\n      "criterion_ids": ["C1"],\n'
        '      "claim_clause": "exact supporting clause",\n'
        '      "reason": "short explanation"'
        if trace_flags else ""
    )
    extra_rules = (
        "\n- Trace mode: use the extended JSON schema even if the prompt "
        "requests fewer output fields."
        "\n- List the labelled criteria that justify the finding. "
        "Use [] if none applies; never invent criterion IDs."
        "\n- claim_clause must be an exact passage from the identified claim "
        "containing the flagged phrase."
        "\n- reason must briefly explain why the identified criteria apply."
        if trace_flags else ""
    )
    return f"""
{prompt_text}

For this experiment, return ONLY valid JSON
with exactly this structure:

{{
  "findings": [
    {{
      "claim": "1",
      "phrase": "exact phrase from the claim"{extra_fields}
    }}
  ]
}}

Rules:
- Only flag text appearing in a patent CLAIM.
- Do not flag specification-only text.
- claim must contain the claim number.
- phrase must be a short exact quotation from the claim.
- Do not paraphrase the phrase.
- One item per distinct claim/phrase issue.{extra_rules}
- If nothing is found, return:
  {{"findings": []}}
- Do not include Markdown or commentary.

Patent text:

{document}
"""


def parse_json_response(
    raw: str,
) -> List[dict]:
    text = raw.strip()

    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
        )

        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

    try:
        obj = json.loads(text)

    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end <= start:
            return []

        try:
            obj = json.loads(
                text[start : end + 1]
            )

        except json.JSONDecodeError:
            return []

    findings = (
        obj.get("findings", [])
        if isinstance(obj, dict)
        else []
    )

    return (
        findings
        if isinstance(findings, list)
        else []
    )


def run_prompts(
    docs: Sequence[PatentDoc],
    out_dir: Path,
    resume: bool = True,
) -> pd.DataFrame:
    from llm_providers import retryable_llm_call

    pred_path = (
        out_dir
        / "prompt_predictions.csv"
    )

    manifest_path = (
        out_dir
        / "run_manifest.csv"
    )

    existing_predictions = pd.DataFrame()
    completed = set()

    if (
        resume
        and pred_path.exists()
    ):
        existing_predictions = (
            pd.read_csv(pred_path)
        )

    if (
        resume
        and manifest_path.exists()
    ):
        existing_manifest = pd.read_csv(
            manifest_path
        )

        completed = set(
            zip(
                existing_manifest[
                    "patent_id_key"
                ].astype(str),
                existing_manifest[
                    "prompt_type"
                ].astype(str),
            )
        )

    rows = (
        existing_predictions
        .to_dict("records")
        if not existing_predictions.empty
        else []
    )

    manifest_rows = []

    if (
        resume
        and manifest_path.exists()
    ):
        manifest_rows = (
            pd.read_csv(manifest_path)
            .to_dict("records")
        )

    for doc_number, doc in enumerate(
        docs,
        start=1,
    ):
        print(
            f"[{doc_number}/{len(docs)}] "
            f"{doc.patent} "
            f"{doc.patent_id}"
        )

        for (
            prompt_name,
            prompt_text,
        ) in PROMPTS.items():

            completion_key = (
                doc.patent_id_key,
                prompt_name,
            )

            if completion_key in completed:
                print(
                    f"  [skip] {prompt_name}"
                )
                continue

            request = build_request(
                prompt_text,
                doc.text,
            )

            raw = retryable_llm_call(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return strict JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": request,
                    },
                ],
                temperature=0.0,
                seed=42,
                response_format={
                    "type": "json_object"
                },
            )

            findings = (
                parse_json_response(raw)
            )

            valid_findings = 0

            for finding in findings:
                if not isinstance(
                    finding,
                    dict,
                ):
                    continue

                claim = normalize_claim(
                    finding.get(
                        "claim",
                        "",
                    )
                )

                phrase = clean_text(
                    finding.get(
                        "phrase",
                        "",
                    )
                )

                if not claim or not phrase:
                    continue

                rows.append(
                    {
                        "patent": doc.patent,
                        "patent_id": doc.patent_id,
                        "patent_id_key": (
                            doc.patent_id_key
                        ),
                        "prompt_type": (
                            prompt_name
                        ),
                        "claim": claim,
                        "phrase_within_claim": (
                            phrase
                        ),
                    }
                )

                valid_findings += 1

            manifest_rows.append(
                {
                    "patent": doc.patent,
                    "patent_id": doc.patent_id,
                    "patent_id_key": (
                        doc.patent_id_key
                    ),
                    "prompt_type": prompt_name,
                    "valid_findings": (
                        valid_findings
                    ),
                    "status": "ok",
                }
            )

            completed.add(
                completion_key
            )

            pd.DataFrame(
                rows
            ).drop_duplicates().to_csv(
                pred_path,
                index=False,
            )

            pd.DataFrame(
                manifest_rows
            ).to_csv(
                manifest_path,
                index=False,
            )

            print(
                f"  {prompt_name}: "
                f"{valid_findings} findings"
            )

    predictions = pd.DataFrame(
        rows
    )

    if predictions.empty:
        predictions = pd.DataFrame(
            columns=[
                "patent",
                "patent_id",
                "patent_id_key",
                "prompt_type",
                "claim",
                "phrase_within_claim",
            ]
        )

    predictions = (
        predictions
        .drop_duplicates()
        .reset_index(drop=True)
    )

    predictions.to_csv(
        pred_path,
        index=False,
    )

    return predictions


def phrases_match(
    predicted_phrase: str,
    ground_truth_phrase: str,
):
    """
    Conservative phrase matching.

    A match requires either:

    1. Normalized contiguous phrase containment, or
    2. At least two meaningful shared tokens AND at least 50%
       overlap relative to the shorter meaningful-token set.

    This prevents weak one-word matches such as:
        "computer" <-> "computer network"
        "means" <-> unrelated "means" phrase

    while still allowing minor wording differences.
    """

    pred_normalized = normalized_phrase(
        predicted_phrase
    )

    gt_normalized = normalized_phrase(
        ground_truth_phrase
    )

    pred_tokens = meaningful_tokens(
        predicted_phrase
    )

    gt_tokens = meaningful_tokens(
        ground_truth_phrase
    )

    common = (
        pred_tokens
        & gt_tokens
    )

    if not pred_tokens or not gt_tokens:
        return False, common, 0.0, False

    # Strongest rule: one normalized phrase occurs
    # contiguously inside the other.
    containment_match = (
        (
            pred_normalized
            and gt_normalized
            and pred_normalized
            in gt_normalized
        )
        or
        (
            pred_normalized
            and gt_normalized
            and gt_normalized
            in pred_normalized
        )
    )

    shorter_size = min(
        len(pred_tokens),
        len(gt_tokens),
    )

    overlap_ratio = (
        len(common) / shorter_size
        if shorter_size
        else 0.0
    )

    strong_overlap_match = (
        len(common) >= 2
        and overlap_ratio >= 0.5
    )

    is_match = (
        containment_match
        or strong_overlap_match
    )

    return (
        is_match,
        common,
        overlap_ratio,
        containment_match,
    )


def one_to_one_match(
    gt: pd.DataFrame,
    pred: pd.DataFrame,
):
    """
    Match each prediction to at most one GT phrase
    and each GT phrase to at most one prediction.

    Matching is restricted to:
      - same patent
      - same claim
      - conservative phrase overlap
    """

    matched_gt = set()
    matched_pred = set()
    audit = []

    claim_sets = gt["claim"].map(explicit_claim_numbers)

    for pred_index, pred_row in (
        pred.iterrows()
    ):
        candidates = gt[
            (
                gt["patent_id_key"]
                == pred_row["patent_id_key"]
            )
            &
            (
                claim_sets.map(
                    lambda numbers: str(pred_row["claim"]) in numbers
                )
            )
        ]

        best_gt_index = None
        best_common = set()
        best_overlap_ratio = 0.0
        best_containment = False

        for (
            gt_index,
            gt_row,
        ) in candidates.iterrows():

            if gt_index in matched_gt:
                continue

            (
                is_match,
                common,
                overlap_ratio,
                containment_match,
            ) = phrases_match(
                pred_row[
                    "phrase_within_claim"
                ],
                gt_row[
                    "phrase_within_claim"
                ],
            )

            if not is_match:
                continue

            # Prefer the candidate with the most
            # shared meaningful terms.
            #
            # Tie-break using overlap ratio.
            better_match = (
                len(common)
                > len(best_common)
            )

            same_common_better_ratio = (
                len(common)
                == len(best_common)
                and overlap_ratio
                > best_overlap_ratio
            )

            containment_tiebreak = (
                len(common)
                == len(best_common)
                and overlap_ratio
                == best_overlap_ratio
                and containment_match
                and not best_containment
            )

            if (
                better_match
                or same_common_better_ratio
                or containment_tiebreak
            ):
                best_gt_index = gt_index
                best_common = common
                best_overlap_ratio = (
                    overlap_ratio
                )
                best_containment = (
                    containment_match
                )

        if best_gt_index is not None:
            matched_gt.add(
                best_gt_index
            )

            matched_pred.add(
                pred_index
            )

            gt_row = gt.loc[
                best_gt_index
            ]

            audit.append(
                {
                    "prediction_index": (
                        pred_index
                    ),
                    "ground_truth_index": (
                        best_gt_index
                    ),
                    "patent": (
                        pred_row["patent"]
                    ),
                    "patent_id": (
                        pred_row["patent_id"]
                    ),
                    "claim": (
                        pred_row["claim"]
                    ),
                    "prompt_type": (
                        pred_row.get(
                            "prompt_type",
                            "",
                        )
                    ),
                    "predicted_phrase": (
                        pred_row[
                            "phrase_within_claim"
                        ]
                    ),
                    "ground_truth_phrase": (
                        gt_row[
                            "phrase_within_claim"
                        ]
                    ),
                    "common_terms": (
                        ";".join(
                            sorted(
                                best_common
                            )
                        )
                    ),
                    "common_term_count": (
                        len(best_common)
                    ),
                    "overlap_ratio": (
                        best_overlap_ratio
                    ),
                    "containment_match": (
                        int(
                            best_containment
                        )
                    ),
                    "matched": 1,
                }
            )

        else:
            audit.append(
                {
                    "prediction_index": (
                        pred_index
                    ),
                    "ground_truth_index": "",
                    "patent": (
                        pred_row["patent"]
                    ),
                    "patent_id": (
                        pred_row["patent_id"]
                    ),
                    "claim": (
                        pred_row["claim"]
                    ),
                    "prompt_type": (
                        pred_row.get(
                            "prompt_type",
                            "",
                        )
                    ),
                    "predicted_phrase": (
                        pred_row[
                            "phrase_within_claim"
                        ]
                    ),
                    "ground_truth_phrase": "",
                    "common_terms": "",
                    "common_term_count": 0,
                    "overlap_ratio": 0.0,
                    "containment_match": 0,
                    "matched": 0,
                }
            )

    matched_predictions = len(
        matched_pred
    )

    false_positives = (
        len(pred)
        - matched_predictions
    )

    missed_ground_truth = (
        len(gt)
        - len(matched_gt)
    )

    return (
        matched_predictions,
        false_positives,
        missed_ground_truth,
        audit,
        matched_gt,
    )


def metric_row(
    label: str,
    gt: pd.DataFrame,
    pred: pd.DataFrame,
):
    (
        matched_predictions,
        false_positives,
        missed_ground_truth,
        audit,
        matched_gt,
    ) = one_to_one_match(
        gt,
        pred,
    )

    precision_denominator = (
        matched_predictions
        + false_positives
    )

    recall_denominator = (
        matched_predictions
        + missed_ground_truth
    )

    precision = (
        matched_predictions
        / precision_denominator
        if precision_denominator
        else 0.0
    )

    recall = (
        matched_predictions
        / recall_denominator
        if recall_denominator
        else 0.0
    )

    f1 = (
        2
        * precision
        * recall
        / (
            precision
            + recall
        )
        if precision + recall
        else 0.0
    )

    return (
        {
            "prompt_type": label,
            "predictions": len(pred),
            "matched_predictions": (
                matched_predictions
            ),
            "false_positives": (
                false_positives
            ),
            "ground_truth_terms": (
                len(gt)
            ),
            "ground_truth_retrieved": (
                len(matched_gt)
            ),
            "missed_ground_truth": (
                missed_ground_truth
            ),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        audit,
        matched_gt,
    )


def evaluate(
    gt: pd.DataFrame,
    predictions: pd.DataFrame,
    out_dir: Path,
) -> None:
    patent_keys = set(
        predictions[
            "patent_id_key"
        ].astype(str)
    )

    gt_eval = gt[
        gt[
            "patent_id_key"
        ].astype(str).isin(
            patent_keys
        )
    ].copy()

    metric_rows = []
    audits = []

    for prompt_name in PROMPTS:
        pred = (
            predictions[
                predictions[
                    "prompt_type"
                ]
                == prompt_name
            ]
            .copy()
            .reset_index(drop=True)
        )

        (
            row,
            audit,
            _,
        ) = metric_row(
            prompt_name,
            gt_eval,
            pred,
        )

        metric_rows.append(row)
        audits.extend(audit)

    union_columns = [
        "patent",
        "patent_id",
        "patent_id_key",
        "claim",
        "phrase_within_claim",
    ]

    union_predictions = (
        predictions[
            union_columns
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    (
        overall,
        overall_audit,
        overall_matched,
    ) = metric_row(
        "ALL_9_PROMPTS",
        gt_eval,
        union_predictions,
    )

    pd.DataFrame(
        [overall]
    ).to_csv(
        out_dir
        / "overall_all_prompts.csv",
        index=False,
    )

    pd.DataFrame(
        overall_audit
    ).to_csv(
        out_dir
        / "overall_matches.csv",
        index=False,
    )

    leave_one_out = []

    for prompt_name in PROMPTS:
        kept = (
            predictions[
                predictions[
                    "prompt_type"
                ]
                != prompt_name
            ][union_columns]
            .drop_duplicates()
            .reset_index(drop=True)
        )

        (
            row,
            _,
            matched,
        ) = metric_row(
            f"WITHOUT_{prompt_name}",
            gt_eval,
            kept,
        )

        row["removed_prompt"] = (
            prompt_name
        )

        row[
            "delta_precision_vs_all"
        ] = (
            row["precision"]
            - overall["precision"]
        )

        row[
            "delta_recall_vs_all"
        ] = (
            row["recall"]
            - overall["recall"]
        )

        row[
            "delta_f1_vs_all"
        ] = (
            row["f1"]
            - overall["f1"]
        )

        row[
            "unique_gt_terms_lost"
        ] = max(
            0,
            len(overall_matched)
            - len(matched),
        )

        leave_one_out.append(
            row
        )

    metrics_df = pd.DataFrame(
        metric_rows
    )

    metrics_df.to_csv(
        out_dir
        / "prompt_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        audits
    ).to_csv(
        out_dir
        / "prompt_matches.csv",
        index=False,
    )

    loo_df = pd.DataFrame(
        leave_one_out
    )

    loo_df.to_csv(
        out_dir
        / "leave_one_prompt_out.csv",
        index=False,
    )

    print(
        "\nPER-PROMPT METRICS\n"
    )

    print(
        metrics_df[
            [
                "prompt_type",
                "predictions",
                "matched_predictions",
                "precision",
                "ground_truth_retrieved",
                "recall",
                "f1",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nALL 9 PROMPTS\n"
    )

    print(
        pd.DataFrame(
            [overall]
        ).to_string(
            index=False
        )
    )

    print(
        "\nLEAVE-ONE-PROMPT-OUT\n"
    )

    print(
        loo_df[
            [
                "removed_prompt",
                "delta_precision_vs_all",
                "delta_recall_vs_all",
                "delta_f1_vs_all",
                "unique_gt_terms_lost",
            ]
        ].to_string(
            index=False
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--patent-dir",
        type=Path,
        default=(
            ROOT
            / "evaluation"
            / "prompt_training_patent_docs"
        ),
    )

    parser.add_argument(
        "--lawsuit",
        type=Path,
        default=(
            ROOT
            / "evaluation"
            / "data"
            / "lawsuit_normalized.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "evaluation"
            / "output_prompt_training"
        ),
    )

    parser.add_argument(
        "--max-patents",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ground_truth = load_lawsuit(
        args.lawsuit
    )

    if args.evaluate_only:
        prediction_path = (
            args.output_dir
            / "prompt_predictions.csv"
        )

        if not prediction_path.exists():
            raise FileNotFoundError(
                prediction_path
            )

        predictions = pd.read_csv(
            prediction_path
        )

        # Make sure types are normalized again
        # when loading from CSV.
        predictions["patent_id_key"] = (
            predictions["patent_id"]
            .map(normalize_patent_id)
        )

        predictions["claim"] = (
            predictions["claim"]
            .map(normalize_claim)
        )

        predictions[
            "phrase_within_claim"
        ] = (
            predictions[
                "phrase_within_claim"
            ]
            .map(clean_text)
        )

    else:
        docs = load_patent_docs(
            args.patent_dir
        )

        ground_truth_keys = set(
            ground_truth[
                "patent_id_key"
            ]
        )

        docs = [
            doc
            for doc in docs
            if doc.patent_id_key
            in ground_truth_keys
        ]

        if args.max_patents:
            docs = docs[
                : args.max_patents
            ]

        if not docs:
            raise RuntimeError(
                "No downloaded patent "
                "documents overlap the "
                "lawsuit ground truth."
            )

        predictions = run_prompts(
            docs,
            args.output_dir,
            resume=not args.no_resume,
        )

    evaluate(
        ground_truth,
        predictions,
        args.output_dir,
    )


if __name__ == "__main__":
    main()