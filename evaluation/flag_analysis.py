
"""Diagnostic attribution reports without changing prediction scoring."""

import re

import pandas as pd


KEYS = [
    "patent",
    "patent_id",
    "claim",
    "predicted_phrase",
]

AUDIT_FIELDS = [
    "prediction_index",
    "ground_truth_index",
    *KEYS,
    "prompt_type",
    "ground_truth_phrase",
    "common_terms",
    "common_term_count",
    "overlap_ratio",
    "containment_match",
    "matched",
]

TRACE_FIELDS = [
    *KEYS,
    "prompt_type",
    "criterion_id",
    "criterion_text",
    "reported_criterion_id",
    "claim_clause",
    "reason",
    "clause_in_document",
    "phrase_in_clause",
]

KINDS = [
    "false_positives",
    "flag_attribution",
    "false_positive_flags",
    "flag_summary",
]

REPORT_FILES = [
    prefix + kind + suffix + ".csv"
    for kind in KINDS
    for prefix, suffix in [
        ("", ""),
        ("", "_by_prompt"),
        ("combined_", ""),
    ]
]


def criterion_map(prompt):
    """Read labelled criteria from a prompt."""

    criteria = {}

    for key, value in re.findall(
        r"(?m)^\s*(?:[-*]\s*)?\[(C\d+)\][ \t]+([^\n]+)",
        prompt,
    ):
        if key in criteria:
            raise ValueError(f"Duplicate criterion: {key}")

        criteria[key] = value.strip()

    if not criteria:
        raise ValueError(
            "Trace mode requires labelled criteria, "
            "e.g. [C1] Scope ambiguity."
        )

    return criteria


def capture_flags(prediction, finding, criteria, document):
    """Preserve attribution separately from scored predictions."""

    ids = finding.get("criterion_ids", [])

    if not isinstance(ids, list):
        ids = [ids]

    ids = list(dict.fromkeys(
        str(i).strip() for i in ids
    )) or [""]

    clause = str(
        finding.get("claim_clause") or ""
    ).strip()

    phrase = prediction["phrase_within_claim"]

    def norm(text):
        return " ".join(text.split())

    return [
        {
            "patent": prediction["patent"],
            "patent_id": prediction["patent_id"],
            "claim": prediction["claim"],
            "predicted_phrase": phrase,
            "prompt_type": prediction["prompt_type"],
            "criterion_id": (
                i if i in criteria else "UNATTRIBUTED"
            ),
            "criterion_text": criteria.get(i, ""),
            "reported_criterion_id": i,
            "claim_clause": clause,
            "reason": str(finding.get("reason") or ""),
            "clause_in_document": bool(
                clause and norm(clause) in norm(document)
            ),
            "phrase_in_clause": bool(
                clause and norm(phrase) in norm(clause)
            ),
        }
        for i in ids
    ]


def export_reports(
    audit,
    traces,
    output_dir,
    trace=False,
    combined=False,
    by_prompt=False,
):
    """Export false positives and optional criterion diagnostics."""

    prefix = "combined_" if combined else ""
    suffix = "_by_prompt" if by_prompt else ""

    def save(frame, name):
        frame.to_csv(
            output_dir / (prefix + name + suffix + ".csv"),
            index=False,
        )

    scored = pd.DataFrame(
        audit,
        columns=AUDIT_FIELDS,
    )

    # Standard false-positive extraction.
    save(
        scored[scored["matched"] == 0],
        "false_positives",
    )

    if not trace:
        return

    metadata = pd.DataFrame(
        traces,
        columns=TRACE_FIELDS,
    ).drop_duplicates()

    keys = KEYS if combined else KEYS + ["prompt_type"]

    flags = metadata.merge(
        scored[keys + ["matched", "ground_truth_phrase"]],
        on=keys,
        how="left",
        validate="many_to_one",
    )

    if flags["matched"].isna().any():
        raise RuntimeError(
            "Flag attribution could not be matched "
            "to the scoring audit."
        )

    if len(scored) != len(flags[keys].drop_duplicates()):
        raise RuntimeError(
            "Some scored predictions have no attribution record."
        )

    flags["result"] = flags["matched"].map({
        1: "TP",
        0: "FP",
    })

    save(flags, "flag_attribution")

    save(
        flags[flags["matched"] == 0],
        "false_positive_flags",
    )

    # Count each prediction once within each criterion.
    groups = [
        "prompt_type",
        "criterion_id",
        "criterion_text",
    ]

    unique = flags.drop_duplicates(groups + KEYS)

    summary = unique.groupby(
        groups,
        dropna=False,
    ).agg(
        predictions=("matched", "size"),
        true_positives=("matched", "sum"),
    ).reset_index()

    summary["false_positives"] = (
        summary["predictions"]
        - summary["true_positives"]
    )

    summary["precision"] = (
        summary["true_positives"]
        / summary["predictions"]
    )

    save(summary, "flag_summary")
