# PatentNerd Prompt Evaluation

This directory contains the evaluation used to measure the contribution of
the nine original PatentNerd prompt types.

## What it does

`run_prompt_type_training.py`:

- runs the nine PatentNerd prompts independently
- calculates precision, recall, and F1 for each prompt
- calculates performance for the union of all nine prompts
- performs leave-one-prompt-out ablation
- measures the unique ground-truth terms contributed by each prompt

Prompt 10 / claim-scope broadening is excluded from this analysis.

## Current results

Using the union of all nine prompts:

- Precision: 2.15%
- Recall: 48.97%
- F1: 4.12%

The leave-one-prompt-out results are stored in:

`output_prompt_training/leave_one_prompt_out.csv`

## Local evaluation data

The full evaluation requires local source data that is not committed to the
repository:

- `evaluation/data/lawsuit_normalized.csv`
- `evaluation/prompt_training_patent_docs/`

These files should remain local unless approved for publication.

## Re-evaluate existing predictions

## Re-evaluate existing predictions

```bash
python evaluation/run_prompt_type_training.py --evaluate-only
```

This re-scores the existing predictions in
`output_prompt_training/prompt_predictions.csv` without making new model calls.