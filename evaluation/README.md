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



## Custom Prompt Evaluation

The evaluation framework supports testing individual prompts and
combinations of independent prompts against selected training patents.

### Ground Truth

Both normalized CSV files and Excel workbooks are supported.

Excel workbooks may contain the following columns:

- Patent
- Patent No.
- Claim No.
- Terms in Claim Construction

The evaluator normalizes patent identifiers, forward-fills grouped
patent identities, removes blank terms and duplicate entries, and
supports explicitly numbered claim lists and ranges.

Each distinct ground-truth entry can be matched at most once.

### Select Training Patents

Run the following commands from the repository root.

```bash
GT="evaluation/data/terms_claim_construction_yuge_nov30.xlsx"

IDS="6014137,5507412,6034652,5181181,6313749,5684863,4875154,5822737,6155840,5938691"
```

Place the ground-truth workbook in evaluation/data/ before running
the experiments. These datasets are not included in Git.

### Verify Ground-Truth Coverage

```bash
python evaluation/check_ground_truth_coverage.py \
  --ground-truth "$GT" \
  --patent-ids "$IDS"
```

For the November 30 workbook and the ten selected patents,
the current expected counts are:

- Nonblank ground-truth entries: 61
- Duplicate entries removed: 1
- Distinct ground-truth entries: 60
- Selected patents: 10

These counts are specific to this workbook version and remain
subject to confirmation of the dataset annotations.

### Test an Individual Prompt

Save the prompt as a text file in evaluation/custom_prompts/.

```bash
python evaluation/test_custom_prompt.py \
  --prompt-file evaluation/custom_prompts/prompt1.txt \
  --ground-truth "$GT" \
  --patent-ids "$IDS" \
  --output-dir evaluation/output_prompt1
```

Replace prompt1.txt with the actual prompt filename.

### Test Multiple Independent Prompts

```bash
python evaluation/test_prompt_set.py \
  --prompts \
    evaluation/custom_prompts/prompt1.txt \
    evaluation/custom_prompts/prompt2.txt \
  --ground-truth "$GT" \
  --patent-ids "$IDS" \
  --output-dir evaluation/output_combined
```

Each prompt is executed independently against every selected patent.

The script reports precision, recall and F1 for each individual
prompt and for the deduplicated union of their predictions.

Prompts are not merged into a single model request.

### Evaluation Outputs

The individual prompt evaluator produces:

- predictions.csv
- metrics.csv
- matches.csv
- run_manifest.csv

The prompt-set evaluator produces:

- predictions_by_prompt.csv
- combined_predictions.csv
- metrics.csv
- matches_by_prompt.csv
- combined_matches.csv
- run_manifest.csv

The metrics.csv file includes the ground-truth denominator,
prediction count, true positives, false positives, false negatives,
precision, recall and F1.

Incomplete or failed model runs do not produce final metrics.

### Model Configuration

Both scripts read the repository-root .env configuration:

- OPENAI_API_KEY
- OPENAI_API_BASE
- OPENAI_MODEL

The temperature is set to zero to reduce run-to-run variability,
although identical responses are not guaranteed.

Use --model to override the configured model for an experiment.

Use a separate output directory for each repeated experiment
to preserve previous results.



## False Negative Analysis

The evaluation framework automatically exports individual
false-negative cases after each successful experiment.

### Automatic Reports

Single-prompt evaluation produces:

- false_negatives.csv

Multiple-prompt evaluation produces:

- false_negatives_by_prompt.csv
- combined_false_negatives.csv

Each report includes:

- Patent name and number
- Associated claim numbers
- Missed ground-truth phrase
- Model predictions from relevant claims
- Number of relevant claim predictions
- Preliminary diagnostic category
- Review notes for manual error analysis

The diagnostic categories provide starting points for manual
investigation rather than definitive explanations of model errors.

### Analyze Previous Experiments

Existing prediction files can be analyzed without making
additional LLM calls.

From the repository root, define the ground-truth workbook
and the patent IDs used in the original experiment:

```bash
GT="evaluation/data/Terms in claim construction.xlsx"

IDS="6014137,5507412,6034652,5181181,6313749,5684863,4875154,5822737,6155840,5938691"
```

For an existing single-prompt experiment:

```bash
python evaluation/analyze_false_negatives.py \
  --predictions evaluation/output_custom_prompt/predictions.csv \
  --ground-truth "$GT" \
  --patent-ids "$IDS" \
  --output-dir evaluation/output_false_negative_analysis
```

For an existing multiple-prompt experiment:

```bash
python evaluation/analyze_false_negatives.py \
  --predictions evaluation/output_prompt_set/predictions_by_prompt.csv \
  --ground-truth "$GT" \
  --patent-ids "$IDS" \
  --output-dir evaluation/output_false_negative_analysis
```

Replace the prediction path with the actual experiment's
prediction file. Use the corresponding ground-truth dataset
and all patent IDs evaluated in that experiment.

The standalone analyzer generates:

- false_negatives_by_prompt.csv
- combined_false_negatives.csv
- false_negatives_by_patent.csv
- error_category_summary.csv
- metrics.csv

The analyzer uses the existing one-to-one matching methodology
and does not make additional model calls.

If an experiment has failed model calls, the analyzer rejects
the incomplete run when its manifest is available. Without a
manifest, experiment completeness cannot be verified.
