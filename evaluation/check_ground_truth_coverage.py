#!/usr/bin/env python3
"""Explain GT denominators for a selected training patent set; makes no model calls."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from run_prompt_type_training import load_lawsuit, load_patent_docs, normalize_patent_id

HERE = Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--patent-dir', type=Path, default=HERE/'prompt_training_patent_docs')
    p.add_argument('--ground-truth', type=Path, default=HERE/'data/lawsuit_normalized.csv')
    p.add_argument('--patent-ids', default=None, help='Optional comma-separated patent IDs, for a subset of the patent directory')
    p.add_argument('--output-dir', type=Path, default=HERE/'output_ground_truth_coverage')
    a=p.parse_args()
    docs=load_patent_docs(a.patent_dir)
    if a.patent_ids:
        wanted={normalize_patent_id(v) for v in a.patent_ids.split(',') if v.strip()}
        absent=wanted-{d.patent_id_key for d in docs}
        if absent: raise ValueError(f'Selected IDs not present in patent directory: {sorted(absent)}')
        docs=[d for d in docs if d.patent_id_key in wanted]
    raw=pd.read_csv(a.ground_truth) if a.ground_truth.suffix.lower()=='.csv' else pd.read_excel(a.ground_truth)
    gt_before_dedup = load_lawsuit(
        a.ground_truth,
        deduplicate=False,
    )
    gt=load_lawsuit(a.ground_truth)
    doc_keys={d.patent_id_key for d in docs}
    doc_labels={d.patent_id_key:f'{d.patent} / {d.patent_id}' for d in docs}
    selected=gt[gt.patent_id_key.isin(doc_keys)].copy()
    selected_before_dedup = gt_before_dedup[
        gt_before_dedup.patent_id_key.isin(doc_keys)
    ].copy()
    missing=gt[~gt.patent_id_key.isin(doc_keys)].copy()
    by_patent=gt.groupby('patent_id_key').size().to_dict()
    report=pd.DataFrame([{'patent':d.patent,'document_id':d.patent_id,'normalized_id':d.patent_id_key,'ground_truth_terms_used':by_patent.get(d.patent_id_key,0)} for d in docs])
    a.output_dir.mkdir(parents=True,exist_ok=True)
    report.to_csv(a.output_dir/'per_patent_coverage.csv',index=False)
    selected.to_csv(a.output_dir/'ground_truth_used.csv',index=False)
    missing.to_csv(a.output_dir/'ground_truth_not_in_selected_patents.csv',index=False)
    print('GROUND TRUTH COVERAGE')
    print('Raw source rows:',len(raw))
    print('Normalized/deduplicated nonblank ground truth:',len(gt))
    print('Selected patent documents:',len(docs))
    print(
        'Selected nonblank source terms:',
        len(selected_before_dedup),
    )
    print(
        'Selected duplicate terms removed:',
        len(selected_before_dedup) - len(selected),
    )
    print('Ground-truth terms included in evaluation:',len(selected))
    print('Ground-truth terms outside selected patent set:',len(missing))
    print('Selected documents without GT:',int((report.ground_truth_terms_used==0).sum()))
    print('\nPer-patent counts:\n'+report.to_string(index=False))
    print('\nSaved to:',a.output_dir)
if __name__=='__main__':main()
