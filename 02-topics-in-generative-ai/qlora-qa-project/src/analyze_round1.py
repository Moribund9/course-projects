"""Audit saved validation errors without generating or changing predictions."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CS5494_evaluate import matches, number
from data import load_train_split


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    source = ROOT / 'artifacts/notebook_runs/qlora_20261117_165831_212020/evaluation'
    dest = ROOT / 'artifacts/round1_error_analysis'
    dest.mkdir(exist_ok=True)
    rows = load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'validation')
    annotations = {r[0]: r[1:] for r in json.loads((ROOT/'configs/round1_case_annotations.json').read_text(encoding='utf-8'))}
    cases, detail, totals = [], [], Counter()
    for method in ('baseline', 'nshot', 'lora'):
        file = source / f'debug_{method}_validation.csv'
        if not file.exists():
            file = ROOT / f'artifacts/debug_{method}_validation.csv'
        debug = {r['Sample_id']: r for r in csv.DictReader(file.open(encoding='utf-8-sig'))}
        assert set(debug) == {r['Sample_id'] for r in rows}
        # Baseline's saved raw outputs were re-parsed in the original round.
        pred_file = source / f'predictions_{method}_validation.csv'
        if not pred_file.exists():
            pred_file = ROOT / f'artifacts/predictions_{method}_validation.csv'
        preds = {r['Sample_id']: r['Answer'] for r in csv.DictReader(pred_file.open(encoding='utf-8-sig'))}
        for r in rows:
            sid, task = r['Sample_id'], r['Task']
            answer, raw = preds[sid], debug[sid]['Raw_answer']
            correct = matches(task, answer, r)
            if correct:
                category = 'correct'
            elif task == 'rag':
                category = ('false_abstention' if answer.strip().upper() == 'UNANSWERABLE'
                            else 'answered_unanswerable' if r['Answer'] == 'UNANSWERABLE'
                            else 'answer_span_or_content_mismatch')
            elif task == 'math':
                category = 'wrong_numeric_value' if number(answer) is not None else 'non_numeric_output'
            else:
                category = 'qa_reference_mismatch'
            totals[method, task, category] += 1
            item = dict(method=method, Sample_id=sid, Task=task, Correct=correct,
                        Category=category, Question=r['Question'], Context=r['Context'],
                        Reference=r['Answer'], Accepted_answers=r['Accepted_answers'],
                        Prediction=answer, Raw_answer=raw)
            detail.append(item)
            if method == 'lora' and sid in annotations:
                assert not correct
                label, evidence = annotations[sid]
                cases.append({**item, 'Reviewed_category': label, 'Evidence_and_limits': evidence})
    write(dest/'validation_audit.csv', detail)
    write(dest/'error_categories.csv', [dict(method=m, task=t, category=c, count=n) for (m,t,c),n in sorted(totals.items())])
    write(dest/'reviewed_cases.csv', cases)
    assert len(cases) == 12
    print(f'Saved {len(detail)} audited rows and {len(cases)} reviewed errors to {dest}')


if __name__ == '__main__':
    main()
