"""Apply one final-marker parser to saved runs; keep original raw artifacts."""
import csv
import hashlib
import json
import sys
from pathlib import Path

from answer_parsing_v2 import parse_final
from data import load_train_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CS5494_evaluate import matches


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


refs = {r['Sample_id']: r for r in load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'validation')}
for run in sorted((ROOT/'artifacts/optimization_v2').iterdir()):
    if not run.is_dir() or not (run/'experiment.json').exists():
        continue
    spec = json.loads((run/'experiment.json').read_text())
    if 'validation_ids' not in spec:
        continue
    ids = set(spec['validation_ids'])
    for trace in run.glob('trace_*.jsonl'):
        rows = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
        if len(rows) != len(ids) or {r['Sample_id'] for r in rows} != ids:
            continue
        dest = run/'normalized'
        dest.mkdir(exist_ok=True)
        method = trace.stem.removeprefix('trace_')
        preds, changes, metrics = [], [], []
        for r in rows:
            answer = parse_final(r['Raw_answer'], r['Task'])
            preds.append(dict(Sample_id=r['Sample_id'], Answer=answer))
            if answer != r['Answer']:
                changes.append(dict(Sample_id=r['Sample_id'], Original=r['Answer'], Parsed=answer))
        for task in ('qa','rag','math','overall'):
            pairs = [(r,p) for r,p in zip(rows,preds) if task in (r['Task'],'overall')]
            correct = sum(matches(r['Task'], p['Answer'], refs[r['Sample_id']]) for r,p in pairs)
            metrics.append(dict(Task=task, Correct=correct, Total=len(pairs), Accuracy=correct/len(pairs)))
        write(dest/f'predictions_{method}_validation.csv', preds)
        write(dest/f'metrics_{method}_validation.csv', metrics)
        if changes:
            write(dest/f'parser_changes_{method}.csv', changes)
        (dest/f'provenance_{method}.json').write_text(json.dumps(dict(
            source=trace.name, source_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            parser_sha256=hashlib.sha256((ROOT/'src/answer_parsing_v2.py').read_bytes()).hexdigest(),
            changed_rows=len(changes)), indent=2), encoding='utf-8')
        print(run.name, method, metrics)
