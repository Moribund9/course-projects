"""Build aligned old/new validation comparisons from saved predictions."""
import csv
import json
import sys
from pathlib import Path

from data import load_train_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CS5494_evaluate import matches
DEST = ROOT/'artifacts/optimization_v2'
REFS = {r['Sample_id']:r for r in load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'validation')}


def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


screen_ids = set(json.loads((DEST/'screen_base/experiment.json').read_text())['validation_ids'])
sources = {
    'Round1 baseline 3B': ROOT/'artifacts/predictions_baseline_validation.csv',
    'Round1 fixed 2-shot 3B': ROOT/'artifacts/predictions_nshot_validation.csv',
    'Round1 QLoRA 3B': ROOT/'artifacts/notebook_runs/qlora_20261117_165831_212020/evaluation/predictions_lora_validation.csv',
    'Optimized baseline 3B': DEST/'full_base/normalized/predictions_reasoned_validation.csv',
}
if (DEST/'full_7b/normalized/predictions_reasoned_validation.csv').exists():
    sources['Optimized baseline 7B'] = DEST/'full_7b/normalized/predictions_reasoned_validation.csv'
if (DEST/'task_router/predictions_task_router_validation.csv').exists():
    sources['Task router 3B (offline composition)'] = DEST/'task_router/predictions_task_router_validation.csv'
full, screen, correct_by_method = [], [], {}
for name, path in sources.items():
    rows = read(path)
    assert len(rows)==907 and {r['Sample_id'] for r in rows}==set(REFS)
    correctness = {r['Sample_id']: matches(REFS[r['Sample_id']]['Task'],r['Answer'],REFS[r['Sample_id']]) for r in rows}
    correct_by_method[name] = correctness
    for subset, output in ((set(REFS), full), (screen_ids, screen)):
        record = {'Method':name, 'Rows':len(subset)}
        for task in ('qa','rag','math','overall'):
            ids = [sid for sid in subset if task in (REFS[sid]['Task'],'overall')]
            record[task] = sum(correctness[sid] for sid in ids)/len(ids)
        output.append(record)
candidate = DEST/'screen_7b/normalized/metrics_reasoned_validation.csv'
if candidate.exists() and 'Optimized baseline 7B' not in sources:
    m = {r['Task']:float(r['Accuracy']) for r in read(candidate)}
    screen.append(dict(Method='Candidate 7B (screen only)',Rows=180,**m))
write(DEST/'comparison_full_validation.csv',full)
write(DEST/'comparison_same_screen.csv',screen)
pairs=[]
for task in ('qa','rag','math','overall'):
    ids = [sid for sid in REFS if task in (REFS[sid]['Task'],'overall')]
    old,new = correct_by_method['Round1 baseline 3B'], correct_by_method['Optimized baseline 3B']
    pairs.append(dict(Task=task,Total=len(ids),Fixed=sum(new[sid] and not old[sid] for sid in ids),
                      Regressed=sum(old[sid] and not new[sid] for sid in ids),
                      Both_correct=sum(old[sid] and new[sid] for sid in ids)))
write(DEST/'paired_baseline_changes.csv',pairs)
cases=read(ROOT/'artifacts/round1_error_analysis/reviewed_cases.csv')
raw={r['Sample_id']:r for r in map(json.loads,(DEST/'full_base/trace_reasoned.jsonl').read_text(encoding='utf-8').splitlines())}
write(DEST/'reviewed_cases_after_optimization.csv',[
    dict(Sample_id=r['Sample_id'],Task=r['Task'],Question=r['Question'],
         Reference=r['Reference'],Old_LoRA=r['Prediction'],
         New_base=raw[r['Sample_id']]['Answer'],New_correct=raw[r['Sample_id']]['Correct'],
         New_raw=raw[r['Sample_id']]['Raw_answer']) for r in cases])
resources = []
for run_name in ('full_base','full_7b'):
    run = DEST/run_name
    if not (run/'runtime_reasoned.json').exists():
        continue
    runtime = json.loads((run/'runtime_reasoned.json').read_text())
    traces = [json.loads(line) for line in (run/'trace_reasoned.jsonl').read_text(encoding='utf-8').splitlines()]
    for task in ('qa','rag','math','overall'):
        selected = [r for r in traces if task in (r['Task'],'overall')]
        resources.append(dict(run=run_name,task=task,rows=len(selected),
            mean_output_tokens=sum(r['output_tokens'] for r in selected)/len(selected),
            generation_seconds=sum(r['runtime_sec'] for r in selected),
            peak_gpu_mib=max(r['peak_gpu_memory_mb'] for r in selected),
            output_cap_count=sum(r['hit_output_cap'] for r in selected)))
write(DEST/'runtime_by_task.csv',resources)
print(json.dumps(full,indent=2))
print(json.dumps(screen,indent=2))
