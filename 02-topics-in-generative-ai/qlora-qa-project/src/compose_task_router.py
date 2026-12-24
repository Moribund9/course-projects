"""Validation-only offline task router; selects sources by Task, never correctness."""
import csv
import hashlib
import json
from pathlib import Path

from data import load_train_split

ROOT = Path(__file__).resolve().parents[1]
old = ROOT/'artifacts/notebook_runs/qlora_20261117_165831_212020/evaluation/predictions_lora_validation.csv'
base = ROOT/'artifacts/optimization_v2/full_base/normalized/predictions_reasoned_validation.csv'
dest = ROOT/'artifacts/optimization_v2/task_router'
dest.mkdir(exist_ok=False)
rows = load_train_split(ROOT/'dataset.zip',ROOT/'CS5494_train_val_split.csv','validation')
ids = {r['Sample_id'] for r in rows}
sources = {}
for name,path in [('lora',old),('base_reasoning',base)]:
    with path.open(encoding='utf-8-sig',newline='') as f:
        records = list(csv.DictReader(f))
    assert len(records)==len(ids) and {r['Sample_id'] for r in records}==ids
    sources[name]={r['Sample_id']:r['Answer'] for r in records}
policy = {'qa':'lora','rag':'lora','math':'base_reasoning'}
manifest = dict(policy=policy, decision_basis='Task-level validation screening; no per-example correctness routing',
    interpretation='Offline composition of real saved predictions, not a newly trained adapter; no measured end-to-end routing runtime',
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (old,base)})
(dest/'routing_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
with (dest/'predictions_task_router_validation.csv').open('x',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['Sample_id','Answer'])
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(Sample_id=row['Sample_id'],Answer=sources[policy[row['Task']]][row['Sample_id']]))
print(dest)
