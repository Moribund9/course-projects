"""Round-two, validation-only prompt/retrieval experiments with saved raw traces."""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import shutil
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from data import load_train_split
from inference import load_model
from prompts import build_messages
from answer_parsing_v2 import parse_final

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CS5494_evaluate import matches

REVISION = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'


def instruction(task):
    if task == 'math':
        return ('Solve the word problem step by step. Identify all quantities and relationships, '
                'calculate carefully, and check the result against the question. '
                'End with a separate line FINAL: <number>.')
    if task == 'qa':
        return ('Answer the question accurately. For code expressions, work through Python 3 semantics '
                'carefully, including operand return values and container types. You may reason briefly. '
                'End with FINAL: followed only by the requested name, phrase, or Python value.')
    return ('Use only the supplied passages to answer the question. Check exact entities, dates, '
            'numbers and units. Return the complete answer span needed to answer the question, '
            'including all requested parts. Do not add an explanation. '
            'If the passages do not support an answer to the exact question, return UNANSWERABLE.')


def user_text(row):
    return ((f"Context:\n{row['Context']}\n\n" if row['Task'] == 'rag' else '')
            + f"Question: {row['Question']}")


class Retrieval:
    def __init__(self, train):
        self.bank = {}
        for task in ('qa', 'rag', 'math'):
            rows = [r for r in train if r['Task'] == task]
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents='unicode')
            matrix = vectorizer.fit_transform([r['Question'] for r in rows])
            self.bank[task] = rows, vectorizer, matrix

    def select(self, row, k=3):
        rows, vec, matrix = self.bank[row['Task']]
        sims = (matrix @ vec.transform([row['Question']]).T).toarray().ravel()
        indices = sorted(range(len(rows)), key=lambda i: (-sims[i], rows[i]['Sample_id']))[:k]
        return [rows[i] for i in indices]


def messages(row, examples, profile='exploratory'):
    if profile == 'taskaware' and row['Task'] != 'math':
        return build_messages(row, examples)
    result = [dict(role='system', content=instruction(row['Task']))]
    for example in examples:
        result.extend([dict(role='user', content=user_text(example)),
                       dict(role='assistant', content=('FINAL: ' if row['Task'] != 'rag' else '') + example['Answer'])])
    result.append(dict(role='user', content=user_text(row)))
    return result


def parse(raw, task):
    return parse_final(raw, task)


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=['reasoned', 'retrieved'], default=['reasoned', 'retrieved'])
    parser.add_argument('--per-task', type=int, help='Seeded validation screen; omit for full validation')
    parser.add_argument('--adapter')
    parser.add_argument('--profile', choices=['exploratory','taskaware'], default='taskaware')
    parser.add_argument('--model-path', default='Qwen/Qwen2.5-3B-Instruct')
    parser.add_argument('--revision', default=REVISION)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output_dir/'source_snapshot.py')
    train = load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'train')
    rows = load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'validation')
    if args.per_task:
        rng = random.Random(20261117)
        rows = [r for task in ('qa','rag','math') for r in rng.sample([r for r in rows if r['Task']==task], args.per_task)]
    assert not ({r['Sample_id'] for r in train} & {r['Sample_id'] for r in rows})
    spec = dict(model=args.model_path, revision=args.revision, adapter=args.adapter, profile=args.profile,
                methods=args.methods, validation_ids=[r['Sample_id'] for r in rows],
                math_tokens=512, qa_tokens=192, rag_tokens=96, max_input_tokens=4096,
                selection='train-only question TF-IDF word uni/bigrams top 3', seed=20261117,
                test_policy='No test labels or inputs loaded; round1 test has previously been inspected.',
                source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                               for f in ['src/optimize_inference.py','src/answer_parsing_v2.py','src/prompts.py','src/inference.py','src/data.py','CS5494_evaluate.py']})
    (args.output_dir/'experiment.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    retriever = Retrieval(train)
    tokenizer, model = load_model(spec['model'], args.revision, True, args.adapter, True)
    for method in args.methods:
        traces = []
        started = time.perf_counter()
        with (args.output_dir/f'trace_{method}.jsonl').open('x', encoding='utf-8') as stream:
            for i, row in enumerate(rows, 1):
                examples = retriever.select(row) if method == 'retrieved' else []
                while True:
                    text = tokenizer.apply_chat_template(messages(row, examples, args.profile), tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
                    if inputs.input_ids.shape[1] <= 4096:
                        break
                    if not examples:
                        raise ValueError('Query exceeds input cap; refusing silent truncation')
                    examples.pop()
                inputs = inputs.to(model.device)
                budget = {'math':512, 'qa':192, 'rag':96}[row['Task']]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=budget,
                                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-tick
                new = output[0, inputs.input_ids.shape[1]:]
                raw = tokenizer.decode(new, skip_special_tokens=True).strip()
                answer = parse(raw, row['Task'])
                trace = dict(Sample_id=row['Sample_id'], Task=row['Task'], Answer=answer, Raw_answer=raw,
                             Correct=matches(row['Task'], answer, row), runtime_sec=elapsed,
                             input_tokens=inputs.input_ids.shape[1], output_tokens=len(new),
                             hit_output_cap=len(new)>=budget, example_ids=[r['Sample_id'] for r in examples],
                             peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2)
                traces.append(trace)
                stream.write(json.dumps(trace, ensure_ascii=False)+'\n')
                stream.flush()
                if i==1 or i%25==0 or i==len(rows):
                    print(f'{method} {i}/{len(rows)} correct={sum(r["Correct"] for r in traces)}', flush=True)
        save_csv(args.output_dir/f'predictions_{method}_validation.csv', [{k:r[k] for k in ('Sample_id','Answer')} for r in traces])
        metrics=[]
        for task in ('qa','rag','math','overall'):
            subset=[r for r in traces if task in (r['Task'],'overall')]
            correct=sum(r['Correct'] for r in subset)
            metrics.append(dict(Task=task,Correct=correct,Total=len(subset),Accuracy=correct/len(subset)))
        save_csv(args.output_dir/f'metrics_{method}_validation.csv', metrics)
        (args.output_dir/f'runtime_{method}.json').write_text(json.dumps(dict(wall_time_sec=time.perf_counter()-started,
            output_cap_count=sum(r['hit_output_cap'] for r in traces), rows=len(traces)), indent=2), encoding='utf-8')
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
