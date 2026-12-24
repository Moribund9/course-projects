"""Run the 3B task router on GPU; no reference answers enter model prompts."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from data import load_inference_split, stratified_sample
from inference import generate_answer, load_model
from optimize_inference import messages
from answer_parsing_v2 import parse_final

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = load_inference_split(ROOT/'dataset.zip',ROOT/'CS5494_train_val_split.csv',args.split)
    if args.limit:
        rows = stratified_sample(rows,args.limit)
    adapter = ROOT/'artifacts/notebook_runs/qlora_20261117_165831_212020/lora_adapter'
    spec = dict(model='Qwen/Qwen2.5-3B-Instruct',revision='aa8e72537993ba99e69dfaafa59ed015b17504d1',
                adapter=str(adapter),split=args.split,ids=[r['Sample_id'] for r in rows],
                policy={'math':'base with stepwise reasoning, 512 tokens','qa':'round1 adapter and prompt, 64 tokens',
                        'rag':'round1 adapter and prompt, 64 tokens'},
                adapter_sha256=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                               ['src/run_task_router.py','src/optimize_inference.py','src/answer_parsing_v2.py','src/inference.py','src/prompts.py']})
    (args.output_dir/'experiment.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    tokenizer,model = load_model(spec['model'],spec['revision'],True,str(adapter),True)
    predictions=[]
    started=time.perf_counter()
    with (args.output_dir/'trace.jsonl').open('x',encoding='utf-8') as stream:
        for index,row in enumerate(rows,1):
            if row['Task'] != 'math':
                result=generate_answer(tokenizer,model,row,max_input_tokens=2048,max_new_tokens=64)
            else:
                text=tokenizer.apply_chat_template(messages(row,[],'taskaware'),tokenize=False,add_generation_prompt=True)
                inputs=tokenizer(text,return_tensors='pt',add_special_tokens=False).to(model.device)
                if inputs.input_ids.shape[1]>4096:
                    raise ValueError('Oversized query; refusing silent truncation')
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick=time.perf_counter()
                with model.disable_adapter(),torch.inference_mode():
                    output=model.generate(**inputs,do_sample=False,max_new_tokens=512,
                                          pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                raw=tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
                result=dict(Answer=parse_final(raw,'math'),Raw_answer=raw,runtime_sec=time.perf_counter()-tick,
                            input_tokens=inputs.input_ids.shape[1],output_tokens=output.shape[1]-inputs.input_ids.shape[1],
                            peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2)
            stream.write(json.dumps(dict(Sample_id=row['Sample_id'],Task=row['Task'],**result),ensure_ascii=False)+'\n')
            stream.flush()
            predictions.append(dict(Sample_id=row['Sample_id'],Answer=result['Answer']))
            if index==1 or index%25==0 or index==len(rows):
                print(f'{index}/{len(rows)} {row["Sample_id"]}: {result["Answer"]}',flush=True)
    with (args.output_dir/f'predictions_{args.split}.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Sample_id','Answer'])
        w.writeheader()
        w.writerows(predictions)
    (args.output_dir/'runtime.json').write_text(json.dumps(dict(rows=len(rows),wall_time_sec=time.perf_counter()-started),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
