"""Score a completed GPU router run and append self-contained notebook evidence."""
import argparse
import base64
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CS5494_evaluate import matches
from data import load_train_split


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    spec = json.loads((run/'experiment.json').read_text(encoding='utf-8'))
    assert spec['split'] == 'validation'
    refs = {r['Sample_id']: r for r in load_train_split(ROOT/'dataset.zip', ROOT/'CS5494_train_val_split.csv', 'validation')}
    assert len(spec['ids']) == len(refs) == 907 and set(spec['ids']) == set(refs)
    for name, expected in spec['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    adapter = Path(spec['adapter'])/'adapter_model.safetensors'
    with adapter.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == spec['adapter_sha256']
    # The report is a new immutable output directory, never replacing prior reports.
    report = run/'report'
    report.mkdir(exist_ok=False)
    subprocess.run([sys.executable, str(ROOT/'src/score_predictions.py'),
                    '--predictions', str(run/'predictions_validation.csv'), '--split', 'validation',
                    '--output', str(report/'metrics_router_validation.csv')], check=True, cwd=ROOT)
    a = ROOT/'artifacts'
    opt = a/'optimization_v2'
    lora = a/'notebook_runs/qlora_20261117_165831_212020/evaluation'
    sources = [
        ('Original baseline 3B', a/'predictions_baseline_validation.csv', a/'debug_baseline_validation.csv', a/'runtime_baseline_validation.json'),
        ('Fixed 2-shot 3B', a/'predictions_nshot_validation.csv', a/'debug_nshot_validation.csv', a/'runtime_nshot_validation.json'),
        ('QLoRA 3B', lora/'predictions_lora_validation.csv', lora/'debug_lora_validation.csv', lora/'runtime_lora_validation.json'),
        ('Optimized baseline 3B', opt/'full_base/normalized/predictions_reasoned_validation.csv', opt/'full_base/trace_reasoned.jsonl', opt/'full_base/runtime_reasoned.json'),
        ('Optimized baseline 7B', opt/'full_7b/normalized/predictions_reasoned_validation.csv', opt/'full_7b/trace_reasoned.jsonl', opt/'full_7b/runtime_reasoned.json'),
        ('Task router 3B (GPU)', run/'predictions_validation.csv', run/'trace.jsonl', run/'runtime.json'),
    ]
    all_preds, all_hits, comparison, resources, input_hashes = {}, {}, [], [], {}
    for name, predictions, trace_path, runtime_path in sources:
        rows = read_csv(predictions)
        assert len(rows) == len(refs) and {r['Sample_id'] for r in rows} == set(refs), name
        preds = {r['Sample_id']: r['Answer'] for r in rows}
        traces = (read_csv(trace_path) if trace_path.suffix == '.csv'
                  else [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()])
        assert len(traces) == len(refs) and {r['Sample_id'] for r in traces} == set(refs), name
        assert all(r['Task'] == refs[r['Sample_id']]['Task'] for r in traces)
        runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
        assert runtime['rows'] == len(refs)
        hits = {sid: matches(refs[sid]['Task'], answer, refs[sid]) for sid, answer in preds.items()}
        all_preds[name], all_hits[name] = preds, hits
        record = dict(Method=name, Rows=len(refs))
        for task in ('qa', 'rag', 'math', 'overall'):
            ids = [sid for sid in refs if task in (refs[sid]['Task'], 'overall')]
            record[task] = sum(hits[sid] for sid in ids)/len(ids)
            selected = [r for r in traces if task in (r['Task'], 'overall')]
            resources.append(dict(Method=name, Task=task, Rows=len(ids),
                generation_seconds=sum(float(r['runtime_sec']) for r in selected),
                mean_output_tokens=sum(int(r['output_tokens']) for r in selected)/len(selected),
                peak_gpu_mib=max(float(r['peak_gpu_memory_mb']) for r in selected)))
        record.update(Correct=sum(hits.values()), wall_time_sec=runtime['wall_time_sec'],
                      generation_time_sec=resources[-1]['generation_seconds'],
                      peak_gpu_mib=resources[-1]['peak_gpu_mib'])
        comparison.append(record)
        for path in (predictions, trace_path, runtime_path):
            input_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    actual = all_preds['Task router 3B (GPU)']
    actual_hits = all_hits['Task router 3B (GPU)']
    official = {r['Task']:r for r in read_csv(report/'metrics_router_validation.csv')}
    for task in ('qa','rag','math','overall'):
        ids = [sid for sid in refs if task in (refs[sid]['Task'],'overall')]
        assert int(official[task]['Correct']) == sum(actual_hits[sid] for sid in ids)
        assert int(official[task]['Total']) == len(ids)
    offline_path = opt/'task_router/predictions_task_router_validation.csv'
    offline_rows = read_csv(offline_path)
    assert len(offline_rows) == len(refs) and {r['Sample_id'] for r in offline_rows} == set(refs)
    offline = {r['Sample_id']:r['Answer'] for r in offline_rows}
    consistency, differences, paired, examples = [], [], [], []
    for task in ('qa','rag','math','overall'):
        ids = [sid for sid in refs if task in (refs[sid]['Task'],'overall')]
        consistency.append(dict(Task=task,Total=len(ids),
            Exact_answer_matches=sum(actual[sid]==offline[sid] for sid in ids),
            Different_answers=sum(actual[sid]!=offline[sid] for sid in ids),
            Offline_correct=sum(matches(refs[sid]['Task'],offline[sid],refs[sid]) for sid in ids),
            GPU_correct=sum(actual_hits[sid] for sid in ids)))
    for sid in sorted(refs):
        if actual[sid] != offline[sid]:
            differences.append(dict(Sample_id=sid,Task=refs[sid]['Task'],Question=refs[sid]['Question'],
                Offline_answer=offline[sid],GPU_answer=actual[sid],Reference=refs[sid]['Answer']))
    for comparator in ('QLoRA 3B','Optimized baseline 3B','Optimized baseline 7B'):
        old_hits = all_hits[comparator]
        for task in ('qa','rag','math','overall'):
            ids = sorted(sid for sid in refs if task in (refs[sid]['Task'],'overall'))
            gains=[sid for sid in ids if actual_hits[sid] and not old_hits[sid]]
            losses=[sid for sid in ids if old_hits[sid] and not actual_hits[sid]]
            paired.append(dict(Comparator=comparator,Task=task,Total=len(ids),Fixed=len(gains),
                Regressed=len(losses),Both_correct=sum(actual_hits[sid] and old_hits[sid] for sid in ids),
                Net_change_pp=100*(len(gains)-len(losses))/len(ids)))
            if comparator=='QLoRA 3B' and task!='overall':
                for outcome, selected in [('fixed',gains[:2]),('regressed',losses[:2])]:
                    for sid in selected:
                        examples.append(dict(Sample_id=sid,Task=task,Outcome=outcome,Question=refs[sid]['Question'],
                            Reference=refs[sid]['Answer'],Original_LoRA=all_preds[comparator][sid],Router=actual[sid]))
    write_csv(report/'comparison_validation.csv',comparison)
    write_csv(report/'resources_by_task.csv',resources)
    write_csv(report/'offline_consistency.csv',consistency)
    write_csv(report/'prediction_differences.csv',differences,
              ['Sample_id','Task','Question','Offline_answer','GPU_answer','Reference'])
    write_csv(report/'paired_changes.csv',paired)
    write_csv(report/'paired_examples.csv',examples,
              ['Sample_id','Task','Outcome','Question','Reference','Original_LoRA','Router'])
    input_hashes[str(offline_path.relative_to(ROOT))]=hashlib.sha256(offline_path.read_bytes()).hexdigest()
    (report/'provenance.json').write_text(json.dumps(dict(input_sha256=input_hashes,
        report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        timing='Recorded inference-loop wall time excludes model loading; router timer includes prediction CSV writing. Independent single runs are not controlled speed benchmarks.',
        memory='Peak PyTorch allocated GPU memory in MiB, not total GPU usage.',
        test_policy='Validation only; no new test evaluation.'),indent=2),encoding='utf-8')
    render_notebook(report,comparison[-1],consistency[-1])
    table = ['| 方法 | QA | RAG | Math | Overall | 记录耗时 / 秒 | 峰值分配显存 / MiB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in comparison:
        table.append(f"| {row['Method']} | {row['qa']:.2%} | {row['rag']:.2%} | {row['math']:.2%} | {row['overall']:.2%} | {row['wall_time_sec']:.2f} | {row['peak_gpu_mib']:.2f} |")
    summary = (
        '# 任务路由全量 GPU 实跑 · 2026-11-18\n\n'
        '本轮对固定 907 条 validation 全量生成并评分。数学关闭 adapter，QA/RAG 启用原 adapter，路由只依据 Task。没有新训权重，也没有重测 test。\n\n'
        + '\n'.join(table) + '\n\n'
        + f"实跑与原离线组合有 {consistency[-1]['Exact_answer_matches']}/907 条最终答案文本完全一致，"
        + f"{consistency[-1]['Different_answers']} 条不同。逐题差异见 prediction_differences.csv，完整汇总见 offline_consistency.csv。\n\n"
        '耗时不含模型加载；本次路由计时包含最终预测 CSV 写入。各次运行独立，系统负载和生成长度不同，不能据单次耗时断言普遍速度优势。显存是当前进程的 PyTorch 峰值分配量，不是整张 GPU 的总占用。\n\n'
        '## 证据文件\n\n'
        '- metrics_router_validation.csv：课程现有评分脚本的原始输出表。\n'
        '- comparison_validation.csv：六组方法的全量验证对照。\n'
        '- resources_by_task.csv：分任务 token、生成时间和显存统计。\n'
        '- paired_changes.csv / paired_examples.csv：逐题改善、退步和固定规则选出的案例。\n'
        '- provenance.json：比较数据来源的 SHA-256。\n'
        '- notebook_before_report.ipynb：追加本节前的完整 notebook 快照。\n'
        '- 两张 PNG 为 notebook 单元格中实际显示的图表。\n\n'
        '之前的代码与结果未覆盖。完整旧版本归档见 archives/round1_20261117；本轮前的代码、优化结果与 notebook 备份见 archives/pre_router_full_20261118。新内容只追加至 notebook 底部“任务路由全量 GPU 实跑”章节。\n'
    )
    (report/'RUN_SUMMARY.md').write_text(summary,encoding='utf-8')
    print(json.dumps(dict(router=comparison[-1],offline_consistency=consistency[-1],report=str(report)),indent=2))


def render_notebook(report, result, consistency):
    notebook = ROOT/'notebooks/CS5494_model_training_inference.ipynb'
    before = notebook.read_bytes()
    with (report/'notebook_before_report.ipynb').open('xb') as f:
        f.write(before)
    nb = nbformat.reads(before.decode('utf-8'),as_version=4)
    prefix = 'router-full-20261118'
    assert not any(c.id.startswith(prefix) for c in nb.cells), 'Report already appended'
    rel = report.relative_to(ROOT).as_posix()
    sources = {
        prefix+'-accuracy': f"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display
ROUTER_REPORT = PROJECT_ROOT / {rel!r}
router_comparison = pd.read_csv(ROUTER_REPORT/'comparison_validation.csv')
score_columns = ['qa','rag','math','overall']
display(router_comparison[['Method','Rows','Correct']+score_columns].style.format({{c:'{{:.2%}}' for c in score_columns}}, precision=2).hide(axis='index').set_caption('907 条完整 validation；任务路由一行为真实 GPU 全量实跑'))
ax = router_comparison.set_index('Method')[score_columns].T.plot.bar(figsize=(11,5),rot=0)
ax.set(ylabel='Accuracy',ylim=(0,1),title='Full validation: measured GPU task router')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
ax.grid(axis='y',alpha=.2)
plt.tight_layout()
plt.show()
""",
        prefix+'-resources': """
resources = router_comparison.set_index('Method')
display(router_comparison[['Method','wall_time_sec','generation_time_sec','peak_gpu_mib']].style.format(precision=2).hide(axis='index').set_caption('各方法记录的推理耗时与 GPU 分配显存'))
fig, axes = plt.subplots(1,2,figsize=(12,4),sharey=True)
resources.wall_time_sec.plot.barh(ax=axes[0],color='#426783')
resources.peak_gpu_mib.plot.barh(ax=axes[1],color='#2f8364')
axes[0].set(xlabel='Recorded inference time (seconds)',ylabel='',title='Single-run elapsed time')
axes[1].set(xlabel='Peak PyTorch GPU allocation (MiB)',ylabel='',title='Peak allocated GPU memory')
for ax in axes:
    ax.grid(axis='x',alpha=.2)
plt.tight_layout()
plt.show()
task_resources = pd.read_csv(ROUTER_REPORT/'resources_by_task.csv')
display(task_resources[task_resources.Method=='Task router 3B (GPU)'].style.format(precision=2).hide(axis='index').set_caption('全量任务路由的分任务资源统计'))
print('耗时不含模型加载；路由计时包含最终预测 CSV 写入。各次运行独立、系统负载和输出长度不同，不能据此断言普遍速度优势。显存为 PyTorch 峰值分配量，不含其他进程。')
""",
        prefix+'-verification': """
display(pd.read_csv(ROUTER_REPORT/'offline_consistency.csv').style.hide(axis='index').set_caption('GPU 实跑与原离线组合逐条核对'))
display(pd.read_csv(ROUTER_REPORT/'paired_changes.csv').style.format({'Net_change_pp':'{:+.2f}'}).hide(axis='index').set_caption('同一批题目的改善与退步；百分点变化'))
examples = pd.read_csv(ROUTER_REPORT/'paired_examples.csv')
with pd.option_context('display.max_colwidth',150):
    display(examples)
print('案例按 Sample_id 从每任务的改善/退步中各取最早两条；不代表错误类型的总体分布。')
"""
    }
    scratch=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_code_cell(f"from pathlib import Path\nPROJECT_ROOT=Path({str(ROOT)!r})\n%matplotlib inline"),
        *(nbformat.v4.new_code_cell(source,id=key) for key,source in sources.items())])
    with TemporaryDirectory(prefix='cs5494-router-report-') as tmp:
        for variable,child in [('JUPYTER_RUNTIME_DIR','jupyter'),('IPYTHONDIR','ipython'),('MPLCONFIGDIR','mpl')]:
            os.environ[variable]=str(Path(tmp)/child)
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv[0]=sys.executable
        NotebookClient(scratch,km=manager,timeout=120).execute(cwd=str(ROOT))
    nb.cells.append(nbformat.v4.new_markdown_cell(
        '## 任务路由全量 GPU 实跑 · 2026-11-18（最新）\n\n'
        f"共 907 条 validation，答对 {result['Correct']} 条，Overall **{result['overall']:.2%}**。"
        f"与原离线组合相比，{consistency['Exact_answer_matches']}/907 条答案文本完全一致，"
        f"{consistency['Different_answers']} 条不同。\n\n"
        '数学关闭 adapter 并分步求解，QA/RAG 启用原 adapter；所有题目由本轮真实生成，规则只依赖 Task。'
        '本节为全量实跑结果；前文关于“仅离线组合/小样验证”的文字保留为历史记录。'
        '本轮没有新训 adapter，也没有重测 test。',id=prefix+'-intro'))
    nb.cells.extend(scratch.cells[1:])
    nbformat.validate(nb)
    assert notebook.read_bytes()==before,'Notebook changed while rendering; preserve user changes'
    tmp_path=notebook.with_name(notebook.name+'.tmp')
    with tmp_path.open('x',encoding='utf-8') as f:
        nbformat.write(nb,f)
    tmp_path.replace(notebook)
    original=nbformat.reads(before.decode('utf-8'),as_version=4)
    assert nb.cells[:len(original.cells)]==original.cells
    for cell in scratch.cells[1:]:
        media={k for o in cell.outputs for k in o.get('data',{})}
        assert 'text/html' in media,cell.id
        if cell.id.endswith(('accuracy','resources')):
            assert 'image/png' in media,cell.id
        for output in cell.outputs:
            if 'image/png' in output.get('data',{}):
                (report/(cell.id+'.png')).write_bytes(base64.b64decode(output.data['image/png']))
    print('Appended executed comparison cells; all earlier cells and outputs are unchanged.')


if __name__=='__main__':
    main()
