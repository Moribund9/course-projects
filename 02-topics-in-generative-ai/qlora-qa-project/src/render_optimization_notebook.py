"""Execute only the new analysis cells and preserve all existing notebook outputs."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
path = ROOT/'notebooks/CS5494_model_training_inference.ipynb'
before = path.read_bytes()
nb = nbformat.reads(before.decode('utf-8'), as_version=4)
sources = {
    'round1-error-summary': """
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, HTML
import html
analysis_dir = PROJECT_ROOT / 'artifacts/round1_error_analysis'
categories = pd.read_csv(analysis_dir/'error_categories.csv')
display(categories.style.hide(axis='index').set_caption('Validation 全量诊断；类别描述可观察的输出，不能直接证明内部错误原因'))
errors = categories[categories.category != 'correct']
ax = errors.pivot_table(index=['task', 'category'], columns='method', values='count', fill_value=0).plot.barh(figsize=(10, 6))
ax.set(xlabel='Number of errors', title='Round 1 validation error categories')
plt.tight_layout()
plt.show()
""",
    'round1-reviewed-cases': """
cases = pd.read_csv(analysis_dir/'reviewed_cases.csv').fillna('')
display(cases[['Sample_id', 'Task', 'Reviewed_category', 'Prediction', 'Reference']].style.hide(axis='index'))
for _, case in cases.iterrows():
    fields = ['Question', 'Context', 'Reference', 'Accepted_answers', 'Prediction', 'Raw_answer', 'Evidence_and_limits']
    body = ''.join('<p><b>'+field+'</b></p><pre style="white-space:pre-wrap">'+html.escape(str(case[field]))+'</pre>' for field in fields)
    display(HTML('<details><summary>'+html.escape(case.Sample_id+' · '+case.Reviewed_category)+'</summary>'+body+'</details>'))
""",
    'optimization-aligned-comparison': """
from matplotlib.ticker import PercentFormatter
optimization_dir = PROJECT_ROOT/'artifacts/optimization_v2'
comparison = pd.read_csv(optimization_dir/'comparison_full_validation.csv')
score_columns = ['qa','rag','math','overall']
display(comparison.style.format({c:'{:.2%}' for c in score_columns}).hide(axis='index').set_caption('完整 validation：907 条，同一批题目'))
display(HTML('<p>任务路由一行是按 Task 固定选择已保存预测的离线组合，不是新训模型。GPU 路由入口已通过 9 条小样（每任务 3 条）与组合预测逐条一致检查；尚未完成全量端到端路由计时。7B 是独立容量对照，不是 3B adapter 的直接替换。</p>'))
ax = comparison.set_index('Method')[score_columns].T.plot.bar(figsize=(10,5), rot=0)
ax.set(ylabel='Accuracy', ylim=(0,1), title='Full validation: Round 1 and optimization candidates')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper left', bbox_to_anchor=(1,1), frameon=False)
plt.tight_layout()
plt.show()
screen = pd.read_csv(optimization_dir/'comparison_same_screen.csv')
display(screen.style.format({c:'{:.2%}' for c in score_columns}).hide(axis='index').set_caption('固定同一 180 条筛选题；不能代替完整验证成绩'))
display(pd.read_csv(optimization_dir/'paired_baseline_changes.csv'))
display(pd.read_csv(optimization_dir/'runtime_by_task.csv').style.format(precision=2).hide(axis='index').set_caption('生成时间不含模型加载；数学过程较长，精度提升伴随计算开销'))
after = pd.read_csv(optimization_dir/'reviewed_cases_after_optimization.csv')
display(after[['Sample_id','Task','Reference','Old_LoRA','New_base','New_correct']].style.hide(axis='index').set_caption('原 12 个 LoRA 错误案例与优化后 3B baseline 对照；New_base 指 3B'))
""",
    'optimization-progress': """
import json
from pathlib import Path
optimization_rows = []
for run in sorted((PROJECT_ROOT/'artifacts/optimization_v2').iterdir()):
    if not run.is_dir():
        continue
    metric_dir = run/'normalized' if (run/'normalized').exists() else run
    for metric in sorted(metric_dir.glob('metrics_*_validation.csv')):
        if metric.name == 'metrics_official_validation.csv':
            continue
        for row in pd.read_csv(metric).to_dict('records'):
            optimization_rows.append({'run': run.name, 'method': metric.stem.replace('metrics_', '').replace('_validation',''), **row})
if optimization_rows:
    results = pd.DataFrame(optimization_rows)
    display(results.style.format({'Accuracy':'{:.2%}'}).hide(axis='index').set_caption('优化实验：screen 为固定小样筛选，full 为完整 907 条验证；不能把两者直接比较'))
    full = results[(results.run.str.startswith('full')) & (results.Task != 'overall')]
    if len(full):
        plot = full.pivot_table(index='Task', columns=['run','method'], values='Accuracy')
        ax = plot.plot.bar(figsize=(10,4), rot=0)
        ax.set(ylim=(0,1), ylabel='Validation accuracy', title='Round 2 full validation')
        plt.tight_layout()
        plt.show()
else:
    print('优化实验正在运行；阶段完成后刷新此单元格。')
"""
}
ids = set(sources) | {'round2-analysis-intro'}
nb.cells = [c for c in nb.cells if c.id not in ids]
nb.cells.append(nbformat.v4.new_markdown_cell(
    '## 第一轮归档与第二轮优化\n\n'
    '第一轮完整快照位于 archives/round1_20261117，包含源代码、配置、模型与预测，逐文件 SHA-256 已校验。'
    '以下错误分析只使用 validation。12 个逐题案例按每类任务最早的四个 LoRA 错误选取，不代表总体分布。'
    '自动诊断表覆盖三组全部 2,721 条验证预测。第二轮在验证集选方案；第一轮测试集已被查看，不再视为完全未见的评估。'
    , id='round2-analysis-intro'))
scratch = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_code_cell(f"from pathlib import Path\nPROJECT_ROOT=Path({str(ROOT)!r})\n%matplotlib inline"),
    *(nbformat.v4.new_code_cell(source, id=key) for key, source in sources.items())])
with TemporaryDirectory(prefix='cs5494-analysis-') as tmp:
    for variable, child in [('JUPYTER_RUNTIME_DIR','jupyter'),('IPYTHONDIR','ipython'),('MPLCONFIGDIR','mpl')]:
        os.environ[variable] = str(Path(tmp)/child)
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv[0] = sys.executable
    NotebookClient(scratch, km=manager, timeout=120).execute(cwd=str(ROOT))
nb.cells.extend(scratch.cells[1:])
nbformat.validate(nb)
assert path.read_bytes() == before, 'Notebook changed during rendering; rerun to preserve user edits'
temp = path.with_name(path.name+'.tmp')
with temp.open('x', encoding='utf-8') as f:
    nbformat.write(nb, f)
temp.replace(path)
import base64
figure_dir = ROOT/'artifacts/optimization_v2/figures'
figure_dir.mkdir(exist_ok=True)
for cell in scratch.cells:
    for output in cell.get('outputs', []):
        if 'image/png' in output.get('data', {}):
            (figure_dir/(cell.id+'.png')).write_bytes(base64.b64decode(output.data['image/png']))
print('Saved analysis tables, plot and 12 expandable case records beneath notebook cells.')
