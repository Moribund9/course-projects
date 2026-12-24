"""Create a portable Colab package from the local project and frozen run."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
RUN = ROOT / "artifacts/notebook_runs/qlora_20261117_165831_212020"
MANIFEST = json.loads((RUN / "evaluation/evaluation_manifest.json").read_text(encoding="utf-8-sig"))
REVISION = MANIFEST["model_revision"]


def cell(kind, source):
    entry = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        ast.parse(source)
        entry.update(execution_count=None, outputs=[])
    return entry


cells = [
    cell("markdown", "# CS5494 complete project reproduction\n\nProject collaborator ([student-id-redacted]) and Project author ([student-id-redacted]). This notebook runs the packaged local implementation. Upload CS5494_project_colab.zip below. The package contains source, data, fixed splits, final adapter, formal predictions, training evidence and the original notebook. GPU inference is a separate execution from the saved local results.\n"),
    cell("code", """import sys, subprocess
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q',
    'transformers', 'accelerate', 'bitsandbytes', 'sentencepiece',
    'datasets', 'peft', 'pandas', 'matplotlib', 'pyyaml'])
"""),
    cell("code", """from google.colab import files
from pathlib import Path
import zipfile, os, hashlib, json
uploaded = files.upload()
archive = Path('CS5494_project_colab.zip')
parts = sorted(Path('.').glob('CS5494_project_colab.zip.part*'))
if parts:
    with archive.open('wb') as destination:
        for part in parts:
            destination.write(part.read_bytes())
assert archive.exists(), 'Select the project ZIP or both ZIP parts'
base = Path('/content/cs5494_submission')
base.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as bundle:
    for name in bundle.namelist():
        assert (base / name).resolve().is_relative_to(base.resolve())
    bundle.extractall(base)
PROJECT_ROOT = base / 'Project'
os.chdir(PROJECT_ROOT)
checks = json.loads((PROJECT_ROOT/'package_sha256.json').read_text())
assert all(hashlib.sha256((PROJECT_ROOT/name).read_bytes()).hexdigest() == digest
           for name,digest in checks.items()), 'Package integrity check failed'
print('PROJECT READY', PROJECT_ROOT, '| verified files', len(checks))
"""),
    cell("markdown", "## Inspect saved formal results\n\nThis section displays the recorded local experiment. GPU execution is in the next section.\n"),
    cell("code", """import pandas as pd
from IPython.display import display, Image
display(pd.read_csv('formal_run/evaluation/comparison_test.csv'))
display(pd.read_csv('formal_run/evaluation/comparison_validation.csv'))
display(Image(filename='formal_run/loss_curve.png'))
print(Path('formal_run/training_summary.json').read_text())
"""),
    cell("markdown", "## Run baseline on Colab\n\nThe default selects three test inputs covering QA, RAG and math. Set FULL_TEST=True for all 1,007 test inputs. Model weights, prompts and generation settings match the frozen local experiment. Test reference answers are used only by the scoring command after full predictions have been saved.\n"),
    cell("code", """import torch, subprocess, sys, json
print('CUDA', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select a GPU runtime'
print('GPU', torch.cuda.get_device_name(0))
FULL_TEST = False
command = [sys.executable, 'src/run_inference.py', '--method', 'baseline',
           '--split', 'test', '--config', 'configs/colab_baseline.yaml',
           '--output-dir', 'artifacts/colab_baseline']
if not FULL_TEST:
    command += ['--limit', '3']
subprocess.run(command, check=True)
suffix = '' if FULL_TEST else '_3'
display(pd.read_csv(f'artifacts/colab_baseline/predictions_baseline_test{suffix}.csv'))
print(Path(f'artifacts/colab_baseline/runtime_baseline_test{suffix}.json').read_text())
if FULL_TEST:
    subprocess.run([sys.executable, 'CS5494_evaluate.py', '--dataset', 'dataset.zip',
        '--predictions', 'artifacts/colab_baseline/predictions_baseline_test.csv', '--test'], check=True)
print('COLAB BASELINE EXECUTION COMPLETED')
"""),
    cell("markdown", "## Optional n shot and adapter inference\n\nRun this cell manually when additional GPU verification is needed. It reloads each model sequentially. Use FULL_TEST to control the evaluation size.\n"),
    cell("code", """RUN_EXTENSIONS = False
if RUN_EXTENSIONS:
    for method in ['nshot','lora']:
        config = 'configs/colab_nshot.yaml' if method == 'nshot' else 'configs/colab_baseline.yaml'
        command = [sys.executable, 'src/run_inference.py', '--method', method,
                   '--split', 'test', '--config', config, '--output-dir', f'artifacts/colab_{method}']
        if method == 'lora':
            command += ['--adapter', 'formal_run/lora_adapter']
        if not FULL_TEST:
            command += ['--limit', '3']
        subprocess.run(command, check=True)
"""),
    cell("markdown", "## Optional training reproduction\n\nRun only when training is intended. The saved formal adapter is included for inference without retraining. A 32-example smoke run checks gradient updates. Set MAX_TRAIN_SAMPLES=None for the full 8,160-example training partition.\n"),
    cell("code", """RUN_TRAINING = False
MAX_TRAIN_SAMPLES = 32
if RUN_TRAINING:
    from datetime import datetime
    run_dir = f'artifacts/colab_training_{datetime.now():%Y%m%d_%H%M%S}'
    command = [sys.executable, 'src/train_lora.py', '--config', 'configs/colab_lora.yaml',
               '--run-dir', run_dir, '--live-progress']
    if MAX_TRAIN_SAMPLES is not None:
        command += ['--max-train-samples', str(MAX_TRAIN_SAMPLES)]
    subprocess.run(command, check=True)
"""),
]
notebook = dict(nbformat=4, nbformat_minor=5,
                metadata=dict(accelerator="GPU", kernelspec=dict(display_name="Python 3",
                              language="python", name="python3")), cells=cells)
notebook_path = ROOT / "notebooks/CS5494_complete_colab.ipynb"
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
readme = """CS5494 submission reproduction
Authors: Project collaborator, [eid-redacted], [student-id-redacted]; Project author, [eid-redacted], [student-id-redacted].
Open CS5494_complete_colab.ipynb in Google Colab with a GPU runtime.
Run dependency setup, then upload CS5494_project_colab.zip when prompted.
The package unpacks into /content/cs5494_submission/Project.
Inspect the saved formal results, then run the baseline cell for three examples.
FULL_TEST=True enables all 1,007 test questions.
RUN_EXTENSIONS=True enables n-shot and the supplied final QLoRA adapter.
RUN_TRAINING=True enables a separate training reproduction.
Model weights download from Hugging Face at the frozen revision in configs/colab_*.yaml.
Raw data are in dataset.zip from the course. No preprocessing beyond the fixed split is required.
formal_run/evaluation contains the original local predictions, scores and timing records.
formal_run/lora_adapter is the final local adapter. New outputs go to artifacts/colab_*.
Test references must be used only for final scoring.
The local source files are preserved. Colab-specific configs permit online downloads and pin the revision.
"""
payload = {}
for path in (ROOT/"src").glob("*.py"):
    if path.name != Path(__file__).name:
        payload["src/"+path.name] = path.read_bytes()
for name in ("dataset.zip","CS5494_train_val_split.csv","CS5494_evaluate.py",
             "requirements-colab.txt","README.md","05_EXPERIMENT_LOG.md","06_OPTIMIZATION_AND_ERROR_ANALYSIS.md"):
    payload[name] = (ROOT/name).read_bytes()
for path in (ROOT/"configs").glob("*"):
    if path.is_file():
        payload["configs/"+path.name] = path.read_bytes()
for name in ("baseline","nshot","lora"):
    text = (ROOT/f"configs/{name}.yaml").read_text(encoding="utf-8")
    text = text.replace("local_files_only: true", "local_files_only: false")
    text = text.replace("model_revision: main", "model_revision: "+REVISION)
    payload[f"configs/colab_{name}.yaml"] = text.encode()
for path in (RUN/"evaluation").glob("*"):
    if path.is_file():
        payload["formal_run/evaluation/"+path.name] = path.read_bytes()
for name in ("loss_curve.png","training_summary.json","training_log.csv","run_config.yaml"):
    payload["formal_run/"+name] = (RUN/name).read_bytes()
for path in (RUN/"lora_adapter").glob("*"):
    if path.is_file() and path.name != "training_args.bin":
        payload["formal_run/lora_adapter/"+path.name] = path.read_bytes()
for name in ("CS5494_model_training_inference.ipynb","CS5494_baseline_colab_verification.ipynb","CS5494_complete_colab.ipynb"):
    payload["notebooks/"+name] = (ROOT/"notebooks"/name).read_bytes()
payload["readme.txt"] = readme.encode()
payload["package_sha256.json"] = json.dumps(
    {name:hashlib.sha256(data).hexdigest() for name,data in payload.items()},indent=2).encode()
OUT.mkdir(exist_ok=True)
zip_path = OUT/"CS5494_project_colab.zip"
with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as bundle:
    for name,data in payload.items():
        bundle.writestr("Project/"+name,data)
with zipfile.ZipFile(zip_path) as bundle:
    assert bundle.testzip() is None
print(json.dumps(dict(path=str(zip_path), files=len(payload), bytes=zip_path.stat().st_size)))
with zip_path.open('rb') as source:
    index = 1
    while data := source.read(64 * 1024 * 1024):
        part = OUT / f"CS5494_project_colab.zip.part{index:02d}"
        part.write_bytes(data)
        print(part.name, len(data), hashlib.sha256(data).hexdigest())
        index += 1

