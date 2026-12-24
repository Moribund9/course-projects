"""Explicit allowlist packager; never traverses data, caches or secret files."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
from search import dataset, validate

parser = argparse.ArgumentParser()
parser.add_argument('--report', required=True, help='Final 1-6 page PDF report')
parser.add_argument('--config', default='config.json')
args = parser.parse_args()
report = Path(args.report)
if report.suffix.lower() != '.pdf' or not report.is_file():
    parser.error('Provide an existing final PDF report')
cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
if cfg['expected_gallery'] != 28493 or cfg['expected_queries'] != 50:
    raise ValueError('Smoke-test configuration cannot be submitted')
g,q,_ = dataset(cfg)
files = [(Path(n), 'program/'+n) for n in ['search.py','requirements.txt','config.example.json','README.md','REPORT_TEMPLATE.txt','package_submission.py','smoke_test.py']]
for method in ('sift','deep'):
    root = Path(cfg['output'])/method
    validate(root/'rankList.txt',[p.stem for p in g],len(q))
    files.append((root/'rankList.txt',method+'/rankList.txt'))
    for i in range(1,6):
        files.append((root/f'Q{i}_top10.jpg',f'{method}/Q{i}_top10.jpg'))
files.append((report,'report.pdf'))
for path,_ in files:
    if not path.is_file():
        raise FileNotFoundError(path)
with ZipFile('submission.zip','w',ZIP_DEFLATED) as z:
    for path,name in files:
        z.write(path,name)
print('Created submission.zip. Open and review its contents before uploading to Canvas.')
