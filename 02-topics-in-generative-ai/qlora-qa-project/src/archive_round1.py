"""Create a verified, self-contained snapshot before new experiments."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

root = Path(__file__).resolve().parents[1]
dest = root / 'archives' / 'round1_20261117'
dest.mkdir(parents=True, exist_ok=False)
files = [p for p in root.iterdir() if p.is_file()]
for name in ('src', 'configs', 'notebooks', 'tests', 'artifacts'):
    files.extend(p for p in (root / name).rglob('*') if p.is_file()
                 and not any(x in p.parts for x in ('__pycache__', '.matplotlib')))
manifest = {}
with ZipFile(dest / 'snapshot.zip', 'x', compression=ZIP_STORED) as archive:
    for p in sorted(files):
        rel = p.relative_to(root).as_posix()
        manifest[rel] = hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
        archive.write(p, rel)
with ZipFile(dest / 'snapshot.zip') as archive:
    for name, expected in manifest.items():
        with archive.open(name) as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, name
(dest / 'sha256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print(f'Verified {len(files)} archived files: {dest}')
