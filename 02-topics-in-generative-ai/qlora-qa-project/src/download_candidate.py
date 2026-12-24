"""Download the pinned public candidate to a separate workspace cache."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
revision = 'a09a35458c702b33eeacc393d103063234e8bc28'
path = snapshot_download(
    'Qwen/Qwen2.5-7B-Instruct', revision=revision,
    cache_dir=str(root/'model_cache'),
    allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json', 'README.md'],
    max_workers=2,
)
(root/'artifacts/optimization_v2/candidate_model.json').write_text(
    json.dumps(dict(model_id='Qwen/Qwen2.5-7B-Instruct', revision=revision, local_path=path), indent=2),
    encoding='utf-8')
print(path)
