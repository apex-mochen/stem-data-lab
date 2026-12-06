"""Fetch the exact Ray Python modules described by source.json."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'source.json').read_text(encoding='utf-8'))
for name, version in manifest.items():
    for filename, expected in version['files'].items():
        url = f"https://raw.githubusercontent.com/ray-project/ray/{version['commit']}/python/ray/data/_internal/experimental/execution/{filename}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
        actual = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if actual != expected:
            raise ValueError(f'Git blob changed for {filename}')
        output = root / name / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
