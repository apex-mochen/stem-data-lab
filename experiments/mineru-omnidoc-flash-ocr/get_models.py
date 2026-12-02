from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote
from urllib.request import urlopen

root = Path(sys.argv[1])
name = "opendatalab/MinerU-4_models_onnx"
revision = "de70e917d417d8bdee7b985f9431d52b35efcd23"
with urlopen(f"https://huggingface.co/api/models/{name}/tree/{revision}?recursive=true", timeout=15) as response:
    entries = json.load(response)
wanted = [
    x for x in entries if x["type"] == "file" and x["path"].split("/")[0] in {"Layout", "OCR", "Table"}
    and x["path"].endswith((".onnx", ".yml"))
]
dest = root / "models" / "MinerU-4_models_onnx"
def fetch(entry):
    path = dest / entry["path"]
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists() or path.stat().st_size != entry["size"]:
        tmp = path.with_suffix(path.suffix + ".part")
        url = f"https://huggingface.co/{name}/resolve/{revision}/{quote(entry['path'])}?download=true"
        subprocess.run([shutil.which("curl") or "curl", "-fLsS", "--retry", "2", "--max-time", "900", url, "-o", str(tmp)], check=True)
        assert tmp.stat().st_size == entry["size"], (tmp, tmp.stat().st_size, entry["size"])
        tmp.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if "lfs" in entry:
        assert digest == entry["lfs"]["oid"]
    print(path.name, path.stat().st_size, flush=True)
    return {"path": entry["path"], "size": entry["size"], "sha256": digest}
with ThreadPoolExecutor(max_workers=8) as pool:
    files = list(pool.map(fetch, wanted))
(root / "model-receipt.json").write_text(json.dumps({"repo": name, "revision": revision, "files": files}, indent=2))
