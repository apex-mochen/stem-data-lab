import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil

p = argparse.ArgumentParser()
p.add_argument("work", type=Path)
p.add_argument("pdf", type=Path)
p.add_argument("mode", choices=["baseline", "lazy"])
p.add_argument("tag")
p.add_argument("--pages", type=int, default=18)
a = p.parse_args()
root = a.work / {"baseline": "mineru", "lazy": "lazy-pages"}[a.mode]
out = a.work / "runs" / a.tag
out.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.update({
    "PYTHONPATH": os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH")))),
    "MINERU_HOME": str(a.work),
    "MINERU_MODEL_SOURCE": "local",
    "MINERU_MODEL_SMALL_BACKEND": "onnx",
    "MINERU_MODEL_ONNX_DEVICE": "cpu",
    "MINERU_TELEMETRY_DISABLED": "1",
    "MINERU_PROFILE_STAGES": "1",
    "MINERU_PROCESSING_WINDOW_SIZE": str(a.pages),
    "MINERU_PDF_RENDER_DPI": "200",
    "MINERU_CPU_NUM_THREADS": "4",
    "MINERU_INTRA_OP_NUM_THREADS": "4",
    "MINERU_INTER_OP_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
})
dest = out / "middle.json"
args = [
    sys.executable, "-m", "mineru.kit.main", "parse", str(a.pdf), "-o", str(dest),
    "--tier", "flash", "--ocr-mode", "ocr", "--format", "middle_json", "--disable-image-analysis",
]
with (out / "parse.log").open("wb") as log:
    start = time.perf_counter()
    child = subprocess.Popen(args, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    parent = psutil.Process(child.pid)
    rss_peak, paged_peak = 0, 0
    while child.poll() is None:
        rss, private = 0, 0
        try:
            processes = [parent, *parent.children(recursive=True)]
        except psutil.NoSuchProcess:
            processes = []
        for process in processes:
            try:
                mem = process.memory_info()
                rss += mem.rss
                private += getattr(mem, "private", 0)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        rss_peak = max(rss_peak, rss)
        paged_peak = max(paged_peak, private)
        time.sleep(.05)
    elapsed = time.perf_counter() - start
if child.returncode:
    raise SystemExit(f"CLI failed ({child.returncode}), see {out / 'parse.log'}")
phases = collections.defaultdict(float)
for stage, t in re.findall(r"MinerU stage: name=([^,]+), elapsed_s=(\d+\.\d+)", (out / "parse.log").read_text(encoding="utf-8", errors="replace")):
    phases[stage] += float(t)
with dest.open("rb") as f:
    h = hashlib.file_digest(f, "sha256").hexdigest()
page_count = len(json.loads(dest.read_text(encoding="utf-8"))["pages"])
assert page_count == a.pages, page_count
m = dict(
    mode=a.mode, input=str(a.pdf), n_pages=page_count, seconds=elapsed, pages_per_second=page_count/elapsed,
    peak_tree_rss_mib=rss_peak/(2**20), peak_tree_private_mib=paged_peak/(2**20), output_sha256=h,
    stages=dict(phases), sample_interval_seconds=.05,
)
(out / "perf.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
print(json.dumps(m), flush=True)
