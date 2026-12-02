# MinerU Flash OCR page memory

MinerU eagerly materializes a NumPy copy of each PDF page in a processing window while keeping the rendered PIL images for layout and asset extraction. In Flash OCR, only table orientation and text detection need those pixels. The candidate converts table-bearing pages when collecting independent table crops and converts pages in input order as OCR detection consumes them.

The [MinerU baseline](https://github.com/opendatalab/MinerU/tree/a42ef86cf9a92406685607ace87eb953891b1d16) and the [candidate](https://github.com/apex-mochen/MinerU/commit/f9c6430bf2140dd79d60a1ba99ad27aa3933d44c) use the same page membership, rendering DPI, installed dependencies, model files, OCR detection and recognition batching, and output settings. The [OmniDocBench evaluator](https://github.com/opendatalab/OmniDocBench/tree/3b9b0bb6c778fff2a28c9123e2616443f1888296) stays fixed in both arms.

## Workloads

- **Mixed 18 pages** uses the 18 public OmniDocBench demo images re-embedded as an image-only PDF at 200 DPI. It covers nine original document categories. Each page keeps its original image pixels and annotation identity. The combined pagination is synthetic. ReportLab uses path-derived PDF image identifiers, so packed PDF hashes can differ by workspace. The embedded JPEG hashes, page dimensions, order, and annotation content are stable.
- **Repeated 54 pages** repeats the mixed workload three times in one PDF window to exercise longer input. It tests memory behavior with the same page types and repeats the original 18 unique source pages.

## Results

| Workload | Runs per arm | Baseline RSS | Candidate RSS | Baseline pages/s | Candidate pages/s | MiddleJSON |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 18 mixed pages | 2 | 2,696.6 MiB | 2,544.9 MiB | 0.307 | 0.301 | Same SHA-256 |
| 54 pages, mixed repeated | 1 | 3,974.6 MiB | 3,548.5 MiB | 0.323 | 0.328 | Same SHA-256 |

Median sampled tree RSS fell by 5.6% on the mixed case and by 10.7% in the single 54-page pair. The 54-page timing is descriptive. Throughput varied across runs, so the tested improvement is lower peak memory.

All 18 per-page Markdown files and all compared OmniDocBench per-page scores and matches were identical. Mean text edit distance was 0.02230 and mean reading-order edit distance was 0.14156 in both arms. Formula edit distance was 1.0 and table TEDS was 0.0 in both arms.

The source change passed 237 tests across the PDF lifecycle, block content, visual block, and CPU reuse suites. See [comparison.json](comparison.json) for individual runs, stage timings, digests, and match equality. See [corpus.json](corpus.json) for the input manifest.

## Measurement

Each parse starts a separate MinerU CLI process. The timer includes startup, model initialization, PDF rendering, OCR, output serialization, and process exit. Sampled tree RSS is the sum of RSS for the CLI and its children at each 50 ms poll. This is a Windows working-set measure and can count shared pages in multiple processes. Model byte hashes are in [model-receipt.json](model-receipt.json).

Both arms used Windows 11, Python 3.12.14, Intel Core i9-14900HX, ONNX Runtime DirectML 1.24.4 with the CPU execution provider, OpenCV 4.11.0, and four inference threads. The evaluator ran from source using Python 3.12.14 with the packages recorded in [evaluator-packages.json](evaluator-packages.json). OmniDocBench's pinned installation targets Python 3.10 and 3.11.

We compare complete MiddleJSON SHA-256 hashes before rendering per-page Markdown with MinerU's renderer. OmniDocBench compares the Markdown against the matching v1.6 annotations using quick matching, normalized edit distance and table TEDS. Flash produced no matched formula or HTML table content on these pages. Formula edit distance and TEDS were saturated, and CDM was excluded. Text, reading order, serialized structure and the exact output hashes supply the compatibility evidence for this path.

## Reproduce

The commands use PowerShell with a work directory on a volume that can hold three Git checkouts and local models. Use the same MinerU environment for both checkouts, with the upstream MinerU deps plus OpenCV and psutil. Run the evaluator in a separate environment with the source evaluator dependencies and CDM disabled.

```powershell
$experiment = (Get-Location).Path
$work = Join-Path $experiment scratch
New-Item -ItemType Directory -Force $work | Out-Null
git clone https://github.com/opendatalab/MinerU.git "$work/mineru"
git -C "$work/mineru" checkout --detach a42ef86cf9a92406685607ace87eb953891b1d16
git clone https://github.com/apex-mochen/MinerU.git "$work/lazy-pages"
git -C "$work/lazy-pages" checkout --detach f9c6430bf2140dd79d60a1ba99ad27aa3933d44c
git clone https://github.com/opendatalab/OmniDocBench.git "$work/omni"
git -C "$work/omni" checkout --detach 3b9b0bb6c778fff2a28c9123e2616443f1888296
curl.exe -fL "https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec/OmniDocBench.json" -o "$work/OmniDocBench-v16.json"
python "$experiment/get_models.py" $work
python "$experiment/prepare_corpus.py" $work
python "$experiment/bench_parse.py" $work "$work/mixed-corpus.pdf" baseline warm-baseline
python "$experiment/bench_parse.py" $work "$work/mixed-corpus.pdf" lazy lazy-18-b1
python "$experiment/bench_parse.py" $work "$work/mixed-corpus.pdf" lazy lazy-18-b2
python "$experiment/bench_parse.py" $work "$work/mixed-corpus.pdf" baseline mixed-a3
python "$experiment/bench_parse.py" $work "$work/mixed-corpus-x3.pdf" baseline big-a1 --pages 54
python "$experiment/bench_parse.py" $work "$work/mixed-corpus-x3.pdf" lazy big-b1 --pages 54
```

The parse runner takes the active Python environment and prepends the selected checkout. For Markdown rendering use that environment with the MinerU module on the import path.

```powershell
$env:MINERU_HOME = $work
$env:PYTHONPATH = "$work/mineru"
foreach ($tag in "warm-baseline", "lazy-18-b2") {
    python "$experiment/export_pages.py" $work $tag
    python "$experiment/omni_config.py" $work $tag
}
```

In the OmniDocBench environment, clear the MinerU code import path and run both evaluation configurations.

```powershell
Remove-Item Env:PYTHONPATH
Push-Location "$work/omni"
foreach ($tag in "warm-baseline", "lazy-18-b2") {
    python pdf_validation.py --config "$work/runs/$tag/omni-config.json"
}
Pop-Location
python "$experiment/compare.py" $work
```
