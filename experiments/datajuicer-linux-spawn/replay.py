"""Distinguish a mapper exception from a worker exit using the normal CLI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


REVISION = '66797faf55b76a1e1ac7531a303fbd65883c98c2'
CANDIDATE = 'f96eccf6cff45f30d54edfe5f74bde85618a50d8'
ROW_COUNT = 32
CASES = (
    ('healthy-one', 1, 'none', False),
    ('healthy-two', 2, 'none', False),
    ('healthy-package-two', 2, 'none', False),
    ('exception-one', 1, 'python', False),
    ('exception-two', 2, 'python', False),
    ('exception-skip', 2, 'python', True),
    ('worker-exit', 2, 'exit', True),
)


class ScoringHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        raw_id, raw_pid, method = self.path.strip('/').split('/')
        row_id, pid = int(raw_id), int(raw_pid)
        with self.server.state_lock:
            self.server.worker_pids.add(pid)
            self.server.methods.add(method)
            self.server.in_flight += 1
            self.server.peak = max(self.server.peak, self.server.in_flight)
        try:
            time.sleep(0.05)
            body = str(row_id * 7).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        finally:
            with self.server.state_lock:
                self.server.in_flight -= 1

    def log_message(self, *_args):
        pass


def run_case(checkout, output, source, mode, start_method, name, workers, fault, skip_errors):
    run = output / name
    run.mkdir()
    plugin_dir = run / 'plugins'
    plugin_dir.mkdir()
    original_mapper = Path(__file__).with_name('worker_probe.py')
    module_name = 'worker_probe'
    mapper = plugin_dir / 'worker_probe.py'
    if name == 'healthy-package-two':
        module_name = 'worker_probe_package'
        mapper = plugin_dir / module_name
        mapper.mkdir()
        (mapper / '__init__.py').write_text('from . import probe\n', encoding='utf-8')
        shutil.copyfile(original_mapper, mapper / 'probe.py')
    else:
        shutil.copyfile(original_mapper, mapper)
    result = run / 'job' / 'result.jsonl'
    config = run / 'recipe.yaml'
    env = os.environ.copy()
    extra_root = str(plugin_dir) if mode == 'pythonpath-control' else None
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(checkout), extra_root, env.get('PYTHONPATH'))))
    env['PYTHONFAULTHANDLER'] = '1'
    env['PYTHONUTF8'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MP_START_METHOD'] = start_method

    with ThreadingHTTPServer(('127.0.0.1', 0), ScoringHandler) as server:
        server.state_lock = threading.Lock()
        server.in_flight = server.peak = 0
        server.worker_pids = set()
        server.methods = set()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config.write_text(json.dumps({
            'executor_type': 'default',
            'dataset': {'configs': [{'type': 'local', 'path': source.as_posix()}]},
            'export_path': result.as_posix(),
            'work_dir': run.as_posix(),
            'job_id': 'job',
            'np': workers,
            'auto_op_parallelism': False,
            'use_cache': False,
            'use_checkpoint': False,
            'skip_op_error': skip_errors,
            'custom_operator_paths': [mapper.as_posix()],
            'process': [{'worker_probe_mapper': {
                'num_proc': workers,
                'endpoint': f'http://127.0.0.1:{server.server_port}',
                'fault': fault,
            }}],
        }), encoding='utf-8')
        start = time.perf_counter()
        try:
            with (run / 'cli.log').open('wb') as log:
                completed = subprocess.run(
                    [sys.executable, str(checkout / 'tools' / 'process_data.py'), '--config', str(config)],
                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90,
                )
            elapsed = time.perf_counter() - start
        finally:
            server.shutdown()
            thread.join()
        live_workers = len(server.worker_pids)
        peak = server.peak

    log_text = (run / 'cli.log').read_text(encoding='utf-8', errors='replace')
    rows = [json.loads(line) for line in result.read_text(encoding='utf-8').splitlines()] if result.exists() else []
    expected_ids = [row_id for row_id in range(ROW_COUNT) if fault != 'python' or row_id != 3]
    missing_module = f"ModuleNotFoundError: No module named '{module_name}'" in log_text
    expected_import_failure = mode == 'original' and start_method == 'spawn'
    expected_success = not expected_import_failure and (fault == 'none' or (fault == 'python' and skip_errors))
    assert (completed.returncode == 0) == expected_success, (name, completed.returncode, run)
    if expected_success:
        assert [(row['id'], row['score']) for row in rows] == [(row_id, row_id * 7) for row_id in expected_ids]
        assert live_workers == workers and peak == workers, (name, live_workers, peak)
        assert server.methods == {start_method}, (name, server.methods)
    else:
        assert not result.exists(), name
    python_error = 'PROBE_PYTHON_ERROR row=3' in log_text
    worker_exit = 'PROBE_WORKER_EXIT row=3 pid=' in log_text
    abrupt_pool_error = 'One of the subprocesses has abruptly died during map operation' in log_text
    assert missing_module == expected_import_failure, (name, run)
    assert python_error == (fault == 'python'), (name, run)
    assert worker_exit == (fault == 'exit'), (name, run)
    assert abrupt_pool_error == (expected_import_failure or fault == 'exit'), (name, run)

    return {
        'case': name,
        'workers_requested': workers,
        'skip_op_error': skip_errors,
        'exit_code': completed.returncode,
        'missing_custom_module': missing_module,
        'python_error_visible': python_error,
        'worker_exit_marker_visible': worker_exit,
        'abrupt_pool_error_visible': abrupt_pool_error,
        'worker_pids_at_service': live_workers,
        'worker_start_methods': sorted(server.methods),
        'peak_concurrent_requests': peak,
        'output_rows': len(rows),
        'output_sha256': hashlib.sha256(result.read_bytes()).hexdigest() if rows else None,
        'cli_wall_seconds': round(elapsed, 3),
    }


def main():
    import datasets
    import multiprocess
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=['original', 'candidate', 'pythonpath-control'], default='candidate')
    parser.add_argument('--start-method', choices=['fork', 'spawn'], required=True)
    args = parser.parse_args()
    expected = CANDIDATE if args.mode == 'candidate' else REVISION
    output = args.output.resolve()
    output.mkdir()
    with tarfile.open(args.archive) as archive:
        revision = archive.pax_headers.get('comment')
        if revision != expected:
            raise ValueError(f'Expected Data-Juicer {expected}, got {revision}')
        archive.extractall(output / 'checkout', filter='data')
    checkout = output / 'checkout' / ('candidate' if args.mode == 'candidate' else 'base')
    source = output / 'input.jsonl'
    source.write_text(''.join(json.dumps({'id': i, 'text': f'fixture row {i}'}) + '\n'
                              for i in range(ROW_COUNT)), encoding='utf-8')
    selected = CASES if args.mode == 'candidate' else CASES[:3]
    cases = [
        run_case(checkout, output, source, args.mode, args.start_method, *case)
        for case in selected
    ]
    assert len({case['output_sha256'] for case in cases[:3]}) == 1, cases[:3]
    receipt = {
        'source_revision': revision,
        'platform': platform.system(),
        'python': platform.python_version(),
        'datasets': datasets.__version__,
        'multiprocess': multiprocess.__version__,
        'input_rows': ROW_COUNT,
        'mode': args.mode,
        'mp_start_method': args.start_method,
        'cases': cases,
    }
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
