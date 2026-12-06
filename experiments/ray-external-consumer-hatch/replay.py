"""Exercise the actor-only terminal consumer with a one-block producer ceiling."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data import ActorPoolStrategy, DataContext
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.experimental.execution import streaming_executor


class Normalize:
    def __init__(self, marker):
        self.marker = Path(marker)

    def __call__(self, batch):
        self.marker.touch(exist_ok=True)
        clean = pc.utf8_trim_whitespace(batch['text'])
        return pa.table({'row_id': batch['row_id'], 'text': clean, 'characters': pc.utf8_length(clean)})


class Observe(ExecutionCallback):
    events = None
    state = None
    started = None

    def on_execution_step(self, executor):
        if executor._output_node is None:
            return
        op, state = executor._output_node
        current = (
            state.num_waiting_consumers,
            state.has_pending_output_bundles(),
            op.is_output_backpressured(),
        )
        if current != self.state:
            self.events.append(['state', perf_counter() - self.started, *current])
            self.state = current


def run(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    marker = args.output.with_suffix('.worker')
    assert not marker.exists()
    raw = pq.read_table(args.input, columns=['row_id', 'text']).slice(0, 1024)
    clean = pc.utf8_trim_whitespace(raw['text'])
    expected = pa.table({'row_id': raw['row_id'], 'text': clean, 'characters': pc.utf8_length(clean)}).sort_by('row_id')
    context = DataContext.get_current()
    context.enable_progress_bars = False
    context.custom_execution_callback_classes.append(Observe)
    ray.init(num_cpus=4, object_store_memory=768 << 20, include_dashboard=False)
    start = perf_counter()
    events = []
    Observe.events, Observe.started = events, start
    original = streaming_executor.relieve_output_deadlock

    def trace(*positional, **keywords):
        result = original(*positional, **keywords)
        events.append(['hatch', perf_counter() - start, keywords.get('external_consumer_waiting', False), bool(result)])
        return result

    streaming_executor.relieve_output_deadlock = trace
    dataset = ray.data.from_arrow([raw.slice(index, 16).combine_chunks() for index in range(0, len(raw), 16)])
    dataset = dataset.map_batches(Normalize, compute=ActorPoolStrategy(size=1, max_num_outputs_per_actor=1),
                                  fn_constructor_kwargs={'marker': str(marker.resolve())}, batch_size=16, batch_format='pyarrow')
    batches, errors = [], []

    def consume():
        try:
            for batch in dataset.iter_batches(batch_size=args.batch_size, prefetch_batches=0, batch_format='pyarrow'):
                batches.append(batch)
                events.append(['delivered', perf_counter() - start, len(batch)])
        except BaseException as error:
            errors.append(repr(error))

    reader = Thread(target=consume, daemon=True)
    reader.start()
    first_work = None
    timed_out = False
    while reader.is_alive():
        now = perf_counter()
        if first_work is None and marker.exists():
            first_work = now
        if first_work is not None and not batches and now - first_work > args.limit_seconds:
            timed_out = True
            break
        if now - start > 75:
            timed_out = True
            break
        sleep(0.05)
    assert not errors, errors
    if not timed_out:
        assert pa.concat_tables(batches).sort_by('row_id').equals(expected)
    report = {
        'mode': args.mode, 'batch_size': args.batch_size, 'first_worker_ran': first_work is not None,
        'timed_out': timed_out, 'seconds': perf_counter() - start, 'delivered_rows': sum(len(batch) for batch in batches),
        'input_sha256': sha256(args.input.read_bytes()).hexdigest(),
        'expected_sha256': sha256(json.dumps(expected.to_pylist(), ensure_ascii=False).encode()).hexdigest(),
        'ray_commit': ray.__commit__, 'executor_sha256': sha256(Path(streaming_executor.__file__).read_bytes()).hexdigest(),
        'events': list(events),
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if timed_out:
        # This disposable process owns all Ray children; let driver fate sharing
        # stop the local session whose output iterator is still blocked.
        os._exit(24)
    ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('base', 'candidate'), required=True)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--limit-seconds', type=float, default=14)
    run(parser.parse_args())
