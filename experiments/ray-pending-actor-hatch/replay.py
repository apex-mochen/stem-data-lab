"""Verify native actor backpressure while an autoscaled worker initializes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic_ns, perf_counter, sleep

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import ray
from ray.data import ActorPoolStrategy, DataContext
from ray.data._internal.experimental.execution.operators import (
    actor_pool,
    actor_pool_map_operator,
)
from ray.data._internal.execution.execution_callback import ExecutionCallback


class Producer:
    def __init__(self, gate):
        gate = Path(gate)
        try:
            (gate / 'first').touch(exist_ok=False)
        except FileExistsError:
            marker = gate / f'started-{os.getpid()}'
            marker.write_text(str(monotonic_ns()), encoding='ascii')
            marker.replace(gate / 'started')
            limit = perf_counter() + 80
            while not (gate / 'release').exists():
                assert perf_counter() < limit, 'Initializer gate never opened'
                sleep(0.025)

    def __call__(self, batch):
        sleep(0.015)
        text = pc.utf8_trim_whitespace(batch['text'])
        return pa.table({'row_id': batch['row_id'], 'text': text, 'characters': pc.utf8_length(text)})


class Consumer:
    def __call__(self, batch):
        return batch


def hold_initializer(gate, duration, stop):
    while not stop.is_set() and not (gate / 'started').exists():
        stop.wait(0.02)
    if not stop.is_set() and not stop.wait(duration):
        marker = gate / 'release.tmp'
        marker.write_text(str(monotonic_ns()), encoding='ascii')
        marker.replace(gate / 'release')


def instrument(events):
    pool_cls = actor_pool._ExperimentalActorPool
    operator_cls = actor_pool_map_operator.ExperimentalActorPoolMapOperator
    relieve = operator_cls.relieve_backpressure_deadlock
    ready = pool_cls.pending_to_running
    release = pool_cls.release_backpressure_deadlock_headroom

    def release_and_measure(pool):
        reason = actor_pool.HeadroomReason.BACKPRESSURE_DEADLOCK
        reserved = sum(pool.holds_headroom(actor_id, reason) for actor_id in pool._id_to_actor)
        if reserved:
            events.append(('hatch_release', monotonic_ns(), str(pool._map_worker_cls_name),
                           pool.num_running_actors(), len(pool._pending_actors), reserved))
        return release(pool)

    def relieve_and_measure(operator):
        info = operator.get_actor_info()
        granted = relieve(operator)
        if granted:
            events.append(('hatch_grant', monotonic_ns(), str(operator.name), info.running, info.pending))
        return granted

    def ready_and_measure(pool, ready_ref):
        actor = ready(pool, ready_ref)
        if actor is not None:
            events.append(('actor_ready', monotonic_ns(), str(pool._map_worker_cls_name), pool.num_running_actors(), len(pool._pending_actors)))
        return actor

    operator_cls.relieve_backpressure_deadlock = relieve_and_measure
    pool_cls.pending_to_running = ready_and_measure
    pool_cls.release_backpressure_deadlock_headroom = release_and_measure


class ObserveStages(ExecutionCallback):
    events = None
    previous = None

    def on_execution_step(self, executor):
        snapshot = []
        for operator in executor._topology:
            if isinstance(operator, actor_pool_map_operator.ExperimentalActorPoolMapOperator):
                state = operator.get_actor_info()
                snapshot.append((str(operator.name), state.running, state.pending))
        if snapshot != self.previous:
            self.previous = snapshot
            self.events.append(('stages', monotonic_ns(), snapshot))


def run(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gate = args.output.with_suffix('.gate')
    gate.mkdir()
    raw = pq.read_table(args.input, columns=['row_id', 'text']).slice(0, args.rows)
    clean = pc.utf8_trim_whitespace(raw['text'])
    expected = pa.table({'row_id': raw['row_id'], 'text': clean, 'characters': pc.utf8_length(clean)})
    ray.init(num_cpus=4, object_store_memory=1536 << 20, include_dashboard=False)
    stop = Event()
    timer = Thread(target=hold_initializer, args=(gate, args.hold, stop), daemon=True)
    events = []
    instrument(events)
    context = DataContext.get_current()
    context.enable_progress_bars = False
    ObserveStages.events = events
    context.custom_execution_callback_classes.append(ObserveStages)
    timer.start()
    try:
        beginning = monotonic_ns()
        ds = ray.data.from_arrow([raw.slice(i, args.block).combine_chunks() for i in range(0, len(raw), args.block)])
        ds = ds.map_batches(Producer, batch_size=args.block, batch_format='pyarrow',
            compute=ActorPoolStrategy(min_size=1, max_size=args.capacity, max_num_outputs_per_actor=1),
            fn_constructor_kwargs={'gate': str(gate)})
        ds = ds.map_batches(Consumer, batch_size=args.downstream, batch_format='pyarrow',
            compute=ActorPoolStrategy(size=1))
        output = []
        for batch in ds.iter_batches(batch_size=args.downstream, batch_format='pyarrow'):
            events.append(('delivery', monotonic_ns(), len(batch)))
            output.append(batch)
        elapsed = (monotonic_ns() - beginning) / 1e9
        assert pa.concat_tables(output).sort_by("row_id").equals(expected.sort_by("row_id"))
        start = int((gate / 'started').read_text()) if (gate / 'started').exists() else None
        release = int((gate / 'release').read_text()) if (gate / 'release').exists() else None
        delivered_while_pending = 0
        producer_pending = 0
        for event in sorted(events, key=lambda event: event[1]):
            if event[0] == 'stages':
                producer_pending = next((pending for name, _, pending in event[2] if 'Producer' in name), 0)
            elif event[0] == 'delivery' and producer_pending:
                delivered_while_pending += event[2]
        receipt = {
            'delivered_while_pending': delivered_while_pending,
            'first_delivery_seconds': next((event[1] - beginning) / 1e9 for event in events if event[0] == 'delivery'),
            'variant': args.variant, 'rows': raw.num_rows, 'seconds': elapsed, 'gate_hold_seconds': args.hold,
            'source_sha256': sha256(args.input.read_bytes()).hexdigest(),
            'output_sha256': sha256(json.dumps(expected.to_pylist(), ensure_ascii=False).encode()).hexdigest(),
            'actor_pool_sha256': sha256(Path(actor_pool.__file__).read_bytes()).hexdigest(),
            'actor_pool_map_sha256': sha256(Path(actor_pool_map_operator.__file__).read_bytes()).hexdigest(),
            'ray_native_commit': ray.__commit__, 'gate_started_ns': start, 'gate_released_ns': release,
            'started_seconds': (start - beginning) / 1e9 if start else None,
            'released_seconds': (release - beginning) / 1e9 if release else None,
            'delivered_while_initializing': sum(event[2] for event in events if event[0] == 'delivery' and start and start <= event[1] < (release or float('inf'))),
            'grants_while_pending': sum(event[0] == 'hatch_grant' and event[4] > 0 for event in events),
            'events': [[kind, (timestamp - beginning) / 1e9, *detail] for kind, timestamp, *detail in events],
        }
        args.output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        print({key: value for key, value in receipt.items() if key != 'events'}, flush=True)
    finally:
        stop.set()
        timer.join(3)
        (gate / 'release').touch(exist_ok=True)
        ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--hold', type=float, default=12)
    parser.add_argument('--rows', type=int, default=1024)
    parser.add_argument('--block', type=int, default=16)
    parser.add_argument('--downstream', type=int, default=256)
    parser.add_argument('--capacity', type=int, default=2)
    run(parser.parse_args())
