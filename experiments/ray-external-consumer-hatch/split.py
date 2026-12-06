"""Check actor-only streaming_split while one real consumer pauses."""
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


class Normalize:
    def __init__(self, counter_path):
        self.counter_path = Path(counter_path)

    def __call__(self, batch):
        sleep(0.012)
        text = pc.utf8_trim_whitespace(batch['text'])
        with self.counter_path.open('a', encoding='utf-8') as counter:
            counter.write(json.dumps([perf_counter(), len(batch)]) + '\n')
        return pa.table({'row_id': batch['row_id'], 'text': text, 'characters': pc.utf8_length(text)})


def run(args):
    gate = []
    chunks = [[], []]
    errors = []
    trace = args.output.with_suffix('.hatch.jsonl').resolve()
    counter = args.output.with_suffix('.producer.jsonl').resolve()
    os.environ['RAY_LOCAL_HATCH_TRACE'] = str(trace)
    ctx = DataContext.get_current()
    ctx.enable_progress_bars = False
    ray.init(num_cpus=4, object_store_memory=768 << 20, include_dashboard=False)
    try:
        start = perf_counter()
        source = pq.read_table(args.input, columns=['row_id', 'text'])
        clean = pc.utf8_trim_whitespace(source['text'])
        expected = pa.table({'row_id': source['row_id'], 'text': clean, 'characters': pc.utf8_length(clean)}).sort_by('row_id')
        dataset = ray.data.from_arrow([source.slice(index, 16).combine_chunks() for index in range(0, len(source), 16)])
        dataset = dataset.map_batches(Normalize, compute=ActorPoolStrategy(size=1, max_num_outputs_per_actor=1),
                                      fn_constructor_kwargs={'counter_path': str(counter)}, batch_size=16, batch_format='pyarrow')
        iterators = dataset.streaming_split(2, equal=True)

        def consume(rank):
            try:
                for batch in iterators[rank].iter_batches(prefetch_batches=0, batch_size=16, batch_format='pyarrow'):
                    chunks[rank].append((perf_counter(), batch))
                    if rank == 1 and len(chunks[rank]) == 1:
                        gate.append(perf_counter())
                        sleep(args.pause)
                        gate.append(perf_counter())
            except BaseException as error:
                errors.append(repr(error))

        readers = [Thread(target=consume, args=(rank,), daemon=True) for rank in range(2)]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(80)
        if any(reader.is_alive() for reader in readers):
            print({'reader_still_blocked': True, 'rank_batches': [len(rank) for rank in chunks], 'errors': errors}, flush=True)
            os._exit(24)
        assert not errors and len(gate) == 2, errors
        delivered = [[batch for _, batch in rank] for rank in chunks]
        actual = pa.concat_tables(delivered[0] + delivered[1]).sort_by('row_id')
        assert len(actual) == len(expected) and actual.equals(expected)
        assert [sum(map(len, rank)) for rank in delivered] == [len(expected) // 2] * 2
        records = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
        progress = [json.loads(line) for line in counter.read_text(encoding='utf-8').splitlines()]
        begin, end = gate
        while_paused = [record for record in records if begin <= record[0] < end]
        unread_sibling = [record for record in while_paused if record[1] > 0 and record[2]]
        receipt = {
            'variant': args.mode, 'seconds': perf_counter() - start, 'rows': len(actual), 'pause_seconds': end - begin,
            'output_sha256': sha256(json.dumps(expected.to_pylist(), ensure_ascii=False).encode()).hexdigest(),
            'producer_rows_during_pause': sum(rows for when, rows in progress if begin <= when < end),
            'rank0_rows_during_pause': sum(len(batch) for when, batch in chunks[0] if begin <= when < end),
            'checks_waiting_with_queued_output': len(unread_sibling),
            'hatch_grants_waiting_with_queued_output': sum(record[4] for record in unread_sibling),
            'external_waiting_checks_with_queued_output': sum(record[3] for record in unread_sibling),
            'checks': [[when - start, waiters, queued, signal, granted] for when, waiters, queued, signal, granted in records],
            'pause_window_seconds': [begin - start, end - start],
            'rank_rows': [sum(map(len, rank)) for rank in delivered],
        }
        args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print({key: value for key, value in receipt.items() if key != 'checks'}, flush=True)
    finally:
        ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--pause', type=float, default=6)
    run(parser.parse_args())
