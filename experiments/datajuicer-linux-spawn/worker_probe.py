"""External mapper for the fault-class checks in replay.py."""

import os
from urllib.request import urlopen

import multiprocess

from data_juicer.ops.base_op import OPERATORS, Mapper


@OPERATORS.register_module('worker_probe_mapper')
class WorkerProbeMapper(Mapper):
    def __init__(self, endpoint: str, fault: str = 'none', **kwargs):
        super().__init__(**kwargs)
        self.endpoint = endpoint
        self.fault = fault

    def process_single(self, sample):
        row_id = sample['id']
        if row_id == 3 and self.fault == 'python':
            raise ValueError('PROBE_PYTHON_ERROR row=3')
        if row_id == 3 and self.fault == 'exit':
            print(f'PROBE_WORKER_EXIT row=3 pid={os.getpid()}', flush=True)
            os._exit(86)

        request_url = f'{self.endpoint}/{row_id}/{os.getpid()}/{multiprocess.get_start_method()}'
        with urlopen(request_url, timeout=5) as response:
            sample['score'] = int(response.read())
        return sample
