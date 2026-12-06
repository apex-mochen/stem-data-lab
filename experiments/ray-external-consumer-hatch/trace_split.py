"""Install observational tracing in the disposable Ray runtime only."""
from pathlib import Path
import sys

replay, runtime, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
target = runtime / 'ray/data/_internal/experimental/execution/streaming_executor.py'
source = replay / mode / 'streaming_executor.py'
code = source.read_text(encoding='utf-8')
key = '        # The operator records its own grant metric, by deadlock kind.'
assert code.count(key) == 1
trace = '''        import os
        import json

        diagnostic = os.environ.get("RAY_LOCAL_HATCH_TRACE")
        if diagnostic:
            diagnostic_state = self._output_node[1]
            observation = [now, diagnostic_state.num_waiting_consumers,
                           diagnostic_state.has_pending_output_bundles(),
                           locals().get("external_consumer_waiting", False), relieved_op is not None]
            with open(diagnostic, "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(observation) + "\\n")
'''
target.write_text(code.replace(key, trace + key), encoding='utf-8', newline='\n')
