# Data-Juicer custom mapper import with Linux spawn

This is a Linux replay for [issue #685](https://github.com/datajuicer/data-juicer/issues/685) and [PR #1362](https://github.com/datajuicer/data-juicer/pull/1362). It uses the normal Data-Juicer CLI on Ubuntu 24.04.5, Python 3.12.3, datasets 4.8.4 and multiprocess 0.70.19. A local loopback service scores 32 fixed records. Each worker that reaches the service reports its actual start method.

| Configuration | Single-file mapper with one worker | Single file with two workers | Package with two workers |
| --- | --- | --- | --- |
| Main with fork | 32 ordered rows | 32 ordered rows | 32 ordered rows |
| Main with spawn | Import error, no requests | Import error, no requests | Import error, no requests |
| PR head with spawn | 32 ordered rows | 32 ordered rows | 32 ordered rows |
| Main with spawn and explicit PYTHONPATH | 32 ordered rows | 32 ordered rows | 32 ordered rows |

All nine successful healthy exports matched byte-for-byte. The PR also preserved the distinction between a mapper exception and a deliberately exited worker. With skip enabled, the ordinary exception yielded the other 31 rows, while the process exit failed the job. This isolates one cause of the error reported in #685.

Create archives from the indicated Data-Juicer commits in a checkout with the project's dependencies installed. The replay checks the commit IDs recorded by Git in the archives, then runs each arm with explicit startup mode.

```sh
git archive --format=tar --prefix=base/ -o base.tar 66797faf55b76a1e1ac7531a303fbd65883c98c2 data_juicer tools
git archive --format=tar --prefix=candidate/ -o candidate.tar f96eccf6cff45f30d54edfe5f74bde85618a50d8 data_juicer tools
python replay.py base.tar out-fork --mode original --start-method fork
python replay.py base.tar out-spawn --mode original --start-method spawn
python replay.py candidate.tar out-candidate --mode candidate --start-method spawn
python replay.py base.tar out-control --mode pythonpath-control --start-method spawn
```

[Fork](fork.json) · [Spawn](spawn.json) · [PR head](candidate-spawn.json) · [PYTHONPATH control](control-spawn.json)
