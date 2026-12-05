"""Apply the proposed hunk to an isolated copy of the pinned Ray module."""

from hashlib import sha256
from pathlib import Path
import sys


patch, source, destination = map(Path, sys.argv[1:])
lines = patch.read_bytes().splitlines(keepends=True)
hunk = next(index for index, line in enumerate(lines) if line.startswith(b"@@"))
old = b"".join(line[1:] for line in lines[hunk + 1:] if line[:1] in (b" ", b"-"))
new = b"".join(line[1:] for line in lines[hunk + 1:] if line[:1] in (b" ", b"+"))
raw = source.read_bytes()
if raw.count(old) != 1:
    raise RuntimeError("Proposed hunk does not identify one exact source range")
fixed = raw.replace(old, new, 1)
staged = destination.with_suffix(".staged")
staged.write_bytes(fixed)
staged.replace(destination)
print("Original resource_bank.py:", sha256(raw).hexdigest())
print("Candidate resource_bank.py:", sha256(fixed).hexdigest())
