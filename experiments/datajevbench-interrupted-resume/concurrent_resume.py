"""Exercise two ordinary DataJevBench CLI processes on the same 500-task run."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ENGINE = '''\
import hashlib
import os
from pathlib import Path
import time

def create(gate, middle):
    gate = Path(gate)

    def run(request):
        with (gate / f"requests-{os.getpid()}.txt").open("a", encoding="utf-8") as stream:
            stream.write(request["id"] + "\\n")
        if request["id"] == middle and not (gate / "release").exists():
            try:
                with (gate / "paused").open("x", encoding="utf-8") as holder:
                    holder.write(str(os.getpid()))
            except FileExistsError:
                pass
            else:
                deadline = time.monotonic() + 90
                while not (gate / "release").exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError("Timed out waiting for test gate")
                    time.sleep(0.01)
        index = int(hashlib.sha256(request["id"].encode()).hexdigest(), 16) % len(request["labels"])
        return {"answer": request["labels"][index]}

    return run
'''


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def replay(args):
    checkout = args.checkout.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    gate = output / "gate"
    gate.mkdir()
    assets = [json.loads(line) for line in (checkout / "benchmark/inputs.jsonl").read_bytes().split(b"\n") if line.strip()]
    assert len(assets) == 500
    middle = assets[250]["id"]
    (output / "race_engine.py").write_text(ENGINE, encoding="utf-8")
    options = output / "options.json"
    settings = output / "settings.json"
    options.write_text(json.dumps({"gate": str(gate), "middle": middle}), encoding="utf-8")
    settings.write_text(json.dumps({"inference_method": "mechanical control", "input_format": "v0.5",
                                    "hardware": "CPU", "retry_policy": "resume"}), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(output), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    cli = [sys.executable, "-m", "datajevbench.cli"]

    def run_cmd(directory):
        return [*cli, "run", "--engine", "race_engine:create", "--engine-options", str(options),
                "--settings", str(settings), "--model-id", "mechanical", "--model-revision", "1",
                "--backend", "local", "--backend-revision", "1", "--out", str(directory)]

    def call(argv):
        return subprocess.run(argv, cwd=checkout, env=env, capture_output=True, text=True, timeout=60)

    tested = output / "run"
    with (output / "owner.log").open("wb") as driver_log:
        owner = subprocess.Popen(run_cmd(tested), cwd=checkout, env=env, stdout=driver_log, stderr=subprocess.STDOUT)
        try:
            mark = gate / "paused"
            deadline = time.monotonic() + 15
            while not mark.exists():
                if owner.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("First runner did not reach the gate")
                time.sleep(0.02)
            journal = tested / "results.jsonl"
            prefix = journal.read_bytes()
            assert len(prefix.split(b"\n")) == 251
            second = call([*run_cmd(tested), "--resume"])
            score_while_active = call([*cli, "score", "--run", str(tested)])
            if args.expected == "before":
                assert second.returncode == score_while_active.returncode == 0
                (gate / "release").touch()
                assert owner.wait(timeout=60) == 0
            else:
                assert second.returncode and "Run directory is already in use" in second.stderr
                assert score_while_active.returncode and "Run directory is already in use" in score_while_active.stderr
                assert journal.read_bytes() == prefix
                assert len(list(gate.glob("requests-*.txt"))) == 1
                assert not (tested / "scores.json").exists()
                owner.terminate()
                assert owner.wait(timeout=10) != 0
        finally:
            if owner.poll() is None:
                owner.terminate()
                owner.wait(timeout=10)

    counts = Counter()
    resume_count = None
    if args.expected == "after":
        partial = b'{"id":"unfinished","error":"\xe4\xb8'
        with journal.open("ab") as stream:
            stream.write(partial)
        (gate / "release").touch()
        continued = call([*run_cmd(tested), "--resume"])
        if continued.returncode:
            raise RuntimeError(continued.stderr)
        resume_count = json.loads(continued.stdout)["discarded_partial_result_bytes"]
        assert resume_count == len(partial)
        assert journal.read_bytes().startswith(prefix)
    events = [json.loads(line) for line in journal.read_bytes().split(b"\n") if line.strip()]
    counts.update(event["id"] for event in events)
    final_score = call([*cli, "score", "--run", str(tested)])
    receipt = {"revision": args.revision, "setting": args.expected, "source_rows": len(assets),
               "locked_prefix_rows": 250, "prefix_sha256": sha(prefix), "journal_rows": len(events),
               "duplicate_ids": sum(count > 1 for count in counts.values()),
               "concurrent_resume_exit": second.returncode, "concurrent_score_exit": score_while_active.returncode,
               "final_score_exit": final_score.returncode, "discarded_partial_bytes": resume_count}
    if args.expected == "before":
        assert len(events) == 750 and receipt["duplicate_ids"] == 250
        assert final_score.returncode and "attempt sequence invalid" in final_score.stderr
    else:
        assert len(events) == 500 and receipt["duplicate_ids"] == 0 and final_score.returncode == 0
        independent = output / "independent"
        assert call(run_cmd(independent)).returncode == 0
        independent_score = call([*cli, "score", "--run", str(independent)])
        assert independent_score.returncode == 0
        resumed, one_pass = (json.loads(item.stdout) for item in (final_score, independent_score))
        assert all(resumed[key] == one_pass[key] for key in ("overall", "by_subset", "complete"))
        receipt["score_matches_uninterrupted_run"] = True
        receipt["scored_rows"] = resumed["attempted"]
        receipt["overall"] = resumed["overall"]
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected", choices=("before", "after"), required=True)
    parser.add_argument("--revision", required=True)
    replay(parser.parse_args())
