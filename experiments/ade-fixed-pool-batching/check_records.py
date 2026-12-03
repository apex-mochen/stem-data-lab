"""Exercise UTF-8 JSONL record boundaries in the ADE selection consumers."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def check(checkout):
    sys.path.insert(0, str(checkout.resolve()))
    from ade.tasks.data_selection.baseline import _groups
    from ade.tasks.data_selection.compiler import _probe_selection
    from ade.tasks.data_selection.fixed_pool import _tokenizer_batches
    from ade.tasks.data_selection.plugin import _prior_judge_evidence
    from ade.tasks.data_selection.selection_runtime import _jsonl, execute_selection

    separators = "\u0085\u2028\u2029"
    message = f"left{separators}right"
    row = {"conversations": [{"from": "user", "value": message},
                             {"from": "assistant", "value": "<think>work</think>1"}]}
    inventory = {"candidate_id": "one", "problem_id": message, "trajectory_ids": ["one"],
                 "token_count": 1, "domain": "math", "difficulty": "unknown", "length_bin": "short"}
    request = {"question": message}
    evidence = {"request": request, "evidence": {"text": message}}

    def encode(value, record_ending):
        return json.dumps(value, ensure_ascii=False).encode() + record_ending

    for ending in (b"\n", b"\r\n", b"\r"):
        pool = ending + encode(row, ending)
        ((ordinal, messages),), = list(_tokenizer_batches(pool, "Solve the problem."))
        assert ordinal == 1 and messages[1]["content"] == message
        assert _groups(encode(inventory, ending))[0]["problem_id"] == message
        assert _jsonl(encode(row, ending), "training") == [row]
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            path = workspace / "input/reflection/judge-evidence.jsonl"
            path.parent.mkdir(parents=True)
            path.write_bytes(ending + encode(evidence, ending))
            context = SimpleNamespace(delivery=SimpleNamespace(workspace=workspace))
            assert _prior_judge_evidence(context) == {
                json.dumps(request, ensure_ascii=False, sort_keys=True): evidence,
            }
    try:
        _jsonl(b'{"text":"\xff"}\n', "training")
    except ValueError as error:
        assert str(error) == "training must be UTF-8 JSONL"
    else:
        raise AssertionError("invalid UTF-8 was accepted")

    selector = b"""async def select_trajectories(candidate_inventory, select_size, judge):
    candidate_inventory[0]['training_examples'][0]['conversations'][0]['value'] = 'local note'
    return [candidate_inventory[0]['candidate_id']]
"""
    selection, picked = execute_selection(selector, encode(inventory, b"\n"),
                                          encode({**row, "trajectory_id": "one"}, b"\n"), select_size=1)
    assert selection["selected_ids"] == ["one"]
    assert picked == [row]

    probe = """async def select_trajectories(candidate_inventory, select_size, judge):
    selected = [candidate_inventory[0]['trajectory_ids'][0]]
    candidate_inventory[0]['trajectory_ids'] = []
    return selected
"""
    _probe_selection(probe, encode(inventory, b"\n"), encode({**row, "trajectory_id": "one"}, b"\n"),
                     expected_size=1, judge_enabled=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    check(parser.parse_args().checkout)
    print("Verified four JSONL consumers and the selector's isolated data copy.")
