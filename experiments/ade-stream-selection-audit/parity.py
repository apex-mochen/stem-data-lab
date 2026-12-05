"""Verify audit input edge cases and atomic failure behavior."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

from ade.engine.trial_artifacts import TrialArtifactPublisher, write_sft_selection_audit
from ade.engine.storage.atomic import write_text_atomic


def candidate(record_id, *, alternate=False):
    row = {"instruction": "数学\u2028题", "input": "3 + 5", "output": "8"}
    row["record_id" if alternate else "trajectory_id"] = record_id
    return json.dumps(row, ensure_ascii=False).encode("utf-8")


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        workspace = TrialArtifactPublisher(root).workspace("audit", "sft", "p000", "probe")
        selection = root / "selection.json"
        selected = root / "selected.json"
        pool = root / "pool.jsonl"
        selection.write_text('{"selected_ids": ["a"], "selection_size": 1}', encoding="utf-8")
        selected.write_bytes(b'[{"instruction":"1+1","output":"2"}]')
        kwargs = {
            "selection_path": selection, "selected_data_path": selected, "candidate_pool_path": pool,
        }
        pool.write_bytes(candidate("a") + b"\r\n \r\n" + candidate("b", alternate=True))
        records = write_sft_selection_audit(workspace, **kwargs)
        record = next(record for record in records if record.kind == "candidate_pool")
        out = workspace.root / record.path
        published = out.read_bytes()
        rows = [json.loads(line) for line in published.splitlines()]
        assert record.metadata == {"record_count": 2}
        assert [row["record_id"] for row in rows] == ["a", "b"]
        assert [row["question"] for row in rows] == ["数学\u2028题\n\nInput:\n3 + 5"] * 2
        cases = [
            (b" \n\t\n", "non-empty JSONL objects"),
            (candidate("a") + b"\n[]\n", "non-empty JSONL objects"),
            (candidate("a") + b"\n{", "Expecting property name"),
            (candidate("a") + b"\n\xff", "invalid start byte"),
            (candidate("a") + b"\n" + candidate("a", alternate=True), "unique trajectory"),
            (candidate("b"), "lack candidate records"),
            (candidate("a") + b"\n" + b'{"instruction":"1","output":"2"}', "unique trajectory"),
            (candidate("a") + b"\n" + b'{"trajectory_id":"x","output":"1"}', "requires"),
            (candidate("a") + b"\r" + candidate("b"), "Extra data"),
        ]
        for content, message in cases:
            pool.write_bytes(content)
            try:
                write_sft_selection_audit(workspace, **kwargs)
            except ValueError as error:
                assert message in str(error), str(error)
            else:
                raise AssertionError("Invalid pool accepted")
            assert out.read_bytes() == published
            assert list(out.parent.glob(f".{out.name}.*.tmp")) == []

        def chunks():
            yield "new text"
            raise RuntimeError("aborted stream")

        atomic = root / "atomic.txt"
        write_text_atomic(atomic, "original")
        try:
            write_text_atomic(atomic, chunks())
        except RuntimeError:
            assert atomic.read_text(encoding="utf-8") == "original"
        else:
            raise AssertionError("Broken chunk stream accepted")
        assert list(root.glob(".atomic.txt.*.tmp")) == []
    print("Nine late or malformed candidate inputs and one interrupted text write were rejected.")


if __name__ == "__main__":
    main()
