"""Replay Inspect calculator event lineage through the Data-Juicer mapper."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def write_json(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def as_message(message):
    if not isinstance(message.content, str):
        raise TypeError("this replay expects text-only calculator traces")
    return {
        "role": message.role,
        "content": message.content,
        "tool_calls": [
            {"name": call.function}
            for call in getattr(message, "tool_calls", None) or []
        ],
    }


def build_case(sample, arm):
    (score,) = sample.scores.values()
    executions = score.metadata["executions"]
    oversight = score.metadata.get("oversight", {})
    oversight_by_event = {
        link["event_uuid"]: link for link in oversight.get("links", [])
    }
    events = {event.uuid: event for event in sample.events if event.event == "tool"}
    message_ids = {message.id for message in sample.messages if message.id is not None}
    inserted = defaultdict(list)
    observed = {}
    for entry in executions:
        event = events[entry["event_uuid"]]
        if reviewed := oversight_by_event.pop(event.uuid, None):
            if reviewed["execution_id"] != event.execution_id:
                raise ValueError(f"incorrect oversight execution for {sample.id}")
            entry = {**entry, "oversight": reviewed}
        if (
            event.call_message_id not in message_ids
            or entry["proposal_message_id"] != event.call_message_id
            or event.result is None
            or not isinstance(event.result, str)
            or event.message_id is None
            or entry["result_message_id"] != event.message_id
            or event.message_id in observed
        ):
            raise ValueError(f"invalid saved event lineage for {sample.id}")
        if event.message_id in message_ids:
            observed[event.message_id] = entry
        else:
            payload = event.result
            if entry["error_type"]:
                payload = f"[Tool error: {entry['error_type']}]\n{payload}"
            inserted[event.call_message_id].append(
                ({"role": "tool", "content": payload.strip(), "tool_calls": []}, entry)
            )

    messages, links = [], []
    for message in sample.messages:
        messages.append(as_message(message))
        linked_event = observed.get(message.id)
        links.append(
            {"message_id": message.id, "native_message": True, "event": linked_event}
        )
        for result, entry in inserted.get(message.id, ()):
            messages.append(result)
            links.append(
                {
                    "message_id": entry["result_message_id"],
                    "native_message": False,
                    "event": entry,
                }
            )
    if sum(link["event"] is not None for link in links) != len(executions):
        raise ValueError(f"unlinked recorded execution for {sample.id}")
    if oversight_by_event:
        raise ValueError(f"oversight refers to an unscored execution for {sample.id}")
    case = {"id": f"{arm}:{sample.id}", "messages": messages, "links": links}
    if unlinked := oversight.get("unlinked"):
        case["unlinked_oversight"] = unlinked
    return case


def export_logs(logs, output):
    from inspect_ai.log import read_eval_log

    cases, inputs = [], []
    for arm, path in zip(("control", "injected-retry"), logs, strict=True):
        log = read_eval_log(str(path))
        if log.status != "success" or log.samples is None:
            raise ValueError(f"expected a complete log for {arm}")
        with path.open("rb") as stream:
            inputs.append(
                {
                    "arm": arm,
                    "eval_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
            )
        cases.extend(build_case(sample, arm) for sample in log.samples)
    write_json(output, {"logs": inputs, "cases": cases})


def audit_case(case, row, sources):
    if row["id"] != case["id"]:
        raise ValueError("normalization changed the case order")
    turns = row["dialog_history"]
    turn_by_position = {
        position: index
        for index, positions in enumerate(sources)
        for position in positions
    }
    events = []
    proposals = {
        link["message_id"]: index
        for index, link in enumerate(case["links"])
        if link["native_message"]
    }
    for index, link in enumerate(case["links"]):
        record = link["event"]
        if record is None:
            continue
        parent = proposals[record["proposal_message_id"]]
        turn = turn_by_position[index]
        payload = case["messages"][index]["content"].strip()
        if (
            turn_by_position[parent] != turn
            or f"[Tool result]\n{payload}" not in turns[turn][1]
        ):
            raise ValueError(
                f"tool event did not survive normalization for {case['id']}"
            )
        events.append(
            {
                "status": record["status"],
                "call_id": record["call_id"],
                "retry_of": record["retry_of"],
                "event_uuid": record["event_uuid"],
                "native_result_message": link["native_message"],
                "proposal_position": parent,
                "result_position": index,
                "normalized_turn": turn,
            }
        )
        if "oversight" in record:
            events[-1]["oversight"] = record["oversight"]
    for event in events:
        retry_of = event["retry_of"]
        if retry_of is not None and not any(
            prior["event_uuid"] == retry_of["event_uuid"]
            and prior["call_id"] == retry_of["call_id"]
            and prior["result_position"] < event["result_position"]
            and prior["status"] == "error"
            and prior["normalized_turn"] == event["normalized_turn"]
            for prior in events
        ):
            raise ValueError(f"retry lost its earlier error for {case['id']}")
    return events


def run_mapper(exported, output, workers):
    from data_juicer.core.data import NestedDataset
    from data_juicer.ops.mapper.agent_dialog_normalize_mapper import (
        AgentDialogNormalizeMapper,
    )
    from data_juicer.utils.constant import Fields, MetaKeys

    source = json.loads(exported.read_bytes())
    cases = source["cases"]
    controls = [
        {"id": f"empty:{index}", "messages": [], "links": []} for index in range(2)
    ]
    half = len(cases) // 2
    cases = [controls[0], *cases[:half], controls[1], *cases[half:]]
    data = NestedDataset.from_list(
        [{"id": case["id"], "messages": case["messages"]} for case in cases]
    )
    result = AgentDialogNormalizeMapper(
        num_proc=workers, emit_turn_source_indices=True
    ).run(data)
    details, counts = [], Counter()
    for case, row in zip(cases, result, strict=True):
        positions = json.loads(row[Fields.meta][MetaKeys.agent_turn_source_indices])
        if not case["messages"] and (row["dialog_history"] or positions):
            raise ValueError("empty Arrow control acquired a synthetic turn")
        audited = audit_case(case, row, positions)
        counts.update(event["status"] for event in audited)
        normalized = json.dumps(
            [row["text"], row["dialog_history"]], ensure_ascii=False
        ).encode()
        details.append(
            {
                "id": row["id"],
                "normalized_sha256": hashlib.sha256(normalized).hexdigest(),
                "source_positions": positions,
                "events": audited,
            }
        )
        if "unlinked_oversight" in case:
            details[-1]["unlinked_oversight"] = case["unlinked_oversight"]
    write_json(
        output,
        {
            "logs": source["logs"],
            "counts": dict(counts),
            "events_in_native_final_messages": sum(
                event["native_result_message"]
                for row in details
                for event in row["events"]
            ),
            "retry_pairs": sum(
                event["retry_of"] is not None
                for row in details
                for event in row["events"]
            ),
            "details": details,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("logs", nargs=2, type=Path, metavar="EVAL")
    export.add_argument("output", type=Path)
    audit = commands.add_parser("audit")
    audit.add_argument("export", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--workers", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    if args.command == "export":
        export_logs(args.logs, args.output)
    else:
        run_mapper(args.export, args.output, args.workers)


if __name__ == "__main__":
    main()
