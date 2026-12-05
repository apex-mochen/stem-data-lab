"""Compare preserved transcript events in an original and a rescored Inspect log."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import NamedTuple

from inspect_ai.event import Event, SpanBeginEvent, SpanEndEvent
from inspect_ai.log import EvalLog, EvalSample, read_eval_log


class EventRef(NamedTuple):
    position: int
    event: str
    sha256: str


def _final_scoring_span(events: Sequence[Event]) -> set[str]:
    for event in reversed(events):
        if isinstance(event, SpanBeginEvent) and event.name == event.type == "scorers":
            return {event.id}
    return set()


def _index_events(
    events: Sequence[Event], scoring_roots: set[str]
) -> dict[str, EventRef]:
    children: dict[str | None, list[str]] = defaultdict(list)
    declared_spans = {event.id for event in events if isinstance(event, SpanBeginEvent)}
    open_scoring: set[str] = set()
    pending = list(scoring_roots)
    for event in events:
        if isinstance(event, SpanBeginEvent):
            children[event.parent_id].append(event.id)
            if event.id in scoring_roots:
                open_scoring.add(event.id)
            elif (
                open_scoring
                and event.type == "scorer"
                and event.parent_id not in declared_spans
            ):
                # Inspect can append a scorer with a parent span that was not serialized.
                pending.append(event.id)
        elif isinstance(event, SpanEndEvent):
            open_scoring.discard(event.id)
    scoring_spans: set[str] = set()
    while pending:
        span = pending.pop()
        if span in scoring_spans:
            continue
        scoring_spans.add(span)
        pending.extend(children.get(span, []))

    indexed: dict[str, EventRef] = {}
    occurrences: Counter[str] = Counter()
    for position, event in enumerate(events):
        span = (
            event.id
            if isinstance(event, (SpanBeginEvent, SpanEndEvent))
            else event.span_id
        )
        if span in scoring_spans:
            continue
        payload = json.dumps(
            event.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if event.uuid is None:
            occurrences[digest] += 1
            key = f"legacy:{digest}:{occurrences[digest]}"
        else:
            key = f"uuid:{event.uuid}"
            if key in indexed:
                raise ValueError(f"duplicate retained event UUID {event.uuid!r}")
        indexed[key] = EventRef(position, event.event, digest)
    return indexed


def _audit_events(before: Sequence[Event], after: Sequence[Event]) -> dict:
    original_scoring = _final_scoring_span(before)
    left = _index_events(before, original_scoring)
    # Appending a score keeps the old final scoring span ahead of the new one.
    right = _index_events(after, original_scoring | _final_scoring_span(after))
    common = left.keys() & right.keys()
    before_order = [key for key in left if key in common]
    after_order = [key for key in right if key in common]
    first_reorder = None
    for rank, (expected, observed) in enumerate(
        zip(before_order, after_order, strict=True)
    ):
        if expected != observed:
            first_reorder = {
                "retained_rank": rank,
                "expected": {"id": expected, **left[expected]._asdict()},
                "observed": {"id": observed, **right[observed]._asdict()},
            }
            break
    return {
        "before_events": len(left),
        "after_events": len(right),
        "removed": [key for key in left if key not in right],
        "added": [key for key in right if key not in left],
        "changed_payloads": [
            key for key in before_order if left[key].sha256 != right[key].sha256
        ],
        "first_reorder": first_reorder,
    }


def _index_samples(log: EvalLog) -> dict[tuple[int | str, int], EvalSample]:
    if log.samples is None:
        raise ValueError("transcript audit requires a log with samples")
    samples = {(sample.id, sample.epoch): sample for sample in log.samples}
    if len(samples) != len(log.samples):
        raise ValueError("duplicate sample ID and epoch in log")
    return samples


def audit_rescore(before: EvalLog, after: EvalLog) -> dict:
    """Check event payload and relative order outside the final scoring spans."""
    left = _index_samples(before)
    right = _index_samples(after)
    summary = {
        "samples_checked": 0,
        "events_checked": 0,
        "samples_reordered": 0,
        "samples_with_event_changes": 0,
    }
    differences = []
    for (sample_id, epoch), sample in left.items():
        updated = right.get((sample_id, epoch))
        if updated is None:
            continue
        comparison = _audit_events(sample.events, updated.events)
        reordered = comparison["first_reorder"] is not None
        changed = any(
            comparison[name] for name in ("removed", "added", "changed_payloads")
        )
        summary["samples_checked"] += 1
        summary["events_checked"] += comparison["before_events"]
        summary["samples_reordered"] += reordered
        summary["samples_with_event_changes"] += changed
        if reordered or changed:
            differences.append({"id": sample_id, "epoch": epoch, **comparison})
    missing = [{"id": key[0], "epoch": key[1]} for key in left if key not in right]
    added = [{"id": key[0], "epoch": key[1]} for key in right if key not in left]
    return {
        **summary,
        "preserved": not (differences or missing or added),
        "missing_samples": missing,
        "added_samples": added,
        "differences": differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--require-preserved", action="store_true")
    args = parser.parse_args()
    result = audit_rescore(
        read_eval_log(args.before, resolve_attachments=True),
        read_eval_log(args.after, resolve_attachments=True),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.require_preserved and not result["preserved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
