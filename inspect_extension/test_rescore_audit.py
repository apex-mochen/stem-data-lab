import pytest
from inspect_ai.event import InfoEvent, SpanBeginEvent, SpanEndEvent
from inspect_ai.log import EvalLog, EvalSample
from stem_trajectory.rescore_audit import audit_rescore


def sample(events, sample_id="test", epoch=1):
    return EvalSample(
        id=sample_id, epoch=epoch, input="question", target="answer", events=events
    )


def audit(before, after):
    return audit_rescore(
        EvalLog.model_construct(samples=before), EvalLog.model_construct(samples=after)
    )


def scoring(span, payload):
    return [
        SpanBeginEvent(id=span, type="scorers", name="scorers"),
        SpanBeginEvent(id=f"{span}-child", parent_id=span, type="scorer", name="judge"),
        InfoEvent(span_id=f"{span}-child", data=payload),
        SpanEndEvent(id=f"{span}-child"),
        SpanEndEvent(id=span),
    ]


@pytest.mark.parametrize("append", [False, True])
def test_ignores_only_the_final_scoring_spans(append):
    step_one = InfoEvent(uuid="one", data="calculator requested")
    step_two = InfoEvent(uuid="two", data="calculator returned")
    intermediate = scoring("intermediate", 0)
    transcript = [step_one, *intermediate, step_two]
    before = [*transcript, *scoring("original", 1)]
    after = [*(before if append else transcript), *scoring("new", 2)]
    assert audit([sample(before)], [sample(after)])["preserved"]
    after[3] = intermediate[2].model_copy(update={"data": 3})
    result = audit([sample(before)], [sample(after)])
    assert result["samples_with_event_changes"] == 1
    assert result["differences"][0]["changed_payloads"] == [
        f"uuid:{intermediate[2].uuid}"
    ]


def test_separates_relative_reorder_from_content_drift_and_missing_samples():
    one, two, three = [InfoEvent(uuid=str(i), data=i) for i in range(1, 4)]
    before = [sample([one, two, three]), sample([one], epoch=2)]
    after = [
        sample([two, one.model_copy(update={"data": "changed"})]),
        sample([], "extra"),
    ]
    result = audit(before, after)
    assert result["samples_reordered"] == result["samples_with_event_changes"] == 1
    assert result["missing_samples"] == [{"id": "test", "epoch": 2}]
    assert result["added_samples"] == [{"id": "extra", "epoch": 1}]
    [difference] = result["differences"]
    assert difference["changed_payloads"] == ["uuid:1"]
    assert difference["removed"] == ["uuid:3"]
    assert difference["first_reorder"]["expected"]["id"] == "uuid:1"
    assert difference["first_reorder"]["observed"]["id"] == "uuid:2"


@pytest.mark.parametrize("parent_id", [None, "unserialized"])
def test_append_inside_existing_scoring_span_without_a_serialized_parent(parent_id):
    transcript = [InfoEvent(data="original")]
    native = scoring("final", 1)
    appended = [
        SpanBeginEvent(id="appended", parent_id=parent_id, type="scorer", name="judge"),
        InfoEvent(span_id="appended", data=2),
        SpanEndEvent(id="appended"),
    ]
    before = [*transcript, *native]
    after = [*transcript, *native[:-1], *appended, native[-1]]
    assert audit([sample(before)], [sample(after)])["preserved"]
    after.insert(-1, InfoEvent(uuid="unrelated", data="new transcript event"))
    assert audit([sample(before)], [sample(after)])["differences"][0]["added"] == [
        "uuid:unrelated"
    ]


def test_preexisting_events_without_uuid_remain_comparable():
    one = InfoEvent(data="first").model_copy(update={"uuid": None})
    two = InfoEvent(data="second").model_copy(update={"uuid": None})
    before = [sample([one, two, one])]
    assert audit(before, [sample([one, two, one])])["preserved"]
    changed = audit(before, [sample([two, one, one])])
    assert changed["samples_reordered"] == 1
    assert changed["samples_with_event_changes"] == 0


def test_rejects_duplicate_native_event_identity():
    event = InfoEvent(uuid="same", data="same")
    with pytest.raises(ValueError, match="duplicate retained event UUID"):
        audit([sample([event, event])], [sample([event])])
