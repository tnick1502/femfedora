"""A preliminary maternal GBS result is a flag, never an interpretation."""

from datetime import timedelta

import pytest

from conftest import KB
from pregnancy_core.state import build_state
from test_weekly_timeline import SUBJECT, item, pregnancy, result, write


GBS = {"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True}


@pytest.mark.parametrize("value", ["positive", "negative"])
def test_candidate_does_not_close_screen_or_expose_value_and_confirmation_replaces_it(env, value):
    core, clock, _ = env
    pid = pregnancy(env, 245)
    result(env, pid, "lab.gbs", value, "sample", source="lab", metadata=GBS, confirmation="candidate")
    state = core.get_state(pid)
    assert state.gbs_pending and state.value("lab.gbs") is None
    check = item(env, pid, "kr288.gbs")
    assert check.fulfillment == "not_done" and "review_gbs_for_delivery" not in check.required_action_ids
    clock.advance(days=2)
    update = result(env, pid, "lab.gbs", value, "sample", source="lab", metadata=GBS,
                    ago=2, reported_at=clock().isoformat())
    assert update["corrected"] == 1
    state = core.get_state(pid)
    assert not state.gbs_pending and state.value("lab.gbs") == value
    assert item(env, pid, "kr288.gbs").fulfillment == "satisfied"


@pytest.mark.parametrize("changes", [
    {"fetus_id": "singleton"}, {"status": "cancelled"}, {"quality": "invalid"}, {"performed": False},
    {"ago": 1}, {"episode_id": "other"}, {"subject_id": "other"},
])
def test_invalid_or_unrelated_candidate_is_not_pending(env, changes):
    pid = pregnancy(env, 245)
    result(env, pid, "lab.gbs", "positive", confirmation="candidate", metadata=GBS, **changes)
    assert not env[0].get_state(pid).gbs_pending


def test_conflicting_result_identity_and_retraction(env):
    pid = pregnancy(env, 250)
    result(env, pid, "lab.gbs", "negative", "shared", confirmation="candidate", metadata=GBS)
    write(env, pid, "timeline.result", {"code": "lab.gbs", "result_id": "shared", "value": "positive",
          "performed": True, "confirmation": "candidate", "quality": "valid", "metadata": GBS}, "conflict")
    assert not env[0].get_state(pid).gbs_pending
    write(env, pid, "timeline.result", None, "conflict", status="entered_in_error")
    assert env[0].get_state(pid).gbs_pending
    write(env, pid, "timeline.result", None, "shared", status="entered_in_error")
    assert not env[0].get_state(pid).gbs_pending


def test_same_time_verified_lab_report_takes_precedence_over_a_separate_candidate(env):
    pid = pregnancy(env, 250)
    write(env, pid, "lab.gbs", "negative", "confirmed", source="lab")
    result(env, pid, "lab.gbs", "positive", "other", confirmation="candidate")
    state = env[0].get_state(pid)
    assert state.value("lab.gbs") == "negative" and not state.gbs_pending


@pytest.mark.parametrize("event", ["delivery", "window_end", "new_result"])
def test_old_candidate_does_not_outlive_the_screen(env, event):
    core, clock, _ = env
    pid = pregnancy(env, 258)
    result(env, pid, "lab.gbs", "positive", "a", confirmation="candidate", metadata=GBS)
    clock.advance(days=1)
    assert core.get_state(pid).gbs_pending
    if event == "window_end":
        clock.advance(days=1)
    elif event == "delivery":
        write(env, pid, "timeline.delivery", {"delivery_id": "birth"}, "birth")
    else:
        result(env, pid, "lab.gbs", "negative", "b", metadata=GBS)
    assert not core.get_state(pid).gbs_pending


def test_requires_both_report_and_receipt_at_cutoff(env):
    core, clock, _ = env
    pid = pregnancy(env, 245)
    clock.advance(days=2)
    report = clock() - timedelta(days=1)
    result(env, pid, "lab.gbs", "positive", ago=2, confirmation="candidate", metadata=GBS,
           reported_at=report.isoformat())
    facts = core._facts(pid)

    def pending(at):
        return build_state(facts, KB, core.components, today=at.date(), as_of=at, tz="Europe/Moscow",
                           subject_id=SUBJECT, meta={"pregnancy_id": pid}).gbs_pending

    assert not pending(report) and pending(clock())
    next(f for f in facts if f["concept"] == "timeline.result")["received_at"] = report - timedelta(hours=1)
    assert not pending(report - timedelta(seconds=1)) and pending(report)
