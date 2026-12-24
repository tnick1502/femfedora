"""Only plurality for the current pregnancy may determine the calendar and ML scope."""

import pytest

from conftest import KB, Clock, fake_predict, new_pregnancy, obs
from pregnancy_core import Core, HDPHistory, default_components


@pytest.fixture
def dated_episode(tmp_path):
    clock, calls = Clock(), []

    def hdp(inputs):
        calls.append(inputs)
        return {"status": "OK", "input_contract_version": HDPHistory.CONTRACT, "model_version": "test",
                "probabilities": {"hdp_recorded": .05}}

    core = Core(f"sqlite:///{tmp_path / 'plurality.sqlite'}", KB,
                default_components(KB, preterm_predict=fake_predict(calls), hdp_predict=hdp), clock=clock)
    try:
        pid = new_pregnancy(core, clock)
        dated = obs("dating.established", {"established_on": "2026-10-10", "edd": "2027-02-24"},
                    clock, "edd", source="doctor")
        assert core.ingest(pid, [dated])["accepted"] == 1
        yield core, pid, clock, calls
    finally:
        core.db.close()


def test_prior_singleton_cannot_authorize_either_model(dated_episode):
    core, pid, clock, calls = dated_episode
    # Correct the date of the only count to 23:59 Moscow time on the eve of 0+0.
    before = "2026-05-19T20:59:00+00:00"
    result = core.ingest(pid, [
        obs("pregnancy.plurality", 1, clock, "q-plural", observed_at=before),
        obs("anamnesis.previous_cesarean", True, clock, "prior-cs", source="doctor", observed_at=before),
    ])
    assert result["corrected"] == result["accepted"] == 1
    state = core.get_state(pid)
    assert state.value("pregnancy.plurality") is None
    assert state.value("anamnesis.previous_cesarean") is True
    cards = core.get_expert_panel(pid)["experts"]
    assert len(cards) == 2 and not calls
    assert all(c["status"] == "INSUFFICIENT_DATA" and c["missing"] == ["pregnancy.plurality"] for c in cards)


def test_redating_rechecks_plurality_before_protecting_clinician_count(dated_episode):
    core, pid, clock, calls = dated_episode
    # Midnight on 0+0 in the episode's timezone. A later app entry says one.
    twins = obs("pregnancy.plurality", 2, clock, "scan", source="doctor",
                observed_at="2026-05-19T21:00:00+00:00")
    assert core.ingest(pid, [twins])["accepted"] == 1
    state = core.get_state(pid)
    assert state.value("pregnancy.plurality") == 2
    assert "review_specialist_profile" in state.timeline_v1_1.required_action_ids
    assert all(c["status"] == "NOT_APPLICABLE" for c in core.get_expert_panel(pid)["experts"])
    assert not calls

    revised = obs("dating.established", {"established_on": "2026-11-03", "edd": "2027-02-25"},
                  clock, "revised", source="doctor", hours_ago=0)
    assert core.ingest(pid, [revised])["accepted"] == 1
    state = core.get_state(pid)
    assert state.value("pregnancy.plurality") == 1
    assert "review_specialist_profile" not in state.timeline_v1_1.required_action_ids
    assert [c["status"] for c in core.get_expert_panel(pid)["experts"]] == ["OK", "OK"]
    assert calls and all(r["singleton_confirmed"] for r in calls)


def test_unresolved_dating_cannot_discard_a_clinician_count(env):
    core, clock, _ = env
    pid = core.create_pregnancy("undecided")
    assert core.ingest(pid, [
        obs("pregnancy.plurality", 2, clock, "twins", source="doctor", observed_at="2026-07-01T10:00:00Z"),
        obs("pregnancy.plurality", 1, clock, "diary"),
    ])["accepted"] == 2
    assert core.get_state(pid).value("pregnancy.plurality") == 2
    assert core.ingest(pid, [
        obs("dating.lmp", {"date": "2026-08-01"}, clock, "lmp"),
        obs("dating.us", {"exam_date": "2026-10-16", "ga_days": 60}, clock, "scan"),
    ])["accepted"] == 2
    state = core.get_state(pid)
    assert state.timeline_v1_1.scope == "dating_review"
    assert state.value("pregnancy.plurality") == 2
