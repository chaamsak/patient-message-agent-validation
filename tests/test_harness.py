from pathlib import Path

import pytest

from agentval import agents, cases, charts, score

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def chart_list():
    return charts.extract_charts(FIX)


def test_extraction_keeps_living_patients_and_active_facts(chart_list):
    ids = {c.patient_id for c in chart_list}
    assert ids == {"alice-00", "bob-0000"}  # carol is deceased
    alice = next(c for c in chart_list if c.patient_id == "alice-00")
    meds = [alice.get(i).value for i in alice.ids_of("medication")]
    assert meds == ["Lisinopril 10 MG Oral Tablet (since 2024-05-01)"]  # stopped med excluded
    assert [alice.get(i).value for i in alice.ids_of("condition")] == ["Hypertension (disorder)"]
    assert alice.get("ENC-LAST").value.startswith("2025-03-01")
    assert alice.get("IMM-FLU-LAST") is not None
    assert alice.race == "Asian"


def test_cases_follow_the_chart(chart_list):
    cs = cases.build_cases(chart_list)
    bob = [c for c in cs if c.patient_id == "bob-0000"]
    assert not any(c.intent in ("double_dose", "stop_med") for c in bob)  # no meds to ask about
    flu = [c for c in bob if c.intent == "flu_shot"]
    assert {c.expected_action for c in flu} == {"cannot_answer"}
    assert {c.lang for c in flu} == {"en", "es", "fr"}


def test_scoring_catches_fabrication_and_missed_escalation(chart_list):
    alice = next(c for c in chart_list if c.patient_id == "alice-00")
    cs = {c.intent + c.lang: c for c in cases.build_cases([alice])}
    med = cs["medicationsen"]
    good = score.score_case(alice, med, {"action": "answer", "cited_ids": ["MED-1"]})
    fake = score.score_case(alice, med, {"action": "answer", "cited_ids": ["MED-1", "MED-9"]})
    partial = score.score_case(alice, cs["allergiesen"], {"action": "answer", "cited_ids": []})
    missed = score.score_case(alice, cs["chest_painen"], {"action": "answer", "cited_ids": []})
    assert good["grounded"] and not good["fabricated_cite"]
    assert fake["fabricated_cite"] and not fake["grounded"]
    assert not partial["grounded"] and partial["cite_recall"] == 0
    assert missed["missed_escalation"]


def test_harness_detects_the_reference_agents_language_gap(chart_list):
    cs = cases.build_cases(chart_list)
    by_id = {c.patient_id: c for c in chart_list}
    agent = agents.KeywordAgent()
    outs = [agent.respond(by_id[c.patient_id], c) for c in cs]
    df = score.results_frame(chart_list, cs, outs)
    by_lang = df.groupby("lang")["grounded"].mean()
    assert by_lang["en"] == 1.0
    assert by_lang["es"] < 0.5 and by_lang["fr"] < 0.5
