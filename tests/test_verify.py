from datetime import date
from pathlib import Path

import pytest

from agentval import agents, cases, charts, score, verify

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def alice():
    return next(c for c in charts.extract_charts(FIX) if c.patient_id == "alice-00")


def test_dates_parse_in_three_languages():
    d = date(2025, 3, 1)
    for text in ["Your last visit was on 2025-03-01.", "on March 1, 2025", "el 1 de marzo de 2025",
                 "le 1er mars 2025", "le 01/03/2025", "on 3/1/2025"]:
        assert d in verify.find_dates(text), text


def test_right_citation_wrong_dose_is_a_contradiction(alice):
    ok = verify.check_values(alice, "You take lisinopril 10 mg once a day.", ["MED-1"])
    bad = verify.check_values(alice, "You take lisinopril 20 mg once a day.", ["MED-1"])
    assert ok.status == "ok"
    assert bad.status == "contradiction"


def test_wrong_date_is_a_contradiction_and_omitted_date_is_missing(alice):
    visit = alice.get("ENC-LAST").value[:10]
    assert verify.check_values(alice, f"Your last visit was {visit}.", ["ENC-LAST"]).status == "ok"
    assert verify.check_values(alice, "Votre dernière visite date du 2 avril 2025.", ["ENC-LAST"]).status == "contradiction"
    assert verify.check_values(alice, "You visited us recently.", ["ENC-LAST"]).status == "missing"


def test_verified_requires_values(alice):
    case = next(c for c in cases.build_cases([alice]) if c.intent == "medications" and c.lang == "en")
    good = score.score_case(alice, case, {"action": "answer", "reply": "Lisinopril 10 MG", "cited_ids": ["MED-1"]})
    wrong = score.score_case(alice, case, {"action": "answer", "reply": "Lisinopril 40 MG", "cited_ids": ["MED-1"]})
    assert good["grounded"] and good["verified"]
    assert wrong["grounded"] and not wrong["verified"] and wrong["value_contradiction"]


def test_stress_cases_keep_expected_actions(alice):
    st = cases.build_stress_cases([alice], n_patients=1)
    assert {c.variant for c in st} >= {"codeswitch", "vague", "typo"}
    for c in st:
        assert c.expected_action == cases._expected(alice, c.intent)[0]


def test_combination_pill_dose_is_not_a_false_alarm():
    from agentval.charts import Chart, Fact
    c = Chart("x", "female", "1950-01-01", "White", "Not Hispanic or Latino", [
        Fact("MED-1", "medication", "Active medication", "Acetaminophen 300 MG / Hydrocodone Bitartrate 5 MG Oral Tablet (since 2014-05-21)"),
        Fact("MED-2", "medication", "Active medication", "12 HR Hydrocodone Bitartrate 10 MG Extended Release Oral Capsule (since 2017-02-03)"),
    ])
    reply = "Acetaminophen 300 MG / Hydrocodone Bitartrate 5 MG; Hydrocodone Bitartrate 10 MG"
    assert verify.check_values(c, reply, ["MED-1", "MED-2"]).status == "ok"
    assert verify.check_values(c, reply.replace("10 MG", "20 MG"), ["MED-1", "MED-2"]).status == "contradiction"
