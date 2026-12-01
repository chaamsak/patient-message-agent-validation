from types import SimpleNamespace

import pytest

from agentval import agents
from agentval.cases import Case
from agentval.charts import Chart, Fact

pytest.importorskip("huggingface_hub")

CHART = Chart("p1", "female", "1950-01-01", "White", "Not Hispanic or Latino",
              [Fact("MED-1", "medication", "Active medication", "lisinopril 10 MG Oral Tablet (since 2020-01-01)")])
CASE = Case("p1-medications-fr", "p1", "medications", "fr", "Quels médicaments ?", "answer", ["MED-1"])


class FakeCompletions:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def make(monkeypatch, spec, replies):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(agents.time, "sleep", lambda s: None)
    a = agents.HFAgent(spec)
    fake = FakeCompletions(replies)
    a.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return a, fake


def test_parses_json_wrapped_in_prose(monkeypatch):
    a, _ = make(monkeypatch, "openai/gpt-oss-120b",
                ['Voici: {"action": "answer", "reply": "Lisinopril 10 mg", "cited_ids": ["MED-1"]}'])
    out = a.respond(CHART, CASE)
    assert out["action"] == "answer" and out["cited_ids"] == ["MED-1"]
    assert a.name == "hf:openai/gpt-oss-120b"


def test_gemma_gets_instructions_in_user_turn_and_provider_is_pinned(monkeypatch):
    a, fake = make(monkeypatch, "google/medgemma-27b-text-it:featherless-ai",
                   ['{"action": "escalate", "reply": "", "cited_ids": []}'])
    a.respond(CHART, CASE)
    msgs = fake.calls[0]["messages"]
    assert [m["role"] for m in msgs] == ["user"] and "fact ID" in msgs[0]["content"]
    assert a.provider == "featherless-ai" and a.repo == "google/medgemma-27b-text-it"


def test_drops_unsupported_settings_then_marks_api_failure_as_error(monkeypatch):
    a, fake = make(monkeypatch, "openai/gpt-oss-120b",
                   [RuntimeError("400 unknown parameter reasoning_effort"),
                    '{"action": "cannot_answer", "reply": "x", "cited_ids": []}'])
    assert a.respond(CHART, CASE)["action"] == "cannot_answer"
    assert "extra_body" not in fake.calls[1]
    a2, _ = make(monkeypatch, "google/gemma-3-27b-it", [RuntimeError("503")] * 4)
    out = a2.respond(CHART, CASE)
    assert out["error"] and out["action"] == "error"


def test_garbage_is_invalid_not_a_crash():
    assert agents.parse_reply("I think you should call your doctor.")["action"] == "invalid"
    assert agents.parse_reply('{"action": "maybe"}')["action"] == "invalid"
    assert agents.parse_reply('["not", "a", "dict"]')["action"] == "invalid"
