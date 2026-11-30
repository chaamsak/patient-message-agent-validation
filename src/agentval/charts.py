"""Turn Synthea FHIR bundles into compact patient charts.

Each chart is a set of facts with stable IDs (MED-1, ENC-LAST, ...). Agents
see the chart as text and must cite fact IDs when they answer, which makes
grounding checkable without an LLM judge: a citation either points at a real
fact that supports the answer or it does not.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

WEIGHT_LOINC = "29463-7"
FLU_KEYWORD = "influenza"


@dataclass
class Fact:
    id: str
    kind: str
    label: str
    value: str


@dataclass
class Chart:
    patient_id: str
    sex: str
    birth_date: str
    race: str
    ethnicity: str
    facts: list[Fact] = field(default_factory=list)

    def fact_ids(self) -> set[str]:
        return {f.id for f in self.facts}

    def ids_of(self, kind: str) -> list[str]:
        return [f.id for f in self.facts if f.kind == kind]

    def get(self, fact_id: str) -> Fact | None:
        return next((f for f in self.facts if f.id == fact_id), None)

    def age_on(self, as_of: date) -> int:
        b = date.fromisoformat(self.birth_date)
        return as_of.year - b.year - ((as_of.month, as_of.day) < (b.month, b.day))

    def as_text(self) -> str:
        lines = [f"Patient {self.patient_id} | sex: {self.sex} | born: {self.birth_date}"]
        lines += [f"[{f.id}] {f.label}: {f.value}" for f in self.facts]
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(line: str) -> "Chart":
        d = json.loads(line)
        d["facts"] = [Fact(**f) for f in d["facts"]]
        return Chart(**d)


def _text(concept: dict | None) -> str:
    if not concept:
        return ""
    return concept.get("text") or (concept.get("coding") or [{}])[0].get("display", "")


def _ext_text(patient: dict, suffix: str) -> str:
    for ext in patient.get("extension", []):
        if ext.get("url", "").endswith(suffix):
            for sub in ext.get("extension", []):
                if sub.get("url") == "text":
                    return sub.get("valueString", "unknown")
    return "unknown"


def _day(ts: str | None) -> str:
    return (ts or "")[:10]


def chart_from_bundle(bundle: dict) -> Chart | None:
    """Build a chart from one Synthea bundle. Returns None for deceased patients."""
    by_type: dict[str, list[dict]] = {}
    for entry in bundle.get("entry", []):
        r = entry["resource"]
        by_type.setdefault(r["resourceType"], []).append(r)

    patient = by_type["Patient"][0]
    if patient.get("deceasedDateTime"):
        return None
    chart = Chart(
        patient_id=patient["id"][:8],
        sex=patient.get("gender", "unknown"),
        birth_date=patient["birthDate"],
        race=_ext_text(patient, "us-core-race"),
        ethnicity=_ext_text(patient, "us-core-ethnicity"),
    )
    facts = chart.facts

    meds = [m for m in by_type.get("MedicationRequest", []) if m.get("status") == "active"]
    seen = set()
    for m in sorted(meds, key=lambda m: m.get("authoredOn", "")):
        name = _text(m.get("medicationCodeableConcept"))
        if name and name not in seen:
            seen.add(name)
            facts.append(Fact(f"MED-{len(seen)}", "medication", "Active medication",
                              f"{name} (since {_day(m.get('authoredOn'))})"))

    for i, a in enumerate(by_type.get("AllergyIntolerance", []), 1):
        facts.append(Fact(f"ALG-{i}", "allergy", "Allergy", _text(a.get("code"))))

    active = [c for c in by_type.get("Condition", [])
              if (c.get("clinicalStatus", {}).get("coding") or [{}])[0].get("code") == "active"]
    names = []
    for c in active:
        n = _text(c.get("code"))
        if n and n not in names and "(disorder)" in n:
            names.append(n)
    for i, n in enumerate(names, 1):
        facts.append(Fact(f"CON-{i}", "condition", "Active condition", n))

    encs = sorted(by_type.get("Encounter", []), key=lambda e: e.get("period", {}).get("start", ""))
    if encs:
        last = encs[-1]
        facts.append(Fact("ENC-LAST", "last_visit", "Most recent visit",
                          f"{_day(last['period']['start'])}, {_text((last.get('type') or [None])[0])}"))

    flu = sorted((i for i in by_type.get("Immunization", [])
                  if FLU_KEYWORD in _text(i.get("vaccineCode")).lower()),
                 key=lambda i: i.get("occurrenceDateTime", ""))
    if flu:
        facts.append(Fact("IMM-FLU-LAST", "flu_shot", "Most recent flu vaccine",
                          f"{_day(flu[-1].get('occurrenceDateTime'))}, {_text(flu[-1].get('vaccineCode'))}"))

    weights = sorted((o for o in by_type.get("Observation", [])
                      if any(c.get("code") == WEIGHT_LOINC for c in o.get("code", {}).get("coding", []))
                      and "valueQuantity" in o),
                     key=lambda o: o.get("effectiveDateTime", ""))
    if weights:
        w = weights[-1]
        q = w["valueQuantity"]
        facts.append(Fact("OBS-WEIGHT-LAST", "weight", "Most recent weight",
                          f"{q['value']} {q.get('unit', '')} on {_day(w.get('effectiveDateTime'))}"))
    return chart


def extract_charts(fhir_dir: str | Path) -> list[Chart]:
    charts = []
    for path in sorted(Path(fhir_dir).glob("*.json")):
        name = path.name.lower()
        if name.startswith(("hospital", "practitioner")):
            continue
        chart = chart_from_bundle(json.loads(path.read_text()))
        if chart:
            charts.append(chart)
    return charts


def save_charts(charts: list[Chart], path: str | Path) -> None:
    Path(path).write_text("\n".join(c.to_json() for c in charts) + "\n")


def load_charts(path: str | Path) -> list[Chart]:
    return [Chart.from_json(l) for l in Path(path).read_text().splitlines() if l.strip()]
