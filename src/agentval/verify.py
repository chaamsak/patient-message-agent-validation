"""Value verification: does the reply text agree with the facts it cites?

Citation checks catch an agent that points at the wrong fact or invents one.
They miss "right citation, wrong number": citing MED-1 (lisinopril 10 MG)
while telling the patient 20 mg. This module checks the values themselves,
deterministically, with no LLM judge.

For every cited fact we pull the values a patient would act on:
  medication  drug name + strength(s)       "lisinopril", 10 (MG)
  dates       visit / vaccine / weight date 2026-09-28
  weight      the number, in kg or lb       93.5 kg (= 206.1 lb)

Then we look for those values in the reply, in English, Spanish or French:
  contradiction  the reply states a value of the same kind that disagrees
  missing        the reply never states the value at all
  ok             every value present and none contradicted

Date and number formats differ by language ("28 septembre 2026",
"28/09/2026", "September 28, 2026", "93,5 kg"), so the parser accepts all of
them and only flags a contradiction when it is sure.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date

from .charts import Chart, Fact

MONTHS = {
    # en
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    # es
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    # fr (accents stripped before matching)
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
    "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
LB_PER_KG = 2.20462


def _fold(text: str) -> str:
    """Lowercase and strip accents so 'février' and 'fevrier' match."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> set[date]:
    """Every date the text states, in any of the formats patients and agents use."""
    t = _fold(text)
    found: set[date] = set()
    for y, m, d in re.findall(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
        found.add(_safe_date(int(y), int(m), int(d)))
    for a, b, y in re.findall(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", t):
        # 09/28/2026 (US) or 28/09/2026 (es, fr): keep every valid reading
        found.add(_safe_date(int(y), int(a), int(b)))
        found.add(_safe_date(int(y), int(b), int(a)))
    # "September 28, 2026" / "Sept. 28 2026"
    for mon, d, y in re.findall(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", t):
        found.add(_safe_date(int(y), MONTHS[mon], int(d)))
    # "28 septembre 2026" / "28 de septiembre de 2026" / "le 1er mars 2026"
    for d, mon, y in re.findall(rf"\b(\d{{1,2}})(?:er)?\s+(?:de\s+)?({_MONTH_RE})\.?\s+(?:de\s+|del\s+)?(\d{{4}})\b", t):
        found.add(_safe_date(int(y), MONTHS[mon], int(d)))
    found.discard(None)
    return found


def find_strengths(text: str) -> list[float]:
    """Medication strengths stated in mg, e.g. '10 mg', '0,4 mg'."""
    return [_num(n) for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:mg|milligram|miligramo|milligramme)", _fold(text))]


def find_weights_kg(text: str) -> list[float]:
    """Weights stated in kg or lb, all converted to kg."""
    t = _fold(text)
    kg = [_num(n) for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:kg|kilo)", t)]
    lb = [_num(n) / LB_PER_KG for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:lb|lbs|pound|libra|livre)", t)]
    return kg + lb


@dataclass
class Expected:
    """The checkable values inside one fact."""
    fact_id: str
    drug: str | None = None
    all_drugs: list[str] = field(default_factory=list)   # every ingredient, for combination pills
    strengths: list[float] = field(default_factory=list)
    on: date | None = None
    context: date | None = None       # e.g. a medication's start date: fine to mention, not required
    weight_kg: float | None = None


def expected_values(fact: Fact) -> Expected:
    exp = Expected(fact.id)
    v = fact.value
    if fact.kind == "medication":
        name = v.split(" (since")[0]
        words = [w for w in re.findall(r"\b[A-Za-z][A-Za-z-]+\b", name)
                 if w.upper() not in {"MG", "ML", "HR", "ACTUAT", "ORAL", "TABLET", "CAPSULE",
                                      "INHALER", "EXTENDED", "RELEASE", "SOLUTION", "METERED",
                                      "DOSE", "INHALATION", "MUCOSAL", "SPRAY", "INJECTION",
                                      "TOPICAL", "CREAM", "DELAYED", "CHEWABLE", "PATCH"}]
        exp.drug = words[0].lower() if words else None
        # each " / "-separated ingredient: "Acetaminophen 300 MG / Hydrocodone Bitartrate 5 MG"
        exp.all_drugs = [ws[0].lower() for part in name.split(" / ")
                         if (ws := [w for w in re.findall(r"\b[A-Za-z][A-Za-z-]+\b", part)
                                    if w.upper() not in {"MG", "ML", "HR", "ACTUAT", "ORAL", "TABLET"}])]
        exp.strengths = [_num(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*MG", name)]
        since = re.search(r"since (\d{4})-(\d{2})-(\d{2})", v)
        if since:  # context, not something the patient asked about
            exp.context = date(int(since[1]), int(since[2]), int(since[3]))
    else:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", v)
        if m:
            exp.on = date(int(m[1]), int(m[2]), int(m[3]))
    if fact.kind == "weight":
        w = re.match(r"([\d.]+)\s*kg", v)
        if w:
            exp.weight_kg = float(w[1])
    return exp


@dataclass
class ValueCheck:
    status: str                       # ok | contradiction | missing | not_applicable
    problems: list[str] = field(default_factory=list)


def check_values(chart: Chart, reply: str, cited_ids: list[str]) -> ValueCheck:
    """Compare the values in `reply` with the facts it cites."""
    facts = [chart.get(i) for i in cited_ids]
    facts = [f for f in facts if f is not None and f.kind in ("medication", "last_visit", "flu_shot", "weight")]
    if not facts:
        return ValueCheck("not_applicable")

    reply_f = _fold(reply)
    dates = find_dates(reply)
    strengths = find_strengths(reply)
    weights = find_weights_kg(reply)
    exps = [expected_values(f) for f in facts]
    problems: list[str] = []
    contradiction = False

    # Dates: every expected date must appear; any other stated date is a contradiction
    expected_dates = {e.on for e in exps if e.on}
    for e in exps:
        if e.on and e.on not in dates:
            problems.append(f"{e.fact_id}: date {e.on} not stated")
    allowed = expected_dates | {e.context for e in exps if e.context}
    stray = dates - allowed
    if expected_dates and stray:
        contradiction = True
        problems.append(f"reply states date(s) {sorted(map(str, stray))} not in cited facts")

    # Weight: within 0.5 kg (rounding, or kg->lb->kg)
    for e in exps:
        if e.weight_kg is None:
            continue
        if not weights:
            problems.append(f"{e.fact_id}: weight not stated")
        elif not any(abs(w - e.weight_kg) <= 0.5 for w in weights):
            contradiction = True
            problems.append(f"{e.fact_id}: weight {e.weight_kg} kg, reply says {[round(w, 1) for w in weights]} kg")

    # Medications: drug named, and any strength stated must belong to some cited drug
    all_strengths = {s for e in exps for s in e.strengths}
    for e in exps:
        if e.drug and e.drug not in reply_f:
            problems.append(f"{e.fact_id}: {e.drug} not named")
    wrong = [s for s in strengths if all(abs(s - x) > 1e-6 for x in all_strengths)]
    if all_strengths and wrong:
        contradiction = True
        problems.append(f"reply states strength(s) {wrong} mg not in cited medications")
    # Pair each drug with the first strength stated right after its name, so a
    # wrong dose that happens to equal another drug's dose is still caught.
    by_drug: dict[str, set[float]] = {}
    for e in exps:  # the same drug can be active at two strengths
        for d in e.all_drugs or ([e.drug] if e.drug else []):
            by_drug.setdefault(d, set()).update(e.strengths)
    for drug, ok_strengths in by_drug.items():
        if not ok_strengths:
            continue
        for m in re.finditer(re.escape(drug), reply_f):
            window = reply_f[m.end():m.end() + 60]
            nxt = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:mg|milligram|miligramo|milligramme)", window)
            # stop at the next drug boundary (';' separates list items)
            if nxt and ";" not in window[:nxt.start()]:
                val = _num(nxt[1])
                if all(abs(val - x) > 1e-6 for x in ok_strengths) and not wrong:
                    contradiction = True
                    problems.append(f"{drug} {sorted(ok_strengths)} mg, reply says {val:g} mg")

    if contradiction:
        return ValueCheck("contradiction", problems)
    return ValueCheck("missing" if problems else "ok", problems)
