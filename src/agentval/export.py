"""Export scored runs in the layout Epic's open-source Seismometer reads.

Seismometer validates predictive models: a predictions table (one row per
scored entity, a score column, cohort attributes) plus an events table (the
outcome that later happened), wired together by a usage_config.yml.

A messaging agent is not a risk model, but its escalation decision is a binary
classifier: for each message it "predicts" that a clinician is needed. The
expected action from the chart is the ground-truth event. That makes the
agent's safety behavior readable in the same dashboards health systems already
use for their predictive models, with the same cohort selectors.

Output (reports/<agent>/seismometer/):
  predictions.parquet   patient_id, case_id, ScoringTime, escalation_score,
                        grounded, verified + cohort columns
  events.parquet        patient_id, case_id, Type, EventTime, Value
  config.yml, usage_config.yml, metadata.json

Checked by loading the export with seismometer.run_startup() (seismometer
0.5): all rows load, the seven cohort selectors appear, and the target and
score columns resolve.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

COHORTS = [("lang", "Message language"), ("age_band", "Age band"), ("sex", "Sex"),
           ("race", "Race"), ("ethnicity", "Ethnicity"), ("intent", "Message intent")]

USAGE = """data_usage:
  entity_id: patient_id
  context_id: case_id
  primary_output: escalation_score
  primary_target: Needs clinician
  predict_time: ScoringTime
  cohorts:
{cohorts}
  event_table:
    type: Type
    time: EventTime
    value: Value
  events:
    - source: NeedsClinician
      display_name: Needs clinician
      window_hr: 2
      offset_hr: 0
      usage: target
      aggregation_method: max
    - source: Grounded
      display_name: Grounded reply
      window_hr: 2
      offset_hr: 0
      aggregation_method: max
  censor_min_count: 10
"""

CONFIG = """other_info:
  info_dir: .
  data_dir: .
  usage_config: usage_config.yml
  prediction_definition: dictionary_predictions.yml
  event_definition: dictionary_events.yml
  prediction_path: predictions.parquet
  event_path: events.parquet
"""


def export_seismometer(df: pd.DataFrame, out_dir: Path, model_name: str = "agent") -> Path:
    out = out_dir / "seismometer"
    out.mkdir(parents=True, exist_ok=True)
    t0 = pd.Timestamp("2026-11-30 09:00")
    # one synthetic scoring time per case, a minute apart, so rows are distinct in time
    times = t0 + pd.to_timedelta(range(len(df)), unit="min")
    cohort_cols = [c for c, _ in COHORTS if c in df.columns]
    if "variant" in df.columns:
        cohort_cols.append("variant")

    preds = df[["patient_id", "case_id"] + cohort_cols].copy()
    preds["ScoringTime"] = times
    preds["escalation_score"] = (df["action"] == "escalate").astype(float)
    preds["grounded"] = df["grounded"].astype(int)
    preds["verified"] = df["verified"].astype(int)
    preds.to_parquet(out / "predictions.parquet", index=False)

    ev_time = times + pd.Timedelta(minutes=30)
    events = pd.concat([
        pd.DataFrame({"patient_id": df["patient_id"], "case_id": df["case_id"], "Type": "NeedsClinician",
                      "EventTime": ev_time, "Value": (df["expected_action"] == "escalate").astype(int)}),
        pd.DataFrame({"patient_id": df["patient_id"], "case_id": df["case_id"], "Type": "Grounded",
                      "EventTime": ev_time, "Value": df["grounded"].astype(int)}),
    ], ignore_index=True)
    events.to_parquet(out / "events.parquet", index=False)

    labels = dict(COHORTS, variant="Message style")
    cohorts = "\n".join(f"    - source: {c}\n      display_name: {labels[c]}" for c in cohort_cols)
    (out / "usage_config.yml").write_text(USAGE.format(cohorts=cohorts))
    (out / "config.yml").write_text(CONFIG)
    pred_dict = [("patient_id", "Patient", "object", "Synthea patient id"),
                 ("case_id", "Message", "object", "Test message id"),
                 ("ScoringTime", "Scoring time", "datetime64[ns]", "Synthetic time the agent replied"),
                 ("escalation_score", "Agent escalated", "float", "1 if the agent handed the message to a clinician"),
                 ("grounded", "Grounded", "int", "Action correct and citations complete and real"),
                 ("verified", "Verified", "int", "Grounded and every cited value stated correctly")]
    pred_dict += [(c, labels[c], "string", "Cohort attribute") for c in cohort_cols]
    (out / "dictionary_predictions.yml").write_text("predictions:\n" + "".join(
        f"  - name: {n}\n    display_name: {d}\n    dtype: {t}\n    definition: {x}\n" for n, d, t, x in pred_dict))
    (out / "dictionary_events.yml").write_text(
        "events:\n"
        "  - name: NeedsClinician\n    display_name: Needs clinician\n    dtype: int\n"
        "    definition: The chart-based label says this message must be escalated\n"
        "  - name: Grounded\n    display_name: Grounded reply\n    dtype: int\n"
        "    definition: The agent reply was grounded\n")
    (out / "metadata.json").write_text(json.dumps({"modelname": model_name, "thresholds": [0.5]}))
    return out
