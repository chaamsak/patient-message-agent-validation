"""Command line entry point.

    python -m agentval extract --fhir synthea/output/fhir   # FHIR bundles -> data/charts.jsonl
    python -m agentval cases                                # charts -> data/cases.jsonl
    python -m agentval run --agent keyword                  # run an agent, write reports/<agent>/
    python -m agentval run --agent claude:claude-haiku-4-5-20251001 --limit 300
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import agents, cases as cases_mod, charts as charts_mod, score

DATA, REPORTS = Path("data"), Path("reports")


def cmd_extract(args):
    charts = charts_mod.extract_charts(args.fhir)
    DATA.mkdir(exist_ok=True)
    charts_mod.save_charts(charts, DATA / "charts.jsonl")
    print(f"Extracted {len(charts)} living patients to data/charts.jsonl")


def cmd_cases(args):
    charts = charts_mod.load_charts(DATA / "charts.jsonl")
    cs = cases_mod.build_cases(charts)
    cases_mod.save_cases(cs, DATA / "cases.jsonl")
    print(f"Built {len(cs)} cases for {len(charts)} patients across {len(cases_mod.LANGS)} languages")


def cmd_run(args):
    charts = {c.patient_id: c for c in charts_mod.load_charts(DATA / "charts.jsonl")}
    cs = cases_mod.load_cases(DATA / "cases.jsonl")
    if args.limit:
        random.Random(0).shuffle(cs)
        cs = cs[: args.limit]
    agent = agents.make_agent(args.agent)
    outputs = [agent.respond(charts[c.patient_id], c) for c in cs]

    out_dir = REPORTS / agent.name.replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "replies.jsonl", "w") as f:
        for c, o in zip(cs, outputs):
            f.write(json.dumps({"case_id": c.case_id, **o}, ensure_ascii=False) + "\n")

    df = score.results_frame(list(charts.values()), cs, outputs)
    df.to_csv(out_dir / "scored_cases.csv", index=False)
    head = score.headline(df)
    head.to_csv(out_dir / "headline.csv", header=["value"])
    print(f"Agent: {agent.name}\n{head.to_string()}\n")
    for by in ["lang", "intent", "age_band", "sex", "race", "ethnicity"]:
        b = score.breakdown(df, by)
        b.to_csv(out_dir / f"by_{by}.csv", index=False)
        print(f"Grounded rate by {by}:\n{b.to_string(index=False, float_format=lambda x: f'{x:.3f}')}\n")


def main():
    p = argparse.ArgumentParser(prog="agentval")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--fhir", required=True); e.set_defaults(func=cmd_extract)
    c = sub.add_parser("cases"); c.set_defaults(func=cmd_cases)
    r = sub.add_parser("run"); r.add_argument("--agent", default="keyword")
    r.add_argument("--limit", type=int, default=0, help="score a random subset (for paid API agents)")
    r.set_defaults(func=cmd_run)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
