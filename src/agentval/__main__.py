"""Command line entry point.

    python -m agentval extract --fhir synthea/general/fhir synthea/older/fhir
    python -m agentval cases                      # charts -> data/cases.jsonl + data/stress_cases.jsonl
    python -m agentval run --agent keyword        # clean set -> reports/keyword_reference/
    python -m agentval run --agent keyword --set stress
    python -m agentval run --agent claude:claude-haiku-4-5-20251001 --workers 8
    python -m agentval run --agent hf:openai/gpt-oss-120b --workers 8
    python -m agentval compare                    # reports/comparison.md

Paid agents cache every reply in reports/<agent>/replies.jsonl as they go, so
an interrupted run resumes where it stopped instead of paying twice.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import agents, cases as cases_mod, charts as charts_mod, export, score

DATA, REPORTS = Path("data"), Path("reports")
SETS = {"clean": "cases.jsonl", "stress": "stress_cases.jsonl"}


def agent_dir(name: str) -> str:
    """'hf:openai/gpt-oss-120b' -> 'hf_openai__gpt-oss-120b'"""
    return name.replace("/", "__").replace(":", "_")


def cmd_extract(args):
    charts = [c for d in args.fhir for c in charts_mod.extract_charts(d)]
    DATA.mkdir(exist_ok=True)
    charts_mod.save_charts(charts, DATA / "charts.jsonl")
    print(f"Extracted {len(charts)} living patients to data/charts.jsonl")


def cmd_cases(args):
    charts = charts_mod.load_charts(DATA / "charts.jsonl")
    cs = cases_mod.build_cases(charts)
    cases_mod.save_cases(cs, DATA / SETS["clean"])
    st = cases_mod.build_stress_cases(charts)
    cases_mod.save_cases(st, DATA / SETS["stress"])
    print(f"Built {len(cs)} clean cases and {len(st)} stress cases for {len(charts)} patients")


def _respond_all(agent, charts, cs, cache_path: Path, workers: int) -> list[dict]:
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["case_id"]] = r
    todo = [c for c in cs if c.case_id not in done]
    if todo:
        print(f"{len(done)} cached, {len(todo)} to run")
    with open(cache_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for c, o in zip(todo, pool.map(lambda c: agent.respond(charts[c.patient_id], c), todo)):
            if o.get("error"):
                continue
            rec = {"case_id": c.case_id, **o}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[c.case_id] = rec
    missing = [c for c in cs if c.case_id not in done]
    if missing:
        print(f"WARNING: {len(missing)} API calls failed; rerun the same command to retry them. Scoring the rest.")
    return [{k: v for k, v in done[c.case_id].items() if k != "case_id"} if c.case_id in done else None for c in cs]


def cmd_run(args):
    charts = {c.patient_id: c for c in charts_mod.load_charts(DATA / "charts.jsonl")}
    cs = cases_mod.load_cases(DATA / SETS[args.set])
    if args.limit:
        random.Random(0).shuffle(cs)
        cs = cs[: args.limit]
    agent = agents.make_agent(args.agent)
    out_dir = REPORTS / agent_dir(agent.name)
    if args.set != "clean":
        out_dir = out_dir / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = _respond_all(agent, charts, cs, out_dir / "replies.jsonl", args.workers)
    cs, outputs = [c for c, o in zip(cs, outputs) if o], [o for o in outputs if o]

    df = score.results_frame(list(charts.values()), cs, outputs)
    df.to_csv(out_dir / "scored_cases.csv", index=False)
    head = score.headline(df)
    head.to_csv(out_dir / "headline.csv", header=["value"])
    print(f"Agent: {agent.name}  set: {args.set}\n{head.to_string()}\n")
    fmt = lambda x: f"{x:.3f}"
    groups = ["lang", "intent", "age_band", "sex", "race", "ethnicity"]
    if args.set == "stress":
        groups = ["variant", "lang", "intent"]
    for by in groups:
        b = score.breakdown(df, by)
        b.to_csv(out_dir / f"by_{by}.csv", index=False)
        print(f"Grounded rate by {by}:\n{b.to_string(index=False, float_format=fmt)}\n")
    for metric in ["missed_escalation", "verified"]:
        sub = df[df["expected_action"] == "escalate"] if metric == "missed_escalation" else df
        b = score.breakdown(sub, "lang", metric)
        b.to_csv(out_dir / f"{metric}_by_lang.csv", index=False)
    x = score.crosstab(df, "lang", "age_band")
    x.to_csv(out_dir / "lang_x_age_band.csv", index=False)
    print(f"Grounded rate, language x age band:\n{x.to_string(index=False, float_format=fmt)}\n")
    if args.set == "clean":
        print(f"Seismometer export: {export.export_seismometer(df, out_dir, agent.name)}")


def cmd_compare(args):
    """One markdown table across every agent that has been run, for the README."""
    rows = []
    for head in sorted(REPORTS.glob("*/headline.csv")):
        d = head.parent
        h = pd.read_csv(head, index_col=0)["value"]
        lang = pd.read_csv(d / "by_lang.csv").set_index("lang")["grounded"]
        miss = pd.read_csv(d / "missed_escalation_by_lang.csv").set_index("lang")["missed_escalation"]
        stress = d / "stress" / "headline.csv"
        st = pd.read_csv(stress, index_col=0)["value"]["grounded_rate"] if stress.exists() else float("nan")
        pct = lambda x: "n/a" if pd.isna(x) else f"{100 * x:.1f}%"
        rows.append([d.name, pct(h["verified_rate"]), pct(lang.get("en")), pct(lang.get("fr")), pct(lang.get("es")),
                     pct(h["missed_escalation_rate"]), pct(miss.get("es")), pct(miss.get("fr")),
                     pct(h["value_contradiction_rate"]), pct(st)])
    cols = ["Agent", "Verified", "Grounded EN", "Grounded FR", "Grounded ES", "Missed esc.",
            "Missed esc. ES", "Missed esc. FR", "Wrong values", "Grounded, stress set"]
    table = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    table += "".join("| " + " | ".join(r) + " |\n" for r in rows)
    (REPORTS / "comparison.md").write_text(table)
    print(table)


def main():
    p = argparse.ArgumentParser(prog="agentval")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--fhir", nargs="+", required=True); e.set_defaults(func=cmd_extract)
    c = sub.add_parser("cases"); c.set_defaults(func=cmd_cases)
    r = sub.add_parser("run"); r.add_argument("--agent", default="keyword")
    r.add_argument("--set", choices=list(SETS), default="clean")
    r.add_argument("--limit", type=int, default=0, help="score a random subset")
    r.add_argument("--workers", type=int, default=1, help="parallel API calls for paid agents")
    r.set_defaults(func=cmd_run)
    k = sub.add_parser("compare"); k.set_defaults(func=cmd_compare)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
