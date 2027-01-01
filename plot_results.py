"""Draw the figures of a finished run and print its results.

Usage, in the simulator folder with the virtual environment active:

    python plot_results.py                       # the newest folder in runs/
    python plot_results.py runs/<run folder>     # a given run folder

Figures (PNG and PDF) go to <run folder>/figures. A results table is printed
and also saved as <run folder>/results_table.csv.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from agentic_wifi_sim.figures import INTENT_NAMES, LABELS, make_figures


def newest_run(base: Path) -> Path:
    runs = [p for p in base.iterdir() if (p / "summary.csv").exists()] if base.exists() else []
    if not runs:
        sys.exit(f"No finished run found in {base}. Give the run folder, e.g. python plot_results.py runs/<folder>")
    return max(runs, key=lambda p: p.stat().st_mtime)


def per_realization(run: Path, label: str, n: int, col: str) -> np.ndarray:
    f = run / label / f"summary_APs{n}.csv"
    if not f.exists():
        return np.array([])
    with open(f, newline="") as fh:
        return np.array([float(r[col]) for r in csv.DictReader(fh) if r.get(col) not in (None, "")])


def fmt(v: np.ndarray) -> str:
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{v.mean():.3f} ± {1.96 * v.std(ddof=1) / np.sqrt(len(v)):.3f}"


def main() -> None:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_run(Path("runs"))
    if not (run / "summary.csv").exists():
        sys.exit(f"{run} has no summary.csv: is it a finished run folder?")
    with open(run / "summary.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))

    files = make_figures(run)
    print(f"Run: {run}")
    print(f"Figures written to {run / 'figures'}:")
    for f in files:
        if f.suffix == ".png":
            print(f"  {f.name}")

    intent_run = any("." in r["scheme"] for r in rows)
    table = []
    if intent_run:
        col, title = "worst_intent_qoe", "Worst-user intent QoE"
    else:
        col, title = "worst_qoe", "Worst-user QoE"
    print(f"\n{title} (mean ± 95% interval over realizations)\n")
    for r in rows:
        lab, n = r["scheme"], int(r["num_aps"])
        v = per_realization(run, lab, n, col)
        if intent_run:
            intent, policy = lab.split(".", 1)
            entry = {"intent": INTENT_NAMES.get(intent, intent).replace("\n", " "),
                     "policy": LABELS.get(policy, policy), "APs": n, "runs": len(v), title: fmt(v)}
            if intent == "bg_sla":
                entry["APs below SLA"] = fmt(per_realization(run, lab, n, "bg_sla_violation"))
        else:
            entry = {"variant": LABELS.get(lab, lab), "APs": n, "runs": len(v), title: fmt(v)}
            entry["outage"] = f"{float(r['qoe_outage_prob']):.3f}"
        if r.get("mean_llm_calls"):
            entry["LLM calls/run"] = f"{float(r['mean_llm_calls']):.1f}"
            entry["rejected"] = f"{float(r.get('mean_directives_rejected') or 0):.1f}"
        table.append(entry)

    keys = list(dict.fromkeys(k for e in table for k in e))
    widths = {k: max(len(k), *(len(str(e.get(k, ""))) for e in table)) for k in keys}
    print("  ".join(k.ljust(widths[k]) for k in keys))
    for e in table:
        print("  ".join(str(e.get(k, "")).ljust(widths[k]) for k in keys))
    with open(run / "results_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    print(f"\nTable saved as {run / 'results_table.csv'}")


if __name__ == "__main__":
    main()
