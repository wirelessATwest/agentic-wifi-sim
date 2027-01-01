"""Paper figures from a sweep directory.

Reads ``summary.csv`` (one row per variant and network size) and the
per-realization ``<label>/summary_APs{N}.csv`` files written by
:func:`agentic_wifi_sim.sweep.run_experiment`, and writes PNG and PDF figures
into ``<run_dir>/figures``. Needs matplotlib (``pip install -e ".[plot]"``).

Example: ``python -m agentic_wifi_sim figures runs/paper_v1_<timestamp>``
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

# Categorical palette, assigned in this fixed order (never cycled). Validated
# for colour-vision deficiency; markers give a second, colour-free encoding.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">"]
# beyond eight variants a colour repeats, so lines also differ by dash and marker
DASHES = ["-", "-", "-", "-", "-", "-", "-", "-", "--", "--", "--"]
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"

LABELS = {
    "fixed": "Fixed",
    "random": "Random",
    "rl": "RL",
    "frl": "FRL (FeMLA)",
    "crl": "CRL (local reward)",
    "crl_nmin": "CRL",
    "cfl_nmin": "CFL",
    "cfl_orch_nmin": "CFL + rule-based L3",
    "cfl": "CFL (local reward)",
    "cfl_orch": "CFL + rule-based L3 (local reward)",
    "cfl_llm": "CFL + LLM L3",
    "frl_t90": "FRL, wider graph",
    "crl_nmin_t90": "CRL, wider graph",
    "ccrl": "CCRL (L1 + L2 coordination)",
    "ccrl_bgfix": "CCRL + fixed QoS policy",
    "ccrl_orch": "CCRL + QoS orchestrator (L3)",
    "ccrl_llm": "CCRL + LLM orchestrator (L3)",
    # intent experiments (label "<intent>.<policy>", or the policy alone)
    "none": "No L3",
    "fixed_bg0": "Fixed: best effort throttled",
    "fixed_xr": "Fixed: XR policy",
    "fixed_dt": "Fixed: DT policy",
    "fixed_ai": "Fixed: AI policy",
    "fixed_sla": "Fixed: background-SLA policy",
    "orch": "QoS orchestrator (intent-blind)",
    "intent_rules": "Intent rules (L3)",
    "llm": "LLM orchestrator (L3)",
    "qwen": "Local Qwen orchestrator (L3)",
}
INTENT_NAMES = {"balanced": "Balanced", "xr": "Protect XR", "dt": "Fresh DT", "ai": "AI deadlines",
                "bg_sla": "Background SLA\n(no rule)"}

# (summary column, y-axis label, file name, y-limits or None)
VS_APS = [
    ("mean_qoe", "Mean QoE", "mean_qoe_vs_aps", (0, 1.02)),
    ("mean_worst_qoe", "Worst-user QoE", "worst_qoe_vs_aps", (0, 1.02)),
    ("qoe_outage_prob", "QoE outage probability (QoE < 0.5)", "outage_vs_aps", None),
    ("mean_jain_qoe", "Jain's fairness index of QoE", "jain_qoe_vs_aps", None),
    ("mean_xr_delay_ms", "Mean XR delay (ms)", "xr_delay_vs_aps", None),
    ("mean_worst_dt_aoi_ms", "Worst-user digital-twin AoI (ms)", "dt_aoi_vs_aps", None),
    ("mean_dt_deadline_miss_ratio", "Digital-twin deadline miss ratio", "dt_deadline_miss_vs_aps", None),
    ("mean_ai_deadline_miss_ratio", "AI-service deadline miss ratio", "ai_deadline_miss_vs_aps", None),
    ("mean_worst_post_event_qoe", "Worst-user QoE after the first change", "post_event_worst_qoe_vs_aps", (0, 1.02)),
    ("mean_worst_post_event_intent_qoe", "Worst-user intent QoE after the first change",
     "post_event_worst_intent_qoe_vs_aps", (0, 1.02)),
    ("mean_bytes_delivered", "Coordination traffic per realization (bytes)", "coordination_bytes_vs_aps", None),
]


def _num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _variant_order(run_dir: Path, rows: list[dict[str, str]]) -> list[str]:
    exp = run_dir / "experiment.json"
    if exp.exists():
        return [v["label"] for v in json.loads(exp.read_text())["variants"]]
    return list(dict.fromkeys(r["scheme"] for r in rows))


def _style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def _save(fig, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    return paths


def make_figures(run_dir: str | Path, out: str | Path | None = None) -> list[Path]:
    """Draw every figure the sweep's data supports; returns the files written."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(run_dir / "summary.csv")
    order = _variant_order(run_dir, rows)
    style = {lab: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]) for i, lab in enumerate(order)}
    dash = {lab: DASHES[i % len(DASHES)] for i, lab in enumerate(order)}
    plt.rcParams.update({"font.size": 10, "legend.frameon": False, "axes.titlesize": 10})

    written: list[Path] = []
    aps = sorted({int(r["num_aps"]) for r in rows})
    if any("." in lab for lab in order):
        return _intent_figures(run_dir, rows, order, out, plt)

    for col, ylabel, name, ylim in VS_APS:
        series = {}
        for lab in order:
            pts = {int(r["num_aps"]): _num(r.get(col)) for r in rows if r["scheme"] == lab}
            y = np.array([pts.get(n, np.nan) for n in aps])
            if np.isfinite(y).any() and not (col.startswith("mean_bytes") and np.nanmax(y) == 0):
                series[lab] = y
        if not series:
            continue
        if len(aps) == 1:  # one network size: bars, one per variant
            fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(series) + 1.2))
            labs = list(series)
            ax.barh(range(len(labs)), [series[lab][0] for lab in labs], color=[style[lab][0] for lab in labs],
                    height=0.7, edgecolor="white", linewidth=2)
            ax.set_yticks(range(len(labs)))
            ax.set_yticklabels([LABELS.get(lab, lab) for lab in labs], fontsize=9)
            ax.invert_yaxis()
            if ylim:
                ax.set_xlim(*ylim)
            _style(ax, f"{ylabel} ({aps[0]} APs)", "")
            ax.grid(False, axis="y")
            written += _save(fig, out, name)
            plt.close(fig)
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for lab, y in series.items():
            c, m = style[lab]
            ax.plot(aps, y, color=c, marker=m, markersize=7, linewidth=2, linestyle=dash[lab], label=LABELS.get(lab, lab))
        ax.set_xticks(aps)
        if ylim:
            ax.set_ylim(*ylim)
        _style(ax, "Number of APs", ylabel)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, labelcolor=INK)
        written += _save(fig, out, name)
        plt.close(fig)

    # CDF of the per-realization worst-user QoE at the largest network size
    n = aps[-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    drawn = False
    for lab in order:
        f = run_dir / lab / f"summary_APs{n}.csv"
        if not f.exists():
            continue
        v = np.sort([_num(r["worst_qoe"]) for r in _read_csv(f)])
        c, m = style[lab]
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, linewidth=2, linestyle=dash[lab],
                label=LABELS.get(lab, lab))
        drawn = True
    if drawn:
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.0)
        _style(ax, f"Worst-user QoE per realization ({n} APs)", "CDF")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, labelcolor=INK)
        written += _save(fig, out, f"worst_qoe_cdf_aps{n}")
    plt.close(fig)

    # per-class mean QoE at the largest network size (one panel per class: no shared colour scale)
    classes = [c for c in ("xr", "dt", "ai", "bg", "fl") if f"mean_worst_{c}_qoe" in rows[0]]
    big = {r["scheme"]: r for r in rows if int(r["num_aps"]) == n}
    if classes and big:
        labs = [lab for lab in order if lab in big]
        fig, axes = plt.subplots(1, len(classes), figsize=(2.4 * len(classes) + 1, 3.4), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, cls in zip(axes, classes):
            vals = [_num(big[lab].get(f"mean_worst_{cls}_qoe")) for lab in labs]
            ax.bar(range(len(labs)), vals, color=[style[lab][0] for lab in labs], width=0.8,
                   edgecolor="white", linewidth=1)
            ax.set_title(cls.upper(), color=INK)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels([LABELS.get(lab, lab) for lab in labs], rotation=60, ha="right", fontsize=8)
            ax.set_ylim(0, 1.02)
            _style(ax, "", "Worst-user class QoE" if ax is axes[0] else "")
            ax.grid(False, axis="x")
        fig.tight_layout()
        written += _save(fig, out, f"class_worst_qoe_aps{n}")
        plt.close(fig)

    return written


def _ci95(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def _intent_figures(run_dir: Path, rows, order: list[str], out: Path, plt) -> list[Path]:
    """Intent experiments (labels "<intent>.<policy>"): worst-user intent QoE per
    intent and policy, and the background-SLA violations under the bg_sla intent."""
    n = max(int(r["num_aps"]) for r in rows)
    intents = list(dict.fromkeys(lab.split(".", 1)[0] for lab in order))
    policies = [p for p in dict.fromkeys(lab.split(".", 1)[1] for lab in order) if p != "none"]
    colour = {p: PALETTE[i % len(PALETTE)] for i, p in enumerate(policies)}

    def per_real(lab: str, col: str) -> np.ndarray:
        f = run_dir / lab / f"summary_APs{n}.csv"
        return np.array([_num(r.get(col)) for r in _read_csv(f)]) if f.exists() else np.array([])

    written: list[Path] = []
    fig, ax = plt.subplots(figsize=(1.6 * len(intents) + 2.5, 3.8))
    width = 0.8 / len(policies)
    for k, p in enumerate(policies):
        xs, ys, es = [], [], []
        for i, it in enumerate(intents):
            v = per_real(f"{it}.{p}", "worst_intent_qoe")
            if len(v):
                xs.append(i - 0.4 + (k + 0.5) * width)
                ys.append(float(np.nanmean(v)))
                es.append(_ci95(v))
        if xs:  # dots with 95% intervals: the axis does not start at 0, so no bars
            ax.errorbar(xs, ys, yerr=es, fmt=MARKERS[k % len(MARKERS)], color=colour[p], markersize=7,
                        markeredgecolor="white", ecolor=colour[p], elinewidth=1.5, capsize=0, label=LABELS.get(p, p))
    ax.set_xticks(range(len(intents)))
    ax.set_xticklabels([INTENT_NAMES.get(it, it) for it in intents])
    lo = min(_num(r.get("mean_worst_intent_qoe")) for r in rows)
    ax.set_ylim(max(0.0, np.floor(lo * 10) / 10 - 0.1), 1.0)
    _style(ax, "Operator intent", f"Worst-user intent QoE ({n} APs)")
    ax.grid(False, axis="x")
    for i in range(1, len(intents)):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.8)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, labelcolor=INK)
    written += _save(fig, out, f"intent_worst_qoe_aps{n}")
    plt.close(fig)

    if "bg_sla" in intents:
        labs = [p for p in policies if (run_dir / f"bg_sla.{p}").exists()]
        vals = [float(np.nanmean(per_real(f"bg_sla.{p}", "bg_sla_violation"))) for p in labs]
        errs = [_ci95(per_real(f"bg_sla.{p}", "bg_sla_violation")) for p in labs]
        fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(labs) + 1.2))
        ax.barh(range(len(labs)), vals, xerr=errs, color=[colour[p] for p in labs], height=0.7, edgecolor="white", linewidth=2, error_kw={"ecolor": MUTED, "elinewidth": 1})
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels([LABELS.get(p, p) for p in labs], fontsize=9)
        ax.invert_yaxis()
        _style(ax, f"Share of APs below 90% background delivery ({n} APs)", "")
        ax.grid(False, axis="y")
        written += _save(fig, out, f"intent_bg_sla_violation_aps{n}")
        plt.close(fig)
    return written
