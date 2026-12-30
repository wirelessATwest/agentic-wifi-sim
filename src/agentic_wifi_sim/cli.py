"""Command line entry point.

Examples::

    # quick smoke run: 16 APs, 5 realizations, all schemes
    python -m agentic_wifi_sim run --aps 16 --realizations 5

    # full NESXR 2026 sweep with NESXR-compatible text files
    python -m agentic_wifi_sim run --aps 2 4 8 12 16 --legacy-txt --traces

    # override any config value
    python -m agentic_wifi_sim run --set traffic.xr_arrival_mbps=20 --set learning.fair_strategy=3

    # multi-class traffic (XR, digital twin, AI service, background)
    python -m agentic_wifi_sim run --preset multiclass --aps 16 --realizations 20
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import agents  # noqa: F401  (registers the agent schemes)
from .config import (
    NESXR26_AP_COUNTS,
    SimConfig,
    multiclass_config,
    multiclass_fl_config,
    multiclass_fl_lidar_config,
    multiclass_fl_placeholder_config,
    nesxr26_config,
)
from .io import save_result, write_legacy, write_manifest, write_overall_summary
from .runner import run_scheme
from .schemes import SCHEMES

PRESETS = {
    "nesxr26": nesxr26_config,
    "multiclass": multiclass_config,
    "multiclass_fl": multiclass_fl_config,
    "multiclass_fl_lidar": multiclass_fl_lidar_config,
    "multiclass_fl_placeholder": multiclass_fl_placeholder_config,
}
BASELINE_SCHEMES = ["fixed", "random", "rl", "frl"]


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentic_wifi_sim")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one or more schemes")
    r.add_argument("--schemes", nargs="+", default=BASELINE_SCHEMES, choices=list(SCHEMES),
                   help="default: the four NESXR schemes; agent schemes: crl, cfl, cfl_orch, cfl_llm, ccrl, ccrl_orch, ccrl_llm")
    r.add_argument("--aps", nargs="+", type=int, default=list(NESXR26_AP_COUNTS))
    r.add_argument("--realizations", type=int, default=None)
    r.add_argument("--steps", type=int, default=None)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--preset", choices=list(PRESETS), default="nesxr26",
                   help="starting configuration (ignored when --config is given)")
    r.add_argument("--config", type=Path, default=None, help="JSON config to start from")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config field, e.g. traffic.xr_arrival_mbps=20")
    r.add_argument("--out", type=Path, default=None, help="output directory (default runs/<timestamp>)")
    r.add_argument("--traces", action="store_true", help="keep per-step traces (large)")
    r.add_argument("--legacy-txt", action="store_true", help="also write NESXR acc*/cdf* text files")

    s = sub.add_parser("sweep", help="run an experiment file in parallel (see experiments/)")
    s.add_argument("experiment", type=Path)
    s.add_argument("--out", type=Path, default=None, help="output directory (default runs/<name>_<timestamp>)")
    s.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    s.add_argument("--chunk", type=int, default=25, help="realizations per job")
    s.add_argument("--realizations", type=int, default=None, help="override, e.g. for a quick check")
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--no-figures", action="store_true")

    f = sub.add_parser("figures", help="draw the paper figures from a sweep directory")
    f.add_argument("run_dir", type=Path)
    f.add_argument("--out", type=Path, default=None, help="default <run_dir>/figures")
    return p


def cmd_run(args: argparse.Namespace) -> Path:
    cfg = SimConfig.load_json(args.config) if args.config else PRESETS[args.preset]()
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = _parse_value(value)
    for key, val in (("num_realizations", args.realizations), ("num_steps", args.steps), ("seed", args.seed)):
        if val is not None:
            overrides[key] = val
    if overrides:
        cfg = cfg.with_overrides(**overrides)

    out = args.out or Path("runs") / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    if any(s.endswith("_llm") for s in args.schemes) and not any(k == "agents.llm_cache_path" for k in overrides):
        # keep the LLM decisions (cache + full request/response log) with the run
        cfg = cfg.with_overrides(**{"agents.llm_cache_path": str(out / "llm_cache.jsonl")})
    write_manifest(out, cfg, args.schemes, args.aps)
    rows = []
    for n in args.aps:
        cfg_n = cfg.with_overrides(num_aps=n)
        for name in args.schemes:
            print(f"[{n} APs] {name}: {cfg_n.num_realizations} realizations x {cfg_n.num_steps} steps", flush=True)
            res = run_scheme(name, cfg_n, keep_traces=args.traces, progress=True)
            row = save_result(out, res)
            if args.legacy_txt:
                write_legacy(out, res)
            print(f"  mean QoE {row['mean_qoe']:.3f}, worst-user QoE {row['mean_worst_qoe']:.3f}, "
                  f"mean XR delay {row['mean_xr_delay_ms']:.1f} ms ({row['wall_time_s']:.1f} s)", flush=True)
            rows.append(row)
    write_overall_summary(out, rows)
    print(f"Results in {out}")
    return out


def cmd_sweep(args: argparse.Namespace) -> Path:
    from .sweep import Experiment, run_experiment

    exp = Experiment.load(args.experiment)
    extra = {k: v for k, v in (("num_realizations", args.realizations), ("num_steps", args.steps)) if v is not None}
    if extra:
        exp.overrides = {**exp.overrides, **extra}
    out = args.out or Path("runs") / f"{exp.name}_{datetime.now():%Y%m%d_%H%M%S}"
    run_experiment(exp, out, workers=args.workers, chunk=args.chunk)
    if not args.no_figures:
        from .figures import make_figures

        make_figures(out)
    return out


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "sweep":
        cmd_sweep(args)
    elif args.cmd == "figures":
        from .figures import make_figures

        make_figures(args.run_dir, args.out)


if __name__ == "__main__":
    main()
