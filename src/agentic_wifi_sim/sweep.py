"""Parallel experiment sweeps.

An experiment is a list of *variants* (a label, a scheme and config overrides)
run over several network sizes. Every variant uses the same layouts, traffic
traces and seeds, so the results are directly comparable. Work is split
into chunks of realizations and run on all CPU cores. The results are
identical to a serial run, because every realization is seeded on its own.

Example: ``python -m agentic_wifi_sim sweep experiments/paper_v1.json``
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    SimConfig,
    multiclass_config,
    multiclass_fl_config,
    multiclass_fl_lidar_config,
    multiclass_fl_placeholder_config,
    nesxr26_config,
)
from .io import save_result, write_manifest, write_overall_summary
from .runner import RunResult, run_scheme

PRESETS = {
    "nesxr26": nesxr26_config,
    "multiclass": multiclass_config,
    "multiclass_fl": multiclass_fl_config,
    "multiclass_fl_lidar": multiclass_fl_lidar_config,
    "multiclass_fl_placeholder": multiclass_fl_placeholder_config,
}


@dataclass(frozen=True)
class Variant:
    label: str  # name in outputs, e.g. "cfl_nmin"
    scheme: str  # registered scheme, e.g. "cfl"
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class Experiment:
    name: str
    preset: str
    ap_counts: list[int]
    variants: list[Variant]
    overrides: dict[str, Any] = field(default_factory=dict)  # applied to every variant

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Experiment":
        d = json.loads(Path(path).read_text())
        return cls(
            name=d["name"],
            preset=d.get("preset", "nesxr26"),
            ap_counts=list(d["ap_counts"]),
            variants=[Variant(v["label"], v["scheme"], dict(v.get("overrides", {}))) for v in d["variants"]],
            overrides=dict(d.get("overrides", {})),
        )

    def config(self, variant: Variant, num_aps: int) -> SimConfig:
        cfg = PRESETS[self.preset]()
        if self.overrides:
            cfg = cfg.with_overrides(**self.overrides)
        if variant.overrides:
            cfg = cfg.with_overrides(**variant.overrides)
        return cfg.with_overrides(num_aps=num_aps)


def _run_chunk(scheme: str, cfg_dict: dict[str, Any], realizations: list[int]) -> RunResult:
    from . import agents  # noqa: F401  (register agent schemes in worker processes)

    return run_scheme(scheme, SimConfig.from_dict(cfg_dict), realizations=realizations)


def merge_results(label: str, cfg: SimConfig, parts: list[RunResult]) -> RunResult:
    parts = sorted(parts, key=lambda p: p.realizations[0])
    keys = parts[0].per_ap_mean.keys()
    audit_keys = parts[0].audit.keys()
    return RunResult(
        scheme=label,
        config=cfg,
        per_ap_mean={k: np.concatenate([p.per_ap_mean[k] for p in parts]) for k in keys},
        traces=None,
        max_conservation_error_bits=max(p.max_conservation_error_bits for p in parts),
        wall_time_s=sum(p.wall_time_s for p in parts),
        realizations=[r for p in parts for r in p.realizations],
        audit={k: [v for p in parts for v in p.audit[k]] for k in audit_keys},
    )


def run_experiment(exp: Experiment, out_dir: Path, workers: int | None = None, chunk: int = 25) -> list[dict]:
    workers = workers or os.cpu_count() or 1
    out_dir.mkdir(parents=True, exist_ok=True)
    base = exp.config(exp.variants[0], exp.ap_counts[0])
    write_manifest(out_dir, base, [v.label for v in exp.variants], exp.ap_counts)
    (out_dir / "experiment.json").write_text(json.dumps({
        "name": exp.name, "preset": exp.preset, "ap_counts": exp.ap_counts, "overrides": exp.overrides,
        "variants": [{"label": v.label, "scheme": v.scheme, "overrides": v.overrides} for v in exp.variants],
    }, indent=2) + "\n")

    jobs = []  # (variant, n, cfg)
    for n in exp.ap_counts:
        for v in exp.variants:
            jobs.append((v, n, exp.config(v, n)))

    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for v, n, cfg in jobs:
            reals = list(range(cfg.num_realizations))
            for i in range(0, len(reals), chunk):
                c = cfg
                if v.scheme.endswith("_llm") and "agents.llm_cache_path" not in {**exp.overrides, **v.overrides}:
                    # one LLM cache (decision log) per chunk, kept with the run; a replay
                    # (agents.llm_mode=replay) reads it back with the same --chunk
                    c = cfg.with_overrides(**{"agents.llm_cache_path": str(
                        out_dir / "llm_cache" / f"{v.label}_APs{n}_r{reals[i]}.jsonl")})
                f = pool.submit(_run_chunk, v.scheme, c.to_dict(), reals[i:i + chunk])
                futures[f] = (v.label, n)
        parts: dict[tuple[str, int], list[RunResult]] = {}
        done = 0
        for f in as_completed(futures):
            parts.setdefault(futures[f], []).append(f.result())
            done += 1
            if done % max(1, len(futures) // 20) == 0:
                print(f"  {done}/{len(futures)} chunks ({time.perf_counter() - t0:.0f} s)", flush=True)
    for v, n, cfg in jobs:
        res = merge_results(v.label, cfg, parts[(v.label, n)])
        row = save_result(out_dir, res)
        cfg.save_json(out_dir / v.label / f"config_APs{n}.json")
        rows.append(row)
    write_overall_summary(out_dir, rows)
    print(f"Experiment {exp.name}: {len(jobs)} runs in {time.perf_counter() - t0:.0f} s -> {out_dir}")
    return rows
