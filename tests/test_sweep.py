import json

import numpy as np
import pytest

from agentic_wifi_sim import agents  # noqa: F401
from agentic_wifi_sim.cli import main
from agentic_wifi_sim.runner import run_scheme
from agentic_wifi_sim.sweep import Experiment, Variant, run_experiment


def _exp(**kw):
    return Experiment(
        name="t", preset="multiclass_fl", ap_counts=[4, 8],
        variants=[Variant("rl", "rl"), Variant("cfl_nmin", "cfl", {"agents.reward": "neighbour_min"})],
        overrides={"num_realizations": 5, "num_steps": 60, **kw},
    )


def test_chunked_parallel_sweep_matches_serial_run(tmp_path):
    exp = _exp()
    rows = run_experiment(exp, tmp_path, workers=2, chunk=2)
    assert len(rows) == 4
    cfg = exp.config(exp.variants[1], 8)
    assert cfg.agents.reward == "neighbour_min" and cfg.num_aps == 8
    serial = run_scheme("cfl", cfg)
    saved = np.load(tmp_path / "cfl_nmin" / "results_APs8.npz")
    np.testing.assert_array_equal(saved["realizations"], np.arange(5))
    for m in ("qoe", "xr_delay_ms", "rate_mbps"):
        np.testing.assert_array_equal(saved[f"mean_{m}"], serial.per_ap_mean[m])
    row = next(r for r in rows if r["scheme"] == "cfl_nmin" and r["num_aps"] == 8)
    assert row["mean_fed_rounds"] == pytest.approx(np.mean(serial.audit["fed_rounds"]))
    assert (tmp_path / "cfl_nmin" / "config_APs8.json").exists()
    assert json.loads((tmp_path / "experiment.json").read_text())["variants"][1]["label"] == "cfl_nmin"


def test_experiment_load_and_cli_sweep_with_figures(tmp_path):
    pytest.importorskip("matplotlib")
    f = tmp_path / "exp.json"
    f.write_text(json.dumps({
        "name": "tiny", "preset": "multiclass_fl", "ap_counts": [2, 4],
        "variants": [{"label": "fixed", "scheme": "fixed"},
                     {"label": "crl_nmin", "scheme": "crl", "overrides": {"agents.reward": "neighbour_min"}}],
    }))
    exp = Experiment.load(f)
    assert exp.variants[1].overrides == {"agents.reward": "neighbour_min"}
    out = tmp_path / "run"
    main(["sweep", str(f), "--out", str(out), "--realizations", "3", "--steps", "40", "--workers", "1"])
    assert (out / "summary.csv").exists()
    figs = {p.name for p in (out / "figures").iterdir()}
    assert {"worst_qoe_vs_aps.png", "worst_qoe_cdf_aps4.pdf", "class_worst_qoe_aps4.png"} <= figs


def test_shipped_experiment_files_load():
    from pathlib import Path

    for f in sorted(Path(__file__).parents[1].glob("experiments/*.json")):
        exp = Experiment.load(f)
        for v in exp.variants:
            exp.config(v, exp.ap_counts[-1])
