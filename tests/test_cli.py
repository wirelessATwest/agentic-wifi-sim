import json

import numpy as np

from agentic_wifi_sim.cli import main


def test_cli_smoke_run(tmp_path):
    out = tmp_path / "run"
    main([
        "run", "--aps", "4", "--realizations", "2", "--steps", "20",
        "--traces", "--legacy-txt", "--out", str(out),
        "--set", "traffic.xr_arrival_mbps=20",
    ])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["traffic"]["xr_arrival_mbps"] == 20
    assert (out / "summary.csv").exists()
    for scheme in ("fixed", "random", "rl", "frl"):
        assert (out / scheme / "results_APs4.npz").exists()
    # NESXR-compatible files
    acc = np.loadtxt(out / "rl" / "accRlQoE_APs4.txt")
    assert acc.shape == (2, 4)
    cdf = np.loadtxt(out / "frl" / "cdfMiniMaxFrlMLOdataSetAPs4.txt")
    assert cdf.shape == (20, 8)
    assert (out / "fixed" / "accfixedMLOdataSetAPs4.txt").exists()


def test_cli_multiclass_preset(tmp_path):
    out = tmp_path / "mc"
    main(["run", "--preset", "multiclass", "--aps", "4", "--realizations", "1", "--steps", "30",
          "--schemes", "fixed", "frl", "--out", str(out)])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["traffic_model"] == "multiclass"
    header = (out / "summary.csv").read_text().splitlines()[0]
    assert "mean_dt_aoi_ms" in header and "mean_ai_deadline_miss_ratio" in header
