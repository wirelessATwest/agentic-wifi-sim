"""Regression against the NESXR 2026 logs (16 APs).

Fixed, Random and RL must reproduce the published per-AP means for the first
realizations to the 6 decimals the logs were saved with. FRL cannot be
reproduced exactly because the original exploration used the unseeded global
NumPy RNG, so it is checked against the log population means instead.
"""

from pathlib import Path

import numpy as np
import pytest

from agentic_wifi_sim import SimConfig, run_scheme
from agentic_wifi_sim.config import nesxr26_config, nesxr26_frl_log_config
from agentic_wifi_sim.runner import METRICS

REF = np.load(Path(__file__).parent / "data" / "nesxr26_aps16_reference.npz")
LOG_TOL = 5.1e-7  # logs are written with fmt="%.6f"


@pytest.mark.parametrize("scheme", ["fixed", "random", "rl"])
def test_matches_nesxr26_logs(scheme):
    res = run_scheme(scheme, nesxr26_config(num_aps=16), realizations=range(3))
    for m in METRICS:
        np.testing.assert_allclose(res.per_ap_mean[m], REF[f"{scheme}__{m}"], rtol=0, atol=LOG_TOL, err_msg=m)


@pytest.mark.slow
def test_frl_matches_log_population_under_frl_log_traffic():
    res = run_scheme("frl", nesxr26_frl_log_config(num_aps=16), realizations=range(40))
    thr = res.per_ap_mean["xr_throughput_mbps"]
    qoe = res.per_ap_mean["qoe"]
    # the logged FRL run was capped at the 8 Mbps fallback load ...
    assert thr.max() <= 8.0 + 1e-9
    # ... and QoE cannot exceed 0.6 * 8/10 + 0.4 = 0.88
    assert qoe.max() <= 0.88 + 1e-9
    assert abs(thr.mean() - float(REF["frl_log_mean__xr_throughput_mbps"])) < 0.3
    assert abs(qoe.mean() - float(REF["frl_log_mean__qoe"])) < 0.03
