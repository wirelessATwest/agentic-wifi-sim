import numpy as np
import pytest

from agentic_wifi_sim import FairStrategy, SimConfig, run_scheme
from agentic_wifi_sim.config import RadioConfig, TrafficConfig
from agentic_wifi_sim.metrics import jain_index, overall_summary
from agentic_wifi_sim.phy import PhyModel, action_index, action_set
from agentic_wifi_sim.topology import build_topology, generate_layouts
from agentic_wifi_sim.traffic import XrQueueModel

SMALL = SimConfig(num_aps=4, num_realizations=2, num_steps=50)


# ---- actions / topology / phy ----------------------------------------------

def test_action_set_order_and_inverse():
    a = action_set(2)
    assert a.tolist() == [[1, 1], [1, 0], [0, 1]]
    assert action_index(a).tolist() == [0, 1, 2]
    a3 = action_set(3)
    assert len(a3) == 7 and a3.sum(axis=1).min() == 1
    assert action_index(a3).tolist() == list(range(7))


def test_layouts_are_prefix_stable():
    radio = RadioConfig()
    a = generate_layouts(3, 100, radio)
    b = generate_layouts(10, 100, radio)
    np.testing.assert_array_equal(a, b[:3])
    assert a.min() >= 0 and a[..., 0].max() <= radio.area_x_m


def test_topology_power_matrix():
    radio = RadioConfig()
    topo = build_topology(np.array([[0.0, 0.0], [50.0, 0.0]]), radio)
    assert topo.rx_power_dbm.shape == (4, 4)
    # STA 0 hears AP 0 (10 m) louder than AP 1 (~51 m)
    assert topo.ap_to_sta_dbm()[0, 0] > topo.ap_to_sta_dbm()[0, 1]
    assert np.allclose(topo.rx_power_dbm, topo.rx_power_dbm.T)
    mask = topo.neighbour_mask(-1000.0)
    assert mask.all()
    assert np.array_equal(topo.neighbour_mask(1000.0), np.eye(2, dtype=bool))


@pytest.mark.parametrize("scaling", ["standard", "nesxr"])
def test_phy_matches_scalar_formula(scaling):
    radio = RadioConfig(interference_scaling=scaling)
    topo = build_topology(np.array([[0.0, 0.0], [30.0, 40.0], [120.0, 10.0]]), radio)
    phy = PhyModel(topo, radio)
    links = np.array([[1, 1], [1, 0], [0, 1]])
    out = phy.step(links)
    n, w = 3, radio.link_width_mhz
    k = w if scaling == "nesxr" else 1.0
    noise = 10 ** (radio.noise_power_dbm / 10)
    for i in range(n):
        interf = sum(
            10 ** (topo.rx_power_dbm[n + i, j] / 10) * float(links[i] @ links[j])
            for j in range(n) if j != i
        )
        sig = 10 ** (topo.rx_power_dbm[i, n + i] / 10)
        expected = links[i].sum() * w * np.log2(1 + sig / (noise + k * interf))
        assert out.rate_mbps[i] == pytest.approx(expected, rel=1e-12)
    assert out.num_interferers.tolist() == [2, 1, 1]


def test_isolated_ap_gets_interference_free_rate():
    radio = RadioConfig()
    topo = build_topology(np.array([[0.0, 0.0]]), radio)
    phy = PhyModel(topo, radio)
    out = phy.step(np.array([[1, 1]]))
    assert out.rate_mbps[0] == pytest.approx(out.max_rate_mbps[0])


# ---- traffic / QoE ----------------------------------------------------------

def test_queue_conservation_and_qoe_bounds():
    cfg = TrafficConfig()
    q = XrQueueModel(3, cfg)
    rng = np.random.default_rng(0)
    for _ in range(500):
        out = q.step(rng.uniform(0, 200, size=3))
        assert np.all((out.qoe >= 0) & (out.qoe <= 1))
        assert np.all(out.xr_delay_s <= cfg.xr_delay_cap_s)
    total = q.xr_arrived_bits.max()
    assert q.conservation_error_bits() <= 1e-9 * total


def test_qoe_extremes():
    cfg = TrafficConfig()
    q = XrQueueModel(2, cfg)
    out = q.step(np.array([1000.0, 0.0]))  # plenty of capacity vs none
    assert out.qoe[0] == pytest.approx(cfg.qoe_throughput_weight + cfg.qoe_delay_weight)
    assert out.xr_delay_s[1] == cfg.xr_delay_cap_s
    assert out.xr_throughput_bps[1] == 0.0


def test_capacity_shares_validated():
    with pytest.raises(ValueError):
        SimConfig().with_overrides(**{"traffic.xr_capacity_share": 0.8, "traffic.bg_capacity_share": 0.3})


# ---- schemes / runner -------------------------------------------------------

@pytest.mark.parametrize("scheme", ["fixed", "random", "rl", "frl"])
def test_runs_are_reproducible(scheme):
    a = run_scheme(scheme, SMALL)
    b = run_scheme(scheme, SMALL)
    for m in a.per_ap_mean:
        np.testing.assert_array_equal(a.per_ap_mean[m], b.per_ap_mean[m])
    assert a.per_ap_mean["qoe"].shape == (2, 4)


def test_realization_subset_matches_full_run():
    full = run_scheme("rl", SMALL)
    second = run_scheme("rl", SMALL, realizations=[1])
    np.testing.assert_array_equal(full.per_ap_mean["qoe"][1], second.per_ap_mean["qoe"][0])


@pytest.mark.parametrize("strategy", list(FairStrategy))
def test_frl_fair_strategies_run(strategy):
    cfg = SMALL.with_overrides(**{"learning.fair_strategy": strategy})
    res = run_scheme("frl", cfg)
    assert np.isfinite(res.per_ap_mean["qoe"]).all()


def test_traces_and_summary():
    res = run_scheme("fixed", SMALL, keep_traces=True)
    assert res.traces["qoe"].shape == (2, 50, 4)
    np.testing.assert_allclose(res.traces["qoe"].mean(axis=1), res.per_ap_mean["qoe"], atol=1e-6)
    s = overall_summary(res)
    assert 0 <= s["mean_worst_qoe"] <= s["mean_qoe"] <= 1


def test_jain_index():
    assert jain_index(np.array([1.0, 1.0, 1.0])) == pytest.approx(1.0)
    assert jain_index(np.array([1.0, 0.0])) == pytest.approx(0.5)
    assert jain_index(np.zeros(3)) == 0.0


def test_config_roundtrip(tmp_path):
    cfg = SimConfig().with_overrides(num_aps=8, **{"learning.fair_strategy": 3, "traffic.xr_arrival_mbps": 20.0})
    p = tmp_path / "c.json"
    cfg.save_json(p)
    assert SimConfig.load_json(p) == cfg
