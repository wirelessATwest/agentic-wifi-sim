from dataclasses import replace

import numpy as np
import pytest

from agentic_wifi_sim import SimConfig, run_scheme
from agentic_wifi_sim.config import (
    nesxr26_config,
    AI_CLASS,
    DIGITAL_TWIN_CLASS,
    DIGITAL_TWIN_LIDAR_CLASS,
    ClassConfig,
    MultiClassConfig,
    multiclass_config,
    multiclass_fl_placeholder_config,
    nesxr_as_multiclass_config,
)
from agentic_wifi_sim.multiclass import MultiClassModel, _ArrivalProcess
from agentic_wifi_sim.runner import METRICS


def _model(*classes, work_conserving=True, n=2, seed=1, realization=0, dt=0.01):
    cfg = SimConfig(
        num_aps=n,
        seed=seed,
        traffic_model="multiclass",
        multiclass=MultiClassConfig(classes=tuple(classes), work_conserving=work_conserving),
    ).with_overrides(**{"traffic.step_duration_s": dt})
    return MultiClassModel(cfg, n, realization)


def test_nesxr_model_is_reproduced_exactly_by_multiclass_engine():
    for scheme in ("fixed", "rl", "frl"):
        a = run_scheme(scheme, nesxr26_config(num_aps=8, num_steps=200), realizations=range(2))
        b = run_scheme(scheme, nesxr_as_multiclass_config(num_aps=8, num_steps=200), realizations=range(2))
        for m in METRICS:
            np.testing.assert_array_equal(a.per_ap_mean[m], b.per_ap_mean[m], err_msg=f"{scheme} {m}")


def test_traffic_trace_is_identical_across_schemes():
    cfg = multiclass_config(num_aps=4, num_steps=100)
    offered = [
        run_scheme(s, cfg, realizations=range(2)).per_ap_mean["final_ai_offered_mbps"]
        for s in ("fixed", "random", "rl", "frl")
    ]
    for o in offered[1:]:
        np.testing.assert_array_equal(offered[0], o)


def test_conservation_with_drops_and_bursts():
    m = _model(
        ClassConfig(name="ai", arrival="poisson", rate_per_s=50, message_bits=1e6,
                    capacity_share=0.5, deadline_s=0.03, drop_expired=True, qoe="deadline", qoe_weight=1),
        ClassConfig(name="v", arrival="onoff", rate_mbps=40, mean_on_s=0.2, mean_off_s=0.3,
                    capacity_share=0.5, priority=1, qoe="throughput", target_throughput_mbps=20, qoe_weight=1),
    )
    rng = np.random.default_rng(3)
    for _ in range(400):
        out = m.step(rng.uniform(0, 80, size=2))
        assert np.all((out.qoe >= 0) & (out.qoe <= 1))
    assert m.dropped.sum() > 0
    assert m.conservation_error_bits() < 1e-6 * m.arrived.sum()


def test_work_conserving_gives_spare_capacity_by_priority():
    hi = ClassConfig(name="hi", rate_mbps=50, capacity_share=0.1, priority=0)
    lo = ClassConfig(name="lo", rate_mbps=50, capacity_share=0.1, priority=1)
    wc = _model(hi, lo, work_conserving=True, n=1)
    out = wc.step(np.array([60.0]))
    # 6 Mbps guaranteed each, 48 spare -> hi takes 44 more (to its 50), lo gets 4
    assert out.extra["hi_thr_mbps"][0] == pytest.approx(50.0)
    assert out.extra["lo_thr_mbps"][0] == pytest.approx(10.0)
    strict = _model(hi, lo, work_conserving=False, n=1)
    out = strict.step(np.array([60.0]))
    assert out.extra["hi_thr_mbps"][0] == pytest.approx(6.0)
    assert out.extra["lo_thr_mbps"][0] == pytest.approx(6.0)


def test_fifo_delay_and_deadline_accounting():
    # 1 Mbit message per step at 50 Mbps service: each message takes 2 steps
    c = ClassConfig(name="a", rate_mbps=100, capacity_share=1.0, deadline_s=0.015, qoe="deadline", qoe_weight=1)
    m = _model(c, n=1)
    for _ in range(4):
        m.step(np.array([50.0]))
    stats = m.final_stats()
    # first message: arrives t=0, done at 0.02 -> delay 20 ms > 15 ms deadline
    assert m.msgs_done[0, 0] >= 1
    assert stats["a_max_msg_delay_ms"][0] >= 20.0 - 1e-6
    assert stats["a_deadline_miss_ratio"][0] == pytest.approx(1.0)


def test_age_of_information_resets_on_delivery():
    dt_cls = ClassConfig(name="dt", arrival="periodic", message_bits=1e4, period_s=0.05,
                         capacity_share=1.0, qoe="freshness", target_aoi_s=0.1, qoe_weight=1)
    m = _model(dt_cls, n=1)
    aoi = [m.step(np.array([100.0])).extra["dt_aoi_ms"][0] for _ in range(30)]
    # with ample capacity every update is delivered in its step: AoI <= period + one step
    assert max(aoi[10:]) <= 50.0 + 10.0 + 1e-6
    starved = _model(dt_cls, n=1)
    aoi_s = [starved.step(np.array([0.0])).extra["dt_aoi_ms"][0] for _ in range(30)]
    assert aoi_s[-1] == pytest.approx(300.0)
    assert starved.step(np.array([0.0])).qoe[0] == pytest.approx(np.exp(-(0.31 - 0.1) / 0.1))


def test_periodic_and_onoff_mean_rates():
    dt_cls = ClassConfig(name="dt", arrival="periodic", message_bits=4e4, period_s=0.05,
                         event_rate_per_s=2.0, event_bits=4e5, capacity_share=0.5)
    onoff = ClassConfig(name="v", arrival="onoff", rate_mbps=20, mean_on_s=0.1, mean_off_s=0.1,
                        capacity_share=0.5, priority=1)
    m = _model(dt_cls, onoff, n=16)
    for _ in range(5000):
        m.step(np.full(16, 1000.0))
    T = 5000 * 0.01
    assert m.arrived[0].mean() / T / 1e6 == pytest.approx(dt_cls.mean_rate_mbps(), rel=0.1)
    assert m.arrived[1].mean() / T / 1e6 == pytest.approx(20.0, rel=0.1)


def test_config_validation():
    with pytest.raises(ValueError):
        ClassConfig(name="x", qoe="freshness")  # missing target_aoi_s
    with pytest.raises(ValueError):
        MultiClassConfig(classes=(ClassConfig(name="a", capacity_share=0.7),
                                  ClassConfig(name="b", capacity_share=0.7)))
    with pytest.raises(ValueError):
        SimConfig(traffic_model="multiclass")


def test_multiclass_config_roundtrip(tmp_path):
    cfg = multiclass_config(num_aps=8)
    p = tmp_path / "mc.json"
    cfg.save_json(p)
    assert SimConfig.load_json(p) == cfg


def test_lognormal_arrivals_match_published_statistics():
    # short runs, many realizations: checks the steady-state start as well as the rate
    c = AI_CLASS
    sizes, total, runs, steps = [], 0.0, 300, 1000
    for seed in range(runs):
        p = _ArrivalProcess(replace(c, num_sources=1), 200, 0.01, np.random.default_rng(seed))
        for k in range(steps):
            bits, upd = p.draw(k)
            assert not upd.any()
            total += bits.sum()
            sizes.extend(bits[bits > 0])
    rate = total / (runs * steps * 0.01 * 200) / 1e6 * c.num_sources
    assert rate == pytest.approx(c.mean_rate_mbps(), rel=0.03)
    kb = np.array(sizes) / 8e3
    assert np.percentile(kb, 50) == pytest.approx(121, rel=0.02)
    assert np.percentile(kb, 90) == pytest.approx(146, rel=0.02)
    assert np.percentile(kb, 99) == pytest.approx(168, rel=0.05)  # not fitted


def test_lognormal_gaps_have_the_published_median_and_shape():
    c = replace(AI_CLASS, num_sources=1)
    p = _ArrivalProcess(c, 400, 0.5, np.random.default_rng(1))
    last, gaps = np.full(400, np.nan), []
    for k in range(20000):  # 10,000 s, long enough that few gaps are censored
        hit = p.draw(k)[0] > 0
        g = k * 0.5 - last[hit]
        gaps.extend(g[~np.isnan(g)])
        last[hit] = k * 0.5
    logs = np.log(np.array(gaps))
    assert np.exp(np.median(logs)) == pytest.approx(c.iat_median_s, rel=0.05)
    assert logs.std() == pytest.approx(c.iat_sigma, rel=0.05)


def test_digital_twin_profiles_match_3gpp_ranges():
    assert DIGITAL_TWIN_CLASS.mean_rate_mbps() == pytest.approx(8.21)
    assert DIGITAL_TWIN_LIDAR_CLASS.mean_rate_mbps() == pytest.approx(43.21)
    for c in (DIGITAL_TWIN_CLASS, DIGITAL_TWIN_LIDAR_CLASS):
        assert 0.02 <= c.period_s <= 0.1  # TS 22.156
        assert 0.001 <= c.deadline_s <= 0.01 and c.mean_rate_mbps() < 100  # TR 22.870


def test_placeholder_preset_keeps_the_paper_v1_numbers():
    by = {c.name: c for c in multiclass_fl_placeholder_config().multiclass.classes}
    assert by["dt"].mean_rate_mbps() == pytest.approx(1.6)
    assert by["ai"].mean_rate_mbps() == pytest.approx(10.0)
    assert by["ai"].arrival == "poisson" and "fl" in by
