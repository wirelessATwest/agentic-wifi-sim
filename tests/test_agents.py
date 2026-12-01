import numpy as np
import pytest

from agentic_wifi_sim import SimConfig, run_scheme
from agentic_wifi_sim.agents import (
    ContextualRLScheme,
    Directive,
    DirectiveValidator,
    OrchestratedFederatedScheme,
    local_features,
)
from agentic_wifi_sim.config import multiclass_config, multiclass_fl_config
from agentic_wifi_sim.coordination import MessageBus, fedavg
from agentic_wifi_sim.schemes import Observation, make_scheme

SMALL = multiclass_fl_config(num_aps=6, num_steps=200)


def test_fedavg_weights_by_samples():
    a, b = np.zeros(3), np.ones(3)
    np.testing.assert_allclose(fedavg([a, b], [1, 3]), np.full(3, 0.75))
    np.testing.assert_allclose(fedavg([a, b], [0, 0]), np.full(3, 0.5))


def test_message_bus_enforces_policy_and_neighbourhood():
    mask = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)
    bus = MessageBus(mask, ("model_update",))
    assert bus.send(1, 0, 1, "model_update", None, 100)
    assert not bus.send(1, 0, 2, "model_update", None, 100)  # not a neighbour
    assert not bus.send(1, 0, 1, "raw_trace", None, 100)  # kind not allowed
    assert bus.broadcast(2, 1, "model_update", None, 10) == 2
    audit = bus.audit()
    assert audit["messages_delivered"] == 3 and audit["messages_refused"] == 2
    assert audit["bytes_model_update"] == 120
    assert len(bus.collect(1, "model_update")) == 1
    assert bus.collect(1, "model_update") == []


def test_features_use_only_local_observation():
    n = 3
    obs = Observation(
        rate_mbps=np.array([10.0, 20.0, 0.0]), max_rate_mbps=np.array([20.0, 20.0, 20.0]),
        xr_throughput_bps=np.zeros(n), xr_delay_s=np.array([0.0, 2.0, 0.5]),
        qoe=np.array([0.1, 0.5, 0.9]), extra={"xr_qoe": np.array([0.2, 0.3, 0.4])},
        num_interferers=np.array([0, 1, 2]),
    )
    x = local_features(obs, n, ["xr_qoe"])
    assert x.shape == (3, 6)
    np.testing.assert_allclose(x[1], [1.0, 0.5, 0.3, 1.0, 1.0, 0.5])
    assert (local_features(None, n, ["xr_qoe"])[:, 1:] == 0).all()


@pytest.mark.parametrize("scheme", ["crl", "cfl", "cfl_orch"])
def test_agent_schemes_reproducible_and_bounded(scheme):
    a = run_scheme(scheme, SMALL, realizations=range(2))
    b = run_scheme(scheme, SMALL, realizations=range(2))
    np.testing.assert_array_equal(a.per_ap_mean["qoe"], b.per_ap_mean["qoe"])
    assert ((a.per_ap_mean["qoe"] >= 0) & (a.per_ap_mean["qoe"] <= 1)).all()
    assert a.max_conservation_error_bits < 1e-3


def test_federation_exchanges_parameters_and_costs_airtime():
    res = run_scheme("cfl", SMALL, realizations=[0])
    cfg = SMALL
    rounds = cfg.num_steps // cfg.agents.fed_interval_steps
    assert res.audit["fed_rounds"] == [rounds]
    assert res.audit["bytes_model_update"][0] > 0
    assert res.audit["messages_refused"] == [0.0]
    # federation bits went through the fl traffic class
    assert res.per_ap_mean["final_fl_offered_mbps"].sum() > 0
    crl = run_scheme("crl", SMALL, realizations=[0])
    assert crl.per_ap_mean["final_fl_offered_mbps"].sum() == 0


def test_fedavg_makes_neighbour_models_agree():
    cfg = multiclass_config(num_aps=4, num_steps=50).with_overrides(**{"agents.fed_interval_steps": 50})
    s = make_scheme("cfl", cfg)
    s.reset(0, np.ones((4, 4), dtype=bool))
    s.weights = np.random.default_rng(0).normal(size=s.weights.shape)
    s.samples[:] = 1
    s.federate(50)
    for i in range(1, 4):
        np.testing.assert_allclose(s.weights[i], s.weights[0])


def test_neighbour_min_reward_uses_qoe_summaries():
    cfg = multiclass_config(num_aps=3).with_overrides(**{"agents.reward": "neighbour_min"})
    s = make_scheme("crl", cfg)
    s.reset(0, np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=bool))
    obs = Observation(np.ones(3), np.ones(3), np.zeros(3), np.zeros(3), np.array([0.9, 0.5, 0.1]))
    np.testing.assert_allclose(s.reward(obs), [0.5, 0.1, 0.1])
    # if the policy forbids qoe summaries, nothing is shared and rewards stay local
    cfg2 = cfg.with_overrides(**{"agents.allowed_messages": ("model_update",)})
    s2 = make_scheme("crl", cfg2)
    s2.reset(0, np.ones((3, 3), dtype=bool))
    np.testing.assert_allclose(s2.reward(obs), obs.qoe)
    assert s2.bus.audit()["messages_refused"] == 6


def test_validator_rejects_out_of_bounds_directives():
    cfg = SimConfig()
    v = DirectiveValidator(cfg, 8)
    assert v.validate(Directive(0, "set_fed_interval", 20, ""))[0]
    assert not v.validate(Directive(0, "set_fed_interval", 5, ""))[0]
    assert not v.validate(Directive(0, "set_fed_interval", 20.5, ""))[0]
    assert v.validate(Directive(0, "boost_exploration", [1, 2], ""))[0]
    assert not v.validate(Directive(0, "boost_exploration", [9], ""))[0]
    assert not v.validate(Directive(0, "boost_exploration", list(range(6)), ""))[0]
    assert not v.validate(Directive(0, "shutdown_ap", 1, ""))[0]


def test_orchestrator_reacts_to_low_qoe():
    cfg = multiclass_config(num_aps=4).with_overrides(**{"agents.orchestrator_interval_steps": 10})
    s = make_scheme("cfl_orch", cfg)
    assert isinstance(s, OrchestratedFederatedScheme) and isinstance(s, ContextualRLScheme)
    s.reset(0, np.ones((4, 4), dtype=bool))
    bad = Observation(np.ones(4), np.ones(4), np.zeros(4), np.zeros(4), np.array([0.9, 0.9, 0.9, 0.1]))
    for t in range(1, 11):
        s.orchestrator.observe(t, bad)
    assert s.fed_interval == cfg.agents.fed_interval_steps // 2
    assert s.eps_boost[3] > 0 and s.eps_boost[:3].sum() == 0
    assert s.audit()["directives_applied"] == 2
