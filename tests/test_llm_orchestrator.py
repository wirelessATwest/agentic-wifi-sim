import json

import numpy as np
import pytest

from agentic_wifi_sim import run_scheme
from agentic_wifi_sim import llm_orchestrator as llm
from agentic_wifi_sim.agents import Directive, DirectiveValidator
from agentic_wifi_sim.config import SimConfig, multiclass_fl_config
from agentic_wifi_sim.schemes import Observation, make_scheme


class FakeLLM:
    """Stands in for Claude: records requests and returns scripted decisions."""

    def __init__(self, directives):
        self.directives = directives
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return json.dumps({"analysis": "test", "directives": self.directives})


@pytest.fixture
def fake(monkeypatch, tmp_path):
    def install(directives, **overrides):
        f = FakeLLM(directives)
        monkeypatch.setattr(llm, "COMPLETE_FN", f)
        llm._CACHES.clear()
        cfg = multiclass_fl_config(num_aps=4, num_steps=200).with_overrides(**{
            "agents.llm_cache_path": str(tmp_path / "cache.jsonl"),
            "agents.orchestrator_interval_steps": 50,
            **overrides,
        })
        return f, cfg
    return install


def _d(kind, int_value=0, aps=(), text_value="", reason="r"):
    return {"kind": kind, "int_value": int_value, "aps": list(aps), "text_value": text_value, "reason": reason}


def test_request_shape_and_directives_applied(fake):
    f, cfg = fake([_d("set_fed_interval", 20), _d("set_reward", text_value="neighbour_min"),
                   _d("boost_exploration", aps=[0])])
    s = make_scheme("cfl_llm", cfg)
    s.reset(0, np.ones((4, 4), dtype=bool))
    obs = Observation(np.ones(4), np.ones(4), np.zeros(4), np.zeros(4), np.array([0.9, 0.8, 0.2, 0.7]),
                      extra={"xr_qoe": np.full(4, 0.5)})
    for t in range(1, 51):
        s.orchestrator.observe(t, obs)
    assert len(f.requests) == 1
    req = f.requests[0]
    assert req["model"] == "claude-opus-5-6"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["output_config"]["effort"] == "medium"
    report = json.loads(req["messages"][0]["content"].split("Network report (JSON):\n", 1)[1])
    assert report["worst_aps"][0] == 2 and report["per_class_mean_qoe"] == {"xr": 0.5}
    assert "Operator intent" in req["messages"][0]["content"]
    assert s.fed_interval == 20 and s.reward_mode == "neighbour_min" and s.eps_boost[0] > 0
    assert s.audit()["directives_applied"] == 3


def test_invalid_directives_are_rejected_not_applied(fake):
    f, cfg = fake([_d("set_fed_interval", 1), _d("boost_exploration", aps=[0, 1, 2]),
                   _d("set_reward", text_value="global")])
    s = make_scheme("cfl_llm", cfg)
    s.reset(0, np.ones((4, 4), dtype=bool))
    obs = Observation(np.ones(4), np.ones(4), np.zeros(4), np.zeros(4), np.full(4, 0.3))
    for t in range(1, 51):
        s.orchestrator.observe(t, obs)
    a = s.audit()
    assert a["directives_applied"] == 0 and a["directives_rejected"] == 3
    assert s.fed_interval == cfg.agents.fed_interval_steps and s.reward_mode == "local"


def test_privacy_policy_blocks_neighbour_reward():
    cfg = SimConfig().with_overrides(**{"agents.allowed_messages": ("model_update",)})
    ok, why = DirectiveValidator(cfg, 4).validate(Directive(0, "set_reward", "neighbour_min", ""))
    assert not ok and "privacy" in why


def test_cache_makes_runs_reproducible_and_replayable(fake):
    f, cfg = fake([_d("set_fed_interval", 25)])
    a = run_scheme("cfl_llm", cfg, realizations=[0])
    n_calls = len(f.requests)
    assert n_calls == cfg.num_steps // cfg.agents.orchestrator_interval_steps
    assert a.audit["llm_calls"] == [n_calls]
    # second run: every prompt is cached, so no new calls and identical results
    llm._CACHES.clear()
    b = run_scheme("cfl_llm", cfg, realizations=[0])
    assert len(f.requests) == n_calls and b.audit["llm_cache_hits"] == [n_calls]
    np.testing.assert_array_equal(a.per_ap_mean["qoe"], b.per_ap_mean["qoe"])
    # replay mode works offline from the cache ...
    llm._CACHES.clear()
    c = run_scheme("cfl_llm", cfg.with_overrides(**{"agents.llm_mode": "replay"}), realizations=[0])
    np.testing.assert_array_equal(a.per_ap_mean["qoe"], c.per_ap_mean["qoe"])
    # ... and refuses to call the model on a cache miss
    with pytest.raises(RuntimeError, match="replay"):
        run_scheme("cfl_llm", cfg.with_overrides(**{"agents.llm_mode": "replay", "agents.operator_intent": "something new"}), realizations=[0])


def test_bad_json_is_counted_and_ignored(fake, monkeypatch):
    _, cfg = fake([])
    monkeypatch.setattr(llm, "COMPLETE_FN", lambda req: "not json")
    res = run_scheme("cfl_llm", cfg, realizations=[0])
    assert res.audit["llm_bad_responses"] == [4.0]
    assert res.audit["directives_applied"] == [0.0]


def test_llm_and_rule_based_share_layers_1_and_2(fake):
    # with an LLM that never acts, cfl_llm must equal cfl exactly
    _, cfg = fake([])
    np.testing.assert_array_equal(
        run_scheme("cfl_llm", cfg, realizations=[0]).per_ap_mean["qoe"],
        run_scheme("cfl", cfg, realizations=[0]).per_ap_mean["qoe"],
    )


def _q(kind, aps=(), class_name="", share=0.0, weight=1.0, text_value="", priority=(), class_values=()):
    return {"kind": kind, "int_value": 0, "aps": list(aps), "text_value": text_value,
            "class_name": class_name, "share": share, "weight": weight, "priority": list(priority),
            "class_values": [{"class_name": c, "value": v} for c, v in class_values], "reason": "r"}


def test_ccrl_llm_uses_qos_levers_through_the_validator(fake):
    f, cfg = fake([_q("set_class_share", aps=[1], class_name="bg", share=0.0),
                   _q("set_priority", aps=[1], weight=2.0),
                   _q("set_class_share", aps=[0], class_name="bg", share=0.9),   # above default: rejected
                   _q("set_class_share", aps=[0], class_name="xr", share=0.0)])  # not best effort: rejected
    res = run_scheme("ccrl_llm", cfg, realizations=[0])
    req = f.requests[0]
    assert req["system"] == llm.QOS_SYSTEM_PROMPT
    kinds = req["output_config"]["format"]["schema"]["properties"]["directives"]["items"]["properties"]["kind"]["enum"]
    assert "set_class_share" in kinds and "set_fed_interval" not in kinds
    report = json.loads(req["messages"][0]["content"].split("Network report (JSON):\n", 1)[1])
    assert "best_effort_shares" in report and len(report["priority_weights"]) == 4
    n_calls = cfg.num_steps // cfg.agents.orchestrator_interval_steps + 1  # + the first policy at step 1
    assert res.audit["directives_applied"][0] == 2 * n_calls
    assert res.audit["directives_rejected"][0] == 2 * n_calls
    # the second report shows the throttled share and the raised priority
    r2 = json.loads(f.requests[1]["messages"][0]["content"].split("Network report (JSON):\n", 1)[1])
    assert r2["best_effort_shares"]["bg"]["per_ap"][1] == 0.0 and r2["priority_weights"][1] == 2.0


def test_ccrl_llm_with_idle_llm_equals_ccrl(fake):
    f, cfg = fake([])
    a = run_scheme("ccrl_llm", cfg, realizations=[0])
    b = run_scheme("ccrl", cfg, realizations=[0])
    np.testing.assert_array_equal(a.per_ap_mean["qoe"], b.per_ap_mean["qoe"])


def test_negative_share_restores_default():
    d = llm.LLMOrchestrator.to_directive(5, _q("set_class_share", aps=[0], class_name="bg", share=-1))
    assert d.value == {"aps": [0], "class": "bg", "share": None}
