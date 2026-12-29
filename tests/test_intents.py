import json

import numpy as np
import pytest

from agentic_wifi_sim import llm_orchestrator as llm
from agentic_wifi_sim import run_scheme
from agentic_wifi_sim.agents import INTENT_POLICIES, Directive, DirectiveValidator
from agentic_wifi_sim.config import INTENTS, EventConfig, multiclass_fl_config
from agentic_wifi_sim.multiclass import MultiClassModel

CFG = multiclass_fl_config(num_aps=6, num_steps=150, num_realizations=2)


def test_scheduling_order_hands_spare_capacity_to_the_first_class():
    cfg = multiclass_fl_config(num_aps=2)
    m = MultiClassModel(cfg, 2, 0)
    m.set_priority_order(["bg"], [1])
    assert [m.classes[c].name for c in m.order[:, 1]][0] == "bg"
    assert (m.order[:, 0] == np.array(m.priority_order)).all()
    for _ in range(50):
        m.step(np.array([20.0, 20.0]))  # overloaded: spare capacity decides who is served
    bg = m.class_index["bg"]
    assert m.served[bg, 1] > m.served[bg, 0]
    m.reset_priority_order([1])
    assert (m.order[:, 1] == np.array(m.priority_order)).all()


def test_class_policy_and_reward_weight_limits():
    v = DirectiveValidator(CFG, 6)
    ok = lambda kind, value: v.validate(Directive(1, kind, value, ""))[0]  # noqa: E731
    assert ok("set_class_policy", {"aps": [0, 1], "priority": ["xr", "dt"], "shares": {"xr": 0.6, "bg": 0.0}})
    assert not ok("set_class_policy", {"aps": [0], "priority": [], "shares": {"xr": 0.9, "ai": 0.5}})  # sum > 1
    assert not ok("set_class_policy", {"aps": [0], "priority": [], "shares": {"dt": 0.0}})  # below the QoE floor
    assert not ok("set_class_policy", {"aps": [0], "priority": ["voice"], "shares": {}})
    assert not ok("set_class_policy", {"aps": [0], "priority": ["xr", "xr"], "shares": {}})
    assert not ok("set_class_policy", {"aps": [9], "priority": [], "shares": {}})
    assert ok("set_reward_weights", {"weights": {"xr": 0.8, "ai": 0.2}})
    assert not ok("set_reward_weights", {"weights": {"bg": 1.0}})  # bg has no QoE
    assert not ok("set_reward_weights", {"weights": {"xr": 0.0}})
    assert not ok("set_reward_weights", {"weights": {"xr": 2.0}})


def test_every_rule_policy_passes_the_validator():
    v = DirectiveValidator(CFG, 6)
    for intent, pol in INTENT_POLICIES.items():
        d = Directive(1, "set_class_policy", {"aps": [0], "priority": pol["priority"], "shares": pol["shares"]}, "")
        assert v.validate(d)[0], intent
        if pol["reward"]:
            assert v.validate(Directive(1, "set_reward_weights", {"weights": pol["reward"]}, ""))[0], intent


def test_intent_qoe_is_the_combined_qoe_under_the_balanced_intent():
    res = run_scheme("ccrl", CFG, realizations=[0])
    np.testing.assert_allclose(res.per_ap_mean["intent_qoe"], res.per_ap_mean["qoe"], atol=1e-12)
    assert ((res.per_ap_mean["bg_delivery_ratio"] >= 0) & (res.per_ap_mean["bg_delivery_ratio"] <= 1 + 1e-9)).all()


def test_rules_follow_intent_changes_and_fall_back_on_unknown_intents():
    cfg = CFG.with_overrides(events=(EventConfig(step=50, kind="intent", intent="xr"),
                                     EventConfig(step=100, kind="intent", intent="bg_sla")))
    res = run_scheme("ccrl_intent", cfg, realizations=[0])
    assert res.audit["directives_rejected"] == [0.0]
    assert "post_event_intent_qoe" in res.per_ap_mean
    # balanced at step 1, xr at 50 (policy + reward weights), bg_sla -> balanced rule at 100
    from agentic_wifi_sim.schemes import make_scheme
    from agentic_wifi_sim.runner import run_realization
    from agentic_wifi_sim.topology import generate_layouts

    scheme = make_scheme("ccrl_intent", cfg)
    run_realization(scheme, cfg, generate_layouts(1, cfg.seed, cfg.radio), 0)
    pol = [d for d in scheme.orchestrator.applied if d.kind == "set_class_policy" and len(d.value["aps"]) == 6]
    assert [d.step for d in pol] == [1, 50, 100]
    assert pol[1].value["priority"] == INTENT_POLICIES["xr"]["priority"]
    assert pol[2].value == {"aps": list(range(6)), **{k: INTENT_POLICIES["balanced"][k] for k in ("priority", "shares")}}
    assert "no rule" in pol[2].reason


def test_static_policy_is_applied_once_and_never_changed():
    cfg = CFG.with_overrides(**{"agents.qos_mode": "static", "agents.static_policy_intent": "ai",
                                "agents.intent": "xr"})
    from agentic_wifi_sim.runner import run_realization
    from agentic_wifi_sim.schemes import make_scheme
    from agentic_wifi_sim.topology import generate_layouts

    scheme = make_scheme("ccrl_orch", cfg)
    run_realization(scheme, cfg, generate_layouts(1, cfg.seed, cfg.radio), 0)
    kinds = [(d.step, d.kind) for d in scheme.orchestrator.applied]
    assert kinds == [(1, "set_class_policy"), (1, "set_reward_weights")]
    assert scheme.reward_w == INTENT_POLICIES["ai"]["reward"]


def test_llm_gets_the_intent_text_and_decides_when_it_changes(monkeypatch, tmp_path):
    requests = []
    answer = {"analysis": "a", "directives": [{
        "kind": "set_class_policy", "int_value": 0, "aps": list(range(6)), "text_value": "", "class_name": "",
        "share": 0.0, "weight": 1.0, "priority": ["xr"], "reason": "r",
        "class_values": [{"class_name": "xr", "value": 0.7}, {"class_name": "bg", "value": 0.0}]}]}

    def fake(req):
        requests.append(req)
        return json.dumps(answer)

    monkeypatch.setattr(llm, "COMPLETE_FN", fake)
    llm._CACHES.clear()
    cfg = CFG.with_overrides(events=(EventConfig(step=75, kind="intent", intent="xr"),), **{
        "agents.llm_cache_path": str(tmp_path / "c.jsonl"), "agents.orchestrator_interval_steps": 50})
    res = run_scheme("ccrl_llm", cfg, realizations=[0])
    steps = [json.loads(r["messages"][0]["content"].split("(JSON):\n", 1)[1])["step"] for r in requests]
    assert steps == [1, 50, 75, 100, 150]
    assert requests[0]["messages"][0]["content"].startswith(f"Operator intent: {cfg.agents.operator_intent}")
    assert requests[2]["messages"][0]["content"].startswith(f"Operator intent: {INTENTS['xr']['text']}")
    report = json.loads(requests[2]["messages"][0]["content"].split("(JSON):\n", 1)[1])
    assert report["operator_intent_changed_at_step"] == 75
    assert report["classes"]["xr"]["share_per_ap"] == [0.7] * 6
    assert report["scheduling_order"]["most_aps"].startswith("xr > ")
    assert res.audit["directives_rejected"] == [0.0]


@pytest.mark.parametrize("intent", sorted(INTENTS))
def test_every_intent_runs(intent):
    res = run_scheme("ccrl_intent", CFG.with_overrides(num_steps=40, **{"agents.intent": intent}), realizations=[0])
    assert np.isfinite(res.per_ap_mean["intent_qoe"]).all()
