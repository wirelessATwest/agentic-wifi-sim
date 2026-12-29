import numpy as np
import pytest

from agentic_wifi_sim import run_scheme
from agentic_wifi_sim.agents import Directive, DirectiveValidator
from agentic_wifi_sim.config import EventConfig, SimConfig, multiclass_fl_config
from agentic_wifi_sim.multiclass import MultiClassModel
from agentic_wifi_sim.runner import hotspot_aps, run_realization
from agentic_wifi_sim.schemes import make_scheme
from agentic_wifi_sim.topology import generate_layouts, topology_for

CFG = multiclass_fl_config(num_aps=12, num_steps=150, num_realizations=3)


def test_coordinated_links_are_conflict_free_among_coordination_neighbours():
    scheme = make_scheme("ccrl", CFG)
    seen = []
    orig = scheme.coordinate

    def spy(t, proposal):
        out = orig(t, proposal)
        seen.append(out.copy())
        return out

    scheme.coordinate = spy
    layouts = generate_layouts(1, CFG.seed, CFG.radio)
    run_realization(scheme, CFG, layouts, 0)
    mask = topology_for(CFG, layouts, 0).neighbour_mask(CFG.agents.coordination_rssi_dbm)
    assert len(seen) == CFG.num_steps
    for links in seen:
        assert (links.sum(axis=1) >= 1).all()
        overlap = (links @ links.T) * mask
        np.fill_diagonal(overlap, 0)
        # a link is shared by coordination neighbours only when one of them had
        # nothing else left, so it kept a single contested link
        i, j = np.nonzero(overlap)
        assert ((links[i].sum(axis=1) == 1) | (links[j].sum(axis=1) == 1)).all()
    audit = scheme.audit()
    assert audit["bytes_link_intent"] > 0 and audit["coord_changed_links"] > 0


def test_ccrl_without_link_intent_policy_equals_crl():
    cfg = CFG.with_overrides(**{"agents.allowed_messages": ("model_update", "qoe_summary")})
    a, b = run_scheme("ccrl", cfg), run_scheme("crl", cfg)
    np.testing.assert_array_equal(a.per_ap_mean["qoe"], b.per_ap_mean["qoe"])
    assert all(v == 0 for v in a.audit["bytes_link_intent"])
    assert all(v > 0 for v in a.audit["messages_refused"])


def test_qos_orchestrator_protects_and_logs():
    cfg = CFG.with_overrides(num_aps=16, num_steps=400, **{"agents.qos_alarm_qoe": 0.99})
    res = run_scheme("ccrl_orch", cfg)
    assert sum(res.audit["directives_applied"]) > 0
    assert sum(res.audit["directives_rejected"]) == 0
    assert 0 < np.mean(res.audit["protected_ap_share"]) <= 0.5
    off = run_scheme("ccrl_orch", cfg.with_overrides(**{"agents.qos_alarm_qoe": -1.0, "agents.qoe_drop_alarm": 9.0}))
    plain = run_scheme("ccrl", cfg)
    np.testing.assert_array_equal(off.per_ap_mean["qoe"], plain.per_ap_mean["qoe"])


def test_validator_limits_qos_directives():
    v = DirectiveValidator(CFG, 12)
    ok = lambda kind, val: v.validate(Directive(0, kind, val, ""))[0]  # noqa: E731
    assert ok("set_class_share", {"aps": [0, 1], "class": "bg", "share": 0.0})
    assert ok("set_class_share", {"aps": [0], "class": "bg", "share": None})
    assert not ok("set_class_share", {"aps": [0], "class": "bg", "share": 0.9})  # above default
    assert not ok("set_class_share", {"aps": [0], "class": "xr", "share": 0.0})  # not best effort
    assert not ok("set_class_share", {"aps": [99], "class": "bg", "share": 0.0})
    assert ok("set_priority", {"aps": [0, 1], "weight": 2.0})
    assert not ok("set_priority", {"aps": [0], "weight": 10.0})
    assert not ok("set_priority", {"aps": list(range(8)), "weight": 2.0})
    assert ok("set_priority", {"aps": list(range(12)), "weight": 1.0})


def test_per_ap_share_and_load_scale_keep_conservation():
    m = MultiClassModel(CFG, 4, 0)
    m.set_share("bg", [1, 2], 0.0)
    m.scale_load("bg", [3], 4.0)
    for _ in range(50):
        m.step(np.array([50.0, 50.0, 50.0, 50.0]))
    assert m.conservation_error_bits() < 1e-3
    bg = m.class_index["bg"]
    assert m.arrived[bg, 3] == pytest.approx(4 * m.arrived[bg, 0])
    m.set_share("bg", [1, 2], None)
    assert m.share[bg, 1] == m.shares[bg]


def test_traffic_event_hotspot_is_scheme_independent_and_serialises():
    ev = EventConfig(step=50, class_name="bg", factor=4.0, ap_fraction=0.25)
    cfg = CFG.with_overrides(events=(ev,))
    assert SimConfig.from_dict(cfg.to_dict()) == cfg
    topo = topology_for(cfg, generate_layouts(1, cfg.seed, cfg.radio), 0)
    hs = hotspot_aps(cfg, topo, 0, ev)
    assert len(hs) == 3 and np.array_equal(hs, hotspot_aps(cfg, topo, 0, ev))
    res = run_scheme("fixed", cfg)
    base = run_scheme("fixed", CFG)
    offered = res.per_ap_mean["final_bg_offered_mbps"][0]
    others = np.setdiff1d(np.arange(cfg.num_aps), hs)
    np.testing.assert_allclose(offered[others], base.per_ap_mean["final_bg_offered_mbps"][0][others])
    assert (offered[hs] > 2 * base.per_ap_mean["final_bg_offered_mbps"][0][hs]).all()
    with pytest.raises(ValueError):
        CFG.with_overrides(events=(EventConfig(step=5, class_name="nope"),))


def test_foreign_aps_and_sta_moves_change_rates_from_the_event_on():
    base = CFG.with_overrides(num_realizations=1, num_steps=80)
    for ev in (EventConfig(step=40, kind="foreign_aps", count=6), EventConfig(step=40, kind="sta_move", ap_fraction=1.0)):
        cfg = base.with_overrides(events=(ev,))
        a = run_scheme("fixed", cfg, keep_traces=True).traces["rate_mbps"][0]
        b = run_scheme("fixed", base, keep_traces=True).traces["rate_mbps"][0]
        np.testing.assert_array_equal(a[:39], b[:39])
        assert not np.allclose(a[39:], b[39:])
        if ev.kind == "foreign_aps":
            assert (a[39:] <= b[39:] + 1e-9).all()  # only adds interference
    res = run_scheme("ccrl", base.with_overrides(events=(EventConfig(step=40, kind="foreign_aps"),)))
    assert "post_event_qoe" in res.per_ap_mean


def test_unlearned_coordination_ablations_send_only_link_intents():
    for name in ("coord_all", "coord_random"):
        res = run_scheme(name, CFG, realizations=[0])
        assert res.audit["bytes_link_intent"][0] > 0
        assert res.audit["bytes_qoe_summary"][0] == 0 and res.audit["bytes_model_update"][0] == 0
