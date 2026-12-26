import numpy as np

import gatefusion as gf
from gatefusion.match import Options, associate, gate_orders
from gatefusion.synth import Truth, demo_course


def view(k=300):
    rig, gates, ref = demo_course(T=3.0)
    tru = Truth(ref, rig)
    cam_t = np.array([tru.t[k]])
    dets = tru.detections(gates, cam_t)[0]
    p, v, R = tru.pose(cam_t + rig.td)
    kf = gf.Eskf(rig)
    kf.reset(gf.State(cam_t[0] + rig.td, p[0], v[0], R[0]))
    kf.gyr = tru.w[k]
    return rig, gates, dets, kf, cam_t[0]


def truth_of(gates, xyz):
    flat = gates.reshape(-1, 3)
    return [int(np.argmin(np.linalg.norm(flat - x, axis=1))) // 4 for x in xyz]


def test_orders_are_the_two_sides():
    _, gates, _ = demo_course()
    o = gate_orders(gates)
    assert o.shape == (len(gates), 2, 4)
    for m, g in zip(o, gates):
        assert g[m[0, 0], 2] > g[m[0, 3], 2] and sorted(m[0]) == [0, 1, 2, 3]
        assert list(m[1]) == [m[0][1], m[0][0], m[0][3], m[0][2]]


def test_both_rules_find_the_gates():
    for rule in ("pixel", "maha"):
        rig, gates, dets, kf, t = view()
        assert len(dets) >= 2
        uv, xyz, info = associate(dets, gates, kf, t, 0.0, Options(assoc=rule))
        assert info["matched"] == len(dets)
        assert np.abs(kf.predict_points(xyz, uv[:, 1])[0] - uv).max() < 0.5


def test_a_decoy_far_from_every_gate_is_refused():
    for rule in ("pixel", "maha"):
        rig, gates, dets, kf, t = view()
        d = dets[0]
        shifted = gf.GateObs(d.uv + [230, 160], d.vis)
        uv, xyz, info = associate([shifted], gates, kf, t, 0.0, Options(assoc=rule, r0=40))
        assert info["matched"] == 0 and len(uv) == 0


def test_floor_grows_with_the_gap():
    rig, gates, dets, kf, t = view()
    d = dets[0]
    off = gf.GateObs(d.uv + [60, 0], d.vis)
    opt = Options(assoc="pixel", r0=40, grow=150)
    assert associate([off], gates, kf, t, 0.0, opt)[2]["matched"] == 0
    assert associate([off], gates, kf, t, 1.0, opt)[2]["matched"] == 1


def test_mahalanobis_opens_with_the_covariance():
    rig, gates, dets, kf, t = view()
    d = max(dets, key=lambda d: d.vis.sum())
    off = gf.GateObs(d.uv + [45, 0], d.vis)
    opt = Options(assoc="maha")
    assert associate([off], gates, kf, t, 0.0, opt)[2]["matched"] == 0
    x = kf.state
    x.P = x.P.copy()
    x.P[:3, :3] += np.eye(3) * 0.15**2
    x.P[6:9, 6:9] += np.eye(3) * 0.05**2
    g = kf.gyr
    kf.reset(x)
    kf.gyr = g
    uv, xyz, info = associate([off], gates, kf, t, 0.0, opt)
    assert info["matched"] == 1
    assert set(truth_of(gates, xyz)) == set(truth_of(gates, associate([d], gates, kf, t, 0.0, opt)[1]))


def test_hybrid_falls_back_only_when_told():
    rig, gates, dets, kf, t = view()
    d = max(dets, key=lambda d: d.vis.sum())
    off = gf.GateObs(d.uv + [45, 0], d.vis)
    opt = Options()
    assert opt.assoc == "hybrid" and opt.t_fallback == 0.3
    a = associate([off], gates, kf, t, 0.4, opt)[2]
    b = associate([off], gates, kf, t, 0.4, opt, fallback=True)[2]
    assert a["matched"] == 0 and not a["fallback"]
    assert b["matched"] == 1 and b["fallback"] and len(b["gate"]) == d.vis.sum()
    c = associate([d], gates, kf, t, 0.4, opt, fallback=True)[2]
    assert c["matched"] == 1 and not c["fallback"]


def test_gate_index_of_every_point():
    rig, gates, dets, kf, t = view()
    for rule in ("pixel", "maha"):
        uv, xyz, info = associate(dets, gates, kf, t, 0.0, Options(assoc=rule))
        assert list(info["gate"]) == truth_of(gates, xyz)
