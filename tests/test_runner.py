from types import SimpleNamespace

import numpy as np

import gatefusion as gf
from gatefusion.synth import Truth, demo_course, synth


def hand_track():
    K = 5
    t = np.arange(K) * 1.0
    ref = gf.Reference(
        t,
        np.zeros((K, 3)),
        np.tile([0, 0, 0, 1.0], (K, 1)),
        np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0], [5, 0, 0], [0, 0, 0.0]]),
    )
    p = np.array([[0.3, 0, 0], [0, 0.4, 0], [0, 0, 0], [0, 0, 0.1], [0, 0, 0]])
    R = np.tile(np.eye(3), (K, 1, 1))
    R[2] = gf.so3.exp(np.array([0, 0, np.radians(10)]))
    tr = gf.Track(
        t,
        p,
        ref.v + [0, 0, 0.2],
        R,
        np.zeros((K, 3)),
        np.zeros((K, 3)),
        np.tile(np.eye(15), (K, 1, 1)),
        np.ones(K, int),
        np.arange(K),
    )
    return tr, ref, gf.Rig(gf.Lens(300, 300, 320, 240), np.eye(3), np.zeros(3))


def test_score_by_hand():
    tr, ref, rig = hand_track()
    s = gf.score(tr, ref, rig)
    assert (
        np.isclose(s["pos"], np.sqrt((0.09 + 0.16 + 0.01) / 5))
        and np.isclose(s["vel"], 0.2)
        and np.isclose(s["rot_deg"], np.sqrt(100 / 5))
    )
    assert (
        s["n"] == 5
        and s["n_fast"] == 2
        and np.isclose(s["pos_fast"], np.sqrt(0.01 / 2))
        and np.isclose(s["pos_max"], 0.4)
    )
    w = gf.score(tr, ref, rig, window=(0.5, 2.5))
    assert w["n"] == 2 and np.isclose(w["pos"], np.sqrt(0.16 / 2))


def test_score_uses_the_body_rotation_of_the_rig():
    tr, ref, rig = hand_track()
    rig.R_rb = gf.so3.exp(np.array([0.1, 0, 0]))
    tr.R = tr.R @ rig.R_rb
    assert np.isclose(gf.score(tr, ref, rig)["rot_deg"], np.sqrt(100 / 5))


def test_race_window():
    _, ref, _ = hand_track()
    ref.v[1] = [2.5, 0, 0]
    assert gf.race_window(SimpleNamespace(ref=ref)) == (1.0, 3.0)


def test_rows_start_after_the_start_state():
    rig, gates, ref = demo_course(T=2.0)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(
        ref, rig, gates, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), seed=0, truth=tru
    )
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    dets[10] = None
    tr = gf.run(imu, rig, x0, cam_t=cam_t, detections=dets, gates=gates)
    assert np.isclose(x0.t, cam_t[0] + 0.02)
    assert (tr.t > x0.t).all() and np.allclose(tr.t, cam_t[tr.frame] + rig.td)
    assert tr.n_used[list(tr.frame).index(10)] == 0
    assert tr.P.shape == (len(tr.t), 15, 15) and tr.health["updated"] == np.count_nonzero(tr.n_used)


def test_run_points_with_known_points():
    rig, gates, ref = demo_course(T=4.0)
    tru = Truth(ref, rig)
    nz = gf.Noise(sa=0.05, sg=0.002, sba=0.01, sbg=1e-4, sp=0.5, spr=0, huber=3, mount_sigma=0, map_sigma=0)
    imu, cam_t, dets = synth(ref, rig, gates, noise=nz, seed=2, truth=tru)
    kf = gf.Eskf(rig)
    points = []
    # ids stand in for association: the pairs are made at the true pose
    for t, row in zip(cam_t, dets):
        p, v, R = tru.pose(np.array([t + rig.td]))
        kf.reset(gf.State(t + rig.td, p[0], v[0], R[0]))
        kf.gyr = tru.w[min(np.searchsorted(tru.t, t + rig.td), len(tru.w) - 1)]
        uv, xyz, _ = gf.associate(row, gates, kf, t, 0.0)
        points.append(gf.PointObs(t, uv, xyz, 0.5))
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    tr = gf.run_points(imu, rig, x0, points, noise=nz)
    s = gf.score(tr, tru.reference(), rig)
    assert tr.health["updated"] > 0.8 * len(tr.t) and s["pos"] < 0.03 and s["rot_deg"] < 0.5


def test_track_carries_the_update_record():
    rig, gates, ref = demo_course(T=2.0)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(
        ref, rig, gates, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), seed=0, truth=tru
    )
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    tr = gf.run(
        imu,
        rig,
        x0,
        cam_t=cam_t,
        detections=dets,
        gates=gates,
        noise=gf.Noise(sp=0.5, std_td=0.002, mount_sigma=0, map_sigma=0),
    )
    K = len(tr.t)
    assert tr.nis.shape == tr.innov_rms.shape == tr.seen.shape == tr.matched.shape == tr.td.shape == (K,)
    assert (tr.matched <= tr.seen).all() and (tr.matched[tr.n_used > 0] > 0).all()
    assert np.isnan(tr.nis[tr.n_used == 0]).all() and np.nanmedian(tr.innov_rms) < 2
    assert abs(tr.td[-1] - rig.td) < 0.002 and tr.health["fallback_images"] == 0
    assert gf.score(tr, tru.reference(), rig, ref_dt=0.0)["pos"] == gf.score(tr, tru.reference(), rig)["pos"]


def test_report_mode_keeps_the_plain_track():
    rig, gates, ref = demo_course(T=3.0)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(ref, rig, gates, noise=gf.Noise(sp=0.5), seed=3, truth=tru)
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    kw = dict(cam_t=cam_t, detections=dets, gates=gates)
    plain = gf.run(imu, rig, x0, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), **kw)
    rep = gf.run(
        imu,
        rig,
        x0,
        noise=gf.Noise(sp=0.5, mount_sigma=0.004, map_sigma=0.03),
        options=gf.Options(honest_bound=False),
        **kw,
    )
    for f in ("p", "v", "R", "ba", "bg", "n_used"):
        assert np.array_equal(getattr(plain, f), getattr(rep, f)), f

    def sig(t):
        return np.sqrt(np.trace(t.P[:, :3, :3], axis1=1, axis2=2))

    assert (sig(rep)[50:] > 1.5 * sig(plain)[50:]).all()
    hon = gf.run(
        imu,
        rig,
        x0,
        noise=gf.Noise(sp=0.5, mount_sigma=0.004, map_sigma=0.03),
        options=gf.Options(honest_bound=True),
        **kw,
    )
    assert np.abs(hon.p - plain.p).max() < 0.01


def test_map_error_by_track():
    from gatefusion.data import tii

    assert (
        tii.noise("flight-17a-trackRATM") == gf.Noise(map_sigma=0.03)
        and tii.noise("flight-05a-ellipse") == gf.Noise()
    )


def test_detections_from_a_function():
    rig, gates, ref = demo_course(T=2.0)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(
        ref, rig, gates, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), seed=3, truth=tru
    )
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    seen = []
    a = gf.run(imu, rig, x0, cam_t=cam_t, detections=dets, gates=gates)
    b = gf.run(
        imu,
        rig,
        x0,
        cam_t=cam_t,
        detections=lambda k, kf, gap: seen.append((k, kf.t, gap)) or dets[k],
        gates=gates,
    )
    assert np.array_equal(a.p, b.p) and np.array_equal(a.P, b.P) and len(seen) == len(a.t)
    assert all(np.isclose(t, cam_t[k] + rig.td) and gap >= 0 for k, t, gap in seen)
