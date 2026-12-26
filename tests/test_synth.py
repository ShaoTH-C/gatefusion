from types import SimpleNamespace

import numpy as np
import pytest

import gatefusion as gf
from gatefusion import consistency as cs
from gatefusion.synth import Truth, demo_course, synth

QUIET = gf.Noise(
    sa=1e-4, sg=1e-5, sba=1e-5, sbg=1e-6, ka=0, sp=0.05, spr=0, cf=1, huber=1e3, mount_sigma=0, map_sigma=0
)


def start(tru, rig, cam_t):
    return gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)


def test_truth_is_what_the_imu_describes():
    rig, gates, ref = demo_course(T=4.0)
    rig.imu = gf.ImuModel(np.diag([1.02, 0.97, 1.01]), np.array([0.2, -0.1, 0.3]), 0.016)
    tru = Truth(ref, rig)
    imu = gf.correct(tru.imu(), rig.imu)
    kf = gf.Eskf(rig)
    # sample i ends at tru.t[i + 1]; the first samples lack their lagged neighbours
    kf.reset(gf.State(tru.t[20], tru.p[20], tru.v[20], tru.R[20]))
    for i in range(20, 1500):
        kf.propagate(imu.t[i], imu.acc[i], imu.gyr[i])
    assert np.linalg.norm(kf.p - tru.p[1500]) < 2e-3
    assert np.abs(tru.p - ref.at(tru.t)[0]).max() < 0.05


def test_no_noise_follows_to_millimetres():
    rig, gates, ref = demo_course()
    tru = Truth(ref, rig)
    zero = gf.Noise(sa=0, sg=0, sba=0, sbg=0, sp=0, mount_sigma=0, map_sigma=0)
    imu, cam_t, dets = synth(ref, rig, gates, noise=zero, seed=0, truth=tru)
    assert sum(len(d) for d in dets) > len(cam_t)
    tr = gf.run(imu, rig, start(tru, rig, cam_t), cam_t=cam_t, detections=dets, gates=gates, noise=QUIET)
    s = gf.score(tr, tru.reference(), rig)
    assert tr.health["updated"] > 0.8 * len(tr.t)
    assert s["pos_max"] < 0.003 and s["rot_deg"] < 0.05


def test_noise_shows_up_and_is_covered():
    rig, gates, ref = demo_course()
    tru = Truth(ref, rig)
    nz = gf.Noise(
        sa=0.05, sg=0.002, sba=0.01, sbg=1e-4, ka=0, sp=1.0, spr=0, cf=1, huber=3, mount_sigma=0, map_sigma=0
    )
    imu, cam_t, dets = synth(ref, rig, gates, noise=nz, seed=1, truth=tru)
    tr = gf.run(imu, rig, start(tru, rig, cam_t), cam_t=cam_t, detections=dets, gates=gates, noise=nz)
    n = cs.nees(tr, tru.reference(), rig)
    assert 0.001 < gf.score(tr, tru.reference(), rig)["pos"] < 0.05
    assert n["cov_pos"] > 0.95


@pytest.mark.slow
def test_constant_rig_and_map_errors_need_the_consider_filter():
    from scipy.stats import chi2

    from gatefusion import so3

    rig, gates, ref = demo_course(T=12.0)
    tru = Truth(ref, rig)
    base = dict(sa=0.05, sg=0.002, sba=0.01, sbg=1e-4, ka=0, sp=1.0, spr=0, cf=1, huber=3, std_td=0)
    plain, con = (
        gf.Noise(**base, mount_sigma=0, map_sigma=0),
        gf.Noise(**base, mount_sigma=0.004, map_sigma=0.03, report="schmidt"),
    )
    rep = gf.Noise(**base, mount_sigma=0.004, map_sigma=0.03, report="consider")
    cam_t = np.arange(tru.t[0] + 0.02, tru.t[-1] - 0.02, 1 / 120)
    N, acc = 20, {"plain": [], "consider": [], "reported": []}
    for seed in range(N):
        rng = np.random.default_rng(100 + seed)
        off = gf.Rig(
            rig.lens, rig.R_bc @ so3.exp(rng.normal(0, 0.004, 3)), rig.t_bc, rig.td, rig.tr, rig.imu, rig.R_rb
        )
        moved = gates + rng.normal(0, 0.03, (len(gates), 1, 3))
        imu = synth(ref, rig, gates, noise=plain, seed=seed, truth=tru)[0]
        dets = [
            [gf.GateObs(d.uv + rng.normal(0, 1.0, (4, 2)), d.vis) for d in row]
            for row in tru.detections(moved, cam_t, rig=off)
        ]
        x0 = start(tru, rig, cam_t)
        opt = gf.Options(honest_bound=False)
        kept = {}
        for tag, nz in (("plain", plain), ("consider", con), ("reported", rep)):
            kept[tag] = tr = gf.run(imu, rig, x0, cam_t=cam_t, detections=dets, gates=gates, noise=nz, options=opt)
            acc[tag].append(cs.nees(tr, tru.reference(), rig)["nees_pos"])
        assert np.array_equal(kept["plain"].p, kept["reported"].p)
    lo, hi = chi2.ppf([0.025, 0.975], 3 * N) / N
    m = {k: float(np.mean(v, 0)[240:].mean()) for k, v in acc.items()}
    print(
        "mean position NEES over %d seeds: plain %.1f, schmidt %.2f, plain gains with the reported covariance %.2f, bounds %.2f to %.2f"
        % (N, m["plain"], m["consider"], m["reported"], lo, hi)
    )
    assert m["plain"] > hi and lo < m["consider"] < hi and lo < m["reported"] < hi
