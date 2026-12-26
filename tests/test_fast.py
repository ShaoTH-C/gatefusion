from types import SimpleNamespace

import numpy as np
import pytest

import gatefusion as gf
from gatefusion import filter as flt
from gatefusion.synth import Truth, demo_course, synth

pytest.importorskip("numba")


def both(monkeypatch, noise, T=3.0):
    rig, gates, ref = demo_course(T=T)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(
        ref, rig, gates, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), seed=1, truth=tru
    )
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    out = []
    for fast in (False, True):
        monkeypatch.setattr(flt, "FAST", fast)
        out.append(gf.run(imu, rig, x0, cam_t=cam_t, detections=dets, gates=gates, noise=noise))
    return out


@pytest.mark.parametrize(
    "noise",
    [gf.Noise(), gf.Noise.reference(), gf.Noise.consistent(), gf.Noise(std_td=0.002), gf.Noise(ka=0.01, cf=2.0)],
    ids=["default", "reference", "schmidt", "delay state", "ka cf"],
)
def test_compiled_path_gives_the_numpy_track(monkeypatch, noise):
    a, b = both(monkeypatch, noise)
    assert a.health["updated"] > 100 and a.health == b.health
    for k in ("t", "p", "v", "R", "ba", "bg", "P", "nis", "innov_rms"):
        assert np.allclose(getattr(a, k), getattr(b, k), rtol=0, atol=1e-9, equal_nan=True), k
    assert (a.n_used == b.n_used).all()


def test_compiled_update_with_known_points(monkeypatch):
    rig, gates, ref = demo_course(T=2.0)
    tru = Truth(ref, rig)
    imu, cam_t, dets = synth(
        ref, rig, gates, noise=gf.Noise(sp=0.5, mount_sigma=0, map_sigma=0), seed=2, truth=tru
    )
    x0 = gf.start_state(SimpleNamespace(ref=tru.reference(), cam_t=cam_t), rig)
    pts = gates.reshape(-1, 3)
    out = []
    for fast in (False, True):
        monkeypatch.setattr(flt, "FAST", fast)
        kf = gf.Eskf(rig, n_gates=len(gates))
        kf.reset(x0)
        kf.predict_to(x0.t + 0.01)
        z, _ = kf.predict_points(pts, np.full(len(pts), 240.0))
        ok = (z[:, 0] > 0) & (z[:, 0] < 640) & (z[:, 1] > 0) & (z[:, 1] < 480)
        assert ok.sum() >= 4
        info = kf.update_points(kf.t - rig.td, z[ok] + [1.5, -1.0], pts[ok], gate=np.arange(len(pts))[ok] // 4)
        out.append((kf.p, kf.R, kf.bg, kf.cov, info["nis"], info["weights"]))
    for x, y in zip(*out):
        assert np.allclose(x, y, rtol=0, atol=1e-10)
