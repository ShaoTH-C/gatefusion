import numpy as np
import pytest

from gatefusion import Eskf, Lens, Noise, Rig, State, so3
from gatefusion.filter import G_W, transition


def rig():
    return Rig(
        Lens(290, 385, 317, 235, np.array([0.01, 0.1, -0.15, 0.06])),
        so3.exp(np.array([-1.2, 1.2, -1.2])) @ so3.exp(np.array([0.3, 0, 0.1])),
        np.array([0.08, 0.01, 0.03]),
        td=-0.011,
        tr=-0.0095,
    )


def rand_state(rng):
    return State(
        0.0,
        rng.normal(0, 2, 3),
        rng.normal(0, 8, 3),
        so3.exp(rng.normal(0, 1, 3)),
        rng.normal(0, 0.2, 3),
        rng.normal(0, 0.02, 3),
    )


def perturbed(x, dx):
    return State(x.t, x.p + dx[:3], x.v + dx[3:6], x.R @ so3.exp(dx[6:9]), x.ba + dx[9:12], x.bg + dx[12:15])


def err(a, b):
    """error state that takes filter a to filter b"""
    return np.r_[b.p - a.p, b.v - a.v, so3.log(a.R.T @ b.R), b.ba - a.ba, b.bg - a.bg]


def fd_F(x, samples, eps=1e-6):
    F = np.empty((15, 15))
    for i in range(15):
        d = np.zeros(15)
        d[i] = eps
        ks = []
        for s in (1, -1):
            kf = Eskf(rig())
            kf.reset(perturbed(x, s * d))
            for t, a, g in samples:
                kf.propagate(t, a, g)
            ks.append(kf)
        F[:, i] = err(ks[1], ks[0]) / (2 * eps)
    return F


@pytest.mark.parametrize("seed", range(5))
def test_F_one_sample(seed):
    rng = np.random.default_rng(seed)
    x = rand_state(rng)
    a, g, h = rng.normal(0, 15, 3), rng.normal(0, 4, 3), 0.002
    F = transition(x.R, a - x.ba, g - x.bg, h)
    assert np.abs(fd_F(x, [(h, a, g)]) - F).max() < 2e-5


def test_F_span_of_samples():
    rng = np.random.default_rng(7)
    x = rand_state(rng)
    samples = [(0.002 * (i + 1), rng.normal(0, 15, 3), rng.normal(0, 4, 3)) for i in range(4)]
    kf = Eskf(rig())
    kf.reset(x)
    for s in samples:
        kf.propagate(*s)
    F = transition(x.R, kf._am / 0.008, kf._wm / 0.008, 0.008)
    D = fd_F(x, samples) - F
    # mean values over the span: first order in the span length
    assert np.abs(D).max() < 0.03 * np.abs(F - np.eye(15)).max()


@pytest.mark.parametrize("seed", range(5))
def test_H_with_row_time(seed):
    rng = np.random.default_rng(seed)
    r = rig()
    x = rand_state(rng)
    gyr = rng.normal(0, 5, 3)
    Xc = np.c_[rng.uniform(-2, 2, (8, 2)), rng.uniform(1, 6, 8)]
    xyz = x.p + (Xc @ r.R_bc.T + r.t_bc) @ x.R.T
    rows = rng.uniform(0, 480, 8)

    def z(dx):
        kf = Eskf(r)
        kf.reset(perturbed(x, dx))
        kf.gyr = gyr
        return kf.predict_points(xyz, rows)

    H = z(np.zeros(15))[1]
    assert np.abs(H[:, :, 3:6]).max() > 0
    for i in range(9):
        d = np.zeros(15)
        d[i] = 1e-6
        assert np.allclose((z(d)[0] - z(-d)[0]) / 2e-6, H[:, :, i], rtol=1e-5, atol=1e-4)
    assert not H[:, :, 9:].any()


def test_constant_acceleration_constant_rate():
    a, w = np.array([1.5, -2.0, 0.7]), np.array([0.2, -0.4, 3.0])
    x = State(0.0, np.array([1.0, 2, 3]), np.array([4.0, -1, 0.5]), so3.exp(np.array([0.1, 0.2, 0.3])))
    kf = Eskf(rig())
    kf.reset(x)
    h = 0.001
    for i in range(2000):
        R = x.R @ so3.exp(w * i * h)
        kf.propagate((i + 1) * h, R.T @ (a - G_W), w)
    assert np.allclose(kf.p, x.p + x.v * 2 + a * 2, atol=1e-9)
    assert np.allclose(kf.v, x.v + a * 2, atol=1e-9)
    assert np.allclose(kf.R, x.R @ so3.exp(w * 2), atol=1e-9)
    P = kf.P
    assert np.allclose(P, P.T) and np.linalg.eigvalsh(P).min() > 0


def test_update_pulls_to_the_truth():
    rng = np.random.default_rng(3)
    r = rig()
    x = State(0.0, np.zeros(3), np.array([5.0, 0, 0]), np.eye(3))
    Xc = np.c_[rng.uniform(-1.5, 1.5, (12, 2)), rng.uniform(2, 6, 12)]
    xyz = (Xc @ r.R_bc.T + r.t_bc) @ x.R.T + x.p
    kf = Eskf(r, Noise(sp=0.2, spr=0, mount_sigma=0, map_sigma=0))
    kf.reset(x)
    uv = kf.predict_points(xyz, np.full(12, 240.0))[0]
    uv = kf.predict_points(xyz, uv[:, 1])[0]
    kf.reset(perturbed(x, np.r_[0.03, -0.02, 0.02, 0, 0, 0, 0.01, -0.01, 0.02, np.zeros(6)]))
    out = kf.update_points(-r.td, uv, xyz)
    assert out["n"] == 12 and len(out["weights"]) == 12
    assert np.linalg.norm(kf.p - x.p) < 0.01
    assert np.trace(kf.P[:3, :3]) < 3 * 0.02**2


def extended(seed):
    rng = np.random.default_rng(seed)
    r = rig()
    x = rand_state(rng)
    Xc = np.c_[rng.uniform(-2, 2, (8, 2)), rng.uniform(1, 6, 8)]
    xyz = x.p + (Xc @ r.R_bc.T + r.t_bc) @ x.R.T
    kf = Eskf(r, Noise(std_td=0.002, mount_sigma=0.004, map_sigma=0.03, report="schmidt"), n_gates=3)
    kf.reset(x)
    kf.gyr = rng.normal(0, 5, 3)
    return kf, xyz, rng.uniform(0, 480, 8), np.array([0, 0, 0, 0, 2, 2, 2, 2])


@pytest.mark.parametrize("seed", range(4))
def test_H_delay_mounting_and_gate_offsets(seed):
    kf, xyz, rows, gate = extended(seed)
    assert kf.n == 15 + 1 + 3 + 9
    H = kf.predict_points(xyz, rows, gate)[1]
    eps = 1e-6

    def fd(set_):
        out = []
        for s in (1, -1):
            set_(s * eps)
            out.append(kf.predict_points(xyz, rows, gate)[0])
        set_(0.0)
        return (out[0] - out[1]) / (2 * eps)

    def td(e):
        kf.dtd = e

    assert np.allclose(fd(td), H[:, :, kf.i_td], rtol=1e-5, atol=1e-2)
    for i in range(3):

        def ph(e, i=i):
            kf.phi = np.eye(3)[i] * e

        assert np.allclose(fd(ph), H[:, :, kf.i_m + i], rtol=1e-5, atol=1e-4)
    for g in range(3):
        for i in range(3):

            def of(e, g=g, i=i):
                kf.off = np.zeros((3, 3))
                kf.off[g, i] = e

            assert np.allclose(fd(of), H[:, :, kf.i_g + 3 * g + i], rtol=1e-5, atol=1e-4)
    assert not H[:4, :, kf.i_g + 6 :].any() and not H[:, :, kf.i_g + 3 : kf.i_g + 6].any()


def test_zero_priors_are_the_plain_filter():
    kf, xyz, rows, gate = extended(0)
    x = kf.state
    a = Eskf(kf.rig, Noise.reference())
    a.reset(x)
    a.gyr = kf.gyr
    b = Eskf(kf.rig, Noise(std_td=0, mount_sigma=0, map_sigma=0, est_mount=True, est_map=True), n_gates=3)
    b.reset(x)
    b.gyr = kf.gyr
    uv = a.predict_points(xyz, rows)[0] + 1.0
    for f in (a, b):
        f.propagate(0.004, np.array([1.0, 2, 9]), kf.gyr)
        f.update_points(0.004 - f.rig.td, uv, xyz, gate=gate)
    assert b.n == 15 and np.array_equal(a.p, b.p) and np.array_equal(a.P, b.P) and np.array_equal(a.R, b.R)


def test_considered_parameters_shape_the_covariance_and_stay_put():
    kf, xyz, rows, gate = extended(1)
    x = kf.state
    plain = Eskf(kf.rig, Noise.reference())
    plain.reset(x)
    plain.gyr = kf.gyr
    con = Eskf(kf.rig, Noise(mount_sigma=0.004, map_sigma=0.03, report="schmidt"), n_gates=3)
    con.reset(x)
    plain.gyr = con.gyr = np.zeros(3)
    uv = plain.predict_points(xyz, rows)[0]
    for _ in range(30):
        for f in (plain, con):
            f.update_points(f.t - f.rig.td, uv, xyz, gate=gate)
    assert not con.phi.any() and not con.off.any()
    assert np.allclose(con.P[con.i_m :, con.i_m :], np.diag(np.r_[np.full(3, 0.004**2), np.full(9, 0.03**2)]))
    assert np.abs(con.P[:3, con.i_g :]).max() > 0
    # thirty looks at the same gates cannot beat the offset of the gates
    assert np.trace(con.P[:3, :3]) > 4 * np.trace(plain.P[:3, :3])
    assert np.sqrt(np.trace(con.P[:3, :3])) > 0.015


def test_estimated_delay_moves_towards_the_truth():
    rng = np.random.default_rng(5)
    r = rig()
    x = State(0.0, np.zeros(3), np.array([12.0, 0, 0]), np.eye(3))
    Xc = np.c_[rng.uniform(-1.5, 1.5, (12, 2)), rng.uniform(2, 6, 12)]
    xyz = (Xc @ r.R_bc.T + r.t_bc) @ x.R.T + x.p
    kf = Eskf(r, Noise(sp=0.2, spr=0, huber=1e3, std_td=0.002, mount_sigma=0, map_sigma=0))
    x.P = np.diag(np.r_[np.full(3, 1e-4), np.full(3, 1e-3), np.full(3, 1e-4), np.full(6, 1e-3)] ** 2)
    kf.reset(x)
    kf.dtd = 0.0015
    uv = kf.predict_points(xyz, np.full(12, 240.0))[0]
    uv = kf.predict_points(xyz, uv[:, 1])[0]
    kf.dtd = 0.0
    kf.update_points(-r.td, uv, xyz)
    assert abs(kf.dtd - 0.0015) < 0.0005 and abs(kf.td - (r.td + kf.dtd)) < 1e-12


def test_reported_covariance_rides_on_the_plain_gains():
    kf, xyz, rows, gate = extended(2)
    x = kf.state
    plain = Eskf(kf.rig, Noise.reference())
    plain.reset(x)
    rep = Eskf(kf.rig, Noise(mount_sigma=0.004, map_sigma=0.03), n_gates=3)
    rep.reset(x)
    con = Eskf(kf.rig, Noise(mount_sigma=0.004, map_sigma=0.03, report="schmidt"), n_gates=3)
    con.reset(x)
    assert rep.shadow and rep.n == 15 and rep.ns == 27 and not con.shadow and con.n == 27
    uv = plain.predict_points(xyz, rows)[0] + 1.0
    acc = np.array([1.0, 2, 9])
    for k in range(20):
        for f in (plain, rep, con):
            f.propagate(0.008 * (k + 1), acc, np.array([0.3, -0.2, 0.5]))
            f.update_points(f.t - f.rig.td, uv, xyz, gate=gate)
    assert np.array_equal(plain.p, rep.p) and np.array_equal(plain.R, rep.R) and np.array_equal(plain.P, rep.P)
    S = rep.cov
    assert S.shape == (27, 27) and np.allclose(
        S[15:, 15:], np.diag(np.r_[np.full(3, 0.004**2), np.full(9, 0.03**2)])
    )
    assert np.linalg.eigvalsh(S).min() > -1e-12
    # larger than the plain filter believes, and larger than the best filter for this model would have
    assert np.trace(rep.state.P[:3, :3]) > 1.5 * np.trace(plain.state.P[:3, :3])
    assert np.trace(rep.state.P[:3, :3]) > 0.999 * np.trace(con.state.P[:3, :3])
    H = rep.predict_points(xyz, rows, gate, reported=True)[1]
    assert H.shape == (8, 2, 27) and np.array_equal(H[:, :, :15], rep.predict_points(xyz, rows, gate)[1])
