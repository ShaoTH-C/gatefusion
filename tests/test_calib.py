import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gatefusion import calib, so3
from gatefusion.camera import Lens
from gatefusion.data.tii import Flight
from gatefusion.structs import GateObs, Imu, ImuModel, Reference, Rig

G = np.array([0, 0, -9.81])
D = 1e-3
CLOCK = 0.004


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def second(f, t):
    return (f(t + D) - 2 * f(t) + f(t - D)) / D**2


def race(t):
    s = 1.2 * t + 0.4 * np.sin(0.9 * t)
    return np.stack([6 * np.cos(s), 4 * np.sin(s), 1.4 + 0.4 * np.sin(2.3 * t)], -1)


def slow(t):
    return np.stack([6 * np.cos(0.35 * t), 4 * np.sin(0.35 * t), 1.4 + 0.4 * np.sin(1.3 * t)], -1)


def attitude(pos, tilt):
    """thrust near z, nose along the velocity; tilt (rad) puts some of the force on x and y, as drag does"""

    def f(t):
        z = unit(second(pos, t) - G)
        y = unit(np.cross(z, pos(t + D) - pos(t - D)))
        w = tilt * np.stack([np.sin(3.1 * t), np.sin(2.3 * t + 1), 0 * t], -1)
        return np.stack([np.cross(y, z), y, z], -1) @ Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(
            w.shape + (3,)
        )

    return f


def truth():
    a = np.radians(20)
    R_rc = np.array([[0, np.sin(a), np.cos(a)], [-1, 0, 0], [0, -np.cos(a), np.sin(a)]])
    R_rb = so3.exp([0.01, -0.02, 0.015])
    imu = ImuModel(
        np.array([[1.04, -0.02, 0.01], [0.015, 0.97, 0], [0.03, -0.01, 1.02]]),
        np.array([0.3, -0.2, 0.5]),
        0.018,
        np.array([0.02, -0.015, 0.03]),
    )
    return Rig(
        Lens(290, 387, 318, 238, np.array([0.045, -0.01, 0.005, -0.003])),
        R_rb.T @ R_rc,
        R_rb.T @ [0.06, 0.01, 0.04],
        -0.0105,
        -0.0095,
        imu,
        R_rb,
    )


def gate_map():
    """gate corners in shuffled order, and the same gates as (centre, right, up) half vectors"""
    rng = np.random.default_rng(1)
    frames = []
    for s in np.arange(4) * np.pi / 2 + 0.3:
        n = unit(np.array([-6 * np.sin(s), 4 * np.cos(s), 0]))
        frames.append(
            (
                np.array([6 * np.cos(s), 4 * np.sin(s), 1.5]),
                0.76 * np.cross(n, [0, 0, 1]),
                np.array([0, 0, 0.76]),
                n,
            )
        )
    corners = [np.array([c - r + u, c + r + u, c + r - u, c - r - u])[rng.permutation(4)] for c, r, u, n in frames]
    return np.array(corners), frames


def fly(
    rig, pos=race, tilt=0.25, T=20.0, px=0.5, acc=0.4, seed=0, skew=0.0, clock=CLOCK, name="synthetic", jitter=0.0
):
    """clock: the reference is stamped this much late. skew: its position is stamped this much later than its attitude. jitter: its noise, m"""
    rng = np.random.default_rng(seed)
    att = attitude(pos, tilt)
    R_rb, m = rig.R_rb, rig.imu

    def body(t):
        return att(t) @ R_rb

    ti = np.arange(0, T, 0.002)
    w = Rotation.from_matrix(np.swapaxes(body(ti - D), 1, 2) @ body(ti + D)).as_rotvec() / (2 * D)
    tf = ti - m.lag
    f = np.einsum("nji,nj->ni", body(tf), second(lambda t: pos(t) + body(t) @ m.lever, tf) - G)
    raw = np.linalg.solve(m.S, (f - m.b0).T).T
    imu = Imu(ti, raw + rng.normal(0, acc, raw.shape), w + rng.normal(0, 0.02, w.shape) + [0.01, -0.02, 0.005])
    tr = np.arange(0, T, 1 / 275)
    tp = tr - clock - skew
    ref = Reference(
        tr, pos(tp), Rotation.from_matrix(att(tr - clock)).as_quat(), (pos(tp + D) - pos(tp - D)) / (2 * D)
    )

    corners, frames = gate_map()
    tc = np.arange(0.1, T - 0.1, 1 / 120)
    labels = [[] for _ in tc]
    for c, r, u, n in frames:
        side = np.where((pos(tc) - c) @ n < 0, 1.0, -1.0)[:, None]
        X = np.stack([c - side * r + u, c + side * r + u, c + side * r - u, c - side * r - u], 1)
        v = np.full((len(tc), 4), 240.0)
        for _ in range(8):
            t = tc[:, None] + rig.td + rig.tr * (v / 480 - 0.5)
            Xc = (np.einsum("ncji,ncj->nci", body(t), X - pos(t)) - rig.t_bc) @ rig.R_bc
            uv = rig.lens.project(Xc.reshape(-1, 3)).reshape(-1, 4, 2)
            v = np.clip(uv[..., 1], 0, 480)
        vis = (Xc[..., 2] > 0.1) & (uv > 0).all(-1) & (uv < [640, 480]).all(-1)
        for k in np.flatnonzero(vis.sum(1) >= 2):
            labels[k].append(GateObs(np.where(vis[k][:, None], uv[k] + rng.normal(0, px, (4, 2)), 0), vis[k]))
    ref.p = ref.p + rng.normal(0, jitter, ref.p.shape)
    return Flight(name, 0, imu, tc, [str(k) for k in range(len(tc))], corners, ref, labels)


def wrong(rig, deg, axis):
    lens = rig.lens
    R = rig.R_rb @ rig.R_bc @ so3.exp(np.radians(deg) * unit(np.array(axis, float)))
    return Rig(Lens(lens.fx * 1.02, lens.fy * 0.98, lens.cx + 6, lens.cy - 8), R, np.array([0.09, 0.02, 0.06]))


def angle(A, B):
    return np.degrees(np.linalg.norm(so3.log(A.T @ B)))


# one sigma of the mounting about the camera axes in deg after 20 s of the race, with lens, position and timing free:
# .5 px on 1600 corners leaves .033 .047 .009 (normal matrix at the truth), .02 rad/s of gyro noise .015 (40 draws)
MOUNT = np.hypot([0.033, 0.047, 0.009], 0.015)


def mounting_error(got, true):
    return np.abs(np.degrees(so3.log(true.R_bc.T @ got.R_bc)))


@pytest.fixture(scope="module")
def flown():
    rig = truth()
    return rig, fly(rig)


@pytest.mark.parametrize("deg, axis", [(0, [1, 0, 0]), (40, [1, 0, 0]), (40, [-1, 1, 1]), (170, [0, 0, 1])])
def test_camera_from_a_wrong_mounting(flown, deg, axis):
    rig, flight = flown
    got, rep = calib.calibrate_with_reference(flight, wrong(rig, deg, axis), lever=True)
    assert rep["start_votes"] > 0.8 and rep["corners"] == rep["corners_labelled"]
    assert abs(got.td - rig.td) < 3e-4 and abs(got.tr - rig.tr) < 4e-4
    assert (mounting_error(got, rig) < 3 * MOUNT).all() and angle(got.R_rb, rig.R_rb) < 0.1
    assert np.abs(got.t_bc - rig.t_bc).max() < 0.01
    assert 0.3 < rep["px_median"] < 0.9
    ray = np.array([[x, y, 1.0] for x in (-0.9, 0, 0.9) for y in (-0.5, 0, 0.5)])
    assert np.abs(got.lens.project(ray) - rig.lens.project(ray)).max() < 1.5


def test_accelerometer(flown):
    rig, flight = flown
    got, rep = calib.calibrate_with_reference(flight, wrong(rig, 0, [1, 0, 0]), lever=True, prior=None)
    assert abs(rep["clock_offset"][0] + CLOCK) < 3e-4
    assert abs(got.imu.lag - rig.imu.lag) < 1e-3
    assert np.abs(got.imu.S - rig.imu.S).max() < 0.015
    assert np.abs(got.imu.b0 - rig.imu.b0).max() < 0.1
    assert np.abs(got.imu.lever - rig.imu.lever).max() < 0.006
    without, r0 = calib.calibrate_with_reference(flight, wrong(rig, 0, [1, 0, 0]), prior=None)
    assert not without.imu.lever.any() and r0["acc_rms"] > 1.1 * rep["acc_rms"]


def test_position_and_attitude_of_the_reference_stamped_apart():
    rig = truth()
    flight = fly(rig, skew=-0.004)
    got, rep = calib.calibrate_with_reference(flight, wrong(rig, 0, [1, 0, 0]), lever=True)
    assert abs(rep["skew"] + 0.004) < 3e-4
    assert abs(got.td - rig.td) < 3e-4 and abs(got.imu.lag - rig.imu.lag) < 1e-3


def test_two_flights_with_their_own_clock_and_reference_body():
    rig = truth()
    turned = truth()
    turned.R_rb = so3.exp([0, 0, 0.03]) @ rig.R_rb
    flights = [
        fly(rig, T=10.0, seed=1, name="flight-01a-ellipse"),
        fly(turned, T=10.0, seed=2, clock=0.012, name="flight-02a-ellipse"),
    ]
    got, rep = calib.calibrate_with_reference(flights, wrong(rig, 0, [1, 0, 0]), lever=True)
    assert np.allclose(rep["clock_offset"], [-CLOCK, -0.012], atol=4e-4)
    assert rep["corners"] == rep["corners_labelled"] and got.source == "flight-01a-ellipse+flight-02a-ellipse"
    assert abs(got.td - rig.td) < 4e-4 and abs(got.tr - rig.tr) < 5e-4 and abs(got.imu.lag - rig.imu.lag) < 1e-3
    assert (mounting_error(got, rig) < 3 * MOUNT).all() and np.abs(got.imu.S - rig.imu.S).max() < 0.03


def test_standard_errors_cover_the_truth():
    rig = truth()
    z = []
    for seed in range(4):
        got, rep = calib.calibrate_with_reference(
            fly(rig, T=12.0, px=1.0, seed=seed), wrong(rig, 0, [1, 0, 0]), lever=True, prior=None
        )
        z += [
            (rep["clock_offset"][0] + CLOCK) / rep["clock_se"][0],
            (got.td - rig.td) / rep["td_se"],
            (got.tr - rig.tr) / rep["tr_se"],
            (got.imu.lag - rig.imu.lag) / rep["lag_se"],
        ]
    assert np.abs(z).max() < 5 and np.sqrt(np.mean(np.square(z))) < 2.5


def test_prior_holds_what_a_slow_flight_does_not_show():
    rig = truth()
    flight = fly(rig, slow, tilt=0.03, acc=0.05, jitter=0.004)
    free, rep = calib.calibrate_with_reference(flight, wrong(rig, 0, [1, 0, 0]), prior=None)
    held, _ = calib.calibrate_with_reference(flight, wrong(rig, 0, [1, 0, 0]))
    se, prior = np.array(rep["S_se"]), calib.PRIOR[0]

    def err(r):
        return np.abs(r.imu.S - rig.imu.S)

    assert se.max() > prior and (err(free) < 4 * se).all()
    assert (err(held) < 3 * (se**-2 + prior**-2) ** -0.5).all() and err(held).max() < err(free).max()


@pytest.mark.xfail(
    strict=True,
    reason="the noisy reading is the regressor: the share of noise in it is missing from the scale, and S_se does not show it",
)
def test_slow_flight_with_a_noisy_accelerometer():
    rig = truth()
    got, rep = calib.calibrate_with_reference(fly(rig, slow, tilt=0.03, acc=1.5), wrong(rig, 0, [1, 0, 0]))
    assert np.abs(got.imu.S - rig.imu.S).max() < 0.08


def test_row_time_can_be_fixed(flown):
    rig, flight = flown
    got, rep = calib.calibrate_with_reference(flight, wrong(rig, 40, [0, 1, 0]), tr=-0.007)
    assert got.tr == -0.007 and rep["tr_se"] == 0


def test_fisheye_follows_the_pinhole_model():
    dist = [-0.28, 0.11, 0, 0, -0.024]
    lens = calib.fisheye_from_pinhole([[290, 0, 317], [0, 387, 242], [0, 0, 1]], dist)
    r = np.tan(np.radians(np.linspace(1, 45, 20)))
    u = 317 + 290 * r * (1 + dist[0] * r**2 + dist[1] * r**4 + dist[4] * r**6)
    assert np.abs(lens.project(np.stack([r, 0 * r, 1 + 0 * r], 1))[:, 0] - u).max() < 1


def test_calibration_rejects_empty_labels(flown):
    from dataclasses import replace

    rig, flight = flown
    empty = replace(flight, labels=[[] for _ in flight.cam_t])
    with pytest.raises(ValueError, match="two visible corners"):
        calib.calibrate_with_reference(empty, rig)
