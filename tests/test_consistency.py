import numpy as np

from gatefusion import Lens, Reference, Rig, Track
from gatefusion import consistency as cs


def track(n_used, err=0.1, sig=0.1):
    K = len(n_used)
    t = np.arange(K) * 0.1
    P = np.tile(np.eye(15) * sig**2, (K, 1, 1))
    p = np.zeros((K, 3))
    p[:, 0] = err
    tr = Track(
        t,
        p,
        np.zeros((K, 3)),
        np.tile(np.eye(3), (K, 1, 1)),
        np.zeros((K, 3)),
        np.zeros((K, 3)),
        P,
        np.array(n_used),
        np.arange(K),
    )
    ref = Reference(t, np.zeros((K, 3)), np.tile([0, 0, 0, 1.0], (K, 1)), np.zeros((K, 3)))
    return tr, ref, Rig(Lens(300, 300, 320, 240), np.eye(3), np.zeros(3))


def test_nees_of_a_one_sigma_error():
    tr, ref, rig = track([4] * 10)
    n = cs.nees(tr, ref, rig)
    assert np.allclose(n["nees_pos"], 1) and np.allclose(n["nees_vel"], 0) and np.allclose(n["nees_att"], 0)
    assert n["cov_pos"] == 1 and np.allclose(n["sig_pos"], 0.1 * 3**0.5)
    tr, ref, rig = track([4] * 10, err=0.5)
    assert cs.nees(tr, ref, rig)["cov_pos"] == 0


def test_gaps():
    tr, ref, rig = track([4, 4, 0, 0, 0, 0, 0, 4, 0, 4, 4, 0, 0, 0, 0])
    assert cs.gaps(tr, 0.3) == [(2, 6), (11, 14)]
    rows = cs.gap_table(tr, ref, rig, 0.3)
    assert np.isclose(rows[0]["length"], 0.5) and np.isclose(rows[0]["err"], 0.1) and np.isclose(rows[0]["t"], 0.2)
    assert cs.gap_mask(tr, 0.3).sum() == 9
    s = cs.summary(cs.nees(tr, ref, rig), cs.gap_mask(tr, 0.3))
    assert np.isclose(s["nees_pos"], 1) and s["cov_pos"] == 1


def test_ref_clock_finds_a_known_offset():
    from scipy.spatial.transform import Rotation

    t = np.arange(0, 6, 0.01)

    def f(t):
        return np.stack([3 * np.sin(t), 2 * np.cos(1.3 * t), 0.5 * t], 1)

    def rot(t):
        return Rotation.from_rotvec(np.stack([0.4 * np.sin(2 * t), 0.3 * np.cos(t), 0.8 * t], 1))

    tf = np.arange(-0.5, 6.5, 0.002)
    ref = Reference(tf, f(tf), rot(tf).as_quat(), np.gradient(f(tf), tf, axis=0))
    # the reference logs position 4 ms late and attitude 9 ms late
    K = len(t)
    tr = Track(
        t,
        f(t + 0.004),
        np.zeros((K, 3)),
        rot(t + 0.009).as_matrix(),
        np.zeros((K, 3)),
        np.zeros((K, 3)),
        np.tile(np.eye(15), (K, 1, 1)),
        np.ones(K, int),
        np.arange(K),
    )
    rig = Rig(Lens(300, 300, 320, 240), np.eye(3), np.zeros(3))
    dp, da = cs.ref_clock(tr, ref, rig)
    assert abs(dp - 0.004) < 2e-4 and abs(da - 0.009) < 3e-4
    n0, n1 = cs.nees(tr, ref, rig), cs.nees(tr, ref, rig, (dp, da))
    assert (
        n1["nees_pos"].mean() < 0.01 * n0["nees_pos"].mean()
        and n1["nees_att"].mean() < 0.01 * n0["nees_att"].mean()
    )
