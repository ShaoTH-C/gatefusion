import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

BOUND3 = float(chi2.ppf(0.9973, 3))


def ref_clock(track, ref, rig=None):
    """clock offset of the reference against the track, s: (position, attitude); the reference at t + offset fits the track at t

    position: least squares of the position error along the reference velocity. Attitude (needs the rig): the same with the
    rotation error along the reference's own turn rate. An error of the filter along the velocity is absorbed too."""
    t = track.t
    dp = 0.0
    for _ in range(3):
        p, _, v = ref.at(t + dp)
        dp += float(((track.p - p) * v).sum() / (v * v).sum())
    if rig is None:
        return dp, float("nan")
    da, h = 0.0, 0.01
    Re = track.R @ rig.R_rb.T
    for _ in range(3):
        Ra, Rb, Rc = ref.at(t + da - h)[1], ref.at(t + da)[1], ref.at(t + da + h)[1]
        w = Rotation.from_matrix(np.swapaxes(Ra, 1, 2) @ Rc).as_rotvec() / (2 * h)
        e = Rotation.from_matrix(np.swapaxes(Rb, 1, 2) @ Re).as_rotvec()
        da += float((e * w).sum() / (w * w).sum())
    return dp, da


def nees(track, ref, rig, ref_dt=0.0) -> dict:
    """per image: squared error over the reported covariance for position, velocity, attitude (3 dof each), and the share inside 3 sigma

    ref_dt: clock offset of the reference, one number or (position, attitude) from `ref_clock`"""
    dp, da = np.broadcast_to(np.asarray(ref_dt, float), (2,)) if np.ndim(ref_dt) else (ref_dt, ref_dt)
    p, Rr, v = ref.at(track.t + dp)
    if da != dp:
        Rr = ref.at(track.t + da)[1]
    ep, ev = track.p - p, track.v - v
    eth = Rotation.from_matrix(np.swapaxes(track.R, 1, 2) @ Rr @ rig.R_rb).as_rotvec()
    P = track.P

    def q(e, S):
        return np.einsum("ni,ni->n", e, np.linalg.solve(S, e[:, :, None])[:, :, 0])

    out = dict(
        nees_pos=q(ep, P[:, 0:3, 0:3]),
        nees_vel=q(ev, P[:, 3:6, 3:6]),
        nees_att=q(eth, P[:, 6:9, 6:9]),
        err_pos=np.linalg.norm(ep, axis=1),
        sig_pos=np.sqrt(np.trace(P[:, 0:3, 0:3], axis1=1, axis2=2)),
    )
    for k in ("pos", "vel", "att"):
        out["cov_" + k] = float((out["nees_" + k] < BOUND3).mean())
    return out


def summary(n, mask=None) -> dict:
    """mean NEES and 3-sigma coverage over the rows in mask"""
    m = slice(None) if mask is None else mask
    out = {}
    for k in ("pos", "vel", "att"):
        x = n["nees_" + k][m]
        out["nees_" + k] = float(x.mean()) if len(x) else float("nan")
        out["cov_" + k] = float((x < BOUND3).mean()) if len(x) else float("nan")
    return out


def gaps(track, min_len=0.3):
    """stretches without an accepted gate: (first row, last row) of each, rows that were propagation only"""
    out, a = [], None
    for k, n in enumerate(track.n_used):
        if n == 0 and a is None:
            a = k
        if a is not None and (n > 0 or k == len(track.n_used) - 1):
            b = k - 1 if n > 0 else k
            t0 = track.t[a - 1] if a > 0 else track.t[a]
            if track.t[b] - t0 >= min_len:
                out.append((a, b))
            a = None
    return out


def gap_table(track, ref, rig, min_len=0.3, ref_dt=0.0):
    """per gap: start time, length, true position error and reported 1-sigma (norm of the three) at its last row, NEES there"""
    n = nees(track, ref, rig, ref_dt)
    return [
        dict(
            t=float(track.t[a]),
            length=float(track.t[b] - (track.t[a - 1] if a > 0 else track.t[a])),
            err=float(n["err_pos"][b]),
            sigma=float(n["sig_pos"][b]),
            nees=float(n["nees_pos"][b]),
        )
        for a, b in gaps(track, min_len)
    ]


def gap_mask(track, min_len=0.3):
    m = np.zeros(len(track.t), bool)
    for a, b in gaps(track, min_len):
        m[a : b + 1] = True
    return m
