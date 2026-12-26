import numpy as np

from .filter import Eskf
from .imu import correct
from .match import Options, associate, gate_orders
from .structs import State, Track


def start_state(flight, rig, t=None) -> State:
    """state from the reference at t (default 20 ms after the first image), default start covariance"""
    t = flight.cam_t[0] + 0.02 if t is None else t
    p, R, v = flight.ref.at(t)
    return State(float(t), p[0], v[0], R[0] @ rig.R_rb)


def race_window(flight, speed=2.0):
    """(t_start, t_end): from the first to the last time the reference speed is above `speed` (2 m/s)"""
    f = np.where(np.linalg.norm(flight.ref.v, axis=1) > speed)[0]
    if not len(f):
        raise ValueError("Reference never exceeds the race speed threshold")
    return float(flight.ref.t[f[0]]), float(flight.ref.t[f[-1]])


class _Feed:
    """steps the filter through the IMU stream; a sample is held over the interval that ends at its stamp"""

    def __init__(self, kf, imu):
        self.kf, self.T, self.A, self.G = kf, imu.t, imu.acc, imu.gyr
        self.i = int(np.searchsorted(imu.t, kf.t))

    def to(self, tc):
        self.i = self.kf.advance(self.T, self.A, self.G, self.i, tc)


def _track(rows, frames, n_used, health, extra):
    def g(f):
        return np.array([getattr(x, f) for x in rows])

    e = np.array(extra, float).reshape(-1, 5)
    return Track(
        g("t"),
        g("p").reshape(-1, 3),
        g("v").reshape(-1, 3),
        g("R").reshape(-1, 3, 3),
        g("ba").reshape(-1, 3),
        g("bg").reshape(-1, 3),
        g("P").reshape(-1, 15, 15),
        np.array(n_used, int),
        np.array(frames, int),
        health,
        nis=e[:, 0],
        innov_rms=e[:, 1],
        seen=e[:, 2].astype(int),
        matched=e[:, 3].astype(int),
        td=e[:, 4],
    )


def run(imu, rig, x0, *, cam_t, detections, gates, noise=None, options=None) -> Track:
    """filter over one flight; detections[k] is a list of GateObs or None for an image that was not processed

    detections may also be a function (k, filter, seconds since the last accepted gate) -> list or None, called when image k is due,
    so that a detector can look where the filter expects the gates"""
    opt = options or Options()
    gates = np.asarray(gates, float)
    kf = Eskf(rig, noise, len(gates))
    kf.reset(x0)
    feed = _Feed(kf, correct(imu, rig.imu))
    orders = gate_orders(gates)
    rows, frames, used, extra = [], [], [], []
    seen, n_seen, n_matched, longest = kf.t, 0, 0, 0.0
    refused, floor_on, n_fallback = None, False, 0
    look = detections if callable(detections) else lambda k, kf, gap: detections[k]
    for k in range(len(cam_t)):
        tc = cam_t[k] + rig.td
        if tc <= kf.t:
            continue
        feed.to(tc)
        n, ex = 0, [np.nan, np.nan, 0, 0]
        dets = look(k, kf, kf.t - seen) if k % opt.thin == 0 else None
        if dets:
            # once the pixel floor had to decide it stays available until the chi-square bound accepts an image again
            floor_on = floor_on or (refused is not None and kf.t - refused > opt.t_fallback)
            uv, xyz, info = associate(dets, gates, kf, cam_t[k], kf.t - seen, opt, orders, floor_on)
            n_seen += info["seen"]
            n_matched += info["matched"]
            n_fallback += info["fallback"]
            ex[2:] = info["seen"], info["matched"]
            if len(uv):
                out = kf.update_points(cam_t[k], uv, xyz, gate=info["gate"], pred=info["pred"])
                n, ex[0], ex[1] = out["n"], out["nis"], out["innov_rms"]
            if info["seen"] and not n and refused is None:
                refused = kf.t
            if n and not info["fallback"]:
                floor_on = False
        if n:
            seen, refused = kf.t, None
        longest = max(longest, kf.t - seen)
        rows.append(kf.state)
        frames.append(k)
        used.append(n)
        extra.append(ex + [kf.td])
    return _track(
        rows,
        frames,
        used,
        dict(
            images=len(rows),
            updated=int(np.count_nonzero(used)),
            gates_seen=n_seen,
            gates_matched=n_matched,
            skipped=kf.skipped,
            longest_gap=longest,
            fallback_images=int(n_fallback),
        ),
        extra,
    )


def run_points(imu, rig, x0, observations, noise=None) -> Track:
    """filter over image points whose 3D positions are known (no association); one row per observation"""
    kf = Eskf(rig, noise)
    kf.reset(x0)
    feed = _Feed(kf, correct(imu, rig.imu))
    rows, frames, used, extra = [], [], [], []
    for k, o in enumerate(observations):
        tc = o.t + rig.td
        if tc <= kf.t:
            continue
        feed.to(tc)
        out = kf.update_points(o.t, o.uv, o.xyz, o.sigma) if len(o.uv) else dict(n=0, nis=np.nan, innov_rms=np.nan)
        rows.append(kf.state)
        frames.append(k)
        used.append(out["n"])
        extra.append([out["nis"], out["innov_rms"], 0, 0, kf.td])
    return _track(
        rows, frames, used, dict(images=len(rows), updated=int(np.count_nonzero(used)), skipped=kf.skipped), extra
    )


def _angles(track, R_ref, rig):
    D = np.swapaxes(R_ref, 1, 2) @ track.R @ rig.R_rb.T
    return np.degrees(np.arccos(np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def score(track, ref, rig, fast=3.0, window=None, ref_dt=0.0) -> dict:
    """RMSE of the error norms against the reference on the track's own stamps; window = (t_start, t_end) restricts the rows

    ref_dt: clock offset of the reference, one number or (position, attitude) as `consistency.ref_clock` gives it; 0 = raw stamps"""
    dp, da = np.broadcast_to(np.asarray(ref_dt, float), (2,)) if np.ndim(ref_dt) else (ref_dt, ref_dt)
    p, R, v = ref.at(track.t + dp)
    if da != dp:
        R = ref.at(track.t + da)[1]
    ep = np.linalg.norm(track.p - p, axis=1)
    ev = np.linalg.norm(track.v - v, axis=1)
    er = _angles(track, R, rig)
    m = np.ones(len(ep), bool) if window is None else (track.t >= window[0]) & (track.t <= window[1])
    f = m & (np.linalg.norm(v, axis=1) > fast)

    def q(x):
        return float(np.sqrt((x**2).mean())) if len(x) else float("nan")

    return dict(
        pos=q(ep[m]),
        rot_deg=q(er[m]),
        vel=q(ev[m]),
        pos_fast=q(ep[f]),
        rot_fast_deg=q(er[f]),
        vel_fast=q(ev[f]),
        pos_max=float(ep[m].max()) if m.any() else float("nan"),
        n=int(m.sum()),
        n_fast=int(f.sum()),
    )
