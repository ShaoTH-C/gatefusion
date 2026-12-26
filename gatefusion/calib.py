"""camera mounting, lens, sensor timing and accelerometer model of a rig, from one flight with a reference trajectory"""

import argparse
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from . import so3
from .camera import Lens
from .data import tii
from .structs import ImuModel, Rig

G = np.array([0, 0, -9.81])
MOVING = 1.0  # m/s, slower stretches are not used
EDGE = 0.2  # s at either end of the reference, longer than the smoothing kernels reach
LOSS = 1.5  # px, soft-l1 scale
STEP = np.r_[1e-3, 1e-3, np.full(6, 0.01), np.full(4, 5.0), np.full(4, 0.01), 1e-3]
# one sigma of the prior on the accelerometer model: scale and cross axis, offset m/s2, lever arm m
PRIOR = np.r_[np.full(9, 0.05), np.full(3, 0.5), np.full(3, 0.05)]


def fisheye_from_pinhole(mtx, dist):
    """Fit a fisheye lens from a pinhole camera matrix and radial distortion coefficients."""
    # the pinhole model with k1 k2 k3 folds back beyond 55 deg, so match it up to 50
    th = np.linspace(0.02, np.radians(50), 60)
    q = np.tan(th) ** 2
    d = np.tan(th) * (1 + q * (dist[0] + q * (dist[1] + q * dist[4])))
    k = np.linalg.lstsq(np.stack([th**3, th**5], 1), d - th, rcond=None)[0]
    return Lens(mtx[0][0], mtx[1][1], mtx[0][2], mtx[1][2], np.r_[k, 0, 0])


class _Path:
    def __init__(self, ref):
        self.t, self.p, self.speed = ref.t, ref.p, np.linalg.norm(ref.v, axis=1)
        self.slerp = Slerp(ref.t, Rotation.from_quat(ref.q))

    def __call__(self, t, skew=0.0):
        """attitude stamped t and position stamped t + skew"""
        p = np.stack([np.interp(t + skew, self.t, self.p[:, i]) for i in range(3)], -1)
        t = np.clip(t, self.t[0], self.t[-1])
        return p, self.slerp(t.ravel()).as_matrix().reshape(t.shape + (3, 3))

    def known(self, t):
        """inside the recording and no hole in the reference"""
        i = np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1)
        return (t > self.t[0] + EDGE) & (t < self.t[-1] - EDGE) & (self.t[i] - self.t[i - 1] < 0.02)

    def moving(self, t):
        return self.known(t) & (np.interp(t, self.t, self.speed) > MOVING)


def _kabsch(A, B):
    """rotations that minimise sum |a - R b|^2 over the rows of A and B (..., n, 3)"""
    U, s, Vt = np.linalg.svd(np.swapaxes(A, -1, -2) @ B)
    U[..., 2] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    return U @ Vt


def _vertex(x, y):
    """minimum of y over the even grid x, refined by a parabola"""
    i = int(np.clip(np.argmin(y), 1, len(x) - 2))
    a, b, c = y[i - 1], y[i], y[i + 1]
    return x[i] + (x[1] - x[0]) * 0.5 * (a - c) / (a - 2 * b + c)


def align(imu, ref, h=0.002, sigma=0.008):
    """rotation imu -> reference body from the body rates, gyro clock minus reference clock in s, and its standard error"""
    path = _Path(ref)
    t = np.arange(path.t[0], path.t[-1], h)
    R = path.slerp(t)
    w = gaussian_filter1d((R[:-1].inv() * R[1:]).as_rotvec() / h, sigma / h, axis=0)
    t = t[:-1] + h / 2
    keep = path.moving(t)
    dw = np.gradient(w, h, axis=0)[keep]
    t, w = t[keep], w[keep] - w[keep].mean(0)
    tg = np.arange(imu.t[0], imu.t[-1], h)
    g = gaussian_filter1d(np.stack([np.interp(tg, imu.t, imu.gyr[:, i]) for i in range(3)], 1), sigma / h, axis=0)

    def rates(o):
        x = np.stack([np.interp(t + o, tg, g[:, i]) for i in range(3)], 1)
        return x - x.mean(0)

    def cost(o):
        x = rates(o)
        return ((w - x @ _kabsch(w, x).T) ** 2).sum()

    grid = np.arange(-0.02, 0.0201, 0.001)
    off = _vertex(grid, [cost(o) for o in grid])
    R_rb = _kabsch(w, rates(off))
    g = _blocks(t, ((w - rates(off) @ R_rb.T) * dw).sum(1)[:, None])
    return R_rb, float(off), float(np.sqrt((g**2).sum()) / (dw**2).sum())


def _views(gates):
    """(8 G, 4, 3) corners of each gate in label order: seen from either side, then rolled by quarter turns"""
    out = []
    for m in gates:
        o = np.argsort(-m[:, 2])
        a, b = o[:2]
        c, d = sorted(o[2:], key=lambda i: np.linalg.norm(m[i, :2] - m[a, :2]))
        out += [np.roll(m[s], -i, axis=0) for i in range(4) for s in ([a, b, d, c], [b, a, c, d])]
    return np.array(out)


class _Run:
    """one flight: pose of the IMU on the gyro clock, labelled gates of every n-th image, the views of its map

    The rotation to the reference body belongs to the flight: the motion capture body is defined anew from time to time."""

    def __init__(self, flight, every):
        self.imu, self.path, self.views = flight.imu, _Path(flight.ref), _views(flight.gates)
        self.R_rb, self.off, self.off_se = align(flight.imu, flight.ref)
        ks = np.arange(0, len(flight.cam_t), every)
        ks = ks[self.path.known(flight.cam_t[ks])]
        rows = [(flight.cam_t[k], g.uv, g.vis) for k in ks for g in flight.labels[k] if g.vis.sum() >= 2]
        if not rows:
            raise ValueError(f"{flight.name} needs labelled observations with at least two visible corners")
        self.t, self.uv, self.vis = (np.array(c) for c in zip(*rows))

    def pose(self, t, skew=0.0):
        p, R = self.path(t - self.off, skew)
        return p, R @ self.R_rb


def _start(runs, lens, n=200):
    """rotation of the camera in the body that most labelled gates agree on, and the share that does

    Each full gate is tried against every map gate from either side. The drone position is known, so the directions
    to the corners give the camera attitude; only the right gate gives the same mounting again and again."""
    C, label, tried = [], [], 0
    for r in runs:
        i = np.flatnonzero(r.vis.all(1))
        i = i[np.linspace(0, len(i) - 1, min(n // len(runs), len(i))).astype(int)]
        p, R = r.pose(r.t[i] + r.off)
        upright = r.views[np.arange(len(r.views)) % 8 < 2]
        d = upright - p[:, None, None]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        ray = lens.unproject(r.uv[i].reshape(-1, 2)).reshape(-1, 1, 4, 3)
        Q = _kabsch(d, np.broadcast_to(ray, d.shape))
        err = np.linalg.norm(d - ray @ np.swapaxes(Q, -1, -2), axis=-1).max(-1)
        size = np.linalg.norm(d - d.mean(-2, keepdims=True), axis=-1).mean(-1)
        fits = err < 0.25 * size
        C.append((np.swapaxes(R, -1, -2)[:, None] @ Q)[fits])
        label.append(tried + np.nonzero(fits)[0])
        tried += len(i)
    C, label = np.concatenate(C), np.concatenate(label)
    if not len(C):
        raise ValueError("Need fully visible gates consistent with the initial lens and gate map")
    v = C.reshape(-1, 9)
    near = v @ v.T > 1 + 2 * np.cos(np.radians(8))
    best = near[np.argmax(near.sum(1))]
    return Rotation.from_matrix(C[best]).mean().as_matrix(), len(np.unique(label[best])) / tried


class _Camera:
    """x = delay on the gyro clock, row time, rotation vector on top of Q, position in the body, fx fy cx cy, k1..k4, skew"""

    def __init__(self, runs, Q, height):
        self.runs, self.Q, self.height = runs, Q, height

    def pose(self, x, run, t, v):
        return run.pose(t + x[0] + x[1] * (v / self.height - 0.5), x[16])

    def pixels(self, x, Xb):
        Xc = (Xb - x[5:8]) @ self.Q @ so3.exp(x[2:5])
        uv = Lens(*x[8:12], x[12:16]).project(Xc.reshape(-1, 3)).reshape(Xc.shape[:-1] + (2,))
        return np.where(Xc[..., 2:] > 0.05, uv, 1e6)

    def match(self, x, limit):
        """per flight: stamp, pixel, map corner of every visible corner whose gate fits within limit px"""
        out = []
        for r in self.runs:
            p, R = self.pose(x, r, r.t[:, None], r.uv[..., 1])
            d = np.linalg.norm(
                self.pixels(x, np.einsum("ncji,nhcj->nhci", R, r.views - p[:, None])) - r.uv[:, None], axis=-1
            )
            d = (d * r.vis[:, None]).sum(-1) / r.vis.sum(-1)[:, None]
            ok = r.vis & (d.min(1) < limit)[:, None]
            out.append((np.broadcast_to(r.t[:, None], r.vis.shape)[ok], r.uv[ok], r.views[d.argmin(1)][ok]))
        return out

    def fit(self, x, free, found):
        def res(y):
            z = x.copy()
            z[free] = y
            e = []
            for r, (t, uv, X) in zip(self.runs, found):
                p, R = self.pose(z, r, t, uv[:, 1])
                e.append(self.pixels(z, np.einsum("nji,nj->ni", R, X - p)) - uv)
            return np.concatenate(e).ravel()

        s = least_squares(res, x[free], x_scale=STEP[free], loss="soft_l1", f_scale=LOSS, max_nfev=30)
        x = x.copy()
        x[free] = s.x
        return x, s


def _apart(ts):
    """stamps of several flights on one axis, no two flights in the same second"""
    return np.concatenate([t - np.floor(t[0]) + 1e4 * i for i, t in enumerate(ts)])


def _blocks(t, g):
    """sums of the rows of g over blocks of one second; residuals of neighbouring samples are not independent"""
    b = np.unique(np.floor(t), return_inverse=True)[1]
    S = np.zeros((b.max() + 1, g.shape[1]))
    np.add.at(S, b, g)
    return S * np.sqrt(len(S) / (len(S) - 1))


def _camera(runs, nominal, tr=None, skew=0.0):
    """x of _Camera, rotation of the camera in the body, report"""
    lens = nominal.lens
    Q, votes = _start(runs, lens)
    cam = _Camera(runs, Q, lens.height)
    x = np.r_[
        np.mean([r.off for r in runs]),
        0 if tr is None else tr,
        0,
        0,
        0,
        nominal.t_bc,
        lens.fx,
        lens.fy,
        lens.cx,
        lens.cy,
        lens.k,
        skew or 0,
    ]
    full = np.array([i for i in range(17) if (i != 1 or tr is None) and (i != 16 or skew is None)])
    for limit, free in ((80, np.array([0, 2, 3, 4])), (30, full), (30, full)):
        found = cam.match(x, limit)
        x, s = cam.fit(x, free, found)
    # scipy scales the jacobian of the soft-l1 loss by (1 + z)^-3/4
    z = (s.fun / LOSS) ** 2
    g = _blocks(np.repeat(_apart([f[0] for f in found]), 2), s.jac * (s.fun * (1 + z) ** 0.25)[:, None])
    H = np.linalg.inv(s.jac.T @ s.jac)
    se = np.zeros(17)
    se[free] = np.sqrt(np.diag(H @ g.T @ g @ H))
    e = np.linalg.norm(s.fun.reshape(-1, 2), axis=1)
    rep = dict(
        px_median=float(np.median(e)),
        px_p90=float(np.percentile(e, 90)),
        corners=len(e),
        corners_labelled=int(sum(r.vis.sum() for r in runs)),
        start_votes=float(votes),
        td_se=float(se[0]),
        tr_se=float(se[1]),
        skew=float(x[16]),
        skew_se=float(se[16]),
    )
    return x, Q @ so3.exp(x[2:5]), rep


def _regression(run, lag, skew=0.0, h=0.002, sigma=0.02):
    """t, A (n, 3, 15), y (n, 3) with y = A [S.ravel(), b0, lever] in the world frame

    Reference and accelerometer go through the same Gaussian low-pass, the second derivative is that of the kernel."""
    t = np.arange(run.path.t[0], run.path.t[-1], h)
    p, R = run.pose(t + run.off, skew)
    a = np.stack([np.interp(t + run.off + lag, run.imu.t, run.imu.acc[:, i]) for i in range(3)], 1)

    def smooth(x, order=0):
        return gaussian_filter1d(x.reshape(len(t), -1), sigma / h, axis=0, order=order, truncate=6) / h**order

    A = [smooth(np.einsum("nji,nk->njik", R, a)), smooth(R), -smooth(R, 2)]
    y = smooth(p, 2) - G
    keep = np.flatnonzero(run.path.moving(t))[::5]
    return t[keep], np.concatenate([c.reshape(len(t), 3, -1)[keep] for c in A], 2), y[keep]


def _accelerometer(runs, skew, lever, prior):
    n = 15 if lever else 12
    x0 = np.r_[np.eye(3).ravel(), np.zeros(6)][:n]

    def solve(lag):
        t, A, y = zip(*(_regression(r, lag, skew) for r in runs))
        A, y = np.concatenate(A)[:, :, :n].reshape(-1, n), np.concatenate(y).ravel()
        return _apart(t), A, y, np.linalg.lstsq(A, y, rcond=None)[0]

    def rms(A, y, x):
        return float(np.sqrt(((A @ x - y) ** 2).mean()))

    grid = np.arange(-0.008, 0.0401, 0.004)
    lag = float(_vertex(grid, [rms(*solve(o)[1:]) for o in grid]))
    t, A, y, x = solve(lag)
    rep = dict(acc_rms_free=rms(A, y, x), S_free=x[:9].reshape(3, 3).tolist(), b0_free=x[9:12].tolist())
    J = np.c_[A, (solve(lag + 0.002)[1] - solve(lag - 0.002)[1]) @ x / 0.004]
    g = _blocks(np.repeat(t, 3), J * (y - A @ x)[:, None])
    H = np.linalg.inv(J.T @ J)
    V = H @ g.T @ g @ H
    se = np.sqrt(np.diag(V))
    if prior is not None:
        # residual variance times the mean variance inflation of the blocks, one number because 20 blocks do not carry a full covariance
        s2 = np.trace(g.T @ g @ H) / (n + 1)
        x = x0 + np.linalg.solve(A.T @ A / s2 + np.diag(prior[:n] ** -2.0), A.T @ (y - A @ x0) / s2)
    rep.update(
        acc_rms=rms(A, y, x), lag_se=float(se[n]), S_se=se[:9].reshape(3, 3).tolist(), b0_se=se[9:12].tolist()
    )
    if lever:
        rep["lever_se"] = se[12:15].tolist()
    return ImuModel(x[:9].reshape(3, 3), x[9:12], lag, x[12:15] if lever else np.zeros(3)), rep


def calibrate_with_reference(flight, nominal, every=7, *, tr=None, lever=False, skew=None, prior=PRIOR):
    """rig fitted to the labelled corners and the reference of one flight or of a list of flights with the same rig, and a report

    The initial rig supplies the lens and camera position. The fit searches mounting angles.
    tr: row time in seconds to keep fixed. lever: also fit the position of the accelerometer.
    skew: position stamp minus attitude stamp of the reference for the same instant in s, None to fit it.
    prior: one sigma of S, b0 and lever around the identity (15 numbers), None for the plain fit.
    A slow flight with a noisy accelerometer gives a scale that is too low, and S_se in the report does not show it."""
    flights = flight if isinstance(flight, (list, tuple)) else [flight]
    if not flights or every < 1:
        raise ValueError("Supply at least one flight and a positive sampling stride")
    if any(f.ref is None or f.labels is None for f in flights):
        raise ValueError("Calibration needs reference poses and gate labels for each flight")
    runs = [_Run(f, every) for f in flights]
    x, R_bc, rep = _camera(runs, nominal, tr, skew)
    imu, acc = _accelerometer(runs, x[16], lever, prior)
    R_rb = Rotation.from_matrix([r.R_rb for r in runs]).mean().as_matrix()
    off_se = float(np.sqrt(sum(r.off_se**2 for r in runs)) / len(runs))
    rep.update(
        acc,
        td_se=float(np.hypot(rep["td_se"], off_se)),
        clock_offset=[r.off for r in runs],
        clock_se=[r.off_se for r in runs],
        nominal_off_deg=float(np.degrees(np.linalg.norm(so3.log(nominal.R_bc.T @ R_bc)))),
    )
    lens = Lens(*map(float, x[8:12]), x[12:16], nominal.lens.width, nominal.lens.height)
    return Rig(lens, R_bc, x[5:8], float(x[0]), float(x[1]), imu, R_rb, "+".join(f.name for f in flights)), rep


def main(argv=None, prog="python -m gatefusion.calib"):
    a = argparse.ArgumentParser(
        prog=prog,
        description="write OUT/GROUP--FLIGHT.json for each flight, or with --pool one OUT/GROUP.json per group",
    )
    a.add_argument("flights", nargs="+")
    root = os.environ.get("GATEFUSION_DATA")
    a.add_argument("--root", default=root, required=root is None)
    a.add_argument("--nominal", required=True, help="initial lens and camera placement as Rig JSON")
    a.add_argument("--out", default="rigs")
    a.add_argument("--every", type=int, default=7)
    a.add_argument("--row-time", type=float, help="ms, fitted if left out")
    a.add_argument(
        "--skew", type=float, help="position stamp minus attitude stamp of the reference, ms, fitted if left out"
    )
    a.add_argument("--lever", action="store_true", help="fit the position of the accelerometer")
    a.add_argument("--pool", action="store_true", help="one fit over all named flights of a group")
    a = a.parse_args(argv)
    nominal = Rig.load(a.nominal)
    os.makedirs(a.out, exist_ok=True)
    jobs = {f"{tii.group(n)}--{n}": [n] for n in a.flights}
    if a.pool:
        jobs = {g: [n for n in a.flights if tii.group(n) == g] for g in dict.fromkeys(map(tii.group, a.flights))}
    for out, names in jobs.items():
        rig, r = calibrate_with_reference(
            [tii.load(n, a.root) for n in names],
            nominal,
            every=a.every,
            lever=a.lever,
            **{k: None if v is None else v / 1e3 for k, v in (("tr", a.row_time), ("skew", a.skew))},
        )
        rig.save(os.path.join(a.out, out + ".json"))
        print(
            f"{rig.source}: delay {rig.td * 1e3:.2f} +- {r['td_se'] * 1e3:.2f} ms, row time {rig.tr * 1e3:.2f} +- {r['tr_se'] * 1e3:.2f} ms, {r['px_median']:.2f} / {r['px_p90']:.2f} px over {r['corners']} corners, "
            f"accelerometer lag {rig.imu.lag * 1e3:.1f} +- {r['lag_se'] * 1e3:.1f} ms, rms {r['acc_rms']:.2f} m/s2",
            flush=True,
        )


if __name__ == "__main__":
    main()
