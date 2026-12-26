import os
from dataclasses import dataclass

import numpy as np

from . import so3
from .structs import Rig, State

try:
    if os.environ.get("GATEFUSION_NUMBA", "1") == "0":
        raise ImportError
    from . import _fast
except ImportError:
    _fast = None
FAST = _fast is not None  # compiled loops when numba is installed; set to False for the numpy path

G_W = np.array([0, 0, -9.81])
P0 = np.r_[np.full(3, 0.02), np.full(3, 0.05), np.full(3, 0.02), np.full(3, 0.3), np.full(3, 0.02)] ** 2


@dataclass
class Noise:
    """With consider mode, fixed mounting and map uncertainties affect the reported covariance.
    Schmidt mode also accounts for them when computing the filter gains.
    """

    sa: float = 2 * 0.002**0.5  # m/s2/sqrt(Hz)
    sg: float = 0.03 * 0.002**0.5  # rad/s/sqrt(Hz)
    sba: float = 0.02  # m/s2/sqrt(s)
    sbg: float = 2e-4  # rad/s/sqrt(s)
    ka: float = 0.0  # extra accelerometer density as a fraction of the specific force, 1/sqrt(Hz)
    sp: float = 2.0  # px
    spr: float = 1.0  # px per rad/s
    cf: float = 1.0  # variance factor on R for errors shared by neighbouring frames
    huber: float = 2.0
    std_td: float = 0.0  # s, prior on the camera delay error; 0 = no delay state
    mount_sigma: float = (
        0.004  # rad per axis, constant error of the camera mounting (spread between rigs of one group); 0 = none
    )
    map_sigma: float = (
        0.02  # m per axis, constant offset of each map gate (fitted on development flights); 0 = none
    )
    est_mount: bool = False  # estimate the mounting error (default: considered, not updated)
    est_map: bool = False
    report: str = "consider"  # "consider" or "schmidt", see above

    @staticmethod
    def reference():
        """15-state filter with zero mounting and map uncertainty."""
        return Noise(std_td=0.0, mount_sigma=0.0, map_sigma=0.0)

    @staticmethod
    def consistent(map_sigma=0.05):
        """Include constant mounting and gate uncertainty in the gain."""
        return Noise(mount_sigma=0.004, map_sigma=map_sigma, report="schmidt")


def exps(th):
    """rotation matrices (n, 3, 3) of rotation vectors (n, 3)"""
    th = np.asarray(th, float)
    a2 = (th * th).sum(1)
    a = np.sqrt(a2)
    big = a2 > 1e-14
    s = np.where(big, np.sin(a) / np.where(big, a, 1), 1 - a2 / 6)
    c = np.where(big, (1 - np.cos(a)) / np.where(big, a2, 1), 0.5 - a2 / 24)
    K = skews(th)
    return np.eye(3) + s[:, None, None] * K + c[:, None, None] * (K @ K)


def nz_any(x):
    return bool(np.any(x))


def _cross(a, b):
    """cross product along the last axis, broadcasting; np.cross is several times slower on small arrays"""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out


def skews(x):
    K = np.zeros((len(x), 3, 3))
    K[:, 0, 1] = -x[:, 2]
    K[:, 0, 2] = x[:, 1]
    K[:, 1, 0] = x[:, 2]
    K[:, 1, 2] = -x[:, 0]
    K[:, 2, 0] = -x[:, 1]
    K[:, 2, 1] = x[:, 0]
    return K


def transition(R0, am, wm, h):
    """error-state transition over a span h with mean specific force am, mean rate wm, attitude R0 at its start"""
    F = np.eye(15)
    F[0, 3] = F[1, 4] = F[2, 5] = h
    X = -(R0 @ so3.skew(am))
    F[3:6, 6:9] = X * h
    F[0:3, 6:9] = X * (h * h / 2)
    F[3:6, 9:12] = -R0 * h
    F[0:3, 9:12] = -R0 * (h * h / 2)
    F[6:9, 6:9] = so3.exp(-wm * h)
    F[6, 12] = F[7, 13] = F[8, 14] = -h
    return F


class Eskf:
    """error-state filter on p v R ba bg; the covariance is carried over whole spans between images

    optional extra columns after the 15: camera delay error (estimated), mounting rotation error (3) and one offset per map gate (3 each).
    By default, mounting and map offsets affect only the reported covariance. Schmidt mode includes them in the gain."""

    def __init__(self, rig: Rig, noise: Noise = None, n_gates=0):
        self.rig = rig
        self.noise = noise if noise is not None else Noise()
        self.n_gates = n_gates
        self.skipped = 0
        self.fast = FAST
        lens = rig.lens
        self._lens = np.array([lens.fx, lens.fy, lens.cx, lens.cy, *lens.k], float)
        self._Rbc, self._tbc = np.ascontiguousarray(rig.R_bc, float), np.ascontiguousarray(rig.t_bc, float)
        self.reset(State(0.0, np.zeros(3), np.zeros(3), np.eye(3)))

    def reset(self, x: State):
        self.t = float(x.t)
        self.p, self.v, self.R = np.array(x.p, float), np.array(x.v, float), np.array(x.R, float)
        self.ba, self.bg = np.array(x.ba, float), np.array(x.bg, float)
        nz = self.noise
        n = 15
        self.i_td = self.i_m = self.i_g = None
        if nz.std_td > 0:
            self.i_td, n = n, n + 1
        extra = [nz.mount_sigma > 0, nz.map_sigma > 0 and self.n_gates > 0]
        self.shadow = nz.report == "consider" and any(extra)
        if self.shadow:
            # layout of the reported covariance: the filter's own columns, then mounting, then gates
            ns = n
            self.s_m = self.s_g = None
            if extra[0]:
                self.s_m, ns = ns, ns + 3
            if extra[1]:
                self.s_g, ns = ns, ns + 3 * self.n_gates
            self.ns = ns
        else:
            if extra[0]:
                self.i_m, n = n, n + 3
            if extra[1]:
                self.i_g, n = n, n + 3 * self.n_gates
        self.n = n
        P = np.zeros((n, n))
        P[:15, :15] = np.diag(P0) if x.P is None else np.array(x.P, float)
        self.keep = np.ones(n, bool)
        if self.i_td is not None:
            P[self.i_td, self.i_td] = nz.std_td**2
        if self.i_m is not None:
            P[self.i_m : self.i_m + 3, self.i_m : self.i_m + 3] = np.eye(3) * nz.mount_sigma**2
            self.keep[self.i_m : self.i_m + 3] = nz.est_mount
        if self.i_g is not None:
            P[self.i_g :, self.i_g :] = np.eye(3 * self.n_gates) * nz.map_sigma**2
            self.keep[self.i_g :] = nz.est_map
        self._P = P
        if self.shadow:
            S = np.zeros((self.ns, self.ns))
            S[:n, :n] = P
            if self.s_m is not None:
                S[self.s_m : self.s_m + 3, self.s_m : self.s_m + 3] = np.eye(3) * nz.mount_sigma**2
            if self.s_g is not None:
                S[self.s_g :, self.s_g :] = np.eye(3 * self.n_gates) * nz.map_sigma**2
            self._S = S
        self.dtd, self.phi, self.off = 0.0, np.zeros(3), np.zeros((self.n_gates, 3))
        self.acc, self.gyr = np.zeros(3), np.zeros(3)
        self._open()

    def _open(self):
        self._t0, self._R0 = self.t, self.R
        self._am, self._wm = np.zeros(3), np.zeros(3)

    def propagate(self, t, acc, gyr):
        """one corrected IMU sample, held from the filter time to t"""
        self.acc, self.gyr = acc, gyr
        h = t - self.t
        if h <= 0:
            return
        a = acc - self.ba
        w = gyr - self.bg
        aw = self.R @ a + G_W
        self.p = self.p + self.v * h + aw * (h * h / 2)
        self.v = self.v + aw * h
        self.R = self.R @ so3.exp(w * h)
        self._am += a * h
        self._wm += w * h
        self.t = t

    def advance(self, T, A, G, i, tc):
        """IMU samples T, A, G from index i up to time tc, each held over the interval that ends at its stamp; returns the next index"""
        if self.fast and self.t < tc:
            p, v, R = self.p.copy(), self.v.copy(), np.ascontiguousarray(self.R).copy()
            i, self.t, j = _fast.integrate(T, A, G, i, self.t, tc, p, v, R, self.ba, self.bg, self._am, self._wm)
            self.p, self.v, self.R, self.acc, self.gyr = p, v, R, A[j], G[j]
            return i
        n = len(T)
        while self.t < tc:
            j = min(i, n - 1)
            te = min(T[j], tc) if i < n else tc
            self.propagate(te, A[j], G[j])
            if i < n and T[i] <= te + 1e-12:
                i += 1
        return i

    def predict_to(self, t):
        """hold the last sample up to t"""
        self.propagate(t, self.acc, self.gyr)

    def _flush(self):
        h = self.t - self._t0
        if h <= 0:
            return
        n = self.noise
        am = self._am / h
        q = np.repeat(
            [(n.sa**2 + (n.ka * np.linalg.norm(am)) ** 2) * h, n.sg**2 * h, n.sba**2 * h, n.sbg**2 * h], 3
        )
        if self.fast:
            R0, wm = np.ascontiguousarray(self._R0), self._wm / h
            self._P = _fast.spread(self._P, R0, am, wm, h, q)
            if self.shadow:
                self._S = _fast.spread(self._S, R0, am, wm, h, q)
            self._open()
            return
        F15 = transition(self._R0, am, self._wm / h, h)
        F = F15
        if self.n > 15:
            F = np.eye(self.n)
            F[:15, :15] = F15
        P = F @ self._P @ F.T
        d = P.ravel()[:: self.n + 1]
        d[3:15] += q
        self._P = P
        if self.shadow:
            F = np.eye(self.ns)
            F[:15, :15] = F15
            S = F @ self._S @ F.T
            d = S.ravel()[:: self.ns + 1]
            d[3:15] += q
            self._S = S
        self._open()

    @property
    def P(self):
        """the covariance the gains come from"""
        self._flush()
        return self._P

    @property
    def cov(self):
        """the reported covariance with all its columns: the second one in report mode "consider", else P"""
        self._flush()
        return self._S if self.shadow else self._P

    @property
    def state(self) -> State:
        return State(
            self.t,
            self.p.copy(),
            self.v.copy(),
            self.R.copy(),
            self.ba.copy(),
            self.bg.copy(),
            self.cov[:15, :15].copy(),
        )

    @property
    def td(self):
        """camera delay in use: the rig's plus the estimated error"""
        return self.rig.td + self.dtd

    def pixel_var(self):
        n = self.noise
        return n.sp**2 + (n.spr * float(np.linalg.norm(self.gyr - self.bg))) ** 2

    def predict_points(self, xyz, rows, gate=None, reported=False):
        """pixels (n, 2) of world points exposed at image rows `rows`, and d pixel / d error state (n, 2, self.n)

        gate (n,): index of the map gate of each point, for the gate offsets. reported: the columns of `cov` instead of those of `P`.
        The bias columns are zero: the dependence of the row rotation on the gyro bias is neglected"""
        rig = self.rig
        n, i_m, i_g = (self.ns, self.s_m, self.s_g) if reported and self.shadow else (self.n, self.i_m, self.i_g)
        dt = (rig.tr * (np.asarray(rows, float) / rig.lens.height - 0.5))[:, None]
        R_bc = rig.R_bc
        w = self.gyr - self.bg
        if self.n > 15:
            dt = dt + self.dtd
            if self.i_m is not None and nz_any(self.phi):
                R_bc = R_bc @ so3.exp(self.phi)
            if self.i_g is not None and gate is not None and nz_any(self.off):
                xyz = xyz + self.off[gate]
        if self.fast:
            g = np.full(len(xyz), -1) if gate is None else np.asarray(gate)
            return _fast.predict(
                np.ascontiguousarray(xyz, float),
                np.asarray(rows, float),
                g,
                self.p,
                self.v,
                np.ascontiguousarray(self.R),
                w,
                np.ascontiguousarray(R_bc),
                rig.t_bc,
                self._lens,
                float(rig.lens.height),
                rig.tr,
                self.dtd if self.n > 15 else 0.0,
                n,
                -1 if self.i_td is None else self.i_td,
                -1 if i_m is None else i_m,
                -1 if i_g is None else i_g,
            )
        X0 = (xyz - self.p - self.v * dt) @ self.R
        # all row rotations share the axis of w: Exp(-w dt) x = x - sin(th) k x x + (1 - cos(th)) k x (k x x)
        wn = float(np.sqrt(w @ w))
        k = w / wn if wn > 1e-12 else np.zeros(3)
        th = wn * dt
        sn, cs = np.sin(th), 1 - np.cos(th)

        def turn(x):
            c = _cross(k, x)
            return x - sn * c + cs * _cross(k, c)

        Xb = turn(X0)
        Xc = (Xb - rig.t_bc) @ R_bc
        z, J = rig.lens.project(Xc, jac=True)
        A = J @ R_bc.T
        # rows of A times Exp(-w dt): a E = (E^T a^T)^T, and E^T turns the other way
        c0 = _cross(k, A)
        Jb = A + sn[:, :, None] * c0 + cs[:, :, None] * _cross(k, c0)
        H = np.zeros((len(z), 2, n))
        Hp = -Jb @ self.R.T
        H[:, :, 0:3] = Hp
        H[:, :, 3:6] = Hp * dt[:, :, None]
        H[:, :, 6:9] = _cross(Jb, X0[:, None, :])
        if self.i_td is not None:
            # image-time derivative of the point in the body: -w x X_b - E R^T v
            d = -np.cross(w, Xb) - turn(np.broadcast_to(self.v @ self.R, Xb.shape))
            H[:, :, self.i_td] = np.einsum("nij,nj->ni", A, d)
        if i_m is not None:
            H[:, :, i_m : i_m + 3] = J @ skews(Xc)
        if i_g is not None and gate is not None:
            for g in np.unique(gate):
                m = gate == g
                H[m, :, i_g + 3 * g : i_g + 3 * g + 3] = -H[m, :, 0:3]
        return z, H

    def score(self, cand, gid, uv, r, reported=False):
        """compiled path, 15 states: squared Mahalanobis distance of the candidates (C, k, 3) of map gates gid (C,) to the corners uv (k, 2)
        with r added to the pixel variance, and their pixels (C, k, 2) and Jacobians (C, 2k, columns of `cov`)"""
        rig = self.rig
        n, i_m, i_g = (self.ns, self.s_m, self.s_g) if self.shadow else (15, None, None)
        return _fast.score(
            np.ascontiguousarray(cand),
            np.asarray(gid, np.int64),
            np.ascontiguousarray(uv),
            self.p,
            self.v,
            np.ascontiguousarray(self.R),
            self.gyr - self.bg,
            self._Rbc,
            self._tbc,
            self._lens,
            float(rig.lens.height),
            rig.tr,
            0.0,
            n,
            -1,
            -1 if i_m is None else i_m,
            -1 if i_g is None else i_g,
            self.cov if reported else self.P,
            r,
        )

    def _update_fast(self, uv, xyz, sigma, gate, pred):
        nz, rig, P = self.noise, self.rig, self.P
        s2 = self.pixel_var() if sigma is None else float(sigma) ** 2
        ns, i_m, i_g = (self.ns, self.s_m, self.s_g) if self.shadow else (15, None, None)
        g = np.full(len(uv), -1, np.int64) if gate is None else np.asarray(gate, np.int64)
        z, Ha = (
            (np.zeros((0, 2)), np.zeros((0, 2, ns)))
            if pred is None
            else (np.ascontiguousarray(pred[0]), np.ascontiguousarray(pred[1]))
        )
        try:
            out = _fast.update(
                np.ascontiguousarray(uv),
                np.ascontiguousarray(xyz),
                g,
                z,
                Ha,
                pred is not None,
                self.p,
                self.v,
                np.ascontiguousarray(self.R),
                self.ba,
                self.bg,
                np.asarray(self.gyr, float),
                self._Rbc,
                self._tbc,
                self._lens,
                float(rig.lens.height),
                rig.tr,
                P,
                self._S if self.shadow else P,
                self.shadow,
                -1 if i_m is None else i_m,
                -1 if i_g is None else i_g,
                s2,
                nz.huber,
                nz.cf,
            )
        except np.linalg.LinAlgError:
            self.skipped += 1
            return dict(nis=np.nan, n=0, weights=np.zeros(0), innov_rms=np.nan)
        self.p, self.v, self.R, self.ba, self.bg, self._P, S, nis, w0, rms = out
        if self.shadow:
            self._S = S
        self._open()
        return dict(nis=nis, n=len(uv), weights=w0, innov_rms=rms)

    def update_points(self, t_img, uv, xyz, sigma=None, gate=None, pred=None) -> dict:
        """n points of the image stamped t_img (px, world m); sigma in px overrides the pixel noise model; gate (n,) as in predict_points

        pred: `predict_points(xyz, uv[:, 1], gate, reported=True)` if the caller has it for the present state"""
        t = t_img + self.rig.td
        if t < self.t - 1e-6:
            raise ValueError("image is older than the filter time")
        if t > self.t:
            self.predict_to(t)
        uv, xyz = np.asarray(uv, float), np.asarray(xyz, float)
        if self.fast and self.n == 15:
            return self._update_fast(uv, xyz, sigma, gate, pred)
        nz, P, identity = self.noise, self.P, np.eye(self.n)
        s2 = self.pixel_var() if sigma is None else float(sigma) ** 2
        x0 = self.p, self.v, self.R, self.ba, self.bg
        e0 = self.dtd, self.phi, self.off
        dx = np.zeros(self.n)
        try:
            for it in range(2):
                z, Ha = (
                    pred
                    if it == 0 and pred is not None
                    else self.predict_points(xyz, uv[:, 1], gate, reported=True)
                )
                H = np.ascontiguousarray(Ha[:, :, : self.n]) if self.shadow else Ha
                e = uv - z
                S2 = H @ P @ H.transpose(0, 2, 1) + np.eye(2) * s2
                d2 = np.einsum("ni,ni->n", e, np.linalg.solve(S2, e[:, :, None])[:, :, 0])
                wt = np.minimum(1, nz.huber / np.sqrt(np.maximum(d2, 1e-9)))
                hh = H.reshape(-1, self.n)
                Rn = np.repeat(nz.cf * s2 / wt, 2)
                HP = hh @ P
                S = HP @ hh.T
                if it == 0:
                    nis = float(e.ravel() @ np.linalg.solve(S + np.eye(len(Rn)) * (nz.cf * s2), e.ravel()))
                    w0 = wt
                    rms = float(np.sqrt((e**2).mean()))
                K = np.linalg.solve(S + np.diag(Rn), HP).T
                if self.n > 15:
                    K[~self.keep] = 0
                dx = K @ (e.ravel() + hh @ dx)
                self.p = x0[0] + dx[:3]
                self.v = x0[1] + dx[3:6]
                self.R = x0[2] @ so3.exp(dx[6:9])
                self.ba = x0[3] + dx[9:12]
                self.bg = x0[4] + dx[12:15]
                if self.i_td is not None:
                    self.dtd = e0[0] + dx[self.i_td]
                if self.i_m is not None and nz.est_mount:
                    self.phi = e0[1] + dx[self.i_m : self.i_m + 3]
                if self.i_g is not None and nz.est_map:
                    self.off = e0[2] + dx[self.i_g :].reshape(-1, 3)
        except np.linalg.LinAlgError:
            self.p, self.v, self.R, self.ba, self.bg = x0
            self.dtd, self.phi, self.off = e0
            self.skipped += 1
            return dict(nis=np.nan, n=0, weights=np.zeros(0), innov_rms=np.nan)
        IK = identity - K @ hh
        P = IK @ P @ IK.T + (K * Rn) @ K.T
        self._P = (P + P.T) / 2
        if self.shadow:
            # the same gain on the larger error vector; Joseph's form holds for any gain
            Ka = np.zeros((self.ns, len(Rn)))
            Ka[: self.n] = K
            IK = np.eye(self.ns) - Ka @ Ha.reshape(-1, self.ns)
            S = IK @ self._S @ IK.T + (Ka * Rn) @ Ka.T
            self._S = (S + S.T) / 2
        self._open()
        return dict(nis=nis, n=len(uv), weights=w0, innov_rms=rms)
