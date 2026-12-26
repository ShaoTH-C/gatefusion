import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.spatial.transform import Rotation, Slerp

from . import so3
from .filter import G_W, exps
from .match import gate_orders
from .structs import GateObs, Imu, Reference


class Truth:
    """a trajectory close to the reference that a sampled IMU describes exactly: world acceleration and body rate constant over each IMU interval

    acceleration from a smoothing spline through the reference positions, rate from the reference attitude over a 12 ms baseline"""

    def __init__(self, ref: Reference, rig, imu_rate=500, cutoff_hz=8.0):
        h = 1.0 / imu_rate
        keep = np.r_[True, np.diff(ref.t) > 0]
        rt = ref.t[keep]
        t = np.arange(rt[0] + 0.05, rt[-1] - 0.05, h)
        mid = t[1:] - h / 2
        lam = (1 / np.median(np.diff(rt))) / (2 * np.pi * cutoff_hz) ** 4
        spl = [make_smoothing_spline(rt, ref.p[keep, i], lam=lam) for i in range(3)]
        self.aw = np.stack([s.derivative(2)(mid) for s in spl], 1)
        rot = Slerp(rt, Rotation.from_quat(ref.q[keep]) * Rotation.from_matrix(rig.R_rb))
        self.w = (rot(mid - 0.006).inv() * rot(mid + 0.006)).as_rotvec() / 0.012
        v0 = np.array([s.derivative(1)(t[0]) for s in spl])
        p0 = np.array([s(t[0]) for s in spl])
        self.v = np.vstack([v0, v0 + np.cumsum(self.aw, 0) * h])
        self.p = np.vstack([p0, p0 + np.cumsum(self.v[:-1] * h + self.aw * (h * h / 2), 0)])
        R = np.empty((len(t), 3, 3))
        R[0] = rot(t[0]).as_matrix()
        for j in range(1, len(t)):
            R[j] = R[j - 1] @ so3.exp(self.w[j - 1] * h)
        self.t, self.R, self.h, self.rig = t, R, h, rig
        self.f = np.einsum("nji,nj->ni", R[:-1], self.aw - G_W)
        self._det = {}

    def pose(self, t):
        """p, v, R at times t"""
        j = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        dt = (t - self.t[j])[:, None]
        p = self.p[j] + self.v[j] * dt + self.aw[j] * (dt * dt / 2)
        return p, self.v[j] + self.aw[j] * dt, self.R[j] @ exps(self.w[j] * dt)

    def reference(self) -> Reference:
        """the truth in the form of a motion-capture log (reference body in the world)"""
        return Reference(self.t, self.p, Rotation.from_matrix(self.R @ self.rig.R_rb.T).as_quat(), self.v)

    def imu(self):
        """noise-free raw stream: what the sensor of this rig would log (lever arm not modelled)"""
        m = self.rig.imu
        t = self.t[1:]
        f = np.stack([np.interp(t - m.lag, t, self.f[:, i]) for i in range(3)], 1)
        return Imu(t, (f - m.b0) @ np.linalg.inv(m.S).T, self.w.copy())

    def detections(self, gates, cam_t, far=12.0, rig=None):
        """noise-free gate corners per image, each corner at the pose of its own row time; rig: another camera on the same body"""
        rig = rig or self.rig
        L = rig.lens
        gates = np.asarray(gates, float)
        G = len(gates)
        orders = gate_orders(gates)
        X = np.tile(gates.reshape(1, -1, 3), (len(cam_t), 1, 1)).reshape(-1, 3)
        tc = np.repeat(cam_t + rig.td, G * 4)
        rows = np.full(len(X), L.height / 2)
        for _ in range(4):
            p, _, R = self.pose(tc + rig.tr * (rows / L.height - 0.5))
            Xc = (np.einsum("nji,nj->ni", R, X - p) - rig.t_bc) @ rig.R_bc
            uv = L.project(Xc)
            rows = np.clip(uv[:, 1], 0, L.height)
        uv = uv.reshape(-1, G, 4, 2)
        Xc = Xc.reshape(-1, G, 4, 3)
        ok = (Xc[..., 2] > 0.1).all(2) & (np.linalg.norm(Xc.mean(2), axis=2) < far)
        ins = (uv[..., 0] > 0) & (uv[..., 0] < L.width) & (uv[..., 1] > 0) & (uv[..., 1] < L.height)
        pc, _, _ = self.pose(cam_t + rig.td)
        out = []
        for k in range(len(cam_t)):
            row = []
            for m in np.where(ok[k] & (ins[k].sum(1) >= 2))[0]:
                o = orders[m, 0]
                c = gates[m][o]
                # top-left to top-right crossed with top-left to bottom-left points away from the camera
                if np.cross(c[1] - c[0], c[3] - c[0]) @ (c.mean(0) - pc[k]) < 0:
                    o = orders[m, 1]
                row.append(GateObs(uv[k, m][o].copy(), ins[k, m][o].copy()))
            out.append(row)
        return out


def synth(ref, rig, gates, *, imu_rate=500, cam_rate=120, noise, seed, truth=None):
    """IMU samples and gate detections along the reference: (Imu, cam_t, detections)

    noise: a Noise; sa, sg (white densities), sba, sbg (bias walks) and sp (px per axis) are used.
    td, tr, lag, scale and offset come from the rig. Pass a Truth to reuse the noise-free part over seeds."""
    tru = truth or Truth(ref, rig, imu_rate)
    rng = np.random.default_rng(seed)
    key = (id(gates), cam_rate)
    if key not in tru._det:
        cam_t = np.arange(tru.t[0] + 0.02, tru.t[-1] - 0.02, 1.0 / cam_rate)
        tru._det[key] = cam_t, tru.detections(gates, cam_t), tru.imu()
    cam_t, clean, imu = tru._det[key]
    n, h = len(imu.t), tru.h
    acc = (
        imu.acc
        + rng.normal(0, noise.sa / np.sqrt(h), (n, 3))
        + np.cumsum(rng.normal(0, noise.sba * np.sqrt(h), (n, 3)), 0)
    )
    gyr = (
        imu.gyr
        + rng.normal(0, noise.sg / np.sqrt(h), (n, 3))
        + np.cumsum(rng.normal(0, noise.sbg * np.sqrt(h), (n, 3)), 0)
    )
    dets = [[GateObs(d.uv + rng.normal(0, noise.sp, (4, 2)), d.vis) for d in row] for row in clean]
    return Imu(imu.t, acc, gyr), cam_t, dets


def demo_course(n=8, radius=5.0, size=1.5, T=8.0, speed=7.0, rate=500):
    """a made-up course for trying the filter without the dataset: rig, gates on a circle, reference flying through them"""
    from .camera import Lens
    from .structs import Rig

    R_bc = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]) @ so3.exp(np.array([0.3, 0, 0]))
    rig = Rig(
        Lens(290, 385, 317, 235, np.array([0.01, 0.1, -0.15, 0.06])),
        R_bc,
        np.array([0.08, 0, 0.03]),
        td=-0.011,
        tr=-0.0095,
    )
    gates = []
    for a in np.arange(n) * 2 * np.pi / n:
        c = np.array([radius * np.cos(a), radius * np.sin(a), 1.6])
        r = np.array([np.cos(a), np.sin(a), 0]) * size / 2
        u = np.array([0, 0, size / 2])
        gates.append([c - r + u, c + r + u, c + r - u, c - r - u])
    t = np.arange(0, T, 1.0 / rate)
    om = speed / radius
    a = om * t
    p = np.stack([radius * np.cos(a), radius * np.sin(a), 1.6 + 0.2 * np.sin(0.7 * a)], 1)
    v = np.stack([-speed * np.sin(a), speed * np.cos(a), 0.14 * om * np.cos(0.7 * a)], 1)
    q = (Rotation.from_rotvec(np.outer(a + np.pi / 2, [0, 0, 1])) * Rotation.from_rotvec([-0.6, 0, 0])).as_quat()
    return rig, np.array(gates), Reference(t, p, q, v)
