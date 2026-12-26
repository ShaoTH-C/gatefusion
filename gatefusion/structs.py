import json
from dataclasses import dataclass, field

import numpy as np

from . import so3
from .camera import Lens


@dataclass
class Imu:
    t: np.ndarray  # (N,) s
    acc: np.ndarray  # (N, 3) m/s2, specific force in the body
    gyr: np.ndarray  # (N, 3) rad/s


@dataclass
class ImuModel:
    """f(t) = S a_raw(t + lag) + b0 - dw/dt x lever - w x (w x lever)"""

    S: np.ndarray = field(default_factory=lambda: np.eye(3))
    b0: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lag: float = 0.0
    lever: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class Rig:
    lens: Lens
    R_bc: np.ndarray  # camera axes in the body
    t_bc: np.ndarray  # camera centre in the body, m
    td: float = 0.0  # exposure of the image centre minus the image stamp, s
    tr: float = 0.0  # exposure of the bottom row minus that of the top row, s
    imu: ImuModel = field(default_factory=ImuModel)
    R_rb: np.ndarray = field(
        default_factory=lambda: np.eye(3)
    )  # body axes in the reference body: R_wb = R_wr R_rb
    source: str = ""

    def ablate(self, td=True, tr=True, lag=True, scale=True, lever=True):
        """copy with parts of the timing and accelerometer model switched off"""
        m = self.imu
        imu = ImuModel(
            m.S if scale else np.eye(3),
            m.b0 if scale else np.zeros(3),
            m.lag if lag else 0.0,
            m.lever if lever else np.zeros(3),
        )
        return Rig(
            self.lens,
            self.R_bc,
            self.t_bc,
            self.td if td else 0.0,
            self.tr if tr else 0.0,
            imu,
            self.R_rb,
            self.source,
        )

    def to_json(self):
        lens, m = self.lens, self.imu
        return dict(
            lens=dict(
                fx=lens.fx,
                fy=lens.fy,
                cx=lens.cx,
                cy=lens.cy,
                k=list(map(float, lens.k)),
                width=lens.width,
                height=lens.height,
            ),
            q_bc=so3.mat_to_quat(self.R_bc).tolist(),
            t_bc=list(map(float, self.t_bc)),
            td=self.td,
            tr=self.tr,
            imu=dict(
                S=np.asarray(m.S).tolist(), b0=list(map(float, m.b0)), lag=m.lag, lever=list(map(float, m.lever))
            ),
            q_rb=so3.mat_to_quat(self.R_rb).tolist(),
            source=self.source,
        )

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1)

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as file:
            d = json.load(file)
        lens, m = d["lens"], d["imu"]
        return Rig(
            Lens(
                lens["fx"], lens["fy"], lens["cx"], lens["cy"], np.array(lens["k"]), lens["width"], lens["height"]
            ),
            so3.quat_to_mat(d["q_bc"]),
            np.array(d["t_bc"]),
            d["td"],
            d["tr"],
            ImuModel(np.array(m["S"]), np.array(m["b0"]), m["lag"], np.array(m["lever"])),
            so3.quat_to_mat(d["q_rb"]),
            d.get("source", ""),
        )


@dataclass
class GateObs:
    """one gate in one image: corners in the order top-left, top-right, bottom-right, bottom-left as seen"""

    uv: np.ndarray  # (4, 2) px
    vis: np.ndarray  # (4,) bool
    score: np.ndarray = None  # (4,) or None


@dataclass
class PointObs:
    """image points of one image whose 3D positions are known"""

    t: float  # image stamp, s
    uv: np.ndarray  # (n, 2) px
    xyz: np.ndarray  # (n, 3) world, m
    sigma: float = None  # px, None = the filter's own model


@dataclass
class Reference:
    t: np.ndarray  # (M,)
    p: np.ndarray  # (M, 3)
    q: np.ndarray  # (M, 4) x y z w, reference body in the world
    v: np.ndarray  # (M, 3)

    def at(self, t):
        """p (n, 3), R_wr (n, 3, 3), v (n, 3) at times t, linear and slerp"""
        from scipy.spatial.transform import Rotation, Slerp

        t = np.clip(np.atleast_1d(t), self.t[0], self.t[-1])
        p = np.stack([np.interp(t, self.t, self.p[:, i]) for i in range(3)], 1)
        v = np.stack([np.interp(t, self.t, self.v[:, i]) for i in range(3)], 1)
        return p, Slerp(self.t, Rotation.from_quat(self.q))(t).as_matrix(), v


@dataclass
class State:
    t: float
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray  # body in the world
    ba: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    P: np.ndarray = None  # (15, 15) in the order p v theta ba bg, or None for the default start covariance


@dataclass
class Track:
    """filter output, one row per image (after its update)"""

    t: np.ndarray  # (K,) filter time = image stamp + td
    p: np.ndarray  # (K, 3)
    v: np.ndarray  # (K, 3)
    R: np.ndarray  # (K, 3, 3)
    ba: np.ndarray  # (K, 3)
    bg: np.ndarray  # (K, 3)
    P: np.ndarray  # (K, 15, 15)
    n_used: np.ndarray  # (K,) corners used in the update of this image
    frame: np.ndarray  # (K,) index of the image in the flight
    health: dict = field(default_factory=dict)
    nis: np.ndarray = None  # (K,) normalised innovation squared of the update, nan without one
    innov_rms: np.ndarray = None  # (K,) px
    seen: np.ndarray = None  # (K,) gates detected
    matched: np.ndarray = None  # (K,) gates accepted
    td: np.ndarray = None  # (K,) camera delay in use, s
