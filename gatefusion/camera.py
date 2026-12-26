from dataclasses import dataclass, field

import numpy as np


@dataclass
class Lens:
    """Kannala-Brandt fisheye"""

    fx: float
    fy: float
    cx: float
    cy: float
    k: np.ndarray = field(default_factory=lambda: np.zeros(4))
    width: int = 640
    height: int = 480

    def project(self, X, jac=False):
        """X (n, 3) in the camera frame -> pixels (n, 2), and d pixel / d X (n, 2, 3) if asked"""
        X = np.atleast_2d(np.asarray(X, float))
        x, y, z = X[:, 0], X[:, 1], X[:, 2]
        r = np.sqrt(x * x + y * y) + 1e-12
        th = np.arctan2(r, z)
        q = th * th
        k1, k2, k3, k4 = self.k
        d = th * (1 + q * (k1 + q * (k2 + q * (k3 + q * k4))))
        cx, sy = x / r, y / r
        uv = np.stack([self.fx * d * cx + self.cx, self.fy * d * sy + self.cy], 1)
        if not jac:
            return uv
        dd = 1 + q * (3 * k1 + q * (5 * k2 + q * (7 * k3 + q * 9 * k4)))
        rho = r * r + z * z
        t = np.stack([cx * z, sy * z, -r], 1) * (dd / rho)[:, None]
        dr = d / r
        J = np.empty((len(x), 2, 3))
        J[:, 0, 0] = self.fx * (t[:, 0] * cx + dr * sy * sy)
        J[:, 0, 1] = self.fx * (t[:, 1] * cx - dr * cx * sy)
        J[:, 0, 2] = self.fx * t[:, 2] * cx
        J[:, 1, 0] = self.fy * (t[:, 0] * sy - dr * cx * sy)
        J[:, 1, 1] = self.fy * (t[:, 1] * sy + dr * cx * cx)
        J[:, 1, 2] = self.fy * t[:, 2] * sy
        return uv, J

    def unproject(self, uv):
        """pixels (n, 2) -> unit rays (n, 3) in the camera frame"""
        uv = np.atleast_2d(np.asarray(uv, float))
        a, b = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        d = np.sqrt(a * a + b * b)
        th = d.copy()
        k1, k2, k3, k4 = self.k
        for _ in range(20):
            q = th * th
            f = th * (1 + q * (k1 + q * (k2 + q * (k3 + q * k4)))) - d
            th = th - f / (1 + q * (3 * k1 + q * (5 * k2 + q * (7 * k3 + q * 9 * k4))))
        s = np.where(d > 1e-12, np.sin(th) / np.maximum(d, 1e-12), 1.0)
        return np.stack([a * s, b * s, np.cos(th)], 1)
