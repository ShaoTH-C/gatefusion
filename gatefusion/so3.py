import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def exp(w):
    """rotation matrix of the rotation vector w"""
    w = np.asarray(w, float)
    a2 = float(w @ w)
    K = skew(w)
    if a2 < 1e-14:
        return np.eye(3) + K + K @ K / 2
    a = np.sqrt(a2)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a2 * K @ K


def log(R):
    """rotation vector of R"""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-7:
        return v / 2
    if np.pi - a < 1e-5:
        # near pi the antisymmetric part vanishes, take the axis from the diagonal
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        ax = B[:, i] / np.sqrt(B[i, i])
        if ax @ v < 0:
            ax = -ax
        return a * ax
    return a / (2 * np.sin(a)) * v


def quat_to_mat(q):
    """q = x y z w, also (N, 4)"""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(R):
    """x y z w with w >= 0"""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.empty(4)
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return q if q[3] >= 0 else -q
