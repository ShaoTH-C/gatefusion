import numpy as np
from scipy.spatial.transform import Rotation

from gatefusion import so3


def test_exp_log_against_scipy():
    rng = np.random.default_rng(0)
    for w in rng.normal(0, 1, (20, 3)):
        R = so3.exp(w)
        assert np.allclose(R, Rotation.from_rotvec(w).as_matrix(), atol=1e-12)
        assert np.allclose(so3.log(R), w, atol=1e-9)
        assert np.allclose(so3.quat_to_mat(so3.mat_to_quat(R)), R, atol=1e-12)


def test_small_and_near_pi():
    assert np.allclose(so3.exp(np.array([1e-9, 0, 0])), np.eye(3), atol=1e-8)
    w = np.array([0, np.pi - 1e-7, 0])
    assert np.allclose(so3.exp(so3.log(so3.exp(w))), so3.exp(w), atol=1e-6)
