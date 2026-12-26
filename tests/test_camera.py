import numpy as np

from gatefusion import Lens


def test_jacobian_and_round_trip():
    L = Lens(290, 385, 317, 235, np.array([0.01, 0.1, -0.15, 0.06]))
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-2, 2, (30, 2)), rng.uniform(0.5, 6, 30)]
    uv, J = L.project(X, jac=True)
    for i in range(3):
        d = np.zeros(3)
        d[i] = 1e-6
        assert np.allclose((L.project(X + d) - L.project(X - d)) / 2e-6, J[:, :, i], atol=1e-5)
    ray = L.unproject(uv)
    assert np.allclose(ray, X / np.linalg.norm(X, axis=1, keepdims=True), atol=1e-8)
