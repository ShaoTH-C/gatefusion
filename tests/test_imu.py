import numpy as np

from gatefusion import Imu, ImuModel, correct


def test_known_scale_offset_lag():
    t = np.arange(0, 4, 0.002)

    def f(t):
        return np.stack([3 * np.sin(2 * t), 2 * np.cos(3 * t) + 9.8, t * (4 - t)], 1)

    S = np.array([[1.05, 0.02, 0], [0, 0.9, 0.01], [0.03, 0, 1.1]])
    b0, lag = np.array([0.3, -0.2, 0.5]), 0.016
    raw = (f(t - lag) - b0) @ np.linalg.inv(S).T
    gyr = np.zeros((len(t), 3))
    out = correct(Imu(t, raw, gyr), ImuModel(S, b0, lag))
    m = t < t[-1] - 0.05
    assert np.abs(out.acc[m] - f(t)[m]).max() < 1e-4
    assert out.gyr is gyr


def test_lever_arm():
    t = np.arange(0, 2, 0.002)
    w = np.stack([0 * t, 0 * t, 2 + np.sin(3 * t)], 1)
    r = np.array([0.1, 0, 0])
    al = np.stack([0 * t, 0 * t, 3 * np.cos(3 * t)], 1)
    at_sensor = np.cross(al, r) + np.cross(w, np.cross(w, r))
    out = correct(Imu(t, at_sensor, w), ImuModel(lever=r))
    assert np.abs(out.acc[5:-5]).max() < 1e-3
