import numpy as np

from .structs import Imu, ImuModel


def correct(imu: Imu, model: ImuModel) -> Imu:
    """accelerometer moved to the gyro clock, with scale, offset and lever arm taken out; gyro unchanged"""
    t = imu.t
    a = np.stack([np.interp(t + model.lag, t, imu.acc[:, i]) for i in range(3)], 1)
    f = a @ np.asarray(model.S).T + model.b0
    r = np.asarray(model.lever, float)
    if r.any():
        w = imu.gyr
        f = f - np.cross(np.gradient(w, t, axis=0), r) - np.cross(w, np.cross(w, r))
    return Imu(t, f, imu.gyr)
