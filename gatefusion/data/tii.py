"""Read TII Race Against the Machine logs from ROOT/raw/FLIGHT/."""

import os
import zipfile
from dataclasses import dataclass

import numpy as np

from ..filter import Noise
from ..structs import GateObs, Imu, Reference

# m per axis, error of the gate positions of a track where the development flights ask for more than the default
MAP_SIGMA = {"trackRATM": 0.03}


def noise(name):
    """filter settings for a flight: the defaults with the map error of its track"""
    return Noise(map_sigma=MAP_SIGMA.get(name.split("-")[-1], Noise.map_sigma))


def group(name):
    """flights that share a camera mounting"""
    if "p-" in name:
        return "piloted-trackRATM" if "RATM" in name else "piloted"
    return "auto-" + name.split("-")[-1]


@dataclass
class Flight:
    name: str
    t0_us: int
    imu: Imu
    cam_t: np.ndarray  # (K,) image stamps, s
    frame_names: list  # K names without extension
    gates: np.ndarray  # (G, 4, 3) corner positions in the world
    ref: Reference = None
    labels: list = None  # K lists of GateObs, hand labels
    frames_dir: str = None

    def frames_on_disk(self):
        """indices of the images that are on disk"""
        if not self.frames_dir or not os.path.isdir(self.frames_dir):
            return np.zeros(0, int)
        have = {f[:-4] for f in os.listdir(self.frames_dir)}
        return np.array([k for k, n in enumerate(self.frame_names) if n in have], int)

    def frame_path(self, k):
        return os.path.join(self.frames_dir, self.frame_names[k] + ".jpg")


def load(name, root, labels=True):
    d = os.path.join(root, "raw", name)
    u = np.loadtxt(os.path.join(d, f"imu_{name}.csv"), delimiter=",", skiprows=1)
    t0 = int(u[0, 0])
    imu = Imu((u[:, 0] - t0) / 1e6, u[:, 1:4].copy(), u[:, 4:7].copy())
    with open(os.path.join(d, f"camera_{name}.csv"), encoding="utf-8") as file:
        rows = [line.strip().split(",") for line in file.readlines()[1:]]
    cam_t = np.array([(int(r[0]) - t0) / 1e6 for r in rows])
    names = [r[1][:-4] for r in rows]
    g = np.genfromtxt(os.path.join(d, f"gate_corners_{name}.csv"), delimiter=",", skip_header=1, max_rows=200)[
        :, 1:
    ]
    gates = np.nanmedian(g, 0).reshape(-1, 4, 3)
    ref = None
    p = os.path.join(d, f"drone_state_{name}.csv")
    if os.path.exists(p):
        q = np.loadtxt(p, delimiter=",", skiprows=1)
        ref = Reference((q[:, 0] - t0) / 1e6, q[:, 1:4].copy(), q[:, 4:8].copy(), q[:, 8:11].copy())
    lab = None
    p = os.path.join(d, f"label_{name}.zip")
    if labels and os.path.exists(p):
        with zipfile.ZipFile(p) as z:
            idx = {n: k for k, n in enumerate(names)}
            lab = [[] for _ in names]
            for a in z.namelist():
                k = idx.get(os.path.basename(a)[:-4]) if a.endswith(".txt") else None
                if k is None:
                    continue
                for line in z.read(a).decode().strip().splitlines():
                    kp = np.array(line.split(), float)[5:].reshape(4, 3)
                    lab[k].append(GateObs(kp[:, :2] * [640, 480], kp[:, 2] == 2))
    return Flight(name, t0, imu, cam_t, names, gates, ref, lab, os.path.join(root, "frames", name))
