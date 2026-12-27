# GateFusion

GateFusion estimates a racing drone's pose, velocity and sensor biases from an IMU and image coordinates of mapped gates. It can also follow landmarks with known IDs. You supply a calibrated camera, a starting state and a map in world coordinates.

At 13 m/s, a drone travels 14.3 cm in the 11 ms between the center exposure and the timestamp in the [simulated course](gatefusion/synth.py). On this course, accounting for that offset reduced mean position RMSE from 15.65 to 2.06 cm. Modeling the exposure time of each row reduced it further to 1.07 cm.

![Camera timing](docs/timing.png)

*Figure 1. Simulated flight through eight gates. Panel (a) compares the image timestamp and the center exposure. Panel (b) repeats the center exposure curve at a finer scale and adds rolling shutter correction. Markers show means over five paired noise seeds. Error bars give one sample standard deviation and can be smaller than the markers.*

## Run a flight

Use Python 3.10 or later. The core requires NumPy and SciPy. The demo generates all of its inputs locally.

```sh
python -m pip install .
gatefusion demo --seed 1 --out track.csv
python examples/quickstart.py
```

The CSV stores time in seconds, position in metres, a body-to-world quaternion in `x,y,z,w` order and world velocity in m/s. The Python interface also returns the biases, covariance and per-frame update diagnostics.

```python
import gatefusion as gf
from gatefusion.synth import Truth, demo_course, synth

rig, gates, path = demo_course(T=5.0, speed=7.0)
truth = Truth(path, rig)
ref = truth.reference()
imu, times, corners = synth(
    path, rig, gates, cam_rate=30, noise=gf.Noise(), seed=1, truth=truth
)

p, R, v = ref.at(times[0])
start = gf.State(times[0], p[0], v[0], R[0] @ rig.R_rb)
track = gf.run(imu, rig, start, cam_t=times, detections=corners, gates=gates)
print(gf.score(track, ref, rig)["pos"], "m")
print(track.health["updated"], "updates in", len(track.t), "frames")
```

### Use your own observations

| Input | Convention |
|---|---|
| `Imu(t, acc, gyr)` | Increasing timestamps in seconds. Specific force in m/s² and angular velocity in rad/s are `N × 3` body-frame arrays. |
| `Rig(lens, R_bc, t_bc, td, tr)` | Camera axes in the body and camera center in body metres. Camera axes point right, down and forward. `Lens` uses four Kannala–Brandt coefficients. |
| `State(t, p, v, R)` | Body position, velocity and body-to-world rotation. World z points up. The default initial biases are zero. |
| `gates` | `G × 4 × 3` array of world coordinates in metres. The matcher infers top and bottom corners from height. |
| `detections[k]` | List of `GateObs(uv, vis)` for image `k`. Supply four pixel pairs in top-left, top-right, bottom-right, bottom-left order and a four-element Boolean visibility mask. Use an empty list for no detections or `None` for an unprocessed frame. |

If IDs give the 3D coordinates directly, build one `PointObs(t, uv, xyz)` per image and call `gf.run_points(imu, rig, start, observations)`. [The mapped point example](examples/points_with_ids.py) uses a global shutter and an array of tags.

For a detector that uses a predicted pose, pass a function `detections(k, filter, gap)`. The runner calls it after IMU propagation. `gap` is the elapsed time in seconds since the last accepted update or initialization. Images whose center exposure falls at or before the current state time are skipped. `track.frame` maps each output row back to its input index.

## Estimator

![Estimator feedback](docs/estimator.png)

*Figure 2. One frame of the [gate runner](gatefusion/runner.py). The next prediction starts from the updated state or, when no gate matches, the propagated state. Both paths produce a track row. A row with `track.n_used == 0` carries no visual correction.*

**IMU prediction.** The [error-state Kalman filter](gatefusion/filter.py) carries position, velocity, a right rotation error and two bias vectors. The 15 × 15 covariance in `track.P[k]` uses that order. For corrected specific force $f$ and angular rate $\omega$, the nominal state evolves as

$$
\dot p=v,\qquad
\dot v=R(f-b_a)+g,\qquad
\dot R=R[\omega-b_g]_\times .
$$

[IMU correction](gatefusion/imu.py) resamples the accelerometer on the gyro clock and applies a scale matrix, an offset and an optional lever-arm correction. The filter integrates each sample and propagates covariance over the span between images.

**Exposure time.** For image stamp $t_k$, measured row $y$ and image height $H$, the camera model uses

$$
t_y=t_k+t_d+t_r\left(\frac{y}{H}-\frac12\right),\qquad
X_c=R_{bc}^{\mathsf T}\left[R(t_y)^{\mathsf T}(X_w-p(t_y))-t_{bc}\right].
$$

Here $t_d$ is center exposure minus image stamp and $t_r$ is bottom exposure minus top exposure, both in seconds. Set `tr=0` for a global shutter. Each projection uses constant velocity and angular rate about the center exposure. The [lens model](gatefusion/camera.py) maps $X_c$ to pixels.

![Corner timing](docs/corners.svg)

*Figure 3. The blue markers show corner indices in `GateObs.uv`. The [simulated camera](gatefusion/synth.py) scans from bottom to top. In this frame at 13 m/s, corner 2 is exposed 5.78 ms before corner 0.*

**Association and update.** For each detection with at least two visible corners, the [matcher](gatefusion/match.py) tries both faces of each candidate gate. It ranks the stacked pixel residual $e$ by

$$
d^2=e^{\mathsf T}(J P J^{\mathsf T}+V)^{-1}e .
$$

The default test uses the 99.9th percentile of a chi-square distribution with two degrees of freedom per visible corner. The best candidate must beat the next distinct hypothesis by at least 9 in squared distance. A fully visible gate that fails the distance test triggers a search over all 24 corner orders. After more than 0.30 s of rejected detections the hybrid matcher can also accept a match by pixel distance. This fallback can confuse similar gates after a long gap.

The update relinearizes once and applies Huber weights to individual corner residuals. By default, `Noise(report="consider")` tracks the effect of constant camera mounting and gate location errors on the reported covariance while retaining the original gain. Use `report="schmidt"` to include those errors in the gain calculation.

## Reproduce the timing experiment

```sh
python -m pip install ".[dev]"
python bench/timing.py
python bench/figures.py
```

[The experiment](bench/timing.py) sweeps horizontal speeds from 3 to 13 m/s in steps of 2 m/s on a 5 m radius circle. Each five-second trajectory has a 500 Hz IMU, a 30 Hz camera, 2 px noise per visible coordinate and the default IMU noise model. The simulated camera has $t_d=-11$ ms and $t_r=-9.5$ ms.

For each speed and seed (0–4), all three estimators see the same IMU samples and noisy corners. The stamp model sets both offsets to zero. The center model sets only the row time to zero. Each run starts at the known pose and velocity and scores 145 output frames at the estimator's own timestamps. Position RMSE is the square root of the mean squared 3D error norm. The table averages these per-run errors at 13 m/s.

| Timing model | Position (cm) | Attitude (°) | Velocity (m/s) |
|---|---:|---:|---:|
| Image stamp | 15.65 | 1.552 | 0.417 |
| Center time | 2.06 | 0.201 | 0.087 |
| Row time | 1.07 | 0.124 | 0.071 |

The [90 trial records](bench/timing.csv) contain all three errors and the visual update counts. Every scored frame received an update. The sweep isolates timing with a known rig and exact map. It leaves detector failures and long occlusions out of the simulation. [The figure script](bench/figures.py) uses local Times New Roman and Arial fonts where available, with open font alternatives.

## Recorded flights

These archived measurements use hand-labelled gate corners from the [TII Race Against the Machine dataset](https://github.com/tii-racing/drone-racing-dataset) by Bosello et al. Each flight uses a rig fitted on a different flight. The reference initializes the filter 20 ms after the first image timestamp. Whole-flight errors use the original reference timestamps without trajectory alignment or a fitted time shift.

| Course | Rig fit | Evaluation flight | Position (m) | Attitude (°) | Velocity (m/s) | Position above 3 m/s (m) |
|---|---|---|---:|---:|---:|---:|
| Ellipse | 01A | 05A | 0.078 | 1.13 | 0.142 | 0.050 |
| Ellipse | 01A | 06A | 0.100 | 1.21 | 0.144 | 0.045 |
| Lemniscate | 08A | 11A | 0.067 | 2.51 | 0.109 | 0.063 |
| Lemniscate | 08A | 12A | 0.055 | 2.56 | 0.096 | 0.051 |
| Race track | 13A | 17A | 0.113 | 1.33 | 0.151 | 0.074 |
| Race track | 13A | 18A | 0.149 | 1.83 | 0.205 | 0.106 |
| **Mean** | | | **0.094** | **1.76** | **0.141** | **0.065** |

The mean weights each flight equally. The last column retains frames where reference speed exceeds 3 m/s. These values measure estimation with supplied corners and a known gate map.

**Development and evaluation.** Flights 13A–16A informed the race-track gate uncertainty of 0.03 m per axis. Other courses use 0.02 m. Earlier association comparisons included 05A, 06A and 17A. The six-flight table is a retrospective comparison. An independent test requires new flights kept out of design and tuning.

**Covariance during gaps.** A separate diagnostic aligns the reference clock and body axes for each flight. Within the interval from the first to the last reference speed above 2 m/s on 18A, the mean normalized squared position error was 10.48 over 203 frames in gaps of at least 0.30 s without a visual update. Outside those gaps it was 5.66 over 1,900 frames. The nominal expectation is 3 for a three-component error. The reported position covariance is too small on this flight.

### Evaluate local logs

Keep each flight in `DATA/raw/FLIGHT/` with `imu_FLIGHT.csv`, `camera_FLIGHT.csv`, `gate_corners_FLIGHT.csv`, `drone_state_FLIGHT.csv` and `label_FLIGHT.zip`. The [loader](gatefusion/data/tii.py) reads the 640 × 480 annotations directly. The dataset is distributed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Provide the initial lens and camera position in a JSON file created with `Rig.save`. [Calibration](gatefusion/calib.py) estimates the camera orientation from complete gates, fits timing and projection parameters to the labelled corners, and fits the accelerometer model against the reference motion. Weak excitation combined with noisy accelerometer samples can bias the estimated scale.

```sh
gatefusion calibrate flight-01a-ellipse --root DATA --nominal nominal.json --pool --out rigs
gatefusion run flight-05a-ellipse --root DATA --rig rigs/auto-ellipse.json --out track.csv
python bench/flights.py --root DATA --rigs rigs flight-05a-ellipse
```

With a single input flight, `--pool` writes the group filename. Repeat calibration separately for `flight-08a-lemniscate` and `flight-13a-trackRATM` with the corresponding nominal rigs. Then run `python bench/flights.py --root DATA --rigs rigs --gaps` to score all six flights and print the gap diagnostics. The [scoring script](bench/flights.py) checks the calibration source recorded in each rig. The archived calibration files are external inputs. A fresh fit can change the scores.

## Tests

```sh
python -m pip install ".[dev,fast]"
python -m pytest -q
```

The `fast` extra adds Numba. Without it, the filter uses NumPy and the compiled-path comparisons skip. Use `-m "not slow"` to omit the twenty-seed covariance experiment. A strict expected failure records the accelerometer scale bias on a slow, noisy flight.

[MIT license](LICENSE)
