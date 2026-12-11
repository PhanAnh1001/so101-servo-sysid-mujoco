# SO-101 servo identification in MuJoCo: at 30 Hz, delay + offset is enough

**From recorded LeRobot teleoperation data (no servo hardware), a per-joint MuJoCo servo model for the SO-101 (STS3215) cuts held-out tracking RMS by 57-94 % vs a default actuator on 5 of 6 joints. But a 2-parameter model, ~133 ms command delay (4 frames) plus calibration offset, already explains most of it: MuJoCo dynamics add only 6-14 % on a second dataset, and kp is not identifiable.** Simulation against recorded data, not a hardware acceptance test.

## Key results

Held-out RMS, LeRobot normalised units (-100..100), lower is better.

| Joint | Default actuator | Delay+offset (2 params) | Identified MuJoCo (6 params) |
|---|---|---|---|
| shoulder_pan | 4.741 | 0.345 | 0.278 |
| shoulder_lift | 3.423 | 0.640 | 0.595 |
| elbow_flex | 3.223 | 1.715 | 1.399 |
| wrist_flex | 2.009 | 0.491 | 0.393 |
| wrist_roll | 2.149 | 0.256 | 0.211 |
| gripper | 2.826 | 2.443 | 2.007 |

Dataset 1 `lerobot/svla_so101_pickplace`, train episodes 0-34, test 35-49 (3,996 frames). Sources: [out/results.json](out/results.json); delay+offset from [delay_offset_baseline.py](delay_offset_baseline.py) (not stored in JSON).

Pre-registered gates:

| Test | Gate | Outcome |
|---|---|---|
| Week 1: MuJoCo vs default actuator | >= 30 % on >= 4/6 joints | 57-94 % on 5/6, **pass** |
| Week 2: transfer to `youliangtan/so101-table-cleanup` (other operator, task), only offset refit; MuJoCo vs delay+offset | >= 10 % on >= 4/6 joints | 6.1-14.0 %, 2/6, **STOP** |
| Identifiability: refit with seeds 1-2 | - | kp changes up to 5x with nearly unchanged RMS |

Takeaway for sim-to-real on hobby servo arms at 30 Hz: model the delay and the calibration offset first; do not read fitted kp or damping as physical constants.

## What is new vs prior work

- BAM, Better Actuator Models ([arXiv:2410.08650](https://arxiv.org/abs/2410.08650); [actuators page](https://bam.readthedocs.io/en/latest/actuators.html)) provides `feetech_sts3215` models but publishes no SO-101 sim-to-real error comparable to this one. No direct comparison was run: BAM needs radians, velocity, voltage, firmware kp and a load model that 30 Hz LeRobot datasets lack.
- **Added here:** a held-out error benchmark on public SO-101 data with a strong 2-parameter baseline, a pre-registered transfer test on a second dataset, and a negative result (dynamics do not pay off at 30 Hz; kp unidentifiable).

## Reproduce

Python 3.11, `pip install -r requirements.txt huggingface_hub`, then:

```sh
huggingface-cli download lerobot/svla_so101_pickplace --repo-type dataset \
  --revision f641879e22172be7e8161d5e6c1503c2d2feb657 --local-dir data/svla_so101_pickplace
python run_sysid.py data/svla_so101_pickplace --out out/results.json   # about 7-11 min on 2 CPU cores
python delay_offset_baseline.py data/svla_so101_pickplace
```

Week 2 (Docker, 2 CPUs, 3 GB, about 17 min): see [Reproduce week 2](#reproduce-week-2). Tests: `python -m pytest -q tests`. No GPU or robot needed.

## Limitations

- Simulation against recorded data only; 30 Hz cannot resolve dynamics above about 15 Hz.
- Identifies the STS3215 closed position loop plus bus latency, not the bare motor; gravity and load lumped into an offset.
- Normalised units only (week-2 units inferred from value range); voltage and firmware settings unknown.
- One arm per dataset; absolute RMS is 2-3x higher on dataset 2 for both models, unexplained (delay not refit).
- Gripper misses the 30 % gate, probably due to contact blocking (inference, not tested).

## License and data

Code and results: MIT ([LICENSE](LICENSE)). `lerobot/svla_so101_pickplace` is Apache-2.0; `youliangtan/so101-table-cleanup` used for evaluation only. Neither dataset is redistributed.

## Details

The sections below are the full write-up behind the summary above.

## Data and split

- **Dataset:** [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace),
  revision `f641879e22172be7e8161d5e6c1503c2d2feb657`, downloaded 2026-12-10. 50 episodes, 11,939 frames, 30 fps.
  - `action`: leader arm position, used as the command.
  - `observation.state`: measured follower arm position (STS3215 servos).
  - Units: LeRobot normalised units, -100..100 (gripper 0..100).
- **Split (fixed before fitting):** episodes 0-34 for identification, episodes 35-49 held out (3,996 frames).

## Model

- **Each joint** is an independent MuJoCo hinge with unit inertia (`armature=1`), with:
  - a `position` actuator with gain `kp`;
  - joint `damping` and `frictionloss`;
  - before the actuator: a pure dead time `delay_frames`, a command `deadband` (the previous target is held
    until the command moves more than the band), and an `offset` that lumps leader/follower calibration offset
    and gravity sag.
  - Physics step 1/300 s, 10 substeps per frame. Code: [servo_model.py](servo_model.py).
- **Two reference baselines:**
  - **Ideal tracking:** `state[t+1] = action[t]`.
  - **Default actuator:** kp=100, damping=20 (critically damped), no delay, deadband, friction or offset.
    These values were chosen by hand, not taken from a published model.
- **Fitting:** open-loop simulation over each full recorded command sequence, starting from the real state at
  frame 0, scored by RMS against the real state (not one-step prediction). Random search over 128 candidates,
  then 10 rounds x 128 candidates of local refinement, seed 0. kp is bounded to 1..2000 for stability.

## Results

Held-out RMS on episodes 35-49, LeRobot normalised units, from [out/results.json](out/results.json).

| Joint | Ideal | Default | Identified | Reduction vs default | Reduction vs ideal | >= 30 %? |
|---|---|---|---|---|---|---|
| shoulder_pan | 6.007 | 4.741 | 0.278 | 94.1 % | 95.4 % | yes |
| shoulder_lift | 4.591 | 3.423 | 0.595 | 82.6 % | 87.0 % | yes |
| elbow_flex | 4.308 | 3.223 | 1.399 | 56.6 % | 67.5 % | yes |
| wrist_flex | 2.749 | 2.009 | 0.393 | 80.5 % | 85.7 % | yes |
| wrist_roll | 2.799 | 2.149 | 0.211 | 90.2 % | 92.5 % | yes |
| gripper | 3.648 | 2.826 | 2.007 | 29.0 % | 45.0 % | no |

Identified parameters (kp and damping are per unit inertia):

| Joint | Delay (frames) | kp | damping | frictionloss | deadband | offset |
|---|---|---|---|---|---|---|
| shoulder_pan | 2 | 1391.6 | 71.6 | 13.33 | 0.41 | -0.08 |
| shoulder_lift | 2 | 860.7 | 45.3 | 17.37 | 0.34 | 0.71 |
| elbow_flex | 1 | 2000 (ceiling) | 178.3 | 14.78 | 2.58 | 1.53 |
| wrist_flex | 2 | 2000 (ceiling) | 101.7 | 20.07 | 0.22 | 0.11 |
| wrist_roll | 1 | 510.7 | 42.1 | 5.66 | 0.18 | -0.10 |
| gripper | 1 | 1859.2 | 208.4 | 12.33 | 1.67 | 1.35 |

- **Delay** of 1-2 frames (33-67 ms) in the MuJoCo model explains most of the error. Ideal tracking is worse
  than the default actuator because the default actuator also introduces lag.
- **Deadband** is largest at the elbow (2.58 units).
- **Gripper** probably fails because it closes on objects and is blocked by contact, which a free hinge cannot
  represent. This is an inference, not tested.

## Delay+offset baseline

[delay_offset_baseline.py](delay_offset_baseline.py) fits a two-parameter model per joint,
`state[t] = action[t - d] + offset`, with d in 0..7 frames and offset as the mean residual, on episodes 0-34,
then reports RMS on episodes 35-49. It drops the first d frames of each episode (60 of 3,996 frames), so it is
not a frame-for-frame identical comparison. Its output is not stored in `out/results.json`.

| Joint | Delay+offset (2 params) | Identified MuJoCo (6 params) | Extra reduction from dynamics |
|---|---|---|---|
| shoulder_pan | 0.345 (d=4) | 0.278 | 19 % |
| shoulder_lift | 0.640 (d=4, offset 0.82) | 0.595 | 7 % |
| elbow_flex | 1.715 (d=4, offset 1.55) | 1.399 | 18 % |
| wrist_flex | 0.491 (d=4) | 0.393 | 20 % |
| wrist_roll | 0.256 (d=4) | 0.211 | 18 % |
| gripper | 2.443 (d=4, offset 1.24) | 2.007 | 18 % |

- Most of the sim-to-real gap is delay and calibration offset, not servo dynamics: the delay+offset model
  closes about 85-95 % of the gap between ideal tracking and the identified model.
- MuJoCo parameters are poorly identifiable at 30 Hz: the MuJoCo delay (1-2 frames) plus first-order lag adds
  up to the 4 frames of the pure-delay model. Do not read kp or damping as physical constants.

## Generalisation to a second dataset (week 2)

- **Dataset:** [`youliangtan/so101-table-cleanup`](https://huggingface.co/datasets/youliangtan/so101-table-cleanup),
  revision `f9b5e3f004d4dceee8bc8efbaf55cd013e46b707`, downloaded 2026-12-10 (parquet and meta only).
  80 episodes, 46,963 frames, 30 fps, `so101_follower`, LeRobot v2.1. Task: pick a pen, marker, tape or
  scissors and put it in a pen holder. Different operator and task from week 1.
- **Units:** `meta/info.json` (v2.1) has no normalisation mode. Units are inferred as -100..100 (gripper
  0..100) because `action` reaches exactly -100/100 on three joints and the gripper stays in 0..57.5. This is an
  inference from the data, not metadata.
- **Metadata mismatch:** `info.json` says `total_frames` 47,513; the parquet files and `episodes.jsonl` give
  46,963. Episodes 23 and 24 (fit half) have only 3 frames and contribute no frame with t >= 4.
- **Pre-registered test:** keep every week-1 parameter (MuJoCo: delay, kp, damping, frictionloss, deadband;
  baseline: d = 4) and refit only the per-joint offset on episodes 0-39; score RMS on episodes 40-79
  (18,421 frames), both models on the same frames t >= 4. CONTINUE if MuJoCo beats delay+offset by >= 10 % on
  >= 4 of 6 joints, else STOP. Code: [week2.py](week2.py).
- **Sanity check first:** rerunning both models on the week-1 held-out episodes with the new code matches the
  week-1 numbers within 0.24 % (tolerance 1 %).

Held-out RMS on episodes 40-79, normalised units, from [out/results_week2.json](out/results_week2.json).

| Joint | Delay+offset | Week-1 MuJoCo | MuJoCo better by | >= 10 %? | Offset MuJoCo / baseline |
|---|---|---|---|---|---|
| shoulder_pan | 0.498 | 0.457 | 8.2 % | no | -0.00 / -0.01 |
| shoulder_lift | 1.451 | 1.363 | 6.1 % | no | 1.25 / 1.24 |
| elbow_flex | 1.678 | 1.451 | 13.5 % | yes | 1.24 / 1.39 |
| wrist_flex | 1.345 | 1.241 | 7.8 % | no | 0.27 / 0.27 |
| wrist_roll | 0.530 | 0.480 | 9.5 % | no | -0.02 / -0.02 |
| gripper | 3.554 | 3.055 | 14.0 % | yes | 1.88 / 1.87 |

**Verdict: STOP (2/6 joints pass).** The direction holds (MuJoCo better on every joint) but the size does not.

![Week-2 held-out RMS per joint](out/week2.png)

### Identifiability: refits with other seeds and kp cap

Week-1 refit with the same budget (128 + 10 x 128 candidates, 289-300 s each). Cells: held-out RMS on week-1
episodes 35-49 / kp.

| Joint | Seed 0, cap 2000 (week 1) | Seed 1, cap 2000 | Seed 2, cap 2000 | Seed 0, cap 10000 |
|---|---|---|---|---|
| shoulder_pan | 0.278 / 1392 | 0.323 / 608 | 0.344 / 744 | 0.265 / 2215 |
| shoulder_lift | 0.595 / 861 | 0.619 / 1089 | 0.613 / 973 | 0.603 / 2283 |
| elbow_flex | 1.399 / 2000 (cap) | 1.534 / 1243 | 1.418 / 241 | 1.399 / 2587 |
| wrist_flex | 0.393 / 2000 (cap) | 0.339 / 710 | 0.384 / 532 | 0.383 / 4254 |
| wrist_roll | 0.211 / 511 | 0.195 / 832 | 0.214 / 803 | 0.189 / 10000 (cap) |
| gripper | 2.007 / 1859 | 2.004 / 692 | 2.013 / 249 | 2.274 / 294 |

The objective is nearly flat in kp: kp changes up to 5x across seeds with similar RMS, and the seed-to-seed
spread (up to about 0.13 RMS) is the same size as the gain from dynamics over the baseline. Part of the 6-14 %
gain may come from extra free parameters rather than real servo dynamics.

### Week-2 limitations

- **Absolute RMS is 2-3x higher** on the new dataset for both models (for example wrist_flex 0.39 -> 1.24).
  Neither model explains it. Untested hypotheses: faster teleoperation, different calibration or load. The
  delay was fixed at d = 4 and not refit, so a different delay on the second arm is not ruled out; refitting d
  is the cheapest next test.
- One extra dataset only: one arm, one operator, four similar pick-and-place tasks. Servo voltage and firmware
  settings are unknown for both datasets.
- Offset fit differs slightly: MuJoCo uses a grid (+-10 around the mean residual, step 0.2 then 0.01), the
  baseline uses the closed-form mean.
- `out/week2.png` was regenerated from this repository with `week2.py gate`; the gate JSON matched
  `out/results_week2.json` field by field except `elapsed_s`, and the 6 unit tests passed.

### Reproduce week 2

Download `meta/` and `data/chunk-000/episode_0000NN.parquet` (NN = 00-79) of the dataset at the pinned
revision, then (Docker, 2 CPUs, 3 GB; about 17 min in the original run):

```sh
WEEK1_DATA=data/svla_so101_pickplace WEEK2_DATA=data/so101-table-cleanup sh run_week2.sh
```

The script runs the unit tests, `week2.py gate` (sanity check and transfer test), then three `week2.py refit`
runs (seeds 1 and 2, and seed 0 with kp cap 10000).

## Limitations (details)

- **Sample rate:** 30 Hz data cannot resolve dynamics above about 15 Hz; kp and damping are equivalent
  parameters at this time scale.
- **What is identified:** the closed position loop inside the STS3215 plus bus read/write latency, not the bare
  motor.
- **Units:** normalised units only. The mapping from 4096 steps/rev to -100..100 depends on the arm's
  calibration, which is not published with the dataset.
- **Gravity and load** are lumped into a constant offset; no full arm model, real masses or joint coupling.
- **Not modelled:** velocity limits. kp is at the ceiling on 2 joints.
- **Data scope:** one arm, one pick-and-place task, one operator; the held-out episodes share task, operator and
  recording session with the training episodes, so generalisation to other motions or loads is untested.
- **Single seed** (0). Two runs gave identical `out/results.json` (deterministic for seed 0).
- **Baseline strength:** the default actuator is a weak baseline; compare against the delay+offset baseline.

## Reproduce (full details)

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt huggingface_hub
huggingface-cli download lerobot/svla_so101_pickplace --repo-type dataset \
  --revision f641879e22172be7e8161d5e6c1503c2d2feb657 --local-dir data/svla_so101_pickplace
python -m pytest -q tests
python run_sysid.py data/svla_so101_pickplace --out out/results.json
python delay_offset_baseline.py data/svla_so101_pickplace
```

The original run used Python 3.11 with unpinned `mujoco numpy pandas pyarrow`; exact versions were not
recorded. Tests were re-run with mujoco 4.1.0 and numpy 2.5.5.

## Related work

- BAM, Better Actuator Models (Duclusaud et al., [arXiv:2410.08650](https://arxiv.org/abs/2410.08650)):
  identifies extended friction models for servos. Its
  [actuators page](https://bam.readthedocs.io/en/latest/actuators.html) lists `feetech_sts3215` models, but no
  sim-to-real error figure for the SO-101 comparable to the ones here is published.
  - **Why no direct comparison yet:** BAM models take joint angle and velocity in radians, the firmware kp,
    supply voltage and a load model (inertia and gravity torque). LeRobot datasets at 30 Hz provide only
    normalised positions, no velocity, voltage, firmware kp or calibration ranges, and no joint load model.
    A comparison would need the arm's calibration file, an SO-101 MJCF with masses and the servo configuration
    used during recording. This is an inference from the BAM code and docs; no numbers were compared.

## License (details)

- Code and results: MIT, see [LICENSE](LICENSE).
- Dataset `lerobot/svla_so101_pickplace`: Apache-2.0 (`cardData.license` from
  <https://huggingface.co/api/datasets/lerobot/svla_so101_pickplace>, checked 2026-12-10). The dataset is not
  redistributed here.
- Dataset `youliangtan/so101-table-cleanup`: used for evaluation only, not redistributed here.
