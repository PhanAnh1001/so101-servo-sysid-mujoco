# SO-101 servo identification in MuJoCo

## Summary

- **Purpose:** identify a per-joint servo model for the SO-101 arm (Feetech STS3215 servos) from recorded
  command/response pairs, load it into MuJoCo actuators, and measure the sim-to-real error on held-out episodes.
  No servo hardware is needed: the leader arm position is the command and the follower arm position is the
  response, both taken from a public LeRobot dataset.
- **Main result:** held-out RMS drops by **57-94 % on 5 of 6 joints** versus a default actuator
  (pre-registered gate: at least 30 % on at least 4 of 6 joints, so the gate passes). The gripper drops 29.0 %
  and misses the threshold. Arm joints end at 0.21-1.40 normalised units, from 2.01-4.74 with the default
  actuator.
- **Read this with the caveat:** the default actuator (kp=100, damping=20) is a hand-picked **weak baseline**,
  not a published model such as MuJoCo Menagerie. A two-parameter model, "command delayed by 4 frames (133 ms)
  plus a constant offset", already reaches RMS 0.26-1.72 on the arm joints. The MuJoCo dynamics (kp, damping,
  friction, deadband) only remove a further 7-20 %. The practical takeaway: put about 130 ms of delay and a
  calibration offset into an SO-101 simulation.
- **Limitations:** kp hits its search ceiling (2000) on `elbow_flex` and `wrist_flex`, so it is not
  identified there; 30 Hz data; one arm, one task, one operator; one fit seed; normalised units only.
- **Reproduce:** install `requirements.txt`, download the dataset at the pinned revision, run
  `python run_sysid.py <data_dir> --out out/results.json` (about 7-11 min on 2 CPU cores). Tests:
  `python -m pytest -q tests`.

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

## Limitations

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

## Reproduce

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

- BAM, Better Actuator Models (Duclusaud et al., [arXiv:2410.08650](https://arxiv.org/abs/2410.08650),
  [docs](https://bam.readthedocs.io)): identifies extended friction models for servos and provides STS3215
  parameters; it does not publish a sim-to-real error figure for the SO-101 comparable to the ones here.

## License

- Code and results: MIT, see [LICENSE](LICENSE).
- Dataset `lerobot/svla_so101_pickplace`: Apache-2.0 (`cardData.license` from
  <https://huggingface.co/api/datasets/lerobot/svla_so101_pickplace>, checked 2026-12-10). The dataset is not
  redistributed here.
