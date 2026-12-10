"""Week 2 of topic 7: do the week-1 servo parameters transfer to another SO-101 dataset?

Pre-registered test (README, "Generalisation to a second dataset"): keep every week-1 parameter of both
models (MuJoCo: delay, kp, damping, frictionloss, deadband; delay+offset baseline: d) and refit only
the per-joint offset on the first half of the new dataset's episodes; score RMS on the second half.
CONTINUE if MuJoCo beats delay+offset by >= 10 % RMS on >= 4/6 joints, else STOP.

Subcommands:
  gate   week-1 sanity check, then the transfer test; writes the results JSON and plot.
  refit  refit week 1 with another seed / kp cap; adds the run under "refits" in the results JSON.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import servo_model
from run_sysid import JOINTS, TEST_EPISODES, TRAIN_EPISODES, episodes, load
from servo_model import ServoParams, fit, params_dict, rms_per_candidate, simulate

Episodes = list[tuple[np.ndarray, np.ndarray]]

BASELINE_DELAY_FRAMES = 4  # week-1 delay+offset baseline picked d = 4 on every joint
# Delay+offset baseline table in README (week-1 test episodes 35-49, d = 4).
WEEK1_BASELINE_TEST_RMS = [0.345, 0.640, 1.715, 0.491, 0.256, 2.443]
SANITY_TOLERANCE = 0.01  # rerun must match week-1 numbers within 1 %
GATE_MIN_GAIN = 0.10  # MuJoCo must beat delay+offset by >= 10 % RMS ...
GATE_MIN_JOINTS = 4  # ... on at least 4 of 6 joints
OFFSET_COARSE_HALF_RANGE = 10.0  # normalised units around the mean residual
OFFSET_COARSE_STEP = 0.2
OFFSET_FINE_STEP = 0.01
VERDICT_CONTINUE = "CONTINUE"
VERDICT_STOP = "STOP"


@dataclass(frozen=True)
class JointScore:
    joint: str
    mujoco_rms: float  # on frames >= d of each episode, same samples as the baseline
    baseline_rms: float
    mujoco_rms_all_frames: float  # week-1 scoring (frames >= 1)

    @property
    def gain(self) -> float:
        return 1.0 - self.mujoco_rms / self.baseline_rms


def baseline_residuals(eps: Episodes, delay: int, offset: float = 0.0) -> np.ndarray:
    """state[t] - (cmd[t - d] + offset) for t >= d, as in delay_offset_baseline.py.

    Episodes with no frame t >= d (e.g. 3-frame stubs) contribute nothing."""
    return np.concatenate([s[delay:] - c[:len(c) - delay] - offset for c, s in eps if len(s) > delay])


def fit_baseline_offset(eps: Episodes, delay: int) -> float:
    return float(np.mean(baseline_residuals(eps, delay)))


def baseline_rms(eps: Episodes, delay: int, offset: float) -> float:
    return float(np.sqrt(np.mean(baseline_residuals(eps, delay, offset) ** 2)))


def mujoco_rms(params: ServoParams, eps: Episodes, skip: int) -> float:
    """Open-loop simulation RMS over frames >= skip of each episode."""
    err = [simulate([params], c, float(s[0]))[skip:, 0] - s[skip:] for c, s in eps]
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def refit_offset(params: ServoParams, eps: Episodes) -> ServoParams:
    """Grid search over offset only (coarse then fine); every other parameter is kept."""
    center = float(np.mean(np.concatenate([s - c for c, s in eps])))
    step = OFFSET_COARSE_STEP
    grid = center + np.arange(-OFFSET_COARSE_HALF_RANGE, OFFSET_COARSE_HALF_RANGE + step / 2, step)
    for _ in range(2):
        cands = [replace(params, offset=float(o)) for o in grid]
        best = float(grid[int(np.argmin(rms_per_candidate(cands, eps)))])
        grid = best + np.arange(-step, step + OFFSET_FINE_STEP / 2, OFFSET_FINE_STEP)
        step = OFFSET_FINE_STEP
    return replace(params, offset=best)


def verdict(scores: list[JointScore]) -> dict:
    passing = [s.joint for s in scores if s.gain >= GATE_MIN_GAIN]
    ok = len(passing) >= GATE_MIN_JOINTS
    return {"min_gain": GATE_MIN_GAIN, "min_joints": GATE_MIN_JOINTS, "joints_passing": passing,
            "n_passing": len(passing), "verdict": VERDICT_CONTINUE if ok else VERDICT_STOP}


def week1_params(results_path: Path) -> list[ServoParams]:
    rows = json.loads(results_path.read_text())["joints"]
    return [ServoParams(**r["params"]) for r in rows]


def sanity_check(df, params: list[ServoParams], week1: dict) -> dict:
    rows = []
    for j, (name, p) in enumerate(zip(JOINTS, params)):
        train, test = episodes(df, TRAIN_EPISODES, j), episodes(df, TEST_EPISODES, j)
        off = fit_baseline_offset(train, BASELINE_DELAY_FRAMES)
        rows.append({"joint": name,
                     "mujoco_rms": round(float(rms_per_candidate([p], test)[0]), 4),
                     "mujoco_rms_ref": week1["joints"][j]["test_rms_identified"],
                     "baseline_rms": round(baseline_rms(test, BASELINE_DELAY_FRAMES, off), 4),
                     "baseline_rms_ref": WEEK1_BASELINE_TEST_RMS[j]})
    worst = max(abs(r[k] / r[k + "_ref"] - 1) for r in rows for k in ("mujoco_rms", "baseline_rms"))
    return {"rows": rows, "max_rel_dev": round(worst, 4), "passed": worst <= SANITY_TOLERANCE}


def transfer_test(df, params: list[ServoParams]) -> tuple[list[dict], list[JointScore], dict]:
    eps_ids = sorted(df.episode_index.unique())
    half = len(eps_ids) // 2
    fit_ids, test_ids = eps_ids[:half], eps_ids[half:]
    rows, scores = [], []
    for j, (name, p) in enumerate(zip(JOINTS, params)):
        fit_eps, test_eps = episodes(df, fit_ids, j), episodes(df, test_ids, j)
        p2 = refit_offset(p, fit_eps)
        off = fit_baseline_offset(fit_eps, BASELINE_DELAY_FRAMES)
        sc = JointScore(name, mujoco_rms(p2, test_eps, BASELINE_DELAY_FRAMES),
                        baseline_rms(test_eps, BASELINE_DELAY_FRAMES, off), mujoco_rms(p2, test_eps, 1))
        scores.append(sc)
        rows.append({"joint": name, "mujoco_offset": round(p2.offset, 3), "baseline_offset": round(off, 3),
                     "test_rms_mujoco": round(sc.mujoco_rms, 3), "test_rms_baseline": round(sc.baseline_rms, 3),
                     "test_rms_mujoco_all_frames": round(sc.mujoco_rms_all_frames, 3),
                     "gain_vs_baseline": round(sc.gain, 3)})
        print(rows[-1], flush=True)
    split = {"fit_episodes": [int(fit_ids[0]), int(fit_ids[-1])],
             "test_episodes": [int(test_ids[0]), int(test_ids[-1])],
             "test_frames": int(df.episode_index.isin(test_ids).sum())}
    return rows, scores, split


def plot(scores: list[JointScore], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [s.baseline_rms for s in scores], 0.4, label="4-frame delay + offset (2 params)")
    ax.bar(x + 0.2, [s.mujoco_rms for s in scores], 0.4, label="Week-1 MuJoCo (6 params)")
    ax.set_xticks(x, [s.joint for s in scores])
    ax.set_ylabel("Held-out RMS (normalised units)")
    ax.set_title("Week 2: week-1 parameters on another SO-101 dataset (offset refit only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def cmd_gate(args) -> None:
    t0 = time.time()
    week1 = json.loads(args.week1_results.read_text())
    params = week1_params(args.week1_results)
    sanity = sanity_check(load(args.week1_data), params, week1)
    print("sanity", sanity, flush=True)
    result = {"week1_results": str(args.week1_results.name), "sanity_check": sanity}
    if sanity["passed"]:
        rows, scores, split = transfer_test(load(args.data_dir), params)
        result.update({"dataset": args.dataset_id, "units": "LeRobot normalised (-100..100, gripper 0..100)",
                       "baseline_delay_frames": BASELINE_DELAY_FRAMES, **split, "joints": rows,
                       "gate": verdict(scores)})
        plot(scores, args.plot)
    result["elapsed_s"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print("gate", result.get("gate"), "elapsed_s", result["elapsed_s"])


def cmd_refit(args) -> None:
    t0 = time.time()
    servo_model.KP_MAX = args.kp_max  # _sample reads the module-level cap at call time
    df = load(args.week1_data)
    rows = []
    for j, name in enumerate(JOINTS):
        best, _ = fit(episodes(df, TRAIN_EPISODES, j), seed=args.seed)
        test_rms = float(rms_per_candidate([best], episodes(df, TEST_EPISODES, j))[0])
        rows.append({"joint": name, "kp": round(best.kp, 1), "at_cap": best.kp >= args.kp_max * 0.999,
                     "test_rms": round(test_rms, 3), "params": params_dict(best)})
        print(rows[-1], flush=True)
    result = json.loads(args.out.read_text())
    result.setdefault("refits", []).append({"seed": args.seed, "kp_max": args.kp_max, "joints": rows,
                                            "elapsed_s": round(time.time() - t0, 1)})
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--week1-data", type=Path, required=True)
    g.add_argument("--week1-results", type=Path, required=True)
    g.add_argument("--data-dir", type=Path, required=True)
    g.add_argument("--dataset-id", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--plot", type=Path, required=True)
    r = sub.add_parser("refit")
    r.add_argument("--week1-data", type=Path, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--kp-max", type=float, default=servo_model.KP_MAX)
    r.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"gate": cmd_gate, "refit": cmd_refit}[args.cmd](args)


if __name__ == "__main__":
    main()
