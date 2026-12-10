"""Fit servo params on episodes 0-34 of svla_so101_pickplace, evaluate on held-out 35-49."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from servo_model import DEFAULT_ACTUATOR, fit, ideal_rms, params_dict, rms_per_candidate

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TRAIN_EPISODES = range(0, 35)  # split fixed before any fitting
TEST_EPISODES = range(35, 50)
PASS_REDUCTION = 0.30  # week-1 gate: >= 30 % RMS drop vs default actuator ...
PASS_MIN_JOINTS = 4  # ... on at least 4 of 6 joints
SEED = 0


def load(data_dir: Path) -> pd.DataFrame:
    files = sorted((data_dir / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "action", "observation.state"])
                    for f in files])
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def episodes(df: pd.DataFrame, ids: range, j: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for e in ids:
        g = df[df.episode_index == e]
        out.append((np.stack(g.action.to_numpy())[:, j].astype(float),
                    np.stack(g["observation.state"].to_numpy())[:, j].astype(float)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    df = load(args.data_dir)
    rows = []
    for j, name in enumerate(JOINTS):
        train, test = episodes(df, TRAIN_EPISODES, j), episodes(df, TEST_EPISODES, j)
        best, train_rms = fit(train, seed=SEED)
        base, ident = rms_per_candidate([DEFAULT_ACTUATOR, best], test)
        rows.append({
            "joint": name, "params": params_dict(best), "train_rms_identified": round(train_rms, 3),
            "test_rms_ideal": round(ideal_rms(test), 3), "test_rms_default": round(float(base), 3),
            "test_rms_identified": round(float(ident), 3),
            "reduction_vs_default": round(1 - float(ident) / float(base), 3),
            "reduction_vs_ideal": round(1 - float(ident) / ideal_rms(test), 3),
        })
        print(rows[-1], flush=True)
    passed = sum(r["reduction_vs_default"] >= PASS_REDUCTION for r in rows)
    result = {
        "dataset": "lerobot/svla_so101_pickplace@f641879e22172be7e8161d5e6c1503c2d2feb657",
        "units": "LeRobot normalised (-100..100, gripper 0..100)",
        "train_episodes": [TRAIN_EPISODES.start, TRAIN_EPISODES.stop - 1],
        "test_episodes": [TEST_EPISODES.start, TEST_EPISODES.stop - 1],
        "test_frames": int(df.episode_index.isin(TEST_EPISODES).sum()),
        "default_actuator": params_dict(DEFAULT_ACTUATOR), "seed": SEED, "joints": rows,
        "gate": {"threshold": PASS_REDUCTION, "min_joints": PASS_MIN_JOINTS, "joints_passing": passed,
                 "passed": passed >= PASS_MIN_JOINTS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"gate {passed}/6 elapsed_s {time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
