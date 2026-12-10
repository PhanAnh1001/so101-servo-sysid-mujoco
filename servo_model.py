"""Per-joint servo model simulated in MuJoCo: dead time + command deadband + position actuator.

Each MuJoCo model holds K independent unit-inertia hinges, one per parameter candidate, so one
open-loop pass over a command sequence scores K candidates at once. Units are LeRobot normalised
units (-100..100) treated as the hinge coordinate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

FRAME_DT_S = 1.0 / 30.0  # dataset frame rate (meta/info.json: fps 30)
SUBSTEPS = 10  # 300 Hz physics keeps kp <= KP_MAX stable (omega*dt < 0.2)
KP_MAX = 2000.0
ARMATURE = 1.0  # unit inertia: kp and damping are then per-unit-inertia gains


@dataclass(frozen=True)
class ServoParams:
    delay_frames: int = 0
    kp: float = 100.0
    damping: float = 20.0
    frictionloss: float = 0.0
    deadband: float = 0.0
    offset: float = 0.0


# Pre-identification baseline: critically damped position actuator (damping = 2*sqrt(kp)),
# no delay, deadband, friction or offset. Chosen value, not taken from a vendor model.
DEFAULT_ACTUATOR = ServoParams(kp=100.0, damping=20.0)


def build_model(params: list[ServoParams]) -> mujoco.MjModel:
    bodies, acts = [], []
    for i, p in enumerate(params):
        bodies.append(
            f'<body><joint name="j{i}" type="hinge" axis="0 0 1" armature="{ARMATURE}" '
            f'damping="{p.damping}" frictionloss="{p.frictionloss}"/>'
            '<geom type="sphere" size="0.01" mass="1e-6" contype="0" conaffinity="0"/></body>'
        )
        acts.append(f'<position joint="j{i}" kp="{p.kp}"/>')
    xml = (
        f'<mujoco><option timestep="{FRAME_DT_S / SUBSTEPS}" integrator="implicitfast"/>'
        f'<worldbody>{"".join(bodies)}</worldbody><actuator>{"".join(acts)}</actuator></mujoco>'
    )
    return mujoco.MjModel.from_xml_string(xml)


def delayed_deadband_targets(cmd: np.ndarray, delay: np.ndarray, band: np.ndarray,
                             offset: np.ndarray) -> np.ndarray:
    """Targets (T, K): command delayed by `delay` frames, held until it moves more than `band`."""
    t_idx = np.maximum(np.arange(len(cmd))[:, None] - delay[None, :], 0)
    raw = cmd[t_idx]
    out = np.empty_like(raw)
    held = raw[0].copy()
    for t in range(len(cmd)):
        move = np.abs(raw[t] - held) > band
        held = np.where(move, raw[t], held)
        out[t] = held
    return out + offset[None, :]


def simulate(params: list[ServoParams], cmd: np.ndarray, x0: float,
             model: mujoco.MjModel | None = None) -> np.ndarray:
    """Open-loop: target from frame t drives the hinge to frame t+1. Returns positions (T, K)."""
    model = model or build_model(params)
    data = mujoco.MjData(model)
    data.qpos[:] = x0
    targets = delayed_deadband_targets(
        np.asarray(cmd, dtype=float),
        np.array([p.delay_frames for p in params]),
        np.array([p.deadband for p in params]),
        np.array([p.offset for p in params]),
    )
    pos = np.empty((len(cmd), len(params)))
    pos[0] = x0
    for t in range(len(cmd) - 1):
        data.ctrl[:] = targets[t]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        pos[t + 1] = data.qpos
    return pos


def rms_per_candidate(params: list[ServoParams], episodes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    model = build_model(params)
    sq, n = np.zeros(len(params)), 0
    for cmd, state in episodes:
        pos = simulate(params, cmd, float(state[0]), model)
        sq += ((pos[1:] - state[1:, None]) ** 2).sum(axis=0)
        n += len(state) - 1
    return np.sqrt(sq / n)


def ideal_rms(episodes: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """'Follows command ideally': state[t+1] = cmd[t]."""
    err = np.concatenate([state[1:] - cmd[:-1] for cmd, state in episodes])
    return float(np.sqrt(np.mean(err ** 2)))


def _sample(rng: np.random.Generator, n: int, center: ServoParams | None) -> list[ServoParams]:
    out = []
    for _ in range(n):
        if center is None:
            kp = float(np.exp(rng.uniform(np.log(1.0), np.log(KP_MAX))))
            zeta = float(np.exp(rng.uniform(np.log(0.2), np.log(3.0))))
            p = ServoParams(int(rng.integers(0, 7)), kp, 2 * zeta * np.sqrt(kp),
                            float(rng.uniform(0, 20)), float(rng.uniform(0, 5)), float(rng.uniform(-10, 10)))
        else:
            kp = float(np.clip(center.kp * np.exp(rng.normal(0, 0.3)), 1.0, KP_MAX))
            p = ServoParams(int(np.clip(center.delay_frames + rng.integers(-1, 2), 0, 8)), kp,
                            float(max(center.damping * np.exp(rng.normal(0, 0.3)), 0.01)),
                            float(max(center.frictionloss + rng.normal(0, 1.0), 0.0)),
                            float(max(center.deadband + rng.normal(0, 0.3), 0.0)),
                            float(center.offset + rng.normal(0, 0.5)))
        out.append(p)
    return out


def fit(episodes: list[tuple[np.ndarray, np.ndarray]], seed: int = 0, batch: int = 128,
        refine_rounds: int = 10) -> tuple[ServoParams, float]:
    """Random search then local refinement, scored by open-loop simulation RMS."""
    rng = np.random.default_rng(seed)
    cands = [DEFAULT_ACTUATOR] + _sample(rng, batch - 1, None)
    best, best_rms = DEFAULT_ACTUATOR, np.inf
    for round_i in range(refine_rounds + 1):
        rms = rms_per_candidate(cands, episodes)
        i = int(np.argmin(rms))
        if rms[i] < best_rms:
            best, best_rms = cands[i], float(rms[i])
        if round_i < refine_rounds:
            cands = [best] + _sample(rng, batch - 1, best)
    return best, best_rms


def params_dict(p: ServoParams) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(p).items()}
