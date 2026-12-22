"""Standard SB3 DQN optimization with a chronological, bounded replay source.

The experiment uses DQN.train() and ReplayBuffer from
Stable-Baselines3, with identical target-network synchronization schedules.
"""
from __future__ import annotations
import csv
import json
import time
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.logger import Logger

BATCH_SIZE = 32
LR = 1e-4
GAMMA = 0.99
TRAIN_EVERY = 4
TARGET_EVERY_UPDATES = 125


class SpacesOnlyEnv(gym.Env):
    """Only supplies dimensions to SB3; learn()/step() never called."""
    def __init__(self, obs_dim, actions):
        self.observation_space = gym.spaces.Box(0, 1, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        raise RuntimeError("Use the logged transitions, not interactive SB3 learn().")


def make_model(meta, capacity, seed):
    torch.set_num_threads(1)
    env = SpacesOnlyEnv(meta["obs_dim"], meta["actions"])
    m = DQN("MlpPolicy", env, buffer_size=capacity, batch_size=BATCH_SIZE,
            learning_rate=LR, gamma=GAMMA, learning_starts=0, train_freq=TRAIN_EVERY,
            gradient_steps=1, target_update_interval=TARGET_EVERY_UPDATES * TRAIN_EVERY,
            policy_kwargs={"net_arch": [64, 64]}, device="cpu", seed=seed,
            replay_buffer_kwargs={"handle_timeout_termination": False}, verbose=0)
    m.set_logger(Logger(folder=None, output_formats=[]))
    return m


def source(path):
    """Read from disk one chronological transition at a time, no future access."""
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yield (
                np.asarray(json.loads(r["state"]), dtype=np.float32),
                int(r["action"]), float(r["reward"]),
                np.asarray(json.loads(r["next_state"]), dtype=np.float32),
                bool(int(r["done"])),
            )


def add_transition(model, event):
    state, a, r, next_state, done = event
    model.replay_buffer.add(state[None, :], next_state[None, :],
                            np.array([[a]]), np.array([r], dtype=np.float32),
                            np.array([done], dtype=np.float32), [{}])


def update(model, count):
    model.train(gradient_steps=1, batch_size=BATCH_SIZE)
    if count % TARGET_EVERY_UPDATES == 0:
        model.q_net_target.load_state_dict(model.q_net.state_dict())


def replay_bytes(model):
    """Only allocated NumPy replay arrays, not model/process/disk overhead."""
    return sum(v.nbytes for v in vars(model.replay_buffer).values()
               if isinstance(v, np.ndarray))


def run_training(log: Path, meta: dict, capacity: int, seed: int, out: Path,
                 batch: bool, warmup: int):
    out.mkdir(parents=True, exist_ok=True)
    model = make_model(meta, capacity, seed)
    n_total = meta["n_transitions"]
    updates_budget = (n_total - warmup) // TRAIN_EVERY
    checkpoints = {int(x["end_transition"]): x["stage"] for x in meta["stages"]}
    updates = 0
    started = time.perf_counter()
    history = []
    if batch:
        # Full training set accessible BEFORE any gradient update.
        for event in source(log):
            add_transition(model, event)
        assert model.replay_buffer.size() == n_total
        for i in range(1, updates_budget + 1):
            update(model, i)
        updates = updates_budget
    else:
        for seen, event in enumerate(source(log), 1):
            add_transition(model, event)
            if seen > warmup and (seen - warmup) % TRAIN_EVERY == 0:
                updates += 1
                update(model, updates)
            if seen in checkpoints:
                stage = checkpoints[seen]
                model.save(out / f"stage_{stage}")
                history.append({"stage": stage, "seen": seen, "updates": updates,
                                "stored": model.replay_buffer.size()})
        assert seen == n_total
    assert updates == updates_budget
    model.save(out / "final")
    metrics = {"capacity": capacity, "seed": seed, "mode": "batch" if batch else "stream",
               "transitions_seen": n_total, "gradient_updates": updates,
               "stored_transitions": model.replay_buffer.size(),
               "replay_allocated_bytes": replay_bytes(model),
               "training_wall_seconds": time.perf_counter() - started,
               "checkpoints": history}
    (out / "training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
