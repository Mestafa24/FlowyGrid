#!/usr/bin/env python3
"""Collect -> train -> evaluate -> report. All generated outcomes are measured."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("command", choices=["smoke", "all", "collect", "train", "evaluate", "report", "demo"])
parser.add_argument("--profile", choices=["smoke", "quick", "standard", "full"], default="standard")
parser.add_argument("--out", type=Path, default=None)
parser.add_argument("--fast", action="store_true", help="Optional libsumo backend (no GUI)")
parser.add_argument("--model", type=Path, help="Path to saved SB3 .zip for demo")
parser.add_argument("--scenario", choices=["normal", "rush"], default="rush")
parser.add_argument("--demo-seed", type=int, default=9001)
args = parser.parse_args()
if args.command == "smoke":
    args.profile = "smoke"
if args.fast and args.command == "demo":
    parser.error("GUI requires regular TraCI, not --fast")
if args.fast:
    os.environ["LIBSUMO_AS_TRACI"] = "1"
else:
    os.environ.pop("LIBSUMO_AS_TRACI", None)  # explicit backend, GUI uses TraCI

import numpy as np
from stable_baselines3 import DQN
from flowygrid.traffic import generate_routes, make_env, behavior_action, guarded_action, evaluate_episode
from flowygrid.learn import run_training
from flowygrid.report import make_report

# Each training stage contains an equal number of episodes, with demand regimes A-B-A.
PROFILES = {
    "smoke": dict(episodes_per_stage=1, train_horizon=300, eval_horizon=300,
                  capacities=[32, 64, 128], warmup=32, seeds=[11]),
    "quick": dict(episodes_per_stage=2, train_horizon=1200, eval_horizon=900,
                  capacities=[64, 256, 1024], warmup=64, seeds=[11]),
    "standard": dict(episodes_per_stage=6, train_horizon=2400, eval_horizon=1800,
                     capacities=[256, 1024, 4096], warmup=256, seeds=[11, 22, 33]),
    "full": dict(episodes_per_stage=10, train_horizon=3600, eval_horizon=1800,
                 capacities=[256, 1024, 4096], warmup=256, seeds=[11, 22, 33]),
}
cfg = PROFILES[args.profile]
out = (args.out or Path("runs") / args.profile).resolve()
out.mkdir(parents=True, exist_ok=True)
data_dir = out / "data"
log_file = data_dir / "transitions.csv"
meta_file = data_dir / "metadata.json"
models_dir = out / "models"
eval_dir = out / "evaluation"
config_file = out / "config.json"
config = {"profile": args.profile, **cfg}
if args.command in {"collect", "all", "smoke"}:
    from flowygrid.runtime import describe
    (out / "ENVIRONMENT.txt").write_text(describe(args.fast), encoding="utf-8")
if args.command != "demo":
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise SystemExit("Output directory was used for another profile. Choose a fresh --out directory.")
    config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    count = 0
    stages = []
    episode = 0
    temp = log_file.with_suffix(".tmp")
    start = time.perf_counter()
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "episode", "stage", "scenario", "sim_second",
                         "state", "action", "effective_action", "reward", "next_state", "done"])
        for stage, scenario in enumerate(["normal", "rush", "normal"], 1):
            for _ in range(cfg["episodes_per_stage"]):
                episode += 1
                seed = 1000 + episode
                route = data_dir / "routes" / f"episode_{episode:03d}.rou.xml"
                generate_routes(route, scenario, cfg["train_horizon"], seed)
                env = make_env(route, cfg["train_horizon"], seed)
                try:
                    obs, _ = env.reset(seed=seed)
                    obs_dim, n_actions = len(obs), int(env.action_space.n)
                    assert n_actions == 2, f"Unexpected action space: {n_actions}"
                    done = False
                    while not done:
                        request = behavior_action(env, rng, mode=episode % 2)
                        action = guarded_action(env, request)
                        t = int(env.sim_step)
                        nxt, reward, term, trunc, _ = env.step(action)
                        done = bool(term or trunc)
                        count += 1
                        writer.writerow([count, episode, stage, scenario, t,
                            json.dumps(obs.tolist()), request, action, float(reward),
                            json.dumps(nxt.tolist()), int(done)])
                        obs = nxt
                finally:
                    env.close()
                print(f"Collected episode {episode:02d} ({scenario}): {count:,} transitions total", flush=True)
            stages.append({"stage": stage, "scenario": scenario, "end_transition": count})
    temp.replace(log_file)
    meta = dict(obs_dim=obs_dim, actions=n_actions, n_transitions=count,
                stages=stages, behavior="25% random requested action; otherwise queue-aware or cyclic",
                train_seed_first=1001, train_seed_last=1000+episode,
                collect_wall_seconds=time.perf_counter()-start,
                fixed_log=True)
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Dataset ready: {log_file} ({count:,} transitions)", flush=True)


def train():
    meta = json.loads(meta_file.read_text())
    assert max(cfg["capacities"]) < meta["n_transitions"]
    result = []
    for seed in cfg["seeds"]:
        for cap in [*cfg["capacities"], meta["n_transitions"]]:
            batch = cap == meta["n_transitions"]
            name = "batch" if batch else f"stream_{cap}"
            print(f"Training {name}, seed {seed}...", flush=True)
            folder = models_dir / name / str(seed)
            # Each run is reproducible and uses the same number of gradient updates.
            m = run_training(log_file, meta, cap, seed, folder, batch, cfg["warmup"])
            result.append({"controller": name, **{k:v for k,v in m.items() if k != "checkpoints"}})
            print(f"  {m['gradient_updates']} optimizer updates, {m['replay_allocated_bytes']:,} replay bytes", flush=True)
            write_csv(out / "training_metrics.csv", result)


def evaluate():
    final_rows, checkpoint_rows = [], []
    for seed in cfg["seeds"]:
        test_seed = 9000 + seed
        # Paired demand schedules by seed AND scenario, disjoint from training.
        for scenario in ["normal", "rush"]:
            for name in ["fixed_time", *[f"stream_{c}" for c in cfg["capacities"]], "batch"]:
                print(f"Evaluate final {name}, seed {seed}, {scenario}", flush=True)
                model = None if name == "fixed_time" else DQN.load(
                    models_dir / name / str(seed) / "final.zip", device="cpu")
                row = evaluate_episode(model, scenario, cfg["eval_horizon"], test_seed,
                                       eval_dir / "final" / name / str(seed) / scenario)
                final_rows.append({"controller": name, "training_seed": seed, **row})
                write_csv(out / "evaluation_metrics.csv", final_rows)
        # Stage 1/2/3 streaming models, evaluated on the same held-out normal/rush conditions.
        # The final stage is already evaluated above, so reuse those real measurements.
        for cap in cfg["capacities"]:
            name = f"stream_{cap}"
            for stage in [1, 2]:
                model = DQN.load(models_dir / name / str(seed) / f"stage_{stage}.zip", device="cpu")
                for scenario in ["normal", "rush"]:
                    print(f"Evaluate checkpoint {name}, stage {stage}, seed {seed}, {scenario}", flush=True)
                    row = evaluate_episode(model, scenario, cfg["eval_horizon"], test_seed,
                                           eval_dir / f"stage_{stage}" / name / str(seed) / scenario)
                    checkpoint_rows.append({"controller": name, "training_seed": seed, "stage": stage, **row})
            for row in final_rows:
                if row["controller"] == name and row["training_seed"] == seed:
                    checkpoint_rows.append({"stage": 3, **row})
            # Keep a consistent column order for all records.
            write_csv(out / "checkpoint_metrics.csv", checkpoint_rows)
    print("Evaluation complete.", flush=True)


start_all = time.perf_counter()
if args.command in ["collect", "all", "smoke"]:
    collect()
if args.command in ["train", "all", "smoke"]:
    train()
if args.command in ["evaluate", "all", "smoke"]:
    evaluate()
if args.command in ["report", "all", "smoke"]:
    make_report(out)
if args.command == "demo":
    model = DQN.load(args.model, device="cpu") if args.model else None
    print("Close the GUI only after the simulation finishes. Omit --model for fixed-time.", flush=True)
    result = evaluate_episode(model, args.scenario, 600, args.demo_seed,
                              out / "demo", gui=True)
    print(json.dumps(result, indent=2))
print(f"Done in {(time.perf_counter()-start_all):.1f}s. Outputs: {out}", flush=True)
