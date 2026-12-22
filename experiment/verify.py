"""Check data chronology, equal optimization budgets, and paired evaluation."""
from pathlib import Path
import argparse
import json
import hashlib
import pandas as pd
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
a = p.parse_args()
r = a.run
if not __debug__:
    raise RuntimeError("Remove -O to enable checks.")
cfg = json.loads((r / "config.json").read_text())
meta = json.loads((r / "data/metadata.json").read_text())
d = pd.read_csv(r / "data/transitions.csv")
t = pd.read_csv(r / "training_metrics.csv")
e = pd.read_csv(r / "evaluation_metrics.csv")
c = pd.read_csv(r / "checkpoint_metrics.csv")
assert len(d) == meta["n_transitions"]
assert np.array_equal(d["index"].to_numpy(), np.arange(1, len(d)+1))
assert d.groupby("episode")["sim_second"].apply(lambda x: x.is_monotonic_increasing).all()
assert d.groupby("episode")["done"].sum().eq(1).all()
assert d.groupby("episode")["done"].last().eq(1).all()
assert set(d.action.unique()) == set(range(meta["actions"]))
same_episode = d.episode.eq(d.episode.shift(-1))
assert d.loc[same_episode, "next_state"].eq(d.state.shift(-1).loc[same_episode]).all()
assert d.reward.le(0).all()
assert t.gradient_updates.nunique() == 1
assert t.gradient_updates.iloc[0] == (meta["n_transitions"] - cfg["warmup"]) // 4
assert t.transitions_seen.eq(meta["n_transitions"]).all()
assert t.stored_transitions.eq(t.capacity).all()
assert len(t) == (len(cfg["capacities"]) + 1) * len(cfg["seeds"])
assert t.groupby("capacity").replay_allocated_bytes.mean().is_monotonic_increasing
assert len(e) == (len(cfg["capacities"])+2)*2*len(cfg["seeds"])
assert e.groupby(["test_seed", "scenario"]).scheduled.nunique().eq(1).all()
for (seed, scenario), group in e.groupby(["training_seed", "scenario"]):
    hashes = set()
    for name in group.controller:
        route = r / "evaluation" / "final" / name / str(seed) / scenario / "routes.xml"
        hashes.add(hashlib.sha256(route.read_bytes()).hexdigest())
    assert len(hashes) == 1, "Test routes differ between paired controllers"
assert e.completed.le(e.inserted).all() and e.inserted.le(e.scheduled).all()
assert (e.uninserted + e.unfinished_inserted + e.completed).eq(e.scheduled).all()
assert (e.completion_rate - e.completed/e.scheduled).abs().lt(1e-8).all()
assert len(c) == len(cfg["capacities"])*3*2*len(cfg["seeds"])
assert set(c.stage) == {1,2,3}
for f in ["01_controller_comparison.png", "02_stage_checkpoints.png", "03_memory_tradeoff.png"]:
    assert (r / "figures" / f).stat().st_size > 0
print("PASS - chronological transitions, terminal flags, action coverage, equal optimizer budgets, "
      "matched scenario demand counts, completed/unfinished/uninserted consistency, "
      "all checkpoint evaluations, and all graphs.")
print("Logged action counts by stage:")
print(pd.crosstab(d["stage"], d["action"]).to_string())
print("All runs used", t.gradient_updates.iloc[0], "gradient updates.")
print("Note: checks do not establish statistical significance or optimality.")
