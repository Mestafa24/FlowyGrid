"""SUMO-RL environment, deterministic traffic demand, and evaluation."""
from __future__ import annotations
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

# Accept a native Windows installation or the eclipse-sumo Python wheel.
# SUMO-RL checks SUMO_HOME when its module is first imported.
from .runtime import configure_sumo
configure_sumo()
import gymnasium as gym
import numpy as np
from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import DefaultObservationFunction

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "network" / "intersection.net.xml"
DELTA = 5
MIN_GREEN = 10
YELLOW = 3
MAX_PHASE_AGE = 60
DIRECTIONS = {"N": "S", "S": "N", "E": "W", "W": "E"}
RATES = {
    "normal": {"N": 360, "S": 360, "E": 360, "W": 360},
    "rush": {"N": 120, "S": 120, "E": 720, "W": 720},
}


class PhaseAgeObservation(DefaultObservationFunction):
    """Default SUMO-RL state plus normalized elapsed phase time."""
    def __call__(self):
        obs = super().__call__()
        age = min(self.ts.time_since_last_phase_change / MAX_PHASE_AGE, 1.0)
        return np.append(obs, age).astype(np.float32)

    def observation_space(self):
        base = super().observation_space()
        return gym.spaces.Box(0.0, 1.0, shape=(base.shape[0] + 1,), dtype=np.float32)


def generate_routes(path: Path, scenario: str, horizon: int, seed: int) -> dict:
    """Precompute a reproducible Poisson-like (exponential interarrival) schedule.
    No controller can change the demand schedule. Reserve a final clearance period.
    """
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", accel="2.6", decel="4.5",
                  sigma="0.5", length="5", minGap="2.5", maxSpeed="13.89")
    for d, dest in DIRECTIONS.items():
        ET.SubElement(root, "route", id=d, edges=f"{d}_in {dest}_out")
    events = []
    cutoff = horizon - min(60, horizon // 5)
    for d, rate in RATES[scenario].items():
        t = float(rng.exponential(3600 / rate))
        while t < cutoff:
            events.append((round(t, 2), d))
            t += float(rng.exponential(3600 / rate))
    events.sort()
    departures = {}
    for i, (t, d) in enumerate(events):
        vid = f"v{i:05d}"
        departures[vid] = t
        ET.SubElement(root, "vehicle", id=vid, type="car", route=d,
                      depart=f"{t:.2f}", departLane="0", departSpeed="max")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return departures


def make_env(routes: Path, horizon: int, seed: int,
             tripinfo: Path | None = None, fixed: bool = False, gui: bool = False):
    extra = "--no-step-log true --duration-log.disable true"
    if tripinfo is not None:
        tripinfo.parent.mkdir(parents=True, exist_ok=True)
        # SUMO-RL 1.4.5 splits additional_sumo_cmd by whitespace.
        # Use a relative output path from the project root, even if Windows user name has spaces.
        rel = os.path.relpath(tripinfo.resolve(), Path.cwd()).replace("\\", "/")
        if any(ch.isspace() for ch in rel):
            raise ValueError("Choose an output directory without spaces (e.g. runs/full).")
        extra += (f" --tripinfo-output {rel} --tripinfo-output.write-unfinished true"
                  " --tripinfo-output.write-undeparted true")
    return SumoEnvironment(
        net_file=str(NET), route_file=str(routes.resolve()), use_gui=gui,
        single_agent=True, num_seconds=horizon, delta_time=DELTA,
        yellow_time=YELLOW, min_green=MIN_GREEN, max_green=MAX_PHASE_AGE,
        reward_fn="queue", observation_class=PhaseAgeObservation, sumo_seed=seed,
        add_system_info=False, add_per_agent_info=False, fixed_ts=fixed,
        time_to_teleport=-1, max_depart_delay=-1, sumo_warnings=False,
        additional_sumo_cmd=extra)


def get_signal(env):
    return env.traffic_signals[env.ts_ids[0]]


def guarded_action(env, requested: int):
    """Uniform maximum-phase-age rule (in SUMO-RL 1.4.5 max_green isn't enforced).
    Stored action is the requested action of the wrapped decision process.
    """
    ts = get_signal(env)
    if ts.time_since_last_phase_change >= MAX_PHASE_AGE:
        return int((ts.green_phase + 1) % ts.num_green_phases)
    return int(requested)


def behavior_action(env, rng, mode: int = 0):
    """Collect diverse logged experiences: noisy queue-aware and cyclic policies."""
    ts = get_signal(env)
    n = ts.num_green_phases
    if rng.random() < 0.25:
        return int(rng.integers(n))
    if mode == 1:
        return int((ts.green_phase + 1) % n if ts.time_since_last_phase_change >= 25
                   else ts.green_phase)
    links = ts.sumo.trafficlight.getControlledLinks(ts.id)
    scores = []
    for phase in ts.green_phases:
        green_lanes = {link[0][0] for i, link in enumerate(links)
                       if link and phase.state[i] in "Gg"}
        score = sum(ts.sumo.lane.getLastStepHaltingNumber(lane)
                    + 0.15 * ts.sumo.lane.getLastStepVehicleNumber(lane)
                    for lane in green_lanes)
        scores.append(score)
    if scores[ts.green_phase] >= max(scores) - 0.5:
        return int(ts.green_phase)
    return int(np.argmax(scores))


def evaluate_episode(model, scenario: str, horizon: int, seed: int, out: Path,
                     gui=False):
    """Run a fresh, frozen greedy policy, or SUMO's fixed-time program.
    Trip metrics include unfinished inserted vehicles; no vehicles are teleported.
    """
    out.mkdir(parents=True, exist_ok=True)
    routes, trips = out / "routes.xml", out / "tripinfo.xml"
    scheduled = generate_routes(routes, scenario, horizon, seed)
    env = make_env(routes, horizon, seed, tripinfo=trips, fixed=model is None, gui=gui)
    queue_trace = []
    signal_trace = []
    try:
        obs, _ = env.reset(seed=seed)
        done = False
        reward_sum = 0.0
        while not done:
            before = env.sumo.trafficlight.getRedYellowGreenState(env.ts_ids[0])
            if model is None:
                request = -1
                action = 0
            else:
                request = int(model.predict(obs, deterministic=True)[0])
                action = guarded_action(env, request)
            obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            queued = get_signal(env).get_total_queued()
            queue_trace.append((int(env.sim_step), int(queued)))
            after = env.sumo.trafficlight.getRedYellowGreenState(env.ts_ids[0])
            signal_trace.append((int(env.sim_step),before,request,
                                 action if model is not None else -1,after))
            reward_sum += float(reward)
            if gui:
                time.sleep(0.08)
    finally:
        env.close()
    np.savetxt(out / "queue_trace.csv", queue_trace, delimiter=",",
               header="simulation_second,queued_vehicles", comments="", fmt="%d")
    np.savetxt(out / "signals.csv", np.asarray(signal_trace, dtype=str), delimiter=",",
               header="end_s,before,requested,after_guard,after", comments="", fmt="%s")
    trip_rows = list(ET.parse(trips).getroot().iter("tripinfo"))
    inserted = {t.attrib["id"]: t.attrib for t in trip_rows
                if float(t.attrib.get("depart", -1)) >= 0}
    completed = sum(float(a.get("arrival", -1)) >= 0 for a in inserted.values())
    waits = [float(a.get("waitingTime", 0)) for a in inserted.values()]
    losses = [float(a.get("timeLoss", 0)) for a in inserted.values()]
    dep_delay = sum(float(a.get("departDelay", 0)) for a in inserted.values())
    # For never-inserted vehicles, count time elapsed since scheduled departure.
    uninserted_delay = sum(max(0, horizon - t) for vid, t in scheduled.items()
                           if vid not in inserted)
    count = len(scheduled)
    return {
        "scenario": scenario, "test_seed": seed, "horizon_s": horizon,
        "scheduled": count, "inserted": len(inserted), "completed": completed,
        "unfinished_inserted": len(inserted) - completed,
        "uninserted": count - len(inserted),
        "completion_rate": completed / max(count, 1),
        "throughput_veh_per_h": completed * 3600 / horizon,
        "mean_wait_inserted_s": float(np.mean(waits)) if waits else float("nan"),
        "mean_time_loss_inserted_s": float(np.mean(losses)) if losses else float("nan"),
        "observed_wait_including_departure_s_per_scheduled":
            (sum(waits) + dep_delay + uninserted_delay) / max(count, 1),
        "mean_queue_veh": float(np.mean([q for _, q in queue_trace])),
        "max_queue_veh": max(q for _, q in queue_trace),
        "reward_sum": reward_sum,
    }
