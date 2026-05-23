"""
train.py
--------
Train MA-TD3 agents on GridEnv and benchmark against the baselines.

Outputs:
    results/learning_curve.csv        – training reward & loss per episode
    results/eval_<policy>.csv          – hourly eval traces (24h day, 8 prosumers)
    results/summary.json               – aggregate metrics for the dashboard
"""

from __future__ import annotations
import os, json, time, math
import numpy as np

from environment import GridEnv, ProsumerConfig
from agent import MATD3Trainer
from baselines import NoTradeBaseline, GreedyBaseline


# --------------------------------------------------------------------------- #
#                          experiment configuration                           #
# --------------------------------------------------------------------------- #
SEED = 7
N_AGENTS = 8
EPISODES = 350                # one episode = 1 simulated day (24 hours)
WARMUP = 25                   # episodes of pure exploration
EVAL_DAYS = 40                # days per evaluation run
EXPL_NOISE_START = 0.45
EXPL_NOISE_END   = 0.04
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)


# --------------------------------------------------------------------------- #
def build_prosumers(n: int) -> list[ProsumerConfig]:
    """
    Heterogeneous prosumer fleet, half-and-half:
      * 'producers'  – large PV, low load (will mostly sell)
      * 'consumers'  – small PV, high load (will mostly buy)
    This asymmetry creates real opportunity for P2P trading.
    """
    rng = np.random.default_rng(SEED)
    profiles = []
    for i in range(n):
        if i < n // 2:
            # producer-leaning prosumer
            pv  = float(rng.uniform(5.5, 8.0))
            ld  = float(rng.uniform(0.5, 0.9))
            cap = float(rng.choice([7.5, 10.0, 13.5]))
        else:
            # consumer-leaning prosumer
            pv  = float(rng.uniform(1.0, 3.0))
            ld  = float(rng.uniform(1.2, 1.7))
            cap = float(rng.choice([0.0, 5.0, 7.5]))
        pwr = max(2.0, cap * 0.4)
        profiles.append(ProsumerConfig(pid=i, pv_capacity=pv, load_scale=ld,
                                       battery_capacity=cap, battery_power=pwr))
    return profiles


# --------------------------------------------------------------------------- #
def run_episode(env, policy, noise=0.0, train=False, trainer=None, log=None):
    obs = env.reset()
    total_r = np.zeros(env.N)
    while True:
        act = policy.select_actions(obs, noise_std=noise)
        nxt, r, done, info = env.step(act)
        if train and trainer is not None:
            trainer.buffer.add(obs, act, r, nxt, done)
            losses = trainer.update()
        if log is not None:
            log.append((env.t - 1, info, r.copy(), act.copy()))
        total_r += r
        obs = nxt
        if done:
            break
    return total_r


# --------------------------------------------------------------------------- #
def evaluate(env, policy, days=EVAL_DAYS, label="policy"):
    """Run `days` episodes and return per-hour aggregated trace + metrics."""
    daily_rewards = []
    p2p_total = 0.0
    grid_total = 0.0
    cost_total = 0.0
    revenue_total = 0.0
    hourly = {h: {"p2p": 0.0, "grid": 0.0, "cash": 0.0, "soc": 0.0} for h in range(24)}
    sample_day = None  # store one day's hour-by-hour log

    for d in range(days):
        log = []
        r = run_episode(env, policy, noise=0.0, train=False, log=log)
        daily_rewards.append(r.sum())
        for t, info, _, _ in log:
            h = info["hour"]
            hourly[h]["p2p"] += info["p2p_qty"].sum()
            hourly[h]["grid"] += info["grid_qty"].sum()
            hourly[h]["cash"] += info["cash"].sum()
            hourly[h]["soc"] += info["soc"].mean()
            p2p_total  += info["p2p_qty"].sum()
            grid_total += info["grid_qty"].sum()
            for c in info["cash"]:
                if c >= 0:
                    revenue_total += c
                else:
                    cost_total += -c
        if d == days // 2:
            sample_day = log

    for h in hourly:
        for k in hourly[h]:
            hourly[h][k] /= days

    return {
        "label": label,
        "mean_daily_reward": float(np.mean(daily_rewards)),
        "std_daily_reward": float(np.std(daily_rewards)),
        "p2p_total_kwh": float(p2p_total / days),
        "grid_total_kwh": float(grid_total / days),
        "p2p_share": float(p2p_total / max(1e-9, p2p_total + grid_total)),
        "cost_total": float(cost_total / days),
        "revenue_total": float(revenue_total / days),
        "hourly": hourly,
        "sample_day": sample_day,
    }


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    configs = build_prosumers(N_AGENTS)
    env = GridEnv(configs, episode_hours=24, seed=SEED)

    print(f"[init] {N_AGENTS} prosumers, obs_dim={env.OBS_DIM}, act_dim={env.ACT_DIM}")
    for c in configs:
        print(f"  prosumer {c.pid}: PV={c.pv_capacity:.1f} kWp, "
              f"load_scale={c.load_scale:.2f}, battery={c.battery_capacity:.1f} kWh")

    trainer = MATD3Trainer(N_AGENTS, env.OBS_DIM, env.ACT_DIM,
                           hidden=(64, 64), seed=SEED,
                           gamma=0.95, tau=0.01, batch_size=128,
                           policy_delay=2)

    # ----------- training loop -------------------------------------- #
    learning_curve = []
    print("\n[train] starting MA-TD3 training")
    for ep in range(EPISODES):
        # linearly decay exploration noise
        frac = max(0.0, (ep - WARMUP) / max(1, EPISODES - WARMUP))
        noise = EXPL_NOISE_START + (EXPL_NOISE_END - EXPL_NOISE_START) * frac
        if ep < WARMUP:
            noise = EXPL_NOISE_START * 1.5
        rewards = run_episode(env, trainer, noise=noise, train=True, trainer=trainer)
        learning_curve.append({
            "episode": ep,
            "noise": float(noise),
            "total_reward": float(rewards.sum()),
            "mean_reward": float(rewards.mean()),
        })
        if ep % 20 == 0 or ep == EPISODES - 1:
            print(f"  ep {ep:3d} | noise={noise:.3f} | "
                  f"daily reward sum={rewards.sum():+.2f} "
                  f"mean={rewards.mean():+.2f}")

    # ----------- evaluation ----------------------------------------- #
    print("\n[eval] benchmarking trained policy vs baselines")
    eval_env = GridEnv(configs, episode_hours=24, seed=SEED + 99)
    results = {}
    for name, pol in [("MA-TD3 (ours)", trainer),
                      ("Greedy", GreedyBaseline(N_AGENTS)),
                      ("No-Trade", NoTradeBaseline(N_AGENTS))]:
        res = evaluate(eval_env, pol, days=EVAL_DAYS, label=name)
        results[name] = res
        print(f"  {name:22s} | daily reward = "
              f"{res['mean_daily_reward']:+8.2f} ± {res['std_daily_reward']:.2f} "
              f"| P2P share = {res['p2p_share']*100:5.1f}% "
              f"| net spend = ${res['cost_total']-res['revenue_total']:+.2f}")

    # ----------- save artefacts ------------------------------------- #
    with open(os.path.join(RESULTS_DIR, "learning_curve.json"), "w") as f:
        json.dump(learning_curve, f, indent=2)

    summary = {
        "config": {
            "n_agents": N_AGENTS,
            "episodes": EPISODES,
            "eval_days": EVAL_DAYS,
            "obs_dim": env.OBS_DIM,
            "act_dim": env.ACT_DIM,
            "seed": SEED,
        },
        "prosumers": [
            {"id": c.pid, "pv": c.pv_capacity, "load": c.load_scale,
             "battery": c.battery_capacity}
            for c in configs
        ],
        "results": {
            name: {k: v for k, v in res.items() if k != "sample_day"}
            for name, res in results.items()
        },
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # save per-policy sample-day traces for dashboard rendering
    for name, res in results.items():
        sample_log = res["sample_day"]
        cap_arr = np.array([c.battery_capacity for c in configs])
        cap_arr = np.where(cap_arr > 0, cap_arr, 1.0)
        rows = []
        for t, info, r, a in sample_log:
            soc_norm = float(np.mean(info["soc"] / cap_arr))
            rows.append({
                "hour": int(info["hour"]),
                "buy_price": float(info["buy_price"]),
                "sell_price": float(info["sell_price"]),
                "p2p": float(info["p2p_qty"].sum()),
                "grid": float(info["grid_qty"].sum()),
                "pv": float(info["pv"].sum()),
                "load": float(info["load"].sum()),
                "soc_mean": soc_norm,
                "cash": float(info["cash"].sum()),
                "trades": [{"buyer": tr["buyer"], "seller": tr["seller"],
                            "qty": float(tr["qty"]), "price": float(tr["price"])}
                           for tr in info["trades"]],
            })
        slug = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        with open(os.path.join(RESULTS_DIR, f"sample_day_{slug}.json"), "w") as f:
            json.dump(rows, f, indent=2)

    print(f"\n[done] wall-clock = {time.time()-t0:.1f} s")
    print(f"[done] results saved to ./{RESULTS_DIR}/")
    return summary


if __name__ == "__main__":
    main()
