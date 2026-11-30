"""Train MAPPO / IPPO, evaluate against baselines on held-out years.   python run.py"""
import sys, time, json
import numpy as np, pandas as pd, torch
from world import World
from env import CropMarketEnv
from agents import MAPPO


# ---------------------------------------------------------------- baselines (obs, mask, env -> actions)
def greedy(obs, mask, env):        # classic recommender: best expected profit, ignores other farmers
    C = env.C1 - 1
    m = obs[..., env.margin_idx]
    return np.where(mask[..., :C], m, -np.inf).argmax(-1)

def rand(obs, mask, env):
    return np.where(mask, env.rng.random(mask.shape), -1).argmax(-1)

def hist(obs, mask, env):          # sow like the district historically did
    C = env.C1 - 1
    p = env.w.hist_share[env.k][:, None, :] * mask[..., :C] + 1e-6
    u = env.rng.random(p.shape) ** (1 / p)
    return u.argmax(-1)

def policy_of(agent, greedy_=False):
    return lambda obs, mask, env: agent.act(obs, mask, greedy_)[0]


# ---------------------------------------------------------------- evaluation
def gini(x):
    x = np.sort(x, 1); n = x.shape[1]
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum(1).__truediv__(n * x.sum(1) + 1e-9).mean())

def evaluate(env, pol, B=64, seed=1):
    env.rng = np.random.default_rng(seed)
    obs, rows = env.reset(B), []
    for _ in range(env.T):
        m = env.mask(); a = pol(obs, m, env)
        reg, exp_profit = env.ex_ante_regret(a)
        obs, r, done, info = env.step(a)
        sown = info["share"][:, :-1] > 0.02
        p = info["profit"]
        rows.append(dict(
            profit=p.mean(), profit_p10=np.percentile(p, 10), loss_rate=(p < 0).mean(),
            oversupply=((info["ratio"] > 1.2) & sown).sum() / max(sown.sum(), 1),
            price_distortion=np.abs(np.log(info["p_sim"] / info["p_act"]))[sown].mean(),
            nash_gap=reg.mean(), gini=gini(np.clip(p, 0, None)),
            diversity=float(np.mean(np.exp(-(info["share"] * np.log(info["share"] + 1e-9)).sum(1))))))
    return pd.DataFrame(rows).mean()

def compare(world, extra, split="test", n_agents=40, T=2, test_years=(2022, 2023)):
    env = CropMarketEnv(world, n_agents, T, split=split, test_years=test_years, augment=False)
    pols = {"random": rand, "historical": hist, "greedy_recommender": greedy, **extra}
    return pd.DataFrame({k: evaluate(env, f) for k, f in pols.items()}).T


# ---------------------------------------------------------------- training
def train(world, iters=300, B=64, n_agents=40, coop=0.0, centralised=True, seed=0, log=25):
    torch.manual_seed(seed)
    env = CropMarketEnv(world, n_agents, 2, coop=coop, seed=seed)
    ag = MAPPO(env, centralised=centralised)
    for it in range(iters):
        buf = ag.collect(B); st = ag.update(buf)
        if it % log == 0 or it == iters - 1:
            print(f"it {it:4d} | reward {buf['rew'].mean():6.3f} | entropy {st['ent']:.2f} | v_loss {st['vl']:.3f}", flush=True)
    return ag

if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    w = World.synthetic()      # replace with the real World once the data module is wired in
    ag = {"mappo": train(w, iters), "ippo": train(w, iters, centralised=False),
          "mappo_coop": train(w, iters, coop=0.5)}
    for k, a in ag.items(): a.save(f"{k}.pt")
    res = compare(w, {k: policy_of(a) for k, a in ag.items()})
    print(res.round(3).to_string()); res.to_csv("results_test.csv")
