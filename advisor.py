"""Demo logic: one real sowing season, one user farmer inside a simulated district of n farmers."""
import pickle, numpy as np, torch
from env import CropMarketEnv
from agents import MAPPO
from run import hist, greedy

SITES = ["Belagavi", "Athani", "Bailhongal", "Chikkodi", "Khanapur"]


def load(world_pkl="real_world.pkl", ckpt="real_mappo_selfish.pt"):
    w = pickle.load(open(world_pkl, "rb"))
    agent = MAPPO(CropMarketEnv(w, 40, 2, augment=False))
    agent.load(ckpt)
    return w, agent


def seasons(w):
    return {f"{w.year0 + k // 2} {'kharif' if k % 2 == 0 else 'rabi'}": k for k in range(w.K)}


def _env(w, k, site, acres, risk, n, seed):
    env = CropMarketEnv(w, n, 1, split="test", augment=False, seed=seed)
    env.reset(1, k0=k)
    env.site[0, 0], env.area[0, 0], env.risk[0, 0] = site, acres, risk
    return env


def advise(w, agent, k, site, acres, risk, adoption=0.5, n=200, seed=0):
    env = _env(w, k, site, acres, risk, n, seed)
    obs, mask = env.obs(), env.mask()
    with torch.no_grad():
        lg = agent.logits(agent._t(obs), agent._t(mask, torch.bool))
    probs = torch.softmax(lg[0, 0], -1).numpy()
    # expected profit per acre for this farmer at forecast low/med/high (before any crowding effect)
    yexp = w.yield0 * (0.6 + 0.4 * w.site_suit[site])
    tbl = {"crop": w.crops, "allowed": mask[0, 0, :-1], "advisor_prob": probs[:-1].round(3),
           "price_low": w.p_low[k].round(0), "price_med": w.p_med[k].round(0), "price_high": w.p_high[k].round(0),
           "profit_low": (yexp * w.p_low[k] - w.cost).round(0), "profit_med": (yexp * w.p_med[k] - w.cost).round(0),
           "profit_high": (yexp * w.p_high[k] - w.cost).round(0)}
    tbl["profit_med"][~mask[0, 0, :-1]] = np.nan
    best = int(probs.argmax())
    # district scenarios: everyone acts the same way, plus a mixed adoption scenario
    out = {}
    for name in ["historical", "greedy recommender", "advisor", f"advisor adopted by {int(adoption * 100)}%"]:
        e = _env(w, k, site, acres, risk, n, seed)
        o, m = e.obs(), e.mask()
        a_pol, a_h, a_g = agent.act(o, m)[0], hist(o, m, e), greedy(o, m, e)
        if name == "historical": a = a_h
        elif name == "greedy recommender": a = a_g
        elif name == "advisor": a = a_pol
        else: a = np.where(np.arange(n)[None, :] < int(adoption * n), a_pol, a_h)
        if name in ("advisor", f"advisor adopted by {int(adoption * 100)}%"):
            a[0, 0] = best                      # the user's farmer follows the advice
        _, _, _, info = e.step(a)
        crowd = info["ratio"][0]; sown = info["share"][0, :-1] > 0.02
        out[name] = dict(share=info["share"][0], avg_profit=float(info["profit"].mean()),
                         user_choice=int(a[0, 0]), user_profit=float(info["profit"][0, 0]),
                         price_vs_forecast=(info["p_sim"][0] / info["p_med"][0] - 1),
                         oversupplied=[w.crops[j] for j in range(w.C) if sown[j] and crowd[j] > 1.2])
    return tbl, out, int(probs.argmax())
