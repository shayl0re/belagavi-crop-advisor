"""Crop-advisor inference helpers for single- and multi-season checkpoints."""

import os
import pickle

import numpy as np
import torch

from env import CropMarketEnv
from agents import MAPPO
from run import hist, greedy


SITES = [
    "Belagavi",
    "Athani",
    "Bailhongal",
    "Chikkodi",
    "Khanapur",
]


def is_multiseason_checkpoint(checkpoint):
    return "_multiseason" in os.path.basename(checkpoint).lower()


def load(world_pkl="real_world.pkl", ckpt="real_mappo_selfish_multiseason.pt"):
    with open(world_pkl, "rb") as file:
        world = pickle.load(file)

    multi_season = is_multiseason_checkpoint(ckpt)
    # IPPO was trained with a decentralised critic. Its checkpoint must be
    # loaded into the same architecture, otherwise critic tensor shapes differ.
    centralised = "ippo" not in os.path.basename(ckpt).lower()

    env = CropMarketEnv(
        world,
        n_agents=40,
        T=4 if multi_season else 2,
        augment=False,
        multi_season=multi_season,
    )

    agent = MAPPO(env, centralised=centralised)
    agent.load(ckpt)
    agent.multi_season = multi_season

    return world, agent


def seasons(world):
    return {
        f"{world.year0 + k // 2} "
        f"{'kharif' if k % 2 == 0 else 'rabi'}": k
        for k in range(world.K)
    }


def _env(
    world,
    k,
    site,
    acres,
    risk,
    n,
    seed,
    agent,
    previous_crop=None,
):
    multi_season = bool(getattr(agent, "multi_season", False))

    env = CropMarketEnv(
        world,
        n_agents=n,
        T=1,
        split="test",
        augment=False,
        seed=seed,
        multi_season=multi_season,
    )
    env.reset(1, k0=k)

    env.site[0, 0] = site
    env.area[0, 0] = acres
    env.risk[0, 0] = risk

    if previous_crop is not None:
        if previous_crop < 0 or previous_crop >= world.C:
            raise ValueError("previous_crop must be a valid crop index.")
        env.prev[0, 0] = previous_crop

    return env


def advise(
    world,
    agent,
    k,
    site,
    acres,
    risk,
    adoption=0.5,
    n=200,
    seed=0,
    previous_crop=None,
):
    env = _env(
        world, k, site, acres, risk, n, seed,
        agent, previous_crop=previous_crop,
    )

    obs = env.obs()
    mask = env.mask()

    with torch.no_grad():
        logits = agent.logits(
            agent._t(obs),
            agent._t(mask, torch.bool),
        )

    probs = torch.softmax(logits[0, 0], dim=-1).cpu().numpy()
    expected_yield = (
        world.yield0
        * (0.6 + 0.4 * world.site_suit[site])
    )

    table = {
        "crop": world.crops,
        "allowed": mask[0, 0, :-1],
        "advisor_prob": probs[:-1].round(3),
        "price_low": world.p_low[k].round(0),
        "price_med": world.p_med[k].round(0),
        "price_high": world.p_high[k].round(0),
        "profit_low": (
            expected_yield * world.p_low[k] - world.cost
        ).round(0),
        "profit_med": (
            expected_yield * world.p_med[k] - world.cost
        ).round(0),
        "profit_high": (
            expected_yield * world.p_high[k] - world.cost
        ).round(0),
    }

    table["profit_med"][~mask[0, 0, :-1]] = np.nan

    # The final action is fallow (index world.C). Keep it as a valid outcome.
    best = int(probs.argmax())
    output = {}

    adoption_name = f"advisor adopted by {int(adoption * 100)}%"
    scenario_names = [
        "historical",
        "greedy recommender",
        "advisor",
        adoption_name,
    ]

    for name in scenario_names:
        e = _env(
            world, k, site, acres, risk, n, seed,
            agent, previous_crop=previous_crop,
        )
        observation = e.obs()
        action_mask = e.mask()

        advisor_actions = agent.act(observation, action_mask)[0]
        historical_actions = hist(observation, action_mask, e)
        greedy_actions = greedy(observation, action_mask, e)

        if name == "historical":
            actions = historical_actions
        elif name == "greedy recommender":
            actions = greedy_actions
        elif name == "advisor":
            actions = advisor_actions
        else:
            actions = np.where(
                np.arange(n)[None, :] < int(adoption * n),
                advisor_actions,
                historical_actions,
            )

        # The first simulated farmer represents the user's farm.
        if name in ("advisor", adoption_name):
            actions[0, 0] = best

        _, _, _, info = e.step(actions)

        crowd = info["ratio"][0]
        sown = info["share"][0, :-1] > 0.02

        output[name] = {
            "share": info["share"][0],
            "avg_profit": float(info["profit"].mean()),
            "user_choice": int(actions[0, 0]),
            "user_profit": float(info["profit"][0, 0]),
            "price_vs_forecast": (
                info["p_sim"][0] / np.maximum(info["p_med"][0], 1e-9) - 1
            ),
            "oversupplied": [
                world.crops[j]
                for j in range(world.C)
                if sown[j] and crowd[j] > 1.2
            ],
            "soil_n_before": float(info["soil_n_before"][0, 0]),
            "soil_n_after": float(info["soil_n_after"][0, 0]),
            "soil_n_change": float(info["soil_n_change"][0, 0]),
            "rotation_penalty": float(info["rotation_penalty"][0, 0]),
            "repeated_crop": bool(info["repeated_crop"][0, 0]),
            "legume": bool(info["legume"][0, 0]),
        }

    return table, output, best
