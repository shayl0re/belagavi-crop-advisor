
"""
Train and evaluate multi-season MAPPO on real Belagavi data.

Run:
    python run.py
    python run.py --iters 300
"""

import os
import sys
import pickle
import argparse

import numpy as np
import pandas as pd
import torch

from env import CropMarketEnv
from agents import MAPPO


# ============================================================
# BASELINE POLICIES
# ============================================================

def greedy(obs, mask, env):
    """Choose the crop with the highest expected profit."""
    C = env.C1 - 1
    margins = obs[..., env.margin_idx]
    return np.where(mask[..., :C], margins, -np.inf).argmax(-1)


def rand(obs, mask, env):
    """Choose a random feasible crop."""
    return np.where(
        mask,
        env.rng.random(mask.shape),
        -1
    ).argmax(-1)


def hist(obs, mask, env):
    """Choose crops according to historical district shares."""
    C = env.C1 - 1
    p = (
        env.w.hist_share[env.k][:, None, :]
        * mask[..., :C]
        + 1e-6
    )
    u = env.rng.random(p.shape) ** (1 / p)
    return u.argmax(-1)


def policy_of(agent, greedy_=False):
    return lambda obs, mask, env: agent.act(
        obs, mask, greedy_
    )[0]


# ============================================================
# EVALUATION METRICS
# ============================================================

def gini(x):
    """Calculate average Gini coefficient across simulation batches."""
    x = np.sort(np.asarray(x), axis=1)
    n = x.shape[1]

    numerator = (
        (2 * np.arange(1, n + 1) - n - 1) * x
    ).sum(1)

    denominator = n * x.sum(1) + 1e-9

    return float((numerator / denominator).mean())


def evaluate(
    env,
    pol,
    B=64,
    seed=1,
    fixed_start=None,
    flex_value=None
):
    """
    Evaluate a policy over an episode.

    fixed_start:
        Starting season index. For example, 10 = 2022 Kharif
        when the dataset starts in 2017.

    flex_value:
        Market price sensitivity used for this evaluation.
    """

    env.rng = np.random.default_rng(seed)

    # Reset environment using the requested starting season.
    obs = env.reset(B, k0=fixed_start)

    # Apply flex AFTER reset because reset initializes flex.
    if flex_value is not None:
        env.flex[:] = float(flex_value)

    rows = []

    for _ in range(env.T):

        mask = env.mask()
        actions = pol(obs, mask, env)

        # Calculate regret before taking the action.
        regret, expected_profit = env.ex_ante_regret(actions)

        obs, reward, done, info = env.step(actions)

        sown = info["share"][:, :-1] > 0.02
        profit = info["profit"]

        oversupply_count = (
            (info["ratio"] > 1.2) & sown
        ).sum()

        total_sown = max(int(sown.sum()), 1)

        # Avoid NaN if no crop is sown.
        if sown.any():
            price_distortion = np.abs(
                np.log(
                    np.maximum(info["p_sim"], 1e-9)
                    / np.maximum(info["p_act"], 1e-9)
                )
            )[sown].mean()
        else:
            price_distortion = 0.0

        diversity = np.exp(
            -(
                info["share"]
                * np.log(info["share"] + 1e-9)
            ).sum(1)
        ).mean()

        rows.append({
            "profit": float(profit.mean()),

            "profit_p10": float(
                np.percentile(profit, 10)
            ),

            "loss_rate": float(
                (profit < 0).mean()
            ),

            "oversupply_frequency": float(
                oversupply_count / total_sown
            ),

            "price_distortion": float(
                price_distortion
            ),

            "nash_gap": float(
                regret.mean()
            ),

            "gini": gini(
                np.clip(profit, 0, None)
            ),

            "diversity": float(
                diversity
            ),

            "soil_n_before": float(
                info["soil_n_before"].mean()
            ),

            "soil_n_after": float(
                info["soil_n_after"].mean()
            ),
        })

        if done:
            break

    return pd.DataFrame(rows).mean(numeric_only=True)


# ============================================================
# MODEL TRAINING
# ============================================================

def train(
    world,
    iters=250,
    B=64,
    n_agents=40,
    coop=0.0,
    centralised=True,
    seed=0,
    log=25
):
    """Train a multi-season MAPPO/IPPO agent."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    env = CropMarketEnv(
        world,
        n_agents=n_agents,
        T=4,
        coop=coop,
        split="train",
        augment=True,
        seed=seed,
        multi_season=True
    )

    agent = MAPPO(
        env,
        centralised=centralised
    )

    for iteration in range(iters):

        buffer = agent.collect(B)
        stats = agent.update(buffer)

        if iteration % log == 0 or iteration == iters - 1:

            print(
                f"Seed {seed} | "
                f"Iteration {iteration:4d} | "
                f"Reward {buffer['rew'].mean():.3f} | "
                f"Entropy {stats['ent']:.3f} | "
                f"Value Loss {stats['vl']:.3f}",
                flush=True
            )

    return agent


# ============================================================
# MULTI-SEED ROBUSTNESS EVALUATION
# ============================================================

def evaluate_multiseed(
    world,
    iters=250,
    seeds=range(5),
    flex_values=(0.3, 0.5, 0.8),
    B=64
):

    records = []

    # Determine the index for 2022 Kharif.
    held_out_start = (
        (2022 - world.year0) * 2
    )

    # Four seasons:
    # 2022 Kharif -> 2022 Rabi
    # -> 2023 Kharif -> 2023 Rabi

    if held_out_start + 4 > world.K:
        raise ValueError(
            "The dataset does not contain all four "
            "required held-out seasons."
        )

    for seed in seeds:

        print("\n" + "=" * 55)
        print(f"TRAINING MODEL WITH SEED {seed}")
        print("=" * 55)

        agent = train(
            world,
            iters=iters,
            B=64,
            n_agents=40,
            coop=0.0,
            centralised=True,
            seed=seed
        )

        # Test the same trained model at each flex value.
        for flex_value in flex_values:

            env = CropMarketEnv(
                world,
                n_agents=40,
                T=4,
                split="test",
                test_years=(2022, 2023),
                augment=False,
                seed=seed,
                multi_season=True
            )

            metrics = evaluate(
                env,
                policy_of(agent),
                B=B,
                seed=seed,
                fixed_start=held_out_start,
                flex_value=flex_value
            )

            row = {
                "seed": seed,
                "flex": flex_value
            }

            row.update(metrics.to_dict())
            records.append(row)

            print(
                f"Seed {seed} | "
                f"Flex {flex_value:.1f} | "
                f"Profit {metrics['profit']:.2f} | "
                f"Nash Gap {metrics['nash_gap']:.3f} | "
                f"Oversupply {metrics['oversupply_frequency']:.3f}",
                flush=True
            )

    # --------------------------------------------------------
    # SAVE INDIVIDUAL SEED RESULTS
    # --------------------------------------------------------

    raw_results = pd.DataFrame(records)

    raw_results.to_csv(
        "results_multiseed_by_seed.csv",
        index=False
    )

    # --------------------------------------------------------
    # CALCULATE MEAN AND STANDARD DEVIATION
    # --------------------------------------------------------

    metrics_to_summarize = [
        "profit",
        "nash_gap",
        "oversupply_frequency",
        "profit_p10",
        "loss_rate",
        "price_distortion",
        "gini",
        "diversity",
        "soil_n_before",
        "soil_n_after"
    ]

    summary = (
        raw_results
        .groupby("flex")[metrics_to_summarize]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        "results_multiseed.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("MULTI-SEED EVALUATION RESULTS")
    print("=" * 65)

    print(
        summary.round(3).to_string(index=False)
    )

    print("\nSaved:")
    print("1. results_multiseed.csv")
    print("2. results_multiseed_by_seed.csv")

    return raw_results, summary


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--iters",
        type=int,
        default=250,
        help="Number of training iterations per seed"
    )

    args = parser.parse_args()

    torch.set_num_threads(1)

    # Load actual Belagavi dataset.
    if not os.path.exists("real_world.pkl"):
        raise FileNotFoundError(
            "real_world.pkl not found. "
            "Run build_world.py first."
        )

    with open("real_world.pkl", "rb") as file:
        world = pickle.load(file)

    print("Loaded real Belagavi dataset.")
    print(f"Number of crops: {world.C}")
    print(f"Number of sites: {world.S}")
    print(f"Available seasons: {world.K}")
    print(f"Training iterations: {args.iters}")

    # Run five-seed, three-flex robustness experiment.
    evaluate_multiseed(
        world,
        iters=args.iters,
        seeds=range(5),
        flex_values=(0.3, 0.5, 0.8),
        B=64
    )
