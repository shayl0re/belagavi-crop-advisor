
"""Train multi-season agents on the real Belagavi world.

Usage:
    python train_real.py
    python train_real.py 300

New checkpoints are saved with the _multiseason suffix.
Existing checkpoint files are never overwritten.
"""

import os
import sys
import pickle
import torch

from env import CropMarketEnv
from agents import MAPPO

torch.set_num_threads(1)

WORLD_FILE = "real_world.pkl"
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 250

if not os.path.exists(WORLD_FILE):
    raise FileNotFoundError(
        f"{WORLD_FILE} was not found. Run build_world.py first."
    )

with open(WORLD_FILE, "rb") as file:
    world = pickle.load(file)


def train_real_agent(coop=0.0, centralised=True, seed=0):
    torch.manual_seed(seed)

    env = CropMarketEnv(
        world,
        n_agents=40,
        T=4,
        coop=coop,
        split="train",
        augment=True,
        seed=seed,
        multi_season=True,
    )

    agent = MAPPO(
        env,
        centralised=centralised,
        ent=0.05,
        lr=1e-4,
    )

    for iteration in range(ITERS):
        buffer = agent.collect(32)
        stats = agent.update(buffer)

        if iteration % 50 == 0 or iteration == ITERS - 1:
            print(
                f"coop={coop:.1f} centralised={centralised} "
                f"iteration={iteration:4d} "
                f"reward={buffer['rew'].mean():.3f} "
                f"entropy={stats['ent']:.3f} "
                f"value_loss={stats['vl']:.3f}",
                flush=True,
            )

    return agent


def save_new_checkpoint(agent, filename):
    if os.path.exists(filename):
        raise FileExistsError(
            f"{filename} already exists. It was not overwritten. "
            "Rename or back up that file before saving another model."
        )

    agent.save(filename)
    print(f"Saved: {filename}", flush=True)


if __name__ == "__main__":
    configurations = [
        (
            "real_mappo_selfish_multiseason.pt",
            0.0,
            True,
            11,
        ),
        (
            "real_ippo_selfish_multiseason.pt",
            0.0,
            False,
            12,
        ),
        (
            "real_mappo_coop_multiseason.pt",
            1.0,
            True,
            13,
        ),
        (
            "real_mappo_mix_multiseason.pt",
            0.5,
            True,
            14,
        ),
    ]

    for filename, coop, centralised, seed in configurations:
        print(f"\nTraining {filename}")
        if os.path.exists(filename):
            raise FileExistsError(
                f"{filename} already exists. No checkpoints have been "
                "overwritten. Move or rename it before retraining."
            )

        model = train_real_agent(
            coop=coop,
            centralised=centralised,
            seed=seed,
        )
        save_new_checkpoint(model, filename)

    print("\nAll multi-season models have been trained and saved.")
