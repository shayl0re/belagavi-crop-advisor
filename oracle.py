import numpy as np
def nash_oracle(obs, mask, env, iters=60, frac=0.15):
    """Best-response dynamics on the stage game -> approximate Nash equilibrium actions."""
    a = np.where(mask, env.rng.random(mask.shape), -1).argmax(-1)
    for _ in range(iters):
        br = env.payoffs(a).argmax(-1)
        sw = env.rng.random(a.shape) < frac
        a = np.where(sw, br, a)
    return a
