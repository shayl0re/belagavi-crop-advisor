
"""Batched crop-market environment with optional multi-season soil dynamics.

Legacy mode preserves the original observation dimensions and reward calculation.
Multi-season mode adds soil nitrogen and rotation features to each crop token.
"""

import numpy as np


class CropMarketEnv:
    LEGACY_DT = 11
    MULTI_DT = 13

    def __init__(
        self,
        world,
        n_agents=40,
        T=4,
        coop=0.0,
        split="train",
        test_years=(2022, 2023),
        augment=True,
        seed=0,
        multi_season=False,
    ):
        self.w = world
        self.N = n_agents
        self.T = T
        self.coop = coop
        self.augment = augment
        self.multi_season = multi_season
        self.DT = self.MULTI_DT if multi_season else self.LEGACY_DT

        tr, te = world.split_starts(test_years, T)
        self.starts = np.asarray(tr if split == "train" else te, dtype=int)
        if len(self.starts) == 0:
            raise ValueError(
                f"No {split} starting years available for T={T}. "
                "Check the requested split and test_years."
            )

        self.rng = np.random.default_rng(seed)
        C = world.C
        self.C1 = C + 1
        self.Dc = world.site_feats.shape[1] + 2 + 2 + 2 * self.C1
        self.D = self.Dc + self.C1 * self.DT
        self.margin_idx = self.Dc + 8 + self.DT * np.arange(C)

        names = [str(x).lower() for x in world.crops]
        self.legume_idx = np.array(
            [i for i, name in enumerate(names)
             if "soy" in name or "groundnut" in name or "peanut" in name],
            dtype=int,
        )

    def reset(self, B, k0=None):
        w, N, C = self.w, self.N, self.w.C
        self.B = B
        self.t = 0

        self.k0 = (
            self.rng.choice(self.starts, B)
            if k0 is None
            else np.full(B, int(k0), dtype=int)
        )
        if np.any(self.k0 < 0) or np.any(self.k0 + self.T > w.K):
            raise ValueError("Requested episode extends beyond available world seasons.")

        self.site = self.rng.integers(0, w.S, (B, N))
        self.area = self.rng.lognormal(np.log(3.0), 0.6, (B, N)).clip(0.5, 20)
        self.risk = self.rng.uniform(0, 1, (B, N))
        self.prev = np.full((B, N), C, dtype=int)

        sh = w.hist_share[np.maximum(self.k0 - 1, 0)]
        self.last = np.concatenate(
            [sh * 0.95, np.full((B, 1), 0.05)], axis=1
        )

        if self.augment:
            self.pscale = np.exp(self.rng.normal(0, 0.15, (B, C)))
            self.flex = w.flex * np.exp(self.rng.normal(0, 0.3, (B, C)))
        else:
            self.pscale = np.ones((B, C))
            self.flex = np.tile(w.flex, (B, 1))

        # site_feats[:, 1] is standardized soil nitrogen in build_world.py.
        # Convert it to a bounded relative index, not a physical concentration.
        soil_z = np.asarray(w.site_feats[self.site, 1], dtype=float)
        self.soil_n = np.clip(0.65 + 0.10 * soil_z, 0.20, 0.90)

        return self.obs()

    @property
    def k(self):
        return self.k0 + self.t

    def _prices(self, name):
        return getattr(self.w, name)[self.k] * self.pscale

    def _nitrogen_yield_factor(self):
        if not self.multi_season:
            return np.ones((self.B, self.N))
        return 0.80 + 0.40 * self.soil_n

    def _fertilizer_cost(self):
        if not self.multi_season:
            return np.broadcast_to(
                self.w.cost, (self.B, self.N, self.w.C)
            )
        factor = np.clip(1.10 - 0.20 * self.soil_n, 0.85, 1.15)
        return self.w.cost[None, None, :] * factor[..., None]

    def _yield_per_area(self):
        suit = self.w.site_suit[self.site]
        base = self.w.yield0[None, None, :] * (0.6 + 0.4 * suit)
        return base * self._nitrogen_yield_factor()[..., None]

    def mask(self):
        w = self.w
        suit = w.site_suit[self.site]
        ok = (
            w.season_ok[self.k % 2][:, None, :]
            & (suit >= w.suit_thr)
        )
        return np.concatenate(
            [ok, np.ones((self.B, self.N, 1), dtype=bool)], axis=-1
        )

    def obs(self):
        w, B, N, C = self.w, self.B, self.N, self.w.C
        lo = self._prices("p_low")
        md = self._prices("p_med")
        hi = self._prices("p_high")
        ref = w.ref_price
        suit = w.site_suit[self.site]

        yexp = (
            w.yield0[None, None, :]
            * (0.6 + 0.4 * suit)
            * self._nitrogen_yield_factor()[..., None]
        )
        costs = self._fertilizer_cost()
        margin = (yexp * md[:, None, :] - costs) / 1e4

        def sz(x):
            return np.broadcast_to(x[:, None, :], (B, N, C))

        feats = [
            sz(np.log(lo / ref)),
            sz(np.log(md / ref)),
            sz(np.log(hi / ref)),
            sz(w.spike[self.k]),
            suit,
            sz(self.last[:, :C]),
            costs / 1e4,
            yexp / max(float(w.yield0.max()), 1e-9),
            margin,
            (self.prev[..., None] == np.arange(C)).astype(float),
            np.zeros((B, N, C)),
        ]

        if self.multi_season:
            feats.extend([
                np.broadcast_to(
                    self.soil_n[..., None], (B, N, C)
                ),
                (self.prev[..., None] == np.arange(C)).astype(float),
            ])

        tok = np.stack(feats, axis=-1)
        fal = np.zeros((B, N, 1, self.DT), dtype=float)
        fal[..., -1] = 1.0
        tok = np.concatenate([tok, fal], axis=2).reshape(B, N, -1)

        season = np.eye(2)[self.k % 2]
        ctx = np.concatenate([
            w.site_feats[self.site],
            np.log(self.area)[..., None],
            self.risk[..., None],
            np.broadcast_to(season[:, None, :], (B, N, 2)),
            np.eye(self.C1)[self.prev],
            np.broadcast_to(self.last[:, None, :], (B, N, self.C1)),
        ], axis=-1)

        return np.concatenate([ctx, tok], axis=-1).astype(np.float32)

    def _supply(self, a):
        w, C = self.w, self.w.C
        oh = np.eye(C + 1)[a][..., :C]
        yn = self._yield_per_area()
        q = (
            w.area_total[self.k][:, None]
            * self.area
            / self.area.sum(1, keepdims=True)
        )
        return (oh * yn * q[..., None]).sum(1), oh

    def _soil_update(self, actions):
        """Update nitrogen after harvest; return before/after and rotation data."""
        before = self.soil_n.copy()
        C = self.w.C
        cropped = actions < C
        legume = np.zeros_like(cropped, dtype=bool)

        if len(self.legume_idx):
            legume = np.isin(actions, self.legume_idx)

        repeated = cropped & (actions == self.prev)

        # Relative index changes per season.
        change = np.where(legume, 0.14, -0.07)
        change = np.where(cropped, change, 0.015)
        change -= repeated * 0.04

        after = np.clip(before + change, 0.05, 1.0)
        return before, after, repeated, legume

    def step(self, a):
        w, C = self.w, self.w.C
        a = np.asarray(a, dtype=int)
        if a.shape != (self.B, self.N):
            raise ValueError(f"Expected action shape {(self.B, self.N)}, got {a.shape}")
        if np.any(a < 0) or np.any(a > C):
            raise ValueError("Action index outside valid crop/fallow range.")

        valid = np.take_along_axis(self.mask(), a[..., None], axis=-1)[..., 0]
        if not np.all(valid):
            raise ValueError("One or more selected crops are not season/site feasible.")

        S, oh = self._supply(a)
        ratio = (S / w.supply_ref[self.k]).clip(0.25, 4.0)
        p_sim = self._prices("p_actual") * ratio ** (-self.flex)

        suit = w.site_suit[self.site]
        mono = ((a == self.prev) & (a < C))
        nitrogen_factor = self._nitrogen_yield_factor()
        base_yield = (
            w.yield0[None, None, :]
            * (0.6 + 0.4 * suit)
            * w.weather[self.k][:, None, :]
            * nitrogen_factor[..., None]
        )

        rotation_factor = np.ones((self.B, self.N))
        if self.multi_season:
            rotation_factor = np.where(mono, 0.95, 1.0)

        Y = base_yield * (1 - w.mono_pen * mono[..., None])
        Y *= rotation_factor[..., None]

        costs = self._fertilizer_cost()
        crop_profit = Y * p_sim[:, None, :] - costs
        profit = np.where(
            a < C,
            (oh * crop_profit).sum(-1),
            w.fallow_return,
        )

        utility = np.where(
            profit > 0, profit, (1 + self.risk) * profit
        ) / 1e4
        reward = (
            (1 - self.coop) * utility
            + self.coop * utility.mean(1, keepdims=True)
        )

        fallow_area = ((a == C) * self.area).sum(1, keepdims=True)
        share = np.concatenate([
            (oh * self.area[..., None]).sum(1),
            fallow_area,
        ], axis=1)
        share /= share.sum(1, keepdims=True)

        soil_before = self.soil_n.copy()
        if self.multi_season:
            soil_before, soil_after, repeated, legume = self._soil_update(a)
            self.soil_n = soil_after
        else:
            soil_after = self.soil_n.copy()
            repeated = mono
            legume = np.zeros_like(mono, dtype=bool)

        info = dict(
            ratio=ratio,
            share=share,
            profit=profit,
            p_sim=p_sim,
            p_act=self._prices("p_actual"),
            p_med=self._prices("p_med"),
            aux=np.log(ratio).astype(np.float32),
            soil_n_before=soil_before.copy(),
            soil_n_after=soil_after.copy(),
            soil_n_change=(soil_after - soil_before),
            rotation_penalty=(mono & self.multi_season).astype(float) * 0.05,
            repeated_crop=repeated,
            legume=legume,
        )

        self.prev = a.copy()
        self.last = share
        self.t += 1
        done = self.t >= self.T
        return (None if done else self.obs()), reward.astype(np.float32), done, info

    def payoffs(self, a):
        w, C = self.w, self.w.C
        S, oh = self._supply(a)
        yn = self._yield_per_area()
        q = (
            w.area_total[self.k][:, None]
            * self.area
            / self.area.sum(1, keepdims=True)
        )
        qic = yn * q[..., None]

        ratio = (
            (S[:, None, :] + qic * (1 - oh))
            / w.supply_ref[self.k][:, None, :]
        ).clip(0.25, 4.0)

        price = (
            self._prices("p_med")[:, None, :]
            * ratio ** (-self.flex[:, None, :])
        )
        costs = self._fertilizer_cost()
        mono = (a[..., None] == self.prev[..., None]) & (a[..., None] < C)
        yield_factor = 1 - w.mono_pen * mono
        if self.multi_season:
            yield_factor *= np.where(mono, 0.95, 1.0)

        prof = np.where(
            self.mask()[..., :C],
            yn * price * yield_factor - costs,
            -np.inf,
        )
        return np.concatenate([
            prof,
            np.full((self.B, self.N, 1), w.fallow_return),
        ], axis=-1)

    def ex_ante_regret(self, a):
        P = self.payoffs(a)
        cur = np.take_along_axis(P, a[..., None], axis=-1)[..., 0]
        return (P.max(-1) - cur).clip(0), cur
