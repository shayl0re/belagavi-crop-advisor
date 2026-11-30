"""Batched multi-farmer crop market. One step = one sowing season; all farmers choose at once.

Price at harvest = replayed historical price x (district supply / reference supply)^-flex.
So a crop everybody picks gets a lower price than the forecaster expects: the congestion game.
"""
import numpy as np


class CropMarketEnv:
    DT = 11   # per-crop token features

    def __init__(self, world, n_agents=40, T=4, coop=0.0, split="train", test_years=(2022, 2023),
                 augment=True, seed=0):
        self.w, self.N, self.T, self.coop, self.augment = world, n_agents, T, coop, augment
        tr, te = world.split_starts(test_years, T)
        self.starts = np.array(tr if split == "train" else te)
        self.rng = np.random.default_rng(seed)
        C = world.C
        self.C1 = C + 1
        self.Dc = world.site_feats.shape[1] + 2 + 2 + 2 * self.C1
        self.D = self.Dc + self.C1 * self.DT
        self.margin_idx = self.Dc + 8 + self.DT * np.arange(C)   # greedy-baseline feature

    # ------------------------------------------------------------------ reset / obs
    def reset(self, B, k0=None):
        w, N, C = self.w, self.N, self.w.C
        self.B, self.t = B, 0
        self.k0 = self.rng.choice(self.starts, B) if k0 is None else np.full(B, k0)
        self.site = self.rng.integers(0, w.S, (B, N))
        self.area = self.rng.lognormal(np.log(3.0), 0.6, (B, N)).clip(0.5, 20)
        self.risk = self.rng.uniform(0, 1, (B, N))
        self.prev = np.full((B, N), C)
        sh = w.hist_share[np.maximum(self.k0 - 1, 0)]
        self.last = np.concatenate([sh * 0.95, np.full((B, 1), 0.05)], 1)
        if self.augment:   # stop the policy memorising the few real seasons
            self.pscale = np.exp(self.rng.normal(0, 0.15, (B, C)))
            self.flex = w.flex * np.exp(self.rng.normal(0, 0.3, (B, C)))
        else:
            self.pscale, self.flex = np.ones((B, C)), np.tile(w.flex, (B, 1))
        return self.obs()

    @property
    def k(self):
        return self.k0 + self.t

    def _prices(self, name):
        return getattr(self.w, name)[self.k] * self.pscale

    def mask(self):
        w = self.w
        suit = w.site_suit[self.site]                                   # (B,N,C)
        ok = w.season_ok[self.k % 2][:, None, :] & (suit >= w.suit_thr)
        return np.concatenate([ok, np.ones((self.B, self.N, 1), bool)], -1)

    def obs(self):
        w, B, N, C = self.w, self.B, self.N, self.w.C
        lo, md, hi = self._prices("p_low"), self._prices("p_med"), self._prices("p_high")
        ref = w.ref_price
        suit = w.site_suit[self.site]
        yexp = w.yield0 * (0.6 + 0.4 * suit)
        margin = (yexp * md[:, None, :] - w.cost) / 1e4
        sz = lambda x: np.broadcast_to(x[:, None, :], (B, N, C))
        feats = [sz(np.log(lo / ref)), sz(np.log(md / ref)), sz(np.log(hi / ref)), sz(w.spike[self.k]),
                 suit, sz(self.last[:, :C]), np.broadcast_to(w.cost / 1e4, (B, N, C)),
                 yexp / w.yield0.max(), margin, (self.prev[..., None] == np.arange(C)).astype(float),
                 np.zeros((B, N, C))]
        tok = np.stack(feats, -1)                                       # (B,N,C,DT)
        fal = np.zeros((B, N, 1, self.DT)); fal[..., -1] = 1.0
        tok = np.concatenate([tok, fal], 2).reshape(B, N, -1)
        season = np.eye(2)[self.k % 2]
        ctx = np.concatenate([
            w.site_feats[self.site], np.log(self.area)[..., None], self.risk[..., None],
            np.broadcast_to(season[:, None, :], (B, N, 2)), np.eye(self.C1)[self.prev],
            np.broadcast_to(self.last[:, None, :], (B, N, self.C1))], -1)
        return np.concatenate([ctx, tok], -1).astype(np.float32)

    # ------------------------------------------------------------------ dynamics
    def _supply(self, a):
        """Nominal district supply by crop (no weather: the replayed price already has it)."""
        w, C = self.w, self.w.C
        oh = np.eye(C + 1)[a][..., :C]
        yn = w.yield0 * (0.6 + 0.4 * w.site_suit[self.site])
        q = w.area_total[self.k][:, None] * self.area / self.area.sum(1, keepdims=True)
        return (oh * yn * q[..., None]).sum(1), oh

    def step(self, a):
        w, C = self.w, self.w.C
        S, oh = self._supply(a)
        ratio = (S / w.supply_ref[self.k]).clip(0.25, 4.0)
        p_sim = self._prices("p_actual") * ratio ** (-self.flex)
        suit = w.site_suit[self.site]
        mono = ((a == self.prev) & (a < C))[..., None]
        Y = w.yield0 * (0.6 + 0.4 * suit) * w.weather[self.k][:, None, :] * (1 - w.mono_pen * mono)
        profit = np.where(a < C, (oh * (Y * p_sim[:, None, :] - w.cost)).sum(-1), w.fallow_return)
        u = np.where(profit > 0, profit, (1 + self.risk) * profit) / 1e4
        r = (1 - self.coop) * u + self.coop * u.mean(1, keepdims=True)
        fal = ((a == C) * self.area).sum(1, keepdims=True)
        share = np.concatenate([(oh * self.area[..., None]).sum(1), fal], 1)
        share /= share.sum(1, keepdims=True)
        info = dict(ratio=ratio, share=share, profit=profit, p_sim=p_sim,
                    p_act=self._prices("p_actual"), p_med=self._prices("p_med"),
                    aux=np.log(ratio).astype(np.float32))
        self.prev, self.last, self.t = a.copy(), share, self.t + 1
        done = self.t >= self.T
        return (None if done else self.obs()), r.astype(np.float32), done, info

    def payoffs(self, a):
        """Expected profit/acre of every option for every farmer if they alone deviate (forecast
        prices, true crowding rule). (B,N,C+1), invalid crops = -inf. Call BEFORE step."""
        w, C = self.w, self.w.C
        S, oh = self._supply(a)
        yn = w.yield0 * (0.6 + 0.4 * w.site_suit[self.site])
        q = w.area_total[self.k][:, None] * self.area / self.area.sum(1, keepdims=True)
        qic = yn * q[..., None]
        ratio = ((S[:, None, :] + qic * (1 - oh)) / w.supply_ref[self.k][:, None, :]).clip(0.25, 4.0)
        price = self._prices("p_med")[:, None, :] * ratio ** (-self.flex[:, None, :])
        prof = np.where(self.mask()[..., :C], yn * price - w.cost, -np.inf)
        return np.concatenate([prof, np.full((self.B, self.N, 1), w.fallow_return)], -1)

    def ex_ante_regret(self, a):
        """Nash gap: expected gain from the best unilateral switch. 0 = nobody wants to deviate."""
        P = self.payoffs(a)
        cur = np.take_along_axis(P, a[..., None], -1)[..., 0]
        return (P.max(-1) - cur).clip(0), cur
