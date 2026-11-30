"""World = every real-data input the market environment needs, as plain arrays.

K seasons = 2 per year (0 = kharif, 1 = rabi), index k = 2*(year-year0) + season.
C crops, S soil sites (the five Belagavi soil locations). Action C = fallow (don't sow).

Real data goes in through World(...) directly; World.synthetic() is only for smoke tests.
"""
from dataclasses import dataclass
import numpy as np

CROPS = ["groundnut", "maize", "onion", "potato", "soybean", "sweet_potato"]


@dataclass
class World:
    crops: list
    year0: int
    # forecast at sowing time for the harvest price (Rs/quintal), from the quantile forecaster
    p_low: np.ndarray      # (K,C)
    p_med: np.ndarray      # (K,C)
    p_high: np.ndarray     # (K,C)
    spike: np.ndarray      # (K,C) spike probability
    p_actual: np.ndarray   # (K,C) price that actually prevailed at harvest (replayed history)
    weather: np.ndarray    # (K,C) realised yield multiplier from weather (~1.0)
    hist_share: np.ndarray # (K,C) historical share of area among the crops (rows sum to 1)
    area_total: np.ndarray # (K,) acres in the district under these crops that season
    cost: np.ndarray       # (C,) Rs/acre
    yield0: np.ndarray     # (C,) quintals/acre
    season_ok: np.ndarray  # (2,C) bool: crop can be sown in that season
    site_suit: np.ndarray  # (S,C) 0..1 soil/climate suitability
    site_feats: np.ndarray # (S,F) normalised soil features
    flex: np.ndarray       # (C,) price flexibility: price ~ (supply/ref)^-flex
    mono_pen: float = 0.10     # yield loss for same crop two seasons running
    fallow_return: float = 0.0 # Rs/acre from not sowing
    suit_thr: float = 0.35

    def __post_init__(self):
        self.C = len(self.crops)
        self.K = self.p_med.shape[0]
        self.S = self.site_suit.shape[0]
        self.ref_price = np.median(self.p_actual, axis=0)
        f = (0.6 + 0.4 * self.site_suit).mean(0)                       # avg site yield factor
        self.supply_ref = (self.area_total[:, None] * self.hist_share * self.yield0 * f).clip(1.0)
        self.n_years = self.K // 2

    def split_starts(self, test_years, T):
        """Episode start seasons (kharif only). Train never touches test years."""
        t0 = 2 * (min(test_years) - self.year0)
        train = [k for k in range(0, self.K - T + 1) if k + T <= t0]
        test = [k for k in range(0, self.K - T + 1) if k >= t0]
        return train, test

    @staticmethod
    def synthetic(seed=0, years=range(2013, 2024)):
        r = np.random.default_rng(seed)
        years = list(years); K = 2 * len(years); C = len(CROPS)
        base = np.array([5500, 1900, 1800, 2000, 4000, 2500.])
        z = np.zeros((K, C))
        for k in range(1, K):
            z[k] = 0.5 * z[k - 1] + r.normal(0, 0.18, C)
        p_act = base * np.exp(z)
        p_med = p_act * np.exp(r.normal(0, 0.12, (K, C)))
        ok = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 1]], bool)
        share = r.dirichlet(np.ones(C) * 6, K) * ok[np.arange(K) % 2]
        share /= share.sum(1, keepdims=True)
        return World(
            crops=CROPS, year0=years[0], p_low=p_med * 0.75, p_med=p_med, p_high=p_med * 1.3,
            spike=np.clip(r.normal(0.1, 0.05, (K, C)), 0, 1), p_actual=p_act,
            weather=np.exp(r.normal(0, 0.1, (K, C))), hist_share=share,
            area_total=np.full(K, 3e5), cost=np.array([28000, 22000, 55000, 50000, 17000, 30000.]),
            yield0=np.array([8, 22, 60, 50, 7, 25.]), season_ok=ok,
            site_suit=r.uniform(0.3, 1.0, (5, C)), site_feats=r.normal(0, 1, (5, 3)),
            flex=np.array([0.5, 0.5, 1.0, 0.8, 0.6, 0.8]))
