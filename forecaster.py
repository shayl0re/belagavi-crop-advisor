"""Price forecaster = the notebook's pipeline (cleaning, weekly table, features, 2-stage quantile
GBM) condensed into a module. Differences: sweet potato excluded, horizons 12-18 only (the crop
durations are 13-17 weeks), walk-forward refits so every season is forecast by a model that never saw it."""
import warnings
from types import SimpleNamespace
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
CROPS = ["groundnut", "maize", "onion", "potato", "soybean"]
RULES = {"potato": (["potato"], ["sweet"]), "onion": (["onion"], ["green"]),
         "groundnut": (["groundnut", "ground nut"], ["oil", "seed", "split"]), "maize": (["maize"], []),
         "soybean": (["soyabean", "soybean", "soya bean"], [])}
C = SimpleNamespace(YEAR_START=2013, YEAR_END=2023, WARMUP=1, HORIZONS=list(range(12, 19)),
                    QUANTILES=(0.1, 0.5, 0.9), SPIKE_RATIO=1.25, MAX_FILL=2, OUTLIER=8.0,
                    COVID=("2020-03-23", "2020-06-30"), MIN_TRAIN_YEARS_SPIKE=2, SEED=0)
FEATURES = ["log_p_vs_longrun", "ret_1", "ret_4", "ret_13", "ret_52", "ratio_trailing52", "seasonal_index",
            "spike_lastyr", "spike_lastyr_window", "spike_recent4", "woy_sin", "woy_cos", "covid"]
BASE = FEATURES + ["h"] + [f"crop_{c}" for c in CROPS]
STAGE2 = BASE + ["spike_prob"]


def match_crop(name):
    s = str(name).lower()
    for c, (inc, exc) in RULES.items():
        if any(a in s for a in inc) and not any(x in s for x in exc):
            return c


def load_weekly(path):
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={"Arrival_Date": "date", "Market": "market", "Variety": "variety",
                            "Min_Price": "min", "Max_Price": "max", "Modal_Price": "modal"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    d = df["District"].str.lower()
    df = df[d.str.contains("belgaum|belagavi")].copy()
    df["crop"] = df["Commodity"].apply(match_crop)
    df = df.dropna(subset=["date", "modal", "crop"])
    df = df[(df.modal > 0) & ~(df["min"] > df["max"])]
    med = df.groupby("crop")["modal"].transform("median")
    df = df[(df.modal <= C.OUTLIER * med) & (df.modal >= med / C.OUTLIER)]
    df = df.drop_duplicates(["date", "market", "crop", "variety", "modal"])
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    g = df.groupby(["crop", "week"])["modal"].median()
    weeks = pd.date_range(f"{C.YEAR_START - C.WARMUP}-01-01", f"{C.YEAR_END}-12-31", freq="W-MON")
    idx = pd.MultiIndex.from_product([CROPS, weeks], names=["crop", "week"])
    w = g.reindex(idx).rename("price").reset_index()
    w["observed"] = w.price.notna()
    w["price"] = w.groupby("crop")["price"].ffill(limit=C.MAX_FILL)
    w["covid"] = ((w.week >= C.COVID[0]) & (w.week <= C.COVID[1])).astype(int)
    return w


def features(w):
    p = w["price"]; f = pd.DataFrame(index=w.index); f["p"] = p
    f["log_p_vs_longrun"] = np.log(p / p.expanding(min_periods=8).mean())
    for L in (1, 4, 13, 52):
        f[f"ret_{L}"] = np.log(p / p.shift(L))
    r = p / p.rolling(52, min_periods=40).mean()
    f["ratio_trailing52"] = r
    spike = (r >= C.SPIKE_RATIO).astype(float).where(r.notna()); f["spike"] = spike
    woy = np.minimum(w.index.isocalendar().week.values.astype(int), 52)
    f["seasonal_index"] = r.groupby(woy).transform(lambda s: s.shift(1).expanding().mean())
    f["spike_lastyr"] = spike.shift(52)
    f["spike_lastyr_window"] = spike.shift(48).rolling(9, min_periods=1).max()
    f["spike_recent4"] = spike.rolling(4, min_periods=1).max()
    f["woy_sin"], f["woy_cos"], f["covid"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52), w["covid"]
    return f


def long_dataset(weekly):
    parts = []
    for crop, sub in weekly.groupby("crop"):
        F = features(sub.set_index("week").sort_index())
        for h in C.HORIZONS:
            fr = F[FEATURES].copy(); fr["h"], fr["crop"], fr["origin"] = h, crop, F.index
            fr["target_date"] = F.index + pd.Timedelta(weeks=h)
            fr["p"], fr["p_target"] = F["p"], F["p"].shift(-h)
            fr["tgt_logret"] = np.log(fr["p_target"] / fr["p"]); fr["tgt_spike"] = F["spike"].shift(-h)
            parts.append(fr)
    ds = pd.concat(parts, ignore_index=True)
    ds = ds[(ds.origin >= pd.Timestamp(C.YEAR_START, 1, 1)) & ds.p.notna() & ds.tgt_logret.notna()]
    for c in CROPS:
        ds[f"crop_{c}"] = (ds.crop == c).astype(int)
    return ds.reset_index(drop=True)


def _clf():
    return Pipeline([("d", VarianceThreshold(0.0)), ("m", HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100, early_stopping=False, random_state=C.SEED))])

def _qreg(q):
    return Pipeline([("d", VarianceThreshold(0.0)), ("m", HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=False, random_state=C.SEED))])


def fit_models(train):
    tr = train.copy(); oof = pd.Series(np.nan, index=tr.index)
    for y in sorted(tr.origin.dt.year.unique())[C.MIN_TRAIN_YEARS_SPIKE:]:
        val = tr.origin.dt.year == y
        fit = tr[(tr.target_date < pd.Timestamp(y, 1, 1)) & tr.tgt_spike.notna()]
        if fit.tgt_spike.nunique() < 2:
            continue
        oof[val] = _clf().fit(fit[BASE], fit.tgt_spike.astype(int)).predict_proba(tr.loc[val, BASE])[:, 1]
    tr["spike_prob"] = oof; tr = tr[tr.spike_prob.notna()]
    full = train[train.tgt_spike.notna()]
    return {"clf": _clf().fit(full[BASE], full.tgt_spike.astype(int)),
            "q": {q: _qreg(q).fit(tr[STAGE2], tr.tgt_logret) for q in C.QUANTILES}}


def bands(models, wk, crop, origin, h):
    """Forecast of the price h weeks after `origin`, using data <= origin only."""
    F = features(wk[wk.index <= origin]).iloc[[-1]].copy()
    F["h"] = h
    for c in CROPS:
        F[f"crop_{c}"] = int(c == crop)
    sp = models["clf"].predict_proba(F[BASE])[:, 1]
    X2 = F[BASE].copy(); X2["spike_prob"] = sp
    raw = np.sort(np.column_stack([models["q"][q].predict(X2[STAGE2]) for q in C.QUANTILES]), axis=1)[0]
    p = float(F["p"].iloc[0])
    return dict(spike=float(sp[0]), p_low=p * np.exp(raw[0]), p_med=p * np.exp(raw[1]), p_high=p * np.exp(raw[2]))
