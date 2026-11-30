"""Walk-forward forecasts for every (crop, season): saves bands.csv. Run once (~10 min on CPU)."""
import sys, pandas as pd, numpy as np
import forecaster as fc

PRICES = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/market_prices_cleaned.csv"
DUR_W = {"groundnut": 17, "maize": 14, "onion": 17, "potato": 13, "soybean": 14}   # Growth_Duration_Days / 7
SOW = {0: (6, 15), 1: (10, 25)}                                                    # kharif mid-June, rabi late-Oct
CUTS = {2017: [2017, 2018], 2019: [2019, 2020], 2021: [2021], 2022: [2022, 2023]}

weekly = fc.load_weekly(PRICES); weekly.to_csv("weekly_prices.csv", index=False)
ds = fc.long_dataset(weekly)
rows = []
for cut, years in CUTS.items():
    t0 = pd.Timestamp(cut, 1, 1)
    models = fc.fit_models(ds[(ds.origin < t0) & (ds.target_date < t0)])
    print("fitted cutoff", cut, flush=True)
    for y in years:
        for s, (m, d) in SOW.items():
            for c in fc.CROPS:
                wk = weekly[weekly.crop == c].set_index("week").sort_index()
                want = pd.Timestamp(y, m, d)
                ok = wk.index[(wk.index <= want) & wk.price.notna()]
                if len(ok) == 0 or (want - ok.max()).days > 42:
                    continue
                o = ok.max(); h = DUR_W[c]
                tgt = o + pd.Timedelta(weeks=h)
                near = wk.price[(wk.index >= tgt - pd.Timedelta(weeks=2)) & (wk.index <= tgt + pd.Timedelta(weeks=2))].dropna()
                rows.append(dict(crop=c, year=y, season=s, origin=o, h=h, cutoff=cut, p_now=wk.price[o],
                                 p_actual=float(near.iloc[(abs((near.index - tgt).days)).argmin()]) if len(near) else np.nan,
                                 **fc.bands(models, wk, c, o, h)))
pd.DataFrame(rows).to_csv("bands.csv", index=False); print("done", len(rows))
