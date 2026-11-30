"""Real Belagavi World from the CSVs + bands.csv (walk-forward forecasts). Seasons: 2017-2023, kharif/rabi."""
import pickle, numpy as np, pandas as pd
from world import World

CROPS = ["groundnut", "maize", "onion", "potato", "soybean"]
NAMES = {"groundnut": "Groundnut", "maize": "Maize", "onion": "Onion", "potato": "Potato", "soybean": "Soyabean"}
YEAR0, YEAR1 = 2017, 2023
HA2AC = 2.4711


def build_real_world(data="/mnt/user-data/uploads", bands_csv="bands.csv", weekly_csv="weekly_prices.csv", verbose=True):
    C, K = len(CROPS), 2 * (YEAR1 - YEAR0 + 1)
    # ---- economics (provisional, user-supplied) and requirements
    e = pd.read_csv(f"{data}/crop_economics_updated.csv").set_index("Crop")
    e.index = e.index.str.lower().str.replace(" ", "_")
    cost = e.loc[CROPS, "Total_Cultivation_Cost_Per_Acre_INR"].values.astype(float)
    yield0 = e.loc[CROPS, "Expected_Yield_Quintals_Per_Acre"].values.astype(float)
    req = pd.read_csv(f"{data}/crop_requirements.csv").set_index("Crop")
    req.index = req.index.str.lower().str.replace(" ", "_")
    # ---- soil sites: z-scored features; suitability from pH vs ideal range (soft, 1.5 pH units to zero)
    s = pd.read_csv(f"{data}/belagavi_five_agents_soil_v2.csv")
    f = s[["ph_water", "nitrogen_g_per_kg", "organic_carbon_density_raw"]].astype(float)
    site_feats = ((f - f.mean()) / f.std()).values
    suit = np.zeros((len(s), C))
    for j, c in enumerate(CROPS):
        lo, hi = req.loc[c, "Ideal_pH_Min"], req.loc[c, "Ideal_pH_Max"]
        d = np.maximum(0, np.maximum(lo - s.ph_water.values, s.ph_water.values - hi))
        suit[:, j] = np.clip(1 - d / 1.5, 0, 1)
    # ---- DES production: area shares per (year, season), district area under these crops
    p = pd.read_csv(f"{data}/crop_production_cleaned.csv")
    p = p[p.district_name.str.contains("belag|belgaum", case=False, na=False) & p.season.isin(["Kharif", "Rabi"])]
    p = p[p.crop_name.isin(NAMES.values())].copy()
    p["crop"] = p.crop_name.map({v: k for k, v in NAMES.items()}); p["y"] = p.year.str[:4].astype(int)
    p["acres"] = p.area * HA2AC
    A = p.pivot_table(index=["y", "season"], columns="crop", values="acres", aggfunc="sum").reindex(columns=CROPS)
    Q = p.pivot_table(index=["y", "season"], columns="crop", values="production", aggfunc="sum").reindex(columns=CROPS) * 10  # t -> q
    share_all = A.fillna(0).div(A.fillna(0).sum(axis=1), axis=0)
    # allowed crops per season: >=1% of that season's area on average 2013-22
    ok = np.zeros((2, C), bool)
    for si, sn in enumerate(["Kharif", "Rabi"]):
        ok[si] = share_all.xs(sn, level="season").loc[2013:2022].mean().values >= 0.01
    hs, at = np.zeros((K, C)), np.zeros(K)
    for k in range(K):
        y, si = YEAR0 + k // 2, k % 2
        yy = min(y, 2022)                                   # DES ends at 2022-23: carry forward
        row = A.loc[(yy, ["Kharif", "Rabi"][si])].fillna(0).values
        at[k] = row.sum()
        sh = np.where(ok[si], np.maximum(row / row.sum(), 0.005), 0.0)
        hs[k] = sh / sh.sum()
    # ---- bands (forecast) and replayed harvest price
    b = pd.read_csv(bands_csv)
    arr = {n: np.full((K, C), np.nan) for n in ["p_low", "p_med", "p_high", "spike", "p_actual"]}
    for _, r in b.iterrows():
        k, j = 2 * (int(r.year) - YEAR0) + int(r.season), CROPS.index(r.crop)
        for n in arr:
            arr[n][k, j] = r[n]
    nan_act = np.isnan(arr["p_actual"]); arr["p_actual"] = np.where(nan_act, arr["p_med"], arr["p_actual"])
    for n in arr:   # crops with no price this season cannot be sown
        ok_k = ~np.isnan(arr[n])
        arr[n] = np.where(ok_k, arr[n], np.nanmedian(arr[n], 0))
    # ---- weather: rainfall anomaly vs same-season mean -> yield multiplier (rainfed kharif, mild for irrigated rabi)
    w = pd.read_csv(f"{data}/weather_daily_cleaned_v2.csv", parse_dates=["Date"])
    rain = {}
    for y in range(2013, YEAR1 + 1):
        rain[(y, 0)] = w[(w.Date >= f"{y}-06-01") & (w.Date <= f"{y}-09-30")].Precipitation_mm.sum()
        rain[(y, 1)] = w[(w.Date >= f"{y}-10-01") & (w.Date <= f"{y+1}-01-31")].Precipitation_mm.sum() if y < YEAR1 else np.nan
    wf = np.ones((K, C))
    for k in range(K):
        y, si = YEAR0 + k // 2, k % 2
        hist = np.nanmean([rain[(yy, si)] for yy in range(2013, 2023)])
        r = rain[(y, si)]
        if not np.isnan(r):
            wf[k] = 1 + (0.25 if si == 0 else 0.05) * np.tanh(r / hist - 1)
    # ---- price flexibility: slope of log price on log production, kharif, 2013-22, shrunk to a prior of 0.7
    wk = pd.read_csv(weekly_csv, parse_dates=["week"])
    flex, diag = np.zeros(C), {}
    for j, c in enumerate(CROPS):
        ys = list(range(2013, 2023)); lp, lq = [], []
        for y in ys:
            pr = wk[(wk.crop == c) & (wk.week >= f"{y}-09-15") & (wk.week <= f"{y}-10-31")].price.mean()
            q = Q.loc[(y, "Kharif"), c] if (y, "Kharif") in Q.index else np.nan
            lp.append(np.log(pr)); lq.append(np.log(q))
        dp, dq = np.diff(lp), np.diff(lq); m = ~(np.isnan(dp) | np.isnan(dq))
        slope = -np.polyfit(dq[m], dp[m], 1)[0] if m.sum() >= 5 else np.nan
        flex[j] = 0.7   # calibration on 10 years is unreliable (wrong-signed for onion/potato): fixed prior, tested in sensitivity runs
        diag[c] = (round(slope, 2) if not np.isnan(slope) else None, round(flex[j], 2))
    if verbose:
        print("allowed crops  kharif:", [c for c, o in zip(CROPS, ok[0]) if o], "| rabi:", [c for c, o in zip(CROPS, ok[1]) if o])
        print("flex (raw slope, used):", diag)
        print("p_actual filled with forecast for", int(nan_act.sum()), "crop-seasons")
    return World(crops=CROPS, year0=YEAR0, p_low=arr["p_low"], p_med=arr["p_med"], p_high=arr["p_high"], spike=arr["spike"],
                 p_actual=arr["p_actual"], weather=wf, hist_share=hs, area_total=at, cost=cost, yield0=yield0,
                 season_ok=ok, site_suit=suit, site_feats=site_feats, flex=flex)


if __name__ == "__main__":
    w = build_real_world(); pickle.dump(w, open("real_world.pkl", "wb"))
    print("K", w.K, "area_total (acres, kharif/rabi 2022):", w.area_total[10:12].round(0))
    print("site suitability\n", np.round(w.site_suit, 2))
    print("econ margin at forecast median, kharif 2022 (Rs/acre):", np.round(w.yield0 * w.p_med[10] - w.cost))
