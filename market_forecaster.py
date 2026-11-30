"""Historical seasonal price profiles from World.p_actual (2017-2023 replay).

This is a descriptive seasonal baseline, not a future price forecast.
"""
import numpy as np

def seasonal_price_profile(world, crop):
    crop_key = crop.lower().replace(" ", "_")
    if crop_key not in world.crops:
        raise ValueError(f"{crop} is not present in the project's price history.")
    j = world.crops.index(crop_key)
    result = {}
    for si, name in enumerate(("Kharif", "Rabi")):
        values = np.asarray(world.p_actual[si::2, j], dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if len(values) == 0:
            result[name] = {"median": None, "q25": None, "q75": None, "n": 0}
        else:
            result[name] = {
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
                "n": int(len(values)),
            }
    return result

def seasonal_price_table(world, crop):
    profile = seasonal_price_profile(world, crop)
    return [
        {"season": season, "historical_median_rs_per_quintal": p["median"],
         "historical_q25": p["q25"], "historical_q75": p["q75"],
         "observations": p["n"]}
        for season, p in profile.items()
    ]
