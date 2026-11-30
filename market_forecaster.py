"""Historical Kharif/Rabi price summaries from real_world.pkl.

World.p_actual is documented in world.py as replayed harvest price in
INR/quintal. Values are historical observations (some missing values were
filled with p_med during world construction), not a future price forecast.
"""

import numpy as np


def sowing_season_for_date(date):
    """Map supported sowing windows to the two seasons represented in World."""
    month = date.month
    if 6 <= month <= 9:
        return "kharif"
    if month in (10, 11, 12, 1):
        return "rabi"
    raise ValueError(
        "This project currently models Kharif (June–September) and "
        "Rabi (October–January) sowing windows. Choose a sowing date in "
        "one of these windows."
    )


def market_season_for_date(date):
    """Map a sale date to the historical market-season bucket."""
    return "kharif" if 6 <= date.month <= 9 else "rabi"


def latest_reference_season_index(world, season):
    """Use the latest available historical row with matching season parity."""
    parity = 0 if season.lower() == "kharif" else 1
    candidates = list(range(parity, world.K, 2))
    if not candidates:
        raise ValueError(f"No historical {season} data is available.")
    return candidates[-1]


def historical_price_summary(world, crop_index, season):
    """Median and interquartile range across historical years of one season."""
    parity = 0 if season.lower() == "kharif" else 1
    values = np.asarray(world.p_actual[parity::2, crop_index], dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError(
            f"No usable historical {season} prices for {world.crops[crop_index]}."
        )
    return {
        "season": season.lower(),
        "price_median": float(np.median(values)),
        "price_mean": float(np.mean(values)),
        "price_q25": float(np.percentile(values, 25)),
        "price_q75": float(np.percentile(values, 75)),
        "years_observed": int(values.size),
        "history_start_year": int(world.year0),
        "history_end_year": int(world.year0 + world.K // 2 - 1),
        "unit": "INR/quintal",
    }


def next_market_season_start(date):
    """Return the next seasonal market boundary after date."""
    from datetime import date as date_type

    current_season = market_season_for_date(date)

    if current_season == "kharif":
        # Kharif (June–September) -> Rabi begins on October 1.
        return date_type(date.year, 10, 1), "rabi"

    # Rabi harvest from January–May -> Kharif begins in June
    # of the same year.
    if date.month <= 5:
        return date_type(date.year, 6, 1), "kharif"

    # Rabi harvest from October–December -> next Kharif is
    # in June of the following year.
    return date_type(date.year + 1, 6, 1), "kharif"
