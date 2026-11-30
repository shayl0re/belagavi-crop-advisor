"""Variety-aware harvest date estimates for the Belagavi crop advisor.

Defaults are researched crop maturity ranges, not guarantees. Maturity is counted
from sowing; actual harvest depends on variety, weather and field conditions.
"""
from datetime import timedelta

MATURITY_DAYS = {
    "groundnut": {"min": 95, "max": 120, "source": "ICAR-CCARI groundnut varieties; Karnataka-relevant early varieties can be 95-105 days"},
    "maize": {"min": 83, "max": 110, "source": "ICAR maize variety information and Agmarknet/Directorate of Maize Research harvest profile"},
    "onion": {"min": 100, "max": 120, "source": "ICAR-DOGR Bhima varieties recommended for Karnataka"},
    "potato": {"min": 90, "max": 125, "source": "Karnataka potato cultivation technical manual; ICAR variety guidance"},
    "soybean": {"min": 90, "max": 121, "source": "ICAR-National Soybean Research Institute variety maturity catalogue"},
}

def estimate_harvest(crop, sowing_date, maturity_override=None):
    """Return maturity range and calendar harvest window."""
    key = crop.lower().replace(" ", "_")
    if maturity_override is not None:
        lo, hi = maturity_override
        source = "Farmer-provided variety-specific maturity override"
    elif key in MATURITY_DAYS:
        item = MATURITY_DAYS[key]
        lo, hi, source = item["min"], item["max"], item["source"]
    else:
        raise ValueError(f"No researched maturity range configured for {crop!r}.")
    if int(lo) <= 0 or int(hi) < int(lo):
        raise ValueError("Maturity days must satisfy 0 < minimum <= maximum.")
    return {
        "crop": crop,
        "maturity_min_days": int(lo),
        "maturity_max_days": int(hi),
        "harvest_earliest": sowing_date + timedelta(days=int(lo)),
        "harvest_latest": sowing_date + timedelta(days=int(hi)),
        "source": source,
    }
