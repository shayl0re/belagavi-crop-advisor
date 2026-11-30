"""Crop maturity and harvest-window calculations."""

from datetime import timedelta
from pathlib import Path
import csv
import re


CONFIG_PATH = Path(__file__).with_name("crop_maturity_storage.csv")


def _key(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def load_crop_parameters(path=CONFIG_PATH):
    params = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            params[_key(row["crop"])] = {
                "crop": row["crop"],
                "maturity_min_days": int(row["maturity_min_days"]),
                "maturity_max_days": int(row["maturity_max_days"]),
                "max_storage_days": int(row["max_storage_days"]),
                "monthly_loss_rate": float(row["monthly_loss_rate"]),
                "maturity_source": row["maturity_source"],
                "storage_source": row["storage_source"],
            }
    return params


def crop_parameters(crop, path=CONFIG_PATH):
    params = load_crop_parameters()
    key = _key(crop)
    if key not in params:
        raise KeyError(
            f"No maturity/storage parameters for crop '{crop}'. "
            f"Add its row to {Path(path).name}."
        )
    return params[key]


def estimate_harvest(sowing_date, crop, path=CONFIG_PATH):
    """Return an estimated harvest window; duration is variety-dependent."""
    p = crop_parameters(crop, path)
    earliest = sowing_date + timedelta(days=p["maturity_min_days"])
    latest = sowing_date + timedelta(days=p["maturity_max_days"])
    midpoint = earliest + (latest - earliest) / 2
    return {
        **p,
        "sowing_date": sowing_date,
        "harvest_earliest": earliest,
        "harvest_latest": latest,
        "harvest_midpoint": midpoint,
    }
