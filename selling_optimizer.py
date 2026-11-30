"""Compare feasible sale windows using historical seasonal prices and storage costs."""
from datetime import date
from market_forecaster import seasonal_price_profile
from storage_model import storage_outcome

# Approximate market-season windows used only to place candidate sale dates.
# The historical prices themselves are labelled Kharif/Rabi in the project's data.
SALE_WINDOWS = {"Kharif": (10, 15), "Rabi": (4, 15)}

def _next_window(season, after_date):
    month, day = SALE_WINDOWS[season]
    year = after_date.year
    candidate = date(year, month, day)
    if candidate < after_date:
        candidate = date(year + 1, month, day)
    return candidate

def recommend_selling(world, crop, harvest_date, quantity_quintals, facility,
                      storage_cost_rs_per_quintal_month=0.0, monthly_loss_pct=None):
    """Return the best feasible candidate (including sale at harvest)."""
    profile = seasonal_price_profile(world, crop)
    candidates = [{"season": "At harvest", "sale_date": harvest_date, "price": None}]
    for season in ("Kharif", "Rabi"):
        p = profile[season]["median"]
        if p is not None:
            candidates.append({"season": season, "sale_date": _next_window(season, harvest_date), "price": p})

    evaluated = []
    for item in candidates:
        days = (item["sale_date"] - harvest_date).days
        # At-harvest value is priced using the historical median for the harvest's
        # nearest labelled season; it is a baseline, not a spot-market quote.
        season_for_price = item["season"]
        if season_for_price == "At harvest":
            season_for_price = "Kharif" if harvest_date.month in (9, 10, 11, 12, 1) else "Rabi"
        price = profile[season_for_price]["median"]
        if price is None:
            continue
        storage = storage_outcome(crop, quantity_quintals, days, facility,
                                  storage_cost_rs_per_quintal_month, monthly_loss_pct)
        if not storage["feasible"]:
            continue
        gross = storage["quantity_after_quintals"] * price
        net = gross - storage["storage_cost_rs"]
        evaluated.append({
            "season": item["season"], "sale_date": item["sale_date"],
            "holding_days": days, "historical_price_rs_per_quintal": price,
            "quantity_after_storage_quintals": storage["quantity_after_quintals"],
            "estimated_storage_loss_pct": storage["loss_pct"],
            "storage_cost_rs": storage["storage_cost_rs"],
            "estimated_net_sale_value_rs": net,
        })
    if not evaluated:
        return {"recommendation": None, "candidates": [], "message": "No feasible selling window. Sell at harvest or choose a suitable storage facility."}
    evaluated.sort(key=lambda x: x["estimated_net_sale_value_rs"], reverse=True)
    return {"recommendation": evaluated[0], "candidates": evaluated,
            "message": "Ranks historical seasonal price scenarios after modelled storage loss and cost; not a live price prediction."}
