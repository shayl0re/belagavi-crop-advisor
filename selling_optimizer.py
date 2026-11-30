"""Storage-aware comparison of immediate sale vs later seasonal sale."""

from datetime import timedelta
from market_forecaster import (
    historical_price_summary,
    market_season_for_date,
    next_market_season_start,
)


def _months_held(days):
    return days / 30.4375


def optimize_selling(
    world,
    crop_index,
    harvest,
    acres,
    expected_yield_quintals_per_acre,
    storage_cost_inr_per_quintal_month=0.0,
):
    """Choose the highest estimated net sale value among feasible seasons.

    Storage loss is represented by a configurable monthly proportional loss
    rate from crop_maturity_storage.csv. Storage cost is supplied by the user.
    These are planning assumptions, not measured farm-specific losses.
    """
    crop = world.crops[crop_index]
    qty_at_harvest = max(
        0.0, float(acres) * float(expected_yield_quintals_per_acre)
    )
    max_days = int(harvest["max_storage_days"])
    monthly_loss = float(harvest["monthly_loss_rate"])

    harvest_date = harvest["harvest_midpoint"]
    options = [{
        "sale_date": harvest_date,
        "season": market_season_for_date(harvest_date),
        "days_stored": 0,
    }]

    boundary, next_season = next_market_season_start(harvest_date)
    while (boundary - harvest_date).days <= max_days:
        options.append({
            "sale_date": boundary,
            "season": next_season,
            "days_stored": (boundary - harvest_date).days,
        })
        boundary, next_season = next_market_season_start(boundary)

    evaluated = []
    for option in options:
        price = historical_price_summary(
            world, crop_index, option["season"]
        )
        months = _months_held(option["days_stored"])
        remaining_fraction = (1.0 - monthly_loss) ** months
        remaining_qty = qty_at_harvest * remaining_fraction
        storage_cost = (
            qty_at_harvest
            * float(storage_cost_inr_per_quintal_month)
            * months
        )
        gross_revenue = remaining_qty * price["price_median"]
        net_sale_value = gross_revenue - storage_cost

        evaluated.append({
            **option,
            **price,
            "quantity_at_harvest_quintals": qty_at_harvest,
            "estimated_quantity_at_sale_quintals": remaining_qty,
            "estimated_quantity_loss_pct": (1 - remaining_fraction) * 100,
            "storage_cost_inr": storage_cost,
            "estimated_gross_revenue_inr": gross_revenue,
            "estimated_net_sale_value_inr": net_sale_value,
        })

    best = max(evaluated, key=lambda x: x["estimated_net_sale_value_inr"])
    immediate = next(x for x in evaluated if x["days_stored"] == 0)

    return {
        "crop": crop,
        "best_option": best,
        "immediate_option": immediate,
        "all_options": evaluated,
        "storage_limit_days": max_days,
        "monthly_loss_rate": monthly_loss,
        "storage_cost_inr_per_quintal_month": float(
            storage_cost_inr_per_quintal_month
        ),
        "recommendation_reason": (
            "A later seasonal sale has a higher estimated net value after "
            "modelled storage loss and storage cost."
            if best["days_stored"] > 0
            else "Selling at the estimated harvest time has the highest "
                 "estimated net value among the feasible seasonal options."
        ),
    }
