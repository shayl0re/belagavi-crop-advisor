"""Transparent post-harvest storage cost/loss model.

Storage capacities and loss rates are planning assumptions. They must be replaced
with local warehouse/commodity measurements before treating the output as a quote.
"""
import math

# Conservative planning limits, in days. None means no storage facility.
CAPACITY_DAYS = {
    "groundnut": {"none": 0, "dry_ventilated": 90},
    "maize": {"none": 0, "dry_ventilated": 120},
    "soybean": {"none": 0, "dry_ventilated": 90},
    "onion": {"none": 0, "ventilated_onion": 60},
    "potato": {"none": 0, "potato_cold_store": 150},
}
# Provisional percentage loss per 30 days. Not measured project data.
MONTHLY_LOSS_PCT = {
    "groundnut": 0.8, "maize": 0.5, "soybean": 0.8,
    "onion": 3.0, "potato": 1.0,
}
FACILITY_LABELS = {
    "none": "No storage (sell at harvest)",
    "dry_ventilated": "Dry, ventilated grain/oilseed storage",
    "ventilated_onion": "Ventilated onion storage",
    "potato_cold_store": "Potato cold storage",
}

def storage_capacity_days(crop, facility):
    crop = crop.lower().replace(" ", "_")
    if facility == "none":
        return 0
    return CAPACITY_DAYS.get(crop, {}).get(facility, 0)

def storage_outcome(crop, quantity_quintals, holding_days, facility,
                    cost_rs_per_quintal_month=0.0, monthly_loss_pct=None):
    """Compound monthly quantity loss and calculate storage charges."""
    cap = storage_capacity_days(crop, facility)
    days = max(0, int(holding_days))
    if days > cap:
        return {"feasible": False, "reason": f"{facility} supports at most {cap} modelled days for {crop}."}
    rate = MONTHLY_LOSS_PCT.get(crop.lower().replace(" ", "_"), 1.0) if monthly_loss_pct is None else float(monthly_loss_pct)
    if rate < 0 or cost_rs_per_quintal_month < 0:
        raise ValueError("Storage loss and cost cannot be negative.")
    months = days / 30.0
    remaining = float(quantity_quintals) * (1.0 - rate / 100.0) ** months
    lost = max(0.0, float(quantity_quintals) - remaining)
    cost = float(quantity_quintals) * float(cost_rs_per_quintal_month) * months
    return {
        "feasible": True, "holding_days": days, "months": months,
        "quantity_before_quintals": float(quantity_quintals),
        "quantity_after_quintals": remaining, "quantity_lost_quintals": lost,
        "loss_pct": 100.0 * lost / quantity_quintals if quantity_quintals else 0.0,
        "storage_cost_rs": cost, "capacity_days": cap,
        "monthly_loss_pct_assumption": rate,
    }
