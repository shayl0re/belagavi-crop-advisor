import pandas as pd, streamlit as st
from datetime import date
from advisor import load, seasons, advise, SITES
from harvest_advisor import estimate_harvest
from storage_model import FACILITY_LABELS, storage_capacity_days
from market_forecaster import seasonal_price_table
from selling_optimizer import recommend_selling

st.set_page_config(page_title="Belagavi Crop Advisor", layout="wide")


@st.cache_resource
def get(ckpt):
    return load("real_world.pkl", ckpt)


st.title("Belagavi Crop Advisor")
st.caption("Multi-agent RL advisor that accounts for what other farmers will sow. Replays real 2017-2023 Belagavi seasons; held-out 2022-2023 are the honest ones.")

with st.sidebar:
    ckpt = st.selectbox("Trained advisor", ["real_mappo_selfish.pt", "real_ippo_selfish.pt", "real_mappo_coop.pt", "real_mappo_mix.pt"])
    w, agent = get(ckpt)
    S = seasons(w)
    season = st.selectbox("Season", list(S), index=list(S).index("2022 kharif"))
    site = st.selectbox("Your farm location", SITES)
    acres = st.slider("Acres", 0.5, 20.0, 4.0, 0.5)
    risk = st.slider("Risk aversion", 0.0, 1.0, 0.5, 0.05)
    adoption = st.slider("Share of district farmers following the advisor", 0, 100, 50, 10) / 100

tbl, out, best = advise(w, agent, S[season], SITES.index(site), acres, risk, adoption)
names = w.crops + ["fallow"]
st.subheader(f"Advice for {site}, {season}: **{names[best].replace('_', ' ')}**")
df = pd.DataFrame(tbl).set_index("crop")
st.dataframe(df.rename(columns={"advisor_prob": "advisor probability", "profit_med": "profit at median price (Rs/acre)"}), width="stretch")
st.caption("Profits are before any crowding effect. Probabilities are the advisor's mixed strategy: it deliberately spreads farmers across crops.")

st.subheader("What happens to the district")
share = pd.DataFrame({k: v["share"] for k, v in out.items()}, index=names)
c1, c2 = st.columns(2)
c1.bar_chart(share)
summary = pd.DataFrame({k: {"avg profit (Rs/acre)": round(v["avg_profit"]), "your profit (Rs/acre)": round(v["user_profit"]),
                            "oversupplied crops": ", ".join(v["oversupplied"]) or "none"} for k, v in out.items()}).T
c2.dataframe(summary, width="stretch")
st.caption("Bars: share of district area per crop. A crop is oversupplied when district supply is more than 20% above its historical level. 200 simulated farmers; your farm is one of them.")

st.divider()
st.header("Harvest and selling-time advisor")
st.caption("Harvest dates use crop maturity ranges. Selling recommendations compare historical Kharif/Rabi prices from the project's 2017-2023 price replay and modelled storage costs/losses. They are not live prices or exact-day forecasts.")

recommended_crop = names[best]
crop_options = [c for c in w.crops if c in ("groundnut", "maize", "onion", "potato", "soybean")]
default_crop = recommended_crop if recommended_crop in crop_options else crop_options[0]
crop = st.selectbox("Crop to analyse", crop_options, index=crop_options.index(default_crop))
sowing_date = st.date_input("Sowing date", value=date.today())
facility_options = {
    "No storage (sell at harvest)": "none",
    "Dry, ventilated grain/oilseed storage": "dry_ventilated",
    "Ventilated onion storage": "ventilated_onion",
    "Potato cold storage": "potato_cold_store",
}
facility_label = st.selectbox("Available storage facility", [FACILITY_LABELS[k] for k in facility_options.values()])
facility = next(k for k, v in facility_options.items() if v == facility_label)
quantity_per_acre = float(w.yield0[w.crops.index(crop)] * (0.6 + 0.4 * w.site_suit[SITES.index(site), w.crops.index(crop)]))
quantity = st.number_input("Expected harvest quantity (quintals)", min_value=0.1, value=float(max(0.1, quantity_per_acre * acres)), step=0.5)
storage_cost = st.number_input("Storage cost (Rs/quintal/month)", min_value=0.0, value=0.0, step=5.0)
capacity = storage_capacity_days(crop, facility)

try:
    harvest = estimate_harvest(crop, sowing_date)
    h1, h2 = st.columns(2)
    h1.metric("Estimated earliest harvest", harvest["harvest_earliest"].strftime("%d %b %Y"))
    h2.metric("Estimated latest harvest", harvest["harvest_latest"].strftime("%d %b %Y"))
    st.caption(f"Maturity range: {harvest['maturity_min_days']}-{harvest['maturity_max_days']} days after sowing. Basis: {harvest['source']}. Confirm the variety-specific duration locally.")
    st.caption(f"Modelled storage capacity for this crop/facility: {capacity} days. Storage-loss percentages and capacity are planning assumptions in storage_model.py, not measured warehouse data.")

    harvest_mid = harvest["harvest_earliest"] + (harvest["harvest_latest"] - harvest["harvest_earliest"]) / 2
    result = recommend_selling(
        w, crop, harvest_mid, quantity, facility,
        storage_cost_rs_per_quintal_month=storage_cost,
    )
    st.subheader("Historical seasonal price profile")
    price_df = pd.DataFrame(seasonal_price_table(w, crop)).set_index("season")
    st.dataframe(price_df.rename(columns={
        "historical_median_rs_per_quintal": "median price (Rs/quintal)",
        "historical_q25": "25th percentile",
        "historical_q75": "75th percentile",
        "observations": "years observed",
    }), width="stretch")

    if result["recommendation"] is not None:
        rec = result["recommendation"]
        st.subheader("Recommended selling window")
        st.success(f"Best modelled option: {rec['season']} — {rec['sale_date'].strftime('%d %b %Y')}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Historical price used", f"₹{rec['historical_price_rs_per_quintal']:,.0f}/quintal")
        m2.metric("Estimated net sale value", f"₹{rec['estimated_net_sale_value_rs']:,.0f}")
        m3.metric("Storage holding", f"{rec['holding_days']} days")
        st.dataframe(pd.DataFrame(result["candidates"]), width="stretch")
    else:
        st.warning(result["message"])
    st.info(result["message"])
except ValueError as exc:
    st.error(str(exc))
