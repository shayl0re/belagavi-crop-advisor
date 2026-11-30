import pandas as pd
import streamlit as st
from datetime import date

from advisor import load, advise, SITES
from harvest_advisor import estimate_harvest
from market_forecaster import (
    sowing_season_for_date,
    latest_reference_season_index,
)
from selling_optimizer import optimize_selling


st.set_page_config(page_title="Belagavi Crop Advisor", layout="wide")


@st.cache_resource
def get(checkpoint):
    return load("real_world.pkl", checkpoint)


st.title("Belagavi Crop Advisor")
st.caption(
    "A multi-agent crop recommender using Belagavi soil, crop economics, "
    "and historical seasonal market data. Multi-season models also track "
    "relative soil nitrogen and crop rotation."
)

with st.sidebar:
    st.header("Farm details")
    model_mode = st.radio(
        "Model type",
        ["Multi-season", "Single-season"],
        index=0,
    )

    if model_mode == "Single-season":
        checkpoint = st.selectbox(
            "Trained advisor",
            [
                "real_mappo_selfish.pt",
                "real_ippo_selfish.pt",
                "real_mappo_coop.pt",
                "real_mappo_mix.pt",
            ],
        )
    else:
        checkpoint = st.selectbox(
            "Trained multi-season advisor",
            [
                "real_mappo_selfish_multiseason.pt",
                "real_ippo_selfish_multiseason.pt",
                "real_mappo_coop_multiseason.pt",
                "real_mappo_mix_multiseason.pt",
            ],
        )

    try:
        world, agent = get(checkpoint)
    except FileNotFoundError:
        st.error(
            f"Could not find '{checkpoint}'. Put the checkpoint and "
            "real_world.pkl in the project folder."
        )
        st.stop()

    site_name = st.selectbox("Farm location", SITES)
    acres = st.number_input(
        "Farm size (acres)", min_value=0.1, max_value=500.0,
        value=4.0, step=0.5
    )
    sowing_date = st.date_input(
        "Planned sowing date",
        value=date.today(),
        help="Current model supports Kharif (June–September) and "
             "Rabi (October–January) sowing windows."
    )
    risk = st.slider("Risk aversion", 0.0, 1.0, 0.5, 0.05)
    adoption = st.slider(
        "Share of district farmers following the advisor",
        0, 100, 50, 10
    ) / 100.0

    previous_crop = None
    if model_mode == "Multi-season":
        previous_crop_name = st.selectbox(
            "Crop grown in the previous season",
            ["No previous crop / fallow"] + list(world.crops),
        )
        if previous_crop_name != "No previous crop / fallow":
            previous_crop = world.crops.index(previous_crop_name)

    storage_cost = st.number_input(
        "Storage cost (INR/quintal/month)",
        min_value=0.0,
        max_value=10000.0,
        value=0.0,
        step=10.0,
        help="Enter your local warehouse/storage quote. Zero means no "
             "additional storage charge has been supplied; it does not "
             "mean storage is actually free."
    )

try:
    sowing_season = sowing_season_for_date(sowing_date)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# Use the latest historical model row matching the intended sowing season.
season_index = latest_reference_season_index(world, sowing_season)
site_index = SITES.index(site_name)

table, output, best = advise(
    world,
    agent,
    season_index,
    site_index,
    float(acres),
    float(risk),
    float(adoption),
    previous_crop=previous_crop,
)

crop_names = list(world.crops) + ["fallow"]
best_crop = crop_names[best].replace("_", " ")

st.subheader(f"Crop recommendation for {site_name}")
st.caption(
    f"Sowing date: {sowing_date:%d %B %Y} · "
    f"Season: {sowing_season.title()} · "
    f"Historical model reference: {world.year0 + season_index // 2} "
    f"{'Kharif' if season_index % 2 == 0 else 'Rabi'}"
)
st.markdown(f"## Recommended crop: **{best_crop}**")

df = pd.DataFrame(table).set_index("crop")
st.dataframe(
    df.rename(columns={
        "advisor_prob": "Advisor probability",
        "profit_med": "Profit at median price (INR/acre)",
        "profit_low": "Profit at low price (INR/acre)",
        "profit_high": "Profit at high price (INR/acre)",
        "price_low": "Low market price (INR/quintal)",
        "price_med": "Median market price (INR/quintal)",
        "price_high": "High market price (INR/quintal)",
    }),
    use_container_width=True,
)

st.caption(
    "Crop profit figures are model estimates based on the selected "
    "historical reference season. They are not guaranteed returns."
)

st.subheader("District-level simulation")
share = pd.DataFrame(
    {scenario: values["share"] for scenario, values in output.items()},
    index=crop_names,
)

left, right = st.columns(2)
with left:
    st.markdown("**District area share by crop**")
    st.bar_chart(share)
with right:
    summary = pd.DataFrame({
        scenario: {
            "Average profit (INR/farmer)": round(values["avg_profit"]),
            "Your profit (INR)": round(values["user_profit"]),
            "Your selected crop": crop_names[values["user_choice"]],
            "Oversupplied crops": ", ".join(values["oversupplied"]) or "None",
        }
        for scenario, values in output.items()
    }).T
    st.markdown("**Scenario comparison**")
    st.dataframe(summary, use_container_width=True)

if model_mode == "Multi-season":
    st.divider()
    st.subheader("Soil nitrogen and crop rotation")
    advisor_result = output["advisor"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Relative soil N before", f"{advisor_result['soil_n_before']:.3f}")
    m2.metric(
        "Relative soil N after",
        f"{advisor_result['soil_n_after']:.3f}",
        delta=f"{advisor_result['soil_n_change']:+.3f}",
    )
    m3.metric("Rotation penalty", f"{advisor_result['rotation_penalty']:.2f}")

    if advisor_result["legume"]:
        st.success(
            "The recommended crop is a legume. The simulation increases "
            "the relative soil nitrogen index."
        )
    elif advisor_result["repeated_crop"]:
        st.warning(
            "The recommended crop repeats the previous season's crop. "
            "The simulation applies an additional rotation penalty."
        )
    else:
        st.info("The recommended crop does not repeat the previous season's crop.")

    st.caption(
        "Soil N is a normalized simulation index, not a laboratory "
        "measurement or a direct fertilizer prescription."
    )

st.divider()
st.header("Harvest and selling-time recommendation")

if best == world.C:
    st.warning(
        "The trained advisor selected fallow for this input. There is no "
        "crop harvest or selling-time estimate for a fallow recommendation."
    )
else:
    selected_crop = world.crops[best]
    try:
        harvest = estimate_harvest(sowing_date, selected_crop)
        expected_yield_per_acre = (
            float(world.yield0[best])
            * (0.6 + 0.4 * float(world.site_suit[site_index, best]))
        )
        selling = optimize_selling(
            world=world,
            crop_index=best,
            harvest=harvest,
            acres=float(acres),
            expected_yield_quintals_per_acre=expected_yield_per_acre,
            storage_cost_inr_per_quintal_month=float(storage_cost),
        )

        h1, h2, h3 = st.columns(3)
        h1.metric(
            "Estimated earliest harvest",
            harvest["harvest_earliest"].strftime("%d %b %Y"),
        )
        h2.metric(
            "Estimated latest harvest",
            harvest["harvest_latest"].strftime("%d %b %Y"),
        )
        h3.metric(
            "Modelled storage limit",
            f"{harvest['max_storage_days']} days",
        )

        st.caption(
            f"Maturity range: {harvest['maturity_min_days']}–"
            f"{harvest['maturity_max_days']} days after sowing. "
            f"Harvest midpoint used for selling comparison: "
            f"{harvest['harvest_midpoint']:%d %b %Y}."
        )

        best_sale = selling["best_option"]
        immediate = selling["immediate_option"]

        st.subheader("Recommended selling time")
        if best_sale["days_stored"] == 0:
            st.success(
                f"Sell around harvest: {best_sale['sale_date']:%d %b %Y} "
                f"({best_sale['season'].title()} market season)."
            )
        else:
            st.success(
                f"Store and sell from {best_sale['sale_date']:%d %b %Y} "
                f"({best_sale['season'].title()} market season), "
                f"approximately {best_sale['days_stored']} days after harvest."
            )

        a, b, c = st.columns(3)
        a.metric(
            "Historical median price",
            f"₹{best_sale['price_median']:,.0f}/quintal",
        )
        b.metric(
            "Estimated quantity at sale",
            f"{best_sale['estimated_quantity_at_sale_quintals']:,.1f} q",
        )
        c.metric(
            "Estimated net sale value",
            f"₹{best_sale['estimated_net_sale_value_inr']:,.0f}",
        )

        st.write(selling["recommendation_reason"])
        st.caption(
            f"Immediate-sale comparison: ₹{immediate['estimated_net_sale_value_inr']:,.0f}. "
            f"Selected option uses {best_sale['years_observed']} historical "
            f"{best_sale['season']} price observations "
            f"({best_sale['history_start_year']}–{best_sale['history_end_year']})."
        )

        options_df = pd.DataFrame([
            {
                "Selling date": x["sale_date"].strftime("%d %b %Y"),
                "Market season": x["season"].title(),
                "Days stored": x["days_stored"],
                "Historical median price (₹/q)": round(x["price_median"], 2),
                "Estimated quantity loss (%)": round(x["estimated_quantity_loss_pct"], 2),
                "Storage cost (₹)": round(x["storage_cost_inr"], 2),
                "Estimated net sale value (₹)": round(x["estimated_net_sale_value_inr"], 2),
            }
            for x in selling["all_options"]
        ])
        st.markdown("**Feasible selling alternatives**")
        st.dataframe(options_df, use_container_width=True)

        st.caption(
            "Prices are historical seasonal medians from the project's "
            "2017–2023 p_actual series, not a forecast of 2027 prices. "
            "The storage duration and monthly loss rate are configurable "
            "planning assumptions. Enter a realistic local storage charge "
            "above; the default is zero only when no quote is available."
        )
        with st.expander("Maturity and storage assumptions used"):
            st.write("**Maturity source:** " + harvest["maturity_source"])
            st.write("**Storage source/assumption:** " + harvest["storage_source"])
            st.write(
                f"Modelled monthly quantity-loss rate: "
                f"{harvest['monthly_loss_rate'] * 100:.1f}%."
            )
    except (KeyError, ValueError) as exc:
        st.error(f"Could not calculate harvest/selling advice: {exc}")

st.caption(
    "Oversupply is flagged when simulated district supply exceeds the "
    "reference supply by more than 20%. The district simulation uses "
    "200 simulated farmers, including your farm."
)
