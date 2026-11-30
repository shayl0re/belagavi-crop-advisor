import pandas as pd, streamlit as st
from advisor import load, seasons, advise, SITES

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
