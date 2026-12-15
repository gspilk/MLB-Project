"""3. Free agency: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Free agents ranked for fit, with filters and cost against score."


def render(folder, about=None):
    st.title("3. Free agency")
    fa = load_scored(folder)
    if fa is None:
        st.warning("free_agent_scored.csv not found. Run offseason_report.py first.")
        st.stop()

    st.write("Free agents ranked by how well they fit the diagnosed needs. Cost comes from the prices in free_agent_market.csv, which you enter yourself.")

    c1, c2, c3, c4 = st.columns(4)
    groups = sorted(fa["position_group"].dropna().unique()) if "position_group" in fa.columns else []
    pos = c1.multiselect("Position", groups, default=groups)
    only_priced = c2.toggle("Priced only", value=False)
    max_cost = None
    if "Est_Cost_M" in fa.columns and fa["Est_Cost_M"].notna().any():
        hi = float(np.ceil(fa["Est_Cost_M"].max()))
        if hi > 0:
            max_cost = c3.slider("Max cost ($M)", 0.0, hi, hi)
    bats = None
    if "bats" in fa.columns:
        bats = c4.multiselect("Bats", ["L", "R", "S"], default=["L", "R", "S"])

    show_internal = st.toggle("Also show current Mariners (internal options)", value=False,
                              help="Bench and depth players already on the roster, scored the same way, "
                                   "for the 'sign someone or play the guy we have' question.")
    v = fa.copy() if show_internal else external_only(fa)
    if not show_internal and len(v) < len(fa):
        st.caption(f"Hiding {len(fa) - len(v)} current Mariners. Showing outside free agents only.")
    if v.empty:
        st.info("No outside free agents in the scored file yet. Free agency opens after the World Series: "
                "then run python mlb_free_agents.py and rerun the report.")
    elif not show_internal and len(v) < 25:
        st.info(f"Only {len(v)} outside free agents are listed so far, so this is a short list, not the market. "
                "Screen 5 ranks any MLB player on the Mariners' weak stats and works now.")
    if pos:
        v = v[v["position_group"].isin(pos)]
    p = priced(v)
    if only_priced:
        v = v[p]
    if max_cost is not None:
        v = v[(v["Est_Cost_M"].isna()) | (v["Est_Cost_M"] <= max_cost)] if not only_priced else v[v["Est_Cost_M"] <= max_cost]
    if bats is not None and len(bats) < 3:
        v = v[v["bats"].isin(bats)]

    v = v.sort_values("recommendation_score", ascending=False)
    st.caption(f"{len(v)} players match.")

    show = [c for c in ["name", "position_group", "age_2027", "age_risk", "age_war600_per_yr", "Team", "bats",
                        "recommendation_score",
                        "Est_Cost_M", "OPS", "proj_OPS_2027", "Rtot", "option_detail"] if c in v.columns]
    st.dataframe(v[show].head(50), width="stretch", hide_index=True,
                 column_config={"recommendation_score": st.column_config.NumberColumn("Fit score", format="%.2f"),
                                "Est_Cost_M": st.column_config.NumberColumn("Est. cost ($M)", format="%.1f"),
                                "age_war600_per_yr": st.column_config.NumberColumn("WAR/600 per yr", format="%.2f")})
    if not v.empty:
        st.download_button("Download this list (CSV)", v[show].to_csv(index=False).encode("utf-8"),
                           file_name="free_agent_shortlist.csv", mime="text/csv")
    if "age_risk" in v.columns:
        st.caption("Age risk = how much hitters of that age and position group usually decline in a season "
                   "(WAR per 600 PA, from the R aging curves). It is an average, not a forecast for one player; "
                   "'Too few to say' means not enough players at that age. Hitters only.")

    pv = v[priced(v)]
    if not pv.empty:
        st.subheader("Cost vs. fit (priced players)")
        st.caption("Upper left = high fit, low cost.")
        st.scatter_chart(pv, x="Est_Cost_M", y="recommendation_score", color="position_group"
                         if "position_group" in pv.columns else None)

    ft = read_export(folder, "fielding_targets.csv")
    if ft is not None and not ft.empty:
        st.subheader("Fielding-first targets")
        st.caption("Matched fielding runs (Rtot) for the positions where the team is weakest.")
        fcols = [c for c in ["position_group", "name", "Team", "Rtot", "Est_Cost_M"] if c in ft.columns]
        st.dataframe(ft[fcols], width="stretch", hide_index=True)
