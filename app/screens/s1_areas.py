"""1. Areas of improvement: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Where the team is weakest, ranked by how much it matters."


def render(folder, about=None):
    st.title("1. Areas of improvement")
    needs = read_export(folder, "diagnosed_needs.csv")
    if needs is None:
        st.warning("diagnosed_needs.csv not found. Run offseason_report.py first.")
        st.stop()

    needs = needs.sort_values("Severity_Score", ascending=False)
    weak = needs[needs["Verdict"] == "WEAKNESS"]
    st.write(f"The diagnosis flags **{len(weak)}** weaknesses out of {len(needs)} measured areas. "
             "Severity combines how far the team is from league average with how much that area matters.")

    top = weak.head(3)
    cols = st.columns(max(len(top), 1))
    for col, (_, r) in zip(cols, top.iterrows()):
        col.metric(f"{r['Category']}: {r['Metric']}", f"{r['Team_Value']:g}",
                   f"{r['Gap']:+g} vs league {r['League_Avg']:g}", delta_color="off")
        col.caption(f"Severity {r['Severity_Score']:.2f}")

    st.caption("Severity = the gap to league average divided by a typical team-to-team spread for that stat. "
               "Around 1 means one typical spread from average; 2 or more is a clear outlier.")

    st.subheader("Severity by area")
    cats = sorted(needs["Category"].unique())
    pick = st.multiselect("Categories", cats, default=cats)
    view = needs[needs["Category"].isin(pick)]
    st.bar_chart(view.sort_values("Severity_Score", ascending=False).set_index("Metric")["Severity_Score"])
    with st.expander("Full table"):
        st.dataframe(view, width="stretch", hide_index=True)
        st.download_button("Download this table (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="mariners_diagnosed_needs.csv", mime="text/csv")
    pn = read_export(folder, "position_needs.csv")
    if pn is not None and not pn.empty:
        st.subheader("Where the wins are lost, by position")
        st.caption("Mariners WAR at each position compared with the league average at that position, using only "
                   "what players did while on the Mariners. Positive = wins below average. Run "
                   "position_needs.py (or offseason_report.py) to refresh.")
        import altair as alt
        chart_df = pn[["position", "wins_below_avg"]].copy()
        chart_df["side"] = np.where(chart_df["wins_below_avg"] > 0, "Below league average", "At or above average")
        chart = (alt.Chart(chart_df).mark_bar()
                 .encode(y=alt.Y("position:N", sort=alt.EncodingSortField("wins_below_avg", order="descending"), title=None),
                         x=alt.X("wins_below_avg:Q", title="Wins below league average at the position (negative = better than average)"),
                         color=alt.Color("side:N", legend=None,
                                         scale=alt.Scale(domain=["Below league average", "At or above average"],
                                                         range=["#c0392b", "#2e7d9a"])),
                         tooltip=["position", "wins_below_avg"])
                 .properties(height=300))
        st.altair_chart(chart, width="stretch")
        pcols = [c for c in ["position", "need", "sea_war", "league_avg_war", "sea_rank", "wins_below_avg",
                             "starter", "starter_pa_with_sea", "starter_ops_with_sea", "depth"] if c in pn.columns]
        st.dataframe(pn[pcols], width="stretch", hide_index=True,
                     column_config={"sea_war": st.column_config.NumberColumn("Mariners WAR", format="%.1f"),
                                    "league_avg_war": st.column_config.NumberColumn("League avg WAR", format="%.1f"),
                                    "sea_rank": st.column_config.NumberColumn("Rank of 30", format="%d"),
                                    "wins_below_avg": st.column_config.NumberColumn("Wins below avg", format="%.1f"),
                                    "starter_pa_with_sea": st.column_config.NumberColumn("Starter PA", format="%d"),
                                    "starter_ops_with_sea": st.column_config.NumberColumn("Starter OPS", format="%.3f")})
    st.info("Next: screen 2 shows who drove the change, screen 3 shows who could fix it.")
