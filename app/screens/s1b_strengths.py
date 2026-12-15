"""1b. Strengths: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Where the team is already better than average, so the plan does not give it up."


def render(folder, about=None):
    st.title("1b. Strengths")
    needs = read_export(folder, "diagnosed_needs.csv")
    if needs is None:
        st.warning("diagnosed_needs.csv not found. Run offseason_report.py first.")
        st.stop()

    strong = needs[needs["Verdict"] == "STRENGTH"].sort_values("Severity_Score")
    st.write(f"The diagnosis flags **{len(strong)}** strengths out of {len(needs)} measured areas. "
             "These are the places where the team is clearly better than the league average, so the plan "
             "should avoid giving them up while it fixes the weaknesses.")
    if strong.empty:
        st.info("No area is far enough above league average to count as a strength right now.")
    else:
        cols = st.columns(max(min(len(strong), 3), 1))
        for col, (_, r) in zip(cols, strong.head(3).iterrows()):
            col.metric(f"{r['Category']}: {r['Metric']}", f"{r['Team_Value']:g}",
                       f"{r['Gap']:+g} vs league {r['League_Avg']:g}", delta_color="off")
            col.caption(f"{abs(r['Severity_Score']):.2f} typical spreads better than average")

    st.caption("Same scale as screen 1 with the sign flipped: the further a bar goes, the further the team "
               "is better than average. For stats where lower is better (walks, WHIP, ERA), a lower team "
               "number is the strong side.")
    better = needs[needs["Severity_Score"] < 0].copy()
    if not better.empty:
        st.subheader("Everything above league average")
        better["Better than average"] = -better["Severity_Score"]
        st.bar_chart(better.sort_values("Better than average", ascending=False)
                     .set_index("Metric")["Better than average"])
        with st.expander("Full table"):
            st.dataframe(better.drop(columns=["Better than average"]), width="stretch", hide_index=True)

    pn = read_export(folder, "position_needs.csv")
    if pn is not None and not pn.empty and "wins_below_avg" in pn.columns:
        good = pn[pn["wins_below_avg"] < 0].sort_values("wins_below_avg")
        if not good.empty:
            st.subheader("Positions already above average")
            st.caption("Mariners WAR at the position compared with the league average at that position. "
                       "A negative number means the position is better than average.")
            cols_ = [c for c in ["position", "sea_war", "league_avg_war", "sea_rank", "wins_below_avg", "starter"]
                     if c in good.columns]
            st.dataframe(good[cols_], width="stretch", hide_index=True,
                         column_config={"sea_war": st.column_config.NumberColumn("Mariners WAR", format="%.1f"),
                                        "league_avg_war": st.column_config.NumberColumn("League avg WAR", format="%.1f"),
                                        "sea_rank": st.column_config.NumberColumn("Rank of 30", format="%d"),
                                        "wins_below_avg": st.column_config.NumberColumn("Wins below avg", format="%.1f")})
    st.info("Next: screen 2 shows why the weaknesses happened.")
