"""2. What Changed: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Which players' year-over-year changes explain the weaknesses."


def render(folder, about=None):
    st.title("2. What Changed")
    files = sorted(glob.glob(os.path.join(folder, "year_over_year_*.csv")))
    if not files:
        st.warning("No year_over_year_*.csv files found. Run offseason_report.py first.")
        st.stop()
    labels = {os.path.basename(f)[len("year_over_year_"):-4].replace("_", " "): f for f in files}
    choice = st.selectbox("Stat", list(labels))
    df = load_csv(labels[choice], os.path.getmtime(labels[choice]))
    st.caption("How each player's change moved the team number from last season to this one.")

    name_col = next((c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])), None)
    if "Contribution" in df.columns and name_col:
        d = df.dropna(subset=["Contribution"]).sort_values("Contribution")
        n = st.slider("Players to show on each side", 3, 15, 8)
        extremes = pd.concat([d.head(n), d.tail(n)]).drop_duplicates()
        st.bar_chart(extremes.set_index(name_col)["Contribution"])
        st.write("Left of zero hurt the team number; right of zero helped (for rate stats like ERA, "
                 "check the direction in the table: lower can be better).")
    with st.expander("Full table", expanded="Contribution" not in df.columns):
        st.dataframe(df, width="stretch", hide_index=True)
