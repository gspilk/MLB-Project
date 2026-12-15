"""
story_app.py
An interactive "here's the problem -> here's what to do" walkthrough of the
Mariners offseason analysis. It runs NO analysis itself: it only reads the CSVs
that offseason_report.py already wrote to data/exports/, so after you rerun the
report, refresh the page and the story updates.

Run (from the project folder):
    pip install streamlit
    python -m streamlit run app/story_app.py

Screens (sidebar):
  0. Introduction           -- how to use the app, plus a search box of baseball terms
  1. Areas of improvement   -- team grade and weaknesses ranked by severity
  1b. Strengths             -- where the team is already better than average
  2. What Changed           -- per-player year-over-year changes
  3. Free agency            -- ranked free agents with filters + cost vs score
  4. Offseason plan         -- pick a signing slate, see total cost and conflicts, test it in the 2027 model
  5. Player targets         -- for each weak stat, the players strong at it (from
                               weakness_targets.py; any MLB player, not just free agents)
  6. 2027 outlook           -- projected wins under three scenarios
  7. Free agency update     -- real signings so far against the model's price (kept local)

Optional extras, used automatically when the files exist:
  free_agent_handedness.csv      (from mlb_statsapi.py)  -> bats filter
  free_agent_projection_2027.csv (from projection_2027.py) -> projected OPS
"""
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mariners Offseason: Problem to Plan", layout="wide")

from common import DEFAULT_DIR, external_only, load_csv  # noqa: E402

# (sidebar label, file in app/screens/). A screen whose file is missing is left out of the sidebar.
SCREENS = [
    ("0. Introduction", "s0_intro"),
    ("1. Areas of improvement", "s1_areas"),
    ("1b. Strengths", "s1b_strengths"),
    ("2. What Changed", "s2_what_changed"),
    ("3. Free agency", "s3_free_agency"),
    ("4. Offseason plan", "s4_offseason_plan"),
    ("5. Player targets", "s5_player_targets"),
    ("6. 2027 outlook", "s6_outlook"),
    ("7. Free agency update", "s7_free_agency_update"),
]
_screens_dir = os.path.join(HERE, "screens")
_modules = {label: importlib.import_module("screens." + mod) for label, mod in SCREENS
            if os.path.exists(os.path.join(_screens_dir, mod + ".py"))}
_about = {label: getattr(m, "ABOUT", "") for label, m in _modules.items()}

st.sidebar.title("Mariners offseason")
folder = DEFAULT_DIR
screen = st.sidebar.radio("Screens", list(_modules), label_visibility="collapsed")
st.sidebar.caption("Reads the CSVs from offseason_report.py. Rerun the report, then refresh this page.")


def _pool_status(folder_):
    """(outside free agents, last-updated text) from free_agent_scored.csv, or (None, None)."""
    path = os.path.join(folder_, "free_agent_scored.csv")
    if not os.path.exists(path):
        return None, None
    d = load_csv(path, os.path.getmtime(path))
    d = d[d["recommendation_score"].notna()] if "recommendation_score" in d.columns else d
    n = len(external_only(d))
    stamp = pd.Timestamp(os.path.getmtime(path), unit="s").strftime("%b %d, %Y")
    return n, stamp


if not os.path.isdir(folder):
    st.error(f"Folder not found: {folder}. Run offseason_report.py first.")
    st.stop()

_n_pool, _stamp = _pool_status(folder)
if _n_pool is not None:
    st.sidebar.metric("Outside free agents scored", _n_pool)
    st.sidebar.caption(f"Report last run {_stamp}. The pool is small until free agency opens after the World Series.")

_modules[screen].render(folder, _about)
