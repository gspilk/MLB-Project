"""6. 2027 outlook: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Projected wins under conservative, base and optimistic scenarios."


def render(folder, about=None):
    st.title("6. 2027 outlook")
    sc = read_export(folder, "scenarios.csv")
    led = read_export(folder, "plan_ledger.csv")
    reb = read_export(folder, "plan_rebound.csv")
    if sc is None or led is None or "start_wins" not in sc.columns:
        st.warning("Run  python solution_sim_2027.py  first. It writes scenarios.csv and plan_ledger.csv, then refresh this page.")
        st.stop()

    st.write("Seattle went 76-86 in 2026. This is what the model says the roster has to do to get back to the playoffs, "
             "in three scenarios. Each is 10,000 simulated seasons.")
    cols = st.columns(len(sc))
    for c, (_, r) in zip(cols, sc.iterrows()):
        c.metric(r["scenario"], f"{r['expected_wins']:.1f} wins",
                 f"{r['p_85_plus']:.0%} chance of 85+", delta_color="off")
        c.caption(f"{r['story']}  |  new money ${r['new_money_M']:.0f}M  |  80% range {r['wins_p10']:.0f}-{r['wins_p90']:.0f}")

    st.subheader("Problem to solution")
    pick = st.radio("Scenario", list(sc["scenario"]), index=min(1, len(sc) - 1), horizontal=True)
    rr = sc[sc["scenario"] == pick].iloc[0]
    L = led[led["scenario"] == pick].copy()
    L["wins"] = L["wins"].map(lambda v: f"{v:+.1f}")
    L["cost_M"] = L["cost_M"].map(lambda v: f"${v:.0f}M" if v else "-")
    st.dataframe(L[["problem", "fix", "wins", "cost_M"]].rename(columns={
        "problem": "Problem", "fix": "Fix", "wins": "Wins added", "cost_M": "New money"}),
        width="stretch", hide_index=True)
    st.success(f"Do these and the model has Seattle at {rr['expected_wins']:.1f} wins on average, with a {rr['p_85_plus']:.0%} "
               f"chance of reaching 85+ and a {rr['p_90_plus']:.0%} chance of 90+.")
    st.caption("Win values are what is lost when that one move is taken out of the plan. They overlap a little, so they will not add exactly to the total.")

    st.subheader("Where the wins come from")
    steps = sc[["scenario", "rebound_wins", "free_agent_wins", "trade_wins"]].set_index("scenario")
    steps.columns = ["Rebound", "Free agents", "Trades"]
    st.bar_chart(steps)
    st.caption(f"Starting point with no rebound and no new money: {sc['start_wins'].iloc[0]:.1f} wins.")

    if reb is not None and not reb.empty:
        st.subheader("The big assumption: do the three hitters come back?")
        reb = reb.copy()
        reb["Halfway back"] = reb["ops_2026"] + 0.5 * (reb["ops_2025"] - reb["ops_2026"])
        st.dataframe(reb.rename(columns={"player": "Player", "ops_2025": "2025 OPS", "ops_2026": "2026 OPS"}).round(3),
                     width="stretch", hide_index=True)

    st.info("Want to try your own signings? Build a slate on screen 4 and use \"Test this slate in the 2027 model\" at the bottom.")

    st.subheader("What this does not know")
    st.markdown(
        "- Projections use three years of results, plus an age adjustment for hitters.\n"
        "- Prices are anchors (last contract, or $8M per projected win), not predicted bids.\n"
        "- Trades are charged in salary only, not prospects, so trade gains are an upper bound.\n"
        "- Starters are valued on projected ERA alone (170 innings, no injury risk), and the rebound moves hitting only.")
