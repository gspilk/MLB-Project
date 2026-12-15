"""0. Introduction: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)


def render(folder, about=None):
    st.title("Mariners offseason: start here")
    st.write(
        "This app walks through one question: **what should the Mariners do this offseason, and how many "
        "wins could it be worth?** It starts with where the team is weak, looks at why, ranks free agents "
        "and trade targets, and ends with a 2027 win outlook.")

    st.subheader("How to use it")
    st.markdown(
        "1. Go through the screens in the sidebar from top to bottom. Each one answers the question the "
        "previous one raised.\n"
        "2. On the plan and outlook screens, pick players and scenarios yourself. The numbers update.\n"
        "3. Read the outlook as a set of **what ifs**, not predictions.")

    st.subheader("What each screen does")
    for _name, _text in (about or {}).items():
        if _text:
            st.markdown(f"- **{_name}**: {_text}")

    st.subheader("Where the numbers come from")
    st.markdown(
        "- Player stats come from the MLB Stats API and Baseball Savant.\n"
        "- Projections are a weighted average of the last three seasons with an age adjustment for hitters.\n"
        "- Wins come from simulating the season 10,000 times.\n"
        "- Prices are the model's own estimate of what a player is worth, which is not always what he gets paid.\n"
        "- Scenarios such as a bounce-back for a struggling hitter are assumptions, and each screen says "
        "which ones it uses.")

    st.subheader("Refreshing the data")
    st.write("This app only reads files that the scripts write. To update it, run these from the project folder, "
             "then reload this page:")
    st.code("python src/offseason_report.py\npython src/project_2027.py", language="bash")

    # glossary (intro)
    st.subheader("Baseball terms")
    st.write("Not sure what a stat or term means? Look it up here.")
    _GLOSSARY = {
        "Hitting": [
            ("OPS", "On-base percentage plus slugging percentage. One number for how often a hitter gets on base and how much power he has. Around .700 is average, .800 or more is good."),
            ("ISO", "Isolated power: slugging percentage minus batting average. It measures extra-base power only."),
            ("BB%", "Walk rate: the share of plate appearances that end in a walk."),
            ("PA", "Plate appearances: the number of times a hitter came to bat. It shows how much data is behind a stat."),
            ("WAR", "Wins above replacement. Roughly how many wins a player adds compared with a freely available minor-league or bench player."),
            ("Rtot", "Total fielding runs above or below an average fielder, so 0 is average."),
            ("Platoon", "Two players sharing one spot, usually one who hits right-handed pitchers better and one who hits left-handed pitchers better."),
        ],
        "Pitching": [
            ("ERA", "Earned run average: earned runs allowed per nine innings. Lower is better."),
            ("WHIP", "Walks plus hits per inning pitched. Lower is better."),
            ("K/9", "Strikeouts per nine innings. Higher is better."),
            ("BB/9", "Walks per nine innings. Lower is better."),
            ("IP", "Innings pitched."),
            ("Rotation and bullpen", "The rotation is the starting pitchers. The bullpen is the relievers who pitch after the starter leaves."),
        ],
        "Contracts and roster": [
            ("Free agent", "A player whose contract has ended and who can sign with any team."),
            ("Re-sign", "A current Mariner who is a free agent and could be signed again."),
            ("AAV", "Average annual value: the total contract divided by the number of years."),
            ("Qualifying offer", "A one-year offer a team can make to its own departing free agent. If he turns it down and signs with another team, the old team can receive a draft pick."),
            ("Bench depth", "Players who are not starters but cover injuries and rest days."),
        ],
        "A few terms this app uses": [
            ("Severity", "How far the team is from league average on a stat, divided by the usual team-to-team spread for that stat. Around 1 is one typical spread from average, and 2 or more is a clear outlier. Positive means worse than average, and negative means better."),
            ("Fit score", "How far a player beats the Mariners on each weak stat, weighted by how severe each weakness is. Higher is better. It ranks players and is not a win forecast."),
            ("Age risk", "How much hitters of the same age band and position group usually lose per season, in WAR per 600 plate appearances. Low is better than -0.25, High is worse than -0.60, and Moderate is in between. It says Too few to say when fewer than 20 players are in the group, and pitchers are left blank. It describes the group, not the individual player."),
            ("Rebound", "How far a struggling hitter (here Raleigh, Naylor and Rodriguez) moves back toward his 2025 OPS in the 2027 model."),
        ],
    }
    import re as _re
    _q = st.text_input("Search the terms", placeholder="for example OPS, WAR, bullpen").strip().lower()
    _pat = _re.compile(r"\b" + _re.escape(_q)) if _q else None
    _shown = 0
    for _grp, _items in _GLOSSARY.items():
        _hits = [(t, d) for t, d in _items if not _q or _pat.search(t.lower()) or _pat.search(d.lower())]
        if not _hits:
            continue
        st.markdown(f"**{_grp}**")
        for _t, _d in _hits:
            st.markdown(f"- **{_t}**: {_d}")
            _shown += 1
    if _shown == 0:
        st.info("No terms match that search.")
