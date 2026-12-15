"""5. Player targets: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "For each weak stat, the players who are strong at it, free agent or not."


def render(folder, about=None):
    st.title("5. Player targets")
    tg = read_export(folder, "weakness_targets.csv")
    if tg is None:
        st.warning("weakness_targets.csv not found. Run  python weakness_targets.py  first.")
        st.stop()
    st.write("The players who are clearly better than the Mariners at the stats the team is weakest in. "
             "These are **candidates, not free agents**: any non-Mariners player appears, whatever his contract. "
             "Once free agency opens, screens 3 and 4 narrow this to players who can actually be signed.")
    needs = read_export(folder, "diagnosed_needs.csv")
    summ = read_export(folder, "weakness_targets_summary.csv")

    metrics = list(dict.fromkeys(tg["metric"]))
    if not metrics:
        st.info("No players beat the Mariners on the weak stats with enough playing time.")
        st.stop()
    sev = {}
    if needs is not None:
        sev = needs.set_index("Metric")["Severity_Score"].to_dict()
        metrics.sort(key=lambda m: -sev.get(m, 0))

    # the weak stats, worst first, so the filters below make sense
    cols_m = st.columns(len(metrics))
    for c, mm in zip(cols_m, metrics):
        tv = float(tg.loc[tg["metric"] == mm, "mariners"].iloc[0])
        c.metric(mm, f"{tv:g}")
        if mm in sev:
            c.caption(f"Severity {sev[mm]:.2f}")

    # filters shared by both views
    OF_LABEL = "Outfield (LF/CF/RF)"
    pos_all = (sorted({str(p) for p in tg["position"].dropna() if str(p)}) if "position" in tg.columns else [])
    f1, f2, f3 = st.columns(3)
    pos_choice = f1.multiselect("Position", ([OF_LABEL] if any(p in ("LF", "CF", "RF") for p in pos_all) else []) + pos_all,
                                help="Applies to hitters and fielders. Pitching stats have no position.") if pos_all else []
    has_bats = "bats" in tg.columns and tg["bats"].fillna("").astype(str).str.len().gt(0).any()
    bats_choice = f2.multiselect("Bats", ["L", "R", "S"],
                                 help="From player_handedness.csv (run mlb_stats_api.py to build it).") if has_bats else []
    search = f3.text_input("Find a player", placeholder="part of a name")

    def apply_filters(d: pd.DataFrame) -> pd.DataFrame:
        if pos_choice and "position" in d.columns and d["position"].fillna("").astype(str).str.len().gt(0).any():
            allowed = {p for p in pos_choice if p != OF_LABEL} | ({"LF", "CF", "RF"} if OF_LABEL in pos_choice else set())
            d = d[d["position"].fillna("").astype(str).isin(allowed)]
        if bats_choice and "bats" in d.columns and d["bats"].fillna("").astype(str).str.len().gt(0).any():
            d = d[d["bats"].fillna("").astype(str).isin(bats_choice)]
        if search.strip() and "name" in d.columns:
            d = d[d["name"].astype(str).str.contains(search.strip(), case=False, na=False, regex=False)]
        return d

    tab_fit, tab_stat = st.tabs(["Best overall fit", "By weak stat"])

    with tab_fit:
        if summ is None or summ.empty:
            st.info("weakness_targets_summary.csv is missing or empty. Run  python weakness_targets.py.")
        else:
            st.caption("Fit score = how far the player beats the Mariners on each weak stat (in league standard "
                       "deviations), weighted by how severe that weakness is. Higher is better. "
                       "The best candidates beat the Mariners on several weak stats at once.")
            pool_names = {"hit": "Hitters", "rel": "Relievers", "sp": "Starters"}
            pools = [p for p in ["hit", "rel", "sp"] if p in set(summ["pool"])]
            kind = st.radio("Show", [pool_names[p] for p in pools], horizontal=True)
            inv = {v: k for k, v in pool_names.items()}
            n_show = st.slider("How many to show", 5, 50, 15)
            s2 = apply_filters(summ[summ["pool"] == inv[kind]])
            if s2.empty:
                st.info("No players match these filters.")
            else:
                s2 = s2.head(n_show).rename(columns={
                    "weak_metrics_beaten": "Weak stats beaten", "severity_covered": "Severity covered",
                    "fit_score": "Fit score"})
                keep = [c for c in ["name", "Team", "position", "bats", "Fit score", "Weak stats beaten",
                                    "Severity covered", "metrics"] if c in s2.columns
                        and (c not in ("position", "bats") or s2[c].fillna("").astype(str).str.len().gt(0).any())]
                st.dataframe(s2[keep], width="stretch", hide_index=True,
                             column_config={"Fit score": st.column_config.NumberColumn(format="%.2f"),
                                            "Severity covered": st.column_config.NumberColumn(format="%.2f")})
                st.download_button("Download this list (CSV)", s2[keep].to_csv(index=False).encode("utf-8"),
                                   file_name="best_fit_candidates.csv", mime="text/csv")

    with tab_stat:
        m = st.selectbox("Weak stat", metrics)
        row_all = tg[tg["metric"] == m]
        team_val = float(row_all["mariners"].iloc[0])
        row = apply_filters(row_all)
        is_fld = m == "fielding_Rtot"
        show_pos = "position" in row.columns and row["position"].fillna("").astype(str).str.len().gt(0).any()
        show_bats = "bats" in row.columns and row["bats"].fillna("").astype(str).str.len().gt(0).any()
        samp_label = "Innings" if is_fld else "PA or IP"
        if "sample" in row.columns and row["sample"].notna().any():
            hi = int(np.ceil(row["sample"].max()))
            min_s = st.slider(f"Minimum {samp_label}", 0, max(hi, 1), 0,
                              help="Raise this to drop small-sample players whose number may not hold up.") if hi > 0 else 0
            row = row[row["sample"] >= min_s]
        st.metric(f"Mariners {m}", f"{team_val:g}")
        # for fielding, value and better_by are the same number (runs above average), so show it once
        cols = (["rank", "name", "Team"] + (["position"] if show_pos else []) + (["bats"] if show_bats else [])
                + ["sample", "value"] + ([] if is_fld else ["better_by"]))
        show = row[cols].head(25).rename(columns={"sample": samp_label,
                                                  "value": "Runs above average" if is_fld else m,
                                                  "better_by": "Better than Mariners by"})
        if is_fld:
            st.caption("Fielding runs are already measured against an average fielder (0), so this is the best gloves "
                       "in the league, not a comparison with the Mariners' team total.")
        if len(row) < len(row_all):
            st.caption(f"Filters on: {len(row)} of {len(row_all)} players match (players whose position or bat side "
                       "is unknown are hidden when those filters are used).")
        if row.empty:
            st.info("No players match these filters for this stat.")
        else:
            st.dataframe(show, width="stretch", hide_index=True)
            st.download_button("Download this list (CSV)", show.to_csv(index=False).encode("utf-8"),
                               file_name=f"targets_{m}.csv", mime="text/csv")

    if "fielding_Rtot" not in metrics:
        st.info("No fielding list here: weakness_targets.py could not load player fielding data. "
                "The fielding targets on screen 3 still work.")
