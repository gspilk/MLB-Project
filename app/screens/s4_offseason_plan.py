"""4. Offseason plan: one screen of the Mariners app (split out of story_app.py)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403  (shared loaders and helpers)

ABOUT = "Build a signing slate, see its total cost and test it in the 2027 model."


def render(folder, about=None):
    st.title("4. Offseason plan")
    fa = load_scored(folder)
    if fa is None:
        st.warning("free_agent_scored.csv not found. Run offseason_report.py first.")
        st.stop()

    st.write("Build a signing slate. The totals use last year's salary as a rough stand-in; "
             "players with no price match are counted separately, not as $0. "
             "Current Mariners who are free agents appear as [re-sign] options.")
    fa_all = fa                      # keeps the Mariners' own rows for the depth chart
    fa = external_only(fa).sort_values("recommendation_score", ascending=False).reset_index(drop=True)
    rs = load_resign(folder)
    if rs is not None:
        fa = pd.concat([fa, rs], ignore_index=True)
    if fa.empty:
        st.info("No outside free agents to build a slate from yet. Screen 5 works now; this screen fills in "
                "after free agency opens.")
        st.stop()
    fa["label"] = fa["name"] + " (" + fa.get("position_group", pd.Series("", index=fa.index)).fillna("").astype(str) + ")"
    is_rs = fa["source"].astype(str).str.startswith("Re-sign")
    fa.loc[is_rs, "label"] = fa.loc[is_rs, "label"] + " [re-sign]"
    fa = fa.drop_duplicates("label")   # the same player listed twice at one position counts once
    is_rs = fa["source"].astype(str).str.startswith("Re-sign")

    # Pick a position, then choose players at that position. The slate is kept in
    # session state, so picks made at one position stay when you switch to another.
    ALL = "All positions (top 60)"
    groups_avail = sorted(fa["position_group"].dropna().unique()) if "position_group" in fa.columns else []
    view = st.selectbox("Pick a position", [ALL] + groups_avail)
    options = (pd.concat([fa[~is_rs].head(60), fa[is_rs]]) if view == ALL
               else fa[fa["position_group"] == view])["label"].tolist()
    slate = st.session_state.setdefault("slate", [])
    picked = st.multiselect(
        "Players to sign" if view == ALL else f"Players to sign at {view}", options,
        default=[l for l in slate if l in options], key=f"pick_{view}")
    st.session_state["slate"] = [l for l in slate if l not in options] + picked
    chosen = st.session_state["slate"]
    if chosen and st.button("Clear my slate"):
        st.session_state["slate"] = []
        for k in [k for k in st.session_state if k.startswith("pick_")]:
            del st.session_state[k]
        st.rerun()
    sel = fa[fa["label"].isin(chosen)]

    # A player listed at two positions is still one person with one salary.
    one = sel.drop_duplicates("name")
    ok = priced(one)
    total = float(one.loc[ok, "Est_Cost_M"].sum()) if "Est_Cost_M" in one.columns else 0.0
    a, b, c = st.columns(3)
    a.metric("Players", len(one))
    b.metric("Priced total ($M/yr)", f"{total:.1f}")
    c.metric("Unpriced players", int((~ok).sum()))
    multi = sel["name"].value_counts()
    for nm in multi[multi > 1].index:
        st.caption(f"{nm} is on your slate at {int(multi[nm])} positions -- his salary is counted once.")

    if not sel.empty:
        if "position_group" in sel.columns:
            counts = sel["position_group"].value_counts()
            for g, n in counts[counts > 1].items():
                st.warning(f"{n} players chosen at {g} -- they compete for the same job.")
        show = [c for c in ["name", "position_group", "recommendation_score", "Est_Cost_M", "bats",
                            "proj_OPS_2027", "age_risk"] if c in sel.columns]
        st.dataframe(sel[show], width="stretch", hide_index=True)
        st.download_button("Download my slate (CSV)", sel[show].to_csv(index=False).encode("utf-8"),
                           file_name="signing_slate.csv", mime="text/csv")

        needs = read_export(folder, "diagnosed_needs.csv")
        if needs is not None:
            worst = needs[needs["Verdict"] == "WEAKNESS"].sort_values("Severity_Score", ascending=False).head(3)
            st.subheader("Biggest weaknesses to keep in mind")
            for _, r in worst.iterrows():
                st.write(f"- **{r['Category']} / {r['Metric']}**: team {r['Team_Value']:g} vs league {r['League_Avg']:g}")
    else:
        st.info("Pick players above to see the total cost and any position overlaps.")

    # ---- depth chart: current vs. with the players added above ----
    st.header("Depth chart")
    st.write("How each position looks now and with the players you added. The starter changes only "
             "when an added player beats the current starter on 2026 stats (OPS for hitters, ERA for "
             "pitchers; pitching groups are compared with the staff average).")
    starters_df = merge_position_starters(read_export(folder, "mariners_starters.csv"),
                                          read_export(folder, "position_needs.csv"))
    depth = build_depth(fa_all, sel, starters_df)
    rows, now_ops, after_ops = [], [], []
    for g, (pitch, d) in depth.items():
        now, after = starter_now_and_after(pitch, d)
        fmt = (lambda x: f"{x:.2f}") if pitch else (lambda x: f"{x:.3f}")
        if now is None:
            continue
        row = {"Position": g,
               "Now": f"{now['Player']} ({fmt(now['Stat'])})" if pd.notna(now["Stat"]) else f"{now['Player']} (n/a)",
               "With signings": "n/a", "Change": ""}
        if after is not None:
            row["With signings"] = f"{after['Player']} ({fmt(after['Stat'])})"
            if pd.notna(now["Stat"]):
                diff = after["Stat"] - now["Stat"]
                row["Change"] = f"{diff:+.2f}" if pitch else f"{diff:+.3f}"
                if not pitch:
                    now_ops.append(now["Stat"]); after_ops.append(after["Stat"])
        rows.append(row)
    # Positions with no rows in the scored file can't be shown; list them instead of dropping them.
    have = {r["Position"] for r in rows}
    missing = [g for g in STANDARD_GROUPS if g not in have]
    for g in missing:
        rows.append({"Position": g, "Now": "no data yet", "With signings": "", "Change": ""})
    order = {g: i for i, g in enumerate(STANDARD_GROUPS)}
    rows.sort(key=lambda r: order.get(r["Position"], 99))
    if missing:
        st.caption("No current starter is available at " + ", ".join(missing) + ". Run  python mariners_starters.py  "
                   "to build the Mariners' starters from their own stats.")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if now_ops:
        n_now, n_after = float(np.mean(now_ops)), float(np.mean(after_ops))
        st.metric(f"Average starting OPS ({len(now_ops)} hitter spots)", f"{n_after:.3f}",
                  f"{n_after - n_now:+.3f} vs now ({n_now:.3f})")
        st.caption("A simple average of the starting spots, not a team projection.")
    if depth:
        names = list(depth)
        g = st.selectbox("See the full depth at a position", names,
                         index=names.index(view) if view in names else 0)
        pitch, d = depth[g]
        d = d.sort_values("Stat", ascending=pitch, na_position="last").reset_index(drop=True)
        d.index = d.index + 1
        st.dataframe(d, width="stretch")

    # ---- test this slate in the 2027 model (same engine as screen 6) ----
    st.header("Test this slate in the 2027 model")
    st.write("Sends the players you picked into the 2027 simulation behind screen 6: every spot starts from the "
             "no-new-money roster, and a signing only starts if he projects better than the current player there. "
             "It needs the 2027 projections, so run  python project_2027.py  first.")
    names_sel = list(dict.fromkeys(sel["name"].astype(str))) if not sel.empty else []
    if not names_sel:
        st.info("Pick players above, then test them here.")
    else:
        if st.button("Run my slate through the 2027 model"):
            try:
                import whatif_2027 as w27
            except Exception as e:
                st.error(f"Could not load whatif_2027.py (it must be in the project folder): {e}")
            else:
                with st.spinner("Simulating 10,000 seasons at three rebound levels..."):
                    try:
                        st.session_state["slate_result"] = (tuple(names_sel), w27.evaluate_slate(names_sel))
                    except Exception as e:
                        st.session_state["slate_result"] = None
                        st.error(f"The 2027 model could not run: {e}")
        saved = st.session_state.get("slate_result")
        if saved and saved[0] == tuple(names_sel) and saved[1]:
            res = saved[1]
            if res["missing"]:
                st.warning("Not in the 2027 model (no projection or price), so left out: " + ", ".join(res["missing"]))
            if res["levels"]:
                names_lvl = {0.0: "No recovery", 0.5: "Halfway recovery", 1.0: "Full recovery"}
                mid = next((l for l in res["levels"] if abs(l["rebound"] - 0.5) < 1e-9), res["levels"][0])
                c1, c2, c3 = st.columns(3)
                c1.metric("Expected wins (hitters recover halfway)", f"{mid['slate_wins']:.1f}",
                          f"{mid['gain']:+.1f} vs no new money ({mid['no_new_wins']:.1f})")
                c2.metric("Chance of 85+ wins", f"{mid['p85']:.0%}", f"{mid['p85'] - mid['p85_no_new']:+.0%} vs no new money")
                c3.metric("Cost of the slate ($M/yr)", f"{res['cost']:.1f}")
                st.caption("Recovery = how far Raleigh, Naylor and Rodriguez come back toward their 2025 OPS.")
                st.dataframe(pd.DataFrame([{
                    "If the three hitters": names_lvl.get(l["rebound"], f"{l['rebound']:.0%} recovery"),
                    "No new money": f"{l['no_new_wins']:.1f}", "Your slate": f"{l['slate_wins']:.1f}",
                    "Gain": f"{l['gain']:+.1f}", "Chance of 85+": f"{l['p85']:.0%}", "Chance of 90+": f"{l['p90']:.0%}"}
                    for l in res["levels"]]), width="stretch", hide_index=True)
            if res["players"]:
                st.subheader("Each signing on its own")
                st.dataframe(pd.DataFrame([{
                    "Player": r["player"], "Spot": r["spot"], "Replaces": r["replaces"],
                    "Projection": f"{r['projection']:.3f} OPS" if r["is_hitter"] else f"{r['projection']:.2f} ERA",
                    "Cost ($M)": f"{r['cost_M']:.1f}", "Wins added": f"{r['wins_alone']:+.2f}"} for r in res["players"]]),
                    width="stretch", hide_index=True)
            benched = [f"{n} ({why})" for n, what, why in res["notes"] if what == "bench"]
            if benched:
                st.warning("Counted as cost with no wins (bench depth in this model): " + "; ".join(benched))
            st.caption("Prices are the model's anchors, not predicted bids. The model has one starter per spot and no "
                       "platoon, injury or bench value. Compare with the three scenarios on screen 6.")
