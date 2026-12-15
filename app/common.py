"""Shared loaders and helpers for the Mariners app (used by every screen)."""
import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

from age_risk import add_age_risk
from project_paths import PROJECT_ROOT

DEFAULT_DIR = os.environ.get(
    "MLB_EXPORT_DIR",
    os.path.join(PROJECT_ROOT, "data", "exports"))


# ───────────────────────── data loading ─────────────────────────
@st.cache_data(show_spinner=False)
def load_csv(path: str, mtime: float) -> pd.DataFrame:
    """mtime is part of the cache key so a re-run of the report is picked up."""
    return pd.read_csv(path)


def read_export(folder: str, filename: str):
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        return None
    return load_csv(path, os.path.getmtime(path))


def load_scored(folder: str):
    """free_agent_scored.csv, plus handedness / projection columns when present."""
    df = read_export(folder, "free_agent_scored.csv")
    if df is None:
        return None
    df = df.copy()
    if "recommendation_score" in df.columns:
        df = df[df["recommendation_score"].notna()]
    hand = read_export(folder, "free_agent_handedness.csv")
    if hand is not None and "bats" in hand.columns:
        df = df.merge(hand[["name", "bats", "throws"]].drop_duplicates("name"), on="name", how="left")
    proj = read_export(folder, "free_agent_projection_2027.csv")
    if proj is not None:
        pcols = [c for c in proj.columns if c.startswith("proj_OPS_")]
        if pcols:
            df = df.merge(proj[["name"] + pcols].drop_duplicates("name"), on="name", how="left")
    # age risk, from the R aging curves (data/exports/aging_by_age_band.csv); a no-op if that file is missing
    df = add_age_risk(df, os.path.join(folder, "aging_by_age_band.csv"))
    return df


def _key(name) -> str:
    import re, unicodedata
    x = unicodedata.normalize("NFKD", str(name))
    x = "".join(c for c in x if not unicodedata.combining(c)).lower()
    x = re.sub(r"[^a-z0-9 ]", " ", x)
    x = re.sub(r"\b(jr|sr|ii|iii)\b", " ", x)
    return " ".join(x.split())


def load_resign(folder_: str):
    """Current Mariners who are free agents (from resign_candidates.csv, written by
    offseason_report.py), priced from data/inputs/free_agent_market.csv. They are not scored
    as upgrades (re-signing yourself is not an outside upgrade); they just need to be pickable."""
    rs = read_export(folder_, "resign_candidates.csv")
    if rs is None or rs.empty:
        return None
    rs = rs.copy()
    rs["Est_Cost_M"] = np.nan
    rs["Market_Matched"] = "False"
    mkt = os.path.join(os.path.dirname(os.path.abspath(folder_)), "inputs", "free_agent_market.csv")
    if os.path.exists(mkt):
        m = load_csv(mkt, os.path.getmtime(mkt)).copy()
        if {"Name", "Prev_AAV"} <= set(m.columns):
            m["_k"] = m["Name"].map(_key)
            m["_c"] = pd.to_numeric(m["Prev_AAV"], errors="coerce") / 1e6
            cost = m.dropna(subset=["_c"]).drop_duplicates("_k").set_index("_k")["_c"]
            rs["Est_Cost_M"] = rs["name"].map(_key).map(cost)
            rs["Market_Matched"] = np.where(rs["Est_Cost_M"].notna(), "True", "False")
    rs["recommendation_score"] = np.nan
    return rs


def external_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drops the Mariners' own roster players (source 'Internal (roster)'), leaving real outside targets."""
    if "source" not in df.columns:
        return df
    return df[~df["source"].astype(str).str.contains("Internal", na=False)]


def priced(df: pd.DataFrame) -> pd.Series:
    """True only for rows with a REAL cost match -- unmatched is 'unknown', never free."""
    if "Est_Cost_M" not in df.columns:
        return pd.Series(False, index=df.index)
    ok = df["Est_Cost_M"].notna()
    if "Market_Matched" in df.columns:
        ok &= df["Market_Matched"].astype(str).str.lower().eq("true")
    return ok


STANDARD_GROUPS = [
    "Catchers", "First Basemen", "Second Basemen", "Shortstops", "Third Basemen", "Left Fielders",
    "Center Fielders", "Right Fielders", "Designated Hitters", "Starting Pitchers",
    "Right-Handed Relievers", "Left-Handed Relievers"]


def is_pitch_group(group: str) -> bool:
    return "Pitcher" in group or "Reliever" in group


def build_depth(all_rows: pd.DataFrame, added: pd.DataFrame, starters: pd.DataFrame = None) -> dict:
    """{position_group: (is_pitching, DataFrame[Player, Stat, Role])}.
    Roles: the current starter (or staff average for pitching groups), other
    Mariners at that position ('Roster depth'), and the players added in the
    what-if ('Added'). Stat is 2026 OPS for hitters and ERA for pitchers; a
    missing stat stays blank, never a guess.
    The Mariners side comes from mariners_starters.csv when it exists (built from
    the Mariners' own stats, so every position is covered); otherwise it falls
    back to the incumbent/Internal rows inside free_agent_scored.csv."""
    out = {}
    has_st = starters is not None and not starters.empty and "position_group" in starters.columns
    groups = set(STANDARD_GROUPS)
    if "position_group" in all_rows.columns:
        groups |= set(all_rows["position_group"].dropna())
    if has_st:
        groups |= set(starters["position_group"].dropna())
    for g in [x for x in STANDARD_GROUPS if x in groups] + sorted(groups - set(STANDARD_GROUPS)):
        sub = all_rows[all_rows["position_group"] == g] if "position_group" in all_rows.columns else all_rows.iloc[0:0]
        st = starters[starters["position_group"] == g] if has_st else None
        pitch = is_pitch_group(g)
        col = "ERA" if pitch else "OPS"
        entries, seen = [], set()
        base = st[st["role"].isin(["Current starter", "Staff average"])] if st is not None else None
        if base is not None and not base.empty:
            r = base.iloc[0]
            entries.append({"Player": r["player"], "Stat": pd.to_numeric(r.get("stat"), errors="coerce"),
                            "Role": r["role"]})
            seen.add(r["player"])
        elif "incumbent_name" in sub.columns:
            inc = sub.dropna(subset=["incumbent_name"])
            if not inc.empty:
                r = inc.iloc[0]
                entries.append({"Player": r["incumbent_name"],
                                "Stat": pd.to_numeric(r.get("incumbent_stat"), errors="coerce"),
                                "Role": "Staff average" if pitch else "Current starter"})
                seen.add(r["incumbent_name"])
        if st is not None and (st["role"] == "Roster depth").any():
            for _, r in st[st["role"] == "Roster depth"].iterrows():
                if r["player"] not in seen:
                    entries.append({"Player": r["player"], "Stat": pd.to_numeric(r.get("stat"), errors="coerce"),
                                    "Role": "Roster depth"})
                    seen.add(r["player"])
        elif "source" in sub.columns and col in sub.columns:
            for _, r in sub[sub["source"].astype(str).str.contains("Internal", na=False)].iterrows():
                if r["name"] not in seen:
                    entries.append({"Player": r["name"], "Stat": pd.to_numeric(r.get(col), errors="coerce"),
                                    "Role": "Roster depth"})
                    seen.add(r["name"])
        for _, r in added[added["position_group"] == g].iterrows():
            entries.append({"Player": r["name"], "Stat": pd.to_numeric(r.get(col), errors="coerce"),
                            "Role": "Added"})
        if entries:
            out[g] = (pitch, pd.DataFrame(entries))
    return out


def merge_position_starters(starters, pn):
    """Replaces the hitters' 'Current starter' rows with the Mariners-only starters from
    position_needs.csv (most plate appearances at the position while a Mariner). Pitching rows and
    anything missing stay as they were."""
    if pn is None or pn.empty or not {"position_group", "starter", "starter_ops_with_sea"} <= set(pn.columns):
        return starters
    new = pn[pn["starter_ops_with_sea"].notna() & (pn["starter"] != "no clear starter")]
    new = pd.DataFrame({"position_group": new["position_group"], "player": new["starter"],
                        "stat": new["starter_ops_with_sea"], "role": "Current starter"})
    if starters is None or starters.empty:
        return new
    keep = starters[~((starters["role"] == "Current starter") & starters["position_group"].isin(new["position_group"]))]
    return pd.concat([keep, new], ignore_index=True)


def starter_now_and_after(pitch: bool, depth: pd.DataFrame):
    """Starter now = the incumbent row. With signings = the best stat among the
    incumbent and the added players (roster depth is shown but not promoted)."""
    base = depth[depth["Role"].isin(["Current starter", "Staff average"])]
    now = base.iloc[0] if not base.empty else None
    pool = pd.concat([base, depth[depth["Role"] == "Added"]])
    pool = pool.dropna(subset=["Stat"])
    after = None
    if not pool.empty:
        after = pool.loc[pool["Stat"].idxmin() if pitch else pool["Stat"].idxmax()]
    return now, after
