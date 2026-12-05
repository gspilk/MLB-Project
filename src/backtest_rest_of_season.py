"""Backtest the rest-of-season projection against what actually happened.

Reads data/history.parquet (one row per run of main.py), compares each saved projection of final wins
with the real final record, and with a naive baseline: "keep winning at the current rate".

    python backtest_rest_of_season.py                # actual final record 76-86
    python backtest_rest_of_season.py --actual 76 --games 162
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HISTORY = Path("data/history.parquet")
OUT_DIR = Path("data/exports")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actual", type=int, default=76, help="actual final wins (Mariners 2026: 76)")
    ap.add_argument("--games", type=int, default=162)
    ap.add_argument("--history", default=str(HISTORY))
    a = ap.parse_args()

    d = pd.read_parquet(a.history).copy()
    d["date"] = pd.to_datetime(d["date"])
    rec = d["record"].astype(str).str.extract(r"(\d+)-(\d+)").astype(float)
    d["w"], d["l"] = rec[0], rec[1]
    d = d.dropna(subset=["w", "l", "projected_wins"]).sort_values("date")
    d = d.drop_duplicates("date", keep="last")
    d["played"] = d["w"] + d["l"]
    d["left"] = a.games - d["played"]
    d["pace"] = d["w"] / d["played"] * a.games           # naive: current win rate over 162
    d["err_model"] = d["projected_wins"] - a.actual
    d["err_pace"] = d["pace"] - a.actual
    d["inside"] = (d["floor"] <= a.actual) & (a.actual <= d["ceiling"])
    d["width"] = d["ceiling"] - d["floor"]

    print(f"\nBACKTEST of the rest-of-season projection (actual final: {a.actual}-{a.games - a.actual})")
    print(f"{'Date':<11}{'Record':>8}{'Left':>6}{'Model':>7}{'Range':>10}{'Pace':>7}{'Model err':>11}{'Pace err':>10}  In range")
    for _, r in d.iterrows():
        print(f"{r['date']:%Y-%m-%d} {r['record']:>8}{int(r['left']):>6}{r['projected_wins']:>7.0f}"
              f"{int(r['floor']):>5}-{int(r['ceiling']):<4}{r['pace']:>7.1f}{r['err_model']:>+11.1f}{r['err_pace']:>+10.1f}  "
              f"{'yes' if r['inside'] else 'NO'}")

    def summary(label, f):
        if f.empty:
            return
        print(f"  {label:<34} n={len(f):<3} model MAE {f['err_model'].abs().mean():.2f}   "
              f"pace MAE {f['err_pace'].abs().mean():.2f}   range held the final result {f['inside'].mean():.0%}")

    print("\nSUMMARY (mean absolute error in wins; lower is better)")
    summary("All saved projections", d)
    summary("With 50+ games still to play", d[d["left"] >= 50])
    summary("With 20-49 games to play", d[(d["left"] >= 20) & (d["left"] < 50)])
    summary("With under 20 games to play", d[d["left"] < 20])
    early = d[d["left"] >= 50]
    if not early.empty:
        print(f"\n  Average miss with 50+ games left: {early['err_model'].mean():+.1f} wins "
              f"(positive = projected too many wins). Average range width: {d['width'].mean():.1f} wins.")
    print("\nCaveats: one team, one season, and the projections are saved only from late July, so most of the "
          "later ones have few games left and are easy. The honest test is the earliest rows.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["date", "record", "left", "projected_wins", "floor", "ceiling", "pace", "err_model", "err_pace", "inside"]
    d[keep].to_csv(OUT_DIR / "rest_of_season_backtest.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.fill_between(d["date"], d["floor"], d["ceiling"], alpha=0.2, label="Projected range")
        ax.plot(d["date"], d["projected_wins"], marker="o", label="Model projection")
        ax.plot(d["date"], d["pace"], linestyle="--", label="Naive: current win rate x 162")
        ax.axhline(a.actual, color="black", linewidth=1.2, label=f"Actual final ({a.actual})")
        ax.set_ylabel("Projected final wins")
        ax.set_title("Mariners 2026: projected final wins by date vs the actual result")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "rest_of_season_backtest.png", dpi=150)
        print(f"\n  Saved {OUT_DIR / 'rest_of_season_backtest.csv'} and the chart {OUT_DIR / 'rest_of_season_backtest.png'}")
    except Exception as e:
        print(f"\n  Saved the CSV; chart skipped ({e})")


if __name__ == "__main__":
    main()

    