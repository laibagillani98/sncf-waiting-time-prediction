"""Draw the README figure from results/leaderboard.csv.

    python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, ACCENT, TEAL = "#12263A", "#6B7785", "#B23A16", "#1D7874"
FIRST_PLACE = 0.5914        # public score of the leader when the last file was uploaded


def leaderboard_journey():
    lb = pd.read_csv(ROOT / "results" / "leaderboard.csv")
    lb = lb[lb["model"] != "Gradient boosting (MAE) on the plain row"].reset_index(drop=True)
    y = range(len(lb))[::-1]

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(lb["public_mae"], y, color=MUTED, lw=1.2, zorder=1)
    colors = [MUTED] + [TEAL] * (len(lb) - 2) + [ACCENT]
    ax.scatter(lb["public_mae"], y, s=120, color=colors, zorder=2)
    for yi, row in zip(y, lb.itertuples()):
        ax.annotate(f"{row.public_mae:.4f}  ·  rank {row.rank}", (row.public_mae, yi), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.axvline(FIRST_PLACE, color=MUTED, ls="--", lw=1)
    ax.text(FIRST_PLACE + 0.0012, len(lb) - 0.42, "1st place on the board", color=MUTED, fontsize=9.5, va="center")

    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r.step}\n{r.model}" for r in lb.itertuples()], fontsize=10)
    ax.set_ylim(-0.6, len(lb) - 0.2)
    ax.set_xlim(0.585, 0.70)
    ax.set_xlabel("Public leaderboard score: mean absolute error in minutes (lower is better)")
    ax.set_title("From rank 213 to rank 4 on the public leaderboard", loc="left", fontsize=14, fontweight="bold",
                 color=INK, pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E5E1D8", lw=0.8)
    ax.set_axisbelow(True)
    out = ROOT / "assets" / "leaderboard_journey.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("written", leaderboard_journey())
