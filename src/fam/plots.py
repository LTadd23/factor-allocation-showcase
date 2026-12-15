import matplotlib.pyplot as plt

from fam.universe import ASSETS

COLORS = {"KR": "#2ca02c", "TAA": "#d62728", "Bench": "#7f7f7f"}
PALETTE = {"R1000": "#1f77b4", "R2000": "#4a90d9", "REIT": "#9467bd", "EM": "#17becf",
           "AGG": "#2ca02c", "HYLD": "#bcbd22", "TIPS": "#7fbf7b", "GOLD": "#d4a017",
           "DJAIG": "#ff7f0e", "RF": "#7f7f7f"}
PAPER_WINDOW = ("2011-12-01", "2016-09-30")


def wealth_plot(ax, curves, title, start=None):
    # curves = {label: daily wealth}; every curve is rebased to 1 at start
    for label, w in curves.items():
        if start is not None:
            w = w.loc[start:] / w.loc[start:].iloc[0]
        tag = label.split()[0]
        ax.plot(w.index, w.values, label=label, color=COLORS.get(tag), lw=2.2 if tag == "KR" else 1.4)
    ax.axvspan(*PAPER_WINDOW, color="lightyellow", alpha=0.5, label="Paper window", zorder=0)
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Cumulative wealth (start = 1)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.3)


def weights_plot(ax, weights, title):
    cols = [a for a in ASSETS if a in weights.columns]
    ax.stackplot(weights.index, [weights[a].values * 100 for a in cols], labels=cols,
                 colors=[PALETTE[a] for a in cols], alpha=0.85)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Weight (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3, axis="y")


def lines_plot(ax, x, series, title, xlabel, logx=False, ref=None):
    # series = {label: values on x}; ref = (label, level) draws a horizontal reference line
    for label, y in series.items():
        ax.plot(x, y, "o-", lw=2, color=COLORS.get(label), label=label)
    if ref is not None:
        ax.axhline(ref[1], ls="--", lw=1.2, color=COLORS.get(ref[0], "k"), label=ref[0])
    if logx:
        ax.set_xscale("log")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, which="both")
