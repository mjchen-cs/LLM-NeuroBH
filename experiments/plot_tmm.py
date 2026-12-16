"""Figures for the TMM revision from results_tmm/ (multi-video run)."""
import os, sys
import numpy as np, pandas as pd
sys.argv = sys.argv[:1]
from plot_all import plt, ci95, style, STYLE, order
STYLE["Comyco"] = ("#4a9fb5", "<"); STYLE["NeuroBH+S"] = ("#eb6834", "*")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIGDIR", os.path.join(HERE, "..", "figs"))
TAG = os.environ.get("TAG", "")
os.chdir(os.path.join(HERE, ".."))


def fig_abr():
    for ds in ["slow", "medium", "fast"]:
        df = pd.read_csv(f"results_tmm{TAG}/tmm_{ds}.csv")
        g = df.groupby("policy").mean(numeric_only=True)
        e = df.groupby("policy")[g.columns.tolist()].agg(ci95)
        fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.75))
        eb = dict(fmt="none", elinewidth=0.7, capsize=1.5, zorder=2)
        pref = ["BBA", "BOLA", "FESTIVE", "Dynamic", "RobustMPC", "SODA", "Pensieve", "Comyco", "NeuroBH", "NeuroBH+S"]
        for pol in [p for p in pref if p in g.index]:
            c, m = style(pol); r = g.loc[pol]; er = e.loc[pol]
            pts = [(r.buffer, r.qoe, er.buffer, er.qoe), (r.rebuf_ratio * 100, r.bitrate / 1000, er.rebuf_ratio * 100, er.bitrate / 1000),
                   (r.switch_rate, r.bitrate / 1000, er.switch_rate, er.bitrate / 1000), (r.waste_MB, r.mos, er.waste_MB, er.mos)]
            for k, (x, y, ex, ey) in enumerate(pts):
                ax[k].errorbar(x, y, xerr=ex, yerr=ey, ecolor=c, **eb)
                ax[k].scatter(x, y, color=c, marker=m, s=40 if m == "*" else 28, edgecolor="white", linewidth=0.6, zorder=3,
                              label=pol if k == 0 else None)
        ax[0].set_xlabel("Avg. buffer (s)"); ax[0].set_ylabel("QoE (VMAF-based)")
        ax[1].set_xlabel("Stall ratio (%)"); ax[1].set_ylabel("Avg. bitrate (Mbps)")
        ax[2].set_xlabel("Switch rate"); ax[2].set_ylabel("Avg. bitrate (Mbps)")
        ax[3].set_xlabel("Wasted data (MB)"); ax[3].set_ylabel("P.1203 MOS")
        for k, a in enumerate(ax):
            a.set_title(f"({'abcd'[k]})", loc="left", fontsize=7.5)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=len(l), loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False, handletextpad=0.2,
                   columnspacing=0.9)
        fig.tight_layout(w_pad=0.6)
        p = f"{OUT}/fig_abr_{ds}.pdf"; fig.savefig(p); plt.close(fig); print("figure ->", p)


if __name__ == "__main__":
    fig_abr()
