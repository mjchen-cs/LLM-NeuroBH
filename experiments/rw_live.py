"""Low-latency live testbed results (TMM revision).

Input : data/realworld_live.csv  (one row per session, written by deploy/abr_server.py for player.html?live=1)
Output: results_tmm/rw_live_summary.csv and LaTeX rows for the paper table.
QoE   : Eq. (2) with the default weights on the MEASURED per-segment VMAF of the played segments
        (sizes.json next to the manifest; the pseudo-live source loops the video), i.e. mean VMAF - mean |dVMAF|
        - 50 * stall seconds per segment.  Latency statistics are sampled by the player every 0.5 s of playback
        (dash.js getCurrentLiveLatency); latency_ok = share of samples <= bound (default 4 s); rate_adj = share of
        time the playback rate was changed by live catch-up.
Usage : python experiments/rw_live.py [--report data/realworld_live.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAMES = {"neurobh": "NeuroBH", "llm-neurobh": "LLM-NeuroBH", "l2a": "L2A-LL", "lolp": "LoL+",
         "dashjs-default": "dash.js Dynamic"}
COLS = [("qoe_vmaf", "QoE", 2), ("vmaf", "VMAF", 1), ("stall_s", "stall (s)", 2), ("stall_count", "#stalls", 1),
        ("latency_mean", "latency (s)", 2), ("latency_p95", "p95 lat. (s)", 2), ("latency_ok", "lat.<=bound", 3),
        ("rate_adj_frac", "rate adj.", 2), ("bitrate_mbps", "Mbps", 2)]


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="data/realworld_live.csv")
    ap.add_argument("--out", default="results_tmm/rw_live_summary.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.report)
    d = d[d.policy.isin(NAMES)].copy()
    for c, _, _ in COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    rows = []
    for (net, vid, pol), g in d.groupby(["network", "video", "policy"]):
        r = {"network": net, "video": vid, "policy": NAMES[pol], "n": len(g)}
        for c, _, _ in COLS:
            r[c] = g[c].mean(); r[c + "_ci"] = ci(g[c])
        rows.append(r)
    s = pd.DataFrame(rows)
    order = {v: i for i, v in enumerate(NAMES.values())}
    s = s.sort_values(["network", "video", "policy"], key=lambda col: col.map(order) if col.name == "policy" else col)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    s.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(s[["network", "video", "policy", "n"] + [c for c, _, _ in COLS]].round(3).to_string(index=False))
    print("\n% LaTeX rows: network & policy & QoE & stall (s) & latency (s) & p95 & lat<=bound (%) & rate adj. (%)")
    for (net, vid), g in s.groupby(["network", "video"], sort=False):
        best = g.qoe_vmaf.max()
        for r in g.itertuples():
            q = f"{r.qoe_vmaf:.2f}" if r.qoe_vmaf < best else f"\\textbf{{{r.qoe_vmaf:.2f}}}"
            print(f"{net}/{vid} & {r.policy} & {q} & {r.stall_s:.2f} & {r.latency_mean:.2f} & {r.latency_p95:.2f} & "
                  f"{100 * r.latency_ok:.1f} & {100 * r.rate_adj_frac:.1f} \\\\")


if __name__ == "__main__":
    sys.exit(main())
