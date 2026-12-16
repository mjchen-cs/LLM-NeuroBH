"""Testbed results per video (TMM revision): BBB/ToS (original runs) + UGC feed and Meridian.
Per-chunk VMAF is the MEASURED libvmaf score of the played segment (data/videos_multi/<video>/vmaf.csv).
VMAF-QoE follows Eq. (2) with the default weights (alpha=1, eps=1, beta=50 per stall second), as in
plot_testbed.py; P.1203 (mode 0) uses the delivered segment bitrates/resolutions, the start-up delay and
the total stall time (the player logs only the total, which is placed at the chunk with the lowest buffer).
Output: results_tmm/rw_content_sessions.csv, results_tmm/rw_content_summary.csv"""
import os, sys, csv, logging
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from itu_p1203 import P1203Standalone
logging.getLogger("itu_p1203").setLevel(logging.ERROR)
NAMES = {"neurobh": "NeuroBH", "pensieve": "Pensieve", "bba": "BBA", "bola": "BOLA", "festive": "FESTIVE",
         "dynamic": "Dynamic", "robustmpc": "RobustMPC"}
H = [240, 360, 480, 720, 1080, 1080]; W = {240: 426, 360: 640, 480: 854, 720: 1280, 1080: 1920}
SETS = [("emu-4g", "bbb"), ("emu-4g", "ugc"), ("emu-4g", "meridian"),
        ("emu-oboe", "tos"), ("emu-oboe", "ugc"), ("emu-oboe", "meridian")]


def load_vmaf(v):
    t = pd.read_csv(f"data/videos_multi/{v}/vmaf.csv")
    return {(int(r.chunk), int(r.level)): float(r.vmaf) for r in t.itertuples()}


def mos(x, startup, stall):
    segs = [{"bitrate": max(b * 8 / 4 / 1000, 1.0), "codec": "h264", "duration": 4.0, "fps": 24.0,
             "resolution": f"{W[H[l]]}x{H[l]}", "start": 4.0 * i} for i, (b, l) in enumerate(zip(x.bytes, x.level))]
    st = ([[0.0, startup]] if startup > 0 else [])
    if stall > 0:
        st.append([4.0 * int(np.argmin(x.buffer.to_numpy())), stall])
    rep = {"I11": {"segments": [], "streamId": 1}, "I13": {"segments": segs, "streamId": 1},
           "I23": {"stalling": st, "streamId": 1}, "IGen": {"device": "pc", "displaySize": "1920x1080"}}
    return float(P1203Standalone(rep).calculate_complete()["O46"])


def main():
    d = pd.read_csv("data/realworld.csv"); c = pd.read_csv("data/realworld_chunks.csv")
    rows = []
    for net, vid in SETS:
        vm = load_vmaf(vid)
        ds = d[(d.network == net) & (d.video == vid) & d.policy.isin(NAMES)]
        for r in ds.itertuples():
            x = c[c.session == r.session].sort_values("time")
            x = x[x.chunk >= 1]
            if len(x) < 5: continue
            lv = x.level.to_numpy(int); ch = x.chunk.to_numpy(int) - 1
            v = np.array([vm.get((int(k), int(l)), np.nan) for k, l in zip(ch, lv)]); v = v[~np.isnan(v)]
            stall = r.rebuf_ratio / max(1 - r.rebuf_ratio, 1e-6) * 180
            sm = float(np.abs(np.diff(v)).mean())
            k = int(np.ceil(x.buffer.iloc[-1] / 4))
            unpl = float(x.bytes.to_numpy()[-k:].sum() / 1e6) if k > 0 else 0.0
            rows.append(dict(network=net, video=vid, policy=NAMES[r.policy], session=r.session,
                             qoe=v.mean() - sm - 50 * stall / len(v), vmaf=v.mean(), stall_s=stall,
                             switch_rate=float(np.mean(np.diff(lv) != 0)), buffer=x.buffer.mean(),
                             unplayed_MB=unpl, mos=mos(x, float(r.startup_s), stall)))
    s = pd.DataFrame(rows); os.makedirs("results_tmm", exist_ok=True)
    s.to_csv("results_tmm/rw_content_sessions.csv", index=False)
    g = s.groupby(["network", "video", "policy"]).agg(n=("qoe", "size"), qoe=("qoe", "mean"), mos=("mos", "mean"),
        vmaf=("vmaf", "mean"), stall_s=("stall_s", "mean"), buffer=("buffer", "mean"), unplayed_MB=("unplayed_MB", "mean"),
        switch_rate=("switch_rate", "mean"))
    g.to_csv("results_tmm/rw_content_summary.csv"); print(g.round(2).to_string())


if __name__ == "__main__":
    main()
