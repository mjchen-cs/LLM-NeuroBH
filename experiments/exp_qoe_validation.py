"""Validates the session QoE metrics used in the paper against human ratings of two public
subjective streaming databases (no new subjective test):
  * LIVE-NFLX-II (Bampis et al.): 420 streamed sessions, retrospective z-scored MOS,
    per-frame VMAF, encoding height/bitrate per segment and the exact rebuffering timeline.
  * Waterloo SQoE-III (Duanmu et al.): 450 sessions, MOS 0-100, per-chunk (2 s) VMAF,
    bitrate, resolution and rebuffering.
Metrics (all WITHOUT fitting any weight to the ratings):
  QoE (Eq. 2)  : per-chunk  alpha*VMAF - eps*|dVMAF| - beta*stall  with the default spec weights
                 (alpha=1, eps=1, beta=50 per stall second; start-up delay excluded as in the paper)
  P.1203       : ITU-T P.1203 mode 0 MOS (reference implementation), PC, 1080p display
  mean VMAF    : quality only
  QoE_lin      : Pensieve's bitrate-based QoE (Mbps - 4.3*stall_s - |dMbps|), per chunk
Correlation: SROCC, KRCC and PLCC after a 4-parameter logistic mapping (VQEG practice).
Output: results_tmm/qoe_validation.csv"""
import csv, json, os, sys
import numpy as np
from scipy import stats, optimize
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging
from itu_p1203 import P1203Standalone
logging.getLogger("itu_p1203").setLevel(logging.ERROR)

ALPHA, EPS, BETA = 1.0, 1.0, 50.0
ROOT = sys.argv[1] if len(sys.argv) > 1 else "../qoeval"


def p1203(segs, stalls, fps):
    I13 = [{"bitrate": max(s["kbps"], 1.0), "codec": "h264", "duration": s["dur"], "fps": fps,
            "resolution": f"{int(round(s['h'] * 16 / 9 / 2)) * 2}x{s['h']}", "start": s["start"]} for s in segs]
    rep = {"I11": {"segments": [], "streamId": 1}, "I13": {"segments": I13, "streamId": 1},
           "I23": {"stalling": [[float(t), float(d)] for t, d in stalls if d > 0], "streamId": 1},
           "IGen": {"device": "pc", "displaySize": "1920x1080", "viewingDistance": "150cm"}}
    return float(P1203Standalone(rep).calculate_complete()["O46"])


def session_scores(segs, stalls_mid, startup, fps):
    """segs: list of dict(vmaf, kbps, h, dur, start); stalls_mid: stall seconds before each segment
    (index-aligned, startup excluded)."""
    v = np.array([s["vmaf"] for s in segs]); br = np.array([s["kbps"] for s in segs]) / 1000
    st = np.asarray(stalls_mid, float)
    q = ALPHA * v - EPS * np.r_[0, np.abs(np.diff(v))] - BETA * st
    lin = br - 4.3 * st - np.r_[0, np.abs(np.diff(br))]
    stalls = ([[0.0, startup]] if startup > 0 else []) + [[segs[i]["start"], st[i]] for i in range(len(segs)) if st[i] > 0]
    return dict(qoe=q.mean(), p1203=p1203(segs, stalls, fps), vmaf=v.mean(), qoe_lin=lin.mean(),
                stall=-(st.sum() + startup))


def load_nflx2():
    out = []
    for r in json.load(open(f"{ROOT}/live_nflx2/nflx2_segments.json")):
        t = 0.0; segs = []
        for s in r["segs"]:
            segs.append(dict(vmaf=s["vmaf"], kbps=s["kbps"], h=s["h"], dur=s["dur"], start=t)); t += s["dur"]
        runs = r["stall_runs"]
        startup = sum(d for p, d in runs if p <= 1e-6)
        mid = np.zeros(len(segs))
        for p, d in runs:
            if p <= 1e-6: continue
            k = max(i for i, s in enumerate(segs) if s["start"] <= p + 1e-6); mid[k] += d
        out.append((r["mos"], segs, mid, startup, r["fps"]))
    return out


def load_sqoe3():
    out = []
    for row in csv.DictReader(open(f"{ROOT}/sqoe3_raw/data.csv")):
        rows = list(csv.DictReader(open(f"{ROOT}/sqoe3_raw/streaming_logs/{row['streaming_log']}")))
        t = 0.0; segs = []; mid = []
        for i, c in enumerate(rows):
            d = float(c["chunk_duration"])
            segs.append(dict(vmaf=float(c["vmaf"]), kbps=float(c["video_bitrate"]), h=int(c["height"]), dur=d, start=t))
            mid.append(0.0 if i == 0 else float(c["rebuffering_duration"])); t += d
        out.append((float(row["mos"]), segs, np.array(mid), float(rows[0]["rebuffering_duration"]), float(rows[0]["framerate"])))
    return out


def logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / abs(b4) if b4 else 1)) + b2


def plcc_fit(x, y):
    x = np.asarray(x); y = np.asarray(y)
    try:
        p, _ = optimize.curve_fit(logistic4, x, y, p0=[y.max(), y.min(), np.median(x), x.std() + 1e-6], maxfev=20000)
        return stats.pearsonr(logistic4(x, *p), y)[0]
    except Exception:
        return abs(stats.pearsonr(x, y)[0])


def main():
    rows = []
    for name, data in [("LIVE-NFLX-II", load_nflx2()), ("Waterloo SQoE-III", load_sqoe3())]:
        mos = np.array([d[0] for d in data])
        sc = [session_scores(d[1], d[2], d[3], d[4]) for d in data]
        print(f"{name}: {len(data)} sessions")
        for m in ["qoe", "p1203", "vmaf", "qoe_lin", "stall"]:
            x = np.array([s[m] for s in sc])
            r = dict(dataset=name, n=len(data), metric=m, srocc=stats.spearmanr(x, mos)[0],
                     krcc=stats.kendalltau(x, mos)[0], plcc=plcc_fit(x, mos))
            rows.append(r); print(f"  {m:8s} SROCC={r['srocc']:.3f} KRCC={r['krcc']:.3f} PLCC={r['plcc']:.3f}")
    os.makedirs("results_tmm", exist_ok=True)
    with open("results_tmm/qoe_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
