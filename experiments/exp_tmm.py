"""TMM revision: multi-video trace-driven comparison.
Videos (data/videos_multi): Envivo-Dash3 (49 chunks), Big Buck Bunny, Tears of Steel, Meridian and a
YouTube-UGC feed (75 chunks each), with the real per-chunk sizes of our DASH encodes (same 6-level ladder,
4 s chunks) and the measured libvmaf scores (vmaf.csv; Envivo uses the rate-quality model).
Every session is scored with the DEFAULT spec (QoE of Eq. 2) and with ITU-T P.1203 (mode 0).
Output: results_tmm/tmm_<dataset>.csv  (one row per policy x session)"""
import argparse, csv, os, sys, time
import numpy as np
from multiprocessing import Pool
from common import load_cfg, traces_for, C
from neurobh.video import get_videos
from neurobh.env import StreamingEnv
from neurobh.policies import (BBA, BOLA, FESTIVE, Dynamic, RobustMPC, SODA, NeuroBHPolicy, Comyco,
                              run_episode)
from neurobh.predictor import make as make_pred
from neurobh.metrics import session_metrics, sample_departures
from neurobh.spec import default_spec, ServiceSpec
from neurobh.agent import Agent
from neurobh.p1203 import session_mos

SMOOTH = "ALWAYS switch <= 0 WHEN buffer < 16 AND pred_bw < 1500"
SODA_PARAMS = dict(target=30.0, w_buf=0.05, w_switch=0.005)
OUT = "results_tmm"
TAG = ""   # set by --tag: checkpoints ckpt/{neurobh,pensieve,comyco}<tag>.pt, results in results_tmm<tag>/
NAMES = ["BBA", "BOLA", "FESTIVE", "Dynamic", "RobustMPC", "SODA", "Pensieve", "Comyco",
         "NeuroBH", "NeuroBH+S"]


def ck(name, default):
    return f"ckpt/{name}{TAG}.pt" if TAG else default


def make_policy(name, cfg, spec):
    if name == "BBA": return BBA(), "chunk", 60.0, spec
    if name == "BOLA": return BOLA(), "chunk", 60.0, spec
    if name == "FESTIVE": return FESTIVE(), "chunk", 60.0, spec
    if name == "Dynamic": return Dynamic(), "chunk", 60.0, spec
    if name == "RobustMPC": return RobustMPC(spec), "chunk", 60.0, spec
    if name == "SODA": return SODA(**SODA_PARAMS), "chunk", 60.0, spec
    if name == "Pensieve": return NeuroBHPolicy(Agent.load(ck("pensieve", cfg["ckpt"]["pensieve"])), spec, use_shield=False), "chunk", 60.0, spec
    if name == "Comyco": return Comyco(ck("comyco", "ckpt/comyco.pt"), spec), "chunk", 60.0, spec
    if name == "NeuroBH": return NeuroBHPolicy(Agent.load(ck("neurobh", cfg["ckpt"]["neurobh"])), spec), "stable", None, spec
    if name == "NeuroBH+soft":
        sp = ServiceSpec(priorities={**spec.priorities, "smoothness": 5}).compile()
        return NeuroBHPolicy(Agent.load(ck("neurobh", cfg["ckpt"]["neurobh"])), sp), "stable", None, sp
    if name == "NeuroBH+S":
        sp = ServiceSpec(priorities=dict(spec.priorities), constraint_texts=[SMOOTH]).compile()
        return NeuroBHPolicy(Agent.load(ck("neurobh", cfg["ckpt"]["neurobh"])), sp), "stable", None, sp
    raise ValueError(name)


def switch_rate(log):
    return float(np.mean([log[i]["level"] != log[i - 1]["level"] for i in range(1, len(log))]))


def job(args):
    global TAG
    ds, name, plan, TAG = args
    import torch; torch.set_num_threads(1)
    cfg = load_cfg(); base = default_spec()
    vids = get_videos("data/videos_multi")
    traces = traces_for(cfg, ds)
    pol, meas, fmb, run_spec = make_policy(name, cfg, base)
    pred = make_pred("gru", path=cfg["ckpt"]["predictor"]) if meas == "stable" else \
        make_pred("robust" if name == "RobustMPC" else "harmonic")
    env = StreamingEnv(traces, vids, measure=meas, predictor=pred, seed=1, fixed_max_buffer=fmb)
    rows = []
    for k, (ti, vi, st, dep) in enumerate(plan):
        log = run_episode(env, pol, run_spec, int(ti), int(vi), int(st))
        m = session_metrics(log, base, departure=dep)
        rows.append({"dataset": ds, "policy": name, "session": k, "video": vids[vi].name,
                     "qoe": m["qoe"], "vmaf": m["vmaf"], "bitrate": m["bitrate"], "rebuf_ratio": m["rebuf_ratio"],
                     "stall_s": m["stall_s"], "startup_s": m["startup_s"], "smooth": m["smooth"],
                     "switch_rate": switch_rate(log), "buffer": m["buffer"], "data_MB": m["data_MB"],
                     "waste_MB": m["waste_MB"], "intervention_rate": m["intervention_rate"],
                     "mos": session_mos(log)})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-video", type=int, default=50)
    ap.add_argument("--datasets", default="slow,medium,fast"); ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--policies", default=",".join(NAMES))
    ap.add_argument("--tag", default="", help="e.g. _v2: use ckpt/*_v2.pt and write results_tmm_v2/")
    a = ap.parse_args()
    cfg = load_cfg(); os.makedirs(OUT + a.tag, exist_ok=True)
    vids = get_videos("data/videos_multi"); print("videos:", [(v.name, v.n_chunks) for v in vids])
    rng = np.random.default_rng(2026)
    jobs = []
    for ds in a.datasets.split(","):
        n_tr = len(traces_for(cfg, ds)); n = a.per_video * len(vids)
        plan = list(zip(rng.integers(n_tr, size=n), np.repeat(np.arange(len(vids)), a.per_video),
                        rng.integers(0, 10 ** 6, size=n), sample_departures(n, rng)))
        jobs += [(ds, p, plan, a.tag) for p in a.policies.split(",")]
    t0 = time.time()
    with Pool(a.procs) as pool:
        for rows in pool.imap_unordered(job, jobs):
            ds, p = rows[0]["dataset"], rows[0]["policy"]
            out = f"{OUT}{a.tag}/tmm_{ds}.csv"; new = not os.path.exists(out)
            with open(out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                if new: w.writeheader()
                w.writerows(rows)
            q = np.mean([r["qoe"] for r in rows]); mos = np.mean([r["mos"] for r in rows])
            print(f"[{time.time()-t0:6.0f}s] {ds:6s} {p:10s} QoE={q:6.2f} MOS={mos:.3f} "
                  f"switch={np.mean([r['switch_rate'] for r in rows]):.3f} buf={np.mean([r['buffer'] for r in rows]):5.1f} "
                  f"waste={np.mean([r['waste_MB'] for r in rows]):.2f}", flush=True)


if __name__ == "__main__":
    main()
