"""Trains the Comyco baseline by imitation learning from OracleMPC (behaviour cloning
followed by DAgger rounds in which the student drives and the expert labels)."""
import argparse, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load_cfg, traces_for, videos_for, C
from neurobh.env import StreamingEnv
from neurobh.policies import OracleMPC, D0
from neurobh.predictor import make as make_pred
from neurobh.spec import default_spec
from neurobh.agent import Trunk


def collect(env, expert, spec, n_ep, student=None, beta=1.0, rng=None):
    X, Y = [], []
    for _ in range(n_ep):
        s = env.reset(spec); expert.reset(); done = False
        while not done:
            obs = env.observe(s, spec); a_exp = expert.act(env, s)[0]
            X.append(obs); Y.append(a_exp)
            if student is None or rng.random() < beta:
                a = a_exp
            else:
                with torch.no_grad():
                    a = int(student[1](student[0](torch.as_tensor(obs).unsqueeze(0))).argmax())
            s, _, done, _ = env.step(a, D0)
    return X, Y


def fit(trunk, head, X, Y, epochs=8):
    opt = torch.optim.Adam(list(trunk.parameters()) + list(head.parameters()), lr=1e-3)
    X = torch.as_tensor(np.asarray(X)); Y = torch.as_tensor(np.asarray(Y, dtype=np.int64))
    for ep in range(epochs):
        perm = torch.randperm(len(X)); tot = 0.0
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(head(trunk(X[b])), Y[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
        acc = float((head(trunk(X)).argmax(1) == Y).float().mean())
    return tot / len(X), acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--out", default="ckpt/comyco.pt")
    ap.add_argument("--videos", default=None, help="as in neurobh.train, e.g. data/videos_multi/bbb,data/videos_multi/tos,syn:5")
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    cfg = load_cfg(); spec = default_spec()
    from neurobh.video import load_video_list
    vids = load_video_list(a.videos) if a.videos else videos_for(cfg, "train")
    env = StreamingEnv(traces_for(cfg, "train"), vids, measure="chunk",
                       predictor=make_pred("harmonic"), seed=7, fixed_max_buffer=60.0)
    expert = OracleMPC(spec)
    K = env.K; trunk, head = Trunk(K), nn.Linear(128, K)
    t0 = time.time()
    X, Y = collect(env, expert, spec, a.episodes)
    print(f"[comyco] BC data {len(X)} samples ({time.time()-t0:.0f}s)", flush=True)
    print("[comyco] BC loss/acc", fit(trunk, head, X, Y), flush=True)
    for r in range(a.rounds):
        beta = 0.5 ** (r + 1)
        Xn, Yn = collect(env, expert, spec, a.episodes // 2, (trunk, head), beta, rng)
        X += Xn; Y += Yn
        print(f"[comyco] DAgger round {r+1}: {len(X)} samples, loss/acc", fit(trunk, head, X, Y), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({"K": K, "trunk": trunk.state_dict(), "head": head.state_dict()}, a.out)
    print("[comyco] saved", a.out, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
