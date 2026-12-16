# LLM-NeuroBH

Code and data for the paper

> **LLM-NeuroBH: Intent-Driven, QoE-Aware Adaptive Video Streaming with Verifiable Large Language Model Configuration**
> Miaojiang Chen, Wenjing Xiao, Haiqiang Chen, Min Chen, Athanasios V. Vasilakos, Houbing Herbert Song
> Submitted to *IEEE Transactions on Multimedia*.

LLM-NeuroBH turns a natural-language service intent (e.g. *"live-commerce stream, keep latency under 10 s and avoid stalls"*) into a verified service specification and executes it with a neurosymbolic ABR policy:

1. **LLM intent service.** An LLM compiles the intent into a `ServiceSpec`: QoE priorities plus hard constraints in a small DSL (`ALWAYS <atoms> [WHEN <atoms>]`).
2. **Verifier with repair loop.** A five-stage verifier checks the spec: schema, syntax, ranges, consistency (Z3) and worst-case realizability. Violations are fed back to the LLM for repair.
3. **Spec-conditioned PPO policy with a neurosymbolic shield.** The shield enforces the verified constraints under a worst-case bandwidth bound (η).

The LLMs are used through **free OpenAI-compatible APIs**. They are not trained or fine-tuned. Only the PPO policy and the GRU bandwidth predictor are trained.

The repository contains:

- **Simulation experiments**: RQ1–RQ3, RQ5, the ablations, and the η-sensitivity and smoothness experiments. RQ1 uses five videos (Envivo-Dash3, Big Buck Bunny, Tears of Steel, Meridian, a YouTube-UGC feed) with measured per-chunk VMAF, nine baselines including SODA and Comyco, and ITU-T P.1203 MOS.
- **QoE metric validation** against two public subjective databases (LIVE-NFLX-II, Waterloo SQoE-III).
- **Real-world testbed**: RQ4. A Jetson media server, a dash.js player in Chrome and an ABR decision service, for video on demand and for low-latency live streaming (LL-DASH with CMAF chunks, compared with L2A-LL and LoL+). See [`deploy/README_realworld.md`](deploy/README_realworld.md).

---

## Repository layout

```
.
├── neurobh/                    core package
│   ├── config.py               bitrate ladder, priority→weight mapping, network profiles (η from results/eta.json)
│   ├── env.py                  trace-driven streaming simulator (buffer dynamics, QoE, wasted data)
│   ├── traces.py / video.py    trace loading (folder or .zip), video sizes and rate-quality model
│   ├── predictor.py            bandwidth predictors: sliding window / harmonic / EWMA / GRU-hybrid
│   ├── dsl.py                  constraint DSL: ALWAYS <atoms> [WHEN <atoms>]
│   ├── spec.py                 ServiceSpec (the service specification produced by the LLM)
│   ├── verifier.py             five-stage verifier: schema / syntax / range / consistency (Z3) / worst-case realizability
│   ├── shield.py               neurosymbolic shield ψ = if P0(s,Θ(s)) ⊆ ξ then Θ(s) else Γ(s)
│   ├── agent.py / train.py     spec-conditioned PPO (adaptive KL) with projection term; training entry point
│   ├── policies.py             NeuroBH, BBA, BOLA, FESTIVE, DYNAMIC, RobustMPC, Pensieve, LLM-ABR
│   ├── metrics.py              QoE, objective, constraint-violation rate, wasted data
│   └── llm/                    client.py (API, cache, rate limit), prompts.py, intent_service.py (verifier-in-the-loop repair),
│                               benchmark.py (bilingual Chinese/English intent benchmark), mock.py (offline pipeline test only)
├── experiments/                simulation experiments and plotting scripts
├── deploy/                     real-world testbed: media server, ABR decision service, player page, dash.js rule
├── tools/                      Puffer conversion, DASH encoding, testbed session automation, tc-based shaping
├── configs/exp.yaml            data paths, checkpoints, number of sessions, LLMs used
├── configs/llm.yaml            LLM endpoint configuration
├── data/                       traces/*.zip, videos/, intents.jsonl, llm_cache.jsonl, testbed logs
├── ckpt/                       trained models used in the paper
└── results/                    experiment results used in the paper (csv / tex)
```

---

## 1. Installation

```bash
conda create -n neurobh python=3.10 -y
conda activate neurobh
pip install -r requirements.txt
```

`requirements.txt` installs the ITU-T P.1203 reference implementation from GitHub (`itu-p1203`); it is used for the MOS columns of the TMM experiments.

- For GPU training, install the PyTorch build that matches your CUDA version (see pytorch.org). The paper used an RTX 5090 with CUDA 12.8. Everything also runs on CPU, only slower.
- The real-world testbed additionally needs ffmpeg, Google Chrome and a Linux media server. See [`deploy/README_realworld.md`](deploy/README_realworld.md).

---

## 2. LLM endpoints and API keys

Copy `.env.example` to `.env` and fill in your own keys. `.env` is git-ignored, so **never commit it**.

```
ZHIPU_API_KEY=...
SILICONFLOW_API_KEY=...
```

Environment variables that are already set take precedence over `.env`.

The four free models compared in the paper (`llm_models` in `configs/exp.yaml`):

| Name in `configs/llm.yaml` | Provider | Key variable | Used for |
|---|---|---|---|
| `glm-4-flash` | Zhipu BigModel (open.bigmodel.cn) | `ZHIPU_API_KEY` | main model (RQ3, testbed) |
| `qwen2.5-7b` | SiliconFlow (siliconflow.cn) | `SILICONFLOW_API_KEY` | model comparison (RQ2) |
| `glm-4-9b-0414` | SiliconFlow | `SILICONFLOW_API_KEY` | model comparison (RQ2) |
| `qwen3-8b` | SiliconFlow (thinking disabled) | `SILICONFLOW_API_KEY` | model comparison (RQ2) |

Notes:

- `configs/llm.yaml` also defines OpenRouter, Groq and a local Ollama model (`qwen2.5-7b-local`). Model names and free quotas change over time, so check the provider console.
- **Reproducing without API keys.** Every LLM reply used in the paper is cached in `data/llm_cache.jsonl`, keyed by a hash of the request. Re-running the experiments hits the cache, so the LLM results can be reproduced without an API key and without spending quota.

Check that a key works:

```bash
python -c "from neurobh.llm.client import load_clients; c=load_clients('configs/llm.yaml',['glm-4-flash']); print(c['glm-4-flash'].chat([{'role':'user','content':'hi'}]))"
```

---

## 3. Data

### Traces

Traces live in `data/traces/`. They use the Pensieve format: one file per trace, and each line is `<time_s> <bandwidth_Mbps>`. The code reads `.zip` archives directly.

| File | Content | Use |
|---|---|---|
| `train.zip` | Pensieve FCC+HSDPA training set (127 traces) plus 70% of Oboe and Lumos5G 4G/5G | training |
| `hsdpa.zip`, `fcc.zip` | HSDPA test set (142), FCC test set (290) | test: slow |
| `oboe.zip`, `lumos4g.zip` | Oboe (129), Lumos5G-4G (53), held-out 30% | test: medium |
| `5g.zip` | Lumos5G-5G (37), held-out 30% | test: fast |
| `puffer.zip` *(not included)* | 3,000 sessions converted from 3 days of Puffer data | training |

`puffer.zip` (about 40 MB) is not included. It is only needed to retrain the policy from scratch; training runs without it, using `train.zip` only. To build it, put the raw Puffer `video_sent` and `video_acked` CSV files in `data/puffer_raw/` and run:

```bash
python tools/convert_puffer.py --raw data/puffer_raw --out data/traces/puffer.zip --max-sessions 3000
```

### Videos

Each simulated video lives in `data/videos/{train,test}/<name>/` (training and the original RQ1 run) or in `data/videos_multi/<name>/` (the five test videos of the TMM experiments: `envivo`, `bbb`, `tos`, `meridian`, `ugc`). It needs the files `video_size_0 … video_size_5` (Pensieve format) and can optionally have a `vmaf.csv` file with columns `chunk,level,vmaf`. Without `vmaf.csv`, the logarithmic rate-quality model of the paper is used. The `vmaf.csv` files in `data/videos_multi/` are libvmaf (v0.6.1) scores of our own DASH encodes (`tools/encode_dash.py --vmaf`); the videos themselves are not redistributed.

### Intents

`data/intents.jsonl` holds the benchmark of 155 bilingual (Chinese/English) intents with ground-truth specs. Regenerate it with `python -m neurobh.llm.benchmark`.

### Synthetic fallback

If a data folder is missing, the code falls back to synthetic traces and puts a "SMOKE TEST - NOT REAL DATA" watermark on the figures. Such results must not be reported.

---

## 4. Running the simulation experiments

Run all commands from the repository root. The trained checkpoints and all results used in the paper are included, so you can go directly to step (8) to regenerate the figures, or re-run any single step.

```bash
# (1) Bandwidth predictor and η (run first; η is written to results/eta.json and read by later steps)
python experiments/exp_predictor.py --epochs 10

# (2) Train the four policies (can run in parallel; about 2.8 h each on an RTX 5090)
python -m neurobh.train --steps 2000000 --out ckpt/neurobh.pt
python -m neurobh.train --steps 2000000 --no-shield --out ckpt/neurobh_noshield.pt
python -m neurobh.train --steps 2000000 --algo a2c --out ckpt/neurobh_a2c.pt
python -m neurobh.train --steps 2000000 --no-shield --no-buffer-action --fixed-spec --measure chunk --predictor harmonic --out ckpt/pensieve.pt

# (3) LLM spec quality and pipeline ablation (RQ2; 4 models x 4 variants; resumable)
python experiments/exp_llm.py

# (4) ABR comparison (RQ1) and the per-chunk LLM baseline
python experiments/exp_abr.py --llm-abr glm-4-flash
python experiments/exp_llm_abr.py --model glm-4-flash --sessions 10      # LLM-ABR (no delay)

# (5) End-to-end intent-driven streaming (RQ3)
python experiments/exp_e2e.py --model glm-4-flash --llm-direct

# (6) Overhead (RQ5)
python experiments/exp_overhead.py

# (7) η sensitivity and intent-driven smoothness (a few minutes each)
python experiments/exp_eta.py
python experiments/exp_smooth.py

# (8) Figures and tables
python experiments/plot_all.py
```

### TMM experiments (five videos, P.1203, QoE validation, testbed per video, low-latency live)

```bash
# Comyco baseline (imitation of an MPC oracle; writes ckpt/comyco.pt, included)
python experiments/train_comyco.py
# RQ1: NeuroBH vs. nine baselines on five videos, 500 sessions per network class, VMAF-QoE + P.1203 MOS
python experiments/exp_tmm.py --per-video 100 --procs 8          # -> results_tmm/tmm_{slow,medium,fast}.csv
python experiments/plot_tmm.py                                   # -> figs/fig_abr_{slow,medium,fast}.pdf
# Validity of the QoE measures (needs the two databases, see below)
python experiments/exp_qoe_validation.py <path to qoeval>        # -> results_tmm/qoe_validation.csv
# Testbed results per video (Table IV) and low-latency live streaming
python experiments/rw_content.py                                 # -> results_tmm/rw_content_*.csv
python experiments/rw_live.py                                    # -> results_tmm/rw_live_summary.csv
```

`exp_qoe_validation.py` expects `<root>/live_nflx2/nflx2_segments.json` (per-segment height, bitrate, VMAF and the rebuffering timeline of the 420 LIVE-NFLX-II sessions, with their MOS) and `<root>/sqoe3_raw/data.csv` plus `streaming_logs/` of Waterloo SQoE-III. Both databases must be requested from their authors and are not redistributed here.

The scripts `run_all.sh` (Linux/macOS) and `run_all.ps1` (Windows) run steps (1)–(8) in order. Steps (1)–(2) overwrite the checkpoints in `ckpt/`.

`run_smoke.sh` is a pipeline check of about 5 minutes. It uses synthetic data, the mock LLM and a few training steps. It backs up `ckpt/` and `results/` first, then overwrites them, and prints how to restore the backups when it finishes.

Figures are written to `figs/` (the `figures` key in `configs/exp.yaml`).

---

## 5. Mapping to the paper (TMM version)

| Paper | Script | Output |
|---|---|---|
| Fig. 4: NeuroBH vs. baselines on five videos (slow / medium / fast) | `exp_tmm.py` → `plot_tmm.py` | `results_tmm/tmm_*.csv` → `figs/fig_abr_*.pdf` |
| Text: validity of the QoE measures (SROCC/KRCC/PLCC) | `exp_qoe_validation.py` | `results_tmm/qoe_validation.csv` |
| Fig. 5: spec quality of the four LLMs | `exp_llm.py` → `plot_all.py` | `results/llm_runs.jsonl`, `llm_summary.csv` → `figs/fig_llm_quality.pdf` |
| Table I: ablation of the intent-to-spec pipeline | `exp_llm.py` → `plot_all.py` | `results/tab_llm_ablation.tex` |
| Fig. 6, Table II: end-to-end intent-driven streaming, intent satisfaction | `exp_e2e.py` → `plot_all.py` | `results/e2e.csv` (`any_violation`) → `figs/fig_e2e.pdf` |
| Table III: smoothness intent on weak networks (simulation + testbed) | `exp_smooth.py`, testbed | `results/smooth_summary.csv`, `results/rw_summary.csv` |
| Fig. 7: real-world testbed | testbed → `plot_testbed.py` | `data/realworld*.csv` → `results/rw_summary.csv`, `figs/fig_rw.pdf` |
| Table IV: testbed results per video (measured VMAF, P.1203) | `rw_content.py` | `results_tmm/rw_content_summary.csv` |
| Text: low-latency live streaming (L2A-LL, LoL+) | testbed (`--live`) → `rw_live.py` | `data/realworld_live*.csv` → `results_tmm/rw_live_summary.csv` |
| Text: measurement / prediction error | `rw_measurement.py`, `exp_predictor.py` | `results/tab_rw_per_network.csv`, `results/tab_prediction.csv`, `results/eta.json` |
| Text: ablation (w/o NS, A2C, Pensieve), η sensitivity | `exp_abr.py`, `exp_eta.py` | `results/abr_*.csv`, `results/eta_summary.csv` |
| Table V: runtime overhead | `exp_overhead.py` → `plot_all.py` | `results/overhead.csv`, `tab_overhead.tex` |

Error bars in Fig. 4 are 95% Student-t confidence intervals over the 500 sessions per network class. Error bars in Fig. 7 are 95% within-round (Cousineau–Morey) confidence intervals over the 6 paired testbed rounds.

---

## 6. Baselines

| Type | Baselines |
|---|---|
| Buffer-based | BBA, BOLA |
| Rate-based | FESTIVE |
| Hybrid | DYNAMIC (dash.js default rule), RobustMPC |
| Imitation learning | Comyco (MM 2019), re-implemented: behaviour cloning with DAgger from an MPC oracle that knows the future bandwidth (`experiments/train_comyco.py`) |
| Low-latency live (testbed only) | L2A-LL and LoL+, the low-latency rules built into dash.js 4.7.4, with dash.js live catch-up |
| Recent | SODA (SIGCOMM 2024), re-implemented from the paper. Its weights are grid-searched on the training traces (`python experiments/exp_abr.py --tune-soda`). To re-run only SODA and merge it into the existing results: `python experiments/exp_abr.py --policies SODA` |
| Learning-based | Pensieve (same traces and network architecture, no shield) |
| LLM-based | **LLM-ABR (direct):** the LLM picks the bitrate for every chunk, and the API latency counts as decision delay. **LLM-ABR (no delay):** the same, but the latency is ignored. **LLM-ABR (direct, intent):** the service intent is added to the prompt (RQ3). |

LLM-ABR calls the API once per chunk, so only 10 sessions per network class are run (`--llm-abr-sessions`).

To add a baseline:

1. Implement a class with `act(env, state) -> (level, delta_idx, intervened)`.
2. Register it in `policies()` in `experiments/exp_abr.py`.
3. For the testbed, also add it to `deploy/abr_server.py`.

---

## 7. Real-world testbed (RQ4)

The testbed uses four components:

- a Jetson media server (`deploy/media_server.py`) with trace-driven pacing;
- the ABR decision service (`deploy/abr_server.py`);
- a static page server for the dash.js player;
- the session automation script (`tools/run_rw_sessions.py`), which drives Chrome through Playwright.

The raw logs of the paper's runs are included (`data/realworld.csv`, `data/realworld_chunks.csv`, `data/server_log.csv`, and `data/realworld_live*.csv` for the live runs), so the testbed figure and tables can be regenerated directly:

```bash
python experiments/plot_testbed.py
python experiments/rw_measurement.py
python experiments/rw_content.py
python experiments/rw_live.py
```

**Low-latency live mode.** `media_server.py --live NAME=<levels dir>` replays an encoded video in real time as LL-DASH (ffmpeg ≥ 4.4; 4 s segments of 0.5 s CMAF chunks, sent with HTTP chunked transfer while they are written). `player.html?live=1&target=3&bound=4` enables dash.js low-latency playback for every policy, and `tools/run_rw_sessions.py --live` restarts the live source before each session. The server samples the bandwidth from the ACK rate of each chunk burst; `tools/live_calib.py` checks these samples against the paced rate. For live sessions NeuroBH is not retrained: the shield uses the chunked-transfer worst case and the policy observes the equivalent VoD buffer (`Shield.chunked`, `NeuroBHPolicy.obs_buffer_offset`).

The full setup and run instructions are in **[`deploy/README_realworld.md`](deploy/README_realworld.md)**.

---

## 8. Notes

- **η (worst-case bandwidth discount).** `exp_predictor.py` sets η to the 90th percentile of the over-estimation error on the validation set, clipped to [0.1, 0.5]. The default spec uses the "unknown" network profile, whose η is 0.5.
- **Resuming.** `exp_llm.py` and `tools/run_rw_sessions.py` skip completed work when re-run with the same command. Add `--overwrite` to `exp_llm.py` to start over.

---

## Third-party components and data

- `deploy/dash.all.min.js`: dash.js v4.7.4 (BSD-3-Clause, DASH Industry Forum).
- Trace datasets: Pensieve (FCC, HSDPA/Norway), Oboe, Lumos5G and Puffer. Please cite the original datasets when you use them.
- Test videos: *Big Buck Bunny* and *Tears of Steel* (© Blender Foundation, CC BY 3.0), *Meridian* (Netflix Open Content) and a clip of the YouTube UGC dataset (Wang et al., MMSP 2019). They are downloaded and encoded locally and not redistributed; only per-chunk sizes and VMAF scores are included.
- QoE databases: LIVE-NFLX-II (Bampis et al., IEEE TIP 2021) and Waterloo SQoE-III (Duanmu et al., IEEE TBC 2018). Request them from their authors.
- ITU-T P.1203 reference implementation (`itu-p1203`, Robitza et al.).

## Citation

```bibtex
@article{chen2026llmneurobh,
  title   = {{LLM-NeuroBH}: Intent-Driven, {QoE}-Aware Adaptive Video Streaming with Verifiable Large Language Model Configuration},
  author  = {Chen, Miaojiang and Xiao, Wenjing and Chen, Haiqiang and Chen, Min and Vasilakos, Athanasios V. and Song, Houbing Herbert},
  journal = {IEEE Transactions on Multimedia},
  note    = {under review},
  year    = {2026}
}
```

## License

Released under the MIT License (see [LICENSE](LICENSE)). Third-party files keep their own licenses.
