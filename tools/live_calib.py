"""Calibration of the live (LL-DASH) bandwidth samples of deploy/media_server.py.

Fetches live segments at the live edge, cycling over the quality levels, while the media server
replays a step trace with per-socket pacing, and prints the server sample (/neurobh/bw) against the
paced rate (gt).  Run it once on the testbed before the live sessions.

On the Jetson (media server), with a step trace 1.5 -> 3 -> 6 Mbps (30 s each):
    python3 -c "print('\\n'.join(f'{t} {[1.5,3.0,6.0][min(t//30,2)]}' for t in range(100)))" > ~/neurobh/calib_trace.txt
    cd ~/neurobh && python3 media_server.py --root ~/neurobh/dash --port 8080 --cc cubic \\
        --live ugc=~/neurobh/dash/ugc/_levels --live-host <jetson ip> --pace-trace ~/neurobh/calib_trace.txt
On the PC:
    python tools/live_calib.py --server http://<jetson ip>:8080 --name ugc
Output: one line per segment and, per level, the median ratio sample/gt (good: 0.8-1.1) and the share
of app-limited segments (held estimate, see media_server.py).
"""
import argparse
import collections
import json
import statistics
import time
import urllib.request


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read(), r.headers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="media server origin, e.g. http://192.168.0.34:8080")
    ap.add_argument("--name", default="ugc")
    ap.add_argument("--levels", default="0,1,2,3,4,5")
    ap.add_argument("--secs", type=int, default=90)
    a = ap.parse_args()
    lv = [int(x) for x in a.levels.split(",")]
    get(f"{a.server}/neurobh/pace?round=0")
    print(json.loads(get(f"{a.server}/neurobh/live/restart?name={a.name}")[0]))
    time.sleep(6.0)
    base = f"{a.server}/live/{a.name}"
    mpd = get(base + "/manifest.mpd")[0].decode()
    # the segment being produced now: number = elapsed / 4 s + 1 (startNumber 1, packager just restarted)
    t_start = time.time() - 6.0
    stats = collections.defaultdict(list)
    i = 0
    while time.time() - t_start < a.secs:
        num = int((time.time() - t_start) / 4.0) + 1
        level = lv[i % len(lv)]; i += 1
        t0 = time.time()
        try:
            body, h = get(f"{base}/chunk-{level}-{num:05d}.m4s")
        except Exception as e:
            print(f"seg {num} level {level}: {e}"); time.sleep(1); continue
        rid = h.get("X-NeuroBH-Req")
        d = json.loads(get(f"{a.server}/neurobh/bw?req={rid}")[0])
        ratio = d["kbps"] / d["gt_kbps"] if d.get("gt_kbps") else float("nan")
        al = d.get("app_limited")
        print(f"seg {num:3d} level {level} {len(body) / 1e3:7.0f} kB {time.time() - t0:5.2f} s  sample {d['kbps']:7.0f}"
              f"  goodput {d['goodput_kbps']:7.0f}  gt {d.get('gt_kbps')}  ratio {ratio:4.2f}{'  app-limited' if al else ''}")
        stats[level].append((ratio, al))
    print("\nlevel  median ratio (measured)  app-limited share")
    for level in lv:
        r = [x for x, al in stats[level] if not al]
        n = len(stats[level])
        print(f"  {level}    {statistics.median(r) if r else float('nan'):5.2f} ({len(r)})"
              f"            {sum(1 for _, al in stats[level] if al) / max(n, 1):.0%}")


if __name__ == "__main__":
    main()
