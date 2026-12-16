"""ITU-T P.1203 (mode 0) MOS of a simulated session, using the reference
implementation (github.com/itu-p1203/itu-p1203).  Mode 0 uses only metadata:
per-segment bitrate, resolution, frame rate, codec, plus stalling events."""
import numpy as np
import logging
from itu_p1203 import P1203Standalone

# audio is not modelled (P.1203 then assumes constant high-quality audio for every policy);
# silence the per-session notice
logging.getLogger("itu_p1203").setLevel(logging.ERROR)

# ladder resolutions as encoded by tools/encode_dash.py (kbps -> height)
HEIGHT = {300: 240, 750: 360, 1200: 480, 1850: 720, 2850: 1080, 4300: 1080}
WIDTH = {240: 426, 360: 640, 480: 854, 720: 1280, 1080: 1920}


def session_mos(log, L=4.0, fps=24.0):
    segs, stalls = [], []
    for i, r in enumerate(log):
        h = HEIGHT.get(int(round(r["bitrate"])), 1080)
        segs.append({"bitrate": float(r["size"]) * 8 / 1000 / L, "codec": "h264", "duration": L,
                     "fps": fps, "resolution": f"{WIDTH[h]}x{h}", "start": i * L})
        if i == 0 and r.get("startup", 0) > 0:
            stalls.append([0.0, float(r["startup"])])          # initial loading
        elif r["rebuf"] > 1e-6:
            stalls.append([i * L, float(r["rebuf"])])
    rep = {"I11": {"segments": [], "streamId": 42}, "I13": {"segments": segs, "streamId": 42},
           "I23": {"stalling": stalls, "streamId": 42},
           "IGen": {"device": "pc", "displaySize": "1920x1080", "viewingDistance": "150cm"}}
    out = P1203Standalone(rep).calculate_complete()
    return float(out["O46"])
