"""Pick one clear, real 30 s EEG example per sleep stage from night SC4161
and write data/demo.json for the interactive page.

Per stage: the raw Fpz-Cz trace (microvolts, 100 Hz), the stage's average
band-power profile, the share of this night spent in it, and how often the
model recognised the stage across all 20 nights (recall, from results.json).
"""
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch

mne.set_log_level("ERROR")
HERE = Path(__file__).parent
DATA = Path.home() / "mne_data/physionet-sleep-data"
STAGES = ["W", "N1", "N2", "N3", "R"]
import sys
NIGHT = sys.argv[1] if len(sys.argv) > 1 else "SC4161"
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 25)}
# what makes each stage recognisable on a trace
SIGNATURE = {"W": "alpha", "N1": "theta", "N2": "sigma", "N3": "delta", "R": None}

night = json.loads((HERE / f"data/night_{NIGHT}.json").read_text())
results = json.loads((HERE / "data/results.json").read_text())
expert = np.array(night["expert"], dtype=object)
pred = np.array(night["configs"]["fpz"]["pred"], dtype=object)
proba = np.array(night["configs"]["fpz"]["proba"])

raw = mne.io.read_raw_edf(DATA / f"{NIGHT}E0-PSG.edf", preload=True, include=["EEG Fpz-Cz"])
annot = mne.read_annotations(next(DATA.glob(f"{NIGHT}*-Hypnogram.edf")))
# reproduce analyse.py's crop: find where the cropped night starts
sf = raw.info["sfreq"]
labels_full = []
n_full = int(raw.times[-1] // 30)
lab = np.array(["?"] * n_full, dtype=object)
mp = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2", "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "R"}
for on, du, de in zip(annot.onset, annot.duration, annot.description):
    if de in mp:
        a = int(round(on / 30))
        lab[a:min(a + int(round(du / 30)), n_full)] = mp[de]
sleep = np.where(np.isin(lab, ["N1", "N2", "N3", "R"]))[0]
start = max(sleep[0] - 60, 0)
assert (lab[start:start + len(expert)] == expert).all(), "crop does not match analyse.py"

x = raw.get_data(picks=[0])[0] * 1e6
n = int(30 * sf)
epochs = np.stack([x[(start + i) * n:(start + i + 1) * n] for i in range(len(expert))])
f, pxx = welch(epochs, fs=sf, nperseg=int(4 * sf), axis=-1)
bp = {b: np.log10(pxx[:, (f >= lo) & (f < hi)].mean(axis=1)) for b, (lo, hi) in BANDS.items()}
z = {b: np.clip((v - np.percentile(v, 5)) / (np.percentile(v, 95) - np.percentile(v, 5)), 0, 1) for b, v in bp.items()}
ptp = epochs.max(axis=1) - epochs.min(axis=1)

recall = {}
conf = results["configs"]["fpz"]["confusion"]
for i, s in enumerate(STAGES):
    recall[s] = round(conf[i][i] / sum(conf[i]), 3)

scored = expert != "?"
out = {"night": NIGHT, "sfreq": 100, "stages": {}}
for s in STAGES:
    idx = np.where((expert == s) & (pred == s))[0]
    conf_s = proba[idx, STAGES.index(s)]
    keep = idx[(conf_s >= np.percentile(conf_s, 50)) & (ptp[idx] <= np.percentile(ptp[expert == s], 85))]
    sig = SIGNATURE[s]
    best = keep[np.argmax(z[sig][keep])] if sig else keep[np.argmin(z["delta"][keep] + z["sigma"][keep])]
    stage_mask = expert == s
    out["stages"][s] = {
        "epoch": int(best),
        "trace": np.round(epochs[best], 1).tolist(),
        "bands": [round(float(z[b][stage_mask].mean()), 3) for b in BANDS],
        "share": round(float(stage_mask.sum() / scored.sum()), 3),
        "recall": recall[s],
        "minutes": int(stage_mask.sum() * 30 // 60),
    }
    print(s, "epoch", best, "share", out["stages"][s]["share"], "recall", recall[s], "bands", out["stages"][s]["bands"])

(HERE / f"data/demo_{NIGHT}.json").write_text(json.dumps(out))
print("bytes", (HERE / f"data/demo_{NIGHT}.json").stat().st_size)
