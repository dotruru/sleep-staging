"""Test YASA's pre-trained sleep stager on Sleep-EDF nights it never saw.

Usage: .venv/bin/python analyse.py N_SUBJECTS
Writes data/results.json and data/night_<id>.json (per-night hypnograms,
probabilities and a spectrogram) for the showcase page.
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
import yasa
from mne.datasets.sleep_physionet.age import fetch_data
from scipy.signal import welch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

mne.set_log_level("ERROR")
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

STAGES = ["W", "N1", "N2", "N3", "R"]
ANNOT_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "R",
}
YASA_TO_SHORT = {"WAKE": "W", "REM": "R"}
CONFIGS = {"fpz": "EEG Fpz-Cz", "pz": "EEG Pz-Oz"}
EOG = "EOG horizontal"
EPOCH = 30
PAD_MIN = 30  # keep 30 min of wake either side of sleep, as in the MNE tutorial


def expert_hypnogram(raw, annot):
    """One label per 30 s epoch, aligned to the start of the recording."""
    n_epochs = int(raw.times[-1] // EPOCH)
    labels = np.array(["?"] * n_epochs, dtype=object)
    for onset, dur, desc in zip(annot.onset, annot.duration, annot.description):
        stage = ANNOT_MAP.get(desc)
        if stage is None:
            continue
        first = int(round(onset / EPOCH))
        for i in range(first, min(first + int(round(dur / EPOCH)), n_epochs)):
            labels[i] = stage
    return labels


def crop_window(labels):
    sleep = np.where(np.isin(labels, ["N1", "N2", "N3", "R"]))[0]
    pad = PAD_MIN * 60 // EPOCH
    return max(sleep[0] - pad, 0), min(sleep[-1] + pad + 1, len(labels))


def night_spectrogram(raw, ch, start, stop):
    sf = raw.info["sfreq"]
    x = raw.get_data(picks=[ch])[0][int(start * EPOCH * sf): int(stop * EPOCH * sf)] * 1e6
    # Welch per 30 s epoch with 4 s windows: 0.25 Hz resolution, far less noise than one FFT per epoch
    n = int(EPOCH * sf)
    epochs = x[: len(x) // n * n].reshape(-1, n)
    f, pxx = welch(epochs, fs=sf, nperseg=int(4 * sf), axis=-1)
    keep = (f > 0) & (f <= 25)
    db = 10 * np.log10(pxx[:, keep].T + 1e-12)
    lo, hi = np.percentile(db, [5, 99.5])
    scaled = np.clip((db - lo) / (hi - lo), 0, 1)
    return {"freqs": f[keep].round(2).tolist(), "values": (scaled * 255).astype(int).tolist()}


def main(n_subjects):
    files = fetch_data(subjects=list(range(n_subjects)), recording=[1], on_missing="warn")
    summary = {"nights": [], "configs": {}}
    pooled = {k: {"true": [], "pred": []} for k in CONFIGS}

    for psg, hyp in files:
        night_id = Path(psg).name[:6]
        raw = mne.io.read_raw_edf(psg, preload=True, include=[*CONFIGS.values(), EOG])
        annot = mne.read_annotations(hyp)
        labels = expert_hypnogram(raw, annot)
        start, stop = crop_window(labels)
        raw.crop(tmin=start * EPOCH, tmax=stop * EPOCH - 1 / raw.info["sfreq"])
        labels = labels[start:stop]

        night = {"id": night_id, "expert": labels.tolist(), "configs": {}}
        for key, ch in CONFIGS.items():
            sls = yasa.SleepStaging(raw, eeg_name=ch, eog_name=EOG)
            hyp = sls.predict()
            pred = np.array([YASA_TO_SHORT.get(s, s) for s in hyp.hypno], dtype=object)
            proba = hyp.proba.rename(columns=YASA_TO_SHORT)[STAGES].to_numpy()
            n = min(len(pred), len(labels))
            mask = labels[:n] != "?"
            t, p = labels[:n][mask], pred[:n][mask]
            pooled[key]["true"] += t.tolist()
            pooled[key]["pred"] += p.tolist()
            night["configs"][key] = {
                "pred": pred[:n].tolist(),
                "proba": proba[:n].round(3).tolist(),
                "accuracy": round(accuracy_score(t, p), 4),
                "kappa": round(cohen_kappa_score(t, p), 4),
            }
        night["spectrogram"] = night_spectrogram(raw, CONFIGS["fpz"], 0, len(labels))
        (OUT / f"night_{night_id}.json").write_text(json.dumps(night))
        summary["nights"].append(
            {"id": night_id, "epochs": int((labels != "?").sum()),
             **{f"{k}_accuracy": night["configs"][k]["accuracy"] for k in CONFIGS},
             **{f"{k}_kappa": night["configs"][k]["kappa"] for k in CONFIGS}}
        )
        print(night_id, {k: night["configs"][k]["accuracy"] for k in CONFIGS}, flush=True)

    for key in CONFIGS:
        t, p = pooled[key]["true"], pooled[key]["pred"]
        summary["configs"][key] = {
            "channel": CONFIGS[key],
            "epochs": len(t),
            "accuracy": round(accuracy_score(t, p), 4),
            "kappa": round(cohen_kappa_score(t, p), 4),
            "f1_per_stage": dict(zip(STAGES, np.round(f1_score(t, p, labels=STAGES, average=None), 4).tolist())),
            "confusion": confusion_matrix(t, p, labels=STAGES).tolist(),
            "expert_counts": {s: int(np.sum(np.array(t) == s)) for s in STAGES},
        }
    summary["stages"] = STAGES
    summary["yasa_version"] = yasa.__version__
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {m: v[m] for m in ("accuracy", "kappa", "f1_per_stage")} for k, v in summary["configs"].items()}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
