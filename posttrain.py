"""Post-train YASA's sleep stager on Sleep-EDF and test it on a second dataset.

1. Features: YASA's own feature table (Fpz-Cz EEG + horizontal EOG) for
   - SC: 20 Sleep-EDF cassette nights (recording 1, the same nights analyse.py tested)
   - ST: 22 Sleep-EDF telemetry nights (recording 1), a separate study, never trained on
2. Post-training: continue boosting YASA's LightGBM model (its 400 trees are kept,
   new trees are added on top). Settings are fixed here in advance, not tuned on test data.
3. Tests, people always kept apart:
   - SC: 5-fold cross-validation by person (train on 16 people, test on the other 4)
   - ST: train on all 20 SC people, test on the 22 telemetry people

Usage: .venv/bin/python posttrain.py
Writes data/posttrain.json.
"""
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import mne
import numpy as np
import pandas as pd
import yasa
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
HERE = Path(__file__).parent
DATA = Path.home() / "mne_data/physionet-sleep-data"
CACHE = HERE / "data/features"
CACHE.mkdir(parents=True, exist_ok=True)
EEG, EOG = "EEG Fpz-Cz", "EOG horizontal"
STAGES = ["W", "N1", "N2", "N3", "R"]
ANNOT = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
         "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "R"}
TO_YASA = {"W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "R": "R"}  # base classes: N1 N2 N3 R W
# fixed in advance: 150 extra trees at half YASA's learning rate
EXTRA_TREES, LR = 150, 0.05

base = joblib.load(sorted((Path(yasa.__file__).parent / "classifiers").glob("clf_eeg+eog_lgb_*.joblib"))[-1])
assert list(base.classes_) == ["N1", "N2", "N3", "R", "W"]


def labels_for(raw, annot):
    n = int(raw.times[-1] // 30)
    lab = np.array(["?"] * n, dtype=object)
    for on, du, de in zip(annot.onset, annot.duration, annot.description):
        if de in ANNOT:
            a = int(round(on / 30))
            lab[a:min(a + int(round(du / 30)), n)] = ANNOT[de]
    return lab


def night_features(psg, hyp, nid):
    out = CACHE / f"{nid}.pkl"
    if out.exists():
        return pd.read_pickle(out)
    raw = mne.io.read_raw_edf(psg, preload=True, include=[EEG, EOG])
    lab = labels_for(raw, mne.read_annotations(hyp))
    sleep = np.where(np.isin(lab, ["N1", "N2", "N3", "R"]))[0]
    start, stop = max(sleep[0] - 60, 0), min(sleep[-1] + 61, len(lab))  # 30 min of wake either side
    raw.crop(tmin=start * 30, tmax=stop * 30 - 1 / raw.info["sfreq"])
    lab = lab[start:stop]
    feats = yasa.SleepStaging(raw, eeg_name=EEG, eog_name=EOG).get_features()[base.feature_name_]
    n = min(len(feats), len(lab))
    df = feats.iloc[:n].reset_index(drop=True)
    df["stage"], df["night"] = lab[:n], nid
    df = df[df.stage != "?"]
    df.to_pickle(out)
    print(nid, len(df), "epochs", flush=True)
    return df


def pairs(folder, pattern):
    for psg in sorted(folder.glob(pattern)):
        nid = psg.name[:6]
        hyp = next(folder.glob(f"{nid}*-Hypnogram.edf"))
        yield psg, hyp, nid


sc = pd.concat([night_features(p, h, n) for p, h, n in pairs(DATA, "SC4??1E0-PSG.edf")
                if n in {f"SC4{i:02d}1" for i in range(20)}])
st = pd.concat([night_features(p, h, n) for p, h, n in pairs(DATA / "telemetry", "ST7??1J0-PSG.edf")])
print("SC", sc.night.nunique(), "nights", len(sc), "| ST", st.night.nunique(), "nights", len(st))
X = base.feature_name_


def post_train(train):
    clf = lgb.LGBMClassifier(**{**base.get_params(), "n_estimators": EXTRA_TREES, "learning_rate": LR, "verbose": -1})
    clf.fit(train[X], train.stage, init_model=base.booster_)
    assert clf.booster_.num_trees() == base.booster_.num_trees() + EXTRA_TREES * 5
    return clf


def score(true, pred):
    rec = confusion_matrix(true, pred, labels=STAGES)
    return {
        "epochs": int(len(true)),
        "accuracy": round(accuracy_score(true, pred), 4),
        "kappa": round(cohen_kappa_score(true, pred), 4),
        "macro_f1": round(f1_score(true, pred, labels=STAGES, average="macro"), 4),
        "f1": dict(zip(STAGES, np.round(f1_score(true, pred, labels=STAGES, average=None), 4).tolist())),
        "recall": {s: round(rec[i, i] / max(1, rec[i].sum()), 4) for i, s in enumerate(STAGES)},
        "confusion": rec.tolist(),
    }


def per_night(df, pred):
    return {n: round(accuracy_score(df.stage[df.night == n], pred[(df.night == n).to_numpy()]), 4)
            for n in sorted(df.night.unique())}


# --- SC: 5-fold by person ---
pred_post = np.empty(len(sc), dtype=object)
for tr, te in GroupKFold(5).split(sc, groups=sc.night):
    pred_post[te] = post_train(sc.iloc[tr]).predict(sc.iloc[te][X])
pred_base_sc = base.predict(sc[X])

# --- ST: train on all SC, test on telemetry ---
final = post_train(sc)
pred_base_st, pred_post_st = base.predict(st[X]), final.predict(st[X])
joblib.dump(final, HERE / "data/yasa_posttrained_sleepedf.joblib")

res = {
    "settings": {"extra_trees": EXTRA_TREES, "learning_rate": LR, "base_trees": base.n_estimators,
                 "channels": [EEG, EOG], "yasa_version": yasa.__version__, "lightgbm_version": lgb.__version__},
    "sc": {"nights": int(sc.night.nunique()), "test": "5-fold cross-validation by person",
           "before": score(sc.stage, pred_base_sc), "after": score(sc.stage, pred_post),
           "per_night_before": per_night(sc, pred_base_sc), "per_night_after": per_night(sc, pred_post)},
    "st": {"nights": int(st.night.nunique()), "test": "trained on all 20 SC people, tested on 22 telemetry people",
           "before": score(st.stage, pred_base_st), "after": score(st.stage, pred_post_st),
           "per_night_before": per_night(st, pred_base_st), "per_night_after": per_night(st, pred_post_st)},
}
(HERE / "data/posttrain.json").write_text(json.dumps(res, indent=1))
for k in ("sc", "st"):
    b, a = res[k]["before"], res[k]["after"]
    print(f"{k.upper()} acc {b['accuracy']:.3f} -> {a['accuracy']:.3f} | kappa {b['kappa']:.3f} -> {a['kappa']:.3f} | "
          + " ".join(f"{s} {b['recall'][s]:.2f}->{a['recall'][s]:.2f}" for s in STAGES))
