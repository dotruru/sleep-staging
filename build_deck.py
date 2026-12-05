"""Build data/deck.json for the DJ-set page: one night's example waves, both models'
per-epoch calls on that night (post-trained = the CV fold that never saw this person),
and the pooled test results from posttrain.json.  Usage: build_deck.py SC4001"""
import json, sys, warnings
from pathlib import Path
import joblib, lightgbm as lgb, pandas as pd, yasa
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
HERE, NIGHT = Path(__file__).parent, sys.argv[1]
S = ["W", "N1", "N2", "N3", "R"]
CODE = {"W": "W", "N1": "1", "N2": "2", "N3": "3", "R": "R"}
base = joblib.load(sorted((Path(yasa.__file__).parent / "classifiers").glob("clf_eeg+eog_lgb_*.joblib"))[-1])
sc = pd.concat([pd.read_pickle(HERE / f"data/features/SC4{i:02d}1.pkl") for i in range(20)])
X = base.feature_name_
for tr, te in GroupKFold(5).split(sc, groups=sc.night):
    if NIGHT in set(sc.iloc[te].night):
        clf = lgb.LGBMClassifier(**{**base.get_params(), "n_estimators": 150, "learning_rate": 0.05, "verbose": -1})
        clf.fit(sc.iloc[tr][X], sc.iloc[tr].stage, init_model=base.booster_)
        assert NIGHT not in set(sc.iloc[tr].night)
        break
night = sc[sc.night == NIGHT]
e, a, b = night.stage.to_numpy(), base.predict(night[X]), clf.predict(night[X])
demo = json.loads((HERE / f"data/demo_{NIGHT}.json").read_text())
post = json.loads((HERE / "data/posttrain.json").read_text())
deck = {"night": NIGHT,
        "stages": {s: {k: demo["stages"][s][k] for k in ("trace", "bands", "share", "minutes")} for s in S},
        "hypno": {k: "".join(CODE[s] for s in v) for k, v in (("expert", e), ("a", a), ("b", b))},
        "night_acc": {"a": round(float((a == e).mean()), 4), "b": round(float((b == e).mean()), 4)},
        "tests": {f"{ds}_{m}": {"accuracy": post[ds][k]["accuracy"], "recall": post[ds][k]["recall"], "nights": post[ds]["nights"]}
                  for ds in ("sc", "st") for m, k in (("shipped", "before"), ("mine", "after"))},
        "improved": {"sc": sum(post["sc"]["per_night_after"][n] > post["sc"]["per_night_before"][n] for n in post["sc"]["per_night_before"]),
                     "st": sum(post["st"]["per_night_after"][n] > post["st"]["per_night_before"][n] for n in post["st"]["per_night_before"])}}
(HERE / "data/deck.json").write_text(json.dumps(deck))
print(NIGHT, "epochs", len(e), deck["night_acc"], deck["improved"])
