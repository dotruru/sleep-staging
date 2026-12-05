# Same night, two AIs

I took an open-source sleep stager, tested it on nights it had never seen, trained it further on a public dataset, and then tested it again on people and on a second study it had never seen. This repo has the code, the results and an interactive paper that lets you hear and compare one night as each model scores it.

**Read the paper:** open [`paper/index.html`](paper/index.html) in a browser. It is a single file with all its data inside.

## The task

A night of sleep is scored in 30-second windows called epochs, and each epoch gets one of five stages: Wake, N1, N2, N3 (deep sleep) and REM. A trained person normally does this by eye from the EEG, which takes hours per night, so automatic stagers matter for sleep clinics and for any wearable that claims to track sleep.

## Data and model

- **Data:** [Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) on PhysioNet. I used two of its studies. The *cassette* study (SC) gives 20 nights from 20 healthy people recorded at home, 20,626 epochs. The *telemetry* study (ST) gives 22 nights from 22 people, 21,370 epochs, from a separate study of people with mild difficulty falling asleep, recorded in hospital rather than at home. Every epoch is scored by human experts, and stages 3 and 4 in the old scoring rules are merged into N3.
- **Signals:** one frontal EEG channel (Fpz-Cz) and the horizontal eye channel (EOG).
- **Model:** [YASA](https://github.com/raphaelvallat/yasa), an open-source stager (Vallat & Walker, [eLife 2021](https://elifesciences.org/articles/70092)). It is a LightGBM model of 400 boosting rounds over hand-built features of the EEG and EOG, trained on 3,163 nights from seven US cohorts. Sleep-EDF is not among them, so testing on it is a fair outside test.

## Step 1: test YASA as shipped (`analyse.py`)

On the 20 cassette nights, untouched, YASA scored **82.6% accuracy, Cohen's kappa 0.763**. Kappa corrects for agreement by chance; on the usual scale 0.6 to 0.8 is substantial and above 0.8 almost perfect. It got Wake, N2, N3 and REM mostly right (F1 0.81 to 0.88) but missed most of N1, the light transition stage (F1 0.36). N1 is the stage human experts disagree on most too. The back channel (Pz-Oz) gave almost the same result: 82.3%, kappa 0.755.

## Step 2: post-train it (`posttrain.py`)

Post-training here means continuing to train YASA's own model on new data instead of building a model from scratch.

1. I computed YASA's own feature table for every epoch, so the new model sees exactly the inputs the original was built on.
2. I kept all of YASA's 400 trees and added 150 more on top (LightGBM's `init_model`), at half YASA's learning rate (0.05). The new trees learn to correct the old model's mistakes on Sleep-EDF while keeping what it learned from 3,163 nights.
3. I fixed these settings before running any test and didn't tune them afterwards, because tuning on test results would inflate every number below.

Then I tested it so that no person is ever in both training and testing:

- **Same study, new people:** 5-fold cross-validation by person. The model is trained on 16 people and tested on the other 4, five times over, so every night is scored by a model that never saw that person.
- **New study:** trained on all 20 cassette people, tested on the 22 telemetry people.

## Results (`data/posttrain.json`)

| Test | YASA as shipped | Post-trained |
| --- | --- | --- |
| Same study, people it never saw (20 nights) | 82.6%, kappa 0.763 | **86.6%, kappa 0.813** |
| Second study, never trained on (22 nights) | 81.8%, kappa 0.744 | **83.3%, kappa 0.760** |

| F1 by stage | Wake | N1 | N2 | N3 | REM |
| --- | --- | --- | --- | --- | --- |
| Same study, shipped | 0.86 | 0.36 | 0.85 | 0.81 | 0.88 |
| Same study, post-trained | 0.91 | **0.54** | 0.89 | 0.87 | 0.88 |
| Second study, shipped | 0.81 | 0.47 | 0.85 | 0.80 | 0.87 |
| Second study, post-trained | 0.84 | 0.50 | 0.87 | 0.82 | 0.87 |

**What this shows.** Post-training helps most on the stage the original model was worst at: N1 recall rose from 34% to 54% on new people in the same study. It improved accuracy on 16 of 20 nights there and made 3 worse.

**What it doesn't show.** Most of the gain doesn't carry over to the second study. Accuracy there rose only 1.5 points, 14 of 22 nights improved and 8 got worse, and recall for deep sleep (N3) fell from 86% to 79%. So the extra training partly learns the cassette study's recording setup, people and scorers rather than sleep itself. This is the gap that matters for a real product, because a clinic's next patient comes from a different setup, not from the same study.

**Limits.** One EEG and one EOG channel, one night per person, 42 nights in total, and no one with a diagnosed sleep disorder. Accuracy is pooled over epochs, so long nights count for more.

## Reproduce it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python analyse.py 20          # tests YASA as shipped; downloads Sleep-EDF to ~/mne_data
.venv/bin/python posttrain.py           # post-trains and tests; writes data/posttrain.json and the model
.venv/bin/python extract_demo.py SC4001 # example 30 s waves per stage for the paper
.venv/bin/python build_deck.py SC4001   # both models' calls on that night
.venv/bin/python build_paper.py         # writes paper/index.html
```

`posttrain.py` reads the telemetry nights from `~/mne_data/physionet-sleep-data/telemetry/`, which you download from [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/sleep-telemetry/). The post-trained model is saved as `data/yasa_posttrained_sleepedf.joblib` and loads like any scikit-learn LightGBM classifier on YASA's feature table.

## Files

| | |
| --- | --- |
| `analyse.py` | Step 1: YASA as shipped on 20 nights, both channels; writes `data/results.json` and per-night `data/night_*.json` |
| `posttrain.py` | Step 2: post-training and both tests; writes `data/posttrain.json` |
| `extract_demo.py`, `build_deck.py` | Data for the paper's figures: one night's waves and both models' calls, each from a model that never saw that person |
| `paper.template.html`, `build_paper.py` | The interactive paper and its build step |

## Credits

Sleep-EDF: Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE-BME* 47(9):1185–1194 (2000). Goldberger A, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220 (2000). Used under the Open Data Commons Attribution License v1.0.

YASA: Vallat R, Walker MP. An open-source, high-performance tool for automated sleep staging. *eLife* 10:e70092 (2021).
