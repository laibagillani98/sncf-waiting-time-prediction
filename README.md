<div align="center">

# 🚆 SNCF-Transilien Waiting-Time Forecast

**Predicting how far the real waiting time at a platform drifts from the plan,<br>on the commuter rail network of the Paris region.**

![Rank](https://img.shields.io/badge/public%20leaderboard-rank%204-B23A16?style=for-the-badge)
![MAE](https://img.shields.io/badge/MAE-0.6229%20min-1D7874?style=for-the-badge)
![Climb](https://img.shields.io/badge/rank-213%20%E2%86%92%204-12263A?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-MAE%20objective-9ACD32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-random%20forest-F7931E?logo=scikitlearn&logoColor=white)
![R](https://img.shields.io/badge/R-data.table%20·%20ranger-276DC3?logo=r&logoColor=white)

</div>

---

## The challenge

[ENS Challenge Data n°166](https://challengedata.ens.fr/participants/challenges/166/), set by
**SNCF-Transilien**: for a train arriving at a station, predict `p0q0`, the planned waiting time
minus the actual one, in whole minutes. Submissions are ranked by **mean absolute error (MAE)**.

| | Training file | Test file |
|---|---|---|
| Rows | 667,264 | 20,657 |
| Period | 91 weekdays, Apr – Nov 2023 | 24 weekdays, Nov – Dec 2023 |
| Stations | 84 | 81 |
| Inputs per row | train id, station, date, stop number, **six lag values** | same |

The six lags are earlier values of the target: three from the **same train** at earlier stops
(`p2q0`, `p3q0`, `p4q0`) and three from **earlier trains at the same station** (`p0q2`, `p0q3`, `p0q4`).

## The result

<div align="center">
<img src="assets/leaderboard_journey.png" width="880" alt="Public leaderboard score after each idea: from 0.6686 (rank 213) to 0.6229 (rank 4)">
</div>

Each step below is one idea, uploaded to the public leaderboard as its own file.

| Step | What changed | Public MAE | Rank | Gain |
|---|---|:---:|:---:|:---:|
| Starting point | Median-class random forest, one per station + stop | 0.6686 | 213 | |
| Starting point | One gradient-boosting model (MAE objective) on the plain row | 0.6705 | 226 | −0.0019 |
| 💡 Idea 2 | + the same train's rows **6 and 12 stops earlier** | 0.6641 | 183 | +0.0064 |
| 💡 Idea 3 | + the same train's rows **6 and 12 stops later**, station-day mean | 0.6355 | **12** | **+0.0286** |
| 💡 Idea 4 | + full day context (96 features), row weights, tuning | 0.6235 | **4** | +0.0120 |
| | + average of 3 random seeds | **0.6229** | **4** | +0.0006 |

Idea 1 is missing from the table on purpose: it worked in validation and could not be used. See below.

## The four ideas

### 💡 Idea 1 · Use the previous station &nbsp;❌ *works on paper, impossible on the test file*

The row of the same train one stop earlier is a strong predictor: on the holdout the forest improved
from 0.624 to 0.616. Then a look at the test file showed that it **only contains stops 12, 18, 24, 30
and 36**. Rows of one train are always 6 stops apart, so the previous station is never there.
This negative result shaped everything after it: *only build features the test file can supply.*

### 💡 Idea 2 · Earlier rows of the same train &nbsp;✅ *rank 226 → 183*

If the test file holds a train at stop 18, it usually also holds it at stop 12 and stop 6.
Their lags are copied into the row as new columns (`m6_*`, `m12_*`). A small but real gain.

### 💡 Idea 3 · Later rows of the same train &nbsp;✅ *rank 183 → 12*

The big one. The row 6 stops **later** carries the lags `p4q0`, `p3q0`, `p2q0`. Seen from that later
row they point 4, 3 and 2 stops back, which is **2, 3 and 4 stops after the stop being predicted**.

```
stop number        8    9   10   11  [12]  13   14   15   16   17  [18]
                   │    │    │         ▲         │    │    │
                   └────┴────┘         │         └────┴────┘
          known from the row at     target    known from the row at
          stop 12 (p4q0 p3q0 p2q0)            stop 18 (p4q0 p3q0 p2q0)
```

So the test file itself reveals what happened to the train just after the target stop.
60 % of the test rows have such a later row.

### 💡 Idea 4 · Everything else the day can tell &nbsp;✅ *rank 12 → 4*

- rows 18 and 24 stops away, and helpers built on them (how many neighbours exist, the trend across the target stop)
- **leave-one-out summaries** of the same station, the same station + stop group and the whole network on that day
- **chain matching**: the station lags of consecutive trains overlap, which yields candidates for the value of the train just before
- rows at the test stop numbers weighted ×3, then tuning (learning rate 0.05, 127 leaves, 1,800 rounds)

## Validation

Every decision was made on a **time-based holdout** (the last 18 training days), scored on the rows at
the test stop numbers, before anything was uploaded. Numbers below come from the Python code in this
repository (`results/`).

| Model | Features | Holdout MAE | Gain |
|---|:---:|:---:|:---:|
| Always predict 0 | | 0.9291 | |
| Median of the station + stop group | | 0.7134 | +0.2157 |
| Median-class random forest | 6 | 0.6719 | +0.0415 |
| Boosting on the plain row | 10 | 0.6874 | |
| + same train, earlier stops | 22 | 0.6812 | +0.0062 |
| + same train, later stops | 34 | 0.6502 | **+0.0310** |
| + station and network on that day | 37 | 0.6448 | +0.0054 |
| + far rows, share and chain features | 96 | 0.6367 | +0.0081 |
| Final settings (tuned, weighted) | 96 | **0.6244** | +0.0123 |

The holdout predicted the leaderboard well: 0.6244 in validation, 0.6235 on the public board.

## How it works

```mermaid
flowchart LR
    A[("x_train · y_train<br>x_test")] --> B["Clean<br>remove duplicates<br>clip lags and target"]
    B --> C["Neighbour rows<br>same train, ±6 … ±24 stops"]
    C --> D["Day context<br>station · group · network<br>(leave-one-out)"]
    D --> E["Chain matching<br>candidates for the<br>previous train"]
    E --> F["Encodings<br>usual value of group<br>and station"]
    F --> G{{"LightGBM<br>absolute-error objective<br>3 seeds averaged"}}
    G --> H["Round to<br>whole minutes"]
    H --> I[("submission.csv")]
```

Three choices matter more than the model family:

1. **Optimise the metric.** Under MAE the best prediction is a median. The forest predicts the median
   class of its probability output; the boosting model is trained on absolute error directly.
2. **Validate like the test.** Split by time, and score on the stop numbers the test file contains.
3. **Only use what the test file has.** No target of any other row is ever used as a feature.

## What did not work

Negative results were kept, because they saved time later.

| Tried | Outcome |
|---|---|
| Previous station as a feature | Helps in validation, absent from the test file |
| Recovering the answer from other trains' station lags | Matches are right about as often as chance |
| Copying the value 2 stops before or after | MAE 1.43, worse than always predicting 0 (0.85); neighbouring stops are *negatively* correlated |
| Picking the best method per group | Overfits small groups, worse than one global model |
| "Recent weeks" versions of the encodings | No gain (0.6258 against 0.6255) |
| Blending boosting variants | No gain |

## Repository

```
├── src/sncf_wait/          reusable package
│   ├── config.py           column names, clipping limits, model settings
│   ├── data.py             loading, cleaning, time split, submission writer
│   ├── features.py         neighbour rows · day context · chain matching · encodings
│   ├── baselines.py        always 0, median table
│   ├── forest.py           median-class random forest (per group + global)
│   ├── boosting.py         LightGBM with MAE objective, seed averaging
│   └── evaluate.py         MAE on all rows and on test-like rows
├── scripts/
│   ├── run_baselines.py    reference models on the holdout
│   ├── run_ablation.py     add the feature layers one by one
│   ├── make_submission.py  fit on all data, write the submission
│   └── make_figures.py     the figure above
├── notebooks/
│   ├── 01_data_exploration.ipynb      what the data shows and why the model follows from it
│   └── 02_baselines_and_forest.ipynb  step-by-step check of the baselines and the forest
├── r/                      the original R scripts (the course asked for R)
├── results/                holdout tables written by the scripts
├── tests/                  unit tests on a tiny hand-made table
└── data/                   put the challenge files here (not included)
```

## Quick start

```bash
git clone https://github.com/laibagillani98/sncf-waiting-time-prediction.git
cd sncf-waiting-time-prediction
pip install -e ".[dev]"

# download the four challenge files into data/  (see data/README.md)

pytest                                              # 6 tests, about a second
python scripts/run_baselines.py                     # reference models, about 3 min
python scripts/run_ablation.py                      # feature layers one by one, about 3 min
python scripts/make_submission.py --seeds 1 2 3     # final model, about 25 min
```

The features are plain functions on a data frame, so they can be reused on their own:

```python
from sncf_wait import data, features, boosting

train = data.prepare(data.load_train("data"))
train = features.build_features(train, stations=sorted(train["gare"].unique()))
fit, hold = data.time_split(train)                       # last 18 days held out
fit, hold = features.add_encodings(fit, fit), features.add_encodings(fit, hold)

pred = boosting.fit_predict(fit, hold, features.FEATURE_SETS["context"],
                            weight=boosting.row_weights(fit))
```

## Python and R

The project started in R (a course requirement) and the leaderboard files were produced by
`r/03_context_model.R`. The Python package is a port of the same pipeline. A single-seed Python run
agrees with the R submission on 95 % of the 20,657 test predictions, and the holdout scores are within
0.001 of each other (0.6244 in Python, 0.6255 in R).

## Tools

`Python` · `pandas` · `LightGBM` · `scikit-learn` · `R` · `data.table` · `ranger` · `pytest`

---

<div align="center">
<sub>Built for a university data-challenge course. Data © SNCF-Transilien, provided through ENS Challenge Data.</sub>
</div>
