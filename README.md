# Exercise: Should We Open the Window?

**AI in Technical Systems — Session 4 Hands-on**

You have ~50 minutes. The goal is to turn a number into a decision —
and to discover, along the way, why a single accuracy figure can lie.

---

## How to start

If you cloned this repository: open it in XaresAICoder (or in your
local VS Code), install the requirements with
`pip install -r requirements.txt --break-system-packages`, then read
the rest of this README and start with Tier 1.

If you are working with the AI agent inside XaresAICoder, the agent
already knows the rules of this exercise (see `AGENTS.md`). Just talk
to it.

---

## The Story

Same classroom as Session 3. Same dataset (`classroom_3weeks.csv`,
device `d223df`, Kocherstetten primary school, 3 weeks at 1-minute
resolution). Different question.

In Session 3 you forecast IAQ as a number. Today the building manager
is impatient. She does not want a number; she wants a switch. The
window controller in the lecture hall takes a single binary input
every minute: **open** or **wait**. Her question is direct:

> From the meiluft::Stick readings alone, can a classifier decide
> reliably enough to be put in charge of the actuator?

This is the classification analogue of the Session 2 soft sensor.
Same data, same room, same engineering instinct — replace something
expensive (in this case, a building manager who has to remember to
open the window) with something cheap (a model). The question is
whether the model can make the decision well enough that no one
wants the building manager back.

### The label

We define the truth label deterministically from the IAQ column:

> **`ventilate` (1)** whenever IAQ > 100, **`wait` (0)** otherwise.

The threshold of 100 is the boundary the BME680 itself flags as
moderate-to-poor air quality, so it is a defensible engineering
choice rather than an arbitrary cutoff.

This means there is a perfect rule — `IAQ > 100` — that achieves
100% accuracy. The exercise is **not** to discover that rule. The
exercise is to discover what happens when you forbid the model
from seeing IAQ directly and force it to predict the label from
the *other* sensors plus the calendar. That is the realistic case:
imagine a future deployment where the IAQ sensor has failed and
all you have left are temperature, humidity, lux, and pressure.

---

## The Setup

In this repository you will find:

- `data/classroom_3weeks.csv` — the same dataset you used in Session 3.
  Columns: timestamp, iaq, co2, voc, temp, hum, pressure, gas, lux.
- This README.

You will work with the AI agent in XaresAICoder. Talk to it. Ask
it to explain things. **Read every line it produces before running
it.** And — important today — **never let IAQ end up as a feature**.
We come back to this in every tier.

---

## Tier 1 — The Rule-Based Baseline (~20 min)

Before training any model, build the dumbest reasonable rule a human
engineer would write without any ML at all. This is the same
baseline-first habit from Session 2, applied to classification.

The rule we will use: **predict `ventilate` whenever the temperature
is above 21 °C.** This is a guess that an engineer might genuinely
make ("warm room → people breathing → bad air") without looking at
any data. It is not a great rule. That is the point.

### What to ask the AI agent

Try a prompt like:

> Load `data/classroom_3weeks.csv` with pandas. Parse the timestamp
> column as datetime and set it as the index. Derive a binary label
> column called `needs_vent`: 1 whenever `iaq > 100`, 0 otherwise.
> Then split the dataset chronologically: weeks 1+2 for training,
> week 3 for testing. (Never shuffle.)
>
> Build a "model" that predicts `ventilate` (1) whenever `temp > 21`,
> and `wait` (0) otherwise. Apply this rule to the week-3 test set.
> Print the **confusion matrix** and the **classification report**
> (precision, recall, F1, accuracy) using sklearn.

### What you should learn

- A baseline does not need to be a model. A simple rule, written by
  hand, gives you a number to beat.
- The confusion matrix is the foundation of every classification
  metric. Look at all four cells — TP, TN, FP, FN — before you
  read any single number.
- High accuracy can hide a useless classifier. If most hours are
  `wait`, a rule that always says `wait` will score well on
  accuracy but catch zero ventilation events.

### Common issues

- The agent might use `train_test_split` with default settings, which
  shuffles. Ask: *"Are you splitting chronologically? Show me the
  exact lines."* For this exercise, slice the DataFrame manually by
  date.
- The agent might report only accuracy. Insist: *"I want the
  confusion matrix and precision/recall/F1, not just accuracy."*

### What numbers you should see

For this rule, on this dataset, expect roughly:

- Accuracy: 0.78–0.82
- Precision: 0.65–0.75
- Recall: 0.60–0.75
- **F1: 0.70–0.75** ← *this is your reference point*

Write down your F1. Every later tier will be compared against it —
and you may be surprised by what does, and does not, manage to beat it.

---

## Tier 2 — Logistic Regression with Cross-Validation (~25 min)

Now build a real classifier with proper feature engineering and
honest evaluation.

### What to do

Engineer the same kinds of features you used in Session 3 — calendar
features (`hour`, `day_of_week`, `is_weekend`), lag features on
temperature and humidity (`temp_lag_1h`, `hum_lag_1h`, etc.), and
the auxiliary sensors that are **not derived from the gas sensor**:
`temp`, `hum`, `lux`, `pressure`. Train a sklearn `LogisticRegression`.
Evaluate it not with a single chronological split but with
**`TimeSeriesSplit`** — five folds, expanding window. Report mean F1 ±
one standard deviation, plus the confusion matrix on the final fold.

> **A subtler leakage trap.** The label is `iaq > 100`, so the obvious
> rule is "do not use `iaq` as a feature." But the BME680 sensor
> computes IAQ from the same gas-sensor reading that produces `co2`,
> `voc`, and `gas`. These three columns are different *post-processing*
> of the same underlying sensor that defines the label. Including them
> as features is a more subtle form of leakage — the model effectively
> sees IAQ in disguise. **For an honest evaluation, exclude all four:
> `iaq`, `co2`, `voc`, `gas`.**

### What to ask the AI agent

> Starting from the cleaned hourly DataFrame with the `needs_vent`
> label, build the following features:
>
> - Calendar: `hour`, `day_of_week`, `is_weekend` (binary)
> - Lags on temperature and humidity: shift by 1h, 6h, 24h
> - Auxiliary sensors at the current row: `temp`, `hum`, `lux`,
>   `pressure` (do **not** include `iaq`, `co2`, `voc`, or `gas` —
>   they all come from the same gas sensor that defines the label)
>
> Drop the rows with NaN from the lag shifts. Then train a
> `LogisticRegression(max_iter=1000)` and evaluate it with
> `TimeSeriesSplit(n_splits=5)` using F1 as the scoring metric.
> Print the mean F1 and the standard deviation across folds.
> Also print the confusion matrix on the last fold.

### What you should learn

- Cross-validation gives you a *distribution* of scores, not a
  single point. The standard deviation tells you how robust the
  model is across different time windows. A model with F1 = 0.72 ±
  0.05 is genuinely solid; F1 = 0.72 ± 0.20 is a coin flip.
- `TimeSeriesSplit` is the only honest cross-validation for
  time-series classification. Regular k-fold would shuffle and
  leak the future, exactly as in Session 3.
- "Exclude the label" is not enough. You must also exclude features
  that are *correlated post-processing* of the same underlying
  measurement. In this dataset, `co2`, `voc`, and `gas` are all
  derivatives of the same gas reading the IAQ index uses.

### Common issues

- The agent includes `iaq` as a feature anyway. Stop and ask:
  *"Where does my label come from?"* If you see F1 ≈ 1.0, that
  is the bug.
- The agent includes `co2` or `voc`. Ask: *"What sensor does
  the BME680 use to compute IAQ? What sensor does it use to
  compute CO2?"* (Answer: the same MOX gas sensor. CO2 here is
  not a real CO2 measurement; it is an estimate from the gas
  resistance.) F1 in the 0.90s with only `co2`, `voc`, or `gas`
  as a "non-IAQ" feature is a sign of this trap.
- The agent uses `KFold` instead of `TimeSeriesSplit`. Ask:
  *"Why does this dataset need TimeSeriesSplit?"* (Answer:
  because shuffling rows in time would put a row from Monday
  10:00 in train and Monday 10:05 in test — leakage via
  temporal proximity.)
- The lag features create NaNs at the start. Drop those rows
  before splitting; sklearn cannot train on NaNs.

### What numbers you should see

Expect roughly:

- **F1: 0.70–0.75 averaged across folds, but with high variance — std around 0.15–0.20**
- The mean F1 is very close to the rule-based baseline. That is a real
  finding, not a bug — see the discussion at the end of Tier 3.

If your F1 is suspiciously high (say, above 0.85), check whether
you accidentally included a gas-sensor feature.

If individual fold F1 scores swing wildly (one fold near 1.0, another
below 0.5), that is normal: with only ~50 hours per fold and the
quirks of any single school week, the model is sensitive to which
window it is tested on. **This is exactly why we do cross-validation
instead of trusting a single split.**

---

## Tier 3 — Random Forest and the Cost Question (~25 min)

Same evaluation routine. New model. And — at the end — one
real engineering decision to defend in writing.

### What to do

Swap the `LogisticRegression` for a `RandomForestClassifier` with
default hyperparameters. Re-run the same `TimeSeriesSplit`
evaluation. Compare not just the F1 but also the precision and
recall **separately**. Then think about the cost question and
write your answer in your notebook.

### What to ask the AI agent

> Now train a `RandomForestClassifier(n_estimators=100, random_state=0)`
> on the same features. Use the same `TimeSeriesSplit(n_splits=5)`.
> Print mean F1 ± std, mean precision ± std, and mean recall ± std.
> Also print the confusion matrix on the last fold and the
> `feature_importances_` of the trained model.

### What you should learn

- Random Forest typically beats logistic regression on tabular data
  with non-linear structure, with almost no tuning. That is why it
  is the engineering default.
- Looking at precision and recall separately reveals trade-offs
  that F1 hides. Two models with the same F1 can behave very
  differently — one cautious, one aggressive.
- `feature_importances_` is your sanity check. The features the
  forest leans on most should make physical sense. If they do not,
  something is wrong.

### The cost question (write this in your notebook)

In this application — a window controller in a lecture hall —
which kind of mistake is more expensive?

- **A false positive** (the model says ventilate, but the air is
  actually fine): the window opens unnecessarily. Lectures get
  briefly noisy and cold; the heating runs harder.
- **A false negative** (the model says wait, but the air is
  actually bad): the window stays closed. The room gets stuffy;
  students get drowsy; the lecture quality drops.

Would you rather have a model with **higher precision** (fewer
false alarms) or **higher recall** (fewer missed cases)? Defend
your answer in one paragraph. There is no single right answer —
but the answer must be argued from the cost structure of the
problem, not from which model has the higher F1.

### What numbers you should see

Expect roughly:

- **F1: 0.70–0.75 averaged across folds, std around 0.20**
- Precision and recall both in the 0.70–0.80 range, both with
  high std across folds
- The mean F1 may be slightly above, equal to, or even slightly below
  Tier 2. The Random Forest does **not** reliably beat the simpler
  Logistic Regression on this problem.

This is the most important finding of the whole exercise. Read the
next section carefully.

### The bigger lesson — "ML didn't help, and that is the answer"

If you compare the three tiers honestly, they all land within a few
points of each other:

| Tier  | Model                    | F1   |
|-------|--------------------------|------|
| 1     | Rule: `temp > 21 °C`     | ~0.73 |
| 2     | Logistic Regression + CV | ~0.72 ± 0.18 |
| 3     | Random Forest + CV       | ~0.71 ± 0.22 |

Three things to notice:

1. **The simple rule is competitive with both ML models.** A single
   threshold on temperature ties or beats two well-engineered
   classifiers. That is not a failure of the ML; it is a property
   of the problem. School-room ventilation need is dominated by
   the daily/weekly schedule and a temperature signal that already
   captures most of the structure. There is no rich non-linear
   pattern for the forest to exploit.

2. **The Random Forest does not beat Logistic Regression.** The
   theoretical advantage of trees — capturing feature interactions —
   does not pay off when the underlying signal is essentially
   linear in the features.

3. **The high cross-validation variance is informative.** With ~50
   hours per fold, a single quiet weekend or atypical holiday
   stretch shifts F1 by 30 points. The mean is honest, but no single
   fold's number should be trusted. **This is exactly what
   cross-validation is designed to reveal.**

Write this up in your notebook. Engineering teams that ship ML
where a simple rule would do are wasting effort that could have
gone elsewhere. Recognising when ML is not the answer is part of
the job.

---

## When You're Done

Whatever stage you reached, write down — for yourself — answers to:

1. What was your Tier 1 baseline F1?
2. What was your Tier 2 LogReg F1 ± std?
3. What was your Tier 3 Random Forest F1 ± std?
4. Which features did the Random Forest lean on most?
5. Did you choose precision or recall as the more important metric
   for this application? Why?
6. Compare your three F1 numbers. Did the more complex model win?
   If not, why not — and what would you tell a manager who wanted
   you to "use deep learning to make it better"?

We will discuss in the wrap-up.

---

## If You Finish Early

A few directions to explore on your own. Pick one:

- **Inspect a single tree.** Print one tree from the forest with
  `sklearn.tree.export_text(rf.estimators_[0])`. Read the rules
  the algorithm learned. Do they look sensible?
- **Sweep the decision threshold.** A `LogisticRegression` model
  has a `predict_proba` method. By default, sklearn predicts
  `1` whenever the probability exceeds 0.5. Try 0.3 (more
  aggressive — more recall, less precision) and 0.7 (more
  conservative — more precision, less recall). Plot the precision
  and recall as you sweep the threshold from 0.1 to 0.9. This is
  a precision-recall curve; it shows the trade-off you defended
  in writing.
- **Try an aggressive label.** Re-derive the label as `iaq > 150`
  (only flag *severe* air quality). The classes become much more
  imbalanced — most hours are `wait`. Re-train and check what
  happens to accuracy versus F1. This is the class-imbalance
  trap from the lecture, on your own data.
- **Add the lux signal.** Light correlates with daytime activity.
  Add `lux`, `lux_lag_1h`, `lux_lag_6h` as features. Does the
  Random Forest lean on them? Does F1 improve?

These are not required. They are things you would do if this were
your real engineering project.
