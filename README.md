# bedloop

[![ci](https://github.com/ranjithguggilla/bedloop/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjithguggilla/bedloop/actions/workflows/ci.yml)

A readmission model for diabetic inpatients that I tried to build the way a hospital would have to defend it. It predicts which discharges will come back within 30 days, validates on patients the model has never seen, checks that the probabilities mean what they say, audits the call list by race, sex and age, and then prices the whole thing against a care team that can only phone 60 people a day.

The short version: a boosted model reaches a test ROC-AUC of 0.664, which is modest, and I think that is the honest ceiling for administrative data of this kind. It still beats a LACE-style score by a wide margin where it matters operationally. A team calling 20% of discharges reaches 37.8% of the readmissions with the model and 26.4% with LACE, which under my stated cost assumptions is worth about $4.1 million a year more on a 300-discharge-a-day system. Splitting by patient instead of by encounter did not change the score measurably, and I report that as it came out.

## Results

All numbers come from `outputs/metrics.json`, written by `bedloop run`.

### Data and split

| item | value |
|---|---|
| encounters in the file | 101,766 |
| removed: discharged dead or to hospice | 2,423 (1.8% of them were readmitted) |
| encounters used | 99,343 from 69,990 patients |
| patients with more than one stay | 16,341 (one patient has 40) |
| 30-day readmission rate | 11.39% |
| training | 79,502 encounters, 55,992 patients |
| test | 19,841 encounters, 13,998 patients, none shared with training |

### Model comparison

Candidates run from a one-feature LACE-style logistic up to gradient boosting. I selected on 5-fold cross-validation grouped by patient inside the training set, then took the simplest model within one standard error of the best log loss. Boosting beat the next candidate by more than one standard error (0.0036 against 0.0023), so it ships.

| model | CV log loss | CV std. error | CV AUC | test log loss | test AUC | test ECE |
|---|---|---|---|---|---|---|
| lace_only | 0.3511 | 0.0024 | 0.5740 | 0.3515 | 0.5756 | 0.0043 |
| compact_logit | 0.3392 | 0.0021 | 0.6584 | 0.3397 | 0.6489 | 0.0092 |
| full_logit | 0.3381 | 0.0022 | 0.6617 | 0.3381 | 0.6542 | 0.0062 |
| boosting | 0.3345 | 0.0023 | 0.6723 | 0.3357 | 0.6643 | 0.0039 |

![model comparison](assets/model_comparison.png)

Intervals below come from resampling whole patients 300 times, because a patient's stays are correlated and resampling rows would make every interval too narrow.

| quantity on the test patients | estimate | 95% interval |
|---|---|---|
| boosting ROC-AUC | 0.6643 | 0.648 to 0.678 |
| gain over LACE-style | +0.0887 | +0.073 to +0.104 |
| gain over the compact logistic | +0.0154 | +0.010 to +0.021 |

### What a call list reaches

The care team in my scenario can call 60 of 300 daily discharges, a 20% list.

| list size | model precision | model recall | model lift | LACE precision | LACE recall |
|---|---|---|---|---|---|
| 5% | 0.319 | 0.140 | 2.79 | 0.163 | 0.072 |
| 10% | 0.264 | 0.231 | 2.31 | 0.158 | 0.139 |
| 20% | 0.216 | 0.378 | 1.89 | 0.151 | 0.264 |
| 30% | 0.192 | 0.504 | 1.68 | 0.148 | 0.389 |

At 20%, model precision is 0.216 (0.198 to 0.232) against 0.151 (0.141 to 0.166) for LACE. I also replayed the test fold as 66 days of 300 discharges and filled each day's 60 calls from a bounded heap: the model reaches 12.7 of the 34.2 readmissions that occur on an average day, LACE reaches 9.2 and a random list reaches 6.7.

![capacity curve](assets/capacity_curve.png)

### Calibration

The risk scores are close to the observed rates in every decile (ECE 0.0039). Isotonic recalibration fitted on out-of-fold training scores made it slightly worse on the test patients (ECE 0.0047), so the shipped model uses its raw output.

![calibration](assets/calibration.png)

### Splitting by encounter or by patient

41.4% of test encounters in a random row split belong to a patient who also sits in training. I expected that to flatter the score. Over five seeds it did not:

| model | patient split AUC | row split AUC |
|---|---|---|
| boosting | 0.6758 (sd 0.0044) | 0.6711 (sd 0.0045) |
| full_logit | 0.6618 (sd 0.0046) | 0.6587 (sd 0.0050) |

The difference is inside the seed noise and points the wrong way for a leak. These features are visit counts and diagnosis groups, not identifiers, so there is little for a model to memorise. I still split by patient, since that is the setting the model will meet and it costs nothing.

![split study](assets/split_study.png)

Two other checks:

- Leaving the 2,423 death and hospice discharges in lifts the AUC on all rows to 0.6815, against 0.6776 on the eligible rows only. Small, but those patients cannot be readmitted, so the lift is not real.
- Training on lower encounter ids and testing on higher ones, the only time ordering the file offers, gives an AUC of 0.6648. The ids are a rough proxy for time and 25.5% of test encounters still belong to a patient seen earlier, so I treat this as a sanity check and not as a forward-in-time validation.

### Decision curve and money

Assumptions, all in `src/bedloop/config.py` and none of them measured here: a readmission costs $15,000, a call with follow-up costs $250, and a call prevents 20% of the readmissions it reaches. Under those numbers a call pays for itself above a risk of 8.3%.

| list of 3,968 calls (20%) | readmissions reached | net per 1,000 discharges | 95% interval | net per year at 300 discharges a day |
|---|---|---|---|---|
| boosting | 856 | $79,431 | $70,394 to $90,431 | $8.70M |
| LACE-style | 611 | $42,387 | $34,927 to $50,562 | $4.64M |
| random | 471 | $21,219 | $14,323 to $28,116 | $2.32M |

The model minus LACE difference is $28,084 to $45,434 per 1,000 discharges. 60.4% of discharges are above the 8.3% break-even risk, so the economics would justify a much longer list than the team can phone. An unconstrained list would net $12.76M a year, about $4.1M more than the 20% list. In other words capacity, not model quality, is the binding limit here. At the model's precision a call still breaks even if it prevents only 7.7% of the readmissions it reaches; a random list needs 14.0%.

![decision curve](assets/decision_curve.png)

The sensitivity grid varies the two assumptions I am least sure of. The list loses money only in the corner where calls prevent 10% of readmissions and a readmission costs $8,000 (-$1.70M a year).

![economics grid](assets/economics_grid.png)

### Audit by group

Using one global cut that calls 20% of the test patients:

| race | n | share called | share of readmissions reached | precision | observed rate |
|---|---|---|---|---|---|
| Caucasian | 14,837 | 0.202 | 0.385 | 0.226 | 0.119 |
| AfricanAmerican | 3,769 | 0.209 | 0.352 | 0.171 | 0.102 |
| Hispanic | 413 | 0.194 | 0.457 | 0.262 | 0.111 |
| Unknown | 421 | 0.119 | 0.297 | 0.220 | 0.088 |
| Other | 278 | 0.173 | 0.407 | 0.229 | 0.097 |
| Asian | 123 | 0.081 | 0.200 | 0.200 | 0.081 |

Black patients are called at the same rate as white patients but the list reaches a slightly smaller share of their readmissions (0.352 against 0.385), and precision is lower because their observed rate is lower. Predictions are mildly high for them (observed over predicted 0.90). The four smallest groups have between 10 and 46 readmissions each, so I would not read anything into their rows. By age, the list reaches 0.549 of readmissions under 40 and 0.325 over 80. By sex it reaches 0.405 for women and 0.349 for men. I did not apply any correction. Race and sex stay out of the explanations shown on screen.

![audit](assets/fairness.png)

### Who comes back

`outputs/table1.csv` holds the full cohort table. The clearest contrast is where the patient goes next: 27.1% of readmitted patients were discharged to a facility against 17.7% of the others, and 49.5% went home against 62.1%.

## Architecture

```
 diabetic_data.csv.gz
         |
         v
  drop death / hospice discharges ----> 99,343 encounters, 69,990 patients
         |
         v
  features (ICD-9 groups by bisect, Charlson points, LACE-style score)
         |
         v
  split by patient: 80% train / 20% test
         |
         +--> grouped 5-fold CV on train --> one-standard-error rule --> shipped model
         |
         v
  fit all candidates on train, score test
         |
         +--> patient-cluster bootstrap intervals
         +--> calibration, isotonic check
         +--> split-by-row / expired / id-ordered studies
         +--> group audit at 20% capacity
         +--> decision curve, money, sensitivity grid
         +--> daily call list (bounded min-heap)
         |
         v
  outputs/ (metrics.json, tables, model.joblib)  -->  assets/*.png  -->  Gradio app
```

## Installation

```bash
git clone https://github.com/ranjithguggilla/bedloop.git
cd bedloop
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Python 3.11 or newer. The pinned versions are the ones the results above were produced with.

## Usage

1. Run the study. It reads the compressed data file in `data/` and takes about a minute and a half.

   ```bash
   bedloop run
   ```

   Use `--bootstrap 50` for quicker intervals or `--sample 5000` for a smoke run.

2. Redraw the figures from the saved outputs.

   ```bash
   bedloop charts
   ```

3. Open the demo, which scores one discharge and lists the inputs moving the risk the most.

   ```bash
   bedloop app
   ```

4. Score from Python without the browser.

   ```python
   import joblib
   from bedloop.app import assess

   bundle = joblib.load("outputs/model.joblib")
   print(assess(bundle, number_inpatient=3.0, number_emergency=2.0, time_in_hospital=9.0))
   ```

## Configuration

Everything an operator might change sits in `src/bedloop/config.py`.

| setting | default | meaning |
|---|---|---|
| `SEED` | 11 | split, bootstrap and model seed |
| `NON_READMITTABLE_DISPOSITIONS` | 11, 13, 14, 19, 20, 21 | discharge codes for death and hospice |
| `Economics.cost_per_readmission` | 15,000 | dollars avoided per prevented readmission |
| `Economics.cost_per_outreach` | 250 | dollars per call and follow-up |
| `Economics.effect_of_outreach` | 0.20 | share of reached readmissions a call prevents |
| `Economics.calls_per_day` | 60 | care-team capacity |
| `Economics.discharges_per_day` | 300 | discharge volume, which sets the list share |

## Output structure

```
outputs/
  metrics.json               every number quoted in this README
  table1.csv                 cohort table split by outcome
  calibration_table.csv      decile calibration of the shipped model
  decision_curve.csv         net benefit by threshold
  economics_sensitivity.csv  net saving across effect and cost assumptions
  split_study.csv            patient versus row split, five seeds
  audit_race.csv, audit_gender.csv, audit_age_band.csv
  test_predictions.csv       held-out scores used for the charts
  model.joblib               shipped pipeline, reference values, call threshold (not committed)
assets/                      the figures used above
```

## Project structure

```
bedloop/
  data/diabetic_data.csv.gz
  src/bedloop/
    config.py       constants and economics assumptions
    data.py         loading, target, exclusions
    icd9.py         bisect lookup of diagnosis groups, Charlson points
    features.py     model inputs and the LACE-style score
    splits.py       patient, row and id-ordered splits
    models.py       candidate pipelines
    evaluate.py     metrics, cluster bootstrap, capture, net benefit
    worklist.py     bounded min-heap call list
    economics.py    value of a list under stated assumptions
    fairness.py     group audit
    table1.py       cohort table
    pipeline.py     the whole study
    charts.py       figures
    scoring.py      single-discharge scoring and occlusion reasons
    app.py          Gradio interface
    cli.py          bedloop run | charts | app
  tests/
  .github/workflows/ci.yml
```

## Technical details

- Preprocessing sits inside each sklearn pipeline, so scaling, category frequency cut-offs and encodings are refit on training rows only. Missing categories become explicit levels. The weight column is dropped because 97% of it is empty.
- Diagnosis codes are mapped to groups with a sorted range table and `bisect`; a linear scan is kept as a reference and the tests check both agree on every code in the file. The comorbidity part of the LACE-style score uses Charlson weights over the three recorded diagnoses.
- The LACE-style score is an approximation. Emergency visits are counted over the previous year because that is what the file holds, not six months, and comorbidity comes from three diagnosis fields.
- The model is scikit-learn's `HistGradientBoostingClassifier` (250 iterations, depth 4, learning rate 0.05, L2 2.0, 80 samples per leaf) with native categorical handling.
- Reasons shown in the app come from occlusion: set one input back to the typical training value and report how far the risk moves. Race and sex are never shown as reasons.
- The daily call list uses a bounded min-heap, O(n log k) per day, and the pipeline checks it picks the same patients as a full sort.
- Net benefit follows the usual decision-curve definition, implemented directly in `evaluate.py`.

Limits worth stating. The data cover 1999 to 2008 at 130 US hospitals and treatment has moved on. A readmission here is any return within the data, not every return to any hospital. The economics rest on three assumptions I could not measure, and the 20% call effect in particular would need a trial. This is a research project built on public data and is not a clinical device.

## Testing

```bash
pytest --cov=bedloop
ruff check .
```

58 tests cover the diagnosis lookup against a linear reference, the exclusion and target definitions, the LACE components, split disjointness, calibration and net-benefit arithmetic, whole-patient resampling in the bootstrap, heap behaviour with ties, the economics identities, every candidate model including unseen categories, an end-to-end run on a subsample, chart rendering, the scoring function behind the app and the command line. Coverage is 98%. CI runs lint and tests on every push and, on `main`, reruns the study and uploads the model and metrics as a build artifact.

## Dataset

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., and Clore, J. N. (2014), "Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records", BioMed Research International. The data are the Diabetes 130-US Hospitals for Years 1999-2008 set from the UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/296), licensed CC BY 4.0. The copy in `data/` is the original `diabetic_data.csv`, gzipped, taken from the public GitHub mirror https://github.com/Sangha05/Diabetes_Readmission.

## License

MIT, see `LICENSE`.
