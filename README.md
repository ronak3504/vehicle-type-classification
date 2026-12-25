# Vehicle Type Classification

An end-to-end machine learning project that predicts which of three classes a vehicle belongs to
from 20 numeric specifications, such as engine size, dimensions, weight and fuel efficiency. It
includes a leakage-safe training pipeline, a command-line predictor, a Streamlit app and
automated tests.

## Results

The selected model is a regularised **logistic regression**. On 1,500 vehicles held out from all
tuning and model selection, it scored:

| Accuracy | Macro F1 | ROC-AUC (one-vs-rest) |
|---|---|---|
| **0.879** | **0.879** | **0.969** |

With 1,500 vehicles, the accuracy is uncertain by about ±0.016. Class 0 is the hardest to
recognise (F1 0.82, against 0.89 for Class 1 and 0.92 for Class 2).

Five-fold cross-validation on the other 6,000 vehicles was used to choose the model:

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| **Logistic regression** | **0.896 ± 0.007** | **0.896** |
| Random forest | 0.890 ± 0.005 | 0.890 |
| Decision tree | 0.869 ± 0.008 | 0.870 |
| Naive Bayes (PCA-whitened) | 0.868 ± 0.009 | 0.868 |
| Baseline (most common class) | 0.339 | 0.169 |

Full results are in [reports/](reports). Scores from earlier experiments are in
[reports/historical](reports/historical/README.md).

## Setup

Requires Python 3.12 or newer. Run everything from the project folder.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # add tests and notebooks: requirements-dev.txt
```

## Train

The dataset is not included. Place it at `data/vehicle_train_10000.csv` (columns are described in
[data/README.md](data/README.md)), then run:

```bash
python -m vehicle_type.train
```

This takes a few minutes and uses half the CPU cores; change that with `--jobs`. For a quick check
that everything works, use tiny searches and separate output folders:

```bash
python -m vehicle_type.train --quick --folds 2 --model-dir quick/models --reports-dir quick/reports
```

Training writes:

| File | Contents |
|---|---|
| `models/model.joblib`, `models/metadata.json` | Model, input ranges and holdout metrics (ignored by git) |
| `reports/model_comparison.csv` | Cross-validation scores and best settings for every candidate |
| `reports/metrics.json` | Holdout scores, per-class scores and confusion matrix for the selected model |

## Run the app

```bash
streamlit run app.py
```

Start from a typical vehicle, edit its specifications and see the probability of each class.
Without a trained model, the app shows how to create one.

## Predict from the command line

```bash
python -m vehicle_type.predict vehicles.csv --output predictions.csv
```

The input needs the 20 feature columns. Impossible values are rejected, and values outside the
training range are flagged in a `warnings` column.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use synthetic data, so they run without the dataset.

## How it works

1. **Clean:** validate the columns and drop duplicates. A quarter of the source rows are exact
   copies, which would otherwise land on both sides of a split and inflate the scores.
2. **Split:** set aside 20% of vehicles as a holdout, keeping the class balance.
3. **Compare:** tune each model with 5-fold cross-validation on the other 80%. Scaling and PCA
   are refitted inside every fold.
4. **Evaluate:** score the best model on the holdout.
5. **Save:** refit it on all vehicles for the app.

## Limitations

- **The classes have no official names.** The dataset only calls them 0, 1 and 2. Based on
  average values, our interpretation is:
  - Class 0: smallest engines and best fuel efficiency (compact-like)
  - Class 1: largest and heaviest, with the longest braking distance (SUV-like)
  - Class 2: most powerful, lightest and quickest to 100 km/h (sporty)
- **The data appears to be synthetic.** Every vehicle has both a fuel tank and a large battery, and
  many values are clipped at fixed limits. Do not rely on predictions for real vehicles.
- Search ranges came from earlier experiments on the same dataset, so holdout scores may be
  slightly optimistic.
- Specifications are strongly related, so unrealistic combinations can give confident but
  meaningless predictions.

## Project structure

```text
app.py                   Streamlit app
src/vehicle_type/        config, features, data, models, train, predict
tests/                   pytest suite
notebooks/               exploratory data analysis
reports/                 current metrics and historical results
data/, models/           local files, ignored by git
```
