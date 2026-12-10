# Freight Rate Prediction (Spotter Labs ML Assessment)

Predicts `posted_rate` for 12,000 validation loads (Nov-Dec 2025) from
48,000 labeled loads (Jan-Oct 2025), and builds the December chart for the
fixed Lexington to Fort Wayne lane.

## How to run

```bash
pip install -r requirements.txt
python train_predict.py
```

Outputs, written in this folder:

- `validation_predictions.csv`: `load_id,predicted_rate`, 12,000 rows in
  template order, all rates positive. The script asserts the format
  before writing.
- `candidate_december.png`: predicted December rates for Lexington to
  Fort Wayne, 360 miles, Dry Van, 32,000 lb.

Expected console output: clean rows 47325, shapes (47325, 16),
(12000, 16), (31, 16), routing 10553 rows to Model A and 1447 to Model B,
NaN 0.

## Approach in brief

- Time split only (train Jan-Sep, test Oct) because validation is in the
  future.
- Training keeps rate per mile between 1.2 and 3.6; labels outside that
  band are corrupted and excluded, not repaired.
- `quote_signal` dropped: its monthly correlation with rate per mile flips
  sign (+0.99 / -0.99 / -0.02 in August), and validation matches the
  no-signal month.
- Negative weights treated as sign flips (absolute value). Missing values
  filled with training medians only.
- Features: distance, weight, market_index, equipment one-hot, pickup and
  delivery target encoding (learned from rate per mile), days since
  2025-01-01, day-of-week one-hot. 16 features total.
- Model A: HistGradientBoosting on all features. Model B: same model
  without city columns, used for the 1,447 validation rows with an unseen
  city. October clean MAE: Model A 58.63, Model B 69.95, distance-only
  baseline 132.00.
- December market values: same-date mean of validation `market_index`,
  since December inputs carry none.

## Data

`data/train_test.csv`, `data/validation.csv`,
`data/december_chart_inputs.csv`, `data/validation_predictions_template.csv`
(as provided with the assessment).
