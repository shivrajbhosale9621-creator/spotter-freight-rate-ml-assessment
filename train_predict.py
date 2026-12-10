"""Spotter Labs freight rate assessment: final build.

Trains on Jan-Oct 2025 clean rows, predicts the 12,000 Nov-Dec validation
loads, and builds the December chart for the fixed Lexington to Fort Wayne
lane. Run from this folder:  python train_predict.py
Outputs: validation_predictions.csv, candidate_december.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

# 1. Load raw data
train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
valid = pd.read_csv("data/validation.csv", parse_dates=["date"])
dec = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
template = pd.read_csv("data/validation_predictions_template.csv")
dec = dec.drop(columns=["predicted_rate"], errors="ignore")  # stale v1 values, regenerated below

# 2. Manual steps: negative weight is a sign flip; add calendar features
for df in (train, valid, dec):
    df["weight"] = df["weight"].abs()
    df["days_since_start"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days
    df["day_of_week"] = df["date"].dt.day_name()

# Clean training band: corrupted labels sit outside rate_per_mile 1.2-3.6
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
train_clean = train[train["rate_per_mile"].between(1.2, 3.6)].copy()
print("train rows:", len(train), "| clean rows:", len(train_clean))

# December rows have no market_index: same-date mean from validation rows
daily_market = valid.groupby("date")["market_index"].mean()
dec["market_index"] = dec["date"].map(daily_market)

# 3. Fit the pipeline on Jan-Oct clean rows only.
#    Validation learns nothing: medians and city values come from train.
feature_cols = ["distance", "weight", "market_index", "equipment",
                "pickup", "delivery", "days_since_start"]
prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), ["distance", "weight", "market_index"]),
    ("eq", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
    ("ct", TargetEncoder(target_type="continuous", random_state=42), ["pickup", "delivery"]),
    ("date", "passthrough", ["days_since_start"]),
])
# TargetEncoder learns each city's value from rate_per_mile
X_full = prep.fit_transform(train_clean[feature_cols], train_clean["rate_per_mile"])
cols = prep.get_feature_names_out()
X_full = pd.DataFrame(X_full, columns=cols, index=train_clean.index)

def add_dow(X, df):
    # Day of week is a cycle, not a rising scale: one-hot it
    dow = pd.get_dummies(df["day_of_week"], prefix="dow").astype(float)
    dow.index = X.index
    return pd.concat([X, dow], axis=1)

X_full = add_dow(X_full, train_clean)
y_full = train_clean["posted_rate"]
print("final train shape:", X_full.shape)

def transform(df):
    X = pd.DataFrame(prep.transform(df[feature_cols]), columns=cols, index=df.index)
    X = add_dow(X, df)
    return X.reindex(columns=X_full.columns, fill_value=0)

X_valid = transform(valid)
X_dec = transform(dec)
print("validation shape:", X_valid.shape, "| december shape:", X_dec.shape)

# 4. Final models: A uses city features, B drops them for unseen cities
model_a = HistGradientBoostingRegressor(random_state=42)
model_a.fit(X_full, y_full)
city_cols = ["ct__pickup", "ct__delivery"]
model_b = HistGradientBoostingRegressor(random_state=42)
model_b.fit(X_full.drop(columns=city_cols), y_full)

# 5. Route: both cities seen in train -> Model A, any unseen city -> Model B
known = (valid["pickup"].isin(set(train_clean["pickup"]))
         & valid["delivery"].isin(set(train_clean["delivery"])))
print("rows to Model A:", int(known.sum()), "| rows to Model B:", int((~known).sum()))
pred = np.empty(len(valid))
pred[known.values] = model_a.predict(X_valid[known])
pred[~known.values] = model_b.predict(X_valid[~known].drop(columns=city_cols))
pred = np.clip(pred, 1, None)  # rates must be positive

# 6. Save predictions in template order, then verify the format
out = template[["load_id"]].copy()
out["predicted_rate"] = out["load_id"].map(dict(zip(valid["load_id"], pred)))
assert list(out.columns) == ["load_id", "predicted_rate"]
assert len(out) == 12000, len(out)
assert out["predicted_rate"].notna().all()
assert (out["predicted_rate"] > 0).all()
out.to_csv("validation_predictions.csv", index=False)
print("rows:", len(out), "| NaN:", int(out["predicted_rate"].isna().sum()),
      "| min:", round(out["predicted_rate"].min(), 2),
      "| max:", round(out["predicted_rate"].max(), 2))

# 7. December chart: fixed lane, only the date (and its market) changes
dec["predicted_rate"] = model_a.predict(X_dec)
print("december range:", round(dec["predicted_rate"].min(), 2),
      "-", round(dec["predicted_rate"].max(), 2))
plt.figure(figsize=(10, 5))
plt.plot(dec["date"], dec["predicted_rate"], marker="o", linewidth=2)
plt.title("Predicted rate: Lexington to Fort Wayne, Dry Van, 32,000 lb, Dec 2025")
plt.xlabel("Date")
plt.ylabel("Predicted rate ($)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("candidate_december.png", dpi=150)
print("saved candidate_december.png")
