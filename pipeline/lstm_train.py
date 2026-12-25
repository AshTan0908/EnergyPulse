"""
lstm_train.py - EnergyPulse model training stage.

Reads data/processed_prices.csv, trains an LSTM to predict whether Brent closes
higher tomorrow, compares it honestly against two simple baselines, and saves the
model plus a results report.

Pipeline position:  fetch_data.py -> preprocess.py -> lstm_train.py -> generate_signal.py

Install once:   pip install torch keras scikit-learn matplotlib joblib
Run:            python pipeline/lstm_train.py
"""

import os

# Keras is the friendly, scikit-learn-like layer we write the model in.
# PyTorch does the actual maths underneath. This line MUST come before "import keras".
os.environ.setdefault("KERAS_BACKEND", "torch")

import json
from datetime import datetime
from pathlib import Path

import joblib
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


# =============================================================================
# SETTINGS - everything you might want to change lives here
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed_prices.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
RUN_NAME = "v1"      # change this (v2, v3...) whenever you change a setting, so old results aren't overwritten

# The columns the model is allowed to learn from. Only relative features (returns,
# volatility) - never raw prices or raw moving averages (see the explainer for why).
# Column names below match preprocess_simple.py. If you use the full preprocess.py,
# the volatility columns are called brent_vol_22d etc. - edit the names to match.
FEATURES = [
    "brent_ret_1d", "wti_ret_1d", "henry_hub_ret_1d",
    "brent_vol_22d", "wti_vol_22d", "henry_hub_vol_22d",
]
TARGET = "target_brent_up"

WINDOW = 30          # how many past trading days the LSTM looks at for each prediction
TRAIN_SHARE = 0.70   # oldest 70% of days for training
VAL_SHARE = 0.15     # next 15% for validation; the newest 15% is the test set
EPOCHS = 50          # maximum passes over the training data (early stopping usually ends sooner)
BATCH_SIZE = 32
SEED = 42

keras.utils.set_random_seed(SEED)   # same seed -> (very nearly) the same results every run


# =============================================================================
# STEP 1 - Load the processed data
# =============================================================================
df = pd.read_csv(PROCESSED_PATH, parse_dates=["period"])

missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
if missing:
    raise KeyError(f"processed_prices.csv is missing {missing}. "
                   f"Columns it does have: {list(df.columns)}")

df = df.sort_values("period").reset_index(drop=True)
print(f"STEP 1: loaded {len(df)} rows, {df['period'].min().date()} -> {df['period'].max().date()}")


# =============================================================================
# STEP 2 - Split by TIME, not randomly
# Train on the past, tune on the "recent past", test on the most recent data
# the model has never seen. No shuffling - shuffling would let the model
# learn from the future.
# =============================================================================
n_rows = len(df)
train_end = int(n_rows * TRAIN_SHARE)
val_end = int(n_rows * (TRAIN_SHARE + VAL_SHARE))

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

print("STEP 2:")
for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
    print(f"  {name:<10} {len(part):>5} rows  {part['period'].min().date()} -> {part['period'].max().date()}")


# =============================================================================
# STEP 3 - Scale the features (fit on TRAINING data only)
# StandardScaler turns every feature into "how many standard deviations from its
# usual value", so returns (~0.01) and volatility (~0.02) end up on the same scale.
# =============================================================================
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[FEATURES])   # learn mean/std from train only...
X_val = scaler.transform(val_df[FEATURES])            # ...then apply those same numbers
X_test = scaler.transform(test_df[FEATURES])          # to validation and test

y_train = train_df[TARGET].to_numpy()
y_val = val_df[TARGET].to_numpy()
y_test = test_df[TARGET].to_numpy()

print(f"STEP 3: scaled {len(FEATURES)} features using training-period mean and std")


# =============================================================================
# STEP 4 - Turn rows into 30-day sequences for the LSTM
# Each sample = the last WINDOW days of features; its label = the target on the
# LAST of those days (i.e. "after seeing these 30 days, does Brent rise tomorrow?").
# =============================================================================
def make_sequences(X, y, window):
    """Turn daily rows into overlapping windows of `window` days."""
    X_seq, y_seq = [], []
    for end in range(window - 1, len(X)):
        X_seq.append(X[end - window + 1 : end + 1])   # days end-29 ... end
        y_seq.append(y[end])                          # label for day `end`
    return np.array(X_seq), np.array(y_seq)


X_train_seq, y_train_seq = make_sequences(X_train, y_train, WINDOW)
X_val_seq, y_val_seq = make_sequences(X_val, y_val, WINDOW)
X_test_seq, y_test_seq = make_sequences(X_test, y_test, WINDOW)

print(f"STEP 4: train {X_train_seq.shape}, validation {X_val_seq.shape}, test {X_test_seq.shape}")
print("        (shape = samples, days per sample, features per day)")


# =============================================================================
# STEP 5 - Baselines: the scores the LSTM has to beat
# Both are scored on exactly the same test days as the LSTM (the LSTM can't make a
# prediction for the first WINDOW-1 test days, so those are skipped for everyone).
# =============================================================================
y_test_eval = y_test[WINDOW - 1:]

# Baseline A: the better of "always say UP" and "always say DOWN" on the test days.
# Deliberately strict - it's the best score you could get with zero skill.
test_up_share = y_test_eval.mean()
baseline_acc = max(test_up_share, 1 - test_up_share)
baseline_label = "UP" if test_up_share >= 0.5 else "DOWN"

# Baseline B: logistic regression on today's features only (the IBM DS Course 9 model).
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
log_reg_acc = accuracy_score(y_test_eval, log_reg.predict(X_test[WINDOW - 1:]))

print("STEP 5:")
print(f"  'always predict {baseline_label}' accuracy: {baseline_acc:.1%}")
print(f"  logistic regression accuracy:    {log_reg_acc:.1%}")


# =============================================================================
# STEP 6 - Build the LSTM
# =============================================================================
model = keras.Sequential([
    keras.Input(shape=(WINDOW, len(FEATURES))),
    keras.layers.LSTM(32),                            # reads the 30 days in order, keeps a "memory"
    keras.layers.Dropout(0.2),                        # randomly switches off 20% of signals while training
    keras.layers.Dense(1, activation="sigmoid"),      # squashes the output into a probability 0-1
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
print("STEP 6:")
model.summary()


# =============================================================================
# STEP 7 - Train, stopping early once validation stops improving
# =============================================================================
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,                 # allow 5 epochs without improvement before stopping
    restore_best_weights=True,  # then roll back to the best epoch, not the last one
)

history = model.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=2,
)
epochs_run = len(history.history["loss"])
best_epoch = int(np.argmin(history.history["val_loss"])) + 1
print(f"STEP 7: trained for {epochs_run} epochs, best validation loss at epoch {best_epoch}")


# =============================================================================
# STEP 8 - Evaluate on the TEST set (only now, only once)
# =============================================================================
test_prob = model.predict(X_test_seq, verbose=0).ravel()
test_pred = (test_prob >= 0.5).astype(int)
lstm_acc = accuracy_score(y_test_seq, test_pred)

# Rough "luck" band: with this many test days, accuracy wobbles about this much by chance.
noise_band = 2 * np.sqrt(baseline_acc * (1 - baseline_acc) / len(y_test_seq))

print("STEP 8: results on", len(y_test_seq), "test days")
print(f"  always-{baseline_label} baseline: {baseline_acc:.1%}")
print(f"  logistic regression:   {log_reg_acc:.1%}")
print(f"  LSTM:                  {lstm_acc:.1%}")
print(f"  (differences smaller than about +/-{noise_band:.1%} could just be luck)")
print(f"  LSTM predicted UP on {test_pred.mean():.1%} of test days")
print("  confusion matrix (rows = actual DOWN/UP, columns = predicted DOWN/UP):")
print(confusion_matrix(y_test_seq, test_pred))
print(classification_report(y_test_seq, test_pred, target_names=["down", "up"], zero_division=0))

# The bar to clear is whichever simple method did better.
bar = max(baseline_acc, log_reg_acc)
margin = lstm_acc - bar
if margin <= 0:
    verdict = "LSTM did NOT beat the simpler methods."
elif margin < noise_band:
    verdict = "LSTM is slightly ahead of the simpler methods, but by less than the luck band - not a real edge yet."
else:
    verdict = "LSTM beats the simpler methods by more than the luck band - promising; confirm it with walk-forward testing before claiming it."
print("  VERDICT:", verdict)


# =============================================================================
# STEP 9 - Save the model, the scaler, the results and a training chart
# =============================================================================
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / f"lstm_brent_{RUN_NAME}.keras"
scaler_path = MODEL_DIR / f"scaler_{RUN_NAME}.joblib"
model.save(model_path)
joblib.dump(scaler, scaler_path)   # generate_signal.py needs the SAME scaler later

results = {
    "run_name": RUN_NAME,
    "trained_at": datetime.now().isoformat(timespec="seconds"),
    "features": FEATURES,
    "window": WINDOW,
    "train_period": [str(train_df["period"].min().date()), str(train_df["period"].max().date())],
    "val_period": [str(val_df["period"].min().date()), str(val_df["period"].max().date())],
    "test_period": [str(test_df["period"].min().date()), str(test_df["period"].max().date())],
    "test_days": int(len(y_test_seq)),
    "epochs_run": epochs_run,
    "best_epoch": best_epoch,
    "baseline_accuracy": round(float(baseline_acc), 4),
    "logistic_regression_accuracy": round(float(log_reg_acc), 4),
    "lstm_accuracy": round(float(lstm_acc), 4),
    "luck_band": round(float(noise_band), 4),
    "lstm_share_predicted_up": round(float(test_pred.mean()), 4),
    "verdict": verdict,
}
results_path = REPORT_DIR / f"lstm_results_{RUN_NAME}.json"
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)

epoch_numbers = range(1, epochs_run + 1)
plt.figure(figsize=(8, 5))
plt.plot(epoch_numbers, history.history["loss"], label="training loss")
plt.plot(epoch_numbers, history.history["val_loss"], label="validation loss")
plt.axhline(np.log(2), linestyle=":", color="red", label="coin-flip level (0.693)")
plt.axvline(best_epoch, linestyle="--", color="grey", label=f"best epoch ({best_epoch})")
plt.xlabel("epoch")
plt.ylabel("loss (lower is better)")
plt.title(f"LSTM training - {RUN_NAME}")
plt.legend()
plt.tight_layout()
chart_path = REPORT_DIR / f"lstm_loss_{RUN_NAME}.png"
plt.savefig(chart_path, dpi=150)
plt.close()

print("STEP 9: saved")
for path in [model_path, scaler_path, results_path, chart_path]:
    print("  ", path)
