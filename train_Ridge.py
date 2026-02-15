import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import joblib
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH

train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

if not os.path.exists(train_path) or not os.path.exists(test_path) or not os.path.exists(pkl_path):
    raise FileNotFoundError("Required files not found!")

loaded_processor = joblib.load(pkl_path)
df = pd.read_csv(train_path)

y = df['price_log']
exclude_cols = ['id', 'price', 'price_log']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols]

if X.isnull().sum().sum() > 0:
    X = X.fillna(0)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

baseline_model = Ridge(alpha=1.0)
print("Training Ridge Regression (Baseline)...")
baseline_model.fit(X_train, y_train)

def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    real_prices = np.expm1(unscaled)
    return real_prices.flatten()

y_train_pred_scaled = baseline_model.predict(X_train)
y_val_pred_scaled = baseline_model.predict(X_val)

y_train_real = get_real_prices(y_train.values)
y_train_pred_real = get_real_prices(y_train_pred_scaled)
y_val_real = get_real_prices(y_val.values)
y_val_pred_real = get_real_prices(y_val_pred_scaled)

train_rmse = np.sqrt(mean_squared_error(y_train_real, y_train_pred_real))
train_mae = mean_absolute_error(y_train_real, y_train_pred_real)
train_r2 = r2_score(y_train_real, y_train_pred_real)

val_rmse = np.sqrt(mean_squared_error(y_val_real, y_val_pred_real))
val_mae = mean_absolute_error(y_val_real, y_val_pred_real)
val_r2 = r2_score(y_val_real, y_val_pred_real)

print("=" * 50)
print("BASELINE (RIDGE) EVALUATION RESULTS")
print("=" * 50)
print(f"Training Metrics:")
print(f"  RMSE: {train_rmse:.2f} TRY")
print(f"  MAE:  {train_mae:.2f} TRY")
print(f"  R2:   {train_r2:.4f}")
print("-" * 20)
print(f"Validation Metrics:")
print(f"  RMSE: {val_rmse:.2f} TRY")
print(f"  MAE:  {val_mae:.2f} TRY")
print(f"  R2:   {val_r2:.4f}")
print("=" * 50)

print("Preparing submission file...")
test_df = pd.read_csv(test_path)
X_test = test_df[feature_cols].fillna(0)

test_preds_log_scaled = baseline_model.predict(X_test)
test_preds_real = get_real_prices(test_preds_log_scaled)

submission = pd.DataFrame()
id_col = 'id' if 'id' in test_df.columns else 'ID'
submission['ID'] = test_df[id_col]
submission['TARGET'] = test_preds_real

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
save_file = os.path.join(SUBMISSIONS_PATH, "ridge_baseline.csv")
submission.to_csv(save_file, index=False)

print(f"Submission saved successfully: {save_file}")