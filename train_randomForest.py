import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
import joblib
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH

warnings.filterwarnings('ignore')

train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Data files not found! Please run the preprocessing script first.")

pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")
loaded_processor = joblib.load(pkl_path)

df = pd.read_csv(train_path)
print(f"Dataset shape: {df.shape}")

y = df['price_log']

exclude_cols = ['id', 'price', 'price_log']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X = df[feature_cols]

print(f"Number of features: {len(feature_cols)}")

if X.isnull().sum().sum() > 0:
    print(f"Filling {X.isnull().sum().sum()} NaN values with 0...")
    X = X.fillna(0)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

n_estimators = 200
max_depth = 20
min_samples_split = 5


rf_model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest model...")
rf_model.fit(X_train, y_train)
print("Training completed!")

y_train_pred_scaled = rf_model.predict(X_train)
y_val_pred_scaled = rf_model.predict(X_val)

def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    real_prices = np.expm1(unscaled)
    return real_prices.flatten()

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
print("MODEL EVALUATION RESULTS (REAL CURRENCY)")
print("=" * 50)
print(f"\nTraining Set Metrics:")
print(f"  RMSE: {train_rmse:.2f} TRY")
print(f"  MAE:  {train_mae:.2f} TRY")
print(f"  R²:   {train_r2:.4f}")
print(f"\nValidation Set Metrics:")
print(f"  RMSE: {val_rmse:.2f} TRY")
print(f"  MAE:  {val_mae:.2f} TRY")
print(f"  R²:   {val_r2:.4f}")
print("=" * 50)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_train_real, y_train_pred_real, alpha=0.3, s=10)
axes[0].plot([y_train_real.min(), y_train_real.max()], [y_train_real.min(), y_train_real.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual Price (TRY)')
axes[0].set_ylabel('Predicted Price (TRY)')
axes[0].set_title(f'Training Set: Actual vs Predicted\nR² = {train_r2:.4f}')

axes[1].scatter(y_val_real, y_val_pred_real, alpha=0.3, s=10)
axes[1].plot([y_val_real.min(), y_val_real.max()], [y_val_real.min(), y_val_real.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual Price (TRY)')
axes[1].set_ylabel('Predicted Price (TRY)')
axes[1].set_title(f'Validation Set: Actual vs Predicted\nR² = {val_r2:.4f}')

plt.tight_layout()
plt.show()

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

top_20 = feature_importance.head(20)
print("Top 20 Most Important Features:")
print(top_20.to_string(index=False))

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_20)), top_20['importance'].values, align='center')
plt.yticks(range(len(top_20)), top_20['feature'].values)
plt.title('Top 20 Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("Preparing submission file...")
test_df = pd.read_csv(test_path)

X_test = test_df[feature_cols].fillna(0)

test_predictions_log_scaled = rf_model.predict(X_test)
test_predictions_real = get_real_prices(test_predictions_log_scaled)

submission = pd.DataFrame()
id_col = 'id' if 'id' in test_df.columns else 'ID'
submission['ID'] = test_df[id_col]
submission['TARGET'] = test_predictions_real

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
save_file = os.path.join(SUBMISSIONS_PATH, f"n_estimators{n_estimators}max_depth{max_depth}min_samples_split{min_samples_split}_random_forest.csv")
submission.to_csv(save_file, index=False)

print(f"Submission saved successfully: {save_file}")