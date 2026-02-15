import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
import joblib
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH

try:
    import lightgbm as lgb
except ImportError:
    raise ImportError("LightGBM not installed! Run: pip install lightgbm")

warnings.filterwarnings('ignore')

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Data files not found! Please run the preprocessing script first.")

loaded_processor = joblib.load(pkl_path)

df = pd.read_csv(train_path)
print(f"Dataset shape: {df.shape}")

y = df['price_log'].values

exclude_cols = ['id', 'price', 'price_log']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X_df = df[feature_cols]

# Clean feature names for LightGBM compatibility
clean_feature_names = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '') for col in feature_cols]
X_df.columns = clean_feature_names

print(f"Number of features: {len(feature_cols)}")

if X_df.isnull().sum().sum() > 0:
    print(f"Filling {X_df.isnull().sum().sum()} NaN values with 0...")
    X_df = X_df.fillna(0)

X = X_df.values

# LightGBM Hyperparameters (original + slight regularization)
params = {
    'n_estimators': 1000,
    'max_depth': 7,
    'learning_rate': 0.05,
    'num_leaves': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 25,
    'reg_alpha': 0.2,
    'reg_lambda': 2.0,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': -1
}

def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    real_prices = np.expm1(unscaled)
    return real_prices.flatten()

# K-Fold Cross Validation
USE_KFOLD = True
N_FOLDS = 5

if USE_KFOLD:
    print(f"\n{'='*50}")
    print(f"Running {N_FOLDS}-Fold Cross Validation...")
    print(f"{'='*50}")

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    cv_scores = {'rmse': [], 'mae': [], 'r2': []}
    oof_predictions = np.zeros(len(X))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X), 1):
        print(f"\nFold {fold}/{N_FOLDS}")

        X_train_fold = X[train_idx]
        y_train_fold = y[train_idx]
        X_val_fold = X[val_idx]
        y_val_fold = y[val_idx]

        model = lgb.LGBMRegressor(**params)

        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        val_pred_scaled = model.predict(X_val_fold)
        oof_predictions[val_idx] = val_pred_scaled

        y_val_real = get_real_prices(y_val_fold)
        y_val_pred_real = get_real_prices(val_pred_scaled)

        fold_rmse = np.sqrt(mean_squared_error(y_val_real, y_val_pred_real))
        fold_mae = mean_absolute_error(y_val_real, y_val_pred_real)
        fold_r2 = r2_score(y_val_real, y_val_pred_real)

        cv_scores['rmse'].append(fold_rmse)
        cv_scores['mae'].append(fold_mae)
        cv_scores['r2'].append(fold_r2)

        print(f"  RMSE: {fold_rmse:.2f} TRY | MAE: {fold_mae:.2f} TRY | R²: {fold_r2:.4f}")

    print(f"\n{'='*50}")
    print("CROSS-VALIDATION RESULTS")
    print(f"{'='*50}")
    print(f"RMSE: {np.mean(cv_scores['rmse']):.2f} +/- {np.std(cv_scores['rmse']):.2f} TRY")
    print(f"MAE:  {np.mean(cv_scores['mae']):.2f} +/- {np.std(cv_scores['mae']):.2f} TRY")
    print(f"R2:   {np.mean(cv_scores['r2']):.4f} +/- {np.std(cv_scores['r2']):.4f}")
    print(f"{'='*50}")

# Train final model
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining final LightGBM model...")
lgb_model = lgb.LGBMRegressor(**params)

lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False)]
)

print(f"Best iteration: {lgb_model.best_iteration_}")

# Predictions
y_train_pred_scaled = lgb_model.predict(X_train)
y_val_pred_scaled = lgb_model.predict(X_val)

y_train_real = get_real_prices(y_train)
y_train_pred_real = get_real_prices(y_train_pred_scaled)

y_val_real = get_real_prices(y_val)
y_val_pred_real = get_real_prices(y_val_pred_scaled)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train_real, y_train_pred_real))
train_mae = mean_absolute_error(y_train_real, y_train_pred_real)
train_r2 = r2_score(y_train_real, y_train_pred_real)

val_rmse = np.sqrt(mean_squared_error(y_val_real, y_val_pred_real))
val_mae = mean_absolute_error(y_val_real, y_val_pred_real)
val_r2 = r2_score(y_val_real, y_val_pred_real)

print(f"\n{'='*50}")
print("LIGHTGBM MODEL EVALUATION RESULTS (REAL CURRENCY)")
print(f"{'='*50}")
print(f"\nTraining Set Metrics:")
print(f"  RMSE: {train_rmse:.2f} TRY")
print(f"  MAE:  {train_mae:.2f} TRY")
print(f"  R2:   {train_r2:.4f}")
print(f"\nValidation Set Metrics:")
print(f"  RMSE: {val_rmse:.2f} TRY")
print(f"  MAE:  {val_mae:.2f} TRY")
print(f"  R2:   {val_r2:.4f}")
print(f"{'='*50}")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_train_real, y_train_pred_real, alpha=0.3, s=10)
axes[0].plot([y_train_real.min(), y_train_real.max()], [y_train_real.min(), y_train_real.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual Price (TRY)')
axes[0].set_ylabel('Predicted Price (TRY)')
axes[0].set_title(f'Training Set: Actual vs Predicted\nR2 = {train_r2:.4f}')

axes[1].scatter(y_val_real, y_val_pred_real, alpha=0.3, s=10)
axes[1].plot([y_val_real.min(), y_val_real.max()], [y_val_real.min(), y_val_real.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual Price (TRY)')
axes[1].set_ylabel('Predicted Price (TRY)')
axes[1].set_title(f'Validation Set: Actual vs Predicted\nR2 = {val_r2:.4f}')

plt.tight_layout()
plt.savefig('lightgbm_predictions.png', dpi=150)
print("Saved: lightgbm_predictions.png")

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': clean_feature_names,
    'importance': lgb_model.feature_importances_
}).sort_values('importance', ascending=False)

top_20 = feature_importance.head(20)
print("\nTop 20 Most Important Features:")
print(top_20.to_string(index=False))

plt.figure(figsize=(10, 8))
plt.barh(range(len(top_20)), top_20['importance'].values, align='center')
plt.yticks(range(len(top_20)), top_20['feature'].values)
plt.xlabel('Feature Importance')
plt.title('LightGBM - Top 20 Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('lightgbm_feature_importance.png', dpi=150)
print("Saved: lightgbm_feature_importance.png")

# Prepare submission
print("\nPreparing submission file...")
test_df = pd.read_csv(test_path)

test_feature_cols = [col for col in test_df.columns if col not in exclude_cols]
X_test = test_df[test_feature_cols].fillna(0).values

test_predictions_log_scaled = lgb_model.predict(X_test)
test_predictions_real = get_real_prices(test_predictions_log_scaled)

submission = pd.DataFrame()
id_col = 'id' if 'id' in test_df.columns else 'ID'
submission['ID'] = test_df[id_col]
submission['TARGET'] = test_predictions_real

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)

filename = f"lightgbm_depth{params['max_depth']}_lr{params['learning_rate']}_est{lgb_model.best_iteration_}.csv"
save_file = os.path.join(SUBMISSIONS_PATH, filename)
submission.to_csv(save_file, index=False)

print(f"\nSubmission saved successfully: {save_file}")

# Save model
model_path = os.path.join(SAVE_PATH, "lightgbm_model.txt")
lgb_model.booster_.save_model(model_path)
print(f"Model saved: {model_path}")
