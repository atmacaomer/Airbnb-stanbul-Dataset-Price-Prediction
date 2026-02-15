"""
Training script with Target Encoding and OOF Predictions
Trains LightGBM and XGBoost with K-Fold target encoding
Saves OOF predictions for ensemble optimization
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import os
import joblib
import xgboost as xgb
import lightgbm as lgb
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH
from src.feature_engineering.target_encoder import KFoldTargetEncoder

warnings.filterwarnings('ignore')

# Configuration
N_FOLDS = 5
RANDOM_STATE = 42

# Columns to target encode
TARGET_ENCODE_COLS = ['neighbourhood_cleansed', 'location_cluster']

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

loaded_processor = joblib.load(pkl_path)
df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Train shape: {df.shape}")
print(f"Test shape: {test_df.shape}")

# Prepare target
y = df['price_log'].values
y_original = df['price'].values  # For RMSE calculation

# Feature columns
exclude_cols = ['id', 'price', 'price_log']
feature_cols = [col for col in df.columns if col not in exclude_cols]

# Check which target encoding columns exist
te_cols_exist = [col for col in TARGET_ENCODE_COLS if col in feature_cols]
print(f"Target encoding columns: {te_cols_exist}")

# Prepare data
X_df = df[feature_cols].copy()
X_test_df = test_df[feature_cols].copy()

# Clean feature names
clean_names = {col: col.replace('[', '').replace(']', '').replace('<', '').replace('>', '')
               for col in feature_cols}
X_df.rename(columns=clean_names, inplace=True)
X_test_df.rename(columns=clean_names, inplace=True)

# Update te_cols_exist with clean names
te_cols_exist = [clean_names.get(col, col) for col in te_cols_exist]

# Fill NaN
X_df = X_df.fillna(0)
X_test_df = X_test_df.fillna(0)

def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return np.expm1(unscaled).flatten()

# Model parameters
lgb_params = {
    'n_estimators': 1000,
    'max_depth': 7,
    'learning_rate': 0.05,
    'num_leaves': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 25,
    'reg_alpha': 0.2,
    'reg_lambda': 2.0,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': -1
}

xgb_params = {
    'n_estimators': 1000,
    'max_depth': 7,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'reg_alpha': 0.2,
    'reg_lambda': 2.0,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': 0,
    'tree_method': 'hist'
}

print(f"\n{'='*60}")
print("TRAINING WITH K-FOLD TARGET ENCODING + OOF PREDICTIONS")
print(f"{'='*60}")

# Initialize OOF predictions
oof_lgb = np.zeros(len(X_df))
oof_xgb = np.zeros(len(X_df))

# Initialize test predictions (average over folds)
test_preds_lgb = np.zeros(len(X_test_df))
test_preds_xgb = np.zeros(len(X_test_df))

# K-Fold Cross Validation with Target Encoding
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

lgb_scores = []
xgb_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_df), 1):
    print(f"\n{'='*40}")
    print(f"FOLD {fold}/{N_FOLDS}")
    print(f"{'='*40}")

    # Split data
    X_train_fold = X_df.iloc[train_idx].copy()
    X_val_fold = X_df.iloc[val_idx].copy()
    y_train_fold = y[train_idx]
    y_val_fold = y[val_idx]

    # Apply target encoding using only training fold
    if te_cols_exist:
        te_encoder = KFoldTargetEncoder(columns=te_cols_exist, n_folds=5, smoothing=10)
        te_encoder.fit(X_train_fold, y_train_fold)

        # Encode validation fold using training fold statistics
        for col in te_cols_exist:
            if col in X_train_fold.columns:
                X_train_fold[f'{col}_te'] = X_train_fold[col].map(
                    te_encoder.encodings[col]
                ).fillna(te_encoder.global_mean)
                X_val_fold[f'{col}_te'] = X_val_fold[col].map(
                    te_encoder.encodings[col]
                ).fillna(te_encoder.global_mean)

    # Convert to numpy
    X_train_np = X_train_fold.values
    X_val_np = X_val_fold.values

    # Train LightGBM
    print("Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(
        X_train_np, y_train_fold,
        eval_set=[(X_val_np, y_val_fold)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    lgb_val_pred = lgb_model.predict(X_val_np)
    oof_lgb[val_idx] = lgb_val_pred

    # Train XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
    xgb_model.fit(
        X_train_np, y_train_fold,
        eval_set=[(X_val_np, y_val_fold)],
        verbose=False
    )

    xgb_val_pred = xgb_model.predict(X_val_np)
    oof_xgb[val_idx] = xgb_val_pred

    # Calculate fold scores (on real prices)
    y_val_real = get_real_prices(y_val_fold)
    lgb_pred_real = get_real_prices(lgb_val_pred)
    xgb_pred_real = get_real_prices(xgb_val_pred)

    lgb_rmse = np.sqrt(mean_squared_error(y_val_real, lgb_pred_real))
    xgb_rmse = np.sqrt(mean_squared_error(y_val_real, xgb_pred_real))
    lgb_r2 = r2_score(y_val_real, lgb_pred_real)
    xgb_r2 = r2_score(y_val_real, xgb_pred_real)

    lgb_scores.append({'rmse': lgb_rmse, 'r2': lgb_r2})
    xgb_scores.append({'rmse': xgb_rmse, 'r2': xgb_r2})

    print(f"LightGBM - RMSE: {lgb_rmse:.2f} | R²: {lgb_r2:.4f}")
    print(f"XGBoost  - RMSE: {xgb_rmse:.2f} | R²: {xgb_r2:.4f}")

    # Test predictions (encode test with training fold statistics)
    X_test_fold = X_test_df.copy()
    if te_cols_exist:
        for col in te_cols_exist:
            if col in X_test_fold.columns:
                X_test_fold[f'{col}_te'] = X_test_fold[col].map(
                    te_encoder.encodings[col]
                ).fillna(te_encoder.global_mean)

    X_test_np = X_test_fold.values
    test_preds_lgb += lgb_model.predict(X_test_np) / N_FOLDS
    test_preds_xgb += xgb_model.predict(X_test_np) / N_FOLDS

# Print overall CV results
print(f"\n{'='*60}")
print("CROSS-VALIDATION RESULTS")
print(f"{'='*60}")

lgb_mean_rmse = np.mean([s['rmse'] for s in lgb_scores])
lgb_std_rmse = np.std([s['rmse'] for s in lgb_scores])
lgb_mean_r2 = np.mean([s['r2'] for s in lgb_scores])

xgb_mean_rmse = np.mean([s['rmse'] for s in xgb_scores])
xgb_std_rmse = np.std([s['rmse'] for s in xgb_scores])
xgb_mean_r2 = np.mean([s['r2'] for s in xgb_scores])

print(f"\nLightGBM:")
print(f"  RMSE: {lgb_mean_rmse:.2f} +/- {lgb_std_rmse:.2f}")
print(f"  R²:   {lgb_mean_r2:.4f}")

print(f"\nXGBoost:")
print(f"  RMSE: {xgb_mean_rmse:.2f} +/- {xgb_std_rmse:.2f}")
print(f"  R²:   {xgb_mean_r2:.4f}")

# Save OOF predictions
os.makedirs('oof_predictions', exist_ok=True)

oof_df = pd.DataFrame({
    'id': df['id'],
    'price_log': y,
    'lgb_oof': oof_lgb,
    'xgb_oof': oof_xgb
})
oof_df.to_csv('oof_predictions/oof_predictions.csv', index=False)
print(f"\nOOF predictions saved to: oof_predictions/oof_predictions.csv")

# Save test predictions
test_pred_df = pd.DataFrame({
    'id': test_df['id'],
    'lgb_pred': test_preds_lgb,
    'xgb_pred': test_preds_xgb
})
test_pred_df.to_csv('oof_predictions/test_predictions.csv', index=False)
print(f"Test predictions saved to: oof_predictions/test_predictions.csv")

# Generate individual submissions
os.makedirs(SUBMISSIONS_PATH, exist_ok=True)

# LightGBM submission
lgb_submission = pd.DataFrame({
    'ID': test_df['id'],
    'TARGET': get_real_prices(test_preds_lgb)
})
lgb_submission.to_csv(os.path.join(SUBMISSIONS_PATH, 'lgb_target_encoding.csv'), index=False)

# XGBoost submission
xgb_submission = pd.DataFrame({
    'ID': test_df['id'],
    'TARGET': get_real_prices(test_preds_xgb)
})
xgb_submission.to_csv(os.path.join(SUBMISSIONS_PATH, 'xgb_target_encoding.csv'), index=False)

print(f"\nSubmissions saved!")
print(f"  - {SUBMISSIONS_PATH}/lgb_target_encoding.csv")
print(f"  - {SUBMISSIONS_PATH}/xgb_target_encoding.csv")
