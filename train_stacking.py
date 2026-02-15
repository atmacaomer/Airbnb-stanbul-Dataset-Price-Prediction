"""
Stacking Ensemble with Ridge Meta-Learner
Base models: LightGBM, XGBoost, Ridge
Meta-learner: Ridge Regression
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import warnings
import os
import joblib

from config.data_config import SAVE_PATH, SUBMISSIONS_PATH
from src.feature_engineering.target_encoder import KFoldTargetEncoder
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

print("=" * 60)
print("STACKING ENSEMBLE")
print("Base Models: LightGBM, XGBoost, Ridge")
print("Meta-Learner: Ridge Regression")
print("=" * 60)

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

loaded_processor = joblib.load(pkl_path)
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Training shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Target encoding
categorical_cols = ['neighbourhood_cleansed', 'room_type', 'property_type']
categorical_cols = [c for c in categorical_cols if c in train_df.columns]

if categorical_cols:
    target_encoder = KFoldTargetEncoder(columns=categorical_cols, n_folds=5, smoothing=10)
    target_encoder.fit(train_df, train_df['price_log'])
    train_df = target_encoder.transform_train(train_df, train_df['price_log'])
    test_df = target_encoder.transform_test(test_df)

# Prepare features
y = train_df['price_log'].values

exclude_cols = ['id', 'price', 'price_log'] + categorical_cols
feature_cols = [col for col in train_df.columns if col not in exclude_cols]

clean_feature_names = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '') for col in feature_cols]

X_train = train_df[feature_cols].fillna(0).values
X_test = test_df[[c for c in feature_cols if c in test_df.columns]].fillna(0).values

print(f"Feature count: {len(feature_cols)}")


def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return np.expm1(unscaled).flatten()


# Scale features for Ridge
ridge_scaler = StandardScaler()
X_train_scaled = ridge_scaler.fit_transform(X_train)
X_test_scaled = ridge_scaler.transform(X_test)

# Model parameters
xgb_params = {
    'n_estimators': 1000,
    'max_depth': 7,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'reg_alpha': 0.2,
    'reg_lambda': 2.0,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0,
    'tree_method': 'hist'
}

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
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': -1
}

# K-Fold for stacking
N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

print("\n" + "=" * 60)
print(f"Stage 1: Training Base Models ({N_FOLDS}-Fold)")
print("=" * 60)

# OOF predictions for stacking
oof_lgb = np.zeros(len(X_train))
oof_xgb = np.zeros(len(X_train))
oof_ridge = np.zeros(len(X_train))

# Test predictions
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_ridge = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train), 1):
    print(f"\nFold {fold}/{N_FOLDS}")

    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    X_tr_s, X_val_s = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # LightGBM
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[val_idx] = lgb_model.predict(X_val)
    test_lgb += lgb_model.predict(X_test) / N_FOLDS

    # XGBoost
    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = xgb_model.predict(X_val)
    test_xgb += xgb_model.predict(X_test) / N_FOLDS

    # Ridge
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_tr_s, y_tr)
    oof_ridge[val_idx] = ridge_model.predict(X_val_s)
    test_ridge += ridge_model.predict(X_test_scaled) / N_FOLDS

    # Fold scores
    y_val_real = get_real_prices(y_val)
    lgb_rmse = np.sqrt(mean_squared_error(y_val_real, get_real_prices(oof_lgb[val_idx])))
    xgb_rmse = np.sqrt(mean_squared_error(y_val_real, get_real_prices(oof_xgb[val_idx])))
    ridge_rmse = np.sqrt(mean_squared_error(y_val_real, get_real_prices(oof_ridge[val_idx])))

    print(f"  LGB: {lgb_rmse:.2f} | XGB: {xgb_rmse:.2f} | Ridge: {ridge_rmse:.2f}")

# Base model OOF scores
print("\n" + "-" * 40)
print("Base Model OOF Scores:")
print("-" * 40)
y_real = get_real_prices(y)
print(f"LightGBM RMSE: {np.sqrt(mean_squared_error(y_real, get_real_prices(oof_lgb))):.2f}")
print(f"XGBoost RMSE:  {np.sqrt(mean_squared_error(y_real, get_real_prices(oof_xgb))):.2f}")
print(f"Ridge RMSE:    {np.sqrt(mean_squared_error(y_real, get_real_prices(oof_ridge))):.2f}")

# Stage 2: Meta-learner
print("\n" + "=" * 60)
print("Stage 2: Training Meta-Learner (Ridge)")
print("=" * 60)

# Stack OOF predictions as meta-features
X_meta_train = np.column_stack([oof_lgb, oof_xgb, oof_ridge])
X_meta_test = np.column_stack([test_lgb, test_xgb, test_ridge])

# Train meta-learner with CV
meta_oof = np.zeros(len(X_train))
meta_test = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_meta_train), 1):
    X_tr, X_val = X_meta_train[train_idx], X_meta_train[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    meta_model = Ridge(alpha=0.5)
    meta_model.fit(X_tr, y_tr)

    meta_oof[val_idx] = meta_model.predict(X_val)
    meta_test += meta_model.predict(X_meta_test) / N_FOLDS

print(f"Meta-learner coefficients: LGB={meta_model.coef_[0]:.4f}, XGB={meta_model.coef_[1]:.4f}, Ridge={meta_model.coef_[2]:.4f}")

# Final stacking score
stacking_rmse = np.sqrt(mean_squared_error(y_real, get_real_prices(meta_oof)))
stacking_r2 = r2_score(y_real, get_real_prices(meta_oof))

print(f"\nStacking OOF RMSE: {stacking_rmse:.2f} TRY")
print(f"Stacking OOF R²: {stacking_r2:.4f}")

# Compare with simple weighted average
simple_avg = 0.23 * oof_lgb + 0.77 * oof_xgb
simple_rmse = np.sqrt(mean_squared_error(y_real, get_real_prices(simple_avg)))
print(f"\nSimple Weighted Avg RMSE: {simple_rmse:.2f} TRY")
print(f"Stacking improvement: {simple_rmse - stacking_rmse:.2f} TRY")

# Generate submission
print("\n" + "-" * 40)
print("Generating submission...")
print("-" * 40)

test_real = get_real_prices(meta_test)

original_test = pd.read_csv(os.path.join(SAVE_PATH, "test.csv"))

submission = pd.DataFrame({
    'ID': original_test['id'],
    'TARGET': test_real
})

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
submission_path = os.path.join(SUBMISSIONS_PATH, 'stacking_ensemble.csv')
submission.to_csv(submission_path, index=False)

print(f"\nSubmission saved: {submission_path}")
print(f"Predictions range: {test_real.min():.2f} - {test_real.max():.2f} TRY")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Base Models: LightGBM, XGBoost, Ridge")
print(f"Meta-Learner: Ridge (alpha=0.5)")
print(f"Stacking OOF RMSE: {stacking_rmse:.2f} TRY")
print(f"Stacking OOF R²: {stacking_r2:.4f}")
