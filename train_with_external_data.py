"""
Training with External Data Features (calendar.csv + reviews.csv)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
import sys
import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.data_config import SAVE_PATH, SUBMISSIONS_PATH, DATA_PATH
from src.feature_engineering.external_features import (
    extract_calendar_features,
    extract_review_features,
    merge_external_features
)
from src.feature_engineering.target_encoder import KFoldTargetEncoder
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

print("=" * 60)
print("TRAINING WITH EXTERNAL DATA FEATURES")
print("=" * 60)

# Paths
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")
calendar_path = os.path.join(DATA_PATH, "calendar.csv")
reviews_path = os.path.join(DATA_PATH, "reviews.csv")

# Load preprocessor
loaded_processor = joblib.load(pkl_path)

# Load base data
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Base training shape: {train_df.shape}")
print(f"Base test shape: {test_df.shape}")

# Extract external features
print("\n" + "-" * 40)
print("Extracting external features...")
print("-" * 40)

calendar_features = extract_calendar_features(calendar_path)
review_features = extract_review_features(reviews_path)

# Merge external features
train_df = merge_external_features(train_df, calendar_features, review_features, id_col='id')
test_df = merge_external_features(test_df, calendar_features, review_features, id_col='id')

print(f"\nAfter external features - Training shape: {train_df.shape}")
print(f"After external features - Test shape: {test_df.shape}")

# Target encoding on categorical columns
print("\n" + "-" * 40)
print("Applying Target Encoding...")
print("-" * 40)

# Find categorical columns for target encoding
categorical_cols = ['neighbourhood_cleansed', 'room_type', 'property_type']
categorical_cols = [c for c in categorical_cols if c in train_df.columns]

if categorical_cols:
    target_encoder = KFoldTargetEncoder(columns=categorical_cols, n_folds=5, smoothing=10)
    target_encoder.fit(train_df, train_df['price_log'])
    train_df = target_encoder.transform_train(train_df, train_df['price_log'])
    test_df = target_encoder.transform_test(test_df)
    print(f"Target encoded columns: {categorical_cols}")

# Prepare features
y = train_df['price_log'].values

exclude_cols = ['id', 'price', 'price_log'] + categorical_cols
feature_cols = [col for col in train_df.columns if col not in exclude_cols]

# Clean feature names
clean_feature_names = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '') for col in feature_cols]

X_train = train_df[feature_cols].fillna(0).values
X_test = test_df[[c for c in feature_cols if c in test_df.columns]].fillna(0).values

print(f"\nFinal feature count: {len(feature_cols)}")
print(f"New external features: availability_rate, min_nights_mean, max_nights_mean, review_count, days_since_last_review, review_frequency")


def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return np.expm1(unscaled).flatten()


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

# K-Fold CV with OOF predictions
N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

print("\n" + "=" * 60)
print(f"Running {N_FOLDS}-Fold Cross Validation...")
print("=" * 60)

oof_lgb = np.zeros(len(X_train))
oof_xgb = np.zeros(len(X_train))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))

cv_scores = {'lgb_rmse': [], 'xgb_rmse': [], 'ensemble_rmse': []}

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train), 1):
    print(f"\nFold {fold}/{N_FOLDS}")

    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # LightGBM
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    lgb_pred = lgb_model.predict(X_val)
    oof_lgb[val_idx] = lgb_pred
    test_lgb += lgb_model.predict(X_test) / N_FOLDS

    # XGBoost
    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    xgb_pred = xgb_model.predict(X_val)
    oof_xgb[val_idx] = xgb_pred
    test_xgb += xgb_model.predict(X_test) / N_FOLDS

    # Calculate fold scores
    y_val_real = get_real_prices(y_val)
    lgb_real = get_real_prices(lgb_pred)
    xgb_real = get_real_prices(xgb_pred)

    # Ensemble (optimal weights from before)
    ensemble_pred = 0.23 * lgb_pred + 0.77 * xgb_pred
    ensemble_real = get_real_prices(ensemble_pred)

    lgb_rmse = np.sqrt(mean_squared_error(y_val_real, lgb_real))
    xgb_rmse = np.sqrt(mean_squared_error(y_val_real, xgb_real))
    ens_rmse = np.sqrt(mean_squared_error(y_val_real, ensemble_real))

    cv_scores['lgb_rmse'].append(lgb_rmse)
    cv_scores['xgb_rmse'].append(xgb_rmse)
    cv_scores['ensemble_rmse'].append(ens_rmse)

    print(f"  LGB RMSE: {lgb_rmse:.2f} | XGB RMSE: {xgb_rmse:.2f} | Ensemble RMSE: {ens_rmse:.2f}")

# Overall CV results
print("\n" + "=" * 60)
print("CROSS-VALIDATION RESULTS")
print("=" * 60)
print(f"LightGBM RMSE: {np.mean(cv_scores['lgb_rmse']):.2f} +/- {np.std(cv_scores['lgb_rmse']):.2f}")
print(f"XGBoost RMSE:  {np.mean(cv_scores['xgb_rmse']):.2f} +/- {np.std(cv_scores['xgb_rmse']):.2f}")
print(f"Ensemble RMSE: {np.mean(cv_scores['ensemble_rmse']):.2f} +/- {np.std(cv_scores['ensemble_rmse']):.2f}")

# Calculate overall OOF score
y_real = get_real_prices(y)
oof_ensemble = 0.23 * oof_lgb + 0.77 * oof_xgb
oof_ensemble_real = get_real_prices(oof_ensemble)
overall_oof_rmse = np.sqrt(mean_squared_error(y_real, oof_ensemble_real))
overall_oof_r2 = r2_score(y_real, oof_ensemble_real)

print(f"\nOverall OOF Ensemble RMSE: {overall_oof_rmse:.2f} TRY")
print(f"Overall OOF Ensemble R²: {overall_oof_r2:.4f}")

# Generate submission
print("\n" + "-" * 40)
print("Generating submission...")
print("-" * 40)

test_ensemble = 0.23 * test_lgb + 0.77 * test_xgb
test_real = get_real_prices(test_ensemble)

# Load original test for IDs
original_test = pd.read_csv(os.path.join(SAVE_PATH, "test.csv"))

submission = pd.DataFrame({
    'ID': original_test['id'],
    'TARGET': test_real
})

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
submission_path = os.path.join(SUBMISSIONS_PATH, 'external_data_ensemble.csv')
submission.to_csv(submission_path, index=False)

print(f"\nSubmission saved: {submission_path}")
print(f"Predictions range: {test_real.min():.2f} - {test_real.max():.2f} TRY")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"New features added: 6 (from calendar.csv and reviews.csv)")
print(f"OOF RMSE: {overall_oof_rmse:.2f} TRY")
print(f"OOF R²: {overall_oof_r2:.4f}")
print(f"Submission: {submission_path}")
