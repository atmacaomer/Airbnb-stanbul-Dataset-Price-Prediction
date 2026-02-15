"""
Training with Sample Weighting
Higher weights for expensive listings to reduce systematic under-prediction
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.optimize import minimize
import warnings
import os
import sys
import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.data_config import SAVE_PATH, SUBMISSIONS_PATH
from src.feature_engineering.target_encoder import KFoldTargetEncoder
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

print("=" * 60)
print("TRAINING WITH SAMPLE WEIGHTING")
print("Fix systematic under-prediction on expensive listings")
print("=" * 60)

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

loaded_processor = joblib.load(pkl_path)
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Training shape: {train_df.shape}")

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

X = train_df[feature_cols].fillna(0).values
X_test = test_df[[c for c in feature_cols if c in test_df.columns]].fillna(0).values


def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return np.expm1(unscaled).flatten()


# Calculate sample weights based on real prices
y_real = get_real_prices(y)

# Different weighting strategies to try
def get_weights(prices, strategy='sqrt'):
    if strategy == 'sqrt':
        weights = np.sqrt(prices)
    elif strategy == 'log':
        weights = np.log1p(prices)
    elif strategy == 'linear':
        weights = prices / prices.mean()
    elif strategy == 'quadratic':
        weights = (prices / prices.mean()) ** 2

    # Normalize weights to have mean=1
    weights = weights / weights.mean()
    return weights


# Best params from Optuna
lgb_params = {
    'n_estimators': 1978,
    'max_depth': 10,
    'learning_rate': 0.048,
    'num_leaves': 75,
    'subsample': 0.712,
    'colsample_bytree': 0.936,
    'min_child_samples': 18,
    'reg_alpha': 0.531,
    'reg_lambda': 0.188,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': -1
}

xgb_params = {
    'n_estimators': 1866,
    'max_depth': 6,
    'learning_rate': 0.060,
    'subsample': 0.895,
    'colsample_bytree': 0.837,
    'min_child_weight': 7,
    'reg_alpha': 0.755,
    'reg_lambda': 0.318,
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0,
    'tree_method': 'hist'
}

N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

# Try different weighting strategies
strategies = ['sqrt', 'log', 'linear']

best_rmse = float('inf')
best_strategy = None
best_oof = None
best_test = None

for strategy in strategies:
    print(f"\n{'='*60}")
    print(f"Testing weight strategy: {strategy}")
    print("="*60)

    sample_weights = get_weights(y_real, strategy)
    print(f"Weight stats: min={sample_weights.min():.2f}, max={sample_weights.max():.2f}, mean={sample_weights.mean():.2f}")

    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        w_tr = sample_weights[train_idx]

        # LightGBM with sample weights
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(X_tr, y_tr, sample_weight=w_tr,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_lgb[val_idx] = lgb_model.predict(X_val)
        test_lgb += lgb_model.predict(X_test) / N_FOLDS

        # XGBoost with sample weights
        xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
        xgb_model.fit(X_tr, y_tr, sample_weight=w_tr,
                      eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict(X_val)
        test_xgb += xgb_model.predict(X_test) / N_FOLDS

    # Optimize ensemble weights
    def rmse_loss(weights, preds, y_true):
        weights = np.array(weights) / np.sum(weights)
        ensemble = weights[0] * preds[0] + weights[1] * preds[1]
        y_true_real = get_real_prices(y_true)
        ensemble_real = get_real_prices(ensemble)
        return np.sqrt(mean_squared_error(y_true_real, ensemble_real))

    result = minimize(
        rmse_loss,
        [0.5, 0.5],
        args=([oof_lgb, oof_xgb], y),
        method='SLSQP',
        bounds=[(0, 1), (0, 1)],
        constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    )

    opt_weights = result.x / result.x.sum()

    oof_ensemble = opt_weights[0] * oof_lgb + opt_weights[1] * oof_xgb
    test_ensemble = opt_weights[0] * test_lgb + opt_weights[1] * test_xgb

    oof_real = get_real_prices(oof_ensemble)
    rmse = np.sqrt(mean_squared_error(y_real, oof_real))

    print(f"\nStrategy '{strategy}' RMSE: {rmse:.2f} TRY")
    print(f"Optimal weights: LGB={opt_weights[0]:.4f}, XGB={opt_weights[1]:.4f}")

    # Analyze bias
    errors = oof_real - y_real
    bins = [0, 2000, 5000, 10000, np.inf]
    labels = ['0-2K', '2K-5K', '5K-10K', '10K+']
    price_bins = pd.cut(y_real, bins=bins, labels=labels)

    print("\nBias by price range:")
    for label in labels:
        mask = price_bins == label
        if mask.sum() > 0:
            bias = errors[mask].mean()
            print(f"  {label}: {bias:+.2f} TRY")

    if rmse < best_rmse:
        best_rmse = rmse
        best_strategy = strategy
        best_oof = oof_ensemble.copy()
        best_test = test_ensemble.copy()
        best_weights = opt_weights.copy()

# Final results
print("\n" + "=" * 60)
print("BEST RESULT")
print("=" * 60)
print(f"Best strategy: {best_strategy}")
print(f"Best RMSE: {best_rmse:.2f} TRY")
print(f"Weights: LGB={best_weights[0]:.4f}, XGB={best_weights[1]:.4f}")

# Compare with unweighted
print(f"\nPrevious best (unweighted): 1881.48 TRY")
print(f"Improvement: {1881.48 - best_rmse:.2f} TRY")

# Generate submission
test_real = get_real_prices(best_test)

original_test = pd.read_csv(os.path.join(SAVE_PATH, "test.csv"))

submission = pd.DataFrame({
    'ID': original_test['id'],
    'TARGET': test_real
})

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
submission_path = os.path.join(SUBMISSIONS_PATH, f'weighted_{best_strategy}_ensemble.csv')
submission.to_csv(submission_path, index=False)

print(f"\nSubmission saved: {submission_path}")
