"""
Optuna Hyperparameter Tuning for XGBoost and LightGBM
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import optuna
from optuna.samplers import TPESampler
import warnings
import os
import joblib

from config.data_config import SAVE_PATH, SUBMISSIONS_PATH
from src.feature_engineering.target_encoder import KFoldTargetEncoder
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("=" * 60)
print("OPTUNA HYPERPARAMETER TUNING")
print("=" * 60)

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

loaded_processor = joblib.load(pkl_path)
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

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


# K-Fold
N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)


def objective_lgb(trial):
    """Optuna objective for LightGBM"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 3.0),
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': -1
    }

    cv_scores = []
    for train_idx, val_idx in kfold.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        pred = model.predict(X_val)
        y_val_real = get_real_prices(y_val)
        pred_real = get_real_prices(pred)
        rmse = np.sqrt(mean_squared_error(y_val_real, pred_real))
        cv_scores.append(rmse)

    return np.mean(cv_scores)


def objective_xgb(trial):
    """Optuna objective for XGBoost"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 3.0),
        'random_state': 42,
        'n_jobs': -1,
        'verbosity': 0,
        'tree_method': 'hist'
    }

    cv_scores = []
    for train_idx, val_idx in kfold.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBRegressor(**params, early_stopping_rounds=50)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        pred = model.predict(X_val)
        y_val_real = get_real_prices(y_val)
        pred_real = get_real_prices(pred)
        rmse = np.sqrt(mean_squared_error(y_val_real, pred_real))
        cv_scores.append(rmse)

    return np.mean(cv_scores)


# Run Optuna
N_TRIALS = 30  # Reduce if too slow

print("\n" + "-" * 40)
print("Tuning LightGBM...")
print("-" * 40)

sampler = TPESampler(seed=42)
study_lgb = optuna.create_study(direction='minimize', sampler=sampler)
study_lgb.optimize(objective_lgb, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\nBest LightGBM RMSE: {study_lgb.best_value:.2f}")
print(f"Best params: {study_lgb.best_params}")

print("\n" + "-" * 40)
print("Tuning XGBoost...")
print("-" * 40)

study_xgb = optuna.create_study(direction='minimize', sampler=sampler)
study_xgb.optimize(objective_xgb, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\nBest XGBoost RMSE: {study_xgb.best_value:.2f}")
print(f"Best params: {study_xgb.best_params}")

# Train final models with best params
print("\n" + "=" * 60)
print("Training Final Ensemble with Tuned Parameters")
print("=" * 60)

best_lgb_params = study_lgb.best_params
best_lgb_params.update({'random_state': 42, 'n_jobs': -1, 'verbosity': -1})

best_xgb_params = study_xgb.best_params
best_xgb_params.update({'random_state': 42, 'n_jobs': -1, 'verbosity': 0, 'tree_method': 'hist'})

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kfold.split(X), 1):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # LightGBM
    lgb_model = lgb.LGBMRegressor(**best_lgb_params)
    lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[val_idx] = lgb_model.predict(X_val)
    test_lgb += lgb_model.predict(X_test) / N_FOLDS

    # XGBoost
    xgb_model = xgb.XGBRegressor(**best_xgb_params, early_stopping_rounds=50)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = xgb_model.predict(X_val)
    test_xgb += xgb_model.predict(X_test) / N_FOLDS

# Calculate optimal weights
from scipy.optimize import minimize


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
print(f"\nOptimal weights: LGB={opt_weights[0]:.4f}, XGB={opt_weights[1]:.4f}")

# Final scores
y_real = get_real_prices(y)
oof_ensemble = opt_weights[0] * oof_lgb + opt_weights[1] * oof_xgb
final_rmse = np.sqrt(mean_squared_error(y_real, get_real_prices(oof_ensemble)))

print(f"\nFinal Tuned Ensemble OOF RMSE: {final_rmse:.2f} TRY")

# Generate submission
test_ensemble = opt_weights[0] * test_lgb + opt_weights[1] * test_xgb
test_real = get_real_prices(test_ensemble)

original_test = pd.read_csv(os.path.join(SAVE_PATH, "test.csv"))

submission = pd.DataFrame({
    'ID': original_test['id'],
    'TARGET': test_real
})

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
submission_path = os.path.join(SUBMISSIONS_PATH, 'optuna_tuned_ensemble.csv')
submission.to_csv(submission_path, index=False)

print(f"\nSubmission saved: {submission_path}")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"LightGBM best RMSE: {study_lgb.best_value:.2f}")
print(f"XGBoost best RMSE: {study_xgb.best_value:.2f}")
print(f"Ensemble RMSE: {final_rmse:.2f}")
print(f"Optimal weights: LGB={opt_weights[0]:.4f}, XGB={opt_weights[1]:.4f}")
