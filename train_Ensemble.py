import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os
import joblib
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

# Load data
train_path = os.path.join(SAVE_PATH, "training.csv")
test_path = os.path.join(SAVE_PATH, "test.csv")
pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")

loaded_processor = joblib.load(pkl_path)

df = pd.read_csv(train_path)
print(f"Dataset shape: {df.shape}")

y = df['price_log'].values

exclude_cols = ['id', 'price', 'price_log']
feature_cols = [col for col in df.columns if col not in exclude_cols]
X_df = df[feature_cols]

clean_feature_names = [col.replace('[', '').replace(']', '').replace('<', '').replace('>', '') for col in feature_cols]
X_df.columns = clean_feature_names

print(f"Number of features: {len(feature_cols)}")

if X_df.isnull().sum().sum() > 0:
    print(f"Filling NaN values with 0...")
    X_df = X_df.fillna(0)

X = X_df.values

def get_real_prices(scaled_values):
    unscaled = loaded_processor.scaler.inverse_transform(scaled_values.reshape(-1, 1))
    real_prices = np.expm1(unscaled)
    return real_prices.flatten()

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

# Ensemble weights (XGBoost performed better, give it more weight)
XGB_WEIGHT = 0.6
LGB_WEIGHT = 0.4

print(f"\n{'='*50}")
print(f"ENSEMBLE: XGBoost ({XGB_WEIGHT}) + LightGBM ({LGB_WEIGHT})")
print(f"{'='*50}")

# K-Fold Cross Validation for Ensemble
N_FOLDS = 5
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

cv_scores = {'rmse': [], 'mae': [], 'r2': []}
oof_predictions = np.zeros(len(X))

for fold, (train_idx, val_idx) in enumerate(kfold.split(X), 1):
    print(f"\nFold {fold}/{N_FOLDS}")

    X_train_fold = X[train_idx]
    y_train_fold = y[train_idx]
    X_val_fold = X[val_idx]
    y_val_fold = y[val_idx]

    # Train XGBoost
    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
    xgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], verbose=False)
    xgb_pred = xgb_model.predict(X_val_fold)

    # Train LightGBM
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    lgb_pred = lgb_model.predict(X_val_fold)

    # Ensemble prediction
    ensemble_pred = XGB_WEIGHT * xgb_pred + LGB_WEIGHT * lgb_pred
    oof_predictions[val_idx] = ensemble_pred

    # Calculate metrics on real prices
    y_val_real = get_real_prices(y_val_fold)
    ensemble_pred_real = get_real_prices(ensemble_pred)

    fold_rmse = np.sqrt(mean_squared_error(y_val_real, ensemble_pred_real))
    fold_mae = mean_absolute_error(y_val_real, ensemble_pred_real)
    fold_r2 = r2_score(y_val_real, ensemble_pred_real)

    cv_scores['rmse'].append(fold_rmse)
    cv_scores['mae'].append(fold_mae)
    cv_scores['r2'].append(fold_r2)

    print(f"  RMSE: {fold_rmse:.2f} TRY | MAE: {fold_mae:.2f} TRY | R²: {fold_r2:.4f}")

print(f"\n{'='*50}")
print("ENSEMBLE CROSS-VALIDATION RESULTS")
print(f"{'='*50}")
print(f"RMSE: {np.mean(cv_scores['rmse']):.2f} +/- {np.std(cv_scores['rmse']):.2f} TRY")
print(f"MAE:  {np.mean(cv_scores['mae']):.2f} +/- {np.std(cv_scores['mae']):.2f} TRY")
print(f"R2:   {np.mean(cv_scores['r2']):.4f} +/- {np.std(cv_scores['r2']):.4f}")
print(f"{'='*50}")

# Train final models on full data with validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining final models...")

# XGBoost
xgb_final = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=50)
xgb_final.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# LightGBM
lgb_final = lgb.LGBMRegressor(**lgb_params)
lgb_final.fit(X_train, y_train, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False)])

# Ensemble predictions on validation
xgb_val_pred = xgb_final.predict(X_val)
lgb_val_pred = lgb_final.predict(X_val)
ensemble_val_pred = XGB_WEIGHT * xgb_val_pred + LGB_WEIGHT * lgb_val_pred

y_val_real = get_real_prices(y_val)
ensemble_val_real = get_real_prices(ensemble_val_pred)

val_rmse = np.sqrt(mean_squared_error(y_val_real, ensemble_val_real))
val_mae = mean_absolute_error(y_val_real, ensemble_val_real)
val_r2 = r2_score(y_val_real, ensemble_val_real)

print(f"\n{'='*50}")
print("ENSEMBLE VALIDATION RESULTS")
print(f"{'='*50}")
print(f"  RMSE: {val_rmse:.2f} TRY")
print(f"  MAE:  {val_mae:.2f} TRY")
print(f"  R2:   {val_r2:.4f}")
print(f"{'='*50}")

# Prepare submission
print("\nPreparing submission file...")
test_df = pd.read_csv(test_path)

test_feature_cols = [col for col in test_df.columns if col not in exclude_cols]
X_test = test_df[test_feature_cols].fillna(0).values

xgb_test_pred = xgb_final.predict(X_test)
lgb_test_pred = lgb_final.predict(X_test)
ensemble_test_pred = XGB_WEIGHT * xgb_test_pred + LGB_WEIGHT * lgb_test_pred
test_predictions_real = get_real_prices(ensemble_test_pred)

submission = pd.DataFrame()
id_col = 'id' if 'id' in test_df.columns else 'ID'
submission['ID'] = test_df[id_col]
submission['TARGET'] = test_predictions_real

os.makedirs(SUBMISSIONS_PATH, exist_ok=True)

filename = f"ensemble_xgb{XGB_WEIGHT}_lgb{LGB_WEIGHT}.csv"
save_file = os.path.join(SUBMISSIONS_PATH, filename)
submission.to_csv(save_file, index=False)

print(f"\nSubmission saved successfully: {save_file}")
