"""
Ensemble Weight Optimizer
Uses scipy.optimize to find optimal weights for model blending
"""
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
from config.data_config import SAVE_PATH, SUBMISSIONS_PATH


def get_real_prices(scaled_values, scaler):
    """Convert log-scaled normalized values back to real prices"""
    unscaled = scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return np.expm1(unscaled).flatten()


def rmse_loss(weights, predictions, y_true, scaler):
    """
    Calculate RMSE for weighted ensemble predictions.

    Args:
        weights: Array of weights (will be normalized to sum to 1)
        predictions: List of prediction arrays
        y_true: Ground truth (log-scaled)
        scaler: Scaler for inverse transform
    """
    # Normalize weights to sum to 1
    weights = np.array(weights)
    weights = weights / weights.sum()

    # Weighted average prediction
    ensemble_pred = np.zeros_like(predictions[0])
    for w, pred in zip(weights, predictions):
        ensemble_pred += w * pred

    # Convert to real prices and calculate RMSE
    y_true_real = get_real_prices(y_true, scaler)
    ensemble_real = get_real_prices(ensemble_pred, scaler)

    return np.sqrt(mean_squared_error(y_true_real, ensemble_real))


def optimize_weights(oof_df, scaler, model_cols):
    """
    Find optimal weights for ensemble using scipy.optimize.

    Args:
        oof_df: DataFrame with OOF predictions
        scaler: Scaler for inverse transform
        model_cols: List of column names containing OOF predictions

    Returns:
        dict: Optimal weights for each model
    """
    y_true = oof_df['price_log'].values
    predictions = [oof_df[col].values for col in model_cols]

    # Initial weights (equal)
    n_models = len(model_cols)
    initial_weights = np.ones(n_models) / n_models

    # Bounds: each weight between 0 and 1
    bounds = [(0, 1) for _ in range(n_models)]

    # Constraint: weights sum to 1
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}

    # Optimize
    result = minimize(
        rmse_loss,
        initial_weights,
        args=(predictions, y_true, scaler),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )

    optimal_weights = result.x / result.x.sum()  # Normalize

    return {col: w for col, w in zip(model_cols, optimal_weights)}, result.fun


def main():
    print("="*60)
    print("ENSEMBLE WEIGHT OPTIMIZATION")
    print("="*60)

    # Load preprocessor for scaler
    pkl_path = os.path.join(SAVE_PATH, "preprocessor.pkl")
    processor = joblib.load(pkl_path)
    scaler = processor.scaler

    # Load OOF predictions
    oof_path = 'oof_predictions/oof_predictions.csv'
    test_path = 'oof_predictions/test_predictions.csv'

    if not os.path.exists(oof_path):
        print(f"Error: {oof_path} not found. Run train_with_target_encoding.py first.")
        return

    oof_df = pd.read_csv(oof_path)
    test_df = pd.read_csv(test_path)

    print(f"\nOOF predictions shape: {oof_df.shape}")
    print(f"Test predictions shape: {test_df.shape}")

    # Model columns
    model_cols = ['lgb_oof', 'xgb_oof']
    test_model_cols = ['lgb_pred', 'xgb_pred']

    # Calculate individual model scores
    print("\n" + "-"*40)
    print("Individual Model Scores (OOF):")
    print("-"*40)

    y_true = oof_df['price_log'].values

    for col in model_cols:
        pred = oof_df[col].values
        y_true_real = get_real_prices(y_true, scaler)
        pred_real = get_real_prices(pred, scaler)
        rmse = np.sqrt(mean_squared_error(y_true_real, pred_real))
        print(f"{col}: RMSE = {rmse:.2f} TRY")

    # Optimize weights
    print("\n" + "-"*40)
    print("Optimizing Ensemble Weights...")
    print("-"*40)

    optimal_weights, best_rmse = optimize_weights(oof_df, scaler, model_cols)

    print("\nOptimal Weights:")
    for model, weight in optimal_weights.items():
        print(f"  {model}: {weight:.4f}")

    print(f"\nOptimized Ensemble RMSE: {best_rmse:.2f} TRY")

    # Try different fixed combinations for comparison
    print("\n" + "-"*40)
    print("Comparison with Fixed Weights:")
    print("-"*40)

    fixed_combos = [
        {'lgb_oof': 0.5, 'xgb_oof': 0.5},
        {'lgb_oof': 0.4, 'xgb_oof': 0.6},
        {'lgb_oof': 0.3, 'xgb_oof': 0.7},
        {'lgb_oof': 0.6, 'xgb_oof': 0.4},
    ]

    predictions = [oof_df[col].values for col in model_cols]

    for combo in fixed_combos:
        weights = [combo[col] for col in model_cols]
        rmse = rmse_loss(weights, predictions, y_true, scaler)
        print(f"LGB={combo['lgb_oof']:.1f}, XGB={combo['xgb_oof']:.1f}: RMSE = {rmse:.2f}")

    # Generate optimized submission
    print("\n" + "-"*40)
    print("Generating Optimized Submission...")
    print("-"*40)

    # Apply optimal weights to test predictions
    test_ensemble = np.zeros(len(test_df))
    for model_col, test_col in zip(model_cols, test_model_cols):
        weight = optimal_weights[model_col]
        test_ensemble += weight * test_df[test_col].values

    # Convert to real prices
    test_real = get_real_prices(test_ensemble, scaler)

    # Load original test for IDs
    original_test = pd.read_csv(os.path.join(SAVE_PATH, "test.csv"))

    # Create submission
    submission = pd.DataFrame({
        'ID': original_test['id'],
        'TARGET': test_real
    })

    os.makedirs(SUBMISSIONS_PATH, exist_ok=True)
    submission_path = os.path.join(SUBMISSIONS_PATH, 'optimized_ensemble.csv')
    submission.to_csv(submission_path, index=False)

    print(f"\nOptimized submission saved to: {submission_path}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Best Weights: LGB={optimal_weights['lgb_oof']:.4f}, XGB={optimal_weights['xgb_oof']:.4f}")
    print(f"OOF RMSE: {best_rmse:.2f} TRY")
    print(f"Submission: {submission_path}")


if __name__ == "__main__":
    main()
