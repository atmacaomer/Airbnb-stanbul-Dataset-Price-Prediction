"""
K-Fold Target Encoder
Implements Out-of-Fold target encoding to prevent data leakage.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


class KFoldTargetEncoder:
    """
    K-Fold Target Encoder for high-cardinality categorical features.

    Uses Out-of-Fold (OOF) encoding during training to prevent leakage:
    - For each fold, the encoding is calculated using only the other folds
    - For test data, uses the global mean from the entire training set

    Includes smoothing to handle rare categories:
    encoding = (count * category_mean + smoothing * global_mean) / (count + smoothing)
    """

    def __init__(self, columns, n_folds=5, smoothing=10, random_state=42):
        """
        Args:
            columns: List of column names to encode
            n_folds: Number of folds for OOF encoding
            smoothing: Smoothing parameter (higher = more regularization toward global mean)
            random_state: Random state for reproducibility
        """
        self.columns = columns
        self.n_folds = n_folds
        self.smoothing = smoothing
        self.random_state = random_state
        self.global_mean = None
        self.encodings = {}  # {column: {category: encoded_value}}
        self.is_fitted = False

    def fit(self, X, y):
        """
        Fit the encoder on training data.
        Calculates global encodings for each category (used for test data).

        Args:
            X: DataFrame with categorical columns
            y: Target variable (pandas Series or numpy array)
        """
        X = X.copy()
        if isinstance(y, np.ndarray):
            y = pd.Series(y, index=X.index)

        self.global_mean = y.mean()

        for col in self.columns:
            if col not in X.columns:
                continue

            # Calculate encoding for each category with smoothing
            agg = pd.DataFrame({
                'mean': y.groupby(X[col]).mean(),
                'count': y.groupby(X[col]).count()
            })

            # Smoothed encoding: regularize rare categories toward global mean
            smoothed_mean = (
                agg['count'] * agg['mean'] + self.smoothing * self.global_mean
            ) / (agg['count'] + self.smoothing)

            self.encodings[col] = smoothed_mean.to_dict()

        self.is_fitted = True
        return self

    def transform_train(self, X, y):
        """
        Transform training data using K-Fold OOF encoding.
        Each sample is encoded using only data from other folds.

        Args:
            X: DataFrame with categorical columns
            y: Target variable

        Returns:
            DataFrame with encoded columns (named {col}_te)
        """
        if not self.is_fitted:
            raise ValueError("Encoder not fitted. Call fit() first.")

        X = X.copy()
        if isinstance(y, np.ndarray):
            y = pd.Series(y, index=X.index)

        # Initialize output columns with global mean
        for col in self.columns:
            if col in X.columns:
                X[f'{col}_te'] = self.global_mean

        # K-Fold OOF encoding
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        for train_idx, val_idx in kf.split(X):
            # Calculate encodings using only training fold
            for col in self.columns:
                if col not in X.columns:
                    continue

                # Get training fold data
                train_X = X.iloc[train_idx]
                train_y = y.iloc[train_idx]

                # Calculate smoothed mean for each category in training fold
                agg = pd.DataFrame({
                    'mean': train_y.groupby(train_X[col]).mean(),
                    'count': train_y.groupby(train_X[col]).count()
                })

                global_mean_fold = train_y.mean()
                smoothed_mean = (
                    agg['count'] * agg['mean'] + self.smoothing * global_mean_fold
                ) / (agg['count'] + self.smoothing)

                encoding_dict = smoothed_mean.to_dict()

                # Apply encoding to validation fold
                val_categories = X.iloc[val_idx][col]
                encoded_values = val_categories.map(encoding_dict).fillna(global_mean_fold)
                X.loc[X.index[val_idx], f'{col}_te'] = encoded_values.values

        return X

    def transform_test(self, X):
        """
        Transform test data using global encodings from training set.

        Args:
            X: DataFrame with categorical columns

        Returns:
            DataFrame with encoded columns (named {col}_te)
        """
        if not self.is_fitted:
            raise ValueError("Encoder not fitted. Call fit() first.")

        X = X.copy()

        for col in self.columns:
            if col not in X.columns:
                continue

            # Use global encodings calculated during fit
            X[f'{col}_te'] = X[col].map(self.encodings[col]).fillna(self.global_mean)

        return X


def apply_target_encoding(train_df, test_df, target_col, categorical_cols, n_folds=5, smoothing=10):
    """
    Convenience function to apply target encoding to train and test sets.

    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        target_col: Name of target column
        categorical_cols: List of categorical columns to encode
        n_folds: Number of folds for OOF encoding
        smoothing: Smoothing parameter

    Returns:
        tuple: (encoded_train_df, encoded_test_df, encoder)
    """
    encoder = KFoldTargetEncoder(
        columns=categorical_cols,
        n_folds=n_folds,
        smoothing=smoothing
    )

    # Fit on training data
    encoder.fit(train_df, train_df[target_col])

    # Transform
    train_encoded = encoder.transform_train(train_df, train_df[target_col])
    test_encoded = encoder.transform_test(test_df)

    return train_encoded, test_encoded, encoder
