# Istanbul Airbnb Price Prediction

Kaggle competition project for predicting nightly prices of Airbnb listings in Istanbul using gradient boosting models.

## Project Structure

```
YZV311_2526_4/
├── config/
│   └── data_config.py              # Data paths and configuration
├── src/
│   ├── preprocess_train.py         # Main preprocessing pipeline (AirbnbPreprocessor class)
│   ├── preprocess_reviews.py       # Reviews data processing
│   ├── preprocess_calendar.py      # Calendar data processing
│   └── feature_engineering/
│       ├── target_encoder.py       # K-Fold target encoding implementation
│       └── external_features.py    # Calendar/reviews feature extraction
├── utils/
│   ├── merge_data.py               # Data merging utilities
│   ├── preprocess_save.py          # Save/load preprocessed data
│   └── optimize_ensemble.py        # Ensemble weight optimization
├── preprocess_explore/
│   ├── project_data/               # Raw data files
│   └── final_data/                 # Preprocessed data and fitted preprocessor
├── submissions/                    # Kaggle submission CSV files
├── oof_predictions/                # Out-of-fold predictions for stacking
├── train_XGBoost.py                # XGBoost model training
├── train_LightGBM.py               # LightGBM model training
├── train_optuna.py                 # Hyperparameter tuning with Optuna
├── train_stacking.py               # Stacking ensemble implementation
├── train_Ensemble.py               # Weighted average ensemble
├── train_Ridge.py                  # Ridge regression baseline
├── train_randomForest.py           # Random forest baseline
└── train_weighted.py               # Sample weighting experiments
```

## Requirements

- Python 3.10 or higher
- pandas
- numpy
- scikit-learn
- xgboost
- lightgbm
- optuna
- scipy
- joblib
- matplotlib

Install all dependencies:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm optuna scipy joblib matplotlib
```

## Environment

Tested on:
- macOS (Apple Silicon M-series)
- Python 3.14

Should work on any platform with Python 3.10+.

## Data Setup

Place the competition data files in `preprocess_explore/project_data/`:

```
preprocess_explore/project_data/
├── train.csv       # Training data with price labels (~43K rows)
├── test.csv        # Test data for submission (~7.5K rows)
├── reviews.csv     # User reviews with dates (~516K rows)
└── calendar.csv    # Daily availability (~10.8M rows)
```

## How to Run

### Step 1: Preprocessing

Run the preprocessing pipeline to prepare data:

```bash
python -m utils.preprocess_save
```

This will:
- Load and merge raw data files
- Handle missing values and outliers (99th percentile)
- Apply log transformation and scaling to prices
- Generate engineered features (distances, clusters, etc.)
- Save processed data and fitted preprocessor to `preprocess_explore/final_data/`

### Step 2: Train Models

Train individual models:

```bash
python train_XGBoost.py
python train_LightGBM.py
```

Or run hyperparameter tuning with Optuna (takes ~30 min):

```bash
python train_optuna.py
```

### Step 3: Generate Ensemble

Create weighted ensemble submission:

```bash
python train_Ensemble.py
```

Submission files are saved to `submissions/` directory.

## Model Details

### Preprocessing Pipeline
- Log transformation on price (np.log1p)
- StandardScaler normalization
- One-hot encoding for categorical variables
- K-Fold target encoding for high cardinality features
- K-Means clustering (80 clusters) for location

### Feature Engineering
- Haversine distance to Taksim and Sultanahmet
- European/Asian side indicator
- Host quality metrics (superhost, response rate, etc.)
- Derived ratios (beds per bedroom, guests per bed)
- Text features (name length, luxury keywords, sea view)
- Amenities binary encoding (top 50)

### Models Used
- XGBoost (gradient boosting)
- LightGBM (gradient boosting)
- Ridge Regression (baseline)

### Ensemble Strategy
- 5-Fold cross-validation
- Weighted average with optimized weights (scipy.optimize)
- Multi-seed averaging for variance reduction

## Results

| Model | CV RMSE (TRY) | Kaggle Score |
|-------|---------------|--------------|
| Ridge Baseline | ~2300 | - |
| XGBoost | 1890 | 0.52928 |
| LightGBM | 1889 | 0.52158 |
| Optuna Ensemble | 1881 | 0.50736 |

Best submission: `submissions/optuna_tuned_ensemble.csv`

## Notes

- Always run scripts from the project root directory
- The preprocessor.pkl ensures consistent scaling between train and test
- Early stopping (50 rounds) is used to prevent overfitting
- Target encoding uses out-of-fold predictions to avoid data leakage
