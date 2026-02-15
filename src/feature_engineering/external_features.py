"""
External Data Feature Engineering
Extracts features from calendar.csv and reviews.csv
"""
import pandas as pd
import numpy as np
import os


def extract_calendar_features(calendar_path, chunk_size=500000):
    """
    Extract features from calendar.csv (10M+ rows, process in chunks)

    Features:
    - availability_rate: % of days available (lower = more popular/booked)
    - min_nights_mean: Average minimum nights requirement
    - max_nights_mean: Average maximum nights requirement
    """
    print("Processing calendar.csv...")

    # Process in chunks due to large size
    chunks = []
    for chunk in pd.read_csv(calendar_path, chunksize=chunk_size):
        # Convert available to numeric
        chunk['available_num'] = (chunk['available'] == 't').astype(int)

        # Aggregate per listing
        agg = chunk.groupby('listing_id').agg({
            'available_num': 'mean',
            'minimum_nights': 'mean',
            'maximum_nights': 'mean'
        }).reset_index()

        chunks.append(agg)

    # Combine all chunks
    combined = pd.concat(chunks, ignore_index=True)

    # Final aggregation (average across chunks for same listing)
    calendar_features = combined.groupby('listing_id').agg({
        'available_num': 'mean',
        'minimum_nights': 'mean',
        'maximum_nights': 'mean'
    }).reset_index()

    calendar_features.columns = ['listing_id', 'availability_rate', 'min_nights_mean', 'max_nights_mean']

    print(f"  Calendar features extracted for {len(calendar_features)} listings")
    return calendar_features


def extract_review_features(reviews_path):
    """
    Extract features from reviews.csv

    Features:
    - review_count: Total number of reviews
    - days_since_last_review: Recency indicator
    - review_frequency: Reviews per 30 days (based on date range)
    """
    print("Processing reviews.csv...")

    reviews = pd.read_csv(reviews_path)
    reviews['date'] = pd.to_datetime(reviews['date'], errors='coerce')

    # Reference date (latest date in dataset)
    max_date = reviews['date'].max()

    # Aggregate per listing
    review_features = reviews.groupby('listing_id').agg({
        'date': ['count', 'max', 'min']
    }).reset_index()

    review_features.columns = ['listing_id', 'review_count', 'last_review_date', 'first_review_date']

    # Calculate derived features
    review_features['days_since_last_review'] = (max_date - review_features['last_review_date']).dt.days
    review_features['review_span_days'] = (review_features['last_review_date'] - review_features['first_review_date']).dt.days

    # Review frequency (reviews per 30 days)
    review_features['review_frequency'] = review_features['review_count'] / (review_features['review_span_days'].replace(0, 1) / 30)

    # Clean up
    review_features = review_features[['listing_id', 'review_count', 'days_since_last_review', 'review_frequency']]

    # Fill inf values
    review_features['review_frequency'] = review_features['review_frequency'].replace([np.inf, -np.inf], 0)

    print(f"  Review features extracted for {len(review_features)} listings")
    return review_features


def merge_external_features(df, calendar_features, review_features, id_col='id'):
    """
    Merge external features into main dataframe
    """
    df = df.copy()

    # Merge calendar features
    df = df.merge(calendar_features, left_on=id_col, right_on='listing_id', how='left')
    if 'listing_id' in df.columns:
        df.drop(columns=['listing_id'], inplace=True)

    # Merge review features
    df = df.merge(review_features, left_on=id_col, right_on='listing_id', how='left')
    if 'listing_id' in df.columns:
        df.drop(columns=['listing_id'], inplace=True)

    # Fill missing values with median/0
    for col in ['availability_rate', 'min_nights_mean', 'max_nights_mean']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    for col in ['review_count', 'days_since_last_review', 'review_frequency']:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


def main():
    """Test the feature extraction"""
    from config.data_config import DATA_PATH

    calendar_path = os.path.join(DATA_PATH, 'calendar.csv')
    reviews_path = os.path.join(DATA_PATH, 'reviews.csv')

    if os.path.exists(calendar_path):
        cal_features = extract_calendar_features(calendar_path)
        print(cal_features.head())
        print(cal_features.describe())

    if os.path.exists(reviews_path):
        rev_features = extract_review_features(reviews_path)
        print(rev_features.head())
        print(rev_features.describe())


if __name__ == "__main__":
    main()
