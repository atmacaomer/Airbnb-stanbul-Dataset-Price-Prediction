import pandas as pd
import numpy as np
import os


def merge_data(train_df, calendar_df, reviews_df):
    print("Train shape:", train_df.shape)
    print("Reviews shape:", reviews_df.shape)
    print("Calendar shape:", calendar_df.shape)
    # Convert date to datetime
    reviews_df['date'] = pd.to_datetime(reviews_df['date'])

    # Aggregate
    reviews_agg = reviews_df.groupby('listing_id').agg({
        'date': ['count', 'min', 'max']
    }).reset_index()

    # Flatten columns
    reviews_agg.columns = ['listing_id', 'num_reviews', 'first_review_date', 'last_review_date']

    # Calculate recency (days since last review)
    # Using the max date in the dataset as the reference point
    ref_date = reviews_df['date'].max()
    reviews_agg['days_since_last_review'] = (ref_date - reviews_agg['last_review_date']).dt.days

    # We can drop the date columns if we only want numeric features, 
    # or keep them for further feature engineering.
    # For now, let's keep num_reviews and days_since_last_review
    reviews_feats = reviews_agg[['listing_id', 'num_reviews', 'days_since_last_review']]

    print("Reviews features shape:", reviews_feats.shape)


    # Convert date to datetime
    calendar_df['date'] = pd.to_datetime(calendar_df['date'])

    # Check available column values
    # Assuming 0/1 or t/f. Preprocessing usually converts to 0/1.
    # If it's boolean, we convert to int.
    if calendar_df['available'].dtype == 'object':
        # If 't'/'f', map to 1/0
        calendar_df['available'] = calendar_df['available'].map({'t': 1, 'f': 0})

    # Aggregate
    calendar_agg = calendar_df.groupby('listing_id').agg({
        'available': ['mean', 'count'], # mean is availability rate
        'minimum_nights': 'mean',
        'maximum_nights': 'mean'
    }).reset_index()

    # Flatten columns
    calendar_agg.columns = ['listing_id', 'availability_rate', 'calendar_days_count', 'avg_min_nights', 'avg_max_nights']

    print("Calendar features shape:", calendar_agg.shape)

    # Merge reviews features
# Left join to keep all listings in train, filling missing with 0 for counts or appropriate values
    train_merged = train_df.merge(reviews_feats, left_on='id', right_on='listing_id', how='left')

    # Fill missing reviews info
    # If no reviews, num_reviews = 0. days_since_last_review could be a large number or -1.
    train_merged['num_reviews'] = train_merged['num_reviews'].fillna(0)
    # For days_since_last_review, maybe fill with max value or a specific indicator. 
    # Filling with -1 for now to indicate "never reviewed" (or handle as NaN in models)
    train_merged['days_since_last_review'] = train_merged['days_since_last_review'].fillna(-1)

    # Drop redundant listing_id
    train_merged.drop(columns=['listing_id'], inplace=True)

    # Merge calendar features
    train_merged = train_merged.merge(calendar_agg, left_on='id', right_on='listing_id', how='left')

    # Fill missing calendar info
    # If no calendar data, availability might be unknown.
    train_merged['availability_rate'] = train_merged['availability_rate'].fillna(0) # or mean?
    train_merged['avg_min_nights'] = train_merged['avg_min_nights'].fillna(train_merged['minimum_nights'])
    train_merged['avg_max_nights'] = train_merged['avg_max_nights'].fillna(train_merged['maximum_nights'])

    # Drop listing_id again
    train_merged.drop(columns=['listing_id'], inplace=True)

    print("Final merged shape:", train_merged.shape)

    return train_merged