import pandas as pd
import numpy as np
import os

def preprocess_calendar(calendar_data):
    calendar_data['date'] = pd.to_datetime(calendar_data['date'])
    calendar_data['available'] = calendar_data['available'].map({'t': 1, 'f': 0})
    calendar_data['minimum_nights'] = calendar_data['minimum_nights'].fillna(calendar_data['minimum_nights'].median())
    calendar_data['maximum_nights'] = calendar_data['maximum_nights'].fillna(calendar_data['maximum_nights'].median())
    calendar_data['month'] = calendar_data['date'].dt.month
    calendar_data['day_of_week'] = calendar_data['date'].dt.dayofweek
    calendar_data['year'] = calendar_data['date'].dt.year
    return calendar_data