import pandas as pd
import numpy as np
import os

def preprocess_reviews(reviews_data):
    reviews_data['date'] = pd.to_datetime(reviews_data['date'])
    reviews_data['month'] = reviews_data['date'].dt.month
    reviews_data['year'] = reviews_data['date'].dt.year
    return reviews_data
