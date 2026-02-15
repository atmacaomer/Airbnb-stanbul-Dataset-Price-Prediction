import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Istanbul important locations
TAKSIM_LAT, TAKSIM_LON = 41.0370, 28.9850
SULTANAHMET_LAT, SULTANAHMET_LON = 41.0054, 28.9768

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance in km between two points"""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

class AirbnbPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.drop_cols_na = []      # column with %80 percent nan values
        self.medians = {}           # medians of numeric column
        self.means = {}             # means of review column
        self.top_properties = []    # top 10 properties
        self.common_amenities = []  # common amenities
        self.train_columns = None
        self.outlier_limit = None   # price outlier limit
        self.kmeans = None          # K-Means for location clustering
        self.is_fitted = False      

    def _parse_bathroom(self, text):     #Generead by AI
        if pd.isna(text): return np.nan
        text_lower = str(text).lower()
        if "half-bath" in text_lower or "half bath" in text_lower: return 0.5
        match = re.search(r"(\d+(\.\d+)?)", text_lower)
        return float(match.group(1)) if match else np.nan

    def fit(self, df):
        df = df.copy()
        if 'price' in df.columns:
            p = df['price'].astype(str).str.replace(",", "").astype(float)
            # Use 99th percentile - extreme prices hurt model performance
            self.outlier_limit = p.quantile(0.99)
        
        threshold = int(df.shape[0] * 0.8)
        nan_counts = df.isnull().sum()
        self.drop_cols_na = nan_counts[nan_counts > threshold].index.tolist()
        
        bath_vals = df['bathrooms_text'].apply(self._parse_bathroom)
        self.medians['bathrooms'] = bath_vals.median()
        self.medians['bedrooms'] = df['bedrooms'].median()
        self.medians['beds'] = df['beds'].median()
        self.medians['days_hosting'] = (pd.to_datetime(df['last_scraped'], errors='coerce') -
                                        pd.to_datetime(df['host_since'], errors='coerce')).dt.days.median()

        # Host response rate median
        if 'host_response_rate' in df.columns:
            rate = df['host_response_rate'].astype(str).str.replace('%', '').replace('nan', np.nan).astype(float)
            self.medians['host_response_rate'] = rate.median()

        self.top_properties = df['property_type'].value_counts().head(10).index.tolist()
        
        review_cols = [c for c in df.columns if 'review_scores' in c]
        for c in review_cols:
            self.means[c] = df[c].mean()
            
        # Amenities Top50
        if 'amenities' in df.columns:
            all_amenities = df['amenities'].astype(str).str.replace('[{}"\']', '', regex=True).str.split(',')
            self.common_amenities = all_amenities.explode().value_counts().head(50).index.str.strip().tolist()

        # K-Means clustering on location (micro-neighborhoods)
        if 'latitude' in df.columns and 'longitude' in df.columns:
            coords = df[['latitude', 'longitude']].dropna()
            self.kmeans = KMeans(n_clusters=80, random_state=42, n_init=10)
            self.kmeans.fit(coords)

        self.is_fitted = True
        return self

    def transform(self, df, is_training=False):
        if not self.is_fitted:
            raise Exception("Preprocessor is not fitted yet! Call fit() first.")
            
        df = df.copy()

        if 'price' in df.columns:
            df['price'] = df['price'].astype(str).str.replace(",", "").astype(float)
            
            if is_training:
                df.dropna(subset=["price"], inplace=True)
                # Remove only invalid prices (0, negative) and extreme outliers
                df = df[(df['price'] > 0) & (df['price'] < self.outlier_limit)]
            
            df['price_log'] = np.log1p(df['price'])
            
            if is_training:
                df['price_log'] = self.scaler.fit_transform(df[['price_log']])
            else:
                df['price_log'] = self.scaler.transform(df[['price_log']])

       
        id_cols = ["scrape_id", "host_id", "Unnamed: 0.1", "Unnamed: 0"]
        cols_to_drop = id_cols + self.drop_cols_na
        df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)
        
        unique_columns = ["listing_url", "picture_url", "host_url", "host_thumbnail_url", "host_picture_url",
                          "license", "host_name", "host_location", "host_about", "host_neighbourhood",
                          "host_verifications", "host_has_profile_pic", "neighbourhood", "source",
                          "neighbourhood_group_cleansed", "neighborhood_overview"]
        df.drop(columns=[c for c in unique_columns if c in df.columns], inplace=True)

        # Parse bathrooms from text and then drop
        if 'bathrooms_text' in df.columns:
            df['bathrooms'] = df['bathrooms_text'].apply(self._parse_bathroom)
            df['bathrooms'] = df['bathrooms'].fillna(self.medians.get('bathrooms', 1))
            df.drop(columns=['bathrooms_text'], inplace=True) 
        
        for col in ['bedrooms', 'beds']:
            if col in df.columns:
                df[col] = df[col].fillna(self.medians.get(col, 1))

        # === NEW FEATURES ===

        # 1. Location-based features
        if 'latitude' in df.columns and 'longitude' in df.columns:
            df['distance_to_taksim'] = haversine_distance(
                df['latitude'], df['longitude'], TAKSIM_LAT, TAKSIM_LON
            )
            df['distance_to_sultanahmet'] = haversine_distance(
                df['latitude'], df['longitude'], SULTANAHMET_LAT, SULTANAHMET_LON
            )
            # European side (west of Bosphorus) - generally more expensive
            df['is_european_side'] = (df['longitude'] < 29.04).astype(int)

            # K-Means micro-neighborhood clusters
            if self.kmeans is not None:
                coords = df[['latitude', 'longitude']].fillna(0)
                df['location_cluster'] = self.kmeans.predict(coords)

        # 2. Host quality features
        if 'host_is_superhost' in df.columns:
            df['host_is_superhost'] = df['host_is_superhost'].map({'t': 1, 'f': 0}).fillna(0).astype(int)

        if 'host_identity_verified' in df.columns:
            df['host_identity_verified'] = df['host_identity_verified'].map({'t': 1, 'f': 0}).fillna(0).astype(int)

        if 'host_response_rate' in df.columns:
            df['host_response_rate'] = df['host_response_rate'].astype(str).str.replace('%', '').replace('nan', np.nan).astype(float)
            df['host_response_rate'] = df['host_response_rate'].fillna(self.medians.get('host_response_rate', 50))

        # 3. Booking features
        if 'instant_bookable' in df.columns:
            df['instant_bookable'] = df['instant_bookable'].map({'t': 1, 'f': 0}).fillna(0).astype(int)

        # 4. Derived ratio features
        if 'beds' in df.columns and 'bedrooms' in df.columns:
            df['beds_per_bedroom'] = df['beds'] / df['bedrooms'].replace(0, 1)

        if 'accommodates' in df.columns and 'beds' in df.columns:
            df['guests_per_bed'] = df['accommodates'] / df['beds'].replace(0, 1)

        if 'accommodates' in df.columns and 'bedrooms' in df.columns:
            df['guests_per_bedroom'] = df['accommodates'] / df['bedrooms'].replace(0, 1)

        # 5. Text-based features
        if 'name' in df.columns:
            df['name_length'] = df['name'].astype(str).str.len()
            # Check for premium keywords
            name_lower = df['name'].astype(str).str.lower()
            df['has_sea_view'] = name_lower.str.contains('sea view|deniz|bosphorus|boğaz', regex=True).astype(int)
            df['has_luxury_keyword'] = name_lower.str.contains('luxury|lux|premium|deluxe', regex=True).astype(int)
            df.drop(columns=['name'], inplace=True)

        if 'description' in df.columns:
            df['description_length'] = df['description'].astype(str).str.len()
            df.drop(columns=['description'], inplace=True)

        # 6. Review aggregate feature
        review_cols = [c for c in df.columns if 'review_scores' in c]
        if len(review_cols) > 0:
            df['review_scores_mean'] = df[review_cols].mean(axis=1)

        # === END NEW FEATURES ===

        if 'host_since' in df.columns and 'last_scraped' in df.columns:
            df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')
            df['last_scraped'] = pd.to_datetime(df['last_scraped'], errors='coerce')
            df['days_hosting'] = (df['last_scraped'] - df['host_since']).dt.days
            df['days_hosting'] = df['days_hosting'].fillna(self.medians.get('days_hosting', 0))
            df.drop(columns=['host_since', 'last_scraped', 'first_review', 'last_review'], errors='ignore', inplace=True)


       
        if 'property_type' in df.columns:
            df['property_type'] = df['property_type'].apply(lambda x: x if x in self.top_properties else 'Other')


        if 'amenities' in df.columns:
            df["amenities"] = df['amenities'].astype(str).str.replace('[{}"\']', '', regex=True).str.split(',')
            df["amenity_count"] = df["amenities"].apply(len)
            
            luxury_amenities = ["Housekeeping", "Fast wifi", "HDTV", "Pool", "Gym", "Sauna", "Jacuzzi", "Hot tub", "Grill", "Beach"]
            target_amenities = list(set(self.common_amenities + luxury_amenities))
            
            for amenity in target_amenities:
                col_name = f"amenity_{amenity.strip().replace(' ', '_').lower()}"
                df[col_name] = df['amenities'].apply(lambda x: 1 if any(amenity.lower() in str(i).lower() for i in x) else 0)
            
            df.drop(columns=['amenities'], inplace=True)

        
        review_cols = [c for c in df.columns if 'review_scores' in c]
        for col in review_cols:
            if col in self.means:
                df[col] = df[col].fillna(self.means[col])

        
        cat_cols = ['room_type', 'neighbourhood_cleansed', 'property_type']
        existing_cats = [c for c in cat_cols if c in df.columns]
        df = pd.get_dummies(df, columns=existing_cats, prefix=['rt', 'nc', 'pt'][:len(existing_cats)], dtype=int)
        
        if is_training:
            self.train_columns = df.columns.tolist()
        else:
            if self.train_columns is None:
                raise Exception("Fit process failed to save columns.")
            df = df.reindex(columns=self.train_columns, fill_value=0)

        df = df.select_dtypes(exclude=['object'])
        
        return df