from src.preprocess_train import AirbnbPreprocessor
from src.preprocess_reviews import preprocess_reviews
from src.preprocess_calendar import preprocess_calendar
from utils.merge_data import merge_data
from config.data_config import *
import os
import pandas as pd
import joblib 

train_data_pth = os.path.join(DATA_PATH, "train.csv")
reviews_data_pth = os.path.join(DATA_PATH, "reviews.csv")
calendar_data_pth = os.path.join(DATA_PATH, "calendar.csv")
test_data_pth = os.path.join(DATA_PATH, "test.csv")
processor_save_path = os.path.join(SAVE_PATH, "preprocessor.pkl") 

def main():
    print("Loading and processing auxiliary data...")
    reviews_raw = pd.read_csv(reviews_data_pth)
    calendar_raw = pd.read_csv(calendar_data_pth)
    
    reviews_processed = preprocess_reviews(reviews_raw)
    calendar_processed = preprocess_calendar(calendar_raw)

    processor = AirbnbPreprocessor()

    print("Processing Training Data...")
    train_df = pd.read_csv(train_data_pth)
    processor.fit(train_df)
    

    train_transformed = processor.transform(train_df, is_training=True)
    
    os.makedirs(SAVE_PATH, exist_ok=True)
    joblib.dump(processor, processor_save_path)
    print(f"Preprocessor saved to {processor_save_path}")
    train_final = merge_data(train_transformed, calendar_processed, reviews_processed)
    train_final.to_csv(os.path.join(SAVE_PATH, "training.csv"), index=False)

    print("Processing Test Data...")
    test_df = pd.read_csv(test_data_pth)
    
    test_transformed = processor.transform(test_df, is_training=False)
    
    test_final = merge_data(test_transformed, calendar_processed, reviews_processed)
    test_final.to_csv(os.path.join(SAVE_PATH, "test.csv"), index=False)
    
    print("All done! Files are ready.")

if __name__ == "__main__":
    main()