import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import config

def extract_time_features(df):
    """
    Extract hour, weekday, and month from the start_time.
    """
    df['start_time'] = pd.to_datetime(df['start_time'])
    df['hour'] = df['start_time'].dt.hour
    df['weekday'] = df['start_time'].dt.weekday
    df['month'] = df['start_time'].dt.month
    return df

def clean_and_engineer(df):
    """
    Cleans data, encodes categorical vars, and scales numerical vars.
    Returns feature matrix `X` and labels `y`, along with node coordinates.
    """
    print("Starting Feature Engineering...")
    
    # 1. Fill NA values
    num_cols = ['temperature_f', 'humidity_pct', 'visibility_mi', 'wind_speed_mph', 'distance_mi', 'duration_min']
    cat_cols = ['city', 'state', 'weather_condition']
    bool_cols = ['traffic_signal', 'junction', 'crossing']
    
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
        
    for c in cat_cols:
        df[c] = df[c].fillna('Unknown')
    
    for c in bool_cols:
        df[c] = df[c].fillna(False).astype(int)
    
    # 2. Extract Time Features
    df = extract_time_features(df)
    
    # 3. Label encoding for categorical variables
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # 4. Define features
    feature_columns = num_cols + cat_cols + bool_cols + ['hour', 'weekday', 'month']
    
    # 5. Scale numerical features
    scaler = StandardScaler()
    df[feature_columns] = scaler.fit_transform(df[feature_columns])
    
    # 6. Target Preparation (Severity is 1 to 4, mapped to 0 to 3)
    df['severity'] = df['severity'].astype(int)
    # Clamp severity into expected 1-4 bounds just in case
    df['severity'] = df['severity'].clip(lower=1, upper=4)
    y = df['severity'].values - 1  # 0 to 3 classes
    
    X = df[feature_columns].values
    
    # Start coordinates for spatial graph
    coords = df[['start_lat', 'start_lng']].values
    
    print(f"Feature Engineering complete. Final feature matrix shape: {X.shape}")
    return X, y, coords, encoders, scaler

if __name__ == '__main__':
    from data_loader import load_and_sample_data
    df = load_and_sample_data()
    X, y, coords, _, _ = clean_and_engineer(df)
    print("X head:", X[:2])
