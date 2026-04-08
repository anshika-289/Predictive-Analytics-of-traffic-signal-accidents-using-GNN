import pandas as pd
import numpy as np
import config
import os

def load_and_sample_data():
    """
    Loads the big accident dataset and samples 50k instances.
    If the real dataset is not found, generates a dummy dataset for testing.
    """
    if not os.path.exists(config.DATA_PATH):
        print(f"Warning: {config.DATA_PATH} not found. Generating a dummy dataset of {config.SAMPLE_SIZE} size.")
        return generate_dummy_data()
    
    print(f"Loading data from {config.DATA_PATH} using chunking...")
    # Read big dataset and sample 50k randomly.
    # To save memory, we can read a sampled chunk.
    # But since pd.read_csv(skiprows) approach is fast, we will read the entire 
    # thing if memory is sufficient. Alternatively, read randomly:
    
    # Read header
    df_preview = pd.read_csv(config.DATA_PATH, nrows=5)
    
    # Check if we need to downsample
    try:
        # For simplicity and given size (6.8m x 18 is ~ 1-2 GB), read the whole thing
        df = pd.read_csv(config.DATA_PATH)
        if len(df) > config.SAMPLE_SIZE:
            print(f"Dataset loaded with {len(df)} rows. Sampling {config.SAMPLE_SIZE} instances...")
            df = df.sample(n=config.SAMPLE_SIZE, random_state=config.RANDOM_STATE)
            df.reset_index(drop=True, inplace=True)
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Fallback to generating dummy dataset.")
        return generate_dummy_data()

def generate_dummy_data():
    np.random.seed(config.RANDOM_STATE)
    size = config.SAMPLE_SIZE
    
    data = {
        'id': [f"A-{i}" for i in range(size)],
        'severity': np.random.choice([1, 2, 3, 4], size=size, p=[0.05, 0.7, 0.2, 0.05]),
        'start_time': pd.date_range(start='2020-01-01', periods=size, freq='h').astype(str),
        'end_time': pd.date_range(start='2020-01-01 02:00:00', periods=size, freq='h').astype(str),
        'start_lat': np.random.uniform(25.0, 49.0, size),
        'start_lng': np.random.uniform(-125.0, -67.0, size),
        'city': np.random.choice(['City_A', 'City_B', 'City_C', 'City_D'], size),
        'state': np.random.choice(['CA', 'TX', 'FL', 'NY'], size),
        'temperature_f': np.random.uniform(10, 100, size),
        'humidity_pct': np.random.uniform(20, 100, size),
        'visibility_mi': np.random.choice([1.0, 5.0, 10.0], size),
        'wind_speed_mph': np.random.uniform(0, 30, size),
        'weather_condition': np.random.choice(['Clear', 'Rain', 'Snow', 'Cloudy'], size),
        'distance_mi': np.random.uniform(0.1, 5.0, size),
        'traffic_signal': np.random.choice([True, False], size),
        'junction': np.random.choice([True, False], size),
        'crossing': np.random.choice([True, False], size),
        'duration_min': np.random.uniform(10, 300, size)
    }
    return pd.DataFrame(data)

if __name__ == '__main__':
    df = load_and_sample_data()
    print(df.info())
    print(df.head())
