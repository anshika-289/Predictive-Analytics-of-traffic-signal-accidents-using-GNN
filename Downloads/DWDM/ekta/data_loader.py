import pandas as pd
import numpy as np
import config
import os


def load_and_sample_data():
    """
    Loads the accident dataset and samples up to SAMPLE_SIZE instances.
    Falls back to a synthetic dummy dataset if the CSV is not found.
    """
    if not os.path.exists(config.DATA_PATH):
        print(f"Warning: {config.DATA_PATH} not found. "
              f"Generating a dummy dataset of {config.SAMPLE_SIZE} rows.")
        return generate_dummy_data()

    print(f"Loading data from {config.DATA_PATH}...")
    try:
        df = pd.read_csv(config.DATA_PATH)
        if len(df) > config.SAMPLE_SIZE:
            print(f"Loaded {len(df)} rows. Sampling {config.SAMPLE_SIZE}...")
            df = df.sample(n=config.SAMPLE_SIZE, random_state=config.RANDOM_STATE)
            df.reset_index(drop=True, inplace=True)
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}\nFalling back to dummy data.")
        return generate_dummy_data()


def generate_dummy_data():
    """
    Generates a synthetic dataset that mirrors the real schema.
    Severity distribution is intentionally imbalanced (mirrors real data).
    """
    np.random.seed(config.RANDOM_STATE)
    size = config.SAMPLE_SIZE

    data = {
        'id':                [f"A-{i}" for i in range(size)],
        'severity':          np.random.choice([1, 2, 3, 4], size=size,
                                              p=[0.05, 0.70, 0.20, 0.05]),
        'start_time':        pd.date_range('2020-01-01', periods=size, freq='h').astype(str),
        'end_time':          pd.date_range('2020-01-01 02:00:00', periods=size, freq='h').astype(str),
        'start_lat':         np.random.uniform(25.0, 49.0, size),
        'start_lng':         np.random.uniform(-125.0, -67.0, size),
        'city':              np.random.choice(['City_A', 'City_B', 'City_C', 'City_D'], size),
        'state':             np.random.choice(['CA', 'TX', 'FL', 'NY'], size),
        'temperature_f':     np.random.uniform(10, 100, size),
        'humidity_pct':      np.random.uniform(20, 100, size),
        'visibility_mi':     np.random.choice([1.0, 5.0, 10.0], size),
        'wind_speed_mph':    np.random.uniform(0, 30, size),
        'weather_condition': np.random.choice(['Clear', 'Rain', 'Snow', 'Cloudy'], size),
        'distance_mi':       np.random.uniform(0.1, 5.0, size),
        'traffic_signal':    np.random.choice([True, False], size),
        'junction':          np.random.choice([True, False], size),
        'crossing':          np.random.choice([True, False], size),
        'duration_min':      np.random.uniform(10, 300, size),
    }
    return pd.DataFrame(data)


if __name__ == '__main__':
    df = load_and_sample_data()
    print(df.info())
    print(df.head())