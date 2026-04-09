import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import config


def extract_time_features(df):
    """
    Extract rich time features including cyclic encodings.
    Cyclic encoding (sin/cos) prevents the model from treating 23:00 and 00:00 as far apart.
    """
    df['start_time'] = pd.to_datetime(df['start_time'])
    df['hour']    = df['start_time'].dt.hour
    df['weekday'] = df['start_time'].dt.weekday
    df['month']   = df['start_time'].dt.month

    # --- Cyclic time encodings ---
    df['hour_sin']    = np.sin(2 * np.pi * df['hour']    / 24)
    df['hour_cos']    = np.cos(2 * np.pi * df['hour']    / 24)
    df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)
    df['month_sin']   = np.sin(2 * np.pi * df['month']   / 12)
    df['month_cos']   = np.cos(2 * np.pi * df['month']   / 12)

    # --- Is rush hour? (7-9 AM or 4-7 PM) ---
    df['is_rush_hour'] = df['hour'].apply(
        lambda h: 1 if (7 <= h <= 9) or (16 <= h <= 19) else 0
    )

    # --- Is weekend? ---
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)

    # --- Is night? (9 PM - 5 AM) ---
    df['is_night'] = df['hour'].apply(lambda h: 1 if h >= 21 or h <= 5 else 0)

    return df


def clean_and_engineer(df):
    """
    Cleans data, encodes categorical vars, scales numerical vars,
    and adds interaction / domain features for higher accuracy.
    """
    print("Starting Feature Engineering...")

    num_cols  = ['temperature_f', 'humidity_pct', 'visibility_mi',
                 'wind_speed_mph', 'distance_mi', 'duration_min']
    cat_cols  = ['city', 'state', 'weather_condition']
    bool_cols = ['traffic_signal', 'junction', 'crossing']

    # 1. Fill NA values
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        df[c] = df[c].fillna('Unknown')
    for c in bool_cols:
        df[c] = df[c].fillna(False).astype(int)

    # 2. Extract Time Features (including cyclic)
    df = extract_time_features(df)

    # 3. Label encoding for categorical variables
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # 4. Interaction / domain features
    #    These directly encode domain knowledge about accident risk
    df['bad_weather'] = (
        df['visibility_mi'].lt(df['visibility_mi'].median()).astype(int) +
        df['wind_speed_mph'].gt(df['wind_speed_mph'].quantile(0.75)).astype(int)
    )  # 0, 1, or 2 — composite bad weather score

    df['speed_visibility_ratio'] = (
        df['wind_speed_mph'] / (df['visibility_mi'].clip(lower=0.1))
    )  # higher = more dangerous conditions

    df['temp_humidity_interaction'] = df['temperature_f'] * df['humidity_pct']

    df['multi_hazard'] = (
        df['traffic_signal'].astype(int) +
        df['junction'].astype(int) +
        df['crossing'].astype(int)
    )  # number of hazard indicators present (0-3)

    df['high_duration'] = (
        df['duration_min'].gt(df['duration_min'].quantile(0.75))
    ).astype(int)  # long-lasting accidents tend to be more severe

    # 5. Define final feature set
    cyclic_cols      = ['hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos',
                        'month_sin', 'month_cos']
    flag_cols        = ['is_rush_hour', 'is_weekend', 'is_night']
    interaction_cols = ['bad_weather', 'speed_visibility_ratio',
                        'temp_humidity_interaction', 'multi_hazard', 'high_duration']
    # Keep raw hour/weekday/month too so the model can still use them directly
    raw_time_cols    = ['hour', 'weekday', 'month']

    feature_columns = (num_cols + cat_cols + bool_cols +
                       raw_time_cols + cyclic_cols + flag_cols + interaction_cols)

    # 6. Scale all features together
    scaler = StandardScaler()
    df[feature_columns] = scaler.fit_transform(df[feature_columns])

    # 7. Target Preparation (Severity 1-4 → 0-3)
    df['severity'] = df['severity'].astype(int).clip(lower=1, upper=4)
    y = df['severity'].values - 1

    X      = df[feature_columns].values
    coords = df[['start_lat', 'start_lng']].values

    print(f"Feature Engineering complete. Feature matrix shape: {X.shape}")
    print(f"Feature count: {len(feature_columns)} — {feature_columns}")
    return X, y, coords, encoders, scaler, feature_columns


if __name__ == '__main__':
    from data_loader import load_and_sample_data
    df = load_and_sample_data()
    X, y, coords, _, _, feat_names = clean_and_engineer(df)
    print("X head:", X[:2])
    print("Feature names:", feat_names)