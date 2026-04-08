import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'clean_accidents.csv')

# Data configuration
SAMPLE_SIZE = 50000
RANDOM_STATE = 42

# Graph Configuration
K_NEIGHBORS = 5

# Model Training Config
EPOCHS = 50
LEARNING_RATE = 0.01
HIDDEN_CHANNELS = 64
TEST_SIZE_SPLIT = 0.2

# Features included in the dataset:
COLUMNS = [
    'id', 'severity', 'start_time', 'end_time', 'start_lat', 'start_lng', 
    'city', 'state', 'temperature_f', 'humidity_pct', 'visibility_mi', 
    'wind_speed_mph', 'weather_condition', 'distance_mi', 'traffic_signal', 
    'junction', 'crossing', 'duration_min'
]
