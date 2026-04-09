import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'clean_accidents1 (1).csv')

# Data configuration
SAMPLE_SIZE = 50000
RANDOM_STATE = 42

# Graph Configuration — increased k for richer neighborhood context
K_NEIGHBORS = 10  # was 5; more neighbors = richer message passing

# Model Training Config — tuned for convergence
EPOCHS = 150          # was 50; GNNs need more epochs to converge
LEARNING_RATE = 0.005 # was 0.01; lower LR with scheduler works better
HIDDEN_CHANNELS = 128 # was 64; more capacity
NUM_LAYERS = 3        # new: 3-layer GNN for deeper neighborhood aggregation
DROPOUT = 0.3         # was implicit 0.5; reduced to prevent underfitting
TEST_SIZE_SPLIT = 0.2

# Features included in the dataset:
COLUMNS = [
    'id', 'severity', 'start_time', 'end_time', 'start_lat', 'start_lng',
    'city', 'state', 'temperature_f', 'humidity_pct', 'visibility_mi',
    'wind_speed_mph', 'weather_condition', 'distance_mi', 'traffic_signal',
    'junction', 'crossing', 'duration_min'
]