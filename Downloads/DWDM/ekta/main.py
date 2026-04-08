import random
import torch
import numpy as np

# Import modules from our project
import config
from data_loader import load_and_sample_data
from feature_engineering import clean_and_engineer
from graph_construction import build_spatial_graph
from train import train_model
from global_feature_importance import compute_global_feature_importance
from explain import explain_predictions
from lime_explain import explain_with_lime
from train import train_model, test_model

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def main():
    print("==================================================")
    print(" Accident Severity Prediction - End to End Pipeline")
    print("==================================================\n")
    
    set_seed(config.RANDOM_STATE)
    
    # Step 1: Load Data
    print("[1/5] Loading and Sampling Dataset...")
    df = load_and_sample_data()
    print(f"Dataset Shape: {df.shape}\n")
    
    # Step 2: Feature Engineering & Cleaning
    print("[2/5] Cleaning and Engineering Features...")
    X, y, coords, encoders, scaler = clean_and_engineer(df)
    
    num_cols = ['temperature_f', 'humidity_pct', 'visibility_mi', 'wind_speed_mph', 'distance_mi', 'duration_min']
    cat_cols = ['city', 'state', 'weather_condition']
    bool_cols = ['traffic_signal', 'junction', 'crossing']
    feature_names = num_cols + cat_cols + bool_cols + ['hour', 'weekday', 'month']
    
    print(f"Total Features: {len(feature_names)}\n")
    
    # Step 3: Spatial Graph Construction
    print("[3/5] Constructing Spatial Graph...")
    graph_data = build_spatial_graph(X, y, coords)
    print(f"Graph Data: {graph_data}\n")
    
    # Step 4: GNN Model Training
    print("[4/5] Training Graph Neural Network...")
    model = train_model(graph_data)
    print("Model Training Completed.\n")

    # NEW: Final test accuracy
    test_acc = test_model(model, graph_data)
    print(test_acc)

    # # Step 5: Explainable AI
    # print("[5/5] Generating Global Explanations across Test Nodes...")
    #
    # # GNNExplainer (already there)
    # compute_global_feature_importance(model, graph_data, feature_names, num_test_nodes=20)
    #
    # # SHAP-like Gradient Explanation
    # print("\n[6/6] Generating SHAP-based Feature Importance...")
    # explain_predictions(model, graph_data, feature_names)
    #
    # print("\n[7/7] Generating LIME explanation for one test node...")
    # class_names = ["Severity_1", "Severity_2", "Severity_3", "Severity_4"]
    # explain_with_lime(model, graph_data, feature_names, class_names=class_names, num_features=10)

if __name__ == '__main__':
    main()
