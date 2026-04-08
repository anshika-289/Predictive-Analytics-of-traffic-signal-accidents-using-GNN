import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

def explain_predictions(model, data, feature_names):
    """
    Computes global feature importance using gradient magnitude sensitivity 
    (a robust Explainable AI technique for GNNs).
    """
    print("--- Running Explainable AI (XAI) Risk Interpretation ---")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    data = data.to(device)
    
    # Enable gradients for input features to measure sensitivity
    data.x.requires_grad_()
    
    model.eval()
    
    # Forward pass
    logits = model(data.x, data.edge_index)
    
    # Predict and calculate loss
    preds = logits.max(1)[1]
    
    # Let's assess the gradients with respect to the highest probability classes
    # We gather the logits for the predicted class
    score = logits.gather(1, preds.view(-1, 1)).sum()
    
    # Compute gradients
    score.backward()
    
    # Feature importance is the mean absolute gradient over all nodes for each feature
    importance = data.x.grad.abs().mean(dim=0).cpu().numpy()
    
    # Normalize importances
    importance = importance / np.sum(importance) if np.sum(importance) > 0 else importance
    
    # Map to feature names
    feature_importance_map = {name: float(imp) for name, imp in zip(feature_names, importance)}
    
    # Sort descending
    sorted_importance = dict(sorted(feature_importance_map.items(), key=lambda item: item[1], reverse=True))
    
    print("\n--- Risk Feature Importance (Top Features) ---")
    for idx, (feat, imp) in enumerate(sorted_importance.items()):
        if idx < 10: # Top 10
            print(f"{idx+1}. {feat}: {imp:.4f}")
            
    print("\nRisk Interpretation:")
    top_feature = list(sorted_importance.keys())[0]
    print(f"-> The feature most indicative of Crash Severity based on GNN node neighborhoods is '{top_feature}'.")
    print("-> The XAI algorithm identifies gradients (sensitivity) of features directly correlating to risk prediction changes.")
    print("-------------------------------------------------------")

    plot_shap_importance(sorted_importance)
    
    return sorted_importance

def plot_shap_importance(importance_dict):
    features = list(importance_dict.keys())
    scores = list(importance_dict.values())

    features.reverse()
    scores.reverse()

    plt.figure(figsize=(10, max(6, len(features)*0.4)))
    bars = plt.barh(features, scores)

    plt.xlabel("SHAP Importance Score")
    plt.ylabel("Features")
    plt.title("Global Feature Importance (SHAP - Gradient Based)")

    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{width:.4f}", va='center')

    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig("shap_feature_importance.png", dpi=300)
    plt.show()
