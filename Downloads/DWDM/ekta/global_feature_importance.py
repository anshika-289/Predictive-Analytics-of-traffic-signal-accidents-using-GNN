import torch
import numpy as np
import matplotlib.pyplot as plt

def compute_global_feature_importance(model, data, feature_names, num_test_nodes=20):
    """
    Computes global feature importance by running GNNExplainer on a subset of test nodes
    and aggregating the node masks (feature importance).
    
    Args:
        model: The trained GNN model
        data: The PyTorch Geometric Data object with .x, .edge_index, .y, .test_mask
        feature_names: List of strings corresponding to the features in data.x
        num_test_nodes: Number of nodes to aggregate over (e.g., 10 or 20 for fast execution)
    """
    device = next(model.parameters()).device
    model.eval()
    
    # 1. Select multiple test nodes from test_mask
    test_indices = torch.where(data.test_mask)[0]
    # Bound it to avoid indexing errors if there are very few test nodes
    num_nodes_to_sample = min(num_test_nodes, len(test_indices))
    selected_nodes = test_indices[:num_nodes_to_sample].tolist()
    
    print(f"Running GNNExplainer on {len(selected_nodes)} test nodes for global importance...")
    
    feature_importances_list = []
    
    # 2 & 3. Run GNNExplainer and Extract node_mask
    try:
        # --> Option A: PyG version >= 2.2 (Modern API using Explainer wrapper)
        from torch_geometric.explain import Explainer, GNNExplainer
        print("Using PyG >= 2.2 Explainer API")
        
        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=100), # 100 epochs is usually sufficient and faster
            explanation_type='model',           # 'model' explains the model prediction
            node_mask_type='attributes',        # 'attributes' gives a mask per feature
            edge_mask_type='object',
            model_config=dict(
                mode='multiclass_classification',
                task_level='node',
                return_type='log_probs',        # Ensure this matches your model output (log_softmax)
            ),
        )
        
        for i, node_idx in enumerate(selected_nodes):
            # Pass correct target for each node using ground-truth data.y
            target = data.y[node_idx].view(-1)
            
            # Using model(x, edge_index) format implicitly in Explainer
            explanation = explainer(data.x, data.edge_index, index=node_idx, target=target)
            
            # Extract node_mask for the targeted node. 
            # In PyG 2.2+, explanation.node_mask is shape [num_nodes, num_features].
            # Therefore, we index exactly at [node_idx] to get the 1D [num_features] vector.
            node_mask = explanation.node_mask[node_idx].cpu().detach().numpy()
            feature_importances_list.append(node_mask)
            
            if (i+1) % 5 == 0:
                print(f"Completed {i+1}/{len(selected_nodes)} nodes...")
                
    except ImportError:
        # --> Option B: PyG version < 2.2 (Older API)
        from torch_geometric.nn import GNNExplainer
        print("Using PyG < 2.2 GNNExplainer API")
        
        # Initialize GNNExplainer
        explainer = GNNExplainer(model, epochs=100, return_type='log_probs')
        
        for i, node_idx in enumerate(selected_nodes):
            # explain_node already returns a 1D node_feat_mask of shape [num_features]
            node_feat_mask, edge_mask = explainer.explain_node(node_idx, data.x, data.edge_index)
            feature_importances_list.append(node_feat_mask.cpu().detach().numpy())
            
            if (i+1) % 5 == 0:
                print(f"Completed {i+1}/{len(selected_nodes)} nodes...")

    # 4. Aggregate all node masks using mean
    # vstack creates a matrix of [num_test_nodes, num_features]
    feature_importances_matrix = np.vstack(feature_importances_list)
    
    # Calculate the mean across the nodes (axis=0) to get global importance
    global_importance = np.mean(feature_importances_matrix, axis=0)
    
    # Normalize features to sum up to 1 for readability (optional but recommended)
    if np.sum(global_importance) > 0:
        global_importance = global_importance / np.sum(global_importance)
        
    # Zip with names and sort descending
    importance_map = {name: float(val) for name, val in zip(feature_names, global_importance)}
    
    # 5. Return a sorted list of features based on importance (1D and printable)
    sorted_importances = dict(sorted(importance_map.items(), key=lambda x: x[1], reverse=True))
    
    print("\n---------- GLOBAL FEATURE IMPORTANCE ----------")
    for feat, imp in sorted_importances.items():
        print(f"{feat:20s} : {imp:.4f}")
    print("---------------------------------------------")
        
    # 6. Plot a bar graph of global feature importance
    plot_feature_importance(sorted_importances)
    
    return sorted_importances

def plot_feature_importance(importance_dict):
    """
    Plots a horizontal bar graph of global feature importance.
    """
    features = list(importance_dict.keys())
    scores = list(importance_dict.values())
    
    # Reverse so the most important feature appears at the top of the horizontal bar chart
    features.reverse()
    scores.reverse()
    
    # Dynamic height based on number of features
    fig_height = max(6, len(features) * 0.4)
    plt.figure(figsize=(10, fig_height))
    
    # Plot bars
    bars = plt.barh(features, scores, color='#2c7bb6', edgecolor='black')
    
    plt.xlabel('Aggregated Importance Score (Mean Node Mask)')
    plt.ylabel('Features')
    plt.title('Global Feature Importance across Test Nodes (GNNExplainer Mean)')
    
    # Add values text next to bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
                 f'{width:.4f}', ha='left', va='center', fontsize=10)
                 
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Save and show
    plt.savefig('global_feature_importance.png', dpi=300, bbox_inches='tight')
    print("Saved feature importance plot to 'global_feature_importance.png'.")
    plt.show()
