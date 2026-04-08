import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
import config

def build_spatial_graph(X, y, coords, k=config.K_NEIGHBORS):
    """
    Builds a k-Nearest Neighbors graph using spatial coordinates (latitude, longitude).
    Converts features and edges into a PyTorch Geometric Data object.
    """
    print(f"Building {k}-NN Spatial Graph from {(len(coords))} instances...")
    
    # Create k-NN graph based on lat, lng
    A = kneighbors_graph(coords, n_neighbors=k, mode='connectivity', include_self=False)
    
    # Extract edges (COO format is required by PyTorch Geometric)
    A_coo = A.tocoo()
    edge_index = torch.tensor(np.vstack((A_coo.row, A_coo.col)), dtype=torch.long)
    
    # Node features and labels
    x = torch.tensor(X, dtype=torch.float)
    y_tensor = torch.tensor(y, dtype=torch.long)
    
    # Create mask for training and testing
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=config.TEST_SIZE_SPLIT, random_state=config.RANDOM_STATE, stratify=y)
    
    train_mask = torch.zeros(len(y), dtype=torch.bool)
    test_mask = torch.zeros(len(y), dtype=torch.bool)
    
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    
    # PyTorch Geometric Data Object
    data = Data(x=x, edge_index=edge_index, y=y_tensor, train_mask=train_mask, test_mask=test_mask)
    
    print(f"Graph Construction complete: {data}")
    return data

if __name__ == '__main__':
    from data_loader import load_and_sample_data
    from feature_engineering import clean_and_engineer
    df = load_and_sample_data()
    X, y, coords, _, _ = clean_and_engineer(df)
    data = build_spatial_graph(X, y, coords)
    print("Edge index shape:", data.edge_index.shape)
