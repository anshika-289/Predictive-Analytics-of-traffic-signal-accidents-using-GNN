import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split
import config


def build_spatial_graph(X, y, coords, k=config.K_NEIGHBORS):
    """
    Builds a k-Nearest Neighbours graph using spatial coordinates.

    Improvements over baseline:
    - k=10 (was 5) — richer neighbourhood context per node
    - Bidirectional edges enforced (symmetrized adjacency)
      so every node can receive AND send messages
    - Self-loops added — a node's own features always included in aggregation
    """
    print(f"Building {k}-NN Spatial Graph from {len(coords)} instances...")

    # ── k-NN graph (directed, connectivity) ─────────────────────────────────
    A = kneighbors_graph(coords, n_neighbors=k, mode='connectivity',
                         include_self=False, n_jobs=-1)

    # ── Symmetrize: A | A.T so edges are bidirectional ──────────────────────
    A_sym = (A + A.T).tocoo()
    # Deduplicate: convert to CSR then back to COO
    A_sym = A_sym.tocsr()
    A_sym.data[:] = 1          # binary weights
    A_sym = A_sym.tocoo()

    edge_index = torch.tensor(np.vstack((A_sym.row, A_sym.col)), dtype=torch.long)

    # ── Add self-loops ───────────────────────────────────────────────────────
    num_nodes  = len(y)
    self_loops = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    edge_index = torch.cat([edge_index, self_loops], dim=1)

    # ── Node features & labels ───────────────────────────────────────────────
    x        = torch.tensor(X, dtype=torch.float)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # ── Train / test split (stratified) ─────────────────────────────────────
    indices = np.arange(num_nodes)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=config.TEST_SIZE_SPLIT,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx]   = True

    data = Data(x=x, edge_index=edge_index, y=y_tensor,
                train_mask=train_mask, test_mask=test_mask)

    print(f"Graph Construction complete: {data}")
    print(f"  Nodes: {data.num_nodes}, Edges: {data.num_edges}, "
          f"Features: {data.num_features}")
    return data


if __name__ == '__main__':
    from data_loader import load_and_sample_data
    from feature_engineering import clean_and_engineer
    df = load_and_sample_data()
    X, y, coords, _, _, _ = clean_and_engineer(df)
    data = build_spatial_graph(X, y, coords)
    print("Edge index shape:", data.edge_index.shape)