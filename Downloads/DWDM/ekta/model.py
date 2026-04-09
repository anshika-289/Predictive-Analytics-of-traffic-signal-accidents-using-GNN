import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, BatchNorm
import config


class ResidualSAGEBlock(nn.Module):
    """
    A single GraphSAGE block with:
    - SAGEConv message passing
    - Batch normalisation (stabilises training)
    - ReLU activation
    - Dropout
    - Residual (skip) connection via a 1×1 linear projection when dims differ
    """
    def __init__(self, in_channels, out_channels, dropout=config.DROPOUT):
        super().__init__()
        self.conv    = SAGEConv(in_channels, out_channels)
        self.bn      = BatchNorm(out_channels)
        self.dropout = dropout

        # Project input to out_channels for the skip connection if dims differ
        self.skip = (
            nn.Linear(in_channels, out_channels, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x, edge_index):
        residual = self.skip(x)
        x = self.conv(x, edge_index)
        x = self.bn(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x + residual   # residual connection


class AccidentSeverityGNN(nn.Module):
    """
    Deep GraphSAGE model for accident severity node classification (4 classes).

    Architecture:
        Input → [ResidualSAGEBlock × NUM_LAYERS] → FC head → log_softmax

    Key improvements over baseline:
    - 3 layers instead of 2  (deeper neighbourhood aggregation)
    - 128 hidden channels instead of 64  (more capacity)
    - Batch normalisation after each conv  (stable training)
    - Residual / skip connections  (better gradient flow)
    - Reduced dropout 0.3 instead of 0.5  (less underfitting)
    - MLP classification head  (richer decision boundary)
    """

    def __init__(self, in_channels,
                 hidden_channels=config.HIDDEN_CHANNELS,
                 out_channels=4,
                 num_layers=config.NUM_LAYERS,
                 dropout=config.DROPOUT):
        super().__init__()

        self.layers = nn.ModuleList()

        # First layer: in_channels → hidden_channels
        self.layers.append(ResidualSAGEBlock(in_channels, hidden_channels, dropout))

        # Middle layers: hidden_channels → hidden_channels
        for _ in range(num_layers - 2):
            self.layers.append(ResidualSAGEBlock(hidden_channels, hidden_channels, dropout))

        # Last GNN layer: hidden_channels → hidden_channels // 2
        self.layers.append(ResidualSAGEBlock(hidden_channels, hidden_channels // 2, dropout))

        # MLP head for classification
        self.head = nn.Sequential(
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels // 4, out_channels)
        )

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
        x = self.head(x)
        return F.log_softmax(x, dim=1)