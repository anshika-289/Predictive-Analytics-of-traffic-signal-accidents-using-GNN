import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import config

class AccidentSeverityGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=config.HIDDEN_CHANNELS, out_channels=4):
        """
        GraphSAGE model for node classification (Severity 1-4).
        """
        super(AccidentSeverityGNN, self).__init__()
        # GraphSAGE layers are very effective for large homogenous graphs
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # First GraphSAGE layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        
        # Second GraphSAGE layer
        x = self.conv2(x, edge_index)
        
        # Output log probabilities for classes
        return F.log_softmax(x, dim=1)
