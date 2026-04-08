import torch
import torch.nn.functional as F
from model import AccidentSeverityGNN
import config

def train_model(data, epochs=config.EPOCHS, lr=config.LEARNING_RATE):
    """
    Trains the GNN on the spatial graph dataset.
    """
    print(f"Training GNN for {epochs} epochs...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Define model
    model = AccidentSeverityGNN(in_channels=data.num_features).to(device)
    data = data.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        # We only compute the loss on the training nodes
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            train_acc = evaluate(model, data, data.train_mask)
            val_acc = evaluate(model, data, data.test_mask)
            print(f'Epoch {epoch+1:03d}, Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
            
    print("Training finished.")
    return model

def evaluate(model, data, mask):
    """
    Evaluates mode accuracy on a specific node mask
    """
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pred = logits[mask].max(1)[1]
        correct = pred.eq(data.y[mask]).sum().item()
        acc = correct / mask.sum().item()
    return acc

def test_model(model, data):
    """
    Computes final test accuracy after training
    """
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pred = logits[data.test_mask].max(1)[1]
        correct = pred.eq(data.y[data.test_mask]).sum().item()
        acc = correct / data.test_mask.sum().item()

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Test Accuracy: {acc:.4f}")
    print("=======================================\n")

    return acc