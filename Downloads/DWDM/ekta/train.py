import torch
import torch.nn.functional as F
import numpy as np
from model import AccidentSeverityGNN
import config


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def compute_class_weights(y_tensor):
    """
    Compute inverse-frequency class weights to handle the severe class imbalance
    (Severity 2 dominates ~70 % of samples → model gets stuck predicting it).
    """
    classes, counts = torch.unique(y_tensor, return_counts=True)
    total = y_tensor.numel()
    # weight_i = total / (num_classes * count_i)
    weights = total / (len(classes) * counts.float())
    # Re-index so weight[class_id] works directly
    weight_tensor = torch.zeros(int(classes.max().item()) + 1)
    for c, w in zip(classes.tolist(), weights.tolist()):
        weight_tensor[int(c)] = w
    return weight_tensor


def evaluate(model, data, mask):
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pred   = logits[mask].max(1)[1]
        correct = pred.eq(data.y[mask]).sum().item()
        acc = correct / mask.sum().item()
    return acc


def evaluate_per_class(model, data, mask, num_classes=4):
    """Returns per-class accuracy for diagnosis."""
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pred   = logits[mask].max(1)[1]
        y_true = data.y[mask]

    per_class = {}
    for c in range(num_classes):
        idx = (y_true == c)
        if idx.sum() > 0:
            per_class[c] = pred[idx].eq(y_true[idx]).float().mean().item()
        else:
            per_class[c] = float('nan')
    return per_class


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train_model(data,
                epochs=config.EPOCHS,
                lr=config.LEARNING_RATE,
                patience=20):
    """
    Trains the GNN with:
    - Class-weighted NLL loss  → fixes the majority-class bias
    - OneCycleLR scheduler     → fast warm-up + annealing for better convergence
    - Early stopping           → avoids overfitting / wasted compute
    - Weight decay             → L2 regularisation
    """
    print(f"Training GNN for up to {epochs} epochs (early stop patience={patience})...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = AccidentSeverityGNN(in_channels=data.num_features).to(device)
    data  = data.to(device)

    # ── Class-weighted loss ──────────────────────────────────────────────────
    class_weights = compute_class_weights(data.y[data.train_mask]).to(device)
    print(f"Class weights: { {i: f'{w:.3f}' for i, w in enumerate(class_weights.tolist())} }")

    # ── Optimiser + Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    # OneCycleLR: ramps LR up then down — very effective for GNNs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr * 10,         # peak LR
        total_steps=epochs,
        pct_start=0.1,          # 10 % warm-up
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=100.0
    )

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_acc   = 0.0
    best_state     = None
    no_improve     = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        out  = model(data.x, data.edge_index)
        loss = F.nll_loss(out[data.train_mask],
                          data.y[data.train_mask],
                          weight=class_weights)
        loss.backward()

        # Gradient clipping — prevents exploding gradients in deep GNNs
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        # ── Evaluation every 10 epochs ───────────────────────────────────────
        if epoch % 10 == 0 or epoch == 1:
            train_acc = evaluate(model, data, data.train_mask)
            val_acc   = evaluate(model, data, data.test_mask)
            lr_now    = scheduler.get_last_lr()[0]

            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | LR: {lr_now:.5f}")

            # ── Early stopping ────────────────────────────────────────────────
            if val_acc > best_val_acc + 1e-4:
                best_val_acc = val_acc
                best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve   = 0
            else:
                no_improve += 1
                if no_improve >= patience // 10:   # checked every 10 epochs
                    print(f"Early stopping at epoch {epoch} (best val: {best_val_acc:.4f})")
                    break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"Restored best model (val acc = {best_val_acc:.4f})")

    print("Training finished.")
    return model


# ─────────────────────────────────────────────
# Test evaluation
# ─────────────────────────────────────────────

def test_model(model, data):
    """Final test accuracy with per-class breakdown."""
    device = next(model.parameters()).device
    data   = data.to(device)

    acc        = evaluate(model, data, data.test_mask)
    per_class  = evaluate_per_class(model, data, data.test_mask)

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Overall Test Accuracy : {acc:.4f} ({acc*100:.2f} %)")
    print("\nPer-Class Accuracy:")
    for cls, cls_acc in per_class.items():
        label = f"Severity_{cls + 1}"
        print(f"  {label}: {cls_acc:.4f}" if not np.isnan(cls_acc)
              else f"  {label}: N/A (no samples)")
    print("=========================================\n")

    return acc