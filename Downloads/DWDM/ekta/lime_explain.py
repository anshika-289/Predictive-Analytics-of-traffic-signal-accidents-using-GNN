import numpy as np
import torch
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer


def explain_with_lime(model, data, feature_names, class_names=None, node_idx=None, num_features=10):
    """
    Runs LIME on one test node of the graph.

    Idea:
    - Keep graph structure (edge_index) fixed
    - Perturb only the selected node's feature vector
    - Observe how model prediction changes
    """

    print("\n--- Running LIME Explanation ---")

    device = next(model.parameters()).device
    model.eval()

    # Move tensors safely
    x_cpu = data.x.detach().cpu().numpy()
    edge_index = data.edge_index.to(device)

    # Pick one test node if not provided
    test_indices = torch.where(data.test_mask)[0].cpu().numpy()
    if len(test_indices) == 0:
        raise ValueError("No test nodes found in data.test_mask")

    if node_idx is None:
        node_idx = int(test_indices[0])

    print(f"Explaining test node: {node_idx}")

    # Default class names
    if class_names is None:
        num_classes = int(data.y.max().item()) + 1
        class_names = [f"Severity_{i}" for i in range(num_classes)]

    # Build LIME explainer using all node features as background data
    explainer = LimeTabularExplainer(
        training_data=x_cpu,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True
    )

    def predict_fn(samples_np):
        """
        samples_np shape: [n_samples, num_features]
        For each perturbed sample:
        - clone original graph features
        - replace only target node features
        - run model
        - return probability for that node
        """
        probs_all = []

        for row in samples_np:
            x_modified = data.x.clone().detach().to(device)
            x_modified[node_idx] = torch.tensor(row, dtype=torch.float32, device=device)

            with torch.no_grad():
                out = model(x_modified, edge_index)   # log_softmax output
                prob = torch.exp(out[node_idx]).cpu().numpy()  # convert log probs -> probs

            probs_all.append(prob)

        return np.array(probs_all)

    # Original node feature vector
    instance = x_cpu[node_idx]

    # Explain prediction
    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_fn,
        num_features=num_features,
        top_labels=1
    )

    # Predicted class on original sample
    with torch.no_grad():
        out = model(data.x.to(device), edge_index)
        pred_class = int(out[node_idx].argmax().item())

    print(f"Predicted class for node {node_idx}: {class_names[pred_class]}")

    # Print explanation
    lime_list = explanation.as_list(label=pred_class)

    print("\n--- LIME Feature Contributions ---")
    for feat, weight in lime_list:
        print(f"{feat:40s} : {weight:.4f}")

    # Plot
    plot_lime_explanation(lime_list, node_idx, class_names[pred_class])

    return explanation


def plot_lime_explanation(lime_list, node_idx, pred_class_name):
    """
    Plots LIME weights for one node.
    """
    labels = [x[0] for x in lime_list]
    weights = [x[1] for x in lime_list]

    # reverse for barh
    labels = labels[::-1]
    weights = weights[::-1]

    plt.figure(figsize=(10, max(6, len(labels) * 0.5)))
    bars = plt.barh(labels, weights, edgecolor="black")

    plt.xlabel("LIME Weight")
    plt.ylabel("Feature Conditions")
    plt.title(f"LIME Explanation for Node {node_idx} ({pred_class_name})")

    for bar in bars:
        w = bar.get_width()
        x = w + 0.01 if w >= 0 else w - 0.01
        ha = "left" if w >= 0 else "right"
        plt.text(x, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va="center", ha=ha)

    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("lime_explanation.png", dpi=300, bbox_inches="tight")
    print("Saved LIME plot to 'lime_explanation.png'.")
    plt.show()