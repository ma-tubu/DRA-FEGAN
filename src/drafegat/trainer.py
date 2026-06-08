"""Training and prediction loops for DRA-FEGAT."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from .evaluation import classification_metrics, select_threshold_by_f1
from .graph_builder import GraphData
from .losses import ClassBalancedFocalLoss
from .model import DRAFegatModel
from .utils import get_device


def train_drafegat(
    model: DRAFegatModel,
    train_graph: GraphData,
    val_graph: GraphData,
    *,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 25,
    alpha_pos: float = 0.9,
    gamma: float = 2.0,
    loss_type: str = "focal",
    device: Optional[str] = None,
) -> Dict[str, List[float]]:
    """Full-graph training for the small DRA-FEGAT dataset."""

    dev = get_device(device)
    model.to(dev)
    train_graph = train_graph.to(dev)
    val_graph = val_graph.to(dev)
    if train_graph.labels is None or val_graph.labels is None:
        raise ValueError("train_graph and val_graph must contain labels.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if loss_type == "focal":
        loss_fn = ClassBalancedFocalLoss(alpha_pos=alpha_pos, gamma=gamma)
    elif loss_type == "bce":
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
    history: Dict[str, List[float]] = {"train_loss": [], "val_pr_auc": [], "val_f1": []}
    best_state = None
    best_score = -float("inf")
    bad_epochs = 0

    for _epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(train_graph)
        loss = loss_fn(logits, train_graph.labels)
        loss.backward()
        optimizer.step()

        val_scores = predict_scores(model, val_graph, device=dev)
        y_val = val_graph.labels.detach().cpu().numpy()
        threshold = select_threshold_by_f1(y_val, val_scores)
        val_metrics = classification_metrics(y_val, val_scores, threshold)
        score = val_metrics["pr_auc"] + val_metrics["f1"]

        history["train_loss"].append(float(loss.item()))
        history["val_pr_auc"].append(float(val_metrics["pr_auc"]))
        history["val_f1"].append(float(val_metrics["f1"]))

        if score > best_score + 1e-6:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def predict_scores(
    model: DRAFegatModel,
    graph: GraphData,
    *,
    device: Optional[str | torch.device] = None,
) -> np.ndarray:
    """Return anomaly probabilities for flow nodes."""

    dev = get_device(str(device)) if device is not None and not isinstance(device, torch.device) else (
        device if isinstance(device, torch.device) else get_device(None)
    )
    model.to(dev)
    graph = graph.to(dev)
    model.eval()
    with torch.no_grad():
        logits = model(graph)
        scores = torch.sigmoid(logits).detach().cpu().numpy()
    return scores
