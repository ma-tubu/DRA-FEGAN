"""DRA-FEGAT model definition."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

from .gnn_layers import ResidualGuidedRelationGATLayer
from .graph_builder import GraphData


class DRAFegatModel(nn.Module):
    """Denoising-residual augmented feature-entity GAT."""

    def __init__(
        self,
        input_dim: int,
        residual_dim: int,
        entity_counts: Dict[str, int],
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.15,
        use_residual_guidance: bool = True,
        use_relation_attention: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.residual_dim = residual_dim
        self.entity_counts = dict(entity_counts)
        self.hidden_dim = hidden_dim

        self.flow_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [
                ResidualGuidedRelationGATLayer(
                    hidden_dim=hidden_dim,
                    residual_dim=residual_dim,
                    entity_counts=entity_counts,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_residual_guidance=use_residual_guidance,
                    use_relation_attention=use_relation_attention,
                )
                for _ in range(num_layers)
            ]
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        graph: GraphData,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, object]]:
        h = self.flow_encoder(graph.flow_features)
        attentions = []
        for layer in self.layers:
            if return_attention:
                h, attn = layer(h, graph, return_attention=True)
                attentions.append(attn)
            else:
                h = layer(h, graph)
        logits = self.classifier(h).squeeze(-1)
        if return_attention:
            return logits, {"layers": attentions}
        return logits
