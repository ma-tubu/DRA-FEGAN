"""Residual-guided relation-aware graph attention layers."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .graph_builder import GraphData


class ResidualGuidedRelationGATLayer(nn.Module):
    """Relation-aware GAT layer for flow-entity graphs.

    The layer has two attention stages:
    1. Node-level attention within each relation type.
    2. Relation-level attention across relation-specific aggregated messages.

    DAE residual/prototype context is injected into both stages.
    """

    def __init__(
        self,
        hidden_dim: int,
        residual_dim: int,
        entity_counts: Dict[str, int],
        num_heads: int = 2,
        dropout: float = 0.15,
        negative_slope: float = 0.2,
        use_residual_guidance: bool = True,
        use_relation_attention: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.hidden_dim = hidden_dim
        self.residual_dim = residual_dim
        self.entity_counts = dict(entity_counts)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.relations = sorted(entity_counts)
        self.use_residual_guidance = use_residual_guidance
        self.use_relation_attention = use_relation_attention
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        self.entity_embeddings = nn.ModuleDict()
        self.flow_proj = nn.ModuleDict()
        self.entity_proj = nn.ModuleDict()
        self.residual_proj = nn.ModuleDict()
        self.attn = nn.ParameterDict()
        for relation in self.relations:
            self.entity_embeddings[relation] = nn.Embedding(entity_counts[relation], hidden_dim)
            self.flow_proj[relation] = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.entity_proj[relation] = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.residual_proj[relation] = nn.Linear(residual_dim, hidden_dim, bias=False)
            param = nn.Parameter(torch.empty(num_heads, 3 * self.head_dim))
            nn.init.xavier_uniform_(param)
            self.attn[relation] = param

        self.rel_residual_proj = nn.Linear(residual_dim, hidden_dim, bias=False)
        self.rel_score = nn.Linear(hidden_dim, 1, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_flow: torch.Tensor,
        graph: GraphData,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        relation_outputs = []
        relation_presence = []
        node_attention: Dict[str, torch.Tensor] = {}

        for relation in self.relations:
            edges = graph.relation_edges[relation]
            flow_idx = edges[0]
            entity_idx = edges[1]
            rel_out = h_flow.new_zeros((graph.num_flows, self.hidden_dim))
            presence = h_flow.new_zeros((graph.num_flows,), dtype=torch.bool)

            if flow_idx.numel() > 0:
                flow_part = self.flow_proj[relation](h_flow[flow_idx]).view(
                    -1, self.num_heads, self.head_dim
                )
                entity_emb = self.entity_embeddings[relation](entity_idx)
                entity_part = self.entity_proj[relation](entity_emb).view(
                    -1, self.num_heads, self.head_dim
                )
                residual_part = self.residual_proj[relation](
                    graph.residual_context[flow_idx]
                ).view(-1, self.num_heads, self.head_dim)
                if not self.use_residual_guidance:
                    residual_part = torch.zeros_like(residual_part)
                attn_input = torch.cat([flow_part, entity_part, residual_part], dim=-1)
                scores = self.leaky_relu(
                    (attn_input * self.attn[relation].unsqueeze(0)).sum(dim=-1)
                )
                alpha = segment_softmax(scores, flow_idx, graph.num_flows)
                messages = alpha.unsqueeze(-1) * entity_part
                rel_out_heads = h_flow.new_zeros(
                    (graph.num_flows, self.num_heads, self.head_dim)
                )
                rel_out_heads.index_add_(0, flow_idx, messages)
                rel_out = rel_out_heads.reshape(graph.num_flows, self.hidden_dim)
                presence[flow_idx] = True
                if return_attention:
                    node_attention[relation] = alpha.detach().cpu()

            relation_outputs.append(rel_out)
            relation_presence.append(presence)

        stacked = torch.stack(relation_outputs, dim=1)
        presence_mask = torch.stack(relation_presence, dim=1)
        residual_bias = self.rel_residual_proj(graph.residual_context).unsqueeze(1)
        if not self.use_residual_guidance:
            residual_bias = torch.zeros_like(residual_bias)
        relation_scores = self.rel_score(torch.tanh(stacked + residual_bias)).squeeze(-1)
        relation_scores = relation_scores.masked_fill(~presence_mask, -1e9)
        if self.use_relation_attention:
            beta = torch.softmax(relation_scores, dim=1)
        else:
            beta = uniform_relation_weights(presence_mask)
        out = torch.sum(beta.unsqueeze(-1) * stacked, dim=1)
        out = self.out_proj(self.dropout(out))
        out = self.norm(h_flow + out)

        if return_attention:
            return out, {
                "node_attention": node_attention,
                "relation_attention": beta.detach().cpu(),
            }
        return out


def segment_softmax(
    scores: torch.Tensor,
    segment_index: torch.Tensor,
    num_segments: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Softmax over edges grouped by destination flow index."""

    if scores.numel() == 0:
        return scores
    heads = scores.shape[1]
    index = segment_index.view(-1, 1).expand(-1, heads)

    max_values = scores.new_full((num_segments, heads), -1e9)
    if hasattr(max_values, "scatter_reduce_"):
        max_values.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    else:
        for seg in torch.unique(segment_index):
            mask = segment_index == seg
            max_values[seg] = torch.max(scores[mask], dim=0).values

    exp_scores = torch.exp(scores - max_values[segment_index])
    denom = scores.new_zeros((num_segments, heads))
    denom.scatter_add_(0, index, exp_scores)
    return exp_scores / (denom[segment_index] + eps)


def uniform_relation_weights(presence_mask: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Uniformly weight available relation outputs for each flow."""

    weights = presence_mask.float()
    denom = weights.sum(dim=1, keepdim=True).clamp_min(eps)
    return weights / denom
