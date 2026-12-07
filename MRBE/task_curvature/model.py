from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.typing import OptTensor
from torch_geometric.utils import softmax

from .rewiring import LearnableEdgeWeights, RewiringState
from .surrogate import CurvatureState, initialize_curvature_state


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    embeddings: torch.Tensor
    active_edge_weight: torch.Tensor
    edge_index: torch.Tensor


class WeightedGATConv(GATConv):
    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        nodes = torch.arange(x.size(0), device=edge_index.device)
        edges = torch.cat([edge_index, torch.stack([nodes, nodes])], dim=1)
        weights = torch.cat([edge_weight, edge_weight.new_ones(x.size(0))])
        return super().forward(x, edges, edge_attr=weights)

    def edge_update(
        self, alpha_j: Tensor, alpha_i: OptTensor, edge_attr: OptTensor,
        index: Tensor, ptr: OptTensor, dim_size: Optional[int],
    ) -> Tensor:
        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i
        alpha = F.leaky_relu(alpha, self.negative_slope)
        # Multiplying and renormalizing attention is equivalent to adding log weights.
        if edge_attr is not None:
            alpha = alpha + edge_attr.log().view(-1, 1)
        alpha = softmax(alpha, index, ptr, dim_size)
        return F.dropout(alpha, p=self.dropout, training=self.training)


class WeightedSAGEConv(SAGEConv):
    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor) -> Tensor:
        source, target = edge_index
        neighbors = x.new_zeros(x.shape).index_add(0, target, x[source] * edge_weight[:, None])
        degrees = edge_weight.new_zeros(x.size(0)).index_add(0, target, edge_weight)
        neighbors = neighbors / degrees.clamp_min(torch.finfo(degrees.dtype).tiny)[:, None]
        out = self.lin_l(neighbors)
        if self.root_weight:
            out = out + self.lin_r(x)
        return F.normalize(out, p=2, dim=-1) if self.normalize else out


class _TaskCurvatureModel(nn.Module):
    def __init__(self, rewiring_state: RewiringState, dropout: float, epsilon: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.rewiring_state = rewiring_state
        self.register_buffer("edge_index", rewiring_state.edge_index_candidate)
        self.register_buffer("kappa0_edge", torch.empty(0, device=self.edge_index.device))
        self.edge_weights = LearnableEdgeWeights(
            rewiring_state.edge_weight_init, self.edge_index, rewiring_state.num_nodes, epsilon,
        )

    def init_curvature_state(self) -> CurvatureState:
        state = initialize_curvature_state(
            self.edge_index, self.edge_weights.active_weights(), self.rewiring_state.num_nodes,
        )
        self.kappa0_edge = state.current_kappa_edge.detach().clone()
        return state

    def gnn_parameters(self):
        return list(self.conv1.parameters()) + list(self.conv2.parameters())

    def forward(self, x: Tensor) -> ForwardOutput:
        weights = self.edge_weights.active_weights()
        hidden = self.conv1(x, self.edge_index, weights)
        hidden = F.elu(hidden) if isinstance(self.conv1, GATConv) else F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        logits = self.conv2(hidden, self.edge_index, weights)
        return ForwardOutput(logits, hidden, weights, self.edge_index)


class TaskCurvatureGCN(_TaskCurvatureModel):
    def __init__(
        self, num_features: int, hidden_dim: int, num_classes: int,
        rewiring_state: RewiringState, dropout: float = 0.5, epsilon: float = 1e-6,
    ) -> None:
        super().__init__(rewiring_state, dropout, epsilon)
        self.conv1 = GCNConv(num_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)


class TaskCurvatureGAT(_TaskCurvatureModel):
    def __init__(
        self, num_features: int, hidden_dim: int, num_classes: int,
        rewiring_state: RewiringState, dropout: float = 0.5, epsilon: float = 1e-6,
        heads: int = 4,
    ) -> None:
        if heads <= 0 or hidden_dim % heads:
            raise ValueError("GAT hidden_dim must be divisible by a positive number of heads")
        super().__init__(rewiring_state, dropout, epsilon)
        self.conv1 = WeightedGATConv(
            num_features, hidden_dim // heads, heads=heads, dropout=dropout, add_self_loops=False,
        )
        self.conv2 = WeightedGATConv(
            hidden_dim, num_classes, heads=1, concat=False, dropout=dropout, add_self_loops=False,
        )


class TaskCurvatureGraphSAGE(_TaskCurvatureModel):
    def __init__(
        self, num_features: int, hidden_dim: int, num_classes: int,
        rewiring_state: RewiringState, dropout: float = 0.5, epsilon: float = 1e-6,
    ) -> None:
        super().__init__(rewiring_state, dropout, epsilon)
        self.conv1 = WeightedSAGEConv(num_features, hidden_dim)
        self.conv2 = WeightedSAGEConv(hidden_dim, num_classes)
