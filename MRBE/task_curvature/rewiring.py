from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import ensure_undirected_edge_index


@dataclass
class RewiringState:
    num_nodes: int
    edge_index_base: torch.Tensor
    edge_index_candidate: torch.Tensor
    edge_weight_init: torch.Tensor


def _candidate_two_hop_edges(
    edge_index: torch.Tensor, x: torch.Tensor, num_nodes: int, k: int,
) -> torch.Tensor:
    if num_nodes == 0 or k <= 0:
        return edge_index.new_empty((2, 0))
    neighbors = [set() for _ in range(num_nodes)]
    for source, target in edge_index.detach().cpu().t().tolist():
        neighbors[source].add(target)
    normalized = F.normalize(x.detach().float(), p=2, dim=-1)
    sources, targets = [], []
    for node, first in enumerate(neighbors):
        second = set()
        for neighbor in first:
            second.update(neighbors[neighbor])
        second.difference_update(first)
        second.discard(node)
        if not second:
            continue
        candidates = torch.tensor(sorted(second), dtype=torch.long, device=x.device)
        scores = normalized[candidates] @ normalized[node]
        selected = candidates[scores.topk(min(k, candidates.numel())).indices]
        sources.append(torch.full_like(selected, node))
        targets.append(selected)
    if not sources:
        return edge_index.new_empty((2, 0))
    return ensure_undirected_edge_index(torch.stack([torch.cat(sources), torch.cat(targets)]))


def build_candidate_graph(
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_nodes: int,
    k: int = 5,
    candidate_init: float = 0.10,
) -> RewiringState:
    if k < 0 or candidate_init <= 0:
        raise ValueError("candidate k must be nonnegative and initial weights must be positive")
    edge_index = edge_index.to(x.device)
    edge_index_base = ensure_undirected_edge_index(edge_index[:, edge_index[0] != edge_index[1]])
    edge_index_knn = _candidate_two_hop_edges(edge_index_base, x, num_nodes, k)
    edge_index_candidate = ensure_undirected_edge_index(torch.cat([edge_index_base, edge_index_knn], dim=1))
    initial = torch.full((edge_index_candidate.size(1),), candidate_init, device=x.device)
    base_keys = edge_index_base[0] * num_nodes + edge_index_base[1]
    keys = edge_index_candidate[0] * num_nodes + edge_index_candidate[1]
    initial[torch.isin(keys, base_keys)] = 1.0
    return RewiringState(num_nodes, edge_index_base, edge_index_candidate, initial)


class LearnableEdgeWeights(nn.Module):
    def __init__(
        self, init_weight: torch.Tensor, edge_index: torch.Tensor,
        num_nodes: int, epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon
        source, target = edge_index
        keys = torch.minimum(source, target) * num_nodes + torch.maximum(source, target)
        pairs, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        initial = init_weight.new_zeros(pairs.numel()).index_add(0, inverse, init_weight) / counts
        self.register_buffer("pair_index", inverse)
        self.edge_weight_param = nn.Parameter(initial.clamp_min(epsilon))

    def raw_weights(self) -> torch.Tensor:
        return self.edge_weight_param[self.pair_index]

    def active_weights(self) -> torch.Tensor:
        return self.raw_weights().clamp_min(self.epsilon)

    @torch.no_grad()
    def project(self) -> None:
        self.edge_weight_param.clamp_(min=self.epsilon)
