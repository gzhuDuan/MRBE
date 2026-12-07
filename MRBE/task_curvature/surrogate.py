from __future__ import annotations

from dataclasses import dataclass

import torch

from .init_curvature import (
    LocalBEGraph, build_local_graphs, local_be_matrix, local_be_rayleigh, transition_weights,
)


@dataclass
class CurvatureState:
    current_kappa_edge: torch.Tensor
    current_kappa_node: torch.Tensor
    last_active_weight: torch.Tensor
    local_graphs: list[LocalBEGraph]
    initial_eigenvectors: list[torch.Tensor]
    updates: int = 0


def initialize_curvature_state(
    edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int,
) -> CurvatureState:
    local_graphs = build_local_graphs(edge_index, num_nodes)
    transition = transition_weights(edge_index, edge_weight, num_nodes)
    nodes = transition.new_zeros(num_nodes)
    eigenvectors = []
    for local in local_graphs:
        matrix = local_be_matrix(local, transition)
        if matrix.numel():
            _, vectors = torch.linalg.eigh(matrix.detach())
            direction = vectors[:, 0]
            nodes[local.center] = direction @ matrix @ direction
            eigenvectors.append(direction)
        else:
            eigenvectors.append(transition.new_empty(0))
    edges = 0.5 * (nodes[edge_index[0]] + nodes[edge_index[1]])
    return CurvatureState(edges, nodes, edge_weight.detach().clone(), local_graphs, eigenvectors)


def affected_node_mask(
    edge_index: torch.Tensor, changed_edges: torch.Tensor, num_nodes: int,
) -> torch.Tensor:
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    mask[edge_index[:, changed_edges].reshape(-1)] = True
    for _ in range(2):
        targets = edge_index[1, mask[edge_index[0]]]
        mask = mask.clone()
        mask[targets] = True
    return mask


def surrogate_update(
    state: CurvatureState,
    edge_weight: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    threshold: float = 1e-3,
) -> torch.Tensor:
    if threshold <= 0:
        raise ValueError("The edge-change threshold must be positive")
    changed = (edge_weight.detach() - state.last_active_weight).abs() > threshold
    affected = affected_node_mask(edge_index, changed, num_nodes)
    node_ids = affected.nonzero(as_tuple=False).flatten()
    nodes = state.current_kappa_node
    if node_ids.numel():
        transition = transition_weights(edge_index, edge_weight, num_nodes)
        previous = transition_weights(edge_index, state.last_active_weight, num_nodes)
        updated = []
        for node in node_ids.tolist():
            local = state.local_graphs[node]
            direction = state.initial_eigenvectors[node]
            if direction.numel():
                shift = local_be_rayleigh(local, transition, direction) - local_be_rayleigh(local, previous, direction)
                updated.append(nodes[node] + shift)
            else:
                updated.append(nodes[node])
        nodes = nodes.index_copy(0, node_ids, torch.stack(updated))
    edges = 0.5 * (nodes[edge_index[0]] + nodes[edge_index[1]])
    state.current_kappa_node = nodes.detach()
    state.current_kappa_edge = edges.detach()
    state.last_active_weight = edge_weight.detach().clone()
    state.updates += 1
    return edges
