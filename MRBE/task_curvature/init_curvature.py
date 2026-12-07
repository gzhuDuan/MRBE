from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LocalBEGraph:
    center: int
    first_edges: torch.Tensor
    inner_edges: torch.Tensor
    inner_rows: torch.Tensor
    inner_cols: torch.Tensor
    outer_edges: torch.Tensor
    outer_rows: torch.Tensor
    outer_cols: torch.Tensor
    num_second: int


def build_local_graphs(edge_index: torch.Tensor, num_nodes: int) -> list[LocalBEGraph]:
    neighbors = [dict() for _ in range(num_nodes)]
    for edge_id, (source, target) in enumerate(edge_index.detach().cpu().t().tolist()):
        neighbors[source][target] = edge_id

    def indices(values):
        return torch.tensor(values, dtype=torch.long, device=edge_index.device)

    local_graphs = []
    for center in range(num_nodes):
        first = sorted(neighbors[center])
        first_positions = {node: position for position, node in enumerate(first)}
        second = set()
        for node in first:
            second.update(neighbors[node])
        second.difference_update(first)
        second.discard(center)
        second_positions = {node: position for position, node in enumerate(sorted(second))}
        inner_edges, inner_rows, inner_cols = [], [], []
        outer_edges, outer_rows, outer_cols = [], [], []
        for row, node in enumerate(first):
            for target, edge_id in neighbors[node].items():
                if target in first_positions:
                    inner_edges.append(edge_id)
                    inner_rows.append(row)
                    inner_cols.append(first_positions[target])
                elif target in second_positions:
                    outer_edges.append(edge_id)
                    outer_rows.append(row)
                    outer_cols.append(second_positions[target])
        local_graphs.append(LocalBEGraph(
            center=center,
            first_edges=indices([neighbors[center][node] for node in first]),
            inner_edges=indices(inner_edges),
            inner_rows=indices(inner_rows),
            inner_cols=indices(inner_cols),
            outer_edges=indices(outer_edges),
            outer_rows=indices(outer_rows),
            outer_cols=indices(outer_cols),
            num_second=len(second),
        ))
    return local_graphs


def transition_weights(
    edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int,
) -> torch.Tensor:
    weights = edge_weight.to(dtype=torch.float64)
    degrees = weights.new_zeros(num_nodes).index_add(0, edge_index[0], weights)
    return weights / degrees[edge_index[0]]


def _local_transition_blocks(local: LocalBEGraph, transition: torch.Tensor):
    probability = transition[local.first_edges]
    size = probability.numel()
    inner = transition.new_zeros((size, size))
    inner = inner.index_put((local.inner_rows, local.inner_cols), transition[local.inner_edges])
    outer = transition.new_zeros((size, local.num_second))
    outer = outer.index_put((local.outer_rows, local.outer_cols), transition[local.outer_edges])
    return probability, inner, outer


def local_be_matrix(local: LocalBEGraph, transition: torch.Tensor) -> torch.Tensor:
    probability, inner, outer = _local_transition_blocks(local, transition)
    if probability.numel() == 0:
        return transition.new_empty((0, 0))
    weighted_inner = probability[:, None] * inner
    reduced = (
        0.25 * torch.diag(inner.t() @ probability + 2.0 * probability)
        - 0.5 * (weighted_inner + weighted_inner.t())
        + 0.5 * torch.outer(probability, probability)
    )
    if local.num_second:
        coupling = probability[:, None] * outer
        # M22 is diagonal; eliminate second-hop variables by its Schur complement.
        reduced = reduced - (coupling / coupling.sum(dim=0)) @ coupling.t()

    inverse_root = probability.rsqrt()
    matrix = 2.0 * inverse_root[:, None] * reduced * inverse_root[None, :]
    return 0.5 * (matrix + matrix.t())


def local_be_rayleigh(
    local: LocalBEGraph, transition: torch.Tensor, direction: torch.Tensor,
) -> torch.Tensor:
    probability, inner, outer = _local_transition_blocks(local, transition)
    if probability.numel() == 0:
        return probability.sum()
    scaled = direction * probability.rsqrt()
    value = (
        0.25 * ((inner.t() @ probability + 2.0 * probability) * scaled.square()).sum()
        - scaled @ (probability[:, None] * inner) @ scaled
        + 0.5 * (probability @ scaled).square()
    )
    if local.num_second:
        coupling = probability[:, None] * outer
        # Contract the Schur term directly, without forming a dense reduced matrix.
        value = value - ((coupling.t() @ scaled).square() / coupling.sum(dim=0)).sum()
    return 2.0 * value


def initialize_edge_curvature(
    edge_index: torch.Tensor,
    num_nodes: int,
    target_edge_index: torch.Tensor | None = None,
    edge_weight: torch.Tensor | None = None,
    mode: str = "exact",
) -> torch.Tensor:
    if mode != "exact":
        raise ValueError("Only exact normalized Bakry–Émery initialization is supported")
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
    if torch.any(edge_weight <= 0):
        raise ValueError("Curvature requires positive weights on the fixed edge support")
    target_edge_index = edge_index if target_edge_index is None else target_edge_index
    transition = transition_weights(edge_index, edge_weight, num_nodes)
    nodes = transition.new_zeros(num_nodes)
    for local in build_local_graphs(edge_index, num_nodes):
        matrix = local_be_matrix(local, transition)
        if matrix.numel():
            nodes[local.center] = torch.linalg.eigvalsh(matrix)[0]
    return 0.5 * (nodes[target_edge_index[0]] + nodes[target_edge_index[1]])
