#!/usr/bin/env python3
"""
Which relations can a held-out link-prediction test actually measure?

Reproduces the split used by run_held_out_link_prediction.py (seed 42, same
relation order) without building the R-GCN, and reports per relation:

  reuse        edges per distinct destination. ~1.0 means each destination is
               private to one source (an RDF blank-node bag), so removing the
               edge removes the destination from the graph entirely.
  iso_dst      share of held-out test positives whose destination is isolated
               in the train message-passing graph. Those are unpredictable by
               construction: no message can reach that node.
  iso_src      same for the source endpoint.

A relation with reuse ~1.0 and iso_dst ~1.0 is not a link-prediction task; it
is asking the model to recover a node it was never shown.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_hetero(path: str):
    try:
        return torch.load(path, weights_only=False, map_location="cpu")
    except Exception:
        from torch_geometric.data.storage import BaseStorage

        torch.serialization.add_safe_globals([BaseStorage])
        return torch.load(path, map_location="cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(REPO_ROOT, "improved_hetero_data.pt"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-edge-types", type=int, default=25)
    p.add_argument("--min-edges-per-type", type=int, default=100)
    p.add_argument("--train-split", type=float, default=0.7)
    p.add_argument("--val-split", type=float, default=0.2)
    args = p.parse_args()

    data = _load_hetero(args.data)

    counts = [(et, data[et].edge_index.size(1)) for et in data.edge_types]
    counts.sort(key=lambda x: x[1], reverse=True)
    selected = [et for et, c in counts[: args.num_edge_types] if c >= args.min_edges_per_type]

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_edges, test_edges = {}, {}
    for edge_type in selected:
        edge_index = data[edge_type].edge_index
        n = edge_index.size(1)
        train_size = int(n * args.train_split)
        val_size = int(n * args.val_split)
        perm = torch.randperm(n, generator=g)
        train_edges[edge_type] = edge_index[:, perm[:train_size]]
        test_edges[edge_type] = edge_index[:, perm[train_size + val_size:]]

    # Train message-passing graph: split relations contribute train edges only,
    # every other relation contributes all of its edges as context.
    deg = {nt: torch.zeros(data[nt].num_nodes) for nt in data.node_types}
    for edge_type in data.edge_types:
        src_type, _, dst_type = edge_type
        edge_index = train_edges.get(edge_type, data[edge_type].edge_index)
        if edge_index.numel() == 0:
            continue
        deg[src_type].scatter_add_(0, edge_index[0], torch.ones(edge_index.size(1)))
        deg[dst_type].scatter_add_(0, edge_index[1], torch.ones(edge_index.size(1)))

    print(f"{'relation':<52} {'edges':>8} {'reuse':>7} {'iso_dst':>8} {'iso_src':>8}")
    print("-" * 88)
    usable = []
    for edge_type in selected:
        src_type, rel, dst_type = edge_type
        full = data[edge_type].edge_index
        reuse = full.size(1) / max(int(torch.unique(full[1]).numel()), 1)
        test = test_edges[edge_type]
        iso_dst = float((deg[dst_type][test[1]] == 0).float().mean()) if test.numel() else float("nan")
        iso_src = float((deg[src_type][test[0]] == 0).float().mean()) if test.numel() else float("nan")
        name = f"{src_type}/{rel}/{dst_type}"
        print(f"{name:<52} {full.size(1):>8,} {reuse:>7.2f} {iso_dst:>8.2f} {iso_src:>8.2f}")
        if iso_dst < 0.05 and iso_src < 0.05 and reuse > 1.5:
            usable.append(name)

    print()
    print("Relations where both endpoints stay in the train graph and destinations")
    print("are shared (a real held-out link-prediction task):")
    for name in usable:
        print(f"  - {name}")
    if not usable:
        print("  (none)")


if __name__ == "__main__":
    main()
