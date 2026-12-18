#!/usr/bin/env python3
"""
Bootstrap confidence intervals for the held-out R-GCN vs the degree baseline.

Loads a checkpoint written by run_held_out_link_prediction.py, rebuilds the
same split, and scores the test positives and their negatives once with both
the R-GCN and the destination-degree baseline. Both models see the identical
candidate pairs, so the difference between them is paired.

Resampling is within relation, stratified on positives and negatives, and the
same resampled indices are used for both models. The reported interval is on
the macro-average over relations, which is how the headline number is computed.

    /Users/pranavsingh/miniforge3/envs/graph_env/bin/python \\
        scripts/bootstrap_held_out_ci.py --results-dir results/held_out_distmult_emb
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "gnn"))

import torch  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from proper_rgcn_hetero import ProperRGCN, RGCNTrainer  # noqa: E402


def _load_hetero(path: str):
    try:
        return torch.load(path, weights_only=False, map_location="cpu")
    except Exception:
        from torch_geometric.data.storage import BaseStorage

        torch.serialization.add_safe_globals([BaseStorage])
        return torch.load(path, map_location="cpu")


def _train_dst_degrees(trainer):
    deg = {nt: torch.zeros(trainer.train_data[nt].num_nodes) for nt in trainer.train_data.node_types}
    for et in trainer.train_data.edge_types:
        ei = trainer.train_data[et].edge_index
        if ei.numel() == 0:
            continue
        deg[et[-1]].scatter_add_(0, ei[1].cpu(), torch.ones(ei.size(1)))
    return deg


def collect_scores(trainer, split: str):
    """Per-relation (y_true, rgcn_score, degree_score) on identical pairs."""
    eval_data = {"train": trainer.train_data, "val": trainer.val_data, "test": trainer.test_data}[split]
    deg = _train_dst_degrees(trainer)

    gen = torch.Generator()
    split_offset = {"train": 1, "val": 2, "test": 3}.get(split, 0)
    gen.manual_seed(int(trainer.config.get("seed", 42)) + 1000 * split_offset)

    trainer.model.eval()
    out = []
    with torch.no_grad():
        original = trainer.model.hetero_data
        trainer.model.hetero_data = trainer.train_data
        embeddings = trainer.model.forward(return_embeddings=True)
        trainer.model.hetero_data = original

        n_types = int(trainer.config.get("eval_edge_types", 25))
        for edge_type in trainer.selected_edge_types[:n_types]:
            if edge_type not in eval_data.edge_types:
                continue
            info = trainer.relation_eligibility.get(trainer._et_name(edge_type))
            if trainer.config.get("skip_degenerate_relations", False) and info and not info["eligible"]:
                continue
            pos = eval_data[edge_type].edge_index
            if pos.size(1) < 5:
                continue
            neg = trainer.create_negative_samples(edge_type, pos, generator=gen)

            pairs = torch.cat([pos, neg], dim=1)
            rgcn = trainer.model.score_from_embeddings(embeddings, pairs, edge_type).cpu().numpy()
            degree = deg[edge_type[-1]][pairs[1].cpu()].numpy()
            y = np.concatenate([np.ones(pos.size(1)), np.zeros(neg.size(1))])
            out.append({
                "relation": trainer._et_name(edge_type),
                "y_true": y,
                "rgcn": rgcn,
                "degree": degree,
                "n_pos": int(pos.size(1)),
            })
            print(f"  {trainer._et_name(edge_type):38s} n_pos={pos.size(1):6d} "
                  f"rgcn_auc={roc_auc_score(y, rgcn):.4f} degree_auc={roc_auc_score(y, degree):.4f}")
    return out


def _macro(records, idx_per_relation, key, metric):
    vals = []
    for rec, idx in zip(records, idx_per_relation):
        y = rec["y_true"][idx]
        if y.min() == y.max():
            continue
        vals.append(metric(y, rec[key][idx]))
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap(records, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    pos_idx = [np.flatnonzero(r["y_true"] == 1) for r in records]
    neg_idx = [np.flatnonzero(r["y_true"] == 0) for r in records]

    draws = {"rgcn_auc": [], "degree_auc": [], "diff_auc": [],
             "rgcn_ap": [], "degree_ap": [], "diff_ap": []}
    for _ in range(n_boot):
        # Stratified resample within each relation; identical indices for both
        # models, so the difference is paired.
        idx_per_relation = [
            np.concatenate([rng.choice(p, size=p.size, replace=True),
                            rng.choice(n, size=n.size, replace=True)])
            for p, n in zip(pos_idx, neg_idx)
        ]
        r_auc = _macro(records, idx_per_relation, "rgcn", roc_auc_score)
        d_auc = _macro(records, idx_per_relation, "degree", roc_auc_score)
        r_ap = _macro(records, idx_per_relation, "rgcn", average_precision_score)
        d_ap = _macro(records, idx_per_relation, "degree", average_precision_score)
        draws["rgcn_auc"].append(r_auc)
        draws["degree_auc"].append(d_auc)
        draws["diff_auc"].append(r_auc - d_auc)
        draws["rgcn_ap"].append(r_ap)
        draws["degree_ap"].append(d_ap)
        draws["diff_ap"].append(r_ap - d_ap)
    return {k: np.asarray(v) for k, v in draws.items()}


def _ci(a, lo=2.5, hi=97.5):
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results", "held_out_distmult_emb"))
    p.add_argument("--data", default=os.path.join(REPO_ROOT, "improved_hetero_data.pt"))
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--num-threads", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(max(1, args.num_threads))

    metrics_path = os.path.join(args.results_dir, "held_out_metrics.json")
    with open(metrics_path) as f:
        saved = json.load(f)
    config = dict(saved["config"])
    ckpt = saved.get("checkpoint") or os.path.join(args.results_dir, "held_out_rgcn.pt")
    if not os.path.isfile(ckpt):
        ckpt = os.path.join(args.results_dir, "held_out_rgcn.pt")

    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"Config from {metrics_path}")
    print(f"Checkpoint: {ckpt}")

    data = _load_hetero(args.data)
    model = ProperRGCN(
        hetero_data=data,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        node_embedding_mode=config.get("node_embedding_mode", "features"),
        decoder=config.get("decoder", "mlp"),
    )
    config["checkpoint_path"] = ckpt
    trainer = RGCNTrainer(model, data, config)
    trainer.create_splits()
    state = torch.load(ckpt, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(state)

    print(f"\nScoring {args.split} split (train-only message passing)...")
    records = collect_scores(trainer, args.split)
    if not records:
        print("No eligible relations; nothing to bootstrap.")
        return

    point = {
        "rgcn_auc": _macro(records, [np.arange(r["y_true"].size) for r in records], "rgcn", roc_auc_score),
        "degree_auc": _macro(records, [np.arange(r["y_true"].size) for r in records], "degree", roc_auc_score),
        "rgcn_ap": _macro(records, [np.arange(r["y_true"].size) for r in records], "rgcn", average_precision_score),
        "degree_ap": _macro(records, [np.arange(r["y_true"].size) for r in records], "degree", average_precision_score),
    }
    point["diff_auc"] = point["rgcn_auc"] - point["degree_auc"]
    point["diff_ap"] = point["rgcn_ap"] - point["degree_ap"]

    print(f"\nBootstrapping {args.n_boot} resamples over {len(records)} relations...")
    draws = bootstrap(records, args.n_boot, seed)

    payload = {
        "split": args.split,
        "n_relations": len(records),
        "n_boot": args.n_boot,
        "method": (
            "Stratified bootstrap within each relation (positives and negatives "
            "resampled separately), macro-averaged over relations. The same "
            "resampled indices score both models, so the difference is paired. "
            "Percentile 95% intervals."
        ),
        "point_estimates": point,
        "ci_95": {k: {"lo": _ci(v)[0], "hi": _ci(v)[1]} for k, v in draws.items()},
        "p_rgcn_not_better_auc": float((draws["diff_auc"] <= 0).mean()),
        "p_rgcn_not_better_ap": float((draws["diff_ap"] <= 0).mean()),
        "per_relation": [
            {
                "relation": r["relation"],
                "n_pos": r["n_pos"],
                "rgcn_auc": float(roc_auc_score(r["y_true"], r["rgcn"])),
                "degree_auc": float(roc_auc_score(r["y_true"], r["degree"])),
            }
            for r in records
        ],
    }

    out_json = os.path.join(args.results_dir, f"bootstrap_ci_{args.split}.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    def fmt(name):
        lo, hi = _ci(draws[name])
        return f"{point[name]:.3f} [{lo:.3f}, {hi:.3f}]"

    lines = [
        f"# Bootstrap 95% CIs ({args.split} split, {len(records)} relations, {args.n_boot} resamples)",
        "",
        payload["method"],
        "",
        "| Quantity | Estimate [95% CI] |",
        "| --- | --- |",
        f"| R-GCN ROC-AUC | {fmt('rgcn_auc')} |",
        f"| Degree baseline ROC-AUC | {fmt('degree_auc')} |",
        f"| **Difference (R-GCN − degree), ROC-AUC** | **{fmt('diff_auc')}** |",
        f"| R-GCN AP | {fmt('rgcn_ap')} |",
        f"| Degree baseline AP | {fmt('degree_ap')} |",
        f"| **Difference, AP** | **{fmt('diff_ap')}** |",
        "",
        f"Bootstrap resamples in which the degree baseline matched or beat the "
        f"R-GCN: {payload['p_rgcn_not_better_auc']:.4f} (ROC-AUC), "
        f"{payload['p_rgcn_not_better_ap']:.4f} (AP).",
    ]
    out_md = os.path.join(args.results_dir, f"bootstrap_ci_{args.split}.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines[4:]))
    print(f"\nWrote {out_json}")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
