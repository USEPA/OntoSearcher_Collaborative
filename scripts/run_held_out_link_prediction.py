#!/usr/bin/env python3
"""
Held-out R-GCN link prediction (editor comment 1a).

Message passing and representation learning use TRAIN edges only.
Val/test positives are scored without being in that graph.

Does NOT overwrite the paper reconstruction artifacts
(nkb_rgcn_embeddings.pt, best_rgcn_model.pt). Writes to results/held_out/.

Protocol, beyond train-only message passing:
  - node features are recomputed from the train graph only (the converter's
    degree features were measured on the full graph, so they leaked held-out
    edges into the endpoints of those edges);
  - all 89 relations are in the message-passing graph, with the 64 never-scored
    ones added in full as context;
  - negatives are filtered against known true edges;
  - all 25 split relations are scored, not just the 5 densest, so the material
    relations appear in the metrics.

Runs on CPU: a full-graph RGCNConv forward OOMs the ~18 GiB MPS pool.

Smoke test (protocol check, not paper numbers):

    /Users/pranavsingh/miniforge3/envs/graph_env/bin/python \\
        scripts/run_held_out_link_prediction.py --epochs 2 --eval-every 1

Reportable run (one optimizer step per epoch, so tens of epochs; ~2 h on CPU):

    /Users/pranavsingh/miniforge3/envs/graph_env/bin/python \\
        scripts/run_held_out_link_prediction.py --epochs 50 --eval-every 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src", "gnn"))

import torch  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from proper_rgcn_hetero import ProperRGCN, RGCNTrainer  # noqa: E402

# 8 performance cores on this Mac; leave the 2 efficiency cores out of the
# OpenMP pool (mixed P/E barriers are often slower than 8 P-cores).
_DEFAULT_CPU_THREADS = 8


def _configure_cpu_threads(n: int) -> None:
    n = max(1, int(n))
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)
    print(f"CPU threads: {n} intra-op (interop=1)")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_hetero(path: str):
    try:
        return torch.load(path, weights_only=False, map_location="cpu")
    except Exception:
        from torch_geometric.data.storage import BaseStorage

        torch.serialization.add_safe_globals([BaseStorage])
        return torch.load(path, map_location="cpu")


def _degree_baseline(trainer, split: str):
    """Destination-degree scores on the train graph vs held-out positives."""
    eval_data = {"train": trainer.train_data, "val": trainer.val_data, "test": trainer.test_data}[split]
    aucs, aps = [], []
    deg = {}
    for nt in trainer.train_data.node_types:
        deg[nt] = torch.zeros(trainer.train_data[nt].num_nodes)
    for et in trainer.train_data.edge_types:
        if et not in trainer.train_data.edge_types:
            continue
        ei = trainer.train_data[et].edge_index
        dst_type = et[-1]
        if ei.numel() == 0:
            continue
        deg[dst_type].scatter_add_(0, ei[1].cpu(), torch.ones(ei.size(1)))
    n_types = int(trainer.config.get("eval_edge_types", 5))
    for edge_type in trainer.selected_edge_types[:n_types]:
        if edge_type not in eval_data.edge_types:
            continue
        # Same relation set as the R-GCN, or the comparison is meaningless.
        info = trainer.relation_eligibility.get(trainer._et_name(edge_type))
        if trainer.config.get("skip_degenerate_relations", False) and info and not info["eligible"]:
            continue
        pos = eval_data[edge_type].edge_index
        if pos.size(1) < 5:
            continue
        neg = trainer.create_negative_samples(edge_type, pos)
        dst_type = edge_type[-1]
        y_score = torch.cat([deg[dst_type][pos[1].cpu()], deg[dst_type][neg[1].cpu()]]).numpy()
        y_true = np.concatenate([np.ones(pos.size(1)), np.zeros(neg.size(1))])
        if len(set(y_true.tolist())) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true, y_score)))
        aps.append(float(average_precision_score(y_true, y_score)))
    return {
        "roc_auc_macro": float(np.mean(aucs)) if aucs else float("nan"),
        "average_precision_macro": float(np.mean(aps)) if aps else float("nan"),
        "n_relations": len(aucs),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(REPO_ROOT, "improved_hetero_data.pt"))
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "held_out"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50,
                   help="In joint loss mode one epoch is ONE optimizer step, so use tens of epochs.")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--hidden-dim", type=int, default=120)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--embedding-lr", type=float, default=0.01,
                   help="Learning rate for per-node embeddings (one update per epoch, so they need a larger step).")
    p.add_argument("--train-split", type=float, default=0.7)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--test-split", type=float, default=0.1)
    p.add_argument("--num-edge-types", type=int, default=25)
    p.add_argument("--eval-edge-types", type=int, default=25,
                   help="Relations scored each eval. 25 covers every split relation, including the material ones; the original trainer only scored 5.")
    p.add_argument("--loss-mode", default="joint", choices=["joint", "per_relation"],
                   help="joint: one forward and one optimizer step over all relations. per_relation: legacy, one step each.")
    p.add_argument("--full-graph-features", action="store_true",
                   help="Keep the converter's full-graph degree features (leaks held-out edges into node features).")
    p.add_argument("--unfiltered-negatives", action="store_true",
                   help="Do not reject sampled negatives that are known true edges.")
    p.add_argument("--negative-mode", default="corrupt", choices=["corrupt", "uniform"],
                   help="corrupt: replace one endpoint of a real edge with another observed endpoint. uniform: legacy, both endpoints random over the node type (makes some relations trivially separable).")
    p.add_argument("--score-all-relations", action="store_true",
                   help="Also score relations whose held-out test is degenerate (private blank-node bags, constant rdf:type targets).")
    p.add_argument("--selected-types-only", action="store_true",
                   help="Restrict message passing to the split relations, as the original trainer did.")
    p.add_argument("--min-edges-per-type", type=int, default=100)
    p.add_argument("--node-embeddings", default="both", choices=["both", "learned", "features"],
                   help="Node inputs. features: train-graph degree statistics only (cannot exceed a degree baseline by much). learned: one trainable vector per node. both: sum of the two.")
    p.add_argument("--decoder", default="distmult", choices=["distmult", "mlp_rel", "mlp"],
                   help="distmult: per-relation diagonal (standard R-GCN decoder). mlp_rel: MLP over (src, relation, dst). mlp: legacy relation-agnostic MLP.")
    p.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Full-graph RGCNConv OOMs the ~18 GiB MPS pool on this graph; default cpu.",
    )
    p.add_argument(
        "--num-threads",
        type=int,
        default=int(os.environ.get("EVAL_NUM_THREADS", str(_DEFAULT_CPU_THREADS))),
        help="PyTorch/OpenMP intra-op threads. Default 8 (P-cores). Do not set 10; the 2 E-cores slow this down.",
    )
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    _seed_everything(args.seed)
    _configure_cpu_threads(args.num_threads)

    ckpt = os.path.join(args.out_dir, "held_out_rgcn.pt")
    config = {
        "num_epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "embedding_lr": args.embedding_lr,
        "weight_decay": args.weight_decay,
        "num_edge_types": args.num_edge_types,
        "min_edges_per_type": args.min_edges_per_type,
        "eval_every": args.eval_every,
        "eval_edge_types": args.eval_edge_types,
        "early_stopping_patience": 20,
        "lr_scheduler": True,
        "lr_decay_factor": 0.8,
        "lr_decay_patience": 5,
        "gradient_clipping": 1.0,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "seed": args.seed,
        "held_out_eval": True,
        "checkpoint_path": ckpt,
        "save_checkpoints": False,
        "extract_embeddings": False,
        "device": args.device,
        "loss_mode": args.loss_mode,
        "train_graph_features": not args.full_graph_features,
        "filtered_negatives": not args.unfiltered_negatives,
        "negative_mode": args.negative_mode,
        "skip_degenerate_relations": not args.score_all_relations,
        "full_mp_graph": not args.selected_types_only,
        "node_embedding_mode": args.node_embeddings,
        "decoder": args.decoder,
    }

    print("=" * 72)
    print("HELD-OUT R-GCN LINK PREDICTION (train-only message passing)")
    print("=" * 72)
    print(json.dumps({k: v for k, v in config.items() if k != "checkpoint_path"}, indent=2))
    print(f"Data: {args.data}")
    print(f"Output: {args.out_dir}")

    data = _load_hetero(args.data)
    model = ProperRGCN(
        hetero_data=data,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        node_embedding_mode=config["node_embedding_mode"],
        decoder=config["decoder"],
    )
    trainer = RGCNTrainer(model, data, config)
    trainer.create_splits()

    # Untrained control. Random weights over the node inputs can already
    # separate real pairs from corrupted ones, so any reported AUC only counts
    # as learned to the extent that it exceeds this.
    print("\nRandom-init control (no training yet)...")
    init_auc, init_ap = trainer.evaluate("test", message_passing="train")
    init_per_relation = list(trainer.last_eval_per_relation)
    print(f"Random-init test ROC-AUC={init_auc:.3f}  AP={init_ap:.3f}")

    results = trainer.train()

    degree = {
        "train": _degree_baseline(trainer, "train"),
        "val": _degree_baseline(trainer, "val"),
        "test": _degree_baseline(trainer, "test"),
    }

    payload = {
        "protocol": (
            "Held-out link prediction: R-GCN message passing uses train edges "
            "only. Val/test positives were not in that graph. Nodes are still "
            "transductive (all nodes seen at train). This is NOT the 0.95 "
            "reconstruction figure from frozen full-graph embeddings."
        ),
        "caveats": [
            "Node features are in/out degree and relation-diversity counts "
            "recomputed on the train graph only (log1p-scaled); no material "
            "properties or text are used."
            + {
                "both": " Each node also has a trainable embedding, learned from train edges only.",
                "learned": " Degree features are not used; each node has a trainable embedding, learned from train edges only.",
                "features": "",
            }[config["node_embedding_mode"]],
            "Positives are held-out triples of a given relation. Parallel "
            "triples about the same entity under other relations may remain in "
            "the train graph, so this is unseen-triple, not unseen-entity, "
            "prediction.",
            "Negatives replace one endpoint of a real edge with another endpoint "
            "observed for that relation, with known true edges filtered out. "
            "This is pairwise discrimination, not filtered ranking (MRR/Hits).",
        ],
        "config": {k: v for k, v in config.items() if k != "checkpoint_path"},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rgcn": {
            "train_auc": float(results["train_auc"]),
            "val_auc": float(results["best_val_auc"]),
            "test_auc": float(results["test_auc"]),
            "test_ap": float(results["test_ap"]),
            "best_epoch": int(results["best_epoch"]),
        },
        "random_init_control": {
            "test_auc": float(init_auc),
            "test_ap": float(init_ap),
            "per_relation": init_per_relation,
            "note": (
                "Same protocol, model weights untrained. The learned component "
                "of the reported AUC is the margin over this."
            ),
        },
        "per_relation": results.get("per_relation_metrics", {}),
        "relation_eligibility": trainer.relation_eligibility,
        "degree_baseline": degree,
        "checkpoint": ckpt,
    }
    metrics_path = os.path.join(args.out_dir, "held_out_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2)

    summary_path = os.path.join(args.out_dir, "held_out_summary.md")
    with open(summary_path, "w") as f:
        f.write("# Held-out R-GCN link prediction\n\n")
        f.write(payload["protocol"] + "\n\n")
        for caveat in payload["caveats"]:
            f.write(f"- {caveat}\n")
        f.write("\n")
        f.write("| Split | R-GCN ROC-AUC | R-GCN AP | Degree ROC-AUC |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| Test, untrained control | {init_auc:.3f} | {init_ap:.3f} | — |\n")
        f.write(f"| Train (reconstruction on train edges) | {results['train_auc']:.3f} | — | {degree['train']['roc_auc_macro']:.3f} |\n")
        f.write(f"| Val (held-out) | {results['best_val_auc']:.3f} | — | {degree['val']['roc_auc_macro']:.3f} |\n")
        f.write(f"| **Test (held-out)** | **{results['test_auc']:.3f}** | **{results['test_ap']:.3f}** | {degree['test']['roc_auc_macro']:.3f} |\n\n")

        test_rows = results.get("per_relation_metrics", {}).get("test", [])
        if test_rows:
            f.write("## Test ROC-AUC by relation\n\n")
            f.write("| Relation | Held-out positives | ROC-AUC | AP |\n")
            f.write("|---|---|---|---|\n")
            for row in test_rows:
                f.write(
                    f"| `{row['relation']}` | {row['n_pos']:,} | "
                    f"{row['roc_auc']:.3f} | {row['average_precision']:.3f} |\n"
                )
            f.write("\n")

        excluded = [v for v in trainer.relation_eligibility.values() if not v["eligible"]]
        if excluded:
            f.write("## Relations excluded from scoring\n\n")
            f.write("A held-out test on these cannot measure prediction quality.\n\n")
            f.write("| Relation | Edges | Edges per destination | Reason |\n")
            f.write("|---|---|---|---|\n")
            for info in excluded:
                f.write(
                    f"| `{info['relation']}` | {info['edges']:,} | "
                    f"{info['edges_per_destination']} | {info['reason']} |\n"
                )
            f.write("\n")

        f.write("Do not replace the manuscript 0.95 reconstruction number with this table unless you adopt comment 1(a).\n")

    print("\nWrote", metrics_path)
    print("Wrote", summary_path)
    print(f"Test ROC-AUC={results['test_auc']:.3f}  AP={results['test_ap']:.3f}")
    print("These numbers are held-out (train-only MP). The paper 0.95 is reconstruction.")


if __name__ == "__main__":
    main()
