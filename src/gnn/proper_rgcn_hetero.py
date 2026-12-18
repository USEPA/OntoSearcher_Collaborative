"""
Proper R-GCN Implementation for Heterogeneous Knowledge Graphs
============================================================

This implements a true Relational Graph Convolutional Network (R-GCN) 
using RGCNConv layers directly for the EPA NaKnowBase heterogeneous graph.

Key differences from previous attempts:
1. Uses RGCNConv directly (not with HeteroConv)
2. Properly handles heterogeneous graphs with multiple node/edge types
3. Creates a unified node representation that RGCNConv can work with
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData, Data
from torch_geometric.nn import RGCNConv, Linear
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os
import pickle
import resource
import sys
import time

class ProperRGCN(nn.Module):
    """
    Proper R-GCN implementation for heterogeneous graphs
    
    Architecture:
    1. Convert heterogeneous graph to homogeneous with relation types
    2. Use RGCNConv layers with proper relation handling
    3. Convert back to heterogeneous for link prediction
    """
    
    def __init__(self, 
                 hetero_data: HeteroData,
                 hidden_dim: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 node_embedding_mode: str = 'features',
                 decoder: str = 'mlp'):
        super().__init__()
        
        self.hetero_data = hetero_data
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.node_embedding_mode = node_embedding_mode
        self.decoder = decoder
        
        # Create mappings between heterogeneous and homogeneous representations
        self.node_type_to_range = {}
        self.node_type_to_indices = {}
        self.relation_to_id = {}
        self.id_to_relation = {}
        
        # Build the mappings
        self._build_mappings()
        
        # Total number of nodes and relations
        self.num_nodes = sum(hetero_data[nt].num_nodes for nt in hetero_data.node_types)
        self.num_relations = len(self.relation_to_id)
        
        print(f"R-GCN Architecture:")
        print(f"  - Total nodes: {self.num_nodes:,}")
        print(f"  - Total relations: {self.num_relations}")
        print(f"  - Hidden dim: {hidden_dim}")
        print(f"  - Layers: {num_layers}")
        print(f"  - Node inputs: {node_embedding_mode}")
        print(f"  - Decoder: {decoder}")
        
        # Node type embeddings (project different node types to same dimension)
        self.node_embeddings = nn.ModuleDict()
        for node_type in hetero_data.node_types:
            if hasattr(hetero_data[node_type], 'x') and hetero_data[node_type].x is not None:
                input_dim = hetero_data[node_type].x.size(1)
                self.node_embeddings[f"emb_{node_type}"] = nn.Linear(input_dim, hidden_dim)
            else:
                num_nodes = hetero_data[node_type].num_nodes
                self.node_embeddings[f"emb_{node_type}"] = nn.Embedding(num_nodes, hidden_dim)

        # Learnable identity per node. Without this the only node inputs are
        # degree statistics, so two nodes of the same type with the same degree
        # profile are the same vector and the model cannot represent anything a
        # degree baseline does not already have.
        self.node_id_embeddings = nn.ModuleDict()
        if node_embedding_mode in ('learned', 'both'):
            for node_type in hetero_data.node_types:
                emb = nn.Embedding(hetero_data[node_type].num_nodes, hidden_dim)
                nn.init.normal_(emb.weight, std=0.1)
                self.node_id_embeddings[f"id_{node_type}"] = emb

        # Relation parameters for the decoder. The plain 'mlp' decoder takes
        # only (src, dst), so relations sharing a source and destination type
        # (parameters/C68553/ncit_concept vs parameters/C42614/ncit_concept) are
        # scored by an identical function and cannot be told apart.
        if decoder == 'distmult':
            self.relation_weight = nn.Parameter(
                torch.ones(self.num_relations, hidden_dim)
                + 0.1 * torch.randn(self.num_relations, hidden_dim)
            )
        elif decoder == 'mlp_rel':
            self.relation_embedding = nn.Embedding(self.num_relations, hidden_dim)
        
        # R-GCN layers
        self.rgcn_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                # First layer: input -> hidden
                self.rgcn_layers.append(RGCNConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    num_relations=self.num_relations,
                    aggr='mean',
                    bias=True
                ))
            else:
                # Hidden layers: hidden -> hidden
                self.rgcn_layers.append(RGCNConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    num_relations=self.num_relations,
                    aggr='mean',
                    bias=True
                ))
        
        # Link prediction head. Emits LOGITS; pair with BCEWithLogitsLoss and
        # apply sigmoid only when a probability is needed. Parameter layout
        # (Linear 0/3/6) is unchanged from the earlier Sigmoid-terminated head,
        # so existing best_rgcn_model.pt checkpoints still load.
        head_in = hidden_dim * (3 if decoder == 'mlp_rel' else 2)
        self.link_predictor = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        
    def _build_mappings(self):
        """Build mappings between heterogeneous and homogeneous representations"""
        print("Building node and relation mappings...")
        
        # Build node type mappings
        current_idx = 0
        for node_type in self.hetero_data.node_types:
            num_nodes = self.hetero_data[node_type].num_nodes
            self.node_type_to_range[node_type] = (current_idx, current_idx + num_nodes)
            self.node_type_to_indices[node_type] = torch.arange(current_idx, current_idx + num_nodes)
            current_idx += num_nodes
            print(f"  - {node_type}: nodes {self.node_type_to_range[node_type][0]}-{self.node_type_to_range[node_type][1]-1}")
        
        # Build relation mappings
        relation_id = 0
        for edge_type in self.hetero_data.edge_types:
            src_type, rel_type, dst_type = edge_type
            relation_key = f"{src_type}__{rel_type}__{dst_type}"
            self.relation_to_id[relation_key] = relation_id
            self.id_to_relation[relation_id] = edge_type
            relation_id += 1
            print(f"  - Relation {relation_id-1}: {edge_type}")
    
    def _hetero_to_homo(self):
        """Convert heterogeneous graph to homogeneous for R-GCN processing"""
        
        # Create unified node features
        all_node_features = []
        
        device = next(self.parameters()).device
        for node_type in self.hetero_data.node_types:
            emb_key = f"emb_{node_type}"
            num_nodes = self.hetero_data[node_type].num_nodes
            has_x = hasattr(self.hetero_data[node_type], 'x') and self.hetero_data[node_type].x is not None

            node_features = None
            if self.node_embedding_mode in ('features', 'both'):
                if has_x:
                    node_features = self.node_embeddings[emb_key](self.hetero_data[node_type].x)
                else:
                    node_ids = torch.arange(num_nodes, device=device)
                    node_features = self.node_embeddings[emb_key](node_ids)

            if self.node_embedding_mode in ('learned', 'both'):
                node_ids = torch.arange(num_nodes, device=device)
                id_features = self.node_id_embeddings[f"id_{node_type}"](node_ids)
                node_features = id_features if node_features is None else node_features + id_features

            all_node_features.append(node_features)
        
        # Concatenate all node features
        x = torch.cat(all_node_features, dim=0)
        
        # Create unified edge index and edge types
        all_edge_indices = []
        all_edge_types = []
        
        for edge_type in self.hetero_data.edge_types:
            src_type, rel_type, dst_type = edge_type
            
            if edge_type not in self.hetero_data.edge_index_dict:
                continue
                
            edge_index = self.hetero_data[edge_type].edge_index
            if edge_index.size(1) == 0:
                continue
            
            # Map to global node indices
            src_offset = self.node_type_to_range[src_type][0]
            dst_offset = self.node_type_to_range[dst_type][0]
            
            global_edge_index = edge_index.clone()
            global_edge_index[0] += src_offset  # Source nodes
            global_edge_index[1] += dst_offset  # Destination nodes
            
            # Get relation ID
            relation_key = f"{src_type}__{rel_type}__{dst_type}"
            relation_id = self.relation_to_id[relation_key]
            
            all_edge_indices.append(global_edge_index)
            all_edge_types.extend([relation_id] * edge_index.size(1))
        
        if all_edge_indices:
            edge_index = torch.cat(all_edge_indices, dim=1)
            edge_type = torch.tensor(all_edge_types, dtype=torch.long, device=x.device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)
            edge_type = torch.empty((0,), dtype=torch.long, device=x.device)
        
        return x, edge_index, edge_type
    
    def forward(self, return_embeddings: bool = False):
        """Forward pass through R-GCN"""
        
        # Convert to homogeneous representation
        x, edge_index, edge_type = self._hetero_to_homo()
        
        # Apply R-GCN layers
        for i, rgcn_layer in enumerate(self.rgcn_layers):
            x = rgcn_layer(x, edge_index, edge_type)
            
            if i < len(self.rgcn_layers) - 1:  # Don't apply activation after last layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        if return_embeddings:
            # Convert back to heterogeneous format
            embeddings_dict = {}
            for node_type in self.hetero_data.node_types:
                start_idx, end_idx = self.node_type_to_range[node_type]
                embeddings_dict[node_type] = x[start_idx:end_idx]
            return embeddings_dict
        
        return x
    
    def score_from_embeddings(self, embeddings_dict: dict, edge_label_index: torch.Tensor,
                              edge_type: tuple) -> torch.Tensor:
        """Score candidate edges as logits, reusing one set of embeddings.

        Lets a caller run the (expensive) full-graph forward once and then
        score every relation against it, instead of one forward per relation.
        """
        src_type, rel_type, dst_type = edge_type

        if src_type not in embeddings_dict or dst_type not in embeddings_dict:
            return torch.zeros(edge_label_index.size(1), device=edge_label_index.device)

        src_embeddings = embeddings_dict[src_type][edge_label_index[0]]
        dst_embeddings = embeddings_dict[dst_type][edge_label_index[1]]

        if self.decoder == 'mlp':
            edge_embeddings = torch.cat([src_embeddings, dst_embeddings], dim=-1)
            return self.link_predictor(edge_embeddings).squeeze(-1)

        relation_id = self.relation_to_id[f"{src_type}__{rel_type}__{dst_type}"]
        if self.decoder == 'distmult':
            return (src_embeddings * self.relation_weight[relation_id] * dst_embeddings).sum(dim=-1)
        if self.decoder == 'mlp_rel':
            rel = self.relation_embedding.weight[relation_id].expand_as(src_embeddings)
            edge_embeddings = torch.cat([src_embeddings, rel, dst_embeddings], dim=-1)
            return self.link_predictor(edge_embeddings).squeeze(-1)
        raise ValueError(f"unknown decoder: {self.decoder}")

    def predict_links(self, edge_label_index: torch.Tensor, edge_type: tuple) -> torch.Tensor:
        """Logits for the given candidate edges (runs a full-graph forward)."""
        embeddings_dict = self.forward(return_embeddings=True)
        return self.score_from_embeddings(embeddings_dict, edge_label_index, edge_type)

class RGCNTrainer:
    """Trainer for the proper R-GCN model"""
    
    def __init__(self, model: ProperRGCN, data: HeteroData, config: dict):
        self.model = model
        self.data = data
        self.config = config
        
        self.device = self._select_device(config.get("device", "auto"))
        self.model = self.model.to(self.device)
        self.data = self.data.to(self.device)
        
        # Per-node embeddings get one Adam update per full-graph step, so at the
        # dense-layer learning rate they barely move from initialisation within
        # a few hundred epochs. They get their own (higher) learning rate.
        id_params = list(model.node_id_embeddings.parameters())
        id_param_ids = {id(p) for p in id_params}
        other_params = [p for p in model.parameters() if id(p) not in id_param_ids]
        param_groups = [{'params': other_params}]
        if id_params:
            param_groups.append({
                'params': id_params,
                'lr': config.get('embedding_lr', config['learning_rate']),
                'weight_decay': 0.0,
            })
        self.optimizer = torch.optim.Adam(
            param_groups,
            lr=config['learning_rate'], 
            weight_decay=config['weight_decay']
        )
        # Logit-space loss: the head no longer ends in Sigmoid. BCELoss on a
        # saturated sigmoid was what produced loss values like 48.
        self.criterion = nn.BCEWithLogitsLoss()
        self._neg_filter_cache = {}
        self._pool_cache = {}
        
        # Learning rate scheduler for overfitting prevention
        if config.get('lr_scheduler', False):
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',  # Maximize validation AUC
                factor=config.get('lr_decay_factor', 0.8),
                patience=config.get('lr_decay_patience', 10),
                min_lr=1e-6
            )
        else:
            self.scheduler = None
        
        # Training history with more detailed tracking
        self.train_losses = []
        self.val_aucs = []
        self.val_aps = []
        self.train_aucs = []  # Track training AUC to monitor overfitting
        self.learning_rates = []
        self.best_epoch = 0
        self.last_eval_per_relation = []
        self.per_relation_metrics = {}
        self.relation_eligibility = {}

    @staticmethod
    def _select_device(requested: str) -> torch.device:
        """Resolve device. Default auto: CUDA, else CPU.

        Do not auto-pick MPS. Full-graph RGCNConv over this HeteroData
        (~291k nodes, 89 relations, 120-d) OOMs the ~18 GiB MPS pool
        on ``h @ weight[i]`` inside the per-relation loop.
        Pass device='mps' only if you explicitly want to try it.
        """
        name = (requested or "auto").strip().lower()
        if name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("device=cuda requested but CUDA is not available")
            return torch.device("cuda")
        if name == "mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                raise RuntimeError("device=mps requested but MPS is not available")
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            return torch.device("mps")
        if name == "cpu":
            return torch.device("cpu")
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        raise ValueError(f"Unknown device {requested!r}; use auto, cpu, cuda, or mps")
        
    def create_splits(self):
        """Create train/validation/test edge splits (all nodes kept in every split)."""
        print("Creating data splits...")
        seed = int(self.config.get("seed", 42))
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        print(f"  Split RNG seed: {seed}")
        
        self.train_data = HeteroData()
        self.val_data = HeteroData()
        self.test_data = HeteroData()  # Add test set for final evaluation
        
        # Copy node data to all splits
        for node_type in self.data.node_types:
            for split_data in [self.train_data, self.val_data, self.test_data]:
                split_data[node_type].x = self.data[node_type].x
                split_data[node_type].num_nodes = self.data[node_type].num_nodes
        
        # Select edge types for training
        edge_type_counts = [(et, self.data[et].edge_index.size(1)) for et in self.data.edge_types]
        edge_type_counts.sort(key=lambda x: x[1], reverse=True)
        
        self.selected_edge_types = []
        for et, count in edge_type_counts[:self.config['num_edge_types']]:
            if count >= self.config['min_edges_per_type']:
                self.selected_edge_types.append(et)
        
        print(f"Selected {len(self.selected_edge_types)} edge types:")
        
        # Split edges with train/val/test splits
        train_ratio = self.config.get('train_split', 0.7)
        val_ratio = self.config.get('val_split', 0.15)
        test_ratio = self.config.get('test_split', 0.15)
        
        for edge_type in self.selected_edge_types:
            edge_index = self.data[edge_type].edge_index
            num_edges = edge_index.size(1)
            
            # Calculate split sizes
            train_size = int(num_edges * train_ratio)
            val_size = int(num_edges * val_ratio)
            test_size = num_edges - train_size - val_size
            
            perm = torch.randperm(num_edges, generator=g).to(edge_index.device)
            
            train_idx = perm[:train_size]
            val_idx = perm[train_size:train_size + val_size]
            test_idx = perm[train_size + val_size:]
            
            self.train_data[edge_type].edge_index = edge_index[:, train_idx]
            self.val_data[edge_type].edge_index = edge_index[:, val_idx]
            self.test_data[edge_type].edge_index = edge_index[:, test_idx]
            
            print(f"  - {edge_type}: {len(train_idx)} train, {len(val_idx)} val, {len(test_idx)} test")

        if self.config.get("full_mp_graph", False):
            self._add_context_edges()

        if self.config.get("train_graph_features", False):
            self._rebuild_features_from_train_graph()

        self.compute_relation_eligibility()

    def _add_context_edges(self):
        """Add never-scored relations to the train message-passing graph in full.

        Only the top ``num_edge_types`` relations are split and scored; the
        remaining relations used to be absent from message passing entirely, so
        the R-GCN saw a fraction of the graph the manuscript describes. They are
        never prediction targets, so adding them in full leaks nothing.
        """
        selected = set(self.selected_edge_types)
        added, n_edges = 0, 0
        for edge_type in self.data.edge_types:
            if edge_type in selected:
                continue
            edge_index = self.data[edge_type].edge_index
            if edge_index.size(1) == 0:
                continue
            self.train_data[edge_type].edge_index = edge_index
            added += 1
            n_edges += int(edge_index.size(1))
        print(f"  Context relations added to train message passing: {added} "
              f"({n_edges:,} edges, never scored)")

    def _train_degrees(self):
        """Per-node degree and relation-diversity counts on the train MP graph."""
        in_deg, out_deg, in_rel, out_rel = {}, {}, {}, {}
        for node_type in self.data.node_types:
            n = self.data[node_type].num_nodes
            in_deg[node_type] = torch.zeros(n)
            out_deg[node_type] = torch.zeros(n)
            in_rel[node_type] = torch.zeros(n)
            out_rel[node_type] = torch.zeros(n)

        for edge_type in self.train_data.edge_types:
            src_type, _, dst_type = edge_type
            edge_index = self.train_data[edge_type].edge_index.cpu()
            if edge_index.numel() == 0:
                continue
            src, dst = edge_index[0], edge_index[1]
            out_deg[src_type].scatter_add_(0, src, torch.ones(src.numel()))
            in_deg[dst_type].scatter_add_(0, dst, torch.ones(dst.numel()))
            out_rel[src_type][torch.unique(src)] += 1
            in_rel[dst_type][torch.unique(dst)] += 1

        return in_deg, out_deg, in_rel, out_rel

    def compute_relation_eligibility(self):
        """Flag relations where a held-out test cannot mean anything.

        Two degenerate shapes dominate this RDF graph:

        * private blank-node bags (one destination per source). Holding out the
          edge isolates the destination in the train graph, so no message can
          reach it and the only separable signal is 'this node is missing'.
        * constant targets (every subject has the same rdf:type object), where
          corrupting an endpoint cannot produce a false pair at all.

        Scoring those inflates or inverts the macro average without saying
        anything about predicting nanomaterial–assay relationships.
        """
        in_deg, out_deg, _, _ = self._train_degrees()
        total_deg = {nt: in_deg[nt] + out_deg[nt] for nt in in_deg}

        eligibility = {}
        for edge_type in self.selected_edge_types:
            src_type, _, dst_type = edge_type
            full = self.data[edge_type].edge_index
            n_dst_unique = int(torch.unique(full[1]).numel())
            reuse = full.size(1) / max(n_dst_unique, 1)
            test = self.test_data[edge_type].edge_index
            iso_dst = float((total_deg[dst_type][test[1].cpu()] == 0).float().mean()) if test.numel() else 1.0

            if n_dst_unique < 5:
                reason = f"only {n_dst_unique} distinct destination(s): constant target"
            elif reuse < 1.5:
                reason = "destinations are private to one source (blank-node bag)"
            elif iso_dst > 0.05:
                reason = f"{iso_dst:.0%} of held-out destinations are isolated in the train graph"
            else:
                reason = ""

            eligibility[self._et_name(edge_type)] = {
                "relation": self._et_name(edge_type),
                "edges": int(full.size(1)),
                "distinct_destinations": n_dst_unique,
                "edges_per_destination": round(reuse, 2),
                "isolated_heldout_destinations": round(iso_dst, 4),
                "eligible": not reason,
                "reason": reason,
            }

        self.relation_eligibility = eligibility
        n_ok = sum(1 for v in eligibility.values() if v["eligible"])
        print(f"  Relations usable for held-out link prediction: {n_ok}/{len(eligibility)}")
        for name, info in eligibility.items():
            if not info["eligible"]:
                print(f"    - excluded {name}: {info['reason']}")
        return eligibility

    def _rebuild_features_from_train_graph(self):
        """Recompute node features from the TRAIN graph only.

        The converter wrote raw in/out degree and relation-diversity counts
        measured on the *full* graph, so held-out edges influenced the features
        of their endpoints. Recomputing from train edges removes that leak, and
        log1p scaling keeps degrees up to ~10^5 from saturating the head.

        All splits share these train-derived features: features must not depend
        on which split is being scored.
        """
        print("  Rebuilding node features from train-only graph (log1p-scaled)...")
        in_deg, out_deg, in_rel, out_rel = self._train_degrees()

        for node_type in self.data.node_types:
            x = self.data[node_type].x
            if x is None:
                continue
            feat = torch.zeros(x.size(0), x.size(1))
            feat[:, 0] = torch.log1p(in_deg[node_type])
            feat[:, 1] = torch.log1p(out_deg[node_type])
            feat[:, 2] = torch.log1p(out_rel[node_type])
            feat[:, 3] = torch.log1p(in_rel[node_type])
            feat[:, 4] = torch.log1p(in_deg[node_type] + out_deg[node_type])
            feat = feat.to(self.device)
            for split_data in [self.data, self.train_data, self.val_data, self.test_data]:
                split_data[node_type].x = feat
    
    def _known_edge_keys(self, edge_type: tuple, dst_num_nodes: int) -> torch.Tensor:
        """Flattened (src, dst) keys of every known true edge of this relation.

        Uses all splits, which is the standard 'filtered' convention: a sampled
        negative that happens to be a real edge is a false negative, whichever
        split it sits in. This does not leak the held-out split into training,
        because only the filter uses it, never message passing or the labels.
        """
        cached = self._neg_filter_cache.get(edge_type)
        if cached is None:
            edge_index = self.data[edge_type].edge_index.cpu().to(torch.int64)
            cached = (edge_index[0] * dst_num_nodes + edge_index[1]).unique()
            self._neg_filter_cache[edge_type] = cached
        return cached

    def _endpoint_pools(self, edge_type: tuple):
        """Nodes observed as sources / destinations of this relation in train.

        Uniform corruption over *all* nodes of a type makes some relations
        trivial: only a handful of npo_concept nodes are ever the object of
        ``parameters rdf:type``, so a random object is separable from a true one
        without any relational reasoning (AUC 1.0 at initialisation). Drawing
        replacements from the observed endpoints removes that shortcut. Pools
        come from the train graph, so they do not reveal held-out endpoints.
        """
        cached = self._pool_cache.get(edge_type)
        if cached is None:
            if edge_type in self.train_data.edge_types:
                edge_index = self.train_data[edge_type].edge_index.cpu()
            else:
                edge_index = self.data[edge_type].edge_index.cpu()
            cached = (torch.unique(edge_index[0]), torch.unique(edge_index[1]))
            self._pool_cache[edge_type] = cached
        return cached

    def create_negative_samples(self, edge_type: tuple, pos_edge_index: torch.Tensor,
                                num_neg: int = None, generator: torch.Generator = None):
        """Sample negative pairs for this relation.

        ``negative_mode='corrupt'`` replaces one endpoint of a real edge with
        another observed endpoint, which is the standard KGE protocol and keeps
        the endpoint distribution of negatives close to that of positives.
        ``'uniform'`` is the legacy behaviour: both endpoints drawn uniformly
        over the node type. With ``filtered_negatives`` set, pairs that are
        known true edges are rejected either way.
        """
        src_type, _, dst_type = edge_type
        
        if num_neg is None:
            num_neg = pos_edge_index.size(1)
        if num_neg <= 0:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)
        
        src_num_nodes = self.data[src_type].num_nodes
        dst_num_nodes = self.data[dst_type].num_nodes
        mode = self.config.get("negative_mode", "uniform")

        def draw_uniform(n):
            return (torch.randint(0, src_num_nodes, (n,), generator=generator),
                    torch.randint(0, dst_num_nodes, (n,), generator=generator))

        def draw_corrupt(n):
            pos = pos_edge_index.cpu()
            pick = torch.randint(0, pos.size(1), (n,), generator=generator)
            src, dst = pos[0][pick].clone(), pos[1][pick].clone()
            src_pool, dst_pool = self._endpoint_pools(edge_type)
            flip = torch.rand(n, generator=generator) < 0.5
            n_dst = int(flip.sum())
            if n_dst and dst_pool.numel():
                dst[flip] = dst_pool[torch.randint(0, dst_pool.numel(), (n_dst,), generator=generator)]
            n_src = int((~flip).sum())
            if n_src and src_pool.numel():
                src[~flip] = src_pool[torch.randint(0, src_pool.numel(), (n_src,), generator=generator)]
            return src, dst

        draw = draw_corrupt if mode == "corrupt" else draw_uniform

        if not self.config.get("filtered_negatives", False):
            src_neg, dst_neg = draw(num_neg)
            return torch.stack([src_neg, dst_neg], dim=0).to(self.device)

        known = self._known_edge_keys(edge_type, dst_num_nodes)
        kept_src, kept_dst, remaining = [], [], num_neg
        for _ in range(10):
            if remaining <= 0:
                break
            src, dst = draw(remaining * 2)
            keys = src.to(torch.int64) * dst_num_nodes + dst
            mask = ~torch.isin(keys, known)
            src, dst = src[mask][:remaining], dst[mask][:remaining]
            kept_src.append(src)
            kept_dst.append(dst)
            remaining -= int(src.numel())

        src_neg = torch.cat(kept_src) if kept_src else torch.empty(0, dtype=torch.long)
        dst_neg = torch.cat(kept_dst) if kept_dst else torch.empty(0, dtype=torch.long)
        if remaining > 0:
            # Dense relation: the candidate space is mostly true edges.
            self._progress(
                f"  filtered negatives short by {remaining:,} for "
                f"{self._et_name(edge_type)} (dense relation); using {src_neg.numel():,}"
            )
        
        return torch.stack([src_neg, dst_neg], dim=0).to(self.device)

    @staticmethod
    def _rss_gb() -> float:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS: bytes; Linux: kilobytes
        if sys.platform == "darwin":
            return rss / (1024 ** 3)
        return rss / (1024 ** 2)

    @staticmethod
    def _et_name(edge_type) -> str:
        return f"{edge_type[0]}/{edge_type[1]}/{edge_type[2]}"

    def _progress(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] rss={self._rss_gb():.1f}G  {msg}", flush=True)
    
    def train_epoch(self):
        """Train for one epoch.

        ``loss_mode='joint'`` runs one full-graph forward, scores every selected
        relation against it, and takes a single optimizer step on the mean loss.
        The legacy ``'per_relation'`` mode takes one step per relation, so a
        single badly-scaled relation could undo the previous ones.
        """
        if self.config.get("loss_mode", "per_relation") == "joint":
            return self._train_epoch_joint()
        return self._train_epoch_per_relation()

    def _train_epoch_joint(self):
        self.model.train()
        epoch_t0 = time.time()
        n_types = len(self.selected_edge_types)
        self._progress(
            f"epoch train start: 1 full-graph forward, {n_types} relations, 1 optimizer step"
        )

        original_data = self.model.hetero_data
        self.model.hetero_data = self.train_data
        self.optimizer.zero_grad()

        embeddings = self.model.forward(return_embeddings=True)
        self._progress(f"forward done {time.time() - epoch_t0:.0f}s; scoring relations")

        losses = []
        for i, edge_type in enumerate(self.selected_edge_types, start=1):
            if edge_type not in self.train_data.edge_types:
                continue
            if self.config.get("skip_degenerate_relations", False):
                info = self.relation_eligibility.get(self._et_name(edge_type))
                if info is not None and not info["eligible"]:
                    continue
            pos_edge_index = self.train_data[edge_type].edge_index
            if pos_edge_index.size(1) == 0:
                continue

            neg_edge_index = self.create_negative_samples(edge_type, pos_edge_index)
            edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
            edge_labels = torch.cat([
                torch.ones(pos_edge_index.size(1), device=self.device),
                torch.zeros(neg_edge_index.size(1), device=self.device)
            ], dim=0)

            logits = self.model.score_from_embeddings(embeddings, edge_label_index, edge_type)
            loss = self.criterion(logits, edge_labels)
            losses.append(loss)
            self._progress(
                f"  scored {i}/{n_types} {self._et_name(edge_type)}  "
                f"pos={int(pos_edge_index.size(1)):,}  loss={float(loss.item()):.4f}"
            )

        self.model.hetero_data = original_data

        if not losses:
            self.train_losses.append(0.0)
            return 0.0

        total = torch.stack(losses).mean()
        total.backward()
        if self.config.get('gradient_clipping', 0) > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['gradient_clipping'])
        self.optimizer.step()

        avg_loss = float(total.item())
        self.train_losses.append(avg_loss)
        self._progress(
            f"epoch train done  mean_loss={avg_loss:.4f}  {time.time() - epoch_t0:.0f}s  "
            f"relations={len(losses)}"
        )
        return avg_loss

    def _train_epoch_per_relation(self):
        """Legacy: one optimizer step per relation (one full-graph forward each)."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        n_types = len(self.selected_edge_types)
        epoch_t0 = time.time()
        self._progress(
            f"epoch train start: {n_types} relations, each is a full-graph R-GCN forward"
        )
        
        for i, edge_type in enumerate(self.selected_edge_types, start=1):
            if edge_type not in self.train_data.edge_types:
                continue
            if self.config.get("skip_degenerate_relations", False):
                info = self.relation_eligibility.get(self._et_name(edge_type))
                if info is not None and not info["eligible"]:
                    continue
                
            pos_edge_index = self.train_data[edge_type].edge_index
            if pos_edge_index.size(1) == 0:
                continue

            n_pos = int(pos_edge_index.size(1))
            self._progress(
                f"train {i}/{n_types} {self._et_name(edge_type)}  pos={n_pos:,}  "
                f"(full-graph forward+backward)"
            )
            step_t0 = time.time()
            
            # Create negative samples
            neg_edge_index = self.create_negative_samples(edge_type, pos_edge_index)
            
            # Combine positive and negative edges
            edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
            edge_labels = torch.cat([
                torch.ones(pos_edge_index.size(1), device=self.device),
                torch.zeros(neg_edge_index.size(1), device=self.device)
            ], dim=0)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Update model's hetero_data to use training data
            original_data = self.model.hetero_data
            self.model.hetero_data = self.train_data
            
            predictions = self.model.predict_links(edge_label_index, edge_type)
            
            # Restore original data
            self.model.hetero_data = original_data
            
            # Handle size mismatch
            min_size = min(predictions.size(0), edge_labels.size(0))
            loss_val = None
            if min_size > 0:
                predictions = predictions[:min_size]
                edge_labels = edge_labels[:min_size]
                
                loss = self.criterion(predictions, edge_labels)
                loss.backward()
                
                # Gradient clipping to prevent overfitting
                if self.config.get('gradient_clipping', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config['gradient_clipping']
                    )
                
                self.optimizer.step()
                loss_val = float(loss.item())
                total_loss += loss_val
                num_batches += 1

            dt = time.time() - step_t0
            loss_s = f"{loss_val:.4f}" if loss_val is not None else "n/a"
            self._progress(
                f"train {i}/{n_types} done  loss={loss_s}  {dt:.1f}s  "
                f"epoch_elapsed={time.time() - epoch_t0:.0f}s"
            )
        
        avg_loss = total_loss / max(num_batches, 1)
        self.train_losses.append(avg_loss)
        self._progress(
            f"epoch train done  avg_loss={avg_loss:.4f}  "
            f"{time.time() - epoch_t0:.0f}s  steps={num_batches}"
        )
        return avg_loss
    
    def evaluate(self, data_split='val', message_passing='eval'):
        """Score positives from one edge split with R-GCN message passing.

        message_passing='eval' (default, leaked): sets ``model.hetero_data`` to
        the evaluation split, so each positive target edge is in the
        message-passing graph. Those metrics are **not** unseen-link tests.

        message_passing='train' (held-out): message passing uses train edges
        only. Scored val/test positives were not in that graph. This is the
        protocol the editor asked for in comment 1(a).
        """
        self.model.eval()
        all_aucs = []
        all_aps = []
        
        # Select data split
        if data_split == 'val':
            eval_data = self.val_data
        elif data_split == 'train':
            eval_data = self.train_data
        else:
            eval_data = self.test_data

        if message_passing == 'train':
            mp_data = self.train_data
        else:
            mp_data = eval_data
        
        per_relation = []

        with torch.no_grad():
            n_eval_types = int(self.config.get("eval_edge_types", 5))
            eval_types = self.selected_edge_types[:n_eval_types]
            eval_t0 = time.time()
            self._progress(
                f"eval {data_split} mp={message_passing}  {len(eval_types)} relations"
            )

            # Negatives are drawn from a split-specific seeded generator so the
            # same candidate pairs are scored at every epoch.
            gen = torch.Generator()
            gen.manual_seed(int(self.config.get("seed", 42)) + abs(hash(data_split)) % 10_000)

            original_data = self.model.hetero_data
            self.model.hetero_data = mp_data
            embeddings = self.model.forward(return_embeddings=True)
            self.model.hetero_data = original_data
            self._progress(
                f"eval {data_split} forward done {time.time() - eval_t0:.0f}s; scoring relations"
            )

            for i, edge_type in enumerate(eval_types, start=1):
                if edge_type not in eval_data.edge_types:
                    continue

                if self.config.get("skip_degenerate_relations", False):
                    info = self.relation_eligibility.get(self._et_name(edge_type))
                    if info is not None and not info["eligible"]:
                        continue
                    
                pos_edge_index = eval_data[edge_type].edge_index
                if pos_edge_index.size(1) < 5:
                    continue

                n_pos = int(pos_edge_index.size(1))
                neg_edge_index = self.create_negative_samples(
                    edge_type, pos_edge_index, generator=gen
                )
                
                edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
                edge_labels = torch.cat([
                    torch.ones(pos_edge_index.size(1)),
                    torch.zeros(neg_edge_index.size(1))
                ], dim=0).cpu().numpy()
                
                predictions = self.model.score_from_embeddings(
                    embeddings, edge_label_index, edge_type
                ).cpu().numpy()
                
                auc_s, ap_s = "n/a", "n/a"
                if len(predictions) == len(edge_labels) and len(set(edge_labels)) > 1:
                    try:
                        auc = roc_auc_score(edge_labels, predictions)
                        ap = average_precision_score(edge_labels, predictions)
                        all_aucs.append(auc)
                        all_aps.append(ap)
                        auc_s, ap_s = f"{auc:.4f}", f"{ap:.4f}"
                        per_relation.append({
                            "relation": self._et_name(edge_type),
                            "n_pos": n_pos,
                            "n_neg": int(neg_edge_index.size(1)),
                            "roc_auc": float(auc),
                            "average_precision": float(ap),
                        })
                    except Exception:
                        pass
                self._progress(
                    f"  eval {data_split} {i}/{len(eval_types)} {self._et_name(edge_type)}  "
                    f"pos={n_pos:,}  auc={auc_s} ap={ap_s}"
                )
            self._progress(
                f"eval {data_split} done  {time.time() - eval_t0:.0f}s  "
                f"relations_scored={len(per_relation)}"
            )
        
        avg_auc = np.mean(all_aucs) if all_aucs else 0.5
        avg_ap = np.mean(all_aps) if all_aps else 0.5
        self.last_eval_per_relation = per_relation
        self.per_relation_metrics[data_split] = per_relation
        
        if data_split == 'val':
            self.val_aucs.append(avg_auc)
            self.val_aps.append(avg_ap)
        elif data_split == 'train':
            self.train_aucs.append(avg_auc)
            
        return avg_auc, avg_ap
    
    def train(self):
        """Main training loop with comprehensive overfitting monitoring"""
        print(f"\\nStarting R-GCN training for {self.config['num_epochs']} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("\\nOverfitting Prevention Measures:")
        print(f"  - Dropout: {self.model.dropout}")
        print(f"  - Weight Decay: {self.config['weight_decay']}")
        print(f"  - Gradient Clipping: {self.config.get('gradient_clipping', 'None')}")
        print(f"  - Early Stopping Patience: {self.config.get('early_stopping_patience', 'None')}")
        print(f"  - LR Scheduler: {self.config.get('lr_scheduler', False)}")
        print(f"  - Train/Val/Test Split: {self.config.get('train_split', 0.8):.1f}/{self.config.get('val_split', 0.1):.1f}/{self.config.get('test_split', 0.1):.1f}")
        
        best_val_auc = 0
        patience_counter = 0
        epochs_without_improvement = 0
        checkpoint_path = self.config.get("checkpoint_path", "best_rgcn_model.pt")
        mp = "train" if self.config.get("held_out_eval") else "eval"
        if mp == "train":
            print("Held-out protocol: message passing uses TRAIN edges only at val/test.")
        torch.save(self.model.state_dict(), checkpoint_path)
        
        n_epochs = int(self.config['num_epochs'])
        for epoch in range(n_epochs):
            epoch_t0 = time.time()
            self._progress(f"===== epoch {epoch + 1}/{n_epochs} start =====")
            train_loss = self.train_epoch()
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            
            # Evaluation
            if epoch % self.config['eval_every'] == 0:
                self._progress(f"epoch {epoch + 1}: train step done, starting val/train eval")
                val_auc, val_ap = self.evaluate('val', message_passing=mp)
                train_auc, _ = self.evaluate('train', message_passing=mp)
                
                # Calculate overfitting gap
                overfitting_gap = train_auc - val_auc
                
                print(
                    f"Epoch {epoch:3d}: Loss={train_loss:.4f}, Train AUC={train_auc:.4f}, "
                    f"Val AUC={val_auc:.4f}, Gap={overfitting_gap:.4f}, LR={current_lr:.6f}  "
                    f"wall={time.time() - epoch_t0:.0f}s",
                    flush=True,
                )
                
                # Check for improvement
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    self.best_epoch = epoch
                    patience_counter = 0
                    epochs_without_improvement = 0
                    
                    # Save best model
                    torch.save(self.model.state_dict(), checkpoint_path)
                    
                    # Save checkpoint if enabled
                    if self.config.get('save_checkpoints', False):
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'optimizer_state_dict': self.optimizer.state_dict(),
                            'val_auc': val_auc,
                            'train_auc': train_auc,
                            'config': self.config
                        }
                        torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pt')
                        
                    print(f"  ✓ New best model saved! (AUC: {val_auc:.4f})")
                else:
                    patience_counter += 1
                    epochs_without_improvement += 1
                
                # Learning rate scheduling
                if self.scheduler is not None:
                    old_lr = self.optimizer.param_groups[0]['lr']
                    self.scheduler.step(val_auc)
                    new_lr = self.optimizer.param_groups[0]['lr']
                    if new_lr != old_lr:
                        print(f"  📉 Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
                
                # Early stopping check
                early_stopping_patience = self.config.get('early_stopping_patience', float('inf'))
                if patience_counter >= early_stopping_patience:
                    print(f"\\n🛑 Early stopping triggered after {early_stopping_patience} epochs without improvement")
                    print(f"Best validation AUC: {best_val_auc:.4f} at epoch {self.best_epoch}")
                    break
                
                # Overfitting warning
                if overfitting_gap > 0.15:  # 15% gap indicates potential overfitting
                    print(f"  ⚠️  Large train-val gap detected: {overfitting_gap:.4f}")
                    
                if overfitting_gap > 0.25:  # 25% gap indicates severe overfitting
                    print(f"  🚨 Severe overfitting detected! Consider:")
                    print(f"     - Increasing dropout (current: {self.model.dropout})")
                    print(f"     - Increasing weight decay (current: {self.config['weight_decay']})")
                    print(f"     - Reducing model complexity")
            self._progress(f"===== epoch {epoch + 1}/{n_epochs} end  wall={time.time() - epoch_t0:.0f}s =====")
        
        # Final test evaluation
        print(f"\\n" + "=" * 60)
        print("FINAL EVALUATION")
        print("=" * 60)
        
        # Load best model
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=False))
        
        # Evaluate on all splits
        train_auc, train_ap = self.evaluate('train', message_passing=mp)
        val_auc, val_ap = self.evaluate('val', message_passing=mp)
        test_auc, test_ap = self.evaluate('test', message_passing=mp)
        
        final_overfitting_gap = train_auc - test_auc
        
        print(f"Train AUC: {train_auc:.4f}, AP: {train_ap:.4f}")
        print(f"Val AUC:   {val_auc:.4f}, AP: {val_ap:.4f}")
        print(f"Test AUC:  {test_auc:.4f}, AP: {test_ap:.4f}")
        print(f"\\nOverfitting Analysis:")
        print(f"  - Train-Test Gap: {final_overfitting_gap:.4f}")
        
        if final_overfitting_gap < 0.05:
            print(f"  ✅ Excellent generalization (gap < 5%)")
        elif final_overfitting_gap < 0.10:
            print(f"  ✅ Good generalization (gap < 10%)")
        elif final_overfitting_gap < 0.15:
            print(f"  ⚠️  Mild overfitting (gap < 15%)")
        else:
            print(f"  🚨 Significant overfitting (gap > 15%)")
        
        return {
            'best_val_auc': best_val_auc,
            'test_auc': test_auc,
            'test_ap': test_ap,
            'train_auc': train_auc,
            'final_overfitting_gap': final_overfitting_gap,
            'best_epoch': self.best_epoch,
            'train_losses': self.train_losses,
            'val_aucs': self.val_aucs,
            'val_aps': self.val_aps,
            'train_aucs': self.train_aucs,
            'learning_rates': self.learning_rates,
            'per_relation_metrics': self.per_relation_metrics,
            'val_ap': val_ap,
        }

def main():
    """Test the proper R-GCN implementation"""
    
    print("=" * 80)
    print("PROPER R-GCN FOR HETEROGENEOUS KNOWLEDGE GRAPHS")
    print("=" * 80)
    
    # Configuration - Scaled up for full NKB representation with overfitting prevention
    config = {
        'num_epochs': 200,        # More epochs but with early stopping
        'hidden_dim': 128,        # Larger embeddings for richer representations
        'num_layers': 4,          # Deeper network for complex relationships
        'dropout': 0.4,           # Higher dropout for regularization
        'learning_rate': 0.005,   # Lower LR for stability with larger model
        'weight_decay': 1e-3,     # Stronger L2 regularization
        'num_edge_types': 25,     # More edge types for full representation
        'min_edges_per_type': 20, # Lower threshold to include more relations
        'eval_every': 5,          # Evaluate more frequently for early stopping
        'extract_embeddings': True,  # Enable embedding extraction
        
        # Overfitting prevention
        'early_stopping_patience': 20,  # Stop if no improvement for 20 evals
        'lr_scheduler': True,           # Learning rate decay
        'lr_decay_factor': 0.8,         # Decay factor
        'lr_decay_patience': 10,        # Decay LR if no improvement
        'gradient_clipping': 1.0,       # Clip gradients to prevent explosion
        'test_split': 0.15,            # Larger test set
        'val_split': 0.15,             # Larger validation set
        'train_split': 0.7,            # Smaller training set
        'monitor_train_val_gap': True,  # Monitor train/val performance gap
        'save_checkpoints': True       # Save model checkpoints
    }
    
    print(f"Configuration: {config}")
    print()
    
    # Load data
    print("Loading heterogeneous data...")
    try:
        data = torch.load('improved_hetero_data.pt', weights_only=False)
    except:
        from torch_geometric.data.storage import BaseStorage
        torch.serialization.add_safe_globals([BaseStorage])
        data = torch.load('improved_hetero_data.pt')
    
    print(f"Data loaded: {len(data.node_types)} node types, {len(data.edge_types)} edge types")
    
    # Initialize R-GCN model
    model = ProperRGCN(
        hetero_data=data,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout']
    )
    
    # Initialize trainer
    trainer = RGCNTrainer(model, data, config)
    trainer.create_splits()
    
    # Train
    results = trainer.train()
    
    print("\\n" + "=" * 80)
    print("R-GCN TRAINING COMPLETED!")
    print("=" * 80)
    print(f"Best Validation AUC: {results['best_val_auc']:.4f}")
    print("Model saved as: best_rgcn_model.pt")
    
    # Extract and save embeddings
    if config['extract_embeddings']:
        print("\\n" + "=" * 50)
        print("EXTRACTING LEARNED EMBEDDINGS")
        print("=" * 50)
        
        # Load best model
        model.load_state_dict(torch.load('best_rgcn_model.pt'))
        model.eval()
        
        # Forward pass uses the full hetero_data (train+val+test edges).
        # Saved embeddings therefore leak held-out positives into representation
        # learning; downstream AUC is reconstruction, not unseen-link testing.
        with torch.no_grad():
            embeddings_dict = model.forward(return_embeddings=True)
        
        # Save embeddings
        embedding_stats = {}
        for node_type, embeddings in embeddings_dict.items():
            embedding_stats[node_type] = {
                'shape': embeddings.shape,
                'mean_norm': float(torch.norm(embeddings, dim=1).mean()),
                'std_norm': float(torch.norm(embeddings, dim=1).std())
            }
            print(f"  - {node_type}: {embeddings.shape} embeddings, avg norm: {embedding_stats[node_type]['mean_norm']:.3f}")
        
        # Save embeddings to file
        torch.save(embeddings_dict, 'nkb_rgcn_embeddings.pt')
        
        # Save embedding statistics
        with open('embedding_stats.json', 'w') as f:
            json.dump(embedding_stats, f, indent=2)
        
        print(f"\\n✓ Embeddings saved to: nkb_rgcn_embeddings.pt")
        print(f"✓ Statistics saved to: embedding_stats.json")
        
        # Analyze embedding quality
        print("\\n" + "=" * 50)
        print("EMBEDDING ANALYSIS")
        print("=" * 50)
        
        # Calculate embedding similarities within each node type
        for node_type in ['material', 'assay', 'result']:  # Focus on key entity types
            if node_type in embeddings_dict:
                emb = embeddings_dict[node_type]
                if emb.size(0) > 1:
                    # Compute pairwise cosine similarities
                    emb_norm = F.normalize(emb, p=2, dim=1)
                    similarities = torch.mm(emb_norm, emb_norm.t())
                    
                    # Remove diagonal (self-similarities)
                    mask = torch.eye(similarities.size(0), dtype=torch.bool)
                    off_diagonal = similarities[~mask]
                    
                    avg_sim = float(off_diagonal.mean())
                    std_sim = float(off_diagonal.std())
                    
                    print(f"  - {node_type}: avg similarity = {avg_sim:.3f} ± {std_sim:.3f}")
        
        # Cross-type similarity analysis
        print("\\nCross-type similarities:")
        key_types = ['material', 'assay', 'result', 'parameters']
        available_types = [t for t in key_types if t in embeddings_dict]
        
        for i, type1 in enumerate(available_types):
            for type2 in available_types[i+1:]:
                emb1 = F.normalize(embeddings_dict[type1], p=2, dim=1)
                emb2 = F.normalize(embeddings_dict[type2], p=2, dim=1)
                
                # Sample embeddings if too many
                if emb1.size(0) > 100:
                    idx1 = torch.randperm(emb1.size(0))[:100]
                    emb1 = emb1[idx1]
                if emb2.size(0) > 100:
                    idx2 = torch.randperm(emb2.size(0))[:100]
                    emb2 = emb2[idx2]
                
                cross_sim = torch.mm(emb1, emb2.t()).mean()
                print(f"  - {type1} ↔ {type2}: {float(cross_sim):.3f}")
        
        print("\\n✓ Embedding analysis completed!")
        
        # Create embedding visualization data
        print("\\nPreparing embedding visualization data...")
        
        # Sample embeddings for visualization
        vis_data = {}
        for node_type, embeddings in embeddings_dict.items():
            if embeddings.size(0) > 0:
                # Sample up to 500 nodes per type for visualization
                n_sample = min(500, embeddings.size(0))
                if n_sample < embeddings.size(0):
                    indices = torch.randperm(embeddings.size(0))[:n_sample]
                    sampled_emb = embeddings[indices]
                else:
                    sampled_emb = embeddings
                
                vis_data[node_type] = {
                    'embeddings': sampled_emb.cpu().numpy(),
                    'node_type': node_type,
                    'count': n_sample
                }
        
        # Save visualization data
        with open('embedding_visualization_data.pkl', 'wb') as f:
            pickle.dump(vis_data, f)
        
        print(f"✓ Visualization data saved to: embedding_visualization_data.pkl")
        print("  Use this for t-SNE, UMAP, or PCA visualization")
    
    print("\\n" + "=" * 80)
    print("FULL NKB R-GCN ANALYSIS COMPLETED!")
    print("=" * 80)
    print("Files created:")
    print("  - best_rgcn_model.pt: Trained R-GCN model")
    print("  - nkb_rgcn_embeddings.pt: Node embeddings for all types")
    print("  - embedding_stats.json: Embedding statistics")
    print("  - embedding_visualization_data.pkl: Data for visualization")
    print(f"\\nModel Performance:")
    print(f"  - Best Validation AUC: {results['best_val_auc']:.4f}")
    print(f"  - Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  - Hidden Dimensions: {config['hidden_dim']}")
    print(f"  - Network Depth: {config['num_layers']} layers")
    print(f"  - Relations Modeled: {model.num_relations}")

if __name__ == "__main__":
    main()
