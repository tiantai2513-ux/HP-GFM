import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from torch_scatter import scatter
import numpy as np
from models.zen_official import degree_norms, RSIs, propagation

class GatedStructureAdapter(nn.Module):
    def __init__(self, in_dim, dropout=0.2):
        super(GatedStructureAdapter, self).__init__()
        
        self.transform = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.LayerNorm(in_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim)
        )
        
        self.hyper_gate = nn.Sequential(
            nn.Linear(in_dim * 3, 32),
            nn.ELU(),
            nn.Linear(32, 3),
            nn.Softmax(dim=-1),
        )
        
        self.bias = nn.Parameter(torch.zeros(1, in_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.transform[0].weight, gain=0.01)
        nn.init.zeros_(self.transform[-1].weight)
        nn.init.zeros_(self.bias)
        for m in self.hyper_gate.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.hyper_gate[2].weight)

    def forward(self, x, adj, sparse, edge_weights=None):
        h_self = x + self.transform(x)
        
        z1, z2 = None, None
        
        if hasattr(adj, "v2e") and hasattr(adj, "e"): 
            try:
                if hasattr(adj, "v2e_src") and hasattr(adj, "v2e_dst"):
                     H_indices = torch.stack([adj.v2e_src, adj.v2e_dst], dim=0)
                elif hasattr(adj, "H") and adj.H.is_sparse:
                     H_indices = adj.H._indices()
                else:
                     v2e = adj.v2e_mat
                     if v2e.is_sparse:
                         indices = v2e._indices()
                         H_indices = torch.stack([indices[1], indices[0]], dim=0)
                     else:
                         raise ValueError("Dense v2e not supported for ZEN")

                Dv, Dv_1, De_1 = degree_norms(H_indices)
                RSI_1, RSI_2 = RSIs(H_indices, Dv_1, De_1)
    
                Z1_in = Dv * h_self
                AX = propagation(H_indices, Z1_in, De_1, RSI_1)
                z1 = Dv * AX 
                
                Z2_in = Dv_1 * AX
                AAX = propagation(H_indices, Z2_in, De_1, RSI_1)
                AAX = AAX - RSI_2 * Z1_in
                z2 = Dv * AAX 
                
            except Exception as e:
                z1, z2 = None, None

        if z1 is None or z2 is None:
            if sparse:
                if hasattr(adj, "v2e"): 
                    h_e = adj.v2e(h_self, aggr="mean")
                    if edge_weights is not None:
                        if edge_weights.dim() != 1:
                            edge_weights = edge_weights.view(-1)
                        h_e = h_e * edge_weights.to(h_e.device).unsqueeze(1)
                    h_neigh = adj.e2v(h_e, aggr="mean")
                else: 
                    if edge_weights is not None and isinstance(adj, torch.Tensor) and adj.is_sparse:
                        adj = adj.coalesce()
                        vals = adj._values()
                        w = edge_weights.to(vals.device)
                        if w.dim() != 1:
                            w = w.view(-1)
                        if w.numel() != vals.numel():
                            raise ValueError(f"edge_weights numel={w.numel()} must match adj nnz={vals.numel()}")
                        adj_w = torch.sparse_coo_tensor(adj._indices(), vals * w, adj.shape, device=adj.device).coalesce()
                        h_neigh = torch.spmm(adj_w, h_self)
                    else:
                        h_neigh = torch.spmm(adj, h_self)
            else:
                if edge_weights is not None:
                    h_neigh = torch.mm(adj * edge_weights, h_self)
                else:
                    h_neigh = torch.mm(adj, h_self)
            
            z1 = h_neigh
            z2 = h_neigh

        combined = torch.cat([h_self, z1, z2], dim=-1)
        weights = self.hyper_gate(combined) # (N, 3)
        
        out = weights[:, 0:1] * h_self + weights[:, 1:2] * z1 + weights[:, 2:3] * z2
        return out + self.bias

class PrototypeRectifier(nn.Module):
    def __init__(self, dim):
        super(PrototypeRectifier, self).__init__()
        self.decision_net = nn.Sequential(
            nn.Linear(dim * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, h_support, h_mean, h_var):
        combined = torch.cat([h_support, h_mean, h_var], dim=-1)
        alpha = self.decision_net(combined)
        return alpha

class downprompt(nn.Module):
    def __init__(self, token_weights, pretoken_weights, ft_in, nb_classes, type, feature_dim):
        super(downprompt, self).__init__()
        
        self.align = nn.Linear(feature_dim, feature_dim)
        self.adapter = GatedStructureAdapter(feature_dim)
        self.prompt_type = type
        
        with torch.no_grad():
            nn.init.eye_(self.align.weight)
            nn.init.zeros_(self.align.bias)
        
        self.rectifier = PrototypeRectifier(ft_in)
        
        self.nb_classes = nb_classes
        self.ft_in = ft_in 
        self.prototypes = nn.Parameter(torch.zeros(nb_classes, ft_in), requires_grad=True)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(10)) 
        self.struct_tokens = None
        if token_weights is not None and isinstance(token_weights, torch.Tensor) and token_weights.numel() > 0:
            if token_weights.dim() == 2:
                self.struct_tokens = nn.Parameter(token_weights.clone(), requires_grad=True)
            elif token_weights.dim() == 3:
                self.struct_tokens = nn.Parameter(token_weights.mean(dim=0).clone(), requires_grad=True)

    def get_embeds(
        self,
        features,
        adj,
        sparse,
        gcn,
        he_weights=None,
        return_decoupled=False,
        edge_weights=None,
    ):
        if he_weights is None and edge_weights is not None:
            he_weights = edge_weights

        x_raw = self.align(features)
        x_adapted = self.adapter(x_raw, adj, sparse, edge_weights=he_weights)
        struct_tokens = self.struct_tokens.to(x_adapted.device) if self.struct_tokens is not None else None

        h_gnn = gcn(x_adapted, adj, sparse, None, struct_tokens=struct_tokens)
        if h_gnn.dim() == 3 and h_gnn.size(0) == 1:
            h_gnn = h_gnn.squeeze(0)

        h_mlp = gcn.input_proj(x_raw)

        if return_decoupled:
            return h_gnn, h_mlp

        return h_gnn

    def calibrate_topk(self, embeds, idx_train, y_train, adj_csr, k=5, alpha=0.5):
        unique_labels = torch.unique(y_train)
        calibrated_protos = self.prototypes.clone()
        
        for c in unique_labels:
            proto_c = calibrated_protos[c].unsqueeze(0) # [1, D]

            c_mask = (y_train == c)
            if c_mask.sum() == 0: continue
            s_indices = idx_train[c_mask].cpu().numpy()

            candidate_indices = []
            for s_idx in s_indices:
                start, end = adj_csr.indptr[s_idx], adj_csr.indptr[s_idx+1]
                neighbors = adj_csr.indices[start:end]
                if len(neighbors) > 0:
                    candidate_indices.extend(neighbors.tolist())
            
            candidate_indices = list(set(candidate_indices))
            if len(candidate_indices) == 0: continue
  
            neigh_feats = embeds[candidate_indices]
            
            sims = F.cosine_similarity(neigh_feats, proto_c, dim=1)

            curr_k = min(k, len(candidate_indices))
            topk_vals, topk_idx = torch.topk(sims, curr_k)

            weights = F.softmax(topk_vals, dim=0).unsqueeze(1)
            topk_feats = neigh_feats[topk_idx] 
            
            p_neigh = torch.sum(topk_feats * weights, dim=0)

            calibrated_protos[c] = alpha * calibrated_protos[c] + (1 - alpha) * p_neigh
            
        return calibrated_protos

    def forward(
        self,
        features,
        adj,
        sparse,
        gcn,
        idx,
        pre_embeds,
        labels=None,
        train=0,
        edge_weights=None,
        he_weights=None,
        return_decoupled=False,
    ):
       
        embeds = self.get_embeds(
            features,
            adj,
            sparse,
            gcn,
            he_weights=he_weights,
            edge_weights=edge_weights,
            return_decoupled=return_decoupled,
        )
        if return_decoupled:
            embeds = embeds[0]
        if isinstance(idx, list): idx = torch.tensor(idx, device=features.device)
        target_embeds = embeds[idx]

        if train == 1:
            current_protos = torch_scatter.scatter(src=target_embeds, index=labels, dim=0, reduce='mean')
            unique_labels = torch.unique(labels)
            with torch.no_grad():
                new_values = 0.9 * self.prototypes[unique_labels] + 0.1 * current_protos[unique_labels]
   
        target_norm = F.normalize(target_embeds, p=2, dim=1)
        proto_norm = F.normalize(self.prototypes, p=2, dim=1)
        logits = torch.mm(target_norm, proto_norm.t())
        
        return logits * self.logit_scale.exp()
