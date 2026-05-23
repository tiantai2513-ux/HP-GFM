import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from models.gcnlayers import GraphEncoder
from sklearn.decomposition import PCA

def pca_compression(seq, k):
    pca = PCA(n_components=k)
    return pca.fit_transform(seq)


class textprompt(nn.Module):
    def __init__(self, hid_units, type):
        super(textprompt, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, hid_units), requires_grad=True)
        self.prompttype = type
        nn.init.xavier_uniform_(self.weight)

    def forward(self, graph_embedding):
        if self.prompttype == 'mul':
            return self.weight * graph_embedding
        return graph_embedding

class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq, msk=None):
        if msk is None:
            if seq.dim() == 3:
                return torch.mean(seq, 1)
            else:
                return torch.mean(seq, 0).unsqueeze(0)
        else:
            if seq.dim() == 3:
                return torch.mean(seq, 1)
            return torch.mean(seq, 0).unsqueeze(0)

class PrePrompt(nn.Module):
    def __init__(
        self,
        n_in,             
        n_h,              
        sample,           
        num_layers_num,  
        p,                
        type,            
        num_sources=4,   
        encoder_type='hgnn',
        temperature=0.2,   
        noise_std=0.1,    
        contrast_batch_size=2048, 
        lambda_struct=0.0, 
        lambda_token=0.0, 
        token_margin=0.3, 
    ):
        super(PrePrompt, self).__init__()
        self.encoder_type = "hgnn"
        self.num_sources = num_sources
        self.temperature = temperature
        self.noise_std = noise_std
        self.contrast_batch_size = contrast_batch_size
        self.lambda_struct = lambda_struct
        self.lambda_token = lambda_token
        self.token_margin = token_margin

        self.gcn = GraphEncoder(n_in, n_h, num_layers_num, p, encoder_type=encoder_type)
        self.read = AvgReadout()

        self.pre_texts = nn.ModuleList([textprompt(n_in, type) for _ in range(num_sources)])

        self.proj_head = nn.Sequential(
            nn.Linear(n_h, n_h),
            nn.ELU(),
            nn.Linear(n_h, n_h)
        )

        self.decoder = nn.Sequential(
            nn.Linear(n_h, n_h),
            nn.ELU(),
            nn.Linear(n_h, n_h),
        )

        self.negative_sample = None
        self.lp = None

    def get_contrastive_loss(self, z1, z2, temperature=None):
        if temperature is None:
            temperature = self.temperature

        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        logits_12 = torch.mm(z1, z2.t()) / temperature
        labels = torch.arange(z1.size(0), device=z1.device)

        loss_12 = F.cross_entropy(logits_12, labels)
        loss_21 = F.cross_entropy(logits_12.t(), labels)
        return 0.5 * (loss_12 + loss_21)

    def _struct_aggregate(self, h, struct, sparse):
        if hasattr(struct, "v2e") and hasattr(struct, "e2v"):
            if hasattr(struct, "device") and struct.device != h.device:
                struct = struct.to(h.device)
            y_e = struct.v2e(h, aggr="mean")
            return struct.e2v(y_e, aggr="mean")

        if sparse:
            if struct.is_sparse:
                return torch.sparse.mm(struct, h)
        return h

    def dropout_hyperedges(self, struct, drop_rate=0.3):
        if drop_rate <= 0:
            return struct

        if hasattr(struct, "drop_hyperedges"):
            struct_aug = struct.drop_hyperedges(drop_rate)
            if hasattr(struct, "device") and hasattr(struct_aug, "to") and struct_aug.device != struct.device:
                struct_aug = struct_aug.to(struct.device)
            return struct_aug

        if isinstance(struct, torch.Tensor) and struct.is_sparse:
            struct = struct.coalesce()
            nnz = struct._values().numel()
            if nnz == 0:
                return struct
            keep = torch.rand(nnz, device=struct.device) > drop_rate
            if keep.sum().item() == 0:
                keep[torch.randint(0, nnz, (1,), device=struct.device)] = True
            idx = struct._indices()[:, keep]
            val = struct._values()[keep]
            return torch.sparse_coo_tensor(idx, val, struct.shape, device=struct.device).coalesce()

        if isinstance(struct, torch.Tensor) and struct.dim() == 2:
            mask = (torch.rand_like(struct) > drop_rate).to(struct.dtype)
            return struct * mask

        return struct

    def _reconstruction_loss(self, h, struct, sparse):
        num_nodes = h.size(0)
        if num_nodes < 2:
            return h.sum() * 0.0

        h_dec = self.decoder(h)

        n_samples = min(4096, num_nodes * 2)
        device = h.device

        pos_u = None
        pos_v = None

        if hasattr(struct, "e"):
            try:
                hyperedges = struct.e[0]
                if len(hyperedges) > 0:
                    u_list = []
                    v_list = []
                    tries = 0
                    while len(u_list) < n_samples and tries < n_samples * 20:
                        he = hyperedges[int(torch.randint(0, len(hyperedges), (1,)).item())]
                        if len(he) >= 2:
                            a, b = torch.randperm(len(he))[:2].tolist()
                            u = int(he[a])
                            v = int(he[b])
                            if u != v:
                                u_list.append(u)
                                v_list.append(v)
                        tries += 1
                    if len(u_list) > 0:
                        pos_u = torch.tensor(u_list, device=device, dtype=torch.long)
                        pos_v = torch.tensor(v_list, device=device, dtype=torch.long)
            except Exception:
                pos_u = None
                pos_v = None

        if pos_u is None and isinstance(struct, torch.Tensor) and struct.is_sparse:
            struct = struct.coalesce()
            nnz = struct._values().numel()
            if nnz > 0:
                pick = torch.randint(0, nnz, (min(n_samples, nnz),), device=struct.device)
                ij = struct._indices()[:, pick].to(device)
                pos_u = ij[0]
                pos_v = ij[1]

        if pos_u is None or pos_u.numel() == 0:
            return h.sum() * 0.0

        n_pos = pos_u.numel()
        neg_u = torch.randint(0, num_nodes, (n_pos,), device=device)
        neg_v = torch.randint(0, num_nodes, (n_pos,), device=device)

        pos_logits = (h_dec[pos_u] * h_dec[pos_v]).sum(dim=-1)
        neg_logits = (h_dec[neg_u] * h_dec[neg_v]).sum(dim=-1)

        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat(
            [
                torch.ones_like(pos_logits, device=device),
                torch.zeros_like(neg_logits, device=device),
            ],
            dim=0,
        )
        return F.binary_cross_entropy_with_logits(logits, labels)

    def _token_diversity_loss(self):
        if self.lambda_token <= 0 or self.num_sources <= 1:
            return None

        losses = []

        pre_w = torch.stack([m.weight.squeeze(0) for m in self.pre_texts], dim=0)
        pre_w = F.normalize(pre_w, dim=1)
        gram = torch.mm(pre_w, pre_w.t())
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        losses.append((gram - eye).pow(2).mean())

        if self.struct_tokens is not None:
            tok = self.struct_tokens.mean(dim=1)
            tok = F.normalize(tok, dim=1)
            gram_t = torch.mm(tok, tok.t())
            eye_t = torch.eye(gram_t.size(0), device=gram_t.device, dtype=gram_t.dtype)
            losses.append((gram_t - eye_t).pow(2).mean())

        return sum(losses) / len(losses)

    def forward(self, seq_list, graph_struct_list, sparse):
        n_used = min(len(seq_list), len(graph_struct_list), self.num_sources)
        total_loss = 0

        batch_size = self.contrast_batch_size

        for idx in range(n_used):
            x_raw = seq_list[idx].squeeze(0) if seq_list[idx].dim() == 3 else seq_list[idx]
            x_raw = self.pre_texts[idx](x_raw)

            struct = graph_struct_list[idx]
            s_tok = self.struct_tokens[idx] if self.struct_tokens is not None else None

            h1 = self.gcn(x_raw, struct, sparse, LP=True, struct_tokens=s_tok).squeeze(0)
  
            h_hyper_expanded = None
            if hasattr(struct, "v2e") and hasattr(struct, "e2v"):
                if hasattr(struct, "device") and struct.device != h1.device:
                    struct = struct.to(h1.device)
                h_hyper = struct.v2e(h1, aggr="mean")
                h_hyper_expanded = struct.e2v(h_hyper, aggr="mean")

            noise = torch.randn_like(x_raw) * self.noise_std
            x_aug = x_raw + noise
            # 2. 结构 Dropout
            struct_aug = self.dropout_hyperedges(struct, drop_rate=0.3)
            h2 = self.gcn(x_aug, struct_aug, sparse, LP=True, struct_tokens=s_tok).squeeze(0)

            if h1.size(0) > batch_size:
                perm = torch.randperm(h1.size(0), device=h1.device)[:batch_size]
                h1_b = h1[perm]
                h2_b = h2[perm]
            else:
                h1_b = h1

            z1 = self.proj_head(h1_b)
            z2 = self.proj_head(h2_b)

            loss_node = self.get_contrastive_loss(z1, z2)
            loss = loss_node

            if h_hyper_expanded is not None:
                if h1.size(0) > batch_size:
                    ctx_b = h_hyper_expanded[perm]
                else:
                    ctx_b = h_hyper_expanded
                z_ctx = self.proj_head(ctx_b)
                loss_struct_context = self.get_contrastive_loss(z1, z_ctx)
                loss = loss + 0.1 * loss_struct_context

            if self.lambda_struct > 0:
                ctx1 = self._struct_aggregate(h1, struct, sparse)
                ctx2 = self._struct_aggregate(h2, struct, sparse)
                if h1.size(0) > batch_size:
                    ctx1_b = ctx1[perm]
                    ctx2_b = ctx2[perm]
                else:
                    ctx1_b = ctx1
                    ctx2_b = ctx2

                c1 = self.proj_head(ctx1_b)
                c2 = self.proj_head(ctx2_b)
                loss_struct = 0.5 * (self.get_contrastive_loss(z1, c2) + self.get_contrastive_loss(z2, c1))
                loss = loss + self.lambda_struct * loss_struct

            loss_rec = self._reconstruction_loss(h1, struct, sparse)
            loss = loss + 0.1 * loss_rec

            total_loss += loss

        total_loss = total_loss / n_used

        if self.num_sources > 1:
            p = torch.cat([m.weight for m in self.pre_texts], dim=0)
            gram = torch.mm(p, p.t())
            eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
            loss_ortho = torch.norm(gram - eye, p="fro")
            total_loss = total_loss + 0.1 * loss_ortho
        return total_loss

    def embed(self, seq, graph_struct, sparse, msk, LP, source_weights=None):
        struct_tok = None
        if self.struct_tokens is not None and self.encoder_type == "hgnn":
            if source_weights is None:
                struct_tok = self.struct_tokens.mean(dim=0)
            else:
                w = source_weights.to(self.struct_tokens.device).view(-1, 1, 1)
                struct_tok = torch.sum(w * self.struct_tokens, dim=0)

        x = seq
        if hasattr(self, "pre_texts") and self.pre_texts is not None and len(self.pre_texts) > 0:
            weights = torch.stack([m.weight.squeeze(0) for m in self.pre_texts], dim=0)
            if source_weights is None:
                pre = weights.mean(dim=0, keepdim=True)
            else:
                w = source_weights.to(weights.device).view(-1, 1)
                pre = torch.sum(w * weights, dim=0, keepdim=True)

            prompt_type = self.pre_texts[0].prompttype
            if prompt_type == "add":
                x = x + pre
            elif prompt_type == "mul":
                x = x * pre
        h_1 = self.gcn(x, graph_struct, sparse, LP, struct_tokens=struct_tok)
        c = self.read(h_1, msk)
        return h_1.detach(), c.detach()