import torch
import torch.nn as nn
from layers.hgnn import HGNNConv

class GraphEncoder(nn.Module):
    def __init__(self, n_in, n_h, num_layers, dropout, encoder_type="hgnn"):
        super(GraphEncoder, self).__init__()
        self.encoder_type = "hgnn"
        self.num_layers = num_layers
        self.dropout = nn.Dropout(p=dropout)

        self.input_proj = nn.Sequential(
            nn.Linear(n_in, n_h),
            nn.LayerNorm(n_h),
            nn.ELU(),
            nn.Dropout(dropout)
        )

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            conv = HGNNConv(n_h, n_h, drop_rate=dropout)

            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(n_h))

    def forward(self, seq, graph_struct, sparse, LP, struct_tokens=None):
        if seq.dim() == 3:
            x = seq.squeeze(0)
        else:
            x = seq

        if not hasattr(graph_struct, "v2e") or not hasattr(graph_struct, "e2v"):
            raise TypeError("HGNN encoder requires dhg.Hypergraph-like struct with v2e/e2v.")

        x = self.input_proj(x)

        for i in range(self.num_layers):
            token_i = None
            if self.encoder_type == "hgnn" and struct_tokens is not None:
                token_i = struct_tokens[i].to(x.device)
                x = x * (1 + torch.sigmoid(token_i))

            if self.encoder_type == "hgnn":
                h = self.convs[i](x, graph_struct, token=token_i)
            else:
                h = self.convs[i](x, graph_struct, sparse=sparse)

            x = x + h

            if LP:
                x = self.bns[i](x)

        return x.unsqueeze(dim=0)
