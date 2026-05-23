import dhg
import torch
import torch.nn as nn
import torch.nn.functional as F

class HGNNConv(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            bias: bool = True,
            drop_rate: float = 0.5,
    ):
        super().__init__()
        self.drop = nn.Dropout(drop_rate)
        self.theta = nn.Linear(in_channels, out_channels, bias=bias)
        self.act = nn.ELU()

    def forward(self, X, hg, token=None):
        if hasattr(hg, "device") and hg.device != X.device:
            hg = hg.to(X.device)

        X = self.theta(X)

        Y_e = hg.v2e(X, aggr="mean")
 
        X_out = hg.e2v(Y_e, aggr="mean")

        if token is not None:
            X_out = X_out * (1 + token.unsqueeze(0))

        return self.act(self.drop(X_out))