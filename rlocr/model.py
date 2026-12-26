"""GAT actor-critic (from the notebook, unchanged)."""
import torch, torch.nn as nn, torch.nn.functional as F
from .core import CFG, NODE_FEATURES

# ---------------------------------------------------------------------------
# GAT actor-critic
# ---------------------------------------------------------------------------
class GATLayer(nn.Module):
    # Multi-head graph attention (Velickovic et al.), dense version for small padded graphs.
    def __init__(self, din, dout, heads):
        super().__init__()
        self.h, self.d = heads, dout
        self.W = nn.Linear(din, heads * dout, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, 1, heads, dout)); self.a_dst = nn.Parameter(torch.empty(1, 1, heads, dout))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
    def forward(self, x, adj):                                   # x: B,N,din   adj: B,N,N (bool)
        B, N, _ = x.shape
        Wx = self.W(x).view(B, N, self.h, self.d)
        es = (Wx * self.a_src).sum(-1); ed = (Wx * self.a_dst).sum(-1)       # B,N,H
        e = F.leaky_relu(es.unsqueeze(2) + ed.unsqueeze(1), 0.2)               # B,N(i),N(j),H
        e = e.masked_fill(~adj.unsqueeze(-1), -1e9)
        att = torch.softmax(e, dim=2)
        return torch.einsum("bijh,bjhd->bihd", att, Wx).reshape(B, N, self.h * self.d)

class ActorCritic(nn.Module):
    def __init__(self, fin=NODE_FEATURES, hid=CFG["hid"], heads=CFG["heads"], n_act=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(fin, hid), nn.ELU())
        self.g1, self.g2 = GATLayer(hid, hid // heads, heads), GATLayer(hid, hid // heads, heads)
        self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.actor = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU(), nn.Linear(hid, n_act))
        self.critic = nn.Sequential(nn.Linear(2 * hid, hid), nn.ELU(), nn.Linear(hid, 1))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01); nn.init.zeros_(self.actor[-1].bias)
    def forward(self, feats, adj, nmask, amask):
        B, N, _ = feats.shape
        h = self.inp(feats)
        h = h + F.elu(self.g1(self.n1(h), adj))
        h = h + F.elu(self.g2(self.n2(h), adj))
        m = nmask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~nmask.unsqueeze(-1), -1e9).max(1).values
        logits = self.actor(torch.cat([h, mean.unsqueeze(1).expand(-1, N, -1)], -1)).reshape(B, N * 4)
        logits = logits.masked_fill(~amask, -1e9)
        value = self.critic(torch.cat([mean, mx], -1)).squeeze(-1)
        return logits, value

