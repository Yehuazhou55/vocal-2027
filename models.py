"""ProFuse: availability-aware multi-source fusion for learner profiling.

Each source has its own encoder that maps raw evidence to a d-dimensional token:
  S1 profile/context vector       -> MLP
  S2 weekly activity sequence     -> GRU + temporal attention pooling
  S3 set of assessment items      -> item MLP + masked attention pooling (order free)
The tokens (plus a learned source-type embedding) interact through one
self-attention layer restricted to the sources a learner actually has, and are
pooled by a learned reliability gate alpha (softmax over available sources only).
The pooled vector z is the learner profile; two heads read it out:
  * ordinal competency level (4 classes), * continuous competency score.

Variants used in the ablation are switched by flags rather than separate classes,
so every variant shares the same encoders, optimiser and training loop.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, h, o, p):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p),
                         nn.Linear(h, o))


class AttnPool(nn.Module):
    """Masked additive attention pooling over a set or sequence."""

    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, h, mask):                      # h (B,L,d), mask (B,L) bool
        s = self.score(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(s, -1) * mask.any(-1, keepdim=True)
        return (w.unsqueeze(-1) * h).sum(1), w


class SeqEncoder(nn.Module):
    def __init__(self, c_in, d, p):
        super().__init__()
        self.proj = nn.Linear(c_in, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.pool = AttnPool(d)
        self.out = nn.Sequential(nn.Dropout(p), nn.Linear(2 * d, d))

    def forward(self, x):
        h, last = self.gru(F.gelu(self.proj(x)))
        mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        pooled, w = self.pool(h, mask)
        return self.out(torch.cat([pooled, last[-1]], -1)), w


class SetEncoder(nn.Module):
    def __init__(self, f_in, d, p):
        super().__init__()
        self.item = mlp(f_in, d, d, p)
        self.pool = AttnPool(d)

    def forward(self, x, mask):
        pooled, w = self.pool(F.gelu(self.item(x)), mask)
        return pooled, w


class ProFuse(nn.Module):
    """fusion in {'attn' (default), 'mean', 'concat'}; xattn toggles the
    cross-source self-attention layer; sources selects which sources exist."""

    def __init__(self, d_s1, c_seq, f_item, n_classes=4, d=64, p=0.2,
                 fusion="attn", xattn=True, sources=(0, 1, 2), mtl=True, heads=4,
                 ordinal=False):
        super().__init__()
        self.fusion, self.xattn, self.mtl, self.ordinal = fusion, xattn, mtl, ordinal
        self.sources = list(sources)
        self.enc1 = mlp(d_s1, 128, d, p)
        self.enc2 = SeqEncoder(c_seq, d, p)
        self.enc3 = SetEncoder(f_item, d, p)
        self.type_emb = nn.Parameter(torch.randn(3, d) * 0.02)
        self.null = nn.Parameter(torch.zeros(d))       # used when no source is present
        if xattn:
            self.inter = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True,
                                                    norm_first=True)
        self.gate = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        zd = 3 * d if fusion == "concat" else d
        if ordinal:   # CORAL: one shared score and K-1 ordered thresholds
            self.cls = mlp(zd, d, 1, p)
            self.ord_bias = nn.Parameter(torch.linspace(1.0, -1.0, n_classes - 1))
        else:
            self.cls = mlp(zd, d, n_classes, p)
        self.reg = mlp(zd, d, 1, p)

    def forward(self, s1, seq, items, item_mask, avail):
        avail = avail.clone()
        drop = [s for s in range(3) if s not in self.sources]
        avail[:, drop] = False
        h1 = self.enc1(s1)
        h2, w_time = self.enc2(seq)
        h3, w_item = self.enc3(items, item_mask)
        tok = torch.stack([h1, h2, h3], 1) + self.type_emb       # (B,3,d)
        tok = tok * avail.unsqueeze(-1)
        none = ~avail.any(1)
        if self.xattn:
            pad = ~avail
            pad[none] = False                       # avoid all-masked rows (NaN)
            tok = self.inter(tok, src_key_padding_mask=pad) * avail.unsqueeze(-1)
        if self.fusion == "concat":
            z = tok.flatten(1)
            alpha = avail.float() / avail.float().sum(1, keepdim=True).clamp(min=1)
        else:
            if self.fusion == "attn":
                s = self.gate(tok).squeeze(-1).masked_fill(~avail, -1e9)
                alpha = torch.softmax(s, -1) * (~none).unsqueeze(-1)
            else:
                alpha = avail.float() / avail.float().sum(1, keepdim=True).clamp(min=1)
            z = (alpha.unsqueeze(-1) * tok).sum(1)
            z = torch.where(none.unsqueeze(-1), self.null.expand_as(z), z)
        score = torch.sigmoid(self.reg(z).squeeze(-1))
        out = {"score": score, "z": z, "alpha": alpha, "w_time": w_time, "w_item": w_item}
        if self.ordinal:
            ord_logits = self.cls(z) + self.ord_bias            # (B, K-1): logit P(y > k)
            gt = torch.sigmoid(ord_logits)
            ones = torch.ones_like(gt[:, :1])
            cum = torch.cat([ones, gt, torch.zeros_like(ones)], 1)
            prob = (cum[:, :-1] - cum[:, 1:]).clamp(min=1e-6)
            prob = prob / prob.sum(1, keepdim=True)
            out["ord_logits"] = ord_logits
            out["logits"] = torch.log(prob)                     # softmax(logits) == prob
        else:
            out["logits"] = self.cls(z)
        return out


class TabMLP(nn.Module):
    """Early-fusion baseline: one MLP over the concatenated aggregate features."""

    def __init__(self, d_in, n_classes=4, h=128, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(h, h), nn.LayerNorm(h),
                                 nn.GELU(), nn.Dropout(p), nn.Linear(h, n_classes))

    def forward(self, x):
        return self.net(x)
