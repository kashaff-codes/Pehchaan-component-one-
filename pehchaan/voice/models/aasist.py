"""AASIST (Jung et al., ICASSP 2022) and the XLS-R + AASIST back end (Tak et al., Odyssey 2022).

Re-implemented from the paper and the official design (github.com/clovaai/aasist, MIT):
fixed sinc filter bank -> residual encoder -> spectral and temporal graph attention ->
heterogeneous stacking graph attention with a master node -> 2-class head.
Output: one logit per clip (positive = synthetic).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1)); nn.init.xavier_normal_(self.att_weight)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x):
        x = self.drop(x)
        n = x.size(1)
        pair = x.unsqueeze(2).expand(-1, -1, n, -1) * x.unsqueeze(1).expand(-1, n, -1, -1)
        att = torch.matmul(torch.tanh(self.att_proj(pair)), self.att_weight) / self.temp
        att = F.softmax(att, dim=-2).squeeze(-1)
        x = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        return self.act(x)


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous graph attention over temporal + spectral nodes, with a master node."""

    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.w11, self.w22, self.w12, self.wM = (nn.Parameter(torch.empty(out_dim, 1)) for _ in range(4))
        for w in (self.w11, self.w22, self.w12, self.wM):
            nn.init.xavier_normal_(w)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.drop = nn.Dropout(0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = x.mean(dim=1, keepdim=True)
        x = self.drop(x)
        n = x.size(1)
        pair = torch.tanh(self.att_proj(x.unsqueeze(2).expand(-1, -1, n, -1) * x.unsqueeze(1).expand(-1, n, -1, -1)))
        board = torch.zeros(pair.shape[:3] + (1,), device=x.device, dtype=pair.dtype)
        board[:, :n1, :n1] = torch.matmul(pair[:, :n1, :n1], self.w11)
        board[:, n1:, n1:] = torch.matmul(pair[:, n1:, n1:], self.w22)
        board[:, :n1, n1:] = torch.matmul(pair[:, :n1, n1:], self.w12)
        board[:, n1:, :n1] = torch.matmul(pair[:, n1:, :n1], self.w12)
        att = F.softmax(board / self.temp, dim=-2).squeeze(-1)
        # master node update
        attM = torch.matmul(torch.tanh(self.att_projM(x * master)), self.wM) / self.temp
        attM = F.softmax(attM, dim=-2).squeeze(-1).unsqueeze(1)
        master = self.proj_with_attM(torch.matmul(attM, x)) + self.proj_without_attM(master)
        x = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        x = self.act(self.bn(x.transpose(1, 2)).transpose(1, 2))
        return x[:, :n1], x[:, n1:], master


class GraphPool(nn.Module):
    def __init__(self, k, in_dim, p):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()

    def forward(self, h):
        scores = torch.sigmoid(self.proj(self.drop(h)))
        n = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n, dim=1)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, h.size(2)))


class SincConv(nn.Module):
    """Fixed mel-spaced sinc band-pass filters (as in AASIST), with optional band masking."""

    def __init__(self, out_channels=70, kernel_size=128, sample_rate=16000):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels, self.k = out_channels, kernel_size
        to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
        to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
        f = int(sample_rate / 2) * np.linspace(0, 1, 257)
        fmel = to_mel(f)
        edges = to_hz(np.linspace(fmel.min(), fmel.max(), out_channels + 1))
        t = np.arange(-(kernel_size - 1) / 2, (kernel_size - 1) / 2 + 1)
        bp = np.zeros((out_channels, kernel_size))
        for i in range(out_channels):
            lo, hi = edges[i], edges[i + 1]
            ideal = (2 * hi / sample_rate) * np.sinc(2 * hi * t / sample_rate) - (2 * lo / sample_rate) * np.sinc(2 * lo * t / sample_rate)
            bp[i] = np.hamming(kernel_size) * ideal
        self.register_buffer("band_pass", torch.tensor(bp, dtype=torch.float32))

    def forward(self, x, mask=False):
        filt = self.band_pass
        if mask:
            filt = filt.clone()
            a = int(np.random.uniform(0, 20))
            a0 = np.random.randint(0, self.out_channels - a)
            filt[a0:a0 + a] = 0
        return F.conv1d(x, filt.view(self.out_channels, 1, self.k).to(x.dtype))


class ResidualBlock(nn.Module):
    def __init__(self, nb_filts, first=False, pool=(1, 3)):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1))
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1))
        self.down = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(1, 3), padding=(0, 1)) if nb_filts[0] != nb_filts[1] else None
        self.mp = nn.MaxPool2d(pool) if pool != (1, 1) else nn.Identity()

    def forward(self, x):
        identity = x
        out = x if self.first else self.selu(self.bn1(x))
        out = self.conv1(out)
        out = self.conv2(self.selu(self.bn2(out)))
        if self.down is not None:
            identity = self.down(identity)
        return self.mp(out + identity)


class GraphBackend(nn.Module):
    """Spectral/temporal GAT + HS-GAL + readout, shared by AASIST and XLS-R+AASIST."""

    def __init__(self, n_spec, c=64, gat_dims=(64, 32), pool_ratios=(0.5, 0.7, 0.5, 0.5), temps=(2.0, 2.0, 100.0, 100.0)):
        super().__init__()
        g0, g1 = gat_dims
        self.pos_S = nn.Parameter(torch.randn(1, n_spec, c))
        self.master1 = nn.Parameter(torch.randn(1, 1, g0))
        self.master2 = nn.Parameter(torch.randn(1, 1, g0))
        self.gat_S = GraphAttentionLayer(c, g0, temps[0])
        self.gat_T = GraphAttentionLayer(c, g0, temps[1])
        self.st11 = HtrgGraphAttentionLayer(g0, g1, temps[2])
        self.st12 = HtrgGraphAttentionLayer(g1, g1, temps[2])
        self.st21 = HtrgGraphAttentionLayer(g0, g1, temps[2])
        self.st22 = HtrgGraphAttentionLayer(g1, g1, temps[2])
        self.pool_S = GraphPool(pool_ratios[0], g0, 0.3)
        self.pool_T = GraphPool(pool_ratios[1], g0, 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], g1, 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], g1, 0.3)
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.out = nn.Linear(5 * g1, 1)

    def forward(self, e):  # e: (B, C, F, T)
        e_S, _ = torch.max(torch.abs(e), dim=3)
        out_S = self.pool_S(self.gat_S(e_S.transpose(1, 2) + self.pos_S))
        e_T, _ = torch.max(torch.abs(e), dim=2)
        out_T = self.pool_T(self.gat_T(e_T.transpose(1, 2)))

        def branch(st_a, st_b, pS, pT, master):
            t, s, m = st_a(out_T, out_S, master=master)
            s, t = pS(s), pT(t)
            ta, sa, ma = st_b(t, s, master=m)
            return t + ta, s + sa, m + ma

        T1, S1, M1 = branch(self.st11, self.st12, self.pool_hS1, self.pool_hT1, self.master1)
        T2, S2, M2 = branch(self.st21, self.st22, self.pool_hS2, self.pool_hT2, self.master2)
        T = torch.max(self.drop_way(T1), self.drop_way(T2))
        S = torch.max(self.drop_way(S1), self.drop_way(S2))
        M = torch.max(self.drop_way(M1), self.drop_way(M2))
        h = torch.cat([torch.abs(T).max(dim=1)[0], T.mean(dim=1), torch.abs(S).max(dim=1)[0], S.mean(dim=1),
                       M.squeeze(1)], dim=1)
        return self.out(self.drop(h)).squeeze(-1)


def _encoder(filts, n_time_pools=6):
    """6 residual blocks; the first n_time_pools of them max-pool time by 3.
    Raw-waveform AASIST pools all 6 (~21k -> 29 frames); XLS-R features (~67 frames after the
    first 3x3 pool) pool only once, leaving 22 temporal nodes for the graph."""
    specs = [(filts[0], True), (filts[1], False), (filts[2], False), (filts[3], False), (filts[3], False), (filts[3], False)]
    return nn.Sequential(*[ResidualBlock(f, first=fi, pool=(1, 3) if i < n_time_pools else (1, 1))
                           for i, (f, fi) in enumerate(specs)])


class AASIST(nn.Module):
    def __init__(self, n_samples=64000):
        super().__init__()
        self.sinc = SincConv(70, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = _encoder([[1, 32], [32, 32], [32, 64], [64, 64]])
        with torch.no_grad():
            n_spec = self._front(torch.zeros(1, n_samples)).shape[2]
        self.backend = GraphBackend(n_spec)

    def _front(self, x, mask=False):
        x = self.sinc(x.unsqueeze(1), mask=mask).unsqueeze(1)
        x = self.selu(self.first_bn(F.max_pool2d(torch.abs(x), (3, 3))))
        return self.encoder(x)

    def forward(self, x):
        return self.backend(self._front(x, mask=self.training))


class XLSRAASIST(nn.Module):
    """XLS-R (wav2vec 2.0, multilingual) front end + AASIST graph back end.

    With freeze_frontend=True the SSL model is frozen and a learnable softmax-weighted sum of its
    hidden layers feeds the back end (fits an 8 GB GPU); otherwise the front end is fine-tuned.
    unfreeze_top=k (with freeze_frontend=True) fine-tunes only the top k transformer layers: the
    frozen lower layers need no gradients or stored activations, so this still fits 8 GB.
    """

    def __init__(self, hf_name="facebook/wav2vec2-xls-r-300m", freeze_frontend=True, n_samples=64000, unfreeze_top=0):
        super().__init__()
        import os
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        if os.environ.get("PEHCHAAN_SSL_FROM_CONFIG"):
            # deployment: model.pt already holds every XLS-R weight, so build the architecture
            # from config.json only and skip downloading the 1.2 GB pretrained checkpoint
            self.ssl = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(hf_name))
        else:
            self.ssl = Wav2Vec2Model.from_pretrained(hf_name)
        self.ssl.config.mask_time_prob = 0.0
        self.freeze = freeze_frontend
        if freeze_frontend:
            self.ssl.requires_grad_(False)
            self.ssl.eval()
        self.unfreeze_top = int(unfreeze_top or 0)
        if freeze_frontend and self.unfreeze_top:
            for layer in self.ssl.encoder.layers[-self.unfreeze_top:]:
                layer.requires_grad_(True)
            self.ssl.encoder.layer_norm.requires_grad_(True)
        n_layers = self.ssl.config.num_hidden_layers + 1
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        d = self.ssl.config.hidden_size
        self.proj = nn.Linear(d, 128)
        self.bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = _encoder([[1, 32], [32, 32], [32, 64], [64, 64]], n_time_pools=1)
        with torch.no_grad():
            n_frames = n_samples // 320 - 1  # wav2vec 2.0 frame rate: 20 ms
            n_spec = self._back_front(torch.zeros(1, n_frames, d)).shape[2]
        self.backend = GraphBackend(n_spec)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.ssl.eval()
        return self

    def _ssl(self, x):
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
        if self.freeze and not self.unfreeze_top:
            with torch.no_grad():
                hs = self.ssl(x, output_hidden_states=True).hidden_states
        else:
            hs = self.ssl(x, output_hidden_states=True).hidden_states
        w = F.softmax(self.layer_w, dim=0)
        return sum(w[i] * h for i, h in enumerate(hs))  # (B, T, d)

    def _back_front(self, h):
        h = self.proj(h)                       # (B, T, 128)
        h = h.transpose(1, 2).unsqueeze(1)     # (B, 1, 128, T)
        h = self.selu(self.bn(F.max_pool2d(h, (3, 3))))
        return self.encoder(h)

    def forward(self, x):
        return self.backend(self._back_front(self._ssl(x)))
