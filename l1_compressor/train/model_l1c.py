"""L1 compressor: model, masking and losses (README sections 5-6).

Input   X  frozen CSFM patch tokens of one clip, standardized per modality and dimension: [B, 18, 3, 100, 768]
Encoder per-modality Perceiver (10 learned queries, 2 cross-attention blocks over that modality's 18 x 100 tokens)
        -> cross-modal mixer (2 self-attention layers over the 30 tokens) -> z [B, 30, 768] (modality-major)
AE      decoder with one query per input token (window + modality + patch embeddings, width 384, 2 cross-attention
        blocks reading z, no self-attention between queries) -> X_hat [B, 18, 3, 100, 768]; target = all 18 windows
JEPA    predictor with 30 slot queries reading z_t -> z_hat_{t+1} [B, 30, 768]; target = z_{t+1} from the same encoder
        without stop-gradient (target="shared", LeJEPA) or from an EMA teacher, LayerNorm, no gradient (target="ema")
SIGReg  LeJEPA Epps-Pulley on random unit directions (1024 per step, reseeded by the step), half-line trapezoid on
        [0, 5] with 17 points and weight exp(-t^2/2), empirical characteristic function averaged over GPUs, statistic
        times N (all GPUs), mean over slices; one view per token slot of
        z_t and z_{t+1} (60 views of B samples), averaged over views.
Loss    target="shared" (run l1c_a1): (1 - lam) * mean_b sum_m [max(1 - w, 0.1) * l_AE + w * l_JEPA] + lam * SIGReg.
        target="ema" (11-24): mean_b sum_m [max(1 - w, 0.1) * l_AE + max(w, 0.1) * l_JEPA], target z_{t+1} from an
        EMA teacher; raw MSE, terms not rescaled. (11-24 smoke tests: dividing the JEPA term by a copy, variance or
        constant baseline with the shared target collapsed within 150-300 steps: z_t ~ z_{t+1}.)
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch import nn

D, WIN, MOD, PATCH, K = 768, 18, 3, 100, 10
FLOOR, PRED_FLOOR, LAMBDA = 0.1, 0.1, 0.05


class CrossBlock(nn.Module):
    """Pre-norm cross-attention (queries read kv) + feed-forward."""

    def __init__(self, dim, heads, mlp, kv_dim):
        super().__init__()
        self.nq, self.nkv, self.nf = nn.LayerNorm(dim), nn.LayerNorm(kv_dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, kdim=kv_dim, vdim=kv_dim, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim))

    def forward(self, q, kv, pad=None):
        kv = self.nkv(kv)
        q = q + self.attn(self.nq(q), kv, kv, key_padding_mask=pad, need_weights=False)[0]
        return q + self.ff(self.nf(q))


def param(*shape):
    return nn.Parameter(torch.randn(*shape) * .02)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.LayerNorm(D)
        self.win, self.mod, self.queries = param(WIN, D), param(MOD, D), param(MOD, K, D)
        self.cross = nn.ModuleList(CrossBlock(D, 12, 4 * D, D) for _ in range(2))
        layer = nn.TransformerEncoderLayer(D, 12, 4 * D, 0.0, activation="gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))

    def forward(self, x, visible=None):
        """x [B,18,3,100,D]; visible [B,18] bool (None = all windows) -> z [B,30,D]."""
        b = x.shape[0]
        x = self.inp(x) + self.win[None, :, None, None, :]
        kv = x.permute(0, 2, 1, 3, 4).reshape(b * MOD, WIN * PATCH, D)
        pad = None
        if visible is not None:
            pad = (~visible)[:, None, :, None].expand(b, MOD, WIN, PATCH).reshape(b * MOD, WIN * PATCH)
        q = (self.queries + self.mod[:, None, :])[None].expand(b, -1, -1, -1).reshape(b * MOD, K, D)
        for block in self.cross:
            q = block(q, kv, pad)
        z = q.reshape(b, MOD * K, D) + self.mod.repeat_interleave(K, 0)[None]
        return self.out(self.mix(z))


class AEDecoder(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.win, self.mod, self.patch = param(WIN, width), param(MOD, width), param(PATCH, width)
        self.blocks = nn.ModuleList(CrossBlock(width, 6, 4 * width, D) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))

    def forward(self, z):
        b = z.shape[0]
        q = (self.win[:, None, None] + self.mod[None, :, None] + self.patch[None, None]).reshape(1, -1, self.win.shape[1])
        q = q.expand(b, -1, -1)
        for block in self.blocks:
            q = block(q, z)
        return self.out(q).reshape(b, WIN, MOD, PATCH, D)


class Predictor(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.slot = param(MOD * K, width)
        self.blocks = nn.ModuleList(CrossBlock(width, 6, 4 * width, D) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))

    def forward(self, z):
        q = self.slot[None].expand(z.shape[0], -1, -1)
        for block in self.blocks:
            q = block(q, z)
        return self.out(q)


def sigreg(views, step, slices=1024, t_max=5.0, points=17):
    """views [V, N, D] -> mean over views and slices of the Epps-Pulley statistic (LeJEPA code form)."""
    with torch.autocast("cuda", enabled=False):
        return _sigreg(views.float(), step, slices, t_max, points)


def _sigreg(v, step, slices, t_max, points):
    g = torch.Generator(device=v.device)
    g.manual_seed(int(step))
    a = torch.randn(v.shape[-1], slices, device=v.device, generator=g)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(0, t_max, points, device=v.device)
    dt = t_max / (points - 1)
    weights = torch.full((points,), 2 * dt, device=v.device)
    weights[[0, -1]] = dt
    phi = torch.exp(-t ** 2 / 2)
    xt = (v @ a)[..., None] * t                                         # [V, N, S, P]
    cos, sin, n = torch.cos(xt).mean(1), torch.sin(xt).mean(1), v.shape[1]
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        world = dist.get_world_size()                                    # as the LeJEPA code: average the empirical
        cos = dist_nn.all_reduce(cos) / world                            # characteristic function over all GPUs
        sin = dist_nn.all_reduce(sin) / world
        n = n * world
    err = (cos - phi) ** 2 + sin ** 2                                    # [V, S, P]
    return ((err @ (weights * phi)) * n).mean()


def block_mask(rng, masked=9, min_len=3):
    """Visible windows [18] bool: 9 windows hidden as 1 or 2 contiguous spans, each >= 3 windows (V-JEPA style)."""
    visible = np.ones(WIN, dtype=bool)
    if rng.random() < .5:
        s = rng.integers(0, WIN - masked + 1)
        visible[s:s + masked] = False
        return visible
    l1 = int(rng.integers(min_len, masked - min_len + 1))
    lengths = (l1, masked - l1)
    while True:
        s1 = int(rng.integers(0, WIN - lengths[0] + 1))
        s2 = int(rng.integers(0, WIN - lengths[1] + 1))
        a, b = sorted(((s1, lengths[0]), (s2, lengths[1])))
        if a[0] + a[1] < b[0]:  # at least one visible window between the spans
            visible[a[0]:a[0] + a[1]] = False
            visible[b[0]:b[0] + b[1]] = False
            return visible


class L1Compressor(nn.Module):
    """target="shared": run l1c_a1 (z_{t+1} from the same encoder, gradient through both, SIGReg lam = 0.05,
    prediction weight w). target="ema" (decided 11-24): z_{t+1} from a teacher = EMA copy of the student encoder,
    no gradient, LayerNorm on its output (I-JEPA); no SIGReg (monitored only); raw MSE for both terms;
    weights max(1 - w, 0.1) for reconstruction and max(w, 0.1) for prediction."""

    def __init__(self, target="shared"):
        super().__init__()
        self.encoder, self.decoder, self.predictor = Encoder(), AEDecoder(), Predictor()
        self.target = target
        if target == "ema":
            self.teacher = copy.deepcopy(self.encoder)
            self.teacher.requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, tau):
        for t, s in zip(self.teacher.parameters(), self.encoder.parameters()):
            t.mul_(tau).add_(s.detach(), alpha=1 - tau)

    @torch.no_grad()
    def teacher_z(self, x):
        return F.layer_norm(self.teacher(x).float(), (D,))

    def forward(self, x, x_next, visible, w, step):
        """x, x_next [B,18,3,100,D] standardized; visible [B,18]; w [B,3] -> dict of losses and per-sample terms."""
        b = x.shape[0]
        z_mask = self.encoder(x, visible)
        z = self.encoder(x)
        x_hat = self.decoder(z_mask)
        l_ae = ((x_hat.float() - x.float()) ** 2).mean(-1).mean((1, 3))             # [B,3]
        z_hat = self.predictor(z)
        if self.target == "ema":
            z_next = self.teacher_z(x_next)
            l_jepa = ((z_hat.float() - z_next) ** 2).mean(-1).reshape(b, MOD, K).mean(-1)  # [B,3]
            loss = task = (torch.clamp(1 - w, min=FLOOR) * l_ae + torch.clamp(w, min=PRED_FLOOR) * l_jepa).sum(1).mean()
            with torch.no_grad():
                sig = sigreg(z.detach().transpose(0, 1), step)                   # monitor only
        else:
            z_next = self.encoder(x_next)
            l_jepa = ((z_hat.float() - z_next.float()) ** 2).mean(-1).reshape(b, MOD, K).mean(-1)
            task = (torch.clamp(1 - w, min=FLOOR) * l_ae + w * l_jepa).sum(1).mean()
            sig = sigreg(torch.cat((z, z_next), 1).transpose(0, 1), step)
            loss = (1 - LAMBDA) * task + LAMBDA * sig
        return {"loss": loss, "task": task.detach(), "sigreg": sig.detach(),
                "l_ae": l_ae.detach(), "l_jepa": l_jepa.detach()}


def csfm_tokens(encoder, signal, ids):
    """Frozen CSFM on single 10-s windows: signal [n,3,2500], ids [n,3] -> patch tokens [n,3,100,768]."""
    wave = encoder.ts_to_patch_embedding(signal)
    wave = wave + encoder.channel_embeddings()[0, ids, None, :]
    wave = wave + encoder.ts_pos_embedding[:, None, :, :]
    tokens = torch.cat((encoder.cls_token.expand(len(wave), -1, -1), wave.flatten(1, 2)), dim=1)
    out = encoder.transformer(tokens)[:, 1:]
    return out.reshape(len(wave), MOD, PATCH, out.shape[-1])
