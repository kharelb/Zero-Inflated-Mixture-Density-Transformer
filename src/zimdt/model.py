"""
Dual-axis transformer for fast radio burst (FRB) scattering inference.

Inputs
------
dynspec  : [B, 1, F, T] or [B, F, T]   dedispersed dynamic spectrum.
           F is fixed (cfg["n_freq"]); T may be anything (e.g. 120-512) and
           can differ between samples in a batch if you pass `pad_mask`.
           Each channel should be noise-normalised (off-pulse mean 0, std 1).
meta     : [B, M]  raw physical metadata, in the order of cfg["meta_fields"].
           Default: (t_res_ms, bandwidth_mhz, n_chan, chan_bw_mhz, center_freq_mhz)
ts       : [B, 1, T] or [B, T] band-averaged time series (optional; derived
           from the dynamic spectrum when omitted).
pad_mask : [B, T] bool, True where a time step is padding (optional).

Two token streams
-----------------
time stream : one token per time step  (content = the spectrum at that step)
freq stream : one token per channel    (content = that channel's time profile,
              pooled over time with a mask, so T can vary freely)
The streams exchange information through cross-attention in every layer.

Outputs (all with uncertainty)
------------------------------
p_resolved            probability that the scattering tail is resolved, i.e.
                      tau >= max(resolved_min_samples * t_res,
                                 resolved_min_width_frac * width)
tau                   scattering timescale at the reference frequency chosen in
                      the data pipeline (if resolved;
                      otherwise use `tau_ms_upper_limit`)
alpha                 scattering index, tau(nu) = tau_c * (nu / nu_c) ** (-alpha)
width                 intrinsic burst width
n_components          categorical distribution over 1..max_components

Parameterisation that keeps the uncertainty well behaved
--------------------------------------------------------
* tau and width are regressed as log10(value / t_res), i.e. in *samples*, which
  is what the network actually sees.  The conversion to ms is done exactly from
  the metadata instead of being learned.
* Targets are z-scored (see `fit_normalisers`), so heads work on O(1) numbers.
* Training uses beta-NLL (Seitzer et al. 2022).  Plain Gaussian NLL lets the
  network "explain" a bad mean by inflating sigma; beta-NLL does not.
* Results are reported as median and a multiplicative 68% interval
  (10**(mu - sigma), 10**(mu + sigma)).  Do not use the log-normal mean/std:
  they scale as exp(sigma**2) and blow up.
* cfg["target_dist"] = "normal" switches tau and width to a plain Gaussian in
  linear units (samples -> ms), with
      mean  = ln(1 + exp(b * x_mu)) + eps
      sigma = mean / (3 + eps') * sigmoid(x_sigma)
  so mean > 0 and mean - 3 * sigma > 0 always hold.  The price: sigma can never
  exceed mean / 3, so a burst whose true error is larger than that gets an
  interval that is too narrow.
* `calibrate_sigma` rescales sigma on a validation set so the quoted interval
  has the right coverage; `predict(mc_samples=N)` adds MC-dropout (epistemic)
  variance.
"""

import math
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


DEFAULT_CFG = dict(
    n_freq=64,                 # number of frequency channels (fixed)
    d_model=128,
    nhead=4,
    num_layers=4,
    ff_mult=4,
    drop_rate=0.1,
    stem_channels=16,          # conv feature channels per (freq, time) cell
    freq_pool_queries=4,       # learned time-poolings per frequency channel
    freq_token_stride=1,       # merge this many adjacent channels per freq token
    pool_queries=2,            # attention-pooling queries per stream
    head_hidden=256,
    max_components=5,          # classes 1..5, last class means ">= 5"
    meta_fields=("t_res_ms", "bandwidth_mhz", "n_chan", "chan_bw_mhz", "center_freq_mhz"),
    freq_ascending=True,       # True: channel 0 is the lowest frequency
    input_compress="asinh",    # "asinh" or "none"
    sigma_min=1e-3,
    # Distribution of the tau and width predictions:
    #   "lognormal": Gaussian in log10(value / t_res); interval is multiplicative.
    #   "normal"   : Gaussian in value / t_res with mean > 0 and
    #                mean - positive_n_sigma * sigma > 0 enforced by construction.
    target_dist="lognormal",
    # "normal" mode, with x_mu and x_sigma the two raw outputs of a head:
    #   mean  = ln(1 + exp(b * x_mu)) + mean_eps
    #   sigma = mean / (positive_n_sigma + sigma_eps) * sigmoid(x_sigma)
    positive_n_sigma=3.0,
    positive_softplus_b=1.0,     # b (its starting value when trainable)
    positive_b_trainable=False,  # True: b is learned, one per head, kept positive
    positive_mean_eps=1e-4,      # small constant added to the mean
    positive_sigma_eps=1e-3,     # small constant added to the 3 in the denominator
    # Scattering counts as "resolved" when tau (at its reference frequency) is at least this many
    # samples AND at least this fraction of the burst width.  0.3 suits width =
    # Gaussian sigma; use ~0.13 if your width label is the FWHM.
    resolved_min_samples=0.5,
    resolved_min_width_frac=0.3,
    # Frequency the tau targets / predictions refer to: "centre" or "f_lo" (lower
    # band edge).  The resolved rule above is always evaluated at the band centre:
    # in training each burst's tau is moved there with its own scattering index.
    tau_at="centre",
    # Index used only where a burst has none: unknown labels, and the upper
    # limit reported for unresolved bursts.
    resolved_nominal_index=4.0,
    # ---- Ablations (the defaults give the full model) ----
    streams="both",            # "both", "time" (time tokens only) or "freq" (frequency tokens only)
    cross_attention=True,      # False: the two streams never exchange information (late fusion)
    use_profile=True,          # False: time tokens get no band-summed profile features
    use_spec_column=True,      # False: time tokens drop the full-spectrum column (profile only)
    use_meta=True,             # False: no metadata embedding
)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #

def sinusoidal_positions(length: int, d_model: int, device, dtype) -> torch.Tensor:
    """Fixed sinusoidal positional encoding, valid for any sequence length."""
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=dtype) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(length, d_model, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
    return pe


class MetadataEncoder(nn.Module):
    """log10 -> standardise -> MLP.  All fields must be positive physical values."""

    def __init__(self, n_fields: int, d_model: int, dropout: float):
        """`n_fields` metadata fields are embedded into a `d_model`-dimensional vector (two-layer MLP with dropout).
        """
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_fields))
        self.register_buffer("std", torch.ones(n_fields))
        self.net = nn.Sequential(
            nn.Linear(n_fields, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    @staticmethod
    def _log(meta: torch.Tensor) -> torch.Tensor:
        """log10 of the absolute value, floored to avoid log(0)."""
        return torch.log10(meta.abs().clamp_min(1e-12))

    @torch.no_grad()
    def fit(self, meta: torch.Tensor):
        """Set the standardisation from training metadata [N, n_fields].

        A field that is constant in training carries no information, so its scale is left at 1.
        """
        x = self._log(meta)
        std = x.std(dim=0)
        # A field that is constant in training (e.g. n_chan) carries no
        # information; leave its scale at 1 so unseen values do not explode.
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        self.mean.copy_(x.mean(dim=0))
        self.std.copy_(std)

    def forward(self, meta: torch.Tensor) -> torch.Tensor:
        """meta [B, n_fields] -> embedding [B, d_model]."""
        return self.net((self._log(meta) - self.mean) / self.std)


class MaskedConvStem(nn.Module):
    """
    Small 2-D conv stack over (freq, time).  Later layers are dilated along time
    so each cell sees ~40 samples of tail.  There is no normalisation layer and
    padding is re-zeroed after every conv, so the result for a burst does not
    depend on how much padding its batch happens to have.
    """

    def __init__(self, channels: int):
        """`channels` is the number of feature maps of every convolution."""
        super().__init__()
        c = channels
        self.convs = nn.ModuleList([
            nn.Conv2d(1, c, kernel_size=3, padding=1),
            nn.Conv2d(c, c, kernel_size=(3, 5), padding=(1, 2)),
            nn.Conv2d(c, c, kernel_size=(1, 5), padding=(0, 4), dilation=(1, 2)),
            nn.Conv2d(c, c, kernel_size=(1, 5), padding=(0, 8), dilation=(1, 4)),
        ])

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x [B, 1, F, T] and valid [B, 1, 1, T] (1 = real sample) -> features [B, C, F, T].

        The first convolution starts the feature maps; each later one adds a residual update.
        """
        # x [B, 1, F, T], valid [B, 1, 1, T] (1 = real sample)
        x = x * valid
        for i, conv in enumerate(self.convs):
            h = F.gelu(conv(x)) * valid
            x = h if i == 0 else x + h
        return x                                              # [B, C, F, T]


class TimeTokenEmbed(nn.Module):
    """One token per time step: spectrum column + multi-scale profile features."""

    def __init__(self, channels: int, n_freq: int, d_model: int, use_profile: bool = True,
                 use_spec: bool = True):
        """channels : stem feature maps.   n_freq : input frequency channels.   d_model : token size.
        use_profile : add multi-scale convolutions of the band-averaged profile.
        use_spec : include the full spectrum column (switch off for the collapsed time-series ablation).
        """
        super().__init__()
        assert use_spec or use_profile, "TimeTokenEmbed needs the spectrum column, the profile, or both"
        self.d_model = d_model
        self.use_spec = use_spec
        if use_spec:
            self.spec = nn.Linear(channels * n_freq, d_model)
        self.use_profile = use_profile
        if use_profile:
            self.profile = nn.ModuleList(
                [nn.Conv1d(1, d_model, k, padding=k // 2) for k in (3, 9, 27)]
            )

    def forward(self, feat: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        """feat [B, C, F, T] and ts [B, T] (band-averaged profile) -> time tokens [B, T, D]."""
        B, C, Fq, T = feat.shape
        if self.use_spec:
            x = self.spec(feat.permute(0, 3, 1, 2).reshape(B, T, C * Fq))
        else:                                                 # profile-only: collapsed timeseries
            x = feat.new_zeros(B, T, self.d_model)
        if self.use_profile:
            p = ts.unsqueeze(1)                               # [B, 1, T]
            x = x + sum(conv(p) for conv in self.profile).transpose(1, 2)
        return x                                              # [B, T, D]


class FreqTokenEmbed(nn.Module):
    """
    One token per frequency channel (or per group of `stride` channels).
    Each channel's time profile [T, C] is reduced to a fixed-size vector by K
    learned, masked attention poolings plus a masked max, so T may vary.
    """

    def __init__(self, channels: int, d_model: int, n_queries: int, stride: int):
        """channels : stem feature maps.   d_model : token size.
        n_queries : learned attention poolings over time, per channel (a masked maximum is added).
        stride : number of neighbouring channels merged into one token.
        """
        super().__init__()
        self.stride = stride
        self.score = nn.Linear(channels, n_queries)
        self.proj = nn.Linear(channels * (n_queries + 1) * stride, d_model)

    def forward(self, feat: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """feat [B, C, F, T] and pad_mask [B, T] (True = padding) -> frequency tokens [B, F // stride, D].
        """
        x = feat.permute(0, 2, 3, 1)                          # [B, F, T, C]
        m = pad_mask[:, None, :, None]                        # [B, 1, T, 1]
        w = torch.softmax(self.score(x).masked_fill(m, float("-inf")), dim=2)
        pooled = torch.einsum("bftk,bftc->bfkc", w, x).flatten(2)   # [B, F, K*C]
        peak = x.masked_fill(m, float("-inf")).amax(dim=2)          # [B, F, C]
        tok = torch.cat([pooled, peak], dim=-1)
        if self.stride > 1:
            B, Fq, D = tok.shape
            tok = tok.reshape(B, Fq // self.stride, D * self.stride)
        return self.proj(tok)                                 # [B, F', D]


class CrossModalLayer(nn.Module):
    """Pre-norm block: self-attention -> cross-attention to other stream -> MLP.
    With use_cross=False the cross-attention is left out (a plain encoder layer)."""

    def __init__(self, d_model: int, nhead: int, ff_mult: int, dropout: float, use_cross: bool = True):
        """`use_cross=False` leaves out the cross-attention sub-layer."""
        super().__init__()
        self.use_cross = use_cross
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        if use_cross:
            self.norm_ca = nn.LayerNorm(d_model)
            self.norm_ctx = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ctx=None, x_pad=None, ctx_pad=None):
        """Update the tokens `x` [B, L, D] of this stream.

        ctx : tokens [B, L', D] of the other stream (unused without cross-attention).
        x_pad, ctx_pad : key-padding masks, True where a token is padding.
        """
        h = self.norm_sa(x)
        x = x + self.drop(self.self_attn(h, h, h, key_padding_mask=x_pad, need_weights=False)[0])
        if self.use_cross:
            h, c = self.norm_ca(x), self.norm_ctx(ctx)
            x = x + self.drop(self.cross_attn(h, c, c, key_padding_mask=ctx_pad, need_weights=False)[0])
        x = x + self.drop(self.ff(self.norm_ff(x)))
        return x


class AttentionPooling(nn.Module):
    """Masked attention pooling with Q independent queries -> [B, Q * D]."""

    def __init__(self, d_model: int, n_queries: int = 1):
        """`n_queries` independent learned queries; the output concatenates their pooled vectors."""
        super().__init__()
        self.attn = nn.Linear(d_model, n_queries)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x [B, L, D] and pad_mask [B, L] (True = padding) -> pooled vector [B, n_queries * D]."""
        s = self.attn(x)                                      # [B, L, Q]
        if pad_mask is not None:
            s = s.masked_fill(pad_mask.unsqueeze(-1), float("-inf"))
        w = torch.softmax(s, dim=1)
        return torch.einsum("blq,bld->bqd", w, x).flatten(1)


class GaussianHead(nn.Module):
    """
    Predicts mean and sigma of a normalised target from two raw outputs
    (x_mu, x_sigma) of a small MLP.

    positive=False : mean = x_mu,  sigma = softplus(x_sigma) + sigma_min.
    positive=True  : mean  = ln(1 + exp(b * x_mu)) + mean_eps      (b fixed or trainable)
                     sigma = mean / (n_sigma + sigma_eps) * sigmoid(x_sigma)
                     so mean > 0 and mean - n_sigma * sigma > 0 for every output.
    """

    def __init__(self, d_in: int, hidden: int, dropout: float, sigma_min: float, init_sigma: float = 0.5,
                 positive: bool = False, n_sigma: float = 3.0, softplus_b: float = 1.0,
                 mean_eps: float = 1e-4, sigma_eps: float = 1e-3, b_trainable: bool = False):
        """d_in, hidden : input size and hidden width of the small MLP.
        dropout : dropout inside the MLP.
        sigma_min, init_sigma : floor and starting value of sigma (unconstrained mode only).
        positive : if True the mean is constrained to be positive (softplus) and sigma is tied to it.
        n_sigma, mean_eps, sigma_eps : constants of the positive parametrisation (see class docstring).
        softplus_b, b_trainable : slope b of the softplus, and whether it is learned (as log b).
        """
        super().__init__()
        self.sigma_min, self.positive = sigma_min, positive
        self.n_sigma, self.mean_eps, self.sigma_eps = n_sigma, mean_eps, sigma_eps
        if positive and b_trainable:
            # learned as log(b) so that b = exp(log_b) can never reach zero or change sign
            self.log_b = nn.Parameter(torch.tensor(math.log(softplus_b)))
        else:
            self.log_b = None
            self._b_fixed = float(softplus_b)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2)
        )
        with torch.no_grad():
            if positive:    # start at mean = 1 (targets are divided by their training mean)
                self.net[-1].bias[0] = math.log(math.expm1(1.0)) / softplus_b
            else:           # start with a moderate sigma instead of ~0.7 + noise
                self.net[-1].bias[1] = math.log(math.expm1(init_sigma))

    @property
    def b(self):
        """The slope b in mean = ln(1 + exp(b * x)) + eps (a tensor when trainable)."""
        return self.log_b.exp() if self.log_b is not None else self._b_fixed

    def forward(self, h: torch.Tensor):
        """h [B, d_in] -> (mean, sigma), each [B], in normalised target units."""
        x_mu, x_sigma = self.net(h).unbind(-1)
        if self.positive:
            mean = F.softplus(self.b * x_mu) + self.mean_eps          # ln(1 + e^(b x)) + eps
            # the floor on the sigmoid only stops sigma underflowing to exactly 0
            sigma = mean / (self.n_sigma + self.sigma_eps) * torch.sigmoid(x_sigma).clamp_min(1e-6)
            return mean, sigma
        return x_mu, F.softplus(x_sigma) + self.sigma_min


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class FRBScatteringNet(nn.Module):
    """Zero-Inflated Mixture-Density Transformer (ZI-MDT) for FRB scattering.

    Maps a dedispersed dynamic spectrum plus observing metadata to the probability that
    scattering is resolved and to Gaussian predictive distributions for the scattering
    time, scattering index and intrinsic width, plus a categorical distribution over the
    number of components.  Inputs, outputs and the parametrisation are described in the
    module docstring.  The architecture variants of the ablation study are selected by
    `cfg["streams"]`, `"cross_attention"`, `"use_profile"`, `"use_spec_column"` and
    `"use_meta"` (see `ABLATIONS`).
    """
    TARGETS = ("tau", "alpha", "width")   # order of the normaliser buffers

    def __init__(self, cfg: Optional[dict] = None):
        """`cfg` overrides entries of `DEFAULT_CFG`.  `n_freq` (the channel count) must match the data.
        """
        super().__init__()
        cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.cfg = cfg
        d, C, nF = cfg["d_model"], cfg["stem_channels"], cfg["n_freq"]
        stride = cfg["freq_token_stride"]
        assert nF % stride == 0, "n_freq must be divisible by freq_token_stride"
        self.n_freq_tokens = nF // stride

        fields: Sequence[str] = tuple(cfg["meta_fields"])
        assert "t_res_ms" in fields, "t_res_ms is required (tau and width are predicted in samples)"
        self.i_tres = fields.index("t_res_ms")
        self.i_fc = fields.index("center_freq_mhz") if "center_freq_mhz" in fields else None
        self.i_bw = fields.index("bandwidth_mhz") if "bandwidth_mhz" in fields else None
        self.use_phys_freq = self.i_fc is not None and self.i_bw is not None

        assert cfg["streams"] in ("both", "time", "freq")
        self.has_time = cfg["streams"] in ("both", "time")
        self.has_freq = cfg["streams"] in ("both", "freq")
        self.use_cross = bool(cfg["cross_attention"]) and cfg["streams"] == "both"
        self.use_meta = bool(cfg["use_meta"])

        if self.use_meta:
            self.meta_enc = MetadataEncoder(len(fields), d, cfg["drop_rate"])
        self.stem = MaskedConvStem(C)
        if self.has_time:
            self.time_embed = TimeTokenEmbed(C, nF, d, use_profile=cfg["use_profile"], use_spec=cfg.get("use_spec_column", True))
        if self.has_freq:
            self.freq_embed = FreqTokenEmbed(C, d, cfg["freq_pool_queries"], stride)
            self.freq_pos = nn.Parameter(torch.zeros(self.n_freq_tokens, d))
            nn.init.normal_(self.freq_pos, std=0.02)
            if self.use_phys_freq:   # embedding of ln(nu_channel / nu_centre): the alpha lever arm
                self.freq_phys = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        def make_layers():
            """One stack of transformer layers (the time stream and the frequency stream each get one)."""
            return nn.ModuleList([
                CrossModalLayer(d, cfg["nhead"], cfg["ff_mult"], cfg["drop_rate"], use_cross=self.use_cross)
                for _ in range(cfg["num_layers"])
            ])
        Q, H = cfg["pool_queries"], cfg["head_hidden"]
        if self.has_time:
            self.time_layers, self.norm_t, self.time_pool = make_layers(), nn.LayerNorm(d), AttentionPooling(d, Q)
        if self.has_freq:
            self.freq_layers, self.norm_f, self.freq_pool = make_layers(), nn.LayerNorm(d), AttentionPooling(d, Q)

        d_trunk = (int(self.has_time) + int(self.has_freq)) * Q * d + (d if self.use_meta else 0)
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_trunk), nn.Linear(d_trunk, H), nn.GELU(),
            nn.Dropout(cfg["drop_rate"]),
        )

        assert cfg["target_dist"] in ("lognormal", "normal")
        assert cfg["tau_at"] in ("centre", "f_lo")
        assert cfg["tau_at"] == "centre" or self.use_phys_freq, \
            "tau_at='f_lo' needs center_freq_mhz and bandwidth_mhz in meta_fields"
        self.normal = cfg["target_dist"] == "normal"

        def gauss(positive=False):
            """A head predicting a mean and a spread; `positive=True` keeps the predicted quantity above zero."""
            return GaussianHead(H, H // 2, cfg["drop_rate"], cfg["sigma_min"], positive=positive,
                                n_sigma=cfg["positive_n_sigma"], softplus_b=cfg["positive_softplus_b"],
                                mean_eps=cfg["positive_mean_eps"], sigma_eps=cfg["positive_sigma_eps"],
                                b_trainable=cfg["positive_b_trainable"])
        self.resolved_head = nn.Sequential(nn.Linear(H, H // 2), nn.GELU(), nn.Linear(H // 2, 1))
        self.tau_head, self.alpha_head, self.width_head = gauss(self.normal), gauss(), gauss(self.normal)
        self.ncomp_head = nn.Sequential(
            nn.Linear(H, H // 2), nn.GELU(), nn.Linear(H // 2, cfg["max_components"])
        )

        # Normalisation of the targets, target = (value - mean) / std, for
        #   lognormal: [log10(tau/t_res), alpha, log10(width/t_res)]
        #   normal   : [tau/t_res, alpha, width/t_res]  (mean 0, std = typical value)
        # Replace with training-set values via `fit_normalisers`.
        if self.normal:
            self.register_buffer("target_mean", torch.tensor([0.0, 4.0, 0.0]))
            self.register_buffer("target_std", torch.tensor([3.0, 1.0, 1.5]))
        else:
            self.register_buffer("target_mean", torch.tensor([0.5, 4.0, 0.5]))
            self.register_buffer("target_std", torch.tensor([0.7, 1.0, 0.5]))
        self.register_buffer("sigma_scale", torch.ones(3))   # set by `calibrate_sigma`

    # ------------------------------------------------------------------ #
    def _compress(self, x: torch.Tensor) -> torch.Tensor:
        """Compress the dynamic range with arcsinh (if `input_compress` is "asinh"): linear near zero, logarithmic for large values.
        """
        return torch.asinh(x) if self.cfg["input_compress"] == "asinh" else x

    def _channel_log_freq(self, meta: torch.Tensor) -> torch.Tensor:
        """ln(nu_channel / nu_centre) of each frequency token, [B, F // stride].

        This is the lever arm from which the network can infer how tau changes across the band (alpha).
        """
        nF = self.cfg["n_freq"]
        fc, bw = meta[:, self.i_fc].abs(), meta[:, self.i_bw].abs()
        frac = (torch.arange(nF, device=meta.device, dtype=meta.dtype) + 0.5) / nF - 0.5
        if not self.cfg["freq_ascending"]:
            frac = -frac
        nu = (fc[:, None] + bw[:, None] * frac).clamp_min(1e-6)
        x = torch.log(nu / fc[:, None])                       # [B, F]
        s = self.cfg["freq_token_stride"]
        return x.reshape(x.shape[0], nF // s, s).mean(-1) if s > 1 else x

    # ------------------------------------------------------------------ #
    def forward(self, dynspec, meta, ts=None, pad_mask=None) -> Dict[str, torch.Tensor]:
        """Parameters
        ----------
        dynspec : [B, 1, F, T] or [B, F, T], noise-normalised dynamic spectrum.
        meta : [B, M], physical metadata in the order of `cfg["meta_fields"]`.
        ts : [B, T] band-averaged profile (derived from `dynspec` if omitted).
        pad_mask : [B, T] bool, True where a time step is padding.

        Returns
        -------
        dict of raw head outputs: `resolved_logit` [B]; `{tau,alpha,width}_{mu,sigma}` [B] in
        normalised target units; `ncomp_logits` [B, max_components].  Use `predict` or `decode`
        for physical units.
        """
        if dynspec.dim() == 3:
            dynspec = dynspec.unsqueeze(1)
        B, _, nF, T = dynspec.shape
        assert nF == self.cfg["n_freq"], f"expected {self.cfg['n_freq']} channels, got {nF}"
        if pad_mask is None:
            pad_mask = torch.zeros(B, T, dtype=torch.bool, device=dynspec.device)
        valid = (~pad_mask).to(dynspec.dtype)                 # [B, T]

        if ts is None:   # band-summed profile with unit noise variance
            ts = dynspec.squeeze(1).sum(dim=1) / math.sqrt(nF)
        ts = self._compress(ts.reshape(B, T)) * valid

        feat = self.stem(self._compress(dynspec), valid[:, None, None, :])
        m = self.meta_enc(meta) if self.use_meta else 0.0      # [B, D]
        m_tok = m[:, None] if self.use_meta else 0.0

        t_tok = f_tok = None
        if self.has_time:
            t_tok = self.time_embed(feat, ts)
            t_tok = t_tok + sinusoidal_positions(T, t_tok.shape[-1], t_tok.device, t_tok.dtype)
            t_tok = self.drop_emb(t_tok + m_tok)
        if self.has_freq:
            f_tok = self.freq_embed(feat, pad_mask) + self.freq_pos
            if self.use_phys_freq:
                f_tok = f_tok + self.freq_phys(4.0 * self._channel_log_freq(meta).unsqueeze(-1))
            f_tok = self.drop_emb(f_tok + m_tok)

        for i in range(self.cfg["num_layers"]):
            t_new = self.time_layers[i](t_tok, f_tok, x_pad=pad_mask) if self.has_time else None
            f_new = self.freq_layers[i](f_tok, t_tok, ctx_pad=pad_mask) if self.has_freq else None
            t_tok, f_tok = t_new, f_new

        parts = []
        if self.has_time:
            parts.append(self.time_pool(self.norm_t(t_tok), pad_mask))
        if self.has_freq:
            parts.append(self.freq_pool(self.norm_f(f_tok)))
        if self.use_meta:
            parts.append(m)
        h = self.trunk(torch.cat(parts, dim=-1))

        tau_mu, tau_sigma = self.tau_head(h)
        alpha_mu, alpha_sigma = self.alpha_head(h)
        width_mu, width_sigma = self.width_head(h)
        return {   # mu / sigma are in normalised target units; use `predict` for physical units
            "resolved_logit": self.resolved_head(h).squeeze(-1),
            "tau_mu": tau_mu, "tau_sigma": tau_sigma,
            "alpha_mu": alpha_mu, "alpha_sigma": alpha_sigma,
            "width_mu": width_mu, "width_sigma": width_sigma,
            "ncomp_logits": self.ncomp_head(h),
        }

    # ------------------------------------------------------------------ #
    # Targets
    # ------------------------------------------------------------------ #
    def tau_threshold_ms(self, meta, width_ms, alpha=None) -> torch.Tensor:
        """
        Smallest tau [ms], at the tau reference frequency, that counts as resolved.

        The rule itself lives at the band centre:
            tau(centre) >= max(resolved_min_samples * t_res, resolved_min_width_frac * width)
        and is moved to the reference frequency with tau ~ nu ** (-alpha), using
        each burst's own `alpha` (the nominal index where it is missing or not given).
        """
        thr = self.cfg["resolved_min_samples"] * meta[:, self.i_tres].abs()
        w = torch.where(torch.isfinite(width_ms) & (width_ms > 0), width_ms, torch.zeros_like(width_ms))
        thr = torch.maximum(thr, self.cfg["resolved_min_width_frac"] * w)
        if self.cfg["tau_at"] == "centre":
            return thr
        f_c, bw = meta[:, self.i_fc].abs(), meta[:, self.i_bw].abs()
        nominal = torch.full_like(thr, self.cfg["resolved_nominal_index"])
        index = nominal if alpha is None else torch.where(torch.isfinite(alpha), alpha, nominal)
        return thr * (f_c / (f_c - 0.5 * bw)) ** index

    def _raw_targets(self, meta, tau_ms, alpha, width_ms):
        """-> values [B, 3] (tau, alpha, width; tau and width in samples, or log10 of
        samples in log-normal mode) and masks [B, 3]."""
        t_res = meta[:, self.i_tres].abs()
        has_tau = torch.isfinite(tau_ms) & (tau_ms > 0) & (tau_ms >= self.tau_threshold_ms(meta, width_ms, alpha))
        has_alpha = has_tau & torch.isfinite(alpha)
        has_width = torch.isfinite(width_ms) & (width_ms > 0)
        one = torch.ones_like(t_res)
        tau_s = torch.where(has_tau, tau_ms, one) / t_res
        width_s = torch.where(has_width, width_ms, one) / t_res
        if not self.normal:
            tau_s, width_s = torch.log10(tau_s), torch.log10(width_s)
        vals = torch.stack([tau_s, torch.where(has_alpha, alpha, torch.zeros_like(t_res)), width_s], dim=1)
        return vals, torch.stack([has_tau, has_alpha, has_width], dim=1)

    def encode_targets(self, meta, targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        targets: tau_ms    [B]  scattering time at the reference frequency; NaN = unknown.  Values
                                below `tau_threshold_ms` (including 0, e.g. a catalogue
                                upper limit) are labelled "unresolved": they train the
                                resolved/unresolved classifier but not the tau/alpha heads.
                 alpha     [B]  scattering index; NaN = unknown (ignored when unresolved)
                 width_ms  [B]  intrinsic width; NaN = unknown
                 n_comp    [B]  integer >= 1; values < 1 = unknown
        """
        tau_ms = targets["tau_ms"].float()
        vals, mask = self._raw_targets(meta, tau_ms, targets["alpha"].float(), targets["width_ms"].float())
        n_comp = targets["n_comp"].long()
        cls = (n_comp.clamp(1, self.cfg["max_components"]) - 1).masked_fill(n_comp < 1, -100)
        return {
            "z": (vals - self.target_mean) / self.target_std,
            "mask": mask.float(),
            "resolved": mask[:, 0].float(),
            "resolved_mask": torch.isfinite(tau_ms).float(),
            "ncomp": cls,
        }

    @torch.no_grad()
    def fit_normalisers(self, meta, targets: Dict[str, torch.Tensor]):
        """Set metadata and target z-score statistics from the *training* set."""
        if self.use_meta:
            self.meta_enc.fit(meta)
        vals, mask = self._raw_targets(
            meta, targets["tau_ms"].float(), targets["alpha"].float(), targets["width_ms"].float()
        )
        for i in range(3):
            v = vals[mask[:, i], i]
            if v.numel() <= 1:
                continue
            if self.normal and i != 1:      # positive targets: divide by the typical value only
                self.target_mean[i] = 0.0
                self.target_std[i] = v.mean().clamp_min(1e-3)
            else:
                self.target_mean[i] = v.mean()
                self.target_std[i] = v.std().clamp_min(1e-3)

    @torch.no_grad()
    def calibrate_sigma(self, out: Dict[str, torch.Tensor], enc: Dict[str, torch.Tensor]):
        """
        Post-hoc calibration on a held-out set: one scale factor per target such
        that standardised residuals have unit variance.  `out` and `enc` are
        `forward` / `encode_targets` results concatenated over the validation set.
        In "normal" mode a scale factor above 1 cannot widen sigma beyond
        mean / positive_n_sigma; `decode` enforces that limit.
        """
        for i, name in enumerate(self.TARGETS):
            m = enc["mask"][:, i] > 0
            if m.sum() > 1:
                r = (enc["z"][m, i] - out[f"{name}_mu"][m]) / out[f"{name}_sigma"][m]
                self.sigma_scale[i] = r.pow(2).mean().sqrt()

    # ------------------------------------------------------------------ #
    # Inference in physical units
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, dynspec, meta, ts=None, pad_mask=None, mc_samples: int = 0, n_sigma: float = 1.0):
        """
        Physical-unit predictions.  With mc_samples > 0, dropout stays on and the
        spread of the means across passes (epistemic) is added to the predicted
        variance (aleatoric).  Intervals are mean +/- n_sigma * sigma, in log
        space for "lognormal" and in ms for "normal".
        """
        was_training = self.training
        self.train(mc_samples > 0)        # no BatchNorm in the model: only dropout changes
        outs = [self.forward(dynspec, meta, ts, pad_mask) for _ in range(max(mc_samples, 1))]
        self.train(was_training)
        return self.decode(outs, meta, n_sigma)

    @torch.no_grad()
    def decode(self, outs, meta, n_sigma: float = 1.0) -> Dict[str, torch.Tensor]:
        """`forward` output (or a list of MC-dropout passes) -> physical units."""
        if isinstance(outs, dict):
            outs = [outs]

        def combine(name, i):
            """
            Mean and spread of one output in physical units.  The variance is the mean predicted
            variance (times the calibrated scale factor) plus the variance of the means between
            Monte Carlo dropout passes, so dropout adds to the reported uncertainty.
            """
            mu = torch.stack([o[f"{name}_mu"] for o in outs])
            var = torch.stack([o[f"{name}_sigma"] for o in outs]).pow(2).mean(0) * self.sigma_scale[i] ** 2
            if len(outs) > 1:
                var = var + mu.var(0)
            return (mu.mean(0) * self.target_std[i] + self.target_mean[i],
                    var.sqrt() * self.target_std[i])

        t_res = meta[:, self.i_tres].abs()

        def positive(name, i):
            """-> value, sigma, lo, hi in ms, plus log10(value) and the 1-sigma half-width in dex."""
            v, sig = combine(name, i)
            if self.normal:
                # calibration and MC-dropout may have widened sigma: keep mean - n * sigma > 0
                sig = torch.minimum(sig, v / (self.cfg["positive_n_sigma"] + self.cfg["positive_sigma_eps"]))
                v, sig = v * t_res, sig * t_res                       # samples -> ms, exact
                return (v, sig, (v - n_sigma * sig).clamp_min(0.0), v + n_sigma * sig,
                        torch.log10(v), 0.5 * (torch.log10(v + sig) - torch.log10(v - sig)))
            log_v = v + torch.log10(t_res)                            # samples -> ms, exact
            return (10 ** log_v, 0.5 * (10 ** (log_v + sig) - 10 ** (log_v - sig)),
                    10 ** (log_v - n_sigma * sig), 10 ** (log_v + n_sigma * sig), log_v, sig)

        tau, tau_s, tau_lo, tau_hi, ltau, ltau_s = positive("tau", 0)
        alpha, alpha_s = combine("alpha", 1)
        wid, wid_s, wid_lo, wid_hi, lwid, lwid_s = positive("width", 2)
        probs = torch.stack([o["ncomp_logits"].softmax(-1) for o in outs]).mean(0)
        return {
            "p_resolved": torch.stack([o["resolved_logit"].sigmoid() for o in outs]).mean(0),
            # report this instead of tau / alpha when p_resolved is low
            "tau_ms_upper_limit": self.tau_threshold_ms(meta, wid),
            "tau_ms": tau, "tau_ms_lo": tau_lo, "tau_ms_hi": tau_hi,
            # "normal": the Gaussian sigma in ms.  "lognormal": half the 68% range.
            "tau_ms_sigma": tau_s,
            # log-space summary (for "normal": the equivalent 1-sigma half-width in dex)
            "log10_tau_ms": ltau, "log10_tau_sigma_dex": ltau_s,
            "alpha": alpha, "alpha_sigma": alpha_s,
            "width_ms": wid, "width_ms_lo": wid_lo, "width_ms_hi": wid_hi,
            "width_ms_sigma": wid_s,
            "log10_width_ms": lwid, "log10_width_sigma_dex": lwid_s,
            "n_components": probs.argmax(-1) + 1, "n_components_probs": probs,
        }


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


ABLATIONS = {
    # name: config overrides (merged over the model's own config)
    "full":       {},
    "time_only":  {"streams": "time"},
    "freq_only":  {"streams": "freq"},
    "no_cross":   {"cross_attention": False},
    "no_profile": {"use_profile": False},
    "profile_only": {"streams": "time", "use_spec_column": False, "use_profile": True},
    "no_meta":    {"use_meta": False},
}


def tau_at_frequency(pred: Dict[str, torch.Tensor], center_freq_mhz, freq_mhz):
    """
    Scale tau from its reference frequency (pass it as `center_freq_mhz`) to
    another frequency using the predicted alpha.
    Returns (tau_ms, sigma_dex); the alpha uncertainty is propagated (the
    tau-alpha covariance is ignored).
    """
    lr = torch.log10(torch.as_tensor(freq_mhz, dtype=torch.float32) / center_freq_mhz)
    log_tau = pred["log10_tau_ms"] - pred["alpha"] * lr
    sigma = torch.sqrt(pred["log10_tau_sigma_dex"] ** 2 + (lr * pred["alpha_sigma"]) ** 2)
    return 10 ** log_tau, sigma


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #

def beta_nll(mu, sigma, y, mask, beta: float = 0.5):
    """Gaussian NLL with each sample weighted by stop_grad(sigma ** (2 * beta))."""
    var = sigma ** 2
    nll = 0.5 * (torch.log(var) + (y - mu) ** 2 / var)
    if beta > 0:
        nll = nll * var.detach() ** beta
    return (nll * mask).sum() / mask.sum().clamp_min(1.0)


class MultiTaskLoss(nn.Module):
    """
    resolved : BCE on "scattering resolved"               (hurdle part)
    tau    : beta-NLL on the normalised tau target          (resolved bursts only)
    alpha  : beta-NLL on z-scored alpha                     (resolved bursts only)
    width  : beta-NLL on the normalised width target
    ncomp  : cross-entropy over component count
    Unknown labels (NaN, or n_comp < 1) are masked out per sample, so partially
    labelled real bursts can be mixed with simulations.
    """

    def __init__(self, beta: float = 0.5, weights: Optional[Dict[str, float]] = None,
                 label_smoothing: float = 0.05):
        """beta : exponent of the beta-NLL (0 gives the plain Gaussian NLL).
        weights : per-task loss weights, overriding the defaults.
        label_smoothing : smoothing of the component-count cross-entropy.
        """
        super().__init__()
        self.beta = beta
        self.w = {"resolved": 1.0, "tau": 1.0, "alpha": 1.0, "width": 1.0, "ncomp": 0.5, **(weights or {})}
        self.label_smoothing = label_smoothing

    def forward(self, out: Dict[str, torch.Tensor], enc: Dict[str, torch.Tensor]):
        """`out` is the output of `FRBScatteringNet.forward`, `enc` the output of `encode_targets`.

        Returns the weighted total loss and a dictionary of the detached per-task losses.
        """
        z, mask = enc["z"], enc["mask"]
        bce = F.binary_cross_entropy_with_logits(out["resolved_logit"], enc["resolved"], reduction="none")
        parts = {
            "resolved": (bce * enc["resolved_mask"]).sum() / enc["resolved_mask"].sum().clamp_min(1.0),
            "tau": beta_nll(out["tau_mu"], out["tau_sigma"], z[:, 0], mask[:, 0], self.beta),
            "alpha": beta_nll(out["alpha_mu"], out["alpha_sigma"], z[:, 1], mask[:, 1], self.beta),
            "width": beta_nll(out["width_mu"], out["width_sigma"], z[:, 2], mask[:, 2], self.beta),
            "ncomp": (
                F.cross_entropy(out["ncomp_logits"], enc["ncomp"], ignore_index=-100,
                                label_smoothing=self.label_smoothing)
                if (enc["ncomp"] >= 0).any() else out["ncomp_logits"].sum() * 0.0
            ),
        }
        total = sum(self.w[k] * v for k, v in parts.items())
        return total, {k: v.detach() for k, v in parts.items()}


# --------------------------------------------------------------------------- #
# Batching bursts of different length
# --------------------------------------------------------------------------- #

def pad_batch(dynspecs: List[torch.Tensor], ts_list: Optional[List[torch.Tensor]] = None):
    """
    dynspecs: list of [F, T_i] tensors (same F, any T_i).
    Returns dynspec [B, 1, F, T_max], ts [B, T_max] or None, pad_mask [B, T_max].
    """
    B, nF = len(dynspecs), dynspecs[0].shape[0]
    T = max(d.shape[-1] for d in dynspecs)
    x = dynspecs[0].new_zeros(B, 1, nF, T)
    ts = dynspecs[0].new_zeros(B, T) if ts_list is not None else None
    pad = torch.ones(B, T, dtype=torch.bool)
    for i, d in enumerate(dynspecs):
        n = d.shape[-1]
        x[i, 0, :, :n] = d
        pad[i, :n] = False
        if ts is not None:
            ts[i, :n] = ts_list[i].reshape(-1)
    return x, ts, pad.to(x.device)
