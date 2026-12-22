"""
All settings for training FRBScatteringNet on bursts simulated on the fly.
Edit the defaults here, or override the common ones on the command line
(see `python -m zimdt.train --help`).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import chime_frb_constants as const


@dataclass
class DataConfig:
    """Settings for the burst simulator and for preprocessing spectra.

    The band, channel grid and normalisation used for simulated bursts must match
    what is applied to real data.  Every field is saved in the checkpoint, and
    inference reads it back from there.
    """
    # ---- real spectra used by the simulator's NoiseModel ----
    # Folder of 2-D .npy dynamic spectra used to build the NoiseModel (set it with
    # `--data-dir`).  None, or a missing folder, falls back to unit Gaussian noise
    # without RFI masks, which is NOT what the published model was trained on.
    data_dir: Optional[str] = None
    pattern: str = "*.npy"
    off_pulse_end: int = 60
    min_valid_fraction: float = 0.8

    # ---- output grid ----
    n_chan: Optional[int] = None      # None: same as the real data, else 256.  Fixed for the model.
    t_min: int = 120                  # time steps are drawn uniformly from [t_min, t_max]
    t_max: int = 512
    # "per_batch": one length per batch (no padding, cheapest).
    # "per_sample": every burst has its own length; the batch is padded and masked.
    length_mode: str = "per_batch"

    # ---- telescope ----
    f_lo: float = const.FREQ_BOTTOM_MHZ               # MHz
    f_hi: float = const.FREQ_TOP_MHZ              # MHz
    # Time resolution(s) in ms; one is drawn per batch.  Add more values if you
    # want the model to learn to use the time-resolution metadata.
    dt_choices: Tuple[float, ...] = (const.SAMPLING_TIME_MS,)
    # Frequency at which the scattering time is defined, for the training labels
    # and the model's predictions:
    #   "f_lo"   : lower band edge (FREQ_BOTTOM_MHZ)
    #   "centre" : band centre (what earlier checkpoints used)
    tau_at: str = "f_lo"
    # Frequency the simulator's tau_range refers to.  Keep it equal to the tau_at
    # frequency; None also means "the tau_at frequency".
    nu_ref: Optional[float] = f_lo
    # Channel width at which the data were dedispersed (sets DM smearing):
    # the CHIME band divided by its 16384 native channels.
    native_chan_bw: float = const.CHANNEL_BANDWIDTH_MHZ
    oversample: int = 8
    descending: bool = False          # True if channel 0 is the highest frequency

    # ---- burst population ----
    # Scattering index, drawn uniformly from this range for every simulated burst.
    # It replaces whatever range is written in the simulator file.
    # None: use the simulator's own range.
    alpha_range: Optional[Tuple[float, float]] = (2.0, 6.0)
    # Number of components.  A burst is multi-component with probability
    # multicomponent_prob; it then gets 2..max_sim_components components (uniform).
    # This replaces the simulator's own rule (2-4 components with probability 0.3).
    multicomponent_prob: float = 0.3
    max_sim_components: int = 8
    snr_range: Tuple[float, float] = (8.0, 100.0)
    no_rfi_probability: float = 0.3
    # Extra keyword arguments for PulseModel.sample_params, e.g.
    # {"tau_range": (0.05, 20.0), "sigma_range": (0.3, 5.0), "allow_multicomponent": True}
    # tau_range is in ms at the nu_ref frequency (the lower band edge here), log-uniform.
    sample_kwargs: dict = field(default_factory=lambda: {"tau_range": (0.25, 200.0)})

    # ---- width label for multi-component bursts ----
    # "fluence_mean": fluence-weighted average of the component sigmas.
    # "brightest"   : sigma of the largest-amp component (the earlier definition).
    width_label: str = "fluence_mean"

    # ---- per-channel normalisation (must be identical for real data) ----
    # None: robust median / MAD over the whole window.
    # N   : use only the first N time bins (they must be burst-free).
    norm_off_pulse_bins: Optional[int] = None


@dataclass
class TrainConfig:
    """Optimiser, schedule and bookkeeping settings.

    Every batch is freshly simulated, so training length is counted in optimiser
    steps (`total_steps`), not in epochs.
    """
    out_dir: str = "runs/frb_scatter"
    seed: int = 0

    batch_size: int = 32
    total_steps: int = 50_000         # every batch is new data, so there are no epochs
    lr: float = 3e-4
    final_lr_frac: float = 0.05       # cosine decay ends at lr * final_lr_frac
    warmup_steps: int = 1_000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    use_amp: bool = False             # mixed precision on GPU

    num_workers: int = 32             # simulator processes; the simulator is usually the bottleneck
    log_every: int = 50
    val_every: int = 1_000
    val_batches: int = 32             # fixed validation set (also used to calibrate sigma)
    test_batches: int = 64            # fixed test set, evaluated once at the end
    n_stat_samples: int = 5_000       # label draws used to fit the target normalisers

    beta: float = 0.5                 # beta-NLL exponent
    label_smoothing: float = 0.05
    loss_weights: dict = field(default_factory=lambda: {
        "resolved": 1.0, "tau": 1.0, "alpha": 1.0, "width": 1.0, "ncomp": 0.5,
    })


def tau_ref_freq(cfg: DataConfig) -> float:
    """Frequency [MHz] at which the scattering time is defined."""
    if cfg.tau_at not in ("f_lo", "centre"):
        raise ValueError("tau_at must be 'f_lo' or 'centre'")
    return cfg.f_lo if cfg.tau_at == "f_lo" else 0.5 * (cfg.f_lo + cfg.f_hi)


def model_config(n_chan: int, descending: bool, data_cfg: Optional[DataConfig] = None) -> dict:
    """Model hyper-parameters (merged over DEFAULT_CFG in model.py)."""
    if data_cfg is None:
        data_cfg = DataConfig()
    return dict(
        n_freq=n_chan,
        d_model=128,
        nhead=8,
        num_layers=8,
        drop_rate=0.1,
        stem_channels=16,             # GPU memory scales with batch * stem_channels * n_chan * T
        freq_token_stride=1,          # use 2 or 4 for n_chan >= 512 (n_chan must be divisible by it)
        max_components=5,             # classes 1, 2, 3, 4 and "5 or more" (the last class)
        freq_ascending=not descending,
        # "Resolved" = tau at the BAND CENTRE >= 0.5 samples and >= 0.3 x width
        # (the width label is a Gaussian sigma, not a FWHM).  With tau defined at
        # the lower band edge, each burst is moved to the centre with its own
        # scattering index before the rule is applied, so no index is assumed.
        resolved_min_samples=0.5,
        resolved_min_width_frac=0.3,
        tau_at=data_cfg.tau_at,
        resolved_nominal_index=4.0,   # only for the upper limit of unresolved bursts
        # "normal": tau and width are Gaussian in ms, with x_mu and x_sigma the
        # two raw outputs of each head:
        #     mean  = ln(1 + exp(b * x_mu)) + mean_eps
        #     sigma = mean / (positive_n_sigma + sigma_eps) * sigmoid(x_sigma)
        # so mean > 0 and mean - 3 * sigma > 0 always.
        # "lognormal": the earlier behaviour (Gaussian in log space).
        target_dist="normal",
        positive_n_sigma=3.0,
        positive_softplus_b=1.0,      # b: starting value
        positive_b_trainable=True,    # learn b (one for tau, one for width); False keeps it fixed
        positive_mean_eps=1e-4,       # small constant added to the mean
        positive_sigma_eps=1e-3,      # small constant added to the 3
    )
