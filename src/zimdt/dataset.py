"""
On-the-fly training data from the FRB simulator.

`OnTheFlyFRBDataset` is an infinite IterableDataset that yields complete,
ready-to-use batches:

    dynspec   [B, 1, F, T]  per-channel normalised dynamic spectrum (masked pixels = 0)
    ts        [B, T]        band-summed profile with unit noise variance
    pad_mask  [B, T]        True where a time step is padding
    meta      [B, 5]        (t_res_ms, bandwidth_mhz, n_chan, chan_bw_mhz, center_freq_mhz)
    targets   dict          tau_ms, alpha, width_ms, n_comp
    snr       [B]           injected S/N (diagnostics only)

Labels
------
tau_ms    scattering time at the reference frequency set by cfg.tau_at
          (lower band edge by default)
alpha     scattering index
width_ms  fluence-weighted average of the components' intrinsic Gaussian sigmas
          (equal to the component's sigma for a single-component burst);
          cfg.width_label = "brightest" gives the largest-amp component instead
n_comp    number of components

`normalize_dynspec` and `band_profile` are also what `predict.py` applies to
real data; training and inference must use the same preprocessing.
"""

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .simulator import FRBSimulator, NoiseModel

from .config import DataConfig, tau_ref_freq


# --------------------------------------------------------------------------- #
# Preprocessing (shared by training and inference)
# --------------------------------------------------------------------------- #

def normalize_dynspec(data: np.ndarray, off_pulse_bins: Optional[int] = None):
    """
    Per-channel robust normalisation to zero baseline and unit noise sigma.

    data : (n_chan, n_time); zeros and non-finite values are treated as masked.
    Returns (normalised float32 array with masked pixels = 0, bool validity mask).
    """
    x = np.asarray(data, dtype=np.float64)
    valid = np.isfinite(x) & (x != 0)
    ref, ref_valid = (x, valid) if not off_pulse_bins else (x[:, :off_pulse_bins], valid[:, :off_pulse_bins])
    ref = np.where(ref_valid, ref, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN (fully masked) channels
        med = np.nanmedian(ref, axis=1)
        sigma = 1.4826 * np.nanmedian(np.abs(ref - med[:, None]), axis=1)
    good = np.isfinite(med) & np.isfinite(sigma) & (sigma > 1e-10)
    valid = valid & good[:, None]
    safe_sigma = np.where(good, sigma, 1.0)
    safe_med = np.where(good, med, 0.0)
    out = np.where(valid, (x - safe_med[:, None]) / safe_sigma[:, None], 0.0)
    return out.astype(np.float32), valid


def band_profile(norm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Sum over valid channels / sqrt(number of valid channels): unit-variance noise."""
    n = valid.sum(axis=0)
    return (norm.sum(axis=0) / np.sqrt(np.maximum(n, 1))).astype(np.float32)


def metadata_row(dt_ms: float, f_lo: float, f_hi: float, n_chan: int) -> np.ndarray:
    """Metadata in the order the model expects (cfg['meta_fields'])."""
    bw = f_hi - f_lo
    return np.array([dt_ms, bw, n_chan, bw / n_chan, 0.5 * (f_lo + f_hi)], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Noise model
# --------------------------------------------------------------------------- #

def build_noise_model(cfg: DataConfig) -> Optional[NoiseModel]:
    """NoiseModel from the real spectra in cfg.data_dir, or None (unit Gaussian noise)."""
    if not cfg.data_dir or not Path(cfg.data_dir).exists():
        msg = f"real spectra not found at {cfg.data_dir!r}: using unit Gaussian noise, no RFI masks"
        warnings.warn(msg, stacklevel=2)
        print(f"[data] {msg}.")
        return None
    spectra = []
    for path in sorted(Path(cfg.data_dir).glob(cfg.pattern)):
        ds = np.load(path, allow_pickle=False)
        if ds.ndim == 2:
            spectra.append(ds)
    noise = NoiseModel(spectra, cfg.off_pulse_end, cfg.min_valid_fraction)
    if not noise.is_empirical:
        print(f"[data] no usable spectra in {cfg.data_dir!r}: using unit Gaussian noise, no RFI masks.")
        return None
    print(f"[data] noise model from {noise.n_profiles} real spectra with {noise.nf} channels.")
    return noise


def resolve_n_chan(cfg: DataConfig, noise: Optional[NoiseModel]) -> int:
    """Number of frequency channels: `cfg.n_chan` if set, else the noise model's, else 256."""
    if cfg.n_chan is not None:
        return int(cfg.n_chan)
    return int(noise.nf) if noise is not None else 256


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class OnTheFlyFRBDataset(IterableDataset):
    """
    Infinite stream of simulated batches.  Use with
        DataLoader(ds, batch_size=None, num_workers=N)
    Each worker gets its own random stream derived from (seed, worker id).
    """

    def __init__(self, cfg: DataConfig, n_chan: int, batch_size: int,
                 noise_model: Optional[NoiseModel] = None, seed: int = 0):
        """Parameters
        ----------
        cfg : DataConfig
            Simulator and preprocessing settings.
        n_chan : int
            Number of frequency channels of the simulated spectra.
        batch_size : int
            Bursts per batch.
        noise_model : NoiseModel, optional
            Noise built from real spectra.  None gives unit Gaussian noise with no RFI masks.
        seed : int
            Base seed.  Each DataLoader worker derives its own stream from (seed, worker id).
        """
        super().__init__()
        assert cfg.length_mode in ("per_batch", "per_sample")
        self.cfg, self.n_chan, self.batch_size = cfg, int(n_chan), int(batch_size)
        self.noise_model, self.seed = noise_model, int(seed)
        self.f_ref = tau_ref_freq(cfg)                 # frequency the tau label refers to
        self._sims = {}

    # ------------------------------------------------------------------ #
    def _simulator(self, n_time: int, dt: float) -> FRBSimulator:
        """One simulator per (n_time, dt); they are cheap and share the noise model."""
        key = (int(n_time), float(dt))
        if key not in self._sims:
            c = self.cfg
            self._sims[key] = FRBSimulator(
                noise_model=self.noise_model, n_chan=self.n_chan, n_time=int(n_time),
                f_lo=c.f_lo, f_hi=c.f_hi, dt=float(dt),
                nu_ref=c.nu_ref if c.nu_ref is not None else self.f_ref,
                native_chan_bw=c.native_chan_bw, oversample=c.oversample,
                descending=c.descending,
            )
        return self._sims[key]

    @staticmethod
    def _band_weight(p, pulse_model) -> np.ndarray:
        """Band-averaged spectral envelope of each component (1 if the simulator has no envelope)."""
        envelope = getattr(pulse_model, "_spectral_envelope", None)
        if envelope is None:
            return np.ones(len(p.sigma))
        return np.array([envelope(f, p.bw_env, p.spectral_index, p.spectral_running).mean()
                         for f in p.f_peak])

    def _labels(self, p, pulse_model):
        """FRBParams -> (tau at the reference frequency [ms], alpha, width [ms], n_components)."""
        tau_c = p.tau_ref * (self.f_ref / pulse_model.nu_ref) ** (-p.alpha_sc)
        sigma = np.asarray(p.sigma, dtype=np.float64)
        amp = np.asarray(p.amp, dtype=np.float64)
        if self.cfg.width_label == "brightest":
            width = sigma[int(np.argmax(amp))]
        else:
            # fluence of each component inside the band = amp * band-averaged envelope
            w = amp * self._band_weight(p, pulse_model)
            if not np.isfinite(w).all() or w.sum() <= 0:
                w = amp
            width = (w * sigma).sum() / w.sum()
        return tau_c, p.alpha_sc, float(width), p.n_components

    def _sample_params(self, sim: FRBSimulator, rng: np.random.Generator, allow_multicomponent: bool = True):
        """
        Burst parameters: everything except the components is drawn by the simulator
        (as a single-component burst); the number of components comes from
        cfg.multicomponent_prob / cfg.max_sim_components and the scattering index from
        cfg.alpha_range.  Extra components follow the simulator's own recipe:
        2-10 samples apart, log-uniform widths, amplitudes 0.4-1, downward drift.
        """
        c = self.cfg
        kw = dict(c.sample_kwargs)
        allow = kw.pop("allow_multicomponent", True) and allow_multicomponent
        p = sim.pulse_model.sample_params(rng, allow_multicomponent=False, **kw)
        n_max = int(getattr(c, "max_sim_components", 4))
        if allow and n_max >= 2 and rng.random() < getattr(c, "multicomponent_prob", 0.3):
            self._add_components(p, int(rng.integers(2, n_max + 1)), sim.pulse_model, rng, kw.get("sigma_range"))
        if c.alpha_range is not None:
            p.alpha_sc = float(rng.uniform(*c.alpha_range))
        return p

    @staticmethod
    def _add_components(p, n: int, pm, rng: np.random.Generator, sigma_range=None):
        """Turn the single-component burst p into an n-component one, kept inside the window."""
        dt, window = pm.dt, pm.n_time * pm.dt
        lo_s, hi_s = sigma_range or (0.3 * dt, 5 * dt)
        first = p.t0[0]
        # gaps of 2-10 samples, shrunk if needed so the last component starts before 85% of the window
        max_gap = min(10 * dt, max(0.85 * window - first, 2 * dt * (n - 1)) / (n - 1))
        min_gap = min(2 * dt, max_gap)
        t0 = [first]
        for _ in range(n - 1):
            t0.append(t0[-1] + rng.uniform(min_gap, max_gap))
        bw = pm.f_hi - pm.f_lo
        f0, span = p.f_peak[0], t0[-1] - t0[0]
        drift = -rng.uniform(0, (f0 - (pm.f_lo + 0.05 * bw)) / span) if span > 0 else 0.0
        p.t0 = [float(t) for t in t0]
        p.sigma = [float(s) for s in np.exp(rng.uniform(np.log(lo_s), np.log(hi_s), n))]
        p.amp = [float(a) for a in rng.uniform(0.4, 1.0, n)]
        p.f_peak = [float(f0 + drift * (t - t0[0])) for t in t0]
        p.n_components = n
        p.drift_rate = float(drift)

    def _generate(self, sim: FRBSimulator, rng: np.random.Generator):
        """Draw one (spectrum, FRBParams) pair, retrying up to 100 times if the burst falls in masked channels.
        """
        c = self.cfg
        sim.rng = rng
        for _ in range(100):
            try:
                if c.alpha_range is None:      # let the simulator draw everything itself
                    return sim.generate(snr_range=c.snr_range,
                                        no_rfi_probability=c.no_rfi_probability,
                                        **c.sample_kwargs)
                return sim.generate(params=self._sample_params(sim, rng), snr_range=c.snr_range,
                                    no_rfi_probability=c.no_rfi_probability)
            except (RuntimeError, ValueError):
                continue       # e.g. the burst fell in masked channels: draw again
        raise RuntimeError("The simulator failed 100 times in a row; check the noise data.")

    # ------------------------------------------------------------------ #
    def make_batch(self, rng: np.random.Generator) -> dict:
        """Simulate one batch.

        All bursts in a batch share one time resolution.  In "per_batch" length mode they
        also share one window length; in "per_sample" mode shorter bursts are zero-padded
        and flagged in `pad_mask`.  See the module docstring for the returned fields.
        """
        c, B, nF = self.cfg, self.batch_size, self.n_chan
        dt = float(rng.choice(np.asarray(c.dt_choices, dtype=np.float64)))
        if c.length_mode == "per_batch":
            lengths = [int(rng.integers(c.t_min, c.t_max + 1))] * B
        else:
            lengths = [int(v) for v in rng.integers(c.t_min, c.t_max + 1, size=B)]
        T = max(lengths)

        x = np.zeros((B, 1, nF, T), dtype=np.float32)
        ts = np.zeros((B, T), dtype=np.float32)
        pad = np.ones((B, T), dtype=bool)
        meta = np.tile(metadata_row(dt, c.f_lo, c.f_hi, nF), (B, 1))
        tau = np.zeros(B, dtype=np.float32)
        alpha = np.zeros(B, dtype=np.float32)
        width = np.zeros(B, dtype=np.float32)
        ncomp = np.zeros(B, dtype=np.int64)
        snr = np.zeros(B, dtype=np.float32)

        for i, n in enumerate(lengths):
            sim = self._simulator(n, dt)
            data, p = self._generate(sim, rng)
            norm, valid = normalize_dynspec(data, c.norm_off_pulse_bins)
            x[i, 0, :, :n] = norm
            ts[i, :n] = band_profile(norm, valid)
            pad[i, :n] = False
            tau[i], alpha[i], width[i], ncomp[i] = self._labels(p, sim.pulse_model)
            snr[i] = p.snr

        return {
            "dynspec": torch.from_numpy(x),
            "ts": torch.from_numpy(ts),
            "pad_mask": torch.from_numpy(pad),
            "meta": torch.from_numpy(meta),
            "targets": {
                "tau_ms": torch.from_numpy(tau),
                "alpha": torch.from_numpy(alpha),
                "width_ms": torch.from_numpy(width),
                "n_comp": torch.from_numpy(ncomp),
            },
            "snr": torch.from_numpy(snr),
        }

    def __iter__(self):
        """Yield batches indefinitely.  The random stream depends on (seed, worker id), so workers never repeat each other.
        """
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, worker_id])
        while True:
            yield self.make_batch(rng)

    # ------------------------------------------------------------------ #
    def fixed_batches(self, n_batches: int) -> list:
        """A reproducible list of batches (validation / test sets), built in this process."""
        rng = np.random.default_rng([self.seed, 1_000_003])
        return [self.make_batch(rng) for _ in range(n_batches)]

    def sample_labels(self, n: int):
        """
        Draw labels only (no spectra are rendered) to fit the model's normalisers.
        Returns (meta [n, 5], targets dict), as expected by model.fit_normalisers.
        """
        c = self.cfg
        rng = np.random.default_rng([self.seed, 2_000_003])
        meta = np.zeros((n, 5), dtype=np.float32)
        tau, alpha, width = (np.zeros(n, dtype=np.float32) for _ in range(3))
        ncomp = np.zeros(n, dtype=np.int64)
        for i in range(n):
            dt = float(rng.choice(np.asarray(c.dt_choices, dtype=np.float64)))
            sim = self._simulator(int(rng.integers(c.t_min, c.t_max + 1)), dt)
            p = self._sample_params(sim, rng)
            meta[i] = metadata_row(dt, c.f_lo, c.f_hi, self.n_chan)
            tau[i], alpha[i], width[i], ncomp[i] = self._labels(p, sim.pulse_model)
        self._sims = {}        # keep the dataset light when it is copied to the workers
        return torch.from_numpy(meta), {
            "tau_ms": torch.from_numpy(tau), "alpha": torch.from_numpy(alpha),
            "width_ms": torch.from_numpy(width), "n_comp": torch.from_numpy(ncomp),
        }
