"""
Synthetic telescope-like FRB dynamic spectra for ML training (single file).

    data = N + A * S

    N : noise built from real off-pulse statistics (per-channel baseline and
        sigma, real RFI masks), or plain unit Gaussian noise if no real data
        is supplied
    S : noise-free dedispersed FRB pulse (scattering, DM smearing, residual DM,
        spectral shape, scintillation, multiple components)
    A : amplitude solved so the burst has the requested S/N

The output size is free: any n_time, and any n_chan (real noise profiles are
resampled in frequency when n_chan differs from the real data).

Quick start
-----------
    sim = FRBSimulator.from_directory("path/to/spectra", n_time=512, seed=0)
    data, labels = sim.generate()
    X, labels = sim.generate_batch(1000)

    # without real data (unit Gaussian noise, no masks)
    sim = FRBSimulator(n_chan=256, n_time=300)

Conventions
-----------
- Frequencies in MHz, times in ms. tau_ref and t0 are referenced to nu_ref
  (default band centre: 600 MHz for 400-800 MHz).
- Array shape (n_chan, n_time). descending=False means channel 0 is the LOWEST
  frequency; set descending=True if channel 0 of your real data is the highest.
- Masked pixels are exactly 0 in the output, as in the real data.
- S/N: boxcar S/N of the frequency-averaged profile (signal summed over the
  samples above half maximum, divided by the noise std of that sum).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import erfc, erfcx

K_DM = 4.148808e6  # ms MHz^2 pc^-1 cm^3


# ============================================================================
# Noise
# ============================================================================

class NoiseModel:
    """Channel-dependent Gaussian noise with real masks, for any output size.

    spectra : iterable of real dynamic spectra (n_chan, n_time_real). Zeros and
              non-finite values are treated as masked. The first
              `off_pulse_end` time bins are assumed burst-free and are used to
              measure each channel's baseline (median) and sigma (1.4826 * MAD).
              If None/empty, the model falls back to unit Gaussian noise.
    """

    def __init__(self, spectra=None, off_pulse_end=60, min_valid_fraction=0.8):
        """Measure each real spectrum's per-channel noise level and RFI mask.

        Spectra that are not 2-D, have no more than `off_pulse_end` time bins, or have a
        different channel count from the first usable spectrum are skipped.  A channel is
        reliable only if at least `min_valid_fraction` of its off-pulse samples are valid;
        unreliable channels are filled with the population median when noise is generated.
        """
        self.mu, self.sigma, self.masks = [], [], []
        self.nf = None

        for ds in (spectra if spectra is not None else []):
            ds = np.asarray(ds)
            if ds.ndim != 2 or ds.shape[1] <= off_pulse_end:
                continue
            if self.nf is None:
                self.nf = ds.shape[0]
            if ds.shape[0] != self.nf:
                continue

            valid = np.isfinite(ds) & (ds != 0)
            off = ds[:, :off_pulse_end].astype(np.float64)
            off_valid = valid[:, :off_pulse_end]
            good = off_valid.mean(axis=1) >= min_valid_fraction

            mu = np.zeros(self.nf)
            sigma = np.zeros(self.nf)
            if good.any():
                x = np.where(off_valid[good], off[good], np.nan)
                med = np.nanmedian(x, axis=1)
                mu[good] = med
                sigma[good] = 1.4826 * np.nanmedian(np.abs(x - med[:, None]), axis=1)
            good &= np.isfinite(sigma) & (sigma > 1e-10)
            if not good.any():
                continue

            self.mu.append(np.where(good, mu, np.nan))
            self.sigma.append(np.where(good, sigma, np.nan))
            self.masks.append(valid & good[:, None])

        self.n_profiles = len(self.mu)
        self.is_empirical = self.n_profiles > 0
        if not self.is_empirical:
            return

        self.mu = np.stack(self.mu)          # (P, nf), NaN where unreliable
        self.sigma = np.stack(self.sigma)

        # population medians per channel: used to fill unreliable channels
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pop_mu = np.nanmedian(self.mu, axis=0)
                pop_sigma = np.nanmedian(self.sigma, axis=0)
        pop_mu = np.where(np.isfinite(pop_mu), pop_mu, np.nanmedian(self.mu))
        pop_sigma = np.where(np.isfinite(pop_sigma), pop_sigma, np.nanmedian(self.sigma))
        self.mu_filled = np.where(np.isfinite(self.mu), self.mu, pop_mu)
        self.sigma_filled = np.where(np.isfinite(self.sigma), self.sigma, pop_sigma)

    def generate(self, n_chan, n_time, rng, no_rfi_probability=0.3):
        """Return (noise, chan_std, mask).

        noise    : (n_chan, n_time) float64, exactly 0 where masked
        chan_std : (n_chan,) noise sigma per channel, 0 for fully masked channels
        mask     : (n_chan, n_time) bool, True = valid pixel

        With probability `no_rfi_probability` the mask is dropped (clean,
        fully populated band); otherwise a real observation's mask is applied.
        """
        z = rng.standard_normal((n_chan, n_time))
        if not self.is_empirical:
            return z, np.ones(n_chan), np.ones((n_chan, n_time), dtype=bool)

        i = int(rng.integers(self.n_profiles))
        mu, sigma = self.mu_filled[i], self.sigma_filled[i]

        if rng.random() < no_rfi_probability:
            mask = np.ones((self.nf, n_time), dtype=bool)
        else:
            real = self.masks[i]
            nt_real = real.shape[1]
            # any length: start at a random column and wrap around
            cols = (int(rng.integers(nt_real)) + np.arange(n_time)) % nt_real
            mask = real[:, cols]

        if n_chan != self.nf:
            # resample in frequency: interpolate statistics, nearest row for mask
            pos = (np.arange(n_chan) + 0.5) * self.nf / n_chan - 0.5
            src = np.arange(self.nf)
            mu = np.interp(pos, src, mu)
            sigma = np.interp(pos, src, sigma)
            mask = mask[np.clip(np.rint(pos).astype(int), 0, self.nf - 1)]

        noise = (mu[:, None] + sigma[:, None] * z) * mask
        chan_std = sigma * mask.any(axis=1)
        return noise, chan_std, mask


# ============================================================================
# Pulse
# ============================================================================

@dataclass
class FRBParams:
    """Ground-truth parameters of one burst (the labels)."""
    t0: list = field(default_factory=list)       # ms, arrival time at nu_ref
    sigma: list = field(default_factory=list)    # ms, intrinsic Gaussian sigma
    amp: list = field(default_factory=list)      # relative fluence per component
    f_peak: list = field(default_factory=list)   # MHz, spectral peak per component

    n_components: int = 1
    dm: float = 500.0              # pc cm^-3, total DM (sets intra-channel smearing)
    dm_err: float = 0.0            # pc cm^-3, residual DM after dedispersion
    tau_ref: float = 0.0           # ms, scattering time at nu_ref
    alpha_sc: float = 4.0          # scattering index
    spectral_index: float = 0.0
    spectral_running: float = 0.0
    bw_env: float = 0.0            # MHz, Gaussian envelope sigma (0 = off)
    scint_bw: float = 0.0          # MHz, scintillation bandwidth (0 = off)
    scint_mod: float = 0.0         # scintillation modulation index
    drift_rate: float = 0.0        # MHz/ms
    snr: float = 0.0               # injected boxcar S/N (filled by FRBSimulator)

    def to_dict(self):
        """Return the parameters as a plain dictionary."""
        return asdict(self)


def exgauss(t, t0, sigma, tau):
    """Unit-area Gaussian N(t0, sigma^2) convolved with (1/tau) exp(-t/tau) H(t).

    Numerically stable for any tau/sigma; tends to the Gaussian as tau -> 0.
    """
    tau = np.maximum(tau, 1e-6 * sigma)
    u = (t - t0) / sigma
    z = (sigma / tau - u) / np.sqrt(2.0)
    pos = np.exp(-0.5 * u ** 2) * erfcx(np.clip(z, 0.0, None))
    with np.errstate(over="ignore", invalid="ignore"):
        neg = np.exp(sigma ** 2 / (2 * tau ** 2) - (t - t0) / tau) * erfc(
            np.clip(z, None, 0.0)
        )
    return np.where(z >= 0, pos, neg) / (2.0 * tau)


class PulseModel:
    """Noise-free dedispersed FRB pulse on an (n_chan, n_time) grid."""

    def __init__(self, n_chan, n_time, f_lo=400.0, f_hi=800.0, dt=0.98304,
                 nu_ref=None, native_chan_bw=400.0 / 16384, oversample=8,
                 descending=False):
        """Parameters
        ----------
        n_chan, n_time : int
            Output grid.
        f_lo, f_hi : float
            Band edges [MHz].
        dt : float
            Time sample [ms].
        nu_ref : float, optional
            Frequency [MHz] at which `tau_ref` and `t0` are defined (band centre if None).
        native_chan_bw : float
            Channel width [MHz] of the raw data; sets the intra-channel dispersion smearing.
        oversample : int
            Fine time samples per output sample, used to integrate the pulse over each bin.
        descending : bool
            True if channel 0 is the highest frequency.
        """
        self.n_chan, self.n_time, self.dt = n_chan, n_time, dt
        self.f_lo, self.f_hi = f_lo, f_hi
        self.chan_bw = (f_hi - f_lo) / n_chan
        self.freqs = f_lo + (np.arange(n_chan) + 0.5) * self.chan_bw
        if descending:
            self.freqs = self.freqs[::-1]
        self.nu_ref = nu_ref if nu_ref is not None else 0.5 * (f_lo + f_hi)
        self.native_chan_bw = native_chan_bw
        self.oversample = int(max(oversample, 1))
        self.times = (np.arange(n_time) + 0.5) * dt
        self._t_fine = (np.arange(n_time * self.oversample) + 0.5) * dt / self.oversample

    def _spectral_envelope(self, f_peak, bw_env, gamma, beta):
        """Per-channel spectral energy distribution of one component, peak-normalised to 1.

        A running power law exp((gamma + beta * ln(f / f_peak)) * ln(f / f_peak)), optionally
        multiplied by a Gaussian band limit of width `bw_env` [MHz].
        """
        lg = np.log(self.freqs / f_peak)
        env = np.exp((gamma + beta * lg) * lg)
        if bw_env > 0:
            env = env * np.exp(-0.5 * ((self.freqs - f_peak) / bw_env) ** 2)
        m = env.max()
        return env / m if m > 0 else env

    def _scintillation_gain(self, scint_bw, scint_mod, rng):
        """Per-channel multiplicative gain from diffractive scintillation, with unit mean.

        Smoothed Gaussian noise of correlation scale `scint_bw` [MHz] sets the log-gain, scaled
        by the modulation index `scint_mod`.  Returns ones when either is zero.
        """
        if scint_bw <= 0 or scint_mod <= 0:
            return np.ones(self.n_chan)
        white = rng.standard_normal(self.n_chan)
        s = gaussian_filter1d(white, max(scint_bw / self.chan_bw, 1e-3), mode="reflect")
        s = (s - s.mean()) / (s.std() + 1e-12)
        gain = np.exp(scint_mod * s)
        return gain / gain.mean()

    def pulse(self, p: FRBParams, rng) -> np.ndarray:
        """Dynamic spectrum S, shape (n_chan, n_time), peak-normalised to 1."""
        f = self.freqs
        tau_chan = p.tau_ref * (f / self.nu_ref) ** (-p.alpha_sc)
        delay = K_DM * p.dm_err * (f ** -2 - self.nu_ref ** -2)

        # boxcar smearing widths (ms) -> equivalent Gaussian sigma = W / sqrt(12)
        w_native = 2 * K_DM * abs(p.dm) * self.native_chan_bw / f ** 3
        w_resid = 2 * K_DM * abs(p.dm_err) * self.chan_bw / f ** 3
        smear_var = (w_native ** 2 + w_resid ** 2) / 12.0

        fine = np.zeros((self.n_chan, self._t_fine.size))
        for k in range(p.n_components):
            env = self._spectral_envelope(
                p.f_peak[k], p.bw_env, p.spectral_index, p.spectral_running
            )
            sig_eff = np.sqrt(p.sigma[k] ** 2 + smear_var)
            fine += p.amp[k] * env[:, None] * exgauss(
                self._t_fine[None, :],
                (p.t0[k] + delay)[:, None],
                sig_eff[:, None],
                tau_chan[:, None],
            )

        # integrate over each time sample
        dyn = fine.reshape(self.n_chan, self.n_time, self.oversample).mean(axis=2)
        dyn *= self._scintillation_gain(p.scint_bw, p.scint_mod, rng)[:, None]
        m = dyn.max()
        return dyn / m if m > 0 else dyn

    def _sample_spectral_shape(self, band_width, r):
        """Draw the spectral parameters of a burst.

        The shape is a pure power law (25%), a running power law (45%) or a power law with a
        Gaussian band limit (30%).  `band_width` [MHz] sets the range of the band limits.
        """
        mode = r.choice(["powerlaw", "running", "gauss_env"], p=[0.25, 0.45, 0.30])
        if mode == "powerlaw":
            return dict(spectral_index=float(r.normal(0, 3)),
                        spectral_running=0.0, bw_env=0.0)
        if mode == "running":
            beta = -float(np.exp(r.uniform(np.log(3), np.log(150))))
            return dict(spectral_index=float(r.normal(0, 1.5)),
                        spectral_running=beta, bw_env=0.0)
        return dict(spectral_index=float(r.normal(0, 1.5)), spectral_running=0.0,
                    bw_env=float(np.exp(r.uniform(np.log(0.1 * band_width),
                                                  np.log(1.0 * band_width)))))

    def sample_params(
        self,
        rng,
        allow_multicomponent=True,
        t0_frac=(0.20, 0.60),        # arrival time as a fraction of the window
        sigma_range=None,            # ms, intrinsic sigma, log-uniform
        tau_range=None,              # ms, tau at nu_ref, log-uniform
        dm_range=(100.0, 2000.0),    # pc cm^-3, log-uniform
        dm_err_std=0.1,              # pc cm^-3
    ) -> FRBParams:
        """Draw the parameters of one burst.

        Parameters
        ----------
        rng : numpy.random.Generator
        allow_multicomponent : bool
            With probability 0.3 the burst gets 2-4 components, a few samples apart and
            drifting down in frequency.
        t0_frac : (float, float)
            Arrival time of the first component, as a fraction of the window.
        sigma_range, tau_range : (float, float), optional
            Log-uniform ranges [ms] of the intrinsic Gaussian width and of the scattering
            time at `nu_ref`.  Defaults are set from the time sample.
        dm_range : (float, float)
            Log-uniform range of the total DM [pc cm^-3]; it only sets the intra-channel smearing.
        dm_err_std : float
            Standard deviation [pc cm^-3] of the residual DM error.

        The scattering index is drawn uniformly from 2-6 here; the training dataset replaces
        it with `DataConfig.alpha_range`.
        """
        r = rng
        T = self.n_time * self.dt
        sigma_range = sigma_range or (0.3 * self.dt, 5 * self.dt)
        tau_range = tau_range or (0.05 * self.dt, 10 * self.dt)

        n_comp = int(r.integers(2, 5)) if (allow_multicomponent and r.random() < 0.3) else 1

        t0 = [r.uniform(t0_frac[0] * T, t0_frac[1] * T)]
        for _ in range(n_comp - 1):
            t0.append(t0[-1] + r.uniform(2, 10) * self.dt)

        sigma = np.exp(r.uniform(np.log(sigma_range[0]), np.log(sigma_range[1]), n_comp))
        amp = r.uniform(0.4, 1.0, n_comp)

        bw = self.f_hi - self.f_lo
        f0 = r.uniform(self.f_lo + 0.15 * bw, self.f_hi - 0.15 * bw)
        if n_comp > 1:
            # downward drift, capped so the last component peaks inside the band
            span = t0[-1] - t0[0]
            drift = -r.uniform(0, (f0 - (self.f_lo + 0.05 * bw)) / span)
        else:
            drift = 0.0
        f_peak = [f0 + drift * (t - t0[0]) for t in t0]

        scint_on = r.random() < 0.5
        return FRBParams(
            t0=[float(x) for x in t0],
            sigma=[float(x) for x in sigma],
            amp=[float(x) for x in amp],
            f_peak=[float(x) for x in f_peak],
            n_components=n_comp,
            dm=float(np.exp(r.uniform(np.log(dm_range[0]), np.log(dm_range[1])))),
            dm_err=float(r.normal(0, dm_err_std)),
            tau_ref=float(np.exp(r.uniform(np.log(tau_range[0]), np.log(tau_range[1])))),
            alpha_sc=float(r.uniform(2.0, 6.0)),
            **self._sample_spectral_shape(bw, r),
            scint_bw=float(np.exp(r.uniform(np.log(2), np.log(80)))) if scint_on else 0.0,
            scint_mod=float(r.uniform(0.2, 1.0)) if scint_on else 0.0,
            drift_rate=float(drift),
        )


# ============================================================================
# S/N scaling
# ============================================================================

def scale_to_snr(pulse, chan_std, target_snr, mask=None):
    """Amplitude A such that A * pulse has the requested boxcar S/N."""
    chan_std = np.asarray(chan_std, dtype=np.float64)
    good = np.isfinite(chan_std) & (chan_std > 0)
    s = np.asarray(pulse, dtype=np.float64)
    if mask is not None:
        s = s * mask
        good = good & mask.any(axis=1)
    if not good.any():
        raise ValueError("No usable channels.")
    prof = s[good].mean(axis=0)
    noise_std = np.sqrt((chan_std[good] ** 2).sum()) / good.sum()
    peak = prof.max()
    if peak <= 0:
        raise ValueError("Pulse has no flux in the usable channels.")
    box = prof >= 0.5 * peak
    return target_snr * noise_std * np.sqrt(box.sum()) / prof[box].sum()


# ============================================================================
# Complete simulator
# ============================================================================

class FRBSimulator:
    """Noise + pulse -> telescope-like dynamic spectrum of any size.

    noise_model : NoiseModel built from real spectra, or None for unit
                  Gaussian noise with no masks
    n_chan      : output channels (default: same as the real data, else 256)
    n_time      : output time bins (any value)
    """

    def __init__(self, noise_model: NoiseModel | None = None, n_chan=None,
                 n_time=162, f_lo=400.0, f_hi=800.0, dt=0.98304, nu_ref=None,
                 native_chan_bw=400.0 / 16384, oversample=8, descending=False,
                 seed=None):
        """Build the noise model and the pulse model on one output grid.

        The arguments are described in the class docstring (`noise_model`, `n_chan`, `n_time`)
        and in `PulseModel` (band, sampling and smearing).  `seed` initialises the generator.
        """
        self.noise_model = noise_model if noise_model is not None else NoiseModel()
        if n_chan is None:
            n_chan = self.noise_model.nf if self.noise_model.is_empirical else 256
        self.n_chan, self.n_time = int(n_chan), int(n_time)
        self.pulse_model = PulseModel(
            self.n_chan, self.n_time, f_lo, f_hi, dt, nu_ref,
            native_chan_bw, oversample, descending,
        )
        self.freqs, self.times = self.pulse_model.freqs, self.pulse_model.times
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_directory(cls, data_dir, pattern="*.npy", off_pulse_end=60,
                       min_valid_fraction=0.8, **kwargs):
        """Build the noise model from every 2-D .npy spectrum in a folder."""
        spectra = []
        for path in sorted(Path(data_dir).glob(pattern)):
            ds = np.load(path, allow_pickle=False)
            if ds.ndim == 2:
                spectra.append(ds)
        noise = NoiseModel(spectra, off_pulse_end, min_valid_fraction)
        if not noise.is_empirical:
            raise ValueError(f"No usable spectra found in {data_dir}")
        return cls(noise, **kwargs)

    def generate(self, params: FRBParams | None = None, snr=None,
                 snr_range=(8.0, 100.0), no_rfi_probability=0.3,
                 return_parts=False, max_tries=20, **sample_kwargs):
        """Generate one burst.

        Returns (data, params), or with return_parts=True
        (data, params, parts) where parts = dict(pulse, noise, mask, chan_std)
        and pulse is the scaled, masked signal actually added.

        snr : fixed S/N; if None it is drawn log-uniformly from snr_range.
        Extra keyword arguments go to PulseModel.sample_params
        (t0_frac, sigma_range, tau_range, dm_range, dm_err_std, ...).
        """
        r = self.rng
        noise, chan_std, mask = self.noise_model.generate(
            self.n_chan, self.n_time, r, no_rfi_probability
        )
        target = float(snr) if snr is not None else float(
            np.exp(r.uniform(np.log(snr_range[0]), np.log(snr_range[1])))
        )

        for _ in range(max_tries):
            p = params if params is not None else self.pulse_model.sample_params(
                r, **sample_kwargs
            )
            S = self.pulse_model.pulse(p, r)
            try:
                A = scale_to_snr(S, chan_std, target, mask)
                break
            except ValueError:
                # burst fell entirely in masked channels: draw another one
                if params is not None:
                    raise
        else:
            raise RuntimeError("Could not place a burst in the unmasked band.")

        p.snr = target
        signal = np.where(mask, A * S, 0.0)
        data = (noise + signal).astype(np.float32)
        if return_parts:
            return data, p, dict(pulse=signal.astype(np.float32),
                                 noise=noise.astype(np.float32),
                                 mask=mask, chan_std=chan_std.astype(np.float32))
        return data, p

    def generate_batch(self, n, **kwargs):
        """Return (X [n, n_chan, n_time] float32, list of label dicts)."""
        X = np.empty((n, self.n_chan, self.n_time), dtype=np.float32)
        labels = []
        for i in range(n):
            X[i], p = self.generate(**kwargs)
            labels.append(p.to_dict())
        return X, labels
