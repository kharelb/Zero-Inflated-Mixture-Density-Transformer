"""
Simulate a test set of bursts with known parameters, written in the two formats needed to compare ZI-MDT with
`fitburst` (Section 3.6 of the paper).

    python scripts/make_fitburst_testset.py --n 400 --out-dir fitburst_test/alpha4 --data-dir <noise spectra> \
        --clean --single-component --guess blind --raw-input --baseline-frac 0.1 --alpha-fixed 4

Output (in `--out-dir`)
    npy/burst_00000.npy   the dynamic spectrum, shape (n_chan, n_time), as `python -m zimdt.predict` expects
    npz/burst_00000.npz   the same burst in fitburst's "generic" format: data_full, metadata, burst_parameters
                          (the initial guesses)
    truth.csv             the injected parameters of every burst, in the network's and in fitburst's conventions

The bursts come from the training simulator (the same real noise, RFI masks, scattering-time range and S/N range)
with a seed that training never used.  Options that matter for the comparison:

    --clean             no scintillation and no Gaussian-limited spectra, so every pulse is inside the fitburst model
    --single-component  one component per burst
    --alpha-fixed A     inject every burst with scattering index A (default: drawn from the training range)
    --guess blind       initial guesses from the data alone (peak of the band-averaged profile, a one-sample width,
                        spectral index 0 and running -4); 'perturbed' and 'truth' start from the injected values
    --raw-input         give fitburst the baseline-subtracted spectrum in its original units.  The default divides
                        every channel by its noise sigma, which varies by a factor of ~10 across the real band and
                        turns the burst spectrum into a shape fitburst's smooth spectral model cannot reproduce
                        (about half of the pulse is then unexplained even at the true parameters; see
                        `fb_mismatch_after_norm` in truth.csv)
    --baseline-frac F   with --raw-input, subtract each channel's median over the first fraction F of the window.  The
                        median over the whole window is pulled up when a long scattering tail fills the window,
                        which biases tau low by 5-15% for the longest tails

Conventions used for fitburst (checked against its code)
    * freqs_bin0 is the lower edge of channel 0; channels are written in ascending frequency.
    * times start at 0 s.  Arrival times of the simulator refer to the sample centres, fitburst's to the sample start.
    * is_dedispersed is True and dm is the full DM, so the pipeline fits a DM offset starting from 0.
    * ref_freq is the frequency the simulator's scattering time refers to (the lower band edge).
    * scattering_index is negative in fitburst (tau ~ nu ** index), so it is -alpha.
    * spectral_index and spectral_running use fitburst's form exp(i*L + r*L^2) with L = ln(nu / ref_freq).
    * fb_model_mismatch in truth.csv is the fraction (rms) of the noise-free pulse that fitburst's model cannot
      reproduce even at the true parameters (0 = perfect).
"""

import argparse
import csv
import math
import warnings
from pathlib import Path

import numpy as np

from zimdt.config import DataConfig, model_config, tau_ref_freq
from zimdt.dataset import OnTheFlyFRBDataset, build_noise_model, normalize_dynspec, resolve_n_chan

try:
    from fitburst.analysis.model import SpectrumModeler
    HAVE_FITBURST = True
except ImportError:            # files can still be written; amplitudes are then rough
    HAVE_FITBURST = False

MJD0 = 60000.0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def channel_sigma(data, off_pulse_bins=None):
    """Per-channel robust noise sigma and validity, exactly as normalize_dynspec computes them."""
    x = np.asarray(data, dtype=np.float64)
    valid = np.isfinite(x) & (x != 0)
    ref, rv = (x, valid) if not off_pulse_bins else (x[:, :off_pulse_bins], valid[:, :off_pulse_bins])
    ref = np.where(rv, ref, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(ref, axis=1)
            sig = 1.4826 * np.nanmedian(np.abs(ref - med[:, None]), axis=1)
    good = np.isfinite(med) & np.isfinite(sig) & (sig > 1e-10)
    return np.where(good, sig, np.inf), valid & good[:, None]


def fit_rpl(freqs, env, ref_freq):
    """Fit ln(env) = a + i*L + r*L^2, L = ln(nu/ref), weighted by env.  Returns (i, r)."""
    env = np.asarray(env, dtype=np.float64)
    w = env / env.max()
    keep = w > 1e-6
    if keep.sum() < 3:
        return 0.0, 0.0
    L = np.log(freqs[keep] / ref_freq)
    A = np.stack([np.ones_like(L), L, L ** 2], axis=1) * w[keep, None]
    b = np.log(env[keep]) * w[keep]
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(coef[1]), float(coef[2])


def fitburst_components(freqs_mhz, times_s, params, dm_incoherent, upsample_time):
    """fitburst model of each component separately, with amplitude 10**0 = 1."""
    out = []
    for k in range(len(params["arrival_time"])):
        single = {key: [val[k]] for key, val in params.items()}
        single["amplitude"] = [0.0]
        m = SpectrumModeler(freqs_mhz, times_s, dm_incoherent=dm_incoherent,
                            factor_time_upsample=upsample_time, num_components=1,
                            is_dedispersed=True, verbose=False)
        m.update_parameters(single)
        out.append(m.compute_model())
    return out


def project(signal, comps, use):
    """Least-squares amplitudes of the component models, and the unexplained fraction."""
    A = np.stack([c[use].ravel() for c in comps], axis=1)
    y = signal[use].ravel()
    amps = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ amps
    mismatch = float(np.sqrt((resid ** 2).sum() / max((y ** 2).sum(), 1e-30)))
    return amps, mismatch


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():

    """Simulate the bursts and write them, with their truth table, in the formats of the network and of fitburst."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500, help="number of bursts")
    ap.add_argument("--out-dir", default="fitburst_test")
    ap.add_argument("--seed", type=int, default=777, help="independent of the training/validation seeds")
    ap.add_argument("--n-time", type=int, default=None,
                    help="fixed number of time samples (default: drawn from t_min..t_max as in training)")
    ap.add_argument("--data-dir", default=None, help="override config data_dir ('' = Gaussian noise, no RFI)")
    ap.add_argument("--clean", action="store_true",
                    help="no scintillation and no Gaussian-envelope spectra (shapes fitburst can model)")
    ap.add_argument("--single-component", action="store_true", help="one component per burst")
    ap.add_argument("--guess", choices=["perturbed", "truth", "blind"], default="perturbed",
                    help="initial guesses written for fitburst: perturbed truth (default), the truth, or 'blind' "
                         "(from the data alone: peak of the band-averaged profile, a one-sample width, generic spectrum; "
                         "needs --single-component)")
    ap.add_argument("--raw-input", action="store_true",
                    help="write fitburst the baseline-subtracted spectrum in its original units, without dividing "
                         "each channel by its noise sigma (the per-channel sigma varies by a factor of ~10 across the "
                         "band, which turns the burst spectrum into something fitburst's smooth model cannot "
                         "represent; its channel weights already account for the noise)")
    ap.add_argument("--snr-range", type=float, nargs=2, default=None,
                    help="override the S/N range of the injected bursts (training range by default)")
    ap.add_argument("--baseline-frac", type=float, default=None,
                    help="with --raw-input: subtract each channel's median over the first this-fraction of the "
                         "window (the pre-burst samples) instead of its median over the whole window, which is "
                         "pulled up when a scattering tail fills the window")
    ap.add_argument("--alpha-fixed", type=float, default=None,
                    help="inject every burst with this scattering index instead of drawing it from the training range")
    ap.add_argument("--guess-alpha", type=float, default=4.0,
                    help="scattering index used as the initial guess in 'perturbed' mode (written as negative)")
    ap.add_argument("--upsample-time", type=int, default=8,
                    help="fitburst time upsampling used to compute amplitudes; use the same with --upsample_time")
    args = ap.parse_args()

    cfg = DataConfig()
    if args.alpha_fixed is not None:
        cfg.alpha_range = (args.alpha_fixed, args.alpha_fixed)
    if args.snr_range is not None:
        cfg.snr_range = tuple(args.snr_range)
    if args.guess == "blind" and not args.single_component:
        raise SystemExit("--guess blind needs --single-component")
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir or None
    noise = build_noise_model(cfg)
    n_chan = resolve_n_chan(cfg, noise)
    cfg.n_chan = n_chan
    ds = OnTheFlyFRBDataset(cfg, n_chan, 1, noise, seed=args.seed)
    mcfg = model_config(n_chan, cfg.descending, cfg)
    f_label = tau_ref_freq(cfg)
    f_centre = 0.5 * (cfg.f_lo + cfg.f_hi)
    alpha_range = getattr(cfg, "alpha_range", None)

    out = Path(args.out_dir)
    (out / "npy").mkdir(parents=True, exist_ok=True)
    (out / "npz").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([args.seed, 31337])

    if not HAVE_FITBURST:
        print("[warn] fitburst is not importable here: amplitudes will be rough and "
              "fb_model_mismatch will be empty.")
    print(f"[info] {args.n} bursts, {n_chan} channels, {cfg.f_lo:g}-{cfg.f_hi:g} MHz, "
          f"scattering time label at {f_label:g} MHz, index range {alpha_range}, "
          f"clean={args.clean}, single_component={args.single_component}, guesses={args.guess}")

    rows = []
    for i in range(args.n):
        T = int(args.n_time) if args.n_time else int(rng.integers(cfg.t_min, cfg.t_max + 1))
        dt = float(rng.choice(np.asarray(cfg.dt_choices, dtype=np.float64)))     # ms
        sim = ds._simulator(T, dt)
        sim.rng = rng
        pm = sim.pulse_model

        # ---- draw a burst exactly as training does (plus the optional restrictions) ----
        kw = dict(cfg.sample_kwargs)
        if args.single_component:
            kw["allow_multicomponent"] = False
        for _ in range(1000):
            p = ds._sample_params(sim, rng, allow_multicomponent=not args.single_component)
            if args.clean:
                p.scint_bw, p.scint_mod = 0.0, 0.0
                if p.bw_env > 0:
                    continue
            try:
                data, p, parts = sim.generate(params=p, snr_range=cfg.snr_range,
                                              no_rfi_probability=cfg.no_rfi_probability, return_parts=True)
                break
            except (RuntimeError, ValueError):
                continue
        else:
            raise RuntimeError("could not generate a burst; check the noise data")

        name = f"burst_{i:05d}"
        np.save(out / "npy" / f"{name}.npy", data)

        # ---- network-convention labels (identical to training) ----
        tau_lab, alpha, width_lab, n_comp = ds._labels(p, pm)
        tau_c = tau_lab * (f_centre / f_label) ** (-alpha)
        resolved = (tau_c >= mcfg["resolved_min_samples"] * dt) and \
                   (tau_c >= mcfg["resolved_min_width_frac"] * width_lab)

        # ---- fitburst file ----
        norm, valid = normalize_dynspec(data, cfg.norm_off_pulse_bins)
        sig, _ = channel_sigma(data, cfg.norm_off_pulse_bins)
        signal = np.where(valid, parts["pulse"] / sig[:, None], 0.0)    # noise-free part, same units
        freqs = pm.freqs.copy()
        with np.errstate(invalid="ignore"):
            fb_in = np.where(valid, norm * sig[:, None], 0.0) if args.raw_input else norm
        if args.raw_input and args.baseline_frac:
            n0 = max(int(args.baseline_frac * T), 8)
            pre = np.where(valid[:, :n0], np.asarray(data, dtype=np.float64)[:, :n0], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                base = np.nanmedian(pre, axis=1)
            base = np.where(np.isfinite(base), base, 0.0)
            fb_in = np.where(valid, np.asarray(data, dtype=np.float64) - base[:, None], 0.0)
        if cfg.descending:                     # fitburst expects ascending channels
            norm, valid, signal, freqs, fb_in = norm[::-1], valid[::-1], signal[::-1], freqs[::-1], fb_in[::-1]
        bad = np.where(~valid.all(axis=1))[0]
        use = np.ones(n_chan, dtype=bool)
        use[bad] = False
        chan_bw = (cfg.f_hi - cfg.f_lo) / n_chan
        times_s = np.arange(T, dtype=np.float64) * dt / 1000.0
        nu_ref = float(pm.nu_ref)
        K = p.n_components

        spec = [fit_rpl(freqs, pm._spectral_envelope(p.f_peak[k], p.bw_env, p.spectral_index,
                                                       p.spectral_running), nu_ref) for k in range(K)]
        truth = {
            # simulator samples are centred at (j + 0.5) dt, fitburst's at j * dt
            "arrival_time": [(p.t0[k] - 0.5 * dt) / 1000.0 for k in range(K)],
            "burst_width": [p.sigma[k] / 1000.0 for k in range(K)],
            "dm": [p.dm_err] * K,                             # offset, as fitburst fits it
            "dm_index": [-2.0] * K,
            "ref_freq": [nu_ref] * K,
            "scattering_index": [-p.alpha_sc] * K,
            "scattering_timescale": [p.tau_ref / 1000.0] * K,  # at nu_ref
            "spectral_index": [s[0] for s in spec],
            "spectral_running": [s[1] for s in spec],
        }

        mismatch = mismatch_norm = float("nan")
        if HAVE_FITBURST and use.any():
            comps = fitburst_components(freqs, times_s, truth, float(p.dm), args.upsample_time)
            # shape agreement on the signal itself, and on the signal as normalisation leaves it
            raw = np.where(valid, parts["pulse"], 0.0)
            if cfg.descending:
                raw = raw[::-1]
            amps_raw, mismatch = project(raw, comps, use)
            amps, mismatch_norm = project(signal, comps, use)
            # fitburst's amplitude can legitimately be tiny (a narrow-band spectrum peaks far above 1
            # inside the band), so only non-positive values are invalid
            amps_use = amps_raw if args.raw_input else amps
            truth["amplitude"] = [math.log10(a) if a > 0 else float("nan") for a in amps_use]
        else:
            peak = max(float(norm[use].mean(axis=0).max()) if use.any() else 1.0, 1e-3)
            truth["amplitude"] = [math.log10(peak)] * K

        if args.guess == "truth":
            guess = {k: list(v) for k, v in truth.items()}
        elif args.guess == "blind":
            prof = fb_in[use].mean(axis=0)
            peak_bin = int(np.argmax(np.convolve(prof, np.ones(3) / 3.0, mode="same")))
            guess = {
                "amplitude": [math.log10(max(float(prof.max()), 1e-3))],
                "arrival_time": [peak_bin * dt / 1000.0],
                "burst_width": [dt / 1000.0],
                "dm": [0.0],
                "dm_index": [-2.0],
                "ref_freq": [nu_ref],
                "scattering_index": [-4.0],
                "scattering_timescale": [0.0],
                "spectral_index": [0.0],
                "spectral_running": [-4.0],
            }
        else:
            g = lambda s: float(np.exp(rng.normal(0.0, s)))
            guess = {
                "amplitude": [a + rng.normal(0.0, 0.1) for a in truth["amplitude"]],
                "arrival_time": [t + rng.normal(0.0, 1.0) * dt / 1000.0 for t in truth["arrival_time"]],
                "burst_width": [w * g(0.3) for w in truth["burst_width"]],
                "dm": [0.0] * K,
                "dm_index": [-2.0] * K,
                "ref_freq": [nu_ref] * K,
                "scattering_index": [-args.guess_alpha] * K,
                "scattering_timescale": [truth["scattering_timescale"][0] * g(0.4)] * K,
                "spectral_index": [s + rng.normal(0.0, 1.0) for s in truth["spectral_index"]],
                "spectral_running": [r * g(0.3) for r in truth["spectral_running"]],
            }
        guess_file = dict(guess)
        guess_file["dm"] = [float(p.dm)] * K        # full DM: fitburst turns it into an offset of 0

        metadata = {
            "bad_chans": [int(c) for c in bad],
            "freqs_bin0": float(freqs[0] - 0.5 * chan_bw),     # lower edge of channel 0
            "is_dedispersed": True,
            "num_freq": int(n_chan),
            "num_time": int(T),
            "times_bin0": MJD0,
            "res_freq": float(chan_bw),
            "res_time": float(dt / 1000.0),
        }
        np.savez(out / "npz" / f"{name}.npz", data_full=fb_in.astype(np.float32 if not args.raw_input else np.float64),
                 metadata=metadata, burst_parameters=guess_file)

        j = lambda v: ";".join(f"{x:.8g}" for x in v)
        rows.append({
            "name": name, "snr": round(p.snr, 4), "n_time": T, "dt_ms": dt,
            "n_bad_chans": len(bad),
            # network conventions (what predict.py outputs)
            "tau_ms_label": tau_lab, "tau_label_ref_mhz": f_label,
            "alpha": alpha, "width_ms_label": width_lab, "n_comp": n_comp, "resolved": int(resolved),
            # fitburst conventions
            "fb_ref_freq_mhz": nu_ref,
            "fb_scattering_timescale_s": truth["scattering_timescale"][0],
            "fb_scattering_index": truth["scattering_index"][0],
            "fb_burst_width_s": j(truth["burst_width"]),
            "fb_arrival_time_s": j(truth["arrival_time"]),
            "fb_amplitude": j(truth["amplitude"]),
            "fb_spectral_index": j(truth["spectral_index"]),
            "fb_spectral_running": j(truth["spectral_running"]),
            "dm_total": p.dm, "dm_offset_true": p.dm_err,
            "fb_model_mismatch": mismatch,
            "fb_mismatch_after_norm": mismatch_norm,
            # simulator extras fitburst does not model
            "scintillation": int(p.scint_mod > 0 and p.scint_bw > 0),
            "gaussian_envelope": int(p.bw_env > 0),
        })
        if (i + 1) % 50 == 0 or i + 1 == args.n:
            print(f"  {i + 1} / {args.n}", flush=True)

    with open(out / "truth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})

    res = np.array([r["resolved"] for r in rows], dtype=bool)
    print(f"[done] {len(rows)} bursts in {out}/ ; resolved fraction {res.mean():.2f}")
    for key, what in (("fb_model_mismatch", "of the simulated pulse"),
                      ("fb_mismatch_after_norm", "of the pulse after per-channel normalisation")):
        mm = np.array([r[key] for r in rows], dtype=float)
        if np.isfinite(mm).any():
            print(f"[done] part {what} fitburst cannot reproduce at the true parameters: "
                  f"median {np.nanmedian(mm):.3f}, 90th percentile {np.nanpercentile(mm, 90):.3f}")
    bad_amp = sum(1 for r in rows if not np.isfinite(float(r["fb_amplitude"].split(";")[0])))
    if bad_amp:
        print(f"[warn] {bad_amp} bursts have no valid amplitude (non-positive projection); check them by hand")


if __name__ == "__main__":
    main()
