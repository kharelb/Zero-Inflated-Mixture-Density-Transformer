"""
Fit every fitburst .npz file in a folder, with and without scattering, and
collect the results in one CSV.

    python scripts/run_fitburst.py --npz-dir fitburst_test/npz --out-csv fitburst_results.csv
    python scripts/run_fitburst.py --npz-dir fitburst_test/npz --out-csv fb.csv --workers 8 --fit-index

For each burst:

  Fit 1  no scattering: scattering_timescale is set to 0 (a pure Gaussian
         profile) and not fitted.
  Fit 2  with scattering: starts from the Fit 1 solution, scattering_timescale
         is fitted, starting at the Fit 1 burst width (--tau-start width, as in
         the usual fitburst workflow), at the guess stored in the .npz (--tau-start npz)
         or at a fixed value in seconds (--tau-start 0.01).  The scattering index is
         held at the value in the .npz (-4) unless --fit-index is given.
  F-test fitburst's compute_test_f on the two chi-squares, using the numbers of
         observations and fitted parameters fitburst reports for each fit.  A
         small p-value means scattering is significant.

Each burst is fitted in its own folder (work_dir/<name>/), because fitburst's
pipeline writes its JSON and plots into the current folder and names the Fit 1
output results_fitburst.json for every file.  The fitburst JSONs are kept there.
Bursts whose Fit 2 JSON already exists are not refitted (rerun to resume after
an interruption; --refit forces a new fit).

CSV columns (times in seconds, as fitburst reports them, plus ms copies of the
scattering time for comparison with the network):

  name, status, error, runtime_s
  fit1_chisq, fit1_num_obs, fit1_num_params, fit1_chisq_reduced
  fit2_chisq, fit2_num_obs, fit2_num_params, fit2_chisq_reduced, fit2_snr
  p_value_scattering
  scattering_timescale_s, scattering_timescale_err_s, ref_freq_mhz
  scattering_index, scattering_index_err   (negative: tau ~ nu ** index)
  tau_start_s, tau_flag                    where Fit 2 started, and a quality flag:
      ok             the fit moved and has a finite uncertainty smaller than the value
      unconstrained  uncertainty missing, not finite, or larger than the value
      not_moved      the result equals the starting value (the fit did not move)
  tau_ms, tau_ms_lo, tau_ms_hi             (fit +/- 1 sigma, in ms)
  n_components and, per component joined with ";":
  burst_width_s, arrival_time_s, amplitude, spectral_index, spectral_running
  (each with an _err column), dm_offset, dm_offset_err

An error column is empty when fitburst held that parameter fixed.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fitburst.analysis.stats import compute_test_f


def default_pipeline():


    """Path of the pipeline script of the installed fitburst package."""
    import fitburst
    return str(Path(fitburst.__file__).parent / "pipelines" / "fitburst_pipeline.py")


def run(cmd, cwd, log):
    """Run one fitburst call, appending its output to the burst's log file."""
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        res = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise RuntimeError(f"fitburst exited with code {res.returncode} (see {log})")


def first(x):


    """First element of a list, or the value itself."""
    return x[0] if isinstance(x, list) and x else x


def joined(values):


    """Join numbers into a ';'-separated string, one entry per component."""
    if values is None:
        return ""
    if not isinstance(values, list):
        values = [values]
    return ";".join("" if v is None else f"{v:.10g}" for v in values)


def tau_start_value(mode: str, npz: Path, width: float) -> float:


    """Starting scattering time [s] of Fit 2: the Fit 1 width, the guess stored in the .npz, or a number."""
    if mode == "width":
        return float(width)
    if mode == "npz":
        import numpy as np
        return float(first(np.load(npz, allow_pickle=True)["burst_parameters"].item()["scattering_timescale"]))
    return float(mode)


def tau_flag(tau, err, start):


    """Quality flag of a fitted tau: 'not_moved', 'unconstrained' (no usable uncertainty) or 'ok'."""
    if start and abs(tau - start) <= 1e-6 * abs(start):
        return "not_moved"
    if err is None or not (abs(err) < float("inf")) or err != err or abs(err) > abs(tau):
        return "unconstrained"
    return "ok"


def fit_one(npz: Path, args) -> dict:


    """Run the two fits and the F-test for one burst in its own folder; failures are returned as a row, not raised."""
    name = npz.stem
    work = Path(args.work_dir) / name
    work.mkdir(parents=True, exist_ok=True)
    local = work / npz.name
    if not local.exists():
        os.symlink(npz.resolve(), local)
    log = work / "fitburst.log"
    fit1_json = work / "results_fitburst_fit1.json"
    fit2_json = work / f"results_fitburst_{name}.json"
    row = {"name": name, "status": "ok", "error": ""}
    t0 = time.time()

    try:
        common = [sys.executable, args.pipeline, npz.name, "--ref_freq", str(args.ref_freq),
                  "--upsample_time", str(args.upsample_time)]
        if args.downsample_freq > 1:
            common += ["--downsample_freq", str(args.downsample_freq)]
        if args.downsample_time > 1:
            common += ["--downsample_time", str(args.downsample_time)]
        common += args.extra

        if args.refit or not fit1_json.exists():
            # ---- Fit 1: no scattering (tau = 0 gives fitburst's pure Gaussian profile) ----
            run(common + ["--scattering_timescale", "0.0"], work, log)
            os.replace(work / "results_fitburst.json", fit1_json)
        width = json.load(open(fit1_json))["model_parameters"]["burst_width"]
        tau_start = tau_start_value(args.tau_start, npz, first(width))
        if args.refit or not fit2_json.exists():

            # ---- Fit 2: with scattering, from the Fit 1 solution ----
            fit = ["scattering_timescale"] + (["scattering_index"] if args.fit_index else [])
            run(common + ["--fit"] + fit + ["--scattering_timescale", f"{tau_start:.10g}",
                          "--solution", fit1_json.name, "--outfile"], work, log)

        d1, d2 = json.load(open(fit1_json)), json.load(open(fit2_json))
        s1, s2 = d1["fit_statistics"], d2["fit_statistics"]
        mp, unc = d2["model_parameters"], s2.get("bestfit_uncertainties") or {}

        row.update({
            "fit1_chisq": s1["chisq_final"], "fit1_num_obs": s1["num_observations"],
            "fit1_num_params": s1["num_fit_parameters"], "fit1_chisq_reduced": s1["chisq_final_reduced"],
            "fit2_chisq": s2["chisq_final"], "fit2_num_obs": s2["num_observations"],
            "fit2_num_params": s2["num_fit_parameters"], "fit2_chisq_reduced": s2["chisq_final_reduced"],
            "fit2_snr": s2.get("snr", ""),
        })
        row["p_value_scattering"] = compute_test_f(
            chisq_1=s2["chisq_final"], chisq_2=s1["chisq_final"],
            num_fit_parameters_1=s2["num_fit_parameters"], num_fit_parameters_2=s1["num_fit_parameters"],
            num_observations_1=s2["num_observations"], num_observations_2=s1["num_observations"],
        )

        tau, tau_err = first(mp["scattering_timescale"]), first(unc.get("scattering_timescale"))
        row.update({
            "scattering_timescale_s": tau, "scattering_timescale_err_s": tau_err if tau_err is not None else "",
            "ref_freq_mhz": first(mp["ref_freq"]),
            "scattering_index": first(mp["scattering_index"]),
            "scattering_index_err": first(unc.get("scattering_index")) if unc.get("scattering_index") else "",
            "tau_start_s": tau_start,
            "tau_flag": tau_flag(tau, tau_err, tau_start),
            "tau_ms": 1e3 * tau,
            "tau_ms_lo": 1e3 * (tau - tau_err) if tau_err is not None else "",
            "tau_ms_hi": 1e3 * (tau + tau_err) if tau_err is not None else "",
            "n_components": len(mp["burst_width"]),
            "dm_offset": first(mp["dm"]),
            "dm_offset_err": first(unc.get("dm")) if unc.get("dm") else "",
        })
        for key in ("burst_width", "arrival_time", "amplitude", "spectral_index", "spectral_running"):
            suffix = "_s" if key in ("burst_width", "arrival_time") else ""
            row[key + suffix] = joined(mp.get(key))
            row[key + "_err" + suffix] = joined(unc.get(key))
        if not args.keep_plots:
            for png in work.glob("*.png"):
                png.unlink()
    except Exception as exc:                       # keep going; the burst is reported as failed
        row["status"], row["error"] = "failed", str(exc)[:300]
    row["runtime_s"] = round(time.time() - t0, 1)
    return row


COLUMNS = [
    "name", "status", "error", "runtime_s",
    "fit1_chisq", "fit1_num_obs", "fit1_num_params", "fit1_chisq_reduced",
    "fit2_chisq", "fit2_num_obs", "fit2_num_params", "fit2_chisq_reduced", "fit2_snr",
    "p_value_scattering",
    "scattering_timescale_s", "scattering_timescale_err_s", "ref_freq_mhz",
    "scattering_index", "scattering_index_err", "tau_start_s", "tau_flag", "tau_ms", "tau_ms_lo", "tau_ms_hi",
    "n_components", "burst_width_s", "burst_width_err_s", "arrival_time_s", "arrival_time_err_s",
    "amplitude", "amplitude_err", "spectral_index", "spectral_index_err",
    "spectral_running", "spectral_running_err", "dm_offset", "dm_offset_err",
]


def main():


    """Fit every .npz file in a folder in parallel and write one CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz-dir", required=True, help="folder of .npz files from scripts/make_fitburst_testset.py")
    ap.add_argument("--out-csv", default="fitburst_results.csv")
    ap.add_argument("--work-dir", default=None, help="where per-burst fits go (default: <npz-dir>/../fitburst_work)")
    ap.add_argument("--pipeline", default=None, help="path to fitburst_pipeline.py (default: the installed one)")
    ap.add_argument("--ref-freq", type=float, default=400.1953125)
    ap.add_argument("--downsample-freq", type=int, default=1,
                    help="frequency downsampling inside fitburst (1 = none).  The simulated files already have "
                         "256 channels; fitburst's plotting step downsamples by the same factor again and crashes "
                         "if fewer than 2 channels are left, so keep n_chan / factor**2 >= 2 (e.g. at most 8 here)")
    ap.add_argument("--downsample-time", type=int, default=1)
    ap.add_argument("--upsample-time", type=int, default=8, help="time upsampling inside fitburst's model")
    ap.add_argument("--fit-index", action="store_true", help="also fit the scattering index in Fit 2")
    ap.add_argument("--tau-start", default="width",
                    help="Fit 2 starting scattering time: 'width' (Fit 1 width, default), 'npz' (guess in the "
                         "file), or a number in seconds")
    ap.add_argument("--workers", type=int, default=4, help="bursts fitted in parallel")
    ap.add_argument("--limit", type=int, default=None, help="fit only the first N files (for a trial run)")
    ap.add_argument("--refit", action="store_true", help="refit bursts that already have results")
    ap.add_argument("--keep-plots", action="store_true", help="keep fitburst's summary plots")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="anything after --extra is passed to fitburst unchanged (must come last)")
    args = ap.parse_args()

    args.pipeline = args.pipeline or default_pipeline()
    npz_dir = Path(args.npz_dir)
    args.work_dir = args.work_dir or str(npz_dir.resolve().parent / "fitburst_work")
    files = sorted(npz_dir.glob("*.npz"))[: args.limit]
    if not files:
        raise SystemExit(f"no .npz files in {npz_dir}")
    print(f"[info] {len(files)} bursts, {args.workers} in parallel, pipeline {args.pipeline}")
    print(f"[info] Fit 2 fits: scattering_timescale{' + scattering_index' if args.fit_index else ''}; "
          f"downsample_freq {args.downsample_freq}, upsample_time {args.upsample_time}; work dir {args.work_dir}")

    rows, t_start = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fit_one, f, args) for f in files]
        for n, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            rows.append(r)
            msg = (f"tau {r['tau_ms']:.4g} ms ({r['tau_flag']}), p {r['p_value_scattering']:.3g}" if r["status"] == "ok"
                   else f"FAILED: {r['error'][:120]}")
            print(f"  [{n}/{len(files)}] {r['name']}: {msg}  ({r['runtime_s']} s)", flush=True)

    rows.sort(key=lambda r: r["name"])
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"[done] {n_ok}/{len(rows)} fitted in {time.time() - t_start:.0f} s -> {args.out_csv}")
    flags = {}
    for r in rows:
        if r["status"] == "ok":
            flags[r["tau_flag"]] = flags.get(r["tau_flag"], 0) + 1
    print(f"[done] scattering-time quality flags: {flags}")
    if n_ok < len(rows):
        print(f"[done] failed bursts have a log in {args.work_dir}/<name>/fitburst.log")


if __name__ == "__main__":
    main()
