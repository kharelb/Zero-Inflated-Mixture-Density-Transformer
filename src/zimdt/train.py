"""
Train FRBScatteringNet on bursts simulated on the fly.

    python -m zimdt.train                                   # defaults from config.py
    python -m zimdt.train --data-dir /path/to/spectra --steps 50000 --workers 12
    python -m zimdt.train --resume runs/frb_scatter/last.pt

Outputs in --out-dir:
    last.pt    most recent checkpoint (use it with --resume)
    best.pt    lowest validation loss
    final.pt   best.pt with sigma calibrated on the validation set (use for prediction)
    log.jsonl  training / validation history
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import DataConfig, TrainConfig, model_config, tau_ref_freq
from .dataset import OnTheFlyFRBDataset, build_noise_model, resolve_n_chan
from .model import ABLATIONS, count_parameters, FRBScatteringNet, MultiTaskLoss


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def to_device(obj, device):
    """Move every tensor in a (nested) dictionary to `device`."""
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj.to(device, non_blocking=True) if torch.is_tensor(obj) else obj


def lr_factor(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up, then cosine decay to final_lr_frac."""
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.final_lr_frac + (1.0 - cfg.final_lr_frac) * cosine


def summarise(out: dict, enc: dict, phys: dict) -> dict:
    """
    Errors, typical predicted uncertainty and 68% coverage.  tau and width are
    scored in dex (log10 of predicted / true) whatever distribution the model
    uses, so runs can be compared; "sigma" is half the 68% range in dex and
    coverage is the fraction of true values inside the predicted range.
    """
    metrics = {}
    for i, name in ((0, "tau"), (2, "width")):
        m = enc["mask"][:, i] > 0
        if m.sum() == 0:
            continue
        pred, lo, hi, true = (phys[f"{name}{k}"][m] for k in ("", "_lo", "_hi", "_true"))
        err = torch.log10(pred) - torch.log10(true)
        metrics[f"{name}_dex_rmse"] = float(err.pow(2).mean().sqrt())
        metrics[f"{name}_dex_sigma"] = float((0.5 * (torch.log10(hi) - torch.log10(lo))).median())
        metrics[f"{name}_dex_cov68"] = float(((true >= lo) & (true <= hi)).float().mean())
    m = enc["mask"][:, 1] > 0
    if m.sum() > 0:
        err = phys["alpha"][m] - phys["alpha_true"][m]
        metrics["alpha_rmse"] = float(err.pow(2).mean().sqrt())
        metrics["alpha_sigma"] = float(phys["alpha_sigma"][m].median())
        metrics["alpha_cov68"] = float((err.abs() < phys["alpha_sigma"][m]).float().mean())
    rm = enc["resolved_mask"] > 0
    if rm.any():
        pred = (out["resolved_logit"] > 0).float()
        metrics["resolved_acc"] = float((pred == enc["resolved"])[rm].float().mean())
        metrics["resolved_frac"] = float(enc["resolved"][rm].mean())
    nm = enc["ncomp"] >= 0
    if nm.any():
        metrics["ncomp_acc"] = float((out["ncomp_logits"].argmax(-1) == enc["ncomp"])[nm].float().mean())
    return metrics


@torch.no_grad()
def evaluate(model, batches, loss_fn, device):
    """Run the model over a fixed list of batches. Returns (loss, parts, metrics, out, enc)."""
    was_training = model.training
    model.eval()
    outs, encs, physs = [], [], []
    for batch in batches:
        b = to_device(batch, device)
        out = model(b["dynspec"], b["meta"], ts=b["ts"], pad_mask=b["pad_mask"])
        out = {k: v.float() for k, v in out.items()}
        enc = model.encode_targets(b["meta"], b["targets"])
        pred = model.decode(out, b["meta"])
        phys = {
            "tau": pred["tau_ms"], "tau_lo": pred["tau_ms_lo"], "tau_hi": pred["tau_ms_hi"],
            "tau_true": b["targets"]["tau_ms"],
            "width": pred["width_ms"], "width_lo": pred["width_ms_lo"], "width_hi": pred["width_ms_hi"],
            "width_true": b["targets"]["width_ms"],
            "alpha": pred["alpha"], "alpha_sigma": pred["alpha_sigma"], "alpha_true": b["targets"]["alpha"],
        }
        outs.append({k: v.cpu() for k, v in out.items()})
        encs.append({k: v.cpu() for k, v in enc.items()})
        physs.append({k: v.float().cpu() for k, v in phys.items()})
    model.train(was_training)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}
    out, enc, phys = cat(outs), cat(encs), cat(physs)
    loss, parts = loss_fn(out, enc)
    return float(loss), {k: float(v) for k, v in parts.items()}, summarise(out, enc, phys), out, enc


def format_metrics(m: dict) -> str:
    """Format the dictionary from `summarise` as the lines printed at each validation step."""
    def trio(label):
        """RMSE, typical predicted sigma and 68% coverage of one output, or "n/a" if it was not scored."""
        if f"{label}_rmse" not in m:
            return "n/a"
        return f"rmse {m[f'{label}_rmse']:.3f}  sigma {m[f'{label}_sigma']:.3f}  cov68 {m[f'{label}_cov68']:.2f}"
    return (
        f"    log10 tau   [dex]  {trio('tau_dex')}\n"
        f"    alpha              {trio('alpha')}\n"
        f"    log10 width [dex]  {trio('width_dex')}\n"
        f"    resolved accuracy  {m.get('resolved_acc', float('nan')):.3f}"
        f"  (resolved fraction {m.get('resolved_frac', float('nan')):.2f})\n"
        f"    n_comp accuracy    {m.get('ncomp_acc', float('nan')):.3f}"
    )


def save_checkpoint(path, model, opt, sched, step, best_val, data_cfg, train_cfg):
    """Write weights (including the normalisers and sigma scales) and both configs to `path`.

    `opt` and `sched` are None for inference-only checkpoints (`best.pt`, `final.pt`).
    """
    torch.save({
        "model": model.state_dict(),          # includes normalisers and sigma_scale
        "model_cfg": model.cfg,
        "optimizer": opt.state_dict() if opt is not None else None,
        "scheduler": sched.state_dict() if sched is not None else None,
        "step": step,
        "best_val": best_val,
        "data_cfg": asdict(data_cfg),
        "train_cfg": asdict(train_cfg),
    }, path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args():
    """Read the command line and return (DataConfig, TrainConfig, parsed arguments)."""
    d, t = DataConfig(), TrainConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=d.data_dir, help="folder of real .npy spectra for the noise model ('' = Gaussian noise)")
    ap.add_argument("--n-chan", type=int, default=d.n_chan, help="frequency channels (default: as in the real data, else 256)")
    ap.add_argument("--t-min", type=int, default=d.t_min)
    ap.add_argument("--t-max", type=int, default=d.t_max)
    ap.add_argument("--length-mode", choices=["per_batch", "per_sample"], default=d.length_mode)
    ap.add_argument("--descending", action="store_true", default=d.descending, help="channel 0 is the highest frequency")
    ap.add_argument("--out-dir", default=t.out_dir)
    ap.add_argument("--steps", type=int, default=t.total_steps)
    ap.add_argument("--batch-size", type=int, default=t.batch_size)
    ap.add_argument("--lr", type=float, default=t.lr)
    ap.add_argument("--workers", type=int, default=t.num_workers)
    ap.add_argument("--amp", action="store_true", default=t.use_amp, help="mixed precision (GPU only)")
    ap.add_argument("--seed", type=int, default=t.seed)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from (e.g. runs/frb_scatter/last.pt)")
    ap.add_argument("--ablation", default="full", choices=sorted(ABLATIONS),
                    help="architecture variant for the ablation study (default: the full model)")
    ap.add_argument("--num-layers", type=int, default=None, help="override the number of layers per stream")
    ap.add_argument("--match-params", action="store_true",
                    help="add layers until the variant has at least 97%% of the full model's parameters")
    a = ap.parse_args()

    data_cfg = DataConfig(data_dir=a.data_dir or None, n_chan=a.n_chan, t_min=a.t_min, t_max=a.t_max,
                          length_mode=a.length_mode, descending=a.descending)
    train_cfg = TrainConfig(out_dir=a.out_dir, total_steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                            num_workers=a.workers, use_amp=a.amp, seed=a.seed)
    return data_cfg, train_cfg, a


def main():
    """Train a model on simulated bursts.

    Fits the target normalisers from label draws, trains with the beta-NLL multi-task loss,
    validates on a fixed simulated set, keeps the checkpoint with the lowest validation
    loss, calibrates sigma on the validation set and scores a fresh test set once at the end.
    """
    data_cfg, cfg, args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    # ---------------- data ----------------
    noise = build_noise_model(data_cfg)
    n_chan = resolve_n_chan(data_cfg, noise)
    data_cfg.n_chan = n_chan

    def dataset(seed):
        """Stream of simulated batches with its own random seed."""
        return OnTheFlyFRBDataset(data_cfg, n_chan, cfg.batch_size, noise, seed=seed)

    # ---------------- model ----------------
    start_step, best_val = 0, float("inf")
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if ckpt:
        model_cfg = ckpt["model_cfg"]
    else:
        base = model_config(n_chan, data_cfg.descending, data_cfg)
        model_cfg = {**base, **ABLATIONS[args.ablation]}
        if args.num_layers is not None:
            model_cfg["num_layers"] = args.num_layers
        if args.match_params:
            target = count_parameters(FRBScatteringNet(base))
            while count_parameters(FRBScatteringNet(model_cfg)) < 0.97 * target:
                model_cfg["num_layers"] += 1
    model = FRBScatteringNet(model_cfg)
    print(f"[train] ablation '{args.ablation if not ckpt else 'from checkpoint'}': streams={model.cfg['streams']}, "
          f"cross_attention={model.use_cross}, profile={model.cfg['use_profile']}, meta={model.use_meta}, "
          f"layers={model.cfg['num_layers']}, d_model={model.cfg['d_model']}, "
          f"{count_parameters(model):,} trainable parameters")
    if ckpt:
        assert model.cfg["n_freq"] == n_chan, "checkpoint and data have different channel counts"
        model.load_state_dict(ckpt["model"])
        start_step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"[train] resumed from {args.resume} at step {start_step}")
    else:
        # z-score statistics of the metadata and targets, from label draws only
        meta, targets = dataset(cfg.seed + 7).sample_labels(cfg.n_stat_samples)
        model.fit_normalisers(meta, targets)
        print(f"[train] target distribution for tau and width: {model.cfg['target_dist']}")
        print(f"[train] scattering time defined at {tau_ref_freq(data_cfg):g} MHz, simulated range "
              f"{data_cfg.sample_kwargs.get('tau_range', 'simulator default')} ms; resolved if tau at the band "
              f"centre >= {model.cfg['resolved_min_samples']:g} samples and >= "
              f"{model.cfg['resolved_min_width_frac']:g} x width (each burst's own index)")
        a = targets["alpha"]
        print(f"[train] scattering index of the label draws: {float(a.min()):.2f} to {float(a.max()):.2f} "
              f"(config alpha_range = {data_cfg.alpha_range})")
        print(f"[train] resolved fraction of the label draws: "
              f"{float(model.encode_targets(meta, targets)['resolved'].mean()):.2f}")
        print("[train] target mean (tau, alpha, width):", [round(v, 3) for v in model.target_mean.tolist()])
        print("[train] target std :", [round(v, 3) for v in model.target_std.tolist()])
    model.to(device)
    print(f"[train] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
          f"{n_chan} channels, {data_cfg.t_min}-{data_cfg.t_max} time steps, device {device}")

    loss_fn = MultiTaskLoss(beta=cfg.beta, weights=cfg.loss_weights, label_smoothing=cfg.label_smoothing)
    # weight decay would pull a trainable b towards 1, so it is exempt
    b_params = [p for n, p in model.named_parameters() if n.endswith("log_b")]
    other = [p for n, p in model.named_parameters() if not n.endswith("log_b")]
    opt = torch.optim.AdamW([{"params": other}, {"params": b_params, "weight_decay": 0.0}],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, cfg))
    if ckpt and ckpt.get("optimizer") is not None:
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
    use_amp = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---------------- fixed validation set, on-the-fly training stream ----------------
    print(f"[data] generating {cfg.val_batches} validation batches ...")
    val_batches = dataset(cfg.seed + 100_003).fixed_batches(cfg.val_batches)
    # A different seed after a resume, so the stream does not replay the same bursts.
    loader = DataLoader(dataset(cfg.seed + start_step), batch_size=None,
                        num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    stream = iter(loader)

    # ---------------- training loop ----------------
    log_path = out_dir / "log.jsonl"
    model.train()
    running, n_running, n_skipped = {}, 0, 0
    t_last = time.time()

    for step in range(start_step + 1, cfg.total_steps + 1):
        batch = to_device(next(stream), device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(batch["dynspec"], batch["meta"], ts=batch["ts"], pad_mask=batch["pad_mask"])
        out = {k: v.float() for k, v in out.items()}           # loss in full precision
        loss, parts = loss_fn(out, model.encode_targets(batch["meta"], batch["targets"]))

        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            running["loss"] = running.get("loss", 0.0) + loss.detach().item()
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + float(v)
            n_running += 1
        else:
            n_skipped += 1
            print(f"[train] step {step}: non-finite loss, batch skipped ({n_skipped} so far)")
        # With AMP the scaler may skip the very first optimiser step (inf gradients at the
        # initial loss scale); PyTorch then warns once that the scheduler stepped first.  Harmless.
        sched.step()

        if step % cfg.log_every == 0 and n_running > 0:
            avg = {k: v / n_running for k, v in running.items()}
            rate = cfg.log_every / (time.time() - t_last)
            print(f"step {step:6d}/{cfg.total_steps}  lr {sched.get_last_lr()[0]:.2e}  "
                  + "  ".join(f"{k} {v:+.3f}" for k, v in avg.items())
                  + f"  [{rate:.2f} steps/s]", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "split": "train", **avg}) + "\n")
            running, n_running, t_last = {}, 0, time.time()

        if step % cfg.val_every == 0 or step == cfg.total_steps:
            val_loss, val_parts, metrics, _, _ = evaluate(model, val_batches, loss_fn, device)
            print(f"[val] step {step}: loss {val_loss:+.4f}\n{format_metrics(metrics)}", flush=True)
            if model.normal:
                metrics["b_tau"], metrics["b_width"] = (
                    float(torch.as_tensor(h.b).detach()) for h in (model.tau_head, model.width_head))
                print(f"    b (tau, width)     {metrics['b_tau']:.4f}, {metrics['b_width']:.4f}", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "split": "val", "loss": val_loss, **val_parts, **metrics}) + "\n")
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(out_dir / "best.pt", model, None, None, step, best_val, data_cfg, cfg)
                print(f"[val] new best, saved {out_dir / 'best.pt'}")
            save_checkpoint(out_dir / "last.pt", model, opt, sched, step, best_val, data_cfg, cfg)
            t_last = time.time()

    # ---------------- calibrate sigma on validation, report on a fresh test set ----------------
    best_path = out_dir / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
    _, _, _, out_v, enc_v = evaluate(model, val_batches, loss_fn, device)
    model.calibrate_sigma(to_device(out_v, device), to_device(enc_v, device))
    print("[final] sigma scale factors (tau, alpha, width):",
          [round(v, 3) for v in model.sigma_scale.tolist()])

    print(f"[data] generating {cfg.test_batches} test batches ...")
    test_batches = dataset(cfg.seed + 200_003).fixed_batches(cfg.test_batches)
    test_loss, _, metrics, _, _ = evaluate(model, test_batches, loss_fn, device)
    print(f"[test] loss {test_loss:+.4f}\n{format_metrics(metrics)}")
    with open(log_path, "a") as f:
        f.write(json.dumps({"step": cfg.total_steps, "split": "test", "loss": test_loss, **metrics}) + "\n")

    save_checkpoint(out_dir / "final.pt", model, None, None, cfg.total_steps, best_val, data_cfg, cfg)
    print(f"[final] saved {out_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
