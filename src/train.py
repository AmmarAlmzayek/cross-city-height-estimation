"""Train a height regressor (UNET: U-Net, ImageNet encoder, L1 on raw metres).

Recipe (docs/experiment_plan.md): RGB input, L1 loss on raw nDSM heights,
fp16 autocast with GradScaler (the RTX 4000 has no fast bf16), AdamW,
warmup then cosine decay, a FIXED step budget (same for every run, no early
stopping, the last checkpoint is the one scored). Random flips and 90 degree
rotations. The optional --val split (source cities only) is logged for
monitoring and never used to pick a checkpoint.

Usage (from the project root):
  python -m src.train --name e1_NewYork_s0 --train configs/splits/NewYork_train.txt --seed 0
  python -m src.train --name e2_source_s0 --train configs/splits/source_train.txt \
      --val configs/splits/source_val.txt --seed 0

Writes runs/<name>/{config.json, log.txt, last.pt}.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from src.data.dataset import TileDataset, read_split


def build_model(encoder: str = "resnet34", pretrained: bool = True) -> torch.nn.Module:
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(wid: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


@torch.no_grad()
def evaluate(model, loader, dev) -> dict:
    model.eval()
    n, sae, sse = 0, 0.0, 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x)
        e = p.float().clamp_min(0) - y
        n += e.numel()
        sae += e.abs().sum().item()
        sse += (e ** 2).sum().item()
    model.train()
    return {"mae": sae / n, "rmse": math.sqrt(sse / n)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", required=True, help="split file(s)")
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args()

    out = args.runs / args.name
    out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")

    train_names = read_split(*args.train)
    val_names = read_split(*args.val) if args.val else []
    cfg = {**vars(args), "runs": str(args.runs), "n_train": len(train_names), "n_val": len(val_names),
           "model": "UNET", "loss": "L1 raw metres", "precision": "fp16 autocast + GradScaler"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = (out / "log.txt").open("w")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"{args.name}: {len(train_names)} train tiles, {len(val_names)} val tiles, {args.steps} steps")
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TileDataset(train_names, augment=True), batch_size=args.bs, shuffle=True,
                        drop_last=len(train_names) >= args.bs, num_workers=args.workers,
                        worker_init_fn=worker_init, generator=g, persistent_workers=True, pin_memory=True)
    val_loader = (DataLoader(TileDataset(val_names), batch_size=args.bs, num_workers=args.workers)
                  if val_names else None)

    model = build_model(args.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / args.warmup if s < args.warmup
        else 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup))))
    scaler = torch.amp.GradScaler("cuda")

    step, t0, run_loss = 0, time.time(), 0.0
    while step < args.steps:
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(x)
            loss = torch.nn.functional.l1_loss(p.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += loss.item()
            if step % args.log_every == 0:
                el = time.time() - t0
                say(f"step {step}/{args.steps}  L1 {run_loss / args.log_every:.3f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  {el / step:.3f}s/step  "
                    f"~{el / step * (args.steps - step) / 60:.0f} min left")
                run_loss = 0.0
            if val_loader and (step % args.val_every == 0 or step == args.steps):
                v = evaluate(model, val_loader, dev)
                say(f"step {step}  source-val MAE {v['mae']:.3f}  RMSE {v['rmse']:.3f}")
            if step % 1000 == 0 or step == args.steps:
                torch.save({"model": model.state_dict(), "step": step, "config": cfg}, out / "last.pt")
            if step >= args.steps:
                break
    say(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
