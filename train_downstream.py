"""Downstream task: train a CNN decoder  embedding -> image  on a FROZEN LeWM encoder.

No predictor and no time: every frame is encoded independently (encoder + projector -> 192-d emb)
and a decoder learns to reconstruct that same frame at its native resolution (no resizing).

Self-contained (only needs the le-wm repo for jepa.py / module.py, which the model config points to).
Runs headless; logs to Weights & Biases.

    export STABLEWM_HOME=/path/with/checkpoints_and_datasets     # or pass --home
    python train_downstream.py --model lewm_cable --dataset cable_dataset.h5
    python train_downstream.py --model lewm_cable --max-episodes 200 --epochs 5 --wandb-mode disabled   # smoke test

Expects   $STABLEWM_HOME/checkpoints/<model>/{config.json, weights_epoch_N.pt}
          $STABLEWM_HOME/datasets/<dataset>          (h5 with 'pixels' (N, H, W, 3) uint8 + episode info)
Writes    $STABLEWM_HOME/checkpoints/<model>/downstream/decoder<tag>_{best,last}.pt
          $STABLEWM_HOME/checkpoints/<model>/downstream/recon<tag>_epoch<E>.png

Memory: all selected frames are kept in RAM as uint8 (224x224x3 = 150 KB/frame; 141k frames ~ 21 GB).
Use --max-episodes to cap it.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never open windows
import h5py
import hdf5plugin  # noqa: F401  (compression filter used by the datasets)
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so config targets jepa.JEPA / module.* resolve

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # same normalization as training (spt.data.dataset_stats.ImageNet)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ============================================================================ frozen LeWM
def load_lewm(ckpt_dir: Path, epoch: int | None, device: str):
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    if epoch is None:
        epoch = max(int(p.stem.split("_")[-1]) for p in ckpt_dir.glob("weights_epoch_*.pt"))
    model = hydra.utils.instantiate(cfg)
    model.load_state_dict(torch.load(ckpt_dir / f"weights_epoch_{epoch}.pt", map_location="cpu"))
    model.to(device).eval().requires_grad_(False)  # frozen; eval() -> BatchNorm in projector uses running stats
    return model, cfg, epoch


@torch.no_grad()
def encode(model, frames_u8: np.ndarray, img_size: int, device: str, bs: int = 256) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, D) embeddings, with exactly the training preprocessing:
    [0,1] scaling, ImageNet normalization, resize to img_size (no-op when frames are already that size)."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames_u8), bs):
        x = torch.from_numpy(frames_u8[i:i + bs]).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        if x.shape[-2:] != (img_size, img_size):
            x = F.interpolate(x, size=img_size, mode="bilinear", antialias=True, align_corners=False)
        cls = model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        out.append(model.projector(cls).float().cpu())
        if (i // bs) % 50 == 0:
            print(f"  encoded {min(i + bs, len(frames_u8))}/{len(frames_u8)}", flush=True)
    return torch.cat(out)


# ============================================================================ data
def episode_bounds(f):
    """(offsets, lengths) of every episode in the h5 file."""
    if "ep_len" in f:
        lens = f["ep_len"][:].astype(int)
        offs = f["ep_offset"][:].astype(int) if "ep_offset" in f else np.r_[0, np.cumsum(lens)[:-1]]
    else:
        idx = f["ep_idx" if "ep_idx" in f else "episode_idx"][:]
        offs = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
        lens = np.diff(np.r_[offs, len(idx)])
    return offs, lens


def read_episodes(pix, offs, lens, eps) -> np.ndarray:
    """Read whole episodes (contiguous reads) into one preallocated uint8 array (N, H, W, 3)."""
    n = int(lens[eps].sum())
    frames = np.empty((n, *pix.shape[1:]), dtype=np.uint8)
    k = 0
    for j, e in enumerate(eps):
        frames[k:k + lens[e]] = pix[offs[e]:offs[e] + lens[e]]
        k += lens[e]
        if j % 100 == 0:
            print(f"  read {j + 1}/{len(eps)} episodes ({k} frames)", flush=True)
    return frames


def to_target(frames_u8: np.ndarray, device: str) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1] on device (same range as the decoder's Sigmoid)."""
    return torch.from_numpy(frames_u8).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0


def cable_mask(y: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) in [0,1] -> (B, 1, H, W): 1 on blue cable pixels (B clearly above R and G).
    The grey-blue floor (~0.60, 0.63, 0.69) does not pass."""
    r, g, b = y[:, 0:1], y[:, 1:2], y[:, 2:3]
    return ((b - r > 0.15) & (b - g > 0.08)).float()


# ============================================================================ decoder
class Decoder(nn.Module):
    """emb (D,) -> image (3, H, W) in [0, 1] at exactly the frame size.

    The frame size is halved until small (<= 8) or odd -> start grid; then n_up x (upsample x2 + 2 convs).
    224: 7 -> 14 -> 28 -> 56 -> 112 -> 224.  Channels: base, base/2, ... never below min_ch.
    """

    def __init__(self, out_hw, emb_dim=192, base=512, min_ch=64):
        super().__init__()
        h, w = out_hw
        n_up = 0
        while h % 2 == 0 and w % 2 == 0 and min(h, w) > 8:
            h, w, n_up = h // 2, w // 2, n_up + 1
        self.start, self.base = (h, w), base
        self.fc = nn.Sequential(nn.Linear(emb_dim, base * h * w), nn.GELU())
        layers, ch = [], base
        for _ in range(n_up):
            out = max(ch // 2, min_ch)
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch, out, 3, padding=1), nn.GroupNorm(8, out), nn.GELU(),
                       nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(8, out), nn.GELU()]
            ch = out
        layers += [nn.Conv2d(ch, 3, 3, padding=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(self.fc(z).view(-1, self.base, *self.start))


def pixel_losses(out, y, blue_weight):
    """Returns (weighted training loss, plain L1+MSE over all pixels, sum of L1+MSE on cable px, #cable px*3).

    Per-pixel error = |d| + d^2. Cable pixels (from the REAL frame) get weight 1 + blue_weight,
    everything else 1; the loss is the weighted mean."""
    d = out.float() - y
    err = d.abs() + d ** 2
    m = cable_mask(y)
    w = 1.0 + blue_weight * m
    loss = (w * err).sum() / (w.sum() * 3)
    return loss, err.mean(), (m * err).sum(), m.sum() * 3


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default=os.environ.get("STABLEWM_HOME", str(Path.home() / ".stable_worldmodel")),
                    help="root with checkpoints/ and datasets/ (default: $STABLEWM_HOME)")
    ap.add_argument("--model", default="lewm_cable", help="folder under <home>/checkpoints")
    ap.add_argument("--model-epoch", type=int, default=None, help="LeWM checkpoint epoch (default: latest)")
    ap.add_argument("--dataset", default="cable_dataset.h5")
    ap.add_argument("--max-episodes", type=int, default=None, help="cap #episodes (default: all)")
    ap.add_argument("--val-frac", type=float, default=0.2, help="fraction of episodes held out")
    # decoder / training
    ap.add_argument("--base", type=int, default=512, help="decoder channels at the start grid")
    ap.add_argument("--min-ch", type=int, default=64, help="minimum decoder channels at high resolution")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--blue-weight", type=float, default=20.0, help="extra loss weight on cable pixels; 0 = plain")
    ap.add_argument("--seed", type=int, default=0)
    # logging
    ap.add_argument("--n-vis", type=int, default=8, help="fixed held-out frames shown in reconstruction grids")
    ap.add_argument("--vis-every", type=int, default=2, help="log a reconstruction grid every N epochs")
    ap.add_argument("--log-every", type=int, default=50, help="log train loss every N steps")
    ap.add_argument("--wandb-project", default="lewm-downstream")
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument("--wandb-name", default=None)
    ap.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = device == "cuda"  # bf16 autocast for the decoder on GPU
    home = Path(args.home)
    ckpt_dir = home / "checkpoints" / args.model
    out_dir = ckpt_dir / "downstream"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_blue{args.blue_weight:g}" if args.blue_weight > 0 else ""

    # ---- frozen LeWM
    model, cfg, model_epoch = load_lewm(ckpt_dir, args.model_epoch, device)
    img_size = cfg["encoder"]["image_size"]
    print(f"loaded {args.model} epoch {model_epoch} on {device}")

    # ---- data: split by episode, read into RAM, encode once
    f = h5py.File(home / "datasets" / args.dataset, "r")
    pix = f["pixels"]
    frame_hw = tuple(pix.shape[1:3])
    offs, lens = episode_bounds(f)
    perm = rng.permutation(len(lens))  # same split as earlier runs with the same seed
    if args.max_episodes:
        perm = perm[:args.max_episodes]
    n_val = max(1, int(round(args.val_frac * len(perm))))
    val_eps, train_eps = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    n_tr, n_va = int(lens[train_eps].sum()), int(lens[val_eps].sum())
    print(f"{args.dataset}: pixels {pix.shape}, using {len(perm)}/{len(lens)} episodes "
          f"({len(train_eps)} train / {len(val_eps)} held out) = {n_tr} / {n_va} frames, "
          f"~{(n_tr + n_va) * np.prod(pix.shape[1:]) / 1e9:.1f} GB in RAM")

    t0 = time.time()
    print("reading train episodes ..."); y_tr = read_episodes(pix, offs, lens, train_eps)
    print("reading val episodes ...");   y_va = read_episodes(pix, offs, lens, val_eps)
    print("encoding train frames ...");  z_tr = encode(model, y_tr, img_size, device)
    print("encoding val frames ...");    z_va = encode(model, y_va, img_size, device)
    print(f"data ready in {time.time() - t0:.0f}s; emb {tuple(z_tr.shape)}")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---- decoder + optimizer (linear warmup, then cosine decay per step)
    dec = Decoder(frame_hw, z_tr.size(1), args.base, args.min_ch).to(device)
    n_params = sum(p.numel() for p in dec.parameters())
    print(f"decoder: emb {z_tr.size(1)} -> grid {dec.start} -> image {frame_hw}, {n_params / 1e6:.1f}M params")
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(z_tr) / args.bs)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup_steps)
                                              * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
                     name=args.wandb_name or f"{args.model}_decoder{tag}",
                     config={**vars(args), "model_epoch": model_epoch, "frame_hw": frame_hw,
                             "n_train_frames": len(z_tr), "n_val_frames": len(z_va), "decoder_params": n_params})

    vis_idx = np.sort(rng.choice(len(z_va), min(args.n_vis, len(z_va)), replace=False))  # fixed across epochs

    def evaluate():
        dec.eval()
        tot = plain = cable = n_cable = 0.0
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            for i in range(0, len(z_va), args.bs):
                y = to_target(y_va[i:i + args.bs], device)
                loss, p, c, nc = pixel_losses(dec(z_va[i:i + args.bs].to(device)), y, args.blue_weight)
                tot += loss.item() * len(y); plain += p.item() * len(y); cable += c.item(); n_cable += nc.item()
        return tot / len(z_va), plain / len(z_va), cable / max(n_cable, 1)

    def recon_figure(epoch):
        dec.eval()
        with torch.no_grad():
            rec = dec(z_va[vis_idx].to(device)).float().cpu()
        fig, axes = plt.subplots(2, len(vis_idx), figsize=(2.2 * len(vis_idx), 4.8), squeeze=False)
        for c, j in enumerate(vis_idx):
            axes[0, c].imshow(y_va[j]); axes[1, c].imshow(rec[c].permute(1, 2, 0))
            for r in range(2):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[0, 0].set_ylabel("real", fontsize=8); axes[1, 0].set_ylabel("decode(emb)", fontsize=8)
        fig.suptitle(f"{args.model}: held-out reconstructions, epoch {epoch}  |  blue-weight {args.blue_weight:g}",
                     fontsize=9)
        fig.tight_layout()
        return fig

    def save(path, epoch, metrics):
        torch.save({"state_dict": dec.state_dict(), "out_hw": frame_hw, "emb_dim": z_tr.size(1),
                    "base": args.base, "min_ch": args.min_ch, "blue_weight": args.blue_weight,
                    "lewm_model": args.model, "lewm_epoch": model_epoch, "epoch": epoch, **metrics}, path)

    # ---- train
    best, step = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        dec.train()
        t_ep = time.time()
        order = torch.randperm(len(z_tr)).numpy()
        run_loss = 0.0
        for i in range(0, len(order), args.bs):
            b = np.sort(order[i:i + args.bs])  # sorted -> faster numpy gather
            y = to_target(y_tr[b], device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                loss, _, _, _ = pixel_losses(dec(z_tr[b].to(device)), y, args.blue_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            run_loss += loss.item()
            if step % args.log_every == 0:
                wandb.log({"train/loss": run_loss / args.log_every, "lr": sched.get_last_lr()[0]}, step=step)
                run_loss = 0.0

        va_loss, va_plain, va_cable = evaluate()
        metrics = {"val/loss": va_loss, "val/all_pixels": va_plain, "val/cable_pixels": va_cable}
        log = {**metrics, "epoch": epoch, "epoch_time_s": time.time() - t_ep}
        print(f"epoch {epoch:3d}/{args.epochs}  val loss {va_loss:.4f}  all-pixels {va_plain:.4f}  "
              f"cable-pixels {va_cable:.4f}  ({time.time() - t_ep:.0f}s)", flush=True)

        if va_loss < best:
            best = va_loss
            save(out_dir / f"decoder{tag}_best.pt", epoch, metrics)
            log["val/best_loss"] = best
        if epoch % args.vis_every == 0 or epoch == args.epochs:
            fig = recon_figure(epoch)
            fig.savefig(out_dir / f"recon{tag}_epoch{epoch}.png", dpi=110)
            log["recon"] = wandb.Image(fig)
            plt.close(fig)
        wandb.log(log, step=step)

    save(out_dir / f"decoder{tag}_last.pt", args.epochs, metrics)
    print(f"saved decoders to {out_dir} (best val loss {best:.4f})")
    run.finish()


if __name__ == "__main__":
    main()
