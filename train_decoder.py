"""Train a CNN decoder emb -> image on a FROZEN LeWM, then visualize reconstructions and predictions.

    python train_decoder.py --model lewm_cpu_test24_small --dataset cpu_test24.h5
    python train_decoder.py --model lewm_tworoom_small --dataset tworoom.h5 --max-frames 20000

Steps
  1. encode frames with the frozen LeWM encoder+projector -> emb (192,)   [LeWM is never updated]
  2. train a small CNN decoder emb -> RGB image (res x res) on train episodes, report loss on held-out episodes
  3. plot, for held-out episodes:
       real frame | decode(real emb) | decode(predicted emb)
     predictions: first 3 frames are context; after that an autoregressive rollout with the real actions
     (sliding window of 3, exactly like jepa.rollout). Also prints latent MSE vs a "copy last emb" baseline.

Outputs: $STABLEWM_HOME/checkpoints/<model>/decoder_<res>.pt and outputs/decoder/<model>_*.png
"""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from encode_image import HOME, load_model, make_transform, pick_device

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "decoder"
CONFIG_DIR = Path(__file__).resolve().parent / "config" / "train" / "data"


# ----------------------------------------------------------------------------- decoder
class Decoder(nn.Module):
    """emb (D,) -> image (3, res, res) in [0, 1]. res must be 4 * 2^k (64, 128, ...)."""

    def __init__(self, emb_dim=192, res=64, base=256):
        super().__init__()
        n_up = int(np.log2(res // 4))
        self.fc = nn.Sequential(nn.Linear(emb_dim, base * 4 * 4), nn.GELU())
        layers, ch = [], base
        for _ in range(n_up):
            out = max(ch // 2, 32)
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(ch, out, 3, padding=1), nn.GroupNorm(8, out), nn.GELU(),
                       nn.Conv2d(out, out, 3, padding=1), nn.GroupNorm(8, out), nn.GELU()]
            ch = out
        layers += [nn.Conv2d(ch, 3, 3, padding=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)
        self.base = base

    def forward(self, z):
        return self.net(self.fc(z).view(-1, self.base, 4, 4))


# ----------------------------------------------------------------------------- data
def frameskip_for(h5_name):
    for cfg in CONFIG_DIR.glob("*.yaml"):
        ds = (yaml.safe_load(cfg.read_text()) or {}).get("dataset", {})
        if ds.get("name") == h5_name:
            return int(ds["frameskip"])
    return 5


def episode_bounds(f):
    idx_key = "ep_idx" if "ep_idx" in f else "episode_idx"
    if "ep_len" in f:
        lens = f["ep_len"][:].astype(int)
        offs = f["ep_offset"][:].astype(int) if "ep_offset" in f else np.r_[0, np.cumsum(lens)[:-1]]
    else:
        idx = f[idx_key][:]
        offs = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
        lens = np.diff(np.r_[offs, len(idx)])
    return offs, lens


@torch.no_grad()
def encode_frames(model, pix, indices, img_size, device, bs=64):
    tf = make_transform(img_size)
    embs = []
    for i in range(0, len(indices), bs):
        frames = pix[indices[i:i + bs]]
        x = torch.stack([tf(fr) for fr in frames]).to(device)
        embs.append(model.projector(model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]).cpu())
        if (i // bs) % 20 == 0:
            print(f"  encoded {min(i + bs, len(indices))}/{len(indices)}", flush=True)
    return torch.cat(embs)


def to_target(frames, res):
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)


# ----------------------------------------------------------------------------- predictions
@torch.no_grad()
def rollout(model, ctx_emb, act_blocks, history=3):
    """ctx_emb: (H, D) real embs; act_blocks: (H+K, fs*act_dim) normalized action blocks.
    Returns teacher-forced 1-step preds for ctx positions 1..H-1 and K autoregressive preds."""
    emb = ctx_emb.unsqueeze(0)  # (1, H, D)
    acts = act_blocks.unsqueeze(0)
    H = ctx_emb.size(0)
    # causal 1-step predictions inside the context window (what training optimizes)
    one_step = model.predict(emb, model.action_encoder(acts[:, :H]))[0, :-1]  # preds for positions 1..H-1
    # autoregressive rollout
    for k in range(acts.size(1) - H):
        n = emb.size(1)
        a = model.action_encoder(acts[:, n - history:n])
        pred = model.predict(emb[:, -history:], a)[:, -1:]
        emb = torch.cat([emb, pred], dim=1)
    return one_step, emb[0, H:]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lewm_cpu_test24_small")
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--dataset", default="cpu_test24.h5")
    ap.add_argument("--res", type=int, default=64, help="decoder output resolution (64 or 128)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max-frames", type=int, default=50000, help="subsample frames for big datasets")
    ap.add_argument("--val-frac", type=float, default=0.2, help="fraction of episodes held out")
    ap.add_argument("--rollout", type=int, default=6, help="autoregressive steps to visualize")
    ap.add_argument("--n-vis", type=int, default=3, help="held-out sequences to plot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--where", choices=["random", "start", "end"], default="random",
                    help="which part of the held-out episodes to plot")
    ap.add_argument("--load", action="store_true", help="reuse a saved decoder instead of training")
    ap.add_argument("--blue-weight", type=float, default=0.0,
                    help="extra loss weight on blue (cable) pixels, e.g. 20; 0 = plain loss")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    model, cfg = load_model(args.model, args.epoch, device)
    img_size = cfg["encoder"]["image_size"]
    fs = frameskip_for(args.dataset)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    f = h5py.File(HOME / "datasets" / args.dataset, "r")
    pix, act = f["pixels"], f["action"]
    offs, lens = episode_bounds(f)
    n_ep = len(lens)

    # split by episode
    perm = rng.permutation(n_ep)
    n_val = max(1, int(round(args.val_frac * n_ep)))
    val_eps, train_eps = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    def frames_of(eps):
        return np.concatenate([np.arange(offs[e], offs[e] + lens[e]) for e in eps])

    tr_idx, va_idx = frames_of(train_eps), frames_of(val_eps)
    cap_tr = int(args.max_frames * (1 - args.val_frac))
    if len(tr_idx) > cap_tr:
        tr_idx = np.sort(rng.choice(tr_idx, cap_tr, replace=False))
    if len(va_idx) > args.max_frames - cap_tr:
        va_idx = np.sort(rng.choice(va_idx, args.max_frames - cap_tr, replace=False))
    print(f"{args.dataset}: {n_ep} episodes ({len(train_eps)} train / {len(val_eps)} held out), "
          f"{len(tr_idx)} train frames, {len(va_idx)} val frames, frameskip {fs}")

    # 1. encode with frozen LeWM
    print("encoding train frames ..."); z_tr = encode_frames(model, pix, tr_idx, img_size, device)
    print("encoding val frames ...");   z_va = encode_frames(model, pix, va_idx, img_size, device)
    y_tr, y_va = to_target(pix[tr_idx], args.res), to_target(pix[va_idx], args.res)

    # 2. train decoder
    dec = Decoder(z_tr.size(1), args.res).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    bs = 64

    def pixel_weights(yb):
        """1 everywhere, 1 + blue_weight on 'blue' pixels (B clearly above R and G) -> upweights the cable."""
        if args.blue_weight <= 0:
            return torch.ones_like(yb[:, :1])
        r, g, b_ = yb[:, 0:1], yb[:, 1:2], yb[:, 2:3]
        blue = ((b_ - r > 0.15) & (b_ - g > 0.08)).float()
        return 1.0 + args.blue_weight * blue

    def run_epoch(z, y, train):
        dec.train(train)
        order = torch.randperm(len(z)) if train else torch.arange(len(z))
        tot = 0.0
        for i in range(0, len(z), bs):
            b = order[i:i + bs]
            zb, yb = z[b].to(device), y[b].to(device)
            with torch.set_grad_enabled(train):
                out = dec(zb)
                w = pixel_weights(yb)
                err = (out - yb).abs() + (out - yb) ** 2
                loss = (w * err).sum() / (w.sum() * 3)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        return tot / len(z)

    tag = f"_blue{args.blue_weight:g}" if args.blue_weight > 0 else ""
    ckpt = HOME / "checkpoints" / args.model / f"decoder_{args.res}{tag}.pt"
    hist = []
    if args.load:
        dec.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
        print(f"loaded decoder from {ckpt}")
    for ep in range(0 if args.load else args.epochs):
        tr_loss = run_epoch(z_tr, y_tr, True)
        va_loss = run_epoch(z_va, y_va, False)
        sched.step()
        hist.append((tr_loss, va_loss))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  decoder epoch {ep + 1:3d}  train {tr_loss:.4f}  held-out {va_loss:.4f}")

    if not args.load:
        torch.save({"state_dict": dec.state_dict(), "res": args.res, "emb_dim": z_tr.size(1)}, ckpt)
        print(f"saved decoder to {ckpt}")

        # loss curve
        plt.figure(figsize=(5, 3))
        plt.plot([h[0] for h in hist], label="train episodes"); plt.plot([h[1] for h in hist], label="held-out episodes")
        plt.xlabel("decoder epoch"); plt.ylabel("L1 + MSE"); plt.legend(); plt.tight_layout()
        plt.savefig(OUT_DIR / f"{args.model}_decoder_loss{tag}.png", dpi=100); plt.close()

    # 3. predictions on held-out episodes
    a_all = act[:].astype(np.float64)
    ok = ~np.isnan(a_all).any(1)
    a_mean, a_std = a_all[ok].mean(0), a_all[ok].std(0, ddof=1)  # same z-score as train.py
    H, K = 3, args.rollout
    n_slots = H + K
    span = n_slots * fs
    dec.eval()
    lat_pred, lat_copy = np.zeros(K), np.zeros(K)
    n_lat = 0

    vis_eps = [e for e in val_eps if lens[e] >= span]
    for s, e in enumerate(rng.choice(vis_eps, size=min(len(vis_eps), max(args.n_vis, 20)), replace=False)):
        if args.where == "start":
            t0 = offs[e]
        elif args.where == "end":
            t0 = offs[e] + lens[e] - span
        else:
            t0 = offs[e] + rng.integers(0, lens[e] - span + 1)
        fidx = t0 + np.arange(n_slots) * fs
        z_real = encode_frames(model, pix, fidx, img_size, device).to(device)
        blocks = np.stack([np.nan_to_num((a_all[i:i + fs] - a_mean) / a_std, nan=0.0).reshape(-1) for i in fidx])
        one_step, preds = rollout(model, z_real[:H], torch.tensor(blocks, dtype=torch.float32, device=device), H)

        # latent error vs copy-last baseline
        lat_pred += ((preds - z_real[H:]) ** 2).mean(1).cpu().numpy()
        lat_copy += ((z_real[H - 1:H] - z_real[H:]) ** 2).mean(1).cpu().numpy()
        n_lat += 1

        if s >= args.n_vis:
            continue
        with torch.no_grad():
            rec_real = dec(z_real).cpu()
            rec_pred = dec(torch.cat([one_step, preds])).cpu()  # positions 1..n_slots-1
        real = to_target(pix[fidx], args.res)

        fig, axes = plt.subplots(3, n_slots, figsize=(1.9 * n_slots, 6.3))
        rows = ["real frame", "decode(real emb)\n= reconstruction", "decode(predicted emb)"]
        for c in range(n_slots):
            step = c * fs
            axes[0, c].imshow(real[c].permute(1, 2, 0))
            axes[0, c].set_title(f"step {step}" + (" (ctx)" if c < H else ""), fontsize=8,
                                 color="#2a7de1" if c < H else "black")
            axes[1, c].imshow(rec_real[c].permute(1, 2, 0))
            if c == 0:
                axes[2, c].text(0.5, 0.5, "no prediction\n(first frame)", ha="center", va="center", fontsize=7)
            else:
                axes[2, c].imshow(rec_pred[c - 1].permute(1, 2, 0).clamp(0, 1))
                kind = "1-step (real ctx)" if c < H else f"rollout +{c - H + 1}"
                axes[2, c].set_title(kind, fontsize=7, color="#2ca02c" if c < H else "#ff7f0e")
            for r in range(3):
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        for r in range(3):
            axes[r, 0].set_ylabel(rows[r], fontsize=8)
        fig.suptitle(f"{args.dataset} held-out episode {e}, start step {t0 - offs[e]}  |  frameskip {fs}, "
                     f"3 real context frames, then {K}-step autoregressive rollout with the real actions", fontsize=9)
        fig.tight_layout()
        out = OUT_DIR / f"{args.model}_pred_ep{e}{tag}_{args.where}.png"
        fig.savefig(out, dpi=110); plt.close(fig)
        print(f"saved {out}")

    print(f"\nlatent MSE on held-out episodes (avg over {n_lat} sequences), per rollout step:")
    print("  step   model   copy-last-baseline")
    for k in range(K):
        print(f"  +{k + 1:<4d} {lat_pred[k] / n_lat:7.3f}   {lat_copy[k] / n_lat:7.3f}")


if __name__ == "__main__":
    main()
