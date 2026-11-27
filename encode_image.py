"""Load a trained LeWM checkpoint and encode dataset frames into representations.

    python encode_image.py --model lewm_cpu_test24_small --dataset cpu_test24.h5 --episode 0 --step 10
    python encode_image.py --model lewm_cpu_test24_small --dataset cpu_test24.h5 --index 0 1 2 --save out.npy

Checkpoints are read from $STABLEWM_HOME/checkpoints/<model>/ (config.json + weights_epoch_N.pt),
datasets from $STABLEWM_HOME/datasets/<dataset>.

Two representations per image:
  cls : ViT encoder output (CLS token), before the projector       (192,)
  emb : after the projector  -> the space the predictor and SIGReg work in (192,)
Use `emb` for anything you compare with predictions (rollouts, planning cost, probes, decoder).
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (tworoom.h5 pixels use a compression filter)
import hydra
import numpy as np
import stable_pretraining as spt
import torch
from torchvision.transforms import v2 as transforms

HOME = Path(os.environ.get("STABLEWM_HOME", Path.home() / ".stable_worldmodel"))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, epoch: int | None = None, device: str = "cpu"):
    ckpt_dir = HOME / "checkpoints" / name
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    if epoch is None:  # latest epoch
        epoch = max(int(p.stem.split("_")[-1]) for p in ckpt_dir.glob("weights_epoch_*.pt"))
    model = hydra.utils.instantiate(cfg)
    state = torch.load(ckpt_dir / f"weights_epoch_{epoch}.pt", map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval().requires_grad_(False)  # eval(): BatchNorm in projector uses running stats
    print(f"loaded {ckpt_dir.name} epoch {epoch}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    return model, cfg


def make_transform(img_size: int):
    """Same preprocessing as training (utils.get_img_preprocessor) and eval.py: ImageNet norm + resize."""
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=img_size),
    ])


def load_frames(dataset: str, indices):
    with h5py.File(HOME / "datasets" / dataset, "r") as f:
        idx_key = "ep_idx" if "ep_idx" in f else "episode_idx"
        order = np.argsort(indices)  # h5py needs increasing indices
        frames = np.empty((len(indices), *f["pixels"].shape[1:]), dtype=f["pixels"].dtype)
        frames[order] = f["pixels"][np.asarray(indices)[order]]
        eps = f[idx_key][:][indices]
        steps = f["step_idx"][:][indices] if "step_idx" in f else [None] * len(indices)
    return frames, eps, steps


def episode_step_to_index(dataset: str, episode: int, step: int) -> int:
    with h5py.File(HOME / "datasets" / dataset, "r") as f:
        return int(f["ep_offset"][episode]) + step


@torch.no_grad()
def encode(model, frames: np.ndarray, img_size: int, device: str):
    """frames: (N, H, W, 3) uint8 -> cls (N, D), emb (N, D)."""
    tf = make_transform(img_size)
    pixels = torch.stack([tf(fr) for fr in frames]).to(device)  # (N, 3, H, W)
    out = model.encoder(pixels, interpolate_pos_encoding=True)
    cls = out.last_hidden_state[:, 0]
    emb = model.projector(cls)
    # sanity check: identical to the training path model.encode({"pixels": (B, T, C, H, W)})
    emb_ref = model.encode({"pixels": pixels.unsqueeze(1)})["emb"][:, 0]
    assert torch.allclose(emb, emb_ref, atol=1e-5)
    return cls.cpu().numpy(), emb.cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lewm_cpu_test24_small", help="folder under $STABLEWM_HOME/checkpoints")
    ap.add_argument("--epoch", type=int, default=None, help="default: latest")
    ap.add_argument("--dataset", default="cpu_test24.h5")
    ap.add_argument("--index", type=int, nargs="*", help="global frame indices")
    ap.add_argument("--episode", type=int, help="use with --step instead of --index")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--save", type=str, help="save emb array to this .npy path")
    args = ap.parse_args()

    device = pick_device()
    model, cfg = load_model(args.model, args.epoch, device)
    img_size = cfg["encoder"]["image_size"]

    indices = args.index if args.index else [episode_step_to_index(args.dataset, args.episode or 0, args.step)]
    frames, eps, steps = load_frames(args.dataset, indices)
    cls, emb = encode(model, frames, img_size, device)

    for i, idx in enumerate(indices):
        print(f"\nframe {idx} (episode {eps[i]}, step {steps[i]})  image {frames[i].shape} -> emb {emb[i].shape}")
        print(f"  cls: mean={cls[i].mean():+.3f} std={cls[i].std():.3f}")
        print(f"  emb: mean={emb[i].mean():+.3f} std={emb[i].std():.3f}  first 8 = {np.round(emb[i][:8], 3)}")
    if len(indices) > 1:
        d = np.linalg.norm(emb[:, None] - emb[None], axis=-1)
        print("\npairwise L2 distance between embs:\n", np.round(d, 2))
    if args.save:
        np.save(args.save, emb)
        print(f"\nsaved emb {emb.shape} to {args.save}")
