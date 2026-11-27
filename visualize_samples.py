"""Visualize LeWM-style training samples from each .h5 dataset in ../data/datasets/.

A sample mirrors what train.py feeds the model:
  num_steps = history_size + num_preds frames, taken every `frameskip` raw steps,
  each frame paired with the `frameskip` raw actions that follow it
  (concatenated into one action vector of size frameskip * action_dim).
"""

import os
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers compression filters used by tworoom.h5 pixels)
import matplotlib.pyplot as plt
import numpy as np
import yaml

DATA_DIR = Path(os.environ.get("STABLEWM_HOME", Path(__file__).resolve().parent.parent / "data")) / "datasets"
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "sample_viz"

CONFIG_DIR = Path(__file__).resolve().parent / "config" / "train" / "data"

HISTORY_SIZE = 3
NUM_PREDS = 1
DEFAULT_FRAMESKIP = 5
NUM_STEPS = HISTORY_SIZE + NUM_PREDS


def frameskip_for(h5_name: str) -> int:
    """Look up frameskip from the train data yaml whose dataset.name matches."""
    for cfg in CONFIG_DIR.glob("*.yaml"):
        ds = (yaml.safe_load(cfg.read_text()) or {}).get("dataset", {})
        if ds.get("name") == h5_name:
            return int(ds["frameskip"])
    return DEFAULT_FRAMESKIP
N_SAMPLES = 3
SEED = 0


def first_key(f, *names):
    for n in names:
        if n in f:
            return n
    raise KeyError(f"none of {names} in {list(f.keys())}")


def episode_bounds(f):
    """Return (offsets, lengths) per episode."""
    if "ep_len" in f:
        lens = f["ep_len"][:].astype(int)
        offs = f["ep_offset"][:].astype(int) if "ep_offset" in f else np.r_[0, np.cumsum(lens)[:-1]]
        return offs, lens
    idx = f[first_key(f, "ep_idx", "episode_idx")][:]
    change = np.flatnonzero(np.diff(idx)) + 1
    offs = np.r_[0, change]
    lens = np.diff(np.r_[offs, len(idx)])
    return offs, lens


def to_hwc(img):
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = img.transpose(1, 2, 0)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 1) if img.max() <= 1.0 else np.clip(img / 255, 0, 1)
    return img.squeeze()


def visualize(path: Path, rng):
    FRAMESKIP = frameskip_for(path.name)
    with h5py.File(path, "r") as f:
        pix_key = first_key(f, "pixels", "observation", "obs", "image")
        act_key = first_key(f, "action", "actions")
        idx_key = first_key(f, "ep_idx", "episode_idx")
        offs, lens = episode_bounds(f)

        span = (NUM_STEPS - 1) * FRAMESKIP + FRAMESKIP  # frames + trailing action block
        valid = np.flatnonzero(lens >= span)
        eps = rng.choice(valid, size=min(N_SAMPLES, len(valid)), replace=False)

        act_dim = f[act_key].shape[-1]
        act_sample = f[act_key][: min(len(f[act_key]), 20000)]
        act_lim = max(1e-6, float(np.nanmax(np.abs(act_sample)))) * 1.1
        print(f"  action min={np.nanmin(act_sample, 0).round(4)}  max={np.nanmax(act_sample, 0).round(4)}")
        print(f"{path.name}: pixels={f[pix_key].shape} {f[pix_key].dtype}, "
              f"action={f[act_key].shape}, {len(lens)} episodes, "
              f"model action input dim = {FRAMESKIP}*{act_dim} = {FRAMESKIP * act_dim}")

        fig, axes = plt.subplots(2 * len(eps), NUM_STEPS, figsize=(3 * NUM_STEPS, 5.2 * len(eps)),
                                 gridspec_kw={"height_ratios": [3, 1.6] * len(eps)})
        axes = np.atleast_2d(axes)
        for r, ep in enumerate(eps):
            start = offs[ep] + rng.integers(0, lens[ep] - span + 1)
            for t in range(NUM_STEPS):
                i = start + t * FRAMESKIP
                acts = f[act_key][i:i + FRAMESKIP]  # (FRAMESKIP, act_dim)
                role = "ctx" if t < HISTORY_SIZE else "target"

                ax = axes[2 * r, t]
                ax.imshow(to_hwc(f[pix_key][i]))
                ax.set_title(f"ep {int(f[idx_key][i])}  step {i - offs[ep]}  [{role}]", fontsize=9)
                ax.axis("off")

                ax = axes[2 * r + 1, t]
                if act_dim == 2:  # planar actions: draw the 5 sub-actions as arrows
                    ax.quiver(np.zeros(len(acts)), np.zeros(len(acts)), acts[:, 0], acts[:, 1],
                              np.arange(len(acts)), angles="xy", scale_units="xy", scale=1, cmap="viridis")
                    ax.set_xlim(-act_lim, act_lim); ax.set_ylim(-act_lim, act_lim); ax.set_aspect("equal")
                    ax.axhline(0, lw=.3, c="k"); ax.axvline(0, lw=.3, c="k")
                else:  # generic: one line per action dim across the FRAMESKIP sub-steps
                    for d in range(act_dim):
                        ax.plot(acts[:, d], marker="o", ms=3, label=f"a{d}")
                    ax.axhline(0, lw=.3, c="k")
                    ax.set_ylim(-act_lim, act_lim)
                    ax.set_xlabel("sub-step", fontsize=8)
                    if t == 0:
                        ax.legend(fontsize=6, ncol=act_dim, loc="upper left")
                ax.set_title(f"actions [{i}:{i + FRAMESKIP}]", fontsize=8)
                ax.tick_params(labelsize=7)

        fig.suptitle(f"{path.name} — {NUM_STEPS} frames @ frameskip {FRAMESKIP}, "
                     f"action dim {act_dim} (x{FRAMESKIP} = {FRAMESKIP * act_dim} into model)")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f"{path.stem}_samples.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"  saved {out}")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    for path in sorted(DATA_DIR.glob("*.h5")):
        visualize(path, rng)
