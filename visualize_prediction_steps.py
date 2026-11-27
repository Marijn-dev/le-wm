"""Show what LeWM sees and predicts at each timestep, for one real sample per dataset.

Top rows   (TRAINING): one sample, causal attention ->
    pred 1: frame 0           + its action block  -> frame 1*fs
    pred 2: frames 0, fs      + their action blocks -> frame 2*fs
    pred 3: frames 0, fs, 2fs + their action blocks -> frame 3*fs
Bottom rows (INFERENCE rollout, history window = 3): starts from 3 real frames, then slides;
    slots filled by the model's own earlier prediction get a dashed orange border
    (ground-truth image shown; the model would use its predicted embedding there).

Under every row is an action timeline: x = raw step, one coloured line per action dimension.
Only the action blocks the model receives in that row are drawn in colour; the rest is faint grey.

Usage:  python visualize_prediction_steps.py [--frameskip N]   (default: from config/train/data/*.yaml)
"""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from visualize_samples import DATA_DIR, HISTORY_SIZE, OUT_DIR, episode_bounds, first_key, frameskip_for, to_hwc

ROLLOUT_STEPS = 4
SEED = 1

# frame roles
C_INPUT, C_TARGET, C_PRED, C_UNSEEN = "#2a7de1", "#2ca02c", "#ff7f0e", "#cccccc"
# action dimensions (chosen to not clash with the role colours above)
ACT_COLORS = ["#7b3294", "#e7298a", "#1b9e77", "#a6761d", "#666666", "#e6ab02"]


def frame_border(ax, color, dashed=False, lw=4):
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=color, lw=lw,
                           ls="--" if dashed else "-", clip_on=False))


def blank(ax, text):
    ax.set_facecolor("#f4f4f4")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(C_UNSEEN)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, color="#888", transform=ax.transAxes)


def draw_timeline(ax, all_acts, fs, n_cols, used_blocks, target_col, lim):
    """all_acts: (n_cols*fs, act_dim) actions from sample start. used_blocks: block indices given to the model."""
    n = n_cols * fs
    x = np.arange(n)
    for d in range(all_acts.shape[1]):
        ax.plot(x, all_acts[:, d], color="#dddddd", lw=1, zorder=1)  # context: everything, faint
        for b in used_blocks:  # what the model actually receives, coloured
            s = slice(b * fs, (b + 1) * fs)
            ax.step(x[s], all_acts[s, d], where="post", color=ACT_COLORS[d], lw=1.8, zorder=3,
                    marker="o", ms=2.5)
    for b in used_blocks:
        ax.axvspan(b * fs - 0.5, (b + 1) * fs - 0.5, color=C_INPUT, alpha=0.06, zorder=0)
    for c in range(n_cols + 1):  # frame times
        ax.axvline(c * fs - 0.5, color="#999", lw=0.6, ls=":", zorder=0)
    ax.axvline(target_col * fs - 0.5, color=C_TARGET, lw=2, zorder=2)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-lim, lim)
    ax.set_xticks(np.arange(0, n + 1, fs))
    ax.tick_params(labelsize=7)
    ax.set_xlabel("raw step", fontsize=7, labelpad=1)
    ax.set_ylabel("action\nvalue", fontsize=7)


def zscore_stats(act):
    """Same as utils.get_column_normalizer: per-dim mean/std over all rows without NaNs."""
    a = act[:].astype(np.float64)
    a = a[~np.isnan(a).any(axis=1)]
    return a.mean(0), a.std(0, ddof=1)  # torch .std() is unbiased


def visualize(path: Path, rng, fs_override=None, normalize=False):
    fs = fs_override or frameskip_for(path.name)
    H = HISTORY_SIZE
    n_cols = H + ROLLOUT_STEPS
    with h5py.File(path, "r") as f:
        pix = f[first_key(f, "pixels")]
        act = f[first_key(f, "action")]
        act_dim = act.shape[1]
        offs, lens = episode_bounds(f)
        need = n_cols * fs
        ep = rng.choice(np.flatnonzero(lens >= need))
        t0 = offs[ep] + rng.integers(0, lens[ep] - need + 1)
        all_acts = act[t0:t0 + need]
        if normalize:
            mean, std = zscore_stats(act)
            print(f"{path.name}: action mean={mean.round(4)}  std={std.round(4)}")
            all_acts = (all_acts - mean) / std
            lim = max(1.0, float(np.nanmax(np.abs(all_acts)))) * 1.15
        else:
            lim = max(1e-6, float(np.nanmax(np.abs(act[: min(len(act), 20000)])))) * 1.15
        img = lambda k: to_hwc(pix[t0 + k * fs])

        n_rows = H + ROLLOUT_STEPS
        fig = plt.figure(figsize=(2.3 * n_cols + 2.2, 3.4 * n_rows + 1.8))
        outer = fig.add_gridspec(n_rows, 1, hspace=0.45, top=0.925, bottom=0.025, left=0.12, right=0.99)

        def row_axes(r):
            g = outer[r].subgridspec(2, n_cols, height_ratios=[2.6, 1.3], hspace=0.28, wspace=0.06)
            return [fig.add_subplot(g[0, c]) for c in range(n_cols)], fig.add_subplot(g[1, :])

        def show(ax, c, color, title, dashed=False, bold=False):
            ax.imshow(img(c)); ax.axis("off"); frame_border(ax, color, dashed)
            ax.set_title(title, fontsize=8, color=color, fontweight="bold" if bold else "normal")

        def row_label(ax, text):
            ax.text(-0.12, 0.5, text, transform=ax.transAxes, ha="right", va="center",
                    fontsize=11, fontweight="bold")

        # ---------------- TRAINING ----------------
        for p in range(H):
            ims, tl = row_axes(p)
            for c in range(n_cols):
                if c <= p:
                    show(ims[c], c, C_INPUT, f"input: step {c * fs}")
                elif c == p + 1:
                    show(ims[c], c, C_TARGET, f"PREDICT: step {c * fs}", bold=True)
                elif c <= H:
                    blank(ims[c], f"step {c * fs}\nnot visible\n(causal mask)")
                else:
                    ims[c].axis("off")
            draw_timeline(tl, all_acts, fs, n_cols, used_blocks=range(p + 1), target_col=p + 1, lim=lim)
            row_label(ims[0], f"TRAIN\npred {p + 1}")

        # ---------------- INFERENCE ROLLOUT ----------------
        for r in range(ROLLOUT_STEPS):
            ims, tl = row_axes(H + r)
            window, target = range(r, r + H), r + H
            for c in range(n_cols):
                if c in window:
                    real = c < H
                    show(ims[c], c, C_INPUT if real else C_PRED,
                         f"{'real' if real else 'own pred'}: step {c * fs}", dashed=not real)
                elif c == target:
                    show(ims[c], c, C_TARGET, f"PREDICT: step {c * fs}", bold=True)
                elif c < r:
                    blank(ims[c], f"step {c * fs}\ndropped\n(window = {H})")
                else:
                    ims[c].axis("off")
            draw_timeline(tl, all_acts, fs, n_cols, used_blocks=window, target_col=target, lim=lim)
            row_label(ims[0], f"ROLLOUT\nstep {r + 1}")

        # ---------------- legend + title ----------------
        handles = [Line2D([], [], color=ACT_COLORS[d], lw=2.5, marker="o", ms=4, label=f"action dim {d}")
                   for d in range(act_dim)]
        handles += [
            Line2D([], [], color="#dddddd", lw=2, label="actions not given to model"),
            Rectangle((0, 0), 1, 1, fc="none", ec=C_INPUT, lw=3, label="real input frame"),
            Rectangle((0, 0), 1, 1, fc="none", ec=C_PRED, lw=3, ls="--", label="model's own earlier prediction"),
            Rectangle((0, 0), 1, 1, fc="none", ec=C_TARGET, lw=3, label="frame to predict (green line = its step)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.965), ncol=5, fontsize=9,
                   frameon=False)
        fig.suptitle(
            f"{path.name}   episode {int(f[first_key(f, 'ep_idx', 'episode_idx')][t0])}, "
            f"start step {t0 - offs[ep]}   |   frameskip {fs}: each frame comes with the next {fs} actions "
            f"({fs} × {act_dim} = {fs * act_dim} numbers)"
            + ("\nactions z-score normalized per dimension, as in train.py (y = std devs from dataset mean)"
               if normalize else ""), fontsize=11, y=0.995)
        if normalize:
            for a in fig.axes:
                if a.get_ylabel():
                    a.set_ylabel("normalized\naction (σ)", fontsize=7)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f"{path.stem}_prediction_steps_fs{fs}{'_norm' if normalize else ''}.png"
        fig.savefig(out, dpi=100)
        plt.close(fig)
        print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frameskip", type=int, default=None, help="override frameskip for all datasets")
    ap.add_argument("--normalize", action="store_true", help="z-score actions per dim, as train.py does")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    for path in sorted(DATA_DIR.glob("*.h5")):
        visualize(path, rng, args.frameskip, args.normalize)
