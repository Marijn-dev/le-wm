"""Print the columns (HDF5 datasets) of every .h5 file in ../data/datasets/."""

import os
from pathlib import Path

import h5py

DATA_DIR = Path(os.environ.get("STABLEWM_HOME", Path(__file__).resolve().parent.parent / "data")) / "datasets"


def print_columns(path: Path) -> None:
    print(f"\n=== {path.name} ===")
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name:<30} shape={obj.shape}  dtype={obj.dtype}")

        f.visititems(visit)


def print_first_episodes(path: Path, n: int = 2) -> None:
    with h5py.File(path, "r") as f:
        ep_len = f["ep_len"][:n]
        # ep_idx is per-step: read it at the start offset of each episode
        offsets = f["ep_offset"][:n] if "ep_offset" in f else [0, *ep_len.cumsum()[:-1]]
        idx_key = "ep_idx" if "ep_idx" in f else "episode_idx"
        ep_idx = [int(f[idx_key][o]) for o in offsets]
        print(f"  first {n} episodes:")
        for i in range(n):
            print(f"    episode {i}: ep_idx={ep_idx[i]}  ep_len={int(ep_len[i])}")


if __name__ == "__main__":
    for path in sorted(DATA_DIR.glob("*.h5")):
        print_columns(path)
        print_first_episodes(path)
