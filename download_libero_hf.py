"""Download HuggingFaceVLA/libero LeRobot-format dataset into HF_HOME cache.

Used by the le-wm training pipeline (after schema mapping) to avoid running the
LIBERO simulator on AMD/ROCm where robosuite's EGL backend fails. We only need
the trajectories for training; live eval is deferred until we have a working
render path.
"""
import os
os.environ["HF_HOME"] = "/vast/users/hisham.cholakkal/documents/cachepath/hf"

import sys
from huggingface_hub import snapshot_download

REPO_ID = "HuggingFaceVLA/libero"
print(f"Downloading {REPO_ID} to HF_HOME={os.environ['HF_HOME']} ...", flush=True)
path = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    # No allow_patterns — pull the full set (4 suites, ~1.7M frames).
    # Use HF_HUB_ENABLE_HF_TRANSFER=1 if available for speed.
)
print(f"\nDataset cached at: {path}")

# Quick sanity scan
import pathlib
p = pathlib.Path(path)
ep_files = list(p.rglob("*.parquet")) + list(p.rglob("*.arrow"))
vid_files = list(p.rglob("*.mp4"))
print(f"  parquet/arrow shards: {len(ep_files)}")
print(f"  mp4 videos:          {len(vid_files)}")
print(f"  total size:          {sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) / 1e9:.1f} GB")
