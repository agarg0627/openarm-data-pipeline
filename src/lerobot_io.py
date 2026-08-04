import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

DEFAULT_REPO = "lerobot/aloha_sim_insertion_human"


def download_dataset(repo_id=DEFAULT_REPO, with_videos=True):
    patterns = ["meta/*", "data/*"]
    if with_videos:
        patterns.append("videos/*")
    root = snapshot_download(repo_id, repo_type="dataset", allow_patterns=patterns)
    return Path(root)


def load_info(root):
    with open(root / "meta" / "info.json") as f:
        return json.load(f)


def load_episodes_meta(root):
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_frames(root):
    files = sorted((root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def stack_column(df, col):
    return np.stack(df[col].to_numpy()).astype(np.float64)


def video_files(root, video_key):
    return sorted((root / "videos" / video_key).rglob("*.mp4"))


def iter_gray_frames(video_path, width, height, stride=1, limit=None):
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path)]
    if limit is not None:
        cmd += ["-frames:v", str(limit)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    frame_bytes = width * height
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 8)
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            if idx % stride == 0:
                yield idx, np.frombuffer(buf, dtype=np.uint8).reshape(height, width)
            idx += 1
    finally:
        proc.terminate()
        proc.stdout.close()
        proc.wait()
