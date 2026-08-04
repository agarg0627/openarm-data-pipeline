import sys

import cv2
import numpy as np
import pandas as pd

from lerobot_io import (
    DEFAULT_REPO, download_dataset, load_info, load_frames,
    stack_column, video_files, iter_gray_frames,
)
from video_quality import frame_metrics, frame_flags
from curate import curate_episode


def set_state(ep_df, state):
    out = ep_df.copy()
    out["observation.state"] = list(state.astype(np.float32))
    return out


def make_cases(ep_df):
    state = stack_column(ep_df, "observation.state")
    n = len(ep_df)

    nan_state = state.copy()
    nan_state[100, 3] = np.nan

    spike_state = state.copy()
    for t in range(200, 260, 10):
        spike_state[t] += 0.4

    stuck_state = state.copy()
    stuck_state[100:180, 5] = stuck_state[100, 5]

    bad_vm = pd.DataFrame({
        "episode_index": ep_df["episode_index"].iloc[0],
        "frame_index": np.arange(n),
        "flags": ["blur" if i < 0.4 * n else "" for i in range(n)],
    })
    mask_vm = bad_vm.copy()
    mask_vm["flags"] = ["blur" if i < 10 else "" for i in range(n)]

    return [
        ("clean", ep_df, None, "keep", None),
        ("nan values", set_state(ep_df, nan_state), None, "drop", "NaN"),
        ("velocity spikes", set_state(ep_df, spike_state), None, "drop", "velocity-spike"),
        ("truncated to 1s", ep_df.iloc[:50].reset_index(drop=True), None, "drop", "shorter"),
        ("stuck joint 1.6s", set_state(ep_df, stuck_state), None, "drop", "stuck"),
        ("40% bad video frames", ep_df, bad_vm, "drop", "bad video"),
        ("10 bad video frames", ep_df, mask_vm, "keep", "masked"),
        ("missing video metrics", ep_df, bad_vm.iloc[0:0], "drop", "missing from video metrics"),
    ]


def video_cases(gray):
    h, _ = gray.shape
    blurred = cv2.GaussianBlur(gray, (31, 31), 8)
    dark = (gray * 0.08).astype(np.uint8)
    bright = np.clip(gray.astype(np.int16) + 220, 0, 255).astype(np.uint8)
    occluded = gray.copy()
    occluded[: int(0.95 * h)] = 0
    return [
        ("clean frame", gray, None, []),
        ("gaussian blurred", blurred, None, ["blur"]),
        ("darkened", dark, None, ["underexposed"]),
        ("brightened", bright, None, ["overexposed"]),
        ("mostly blacked out", occluded, None, ["occlusion"]),
        ("identical frame pair", gray, gray, ["frozen"]),
        ("jump between frames", bright, dark, ["jump"]),
    ]


def main():
    root = download_dataset(DEFAULT_REPO, with_videos=True)
    info = load_info(root)
    fps = info["fps"]
    motors = info["features"]["observation.state"]["names"]["motors"]
    gripper_idx = [i for i, n in enumerate(motors) if "gripper" in n]
    df = load_frames(root)
    ep_df = df[df["episode_index"] == 0].reset_index(drop=True)

    video_key = next(k for k, v in info["features"].items() if v["dtype"] == "video")
    h, w, _ = info["features"][video_key]["shape"]
    gray = next(iter_gray_frames(video_files(root, video_key)[0], w, h, limit=1))[1].copy()

    failures = 0
    for name, frame, prev, want in video_cases(gray):
        flags = frame_flags(frame_metrics(frame, prev))
        ok = set(want) <= set(flags) if want else not flags
        failures += not ok
        status = "ok" if ok else "FAIL"
        print(f"{status:4} {name:24} -> flags: {','.join(flags) or 'none'}")

    for name, case_df, ep_vm, want_action, want_reason in make_cases(ep_df):
        decision, _, _ = curate_episode(case_df.copy(), fps, gripper_idx, ep_vm)
        reasons = ", ".join(decision["reasons"]) or "none"
        got_reason = want_reason is None or any(want_reason in r for r in decision["reasons"])
        ok = decision["action"] == want_action and got_reason
        failures += not ok
        status = "ok" if ok else "FAIL"
        print(f"{status:4} {name:24} -> {decision['action']:4} reasons: {reasons}")

    if failures:
        print(f"{failures} case(s) failed")
        sys.exit(1)
    print("all filters validated")


if __name__ == "__main__":
    main()
