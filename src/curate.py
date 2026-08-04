import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from lerobot_io import DEFAULT_REPO, download_dataset, load_info, load_frames, stack_column
from audit import spike_mask, max_identical_run, VEL_MAX_RAD_S, ACC_MAX_RAD_S2

MIN_EPISODE_SECONDS = 2.0
MAX_VEL_SPIKE_FRAMES = 5
MAX_STUCK_SECONDS = 1.0
IDLE_SPEED_RAD_S = 0.05
IDLE_PAD_FRAMES = 25
SMOOTH_WINDOW = 9
SMOOTH_POLY = 3
MAX_BAD_FRAME_FRACTION = 0.2


def smooth_arm_joints(x, gripper_idx):
    y = x.copy()
    if len(x) >= SMOOTH_WINDOW:
        arm = [j for j in range(x.shape[1]) if j not in gripper_idx]
        y[:, arm] = savgol_filter(x[:, arm], SMOOTH_WINDOW, SMOOTH_POLY, axis=0)
    return y


def active_range(state, fps):
    speed = np.abs(np.gradient(state, axis=0)).sum(axis=1) * fps
    kernel = np.ones(IDLE_PAD_FRAMES) / IDLE_PAD_FRAMES
    speed = np.convolve(speed, kernel, mode="same")
    active = np.where(speed > IDLE_SPEED_RAD_S)[0]
    if len(active) == 0:
        return None
    lo = max(0, int(active[0]) - IDLE_PAD_FRAMES)
    hi = min(len(state), int(active[-1]) + IDLE_PAD_FRAMES + 1)
    return lo, hi


def curate_episode(ep_df, fps, gripper_idx, ep_vm=None):
    state = stack_column(ep_df, "observation.state")
    action = stack_column(ep_df, "action")
    n = len(ep_df)
    decision = {
        "episode_index": int(ep_df["episode_index"].iloc[0]),
        "original_frames": n,
        "action": "keep",
        "reasons": [],
    }

    spike_frames = int(spike_mask(state, fps).sum())
    nans = int(np.isnan(state).sum() + np.isnan(action).sum())
    stuck_s = float(max_identical_run(state).max() / fps) if n > 1 else 0.0
    if n < MIN_EPISODE_SECONDS * fps:
        decision.update(action="drop", reasons=[f"shorter than {MIN_EPISODE_SECONDS}s"])
    elif nans > 0:
        decision.update(action="drop", reasons=[f"{nans} NaN values"])
    elif spike_frames > MAX_VEL_SPIKE_FRAMES:
        decision.update(action="drop", reasons=[f"{spike_frames} velocity-spike frames"])
    elif stuck_s > MAX_STUCK_SECONDS:
        decision.update(action="drop", reasons=[f"joint stuck at one value for {stuck_s:.1f}s"])
    if decision["action"] == "drop":
        return decision, None, None

    rng = active_range(state, fps)
    if rng is None:
        decision.update(action="drop", reasons=["no joint motion"])
        return decision, None, None
    lo, hi = rng
    if (lo, hi) != (0, n):
        decision["reasons"].append(f"trimmed idle frames to [{lo}, {hi})")
    ep_df = ep_df.iloc[lo:hi].reset_index(drop=True)
    state, action = state[lo:hi], action[lo:hi]

    bad_frac = 0.0
    frame_ok = np.ones(len(ep_df), dtype=bool)
    if ep_vm is not None and len(ep_vm) == 0:
        decision["action"] = "drop"
        decision["reasons"].append("episode missing from video metrics")
        return decision, None, None
    if ep_vm is not None:
        bad = ep_vm.assign(bad=ep_vm["flags"] != "").groupby("frame_index")["bad"].any()
        frame_ok = (~bad.reindex(ep_df["frame_index"].to_numpy()).fillna(True)).to_numpy()
        bad_frac = 1.0 - frame_ok.mean()
    if bad_frac > MAX_BAD_FRAME_FRACTION:
        decision["action"] = "drop"
        decision["reasons"].append(f"{bad_frac:.0%} bad video frames")
        return decision, None, None
    if bad_frac > 0:
        decision["reasons"].append(f"{(~frame_ok).sum()} bad video frames masked")

    sm_state = smooth_arm_joints(state, gripper_idx)
    sm_action = smooth_arm_joints(action, gripper_idx)
    arm = [j for j in range(state.shape[1]) if j not in gripper_idx]
    disp = {
        "observation.state": np.abs(sm_state - state)[:, arm],
        "action": np.abs(sm_action - action)[:, arm],
    }
    ep_df["observation.state"] = list(sm_state.astype(np.float32))
    ep_df["action"] = list(sm_action.astype(np.float32))
    ep_df["frame_ok"] = frame_ok
    decision["kept_frames"] = len(ep_df)
    return decision, ep_df, disp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--video-metrics", default="reports/video_metrics.parquet")
    ap.add_argument("--out", default="curated")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    root = download_dataset(args.repo_id, with_videos=False)
    info = load_info(root)
    fps = info["fps"]
    motors = info["features"]["observation.state"]["names"]["motors"]
    gripper_idx = [i for i, n in enumerate(motors) if "gripper" in n]
    df = load_frames(root)

    vm = None
    vm_path = Path(args.video_metrics)
    if vm_path.exists():
        vm = pd.read_parquet(vm_path)

    decisions = []
    kept_frames = 0
    disp = {"observation.state": [], "action": []}
    for e in df["episode_index"].unique():
        ep_df = df[df["episode_index"] == e].reset_index(drop=True)
        ep_vm = vm[vm["episode_index"] == e] if vm is not None else None
        decision, curated, d = curate_episode(ep_df, fps, gripper_idx, ep_vm)
        if curated is not None:
            curated.to_parquet(out / "data" / f"episode_{int(e):06d}.parquet", index=False)
            kept_frames += len(curated)
            for k in disp:
                disp[k].append(d[k])
        decisions.append(decision)

    episodes_kept = sum(d["action"] == "keep" for d in decisions)
    curated_info = dict(info)
    curated_info["total_episodes"] = episodes_kept
    curated_info["total_frames"] = kept_frames
    curated_info["splits"] = {"train": f"0:{episodes_kept}"}
    with open(out / "meta" / "info.json", "w") as f:
        json.dump(curated_info, f, indent=2)

    report = {
        "repo_id": args.repo_id,
        "video_metrics_used": vm is not None,
        "config": {
            "min_episode_seconds": MIN_EPISODE_SECONDS,
            "vel_max_rad_s": VEL_MAX_RAD_S,
            "acc_max_rad_s2": ACC_MAX_RAD_S2,
            "max_vel_spike_frames": MAX_VEL_SPIKE_FRAMES,
            "max_stuck_seconds": MAX_STUCK_SECONDS,
            "idle_speed_rad_s": IDLE_SPEED_RAD_S,
            "savgol": {"window": SMOOTH_WINDOW, "poly": SMOOTH_POLY, "gripper_excluded": True},
            "max_bad_frame_fraction": MAX_BAD_FRAME_FRACTION,
        },
        "smoothing_displacement_mrad": {
            k: {
                "mean": round(float(np.concatenate(v).mean() * 1000), 3),
                "p99": round(float(np.quantile(np.concatenate(v), 0.99) * 1000), 3),
                "max": round(float(np.concatenate(v).max() * 1000), 2),
            } if v else None
            for k, v in disp.items()
        },
        "episodes_in": len(decisions),
        "episodes_kept": episodes_kept,
        "frames_in": int(len(df)),
        "frames_kept": kept_frames,
        "decisions": decisions,
    }
    with open(out / "curation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "decisions"}, indent=2))
    print(f"wrote {out / 'curation_report.json'} and {episodes_kept} episode parquets")


if __name__ == "__main__":
    main()
