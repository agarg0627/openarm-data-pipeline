import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot_io import (
    DEFAULT_REPO, download_dataset, load_info, load_episodes_meta,
    load_frames, stack_column, iter_gray_frames,
)
from video_quality import frame_metrics, frame_flags

VEL_MAX_RAD_S = 10.0
ACC_MAX_RAD_S2 = 500.0
DT_TOLERANCE = 0.5
FREEZE_SPEED_GATE = 0.5


def spike_mask(state, fps):
    mask = np.zeros(len(state), dtype=bool)
    if len(state) < 3:
        return mask
    dq = np.diff(state, axis=0)
    ddq = np.diff(state, n=2, axis=0)
    mask[1:] = (np.abs(dq) * fps > VEL_MAX_RAD_S).any(axis=1)
    mask[1:-1] |= (np.abs(ddq) * fps * fps > ACC_MAX_RAD_S2).any(axis=1)
    return mask


def max_identical_run(x):
    runs = np.ones(x.shape[1], dtype=int)
    best = np.ones(x.shape[1], dtype=int)
    for t in range(1, x.shape[0]):
        same = x[t] == x[t - 1]
        runs = np.where(same, runs + 1, 1)
        best = np.maximum(best, runs)
    return best


def joint_audit(df, info):
    fps = info["fps"]
    motor_names = info["features"]["observation.state"]["names"]["motors"]
    state = stack_column(df, "observation.state")
    action = stack_column(df, "action")
    ep_ids = df["episode_index"].to_numpy()
    ts = df["timestamp"].to_numpy()

    episodes = []
    for e in np.unique(ep_ids):
        m = ep_ids == e
        s, a, t = state[m], action[m], ts[m]
        vel = np.diff(s, axis=0) * fps
        dt = np.diff(t)
        track_err = np.abs(a[:-1] - s[1:])
        episodes.append({
            "episode_index": int(e),
            "length": int(m.sum()),
            "duration_s": float(t[-1] - t[0]),
            "nan_count": int(np.isnan(s).sum() + np.isnan(a).sum()),
            "timestamp_gaps": int((np.abs(dt - 1.0 / fps) > DT_TOLERANCE / fps).sum()),
            "vel_spike_frames": int(spike_mask(s, fps).sum()),
            "max_abs_vel": float(np.abs(vel).max()),
            "max_stuck_run_s": float(max_identical_run(s).max() / fps),
            "mean_track_err": float(track_err.mean()),
            "max_track_err": float(track_err.max()),
        })

    lengths = np.array([ep["length"] for ep in episodes])
    summary = {
        "episode_count": len(episodes),
        "total_frames": int(len(df)),
        "fps": fps,
        "length_frames": {
            "min": int(lengths.min()), "max": int(lengths.max()),
            "mean": float(lengths.mean()), "std": float(lengths.std()),
            "p5": float(np.percentile(lengths, 5)), "p95": float(np.percentile(lengths, 95)),
        },
        "episodes_with_nans": int(sum(ep["nan_count"] > 0 for ep in episodes)),
        "episodes_with_timestamp_gaps": int(sum(ep["timestamp_gaps"] > 0 for ep in episodes)),
        "episodes_with_vel_spikes": int(sum(ep["vel_spike_frames"] > 0 for ep in episodes)),
        "joint_range_min": dict(zip(motor_names, state.min(axis=0).round(4).tolist())),
        "joint_range_max": dict(zip(motor_names, state.max(axis=0).round(4).tolist())),
        "global_mean_track_err": float(np.mean([ep["mean_track_err"] for ep in episodes])),
    }
    return summary, episodes


def joint_speed_map(df, info):
    fps = info["fps"]
    state = stack_column(df, "observation.state")
    ep_ids = df["episode_index"].to_numpy()
    fi = df["frame_index"].to_numpy()
    speed = np.zeros(len(df))
    for e in np.unique(ep_ids):
        m = ep_ids == e
        speed[m] = np.abs(np.gradient(state[m], axis=0)).sum(axis=1) * fps
    return {(int(ep_ids[i]), int(fi[i])): speed[i] for i in range(len(df))}


def video_audit(root, info, ep_meta, speed_by_key, video_key):
    fps = info["fps"]
    h, w, _ = info["features"][video_key]["shape"]
    ck = f"videos/{video_key}/chunk_index"
    fk = f"videos/{video_key}/file_index"
    rows = []
    for (chunk, file), grp in ep_meta.groupby([ck, fk]):
        path = root / "videos" / video_key / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"
        bounds = [
            (int(r["episode_index"]),
             int(round(r[f"videos/{video_key}/from_timestamp"] * fps)),
             int(round(r[f"videos/{video_key}/to_timestamp"] * fps)))
            for _, r in grp.iterrows()
        ]
        prev = None
        last_ep = None
        for idx, gray in iter_gray_frames(path, w, h):
            ep = next((e for e, lo, hi in bounds if lo <= idx < hi), None)
            if ep is None:
                continue
            if ep != last_ep:
                prev = None
                last_ep = ep
            local = idx - next(lo for e, lo, hi in bounds if e == ep)
            m = frame_metrics(gray, prev)
            flags = frame_flags(m)
            if "frozen" in flags and speed_by_key.get((ep, local), 0.0) < FREEZE_SPEED_GATE:
                flags.remove("frozen")
            rows.append({
                "video_key": video_key, "episode_index": ep, "frame_index": local,
                **{k: (np.nan if v is None else round(v, 4)) for k, v in m.items()},
                "flags": ",".join(flags),
            })
            prev = gray

    vm = pd.DataFrame(rows)
    per_ep = []
    for e, g in vm.groupby("episode_index"):
        flagged = g["flags"] != ""
        per_ep.append({
            "episode_index": int(e),
            "frames": len(g),
            "flagged_frames": int(flagged.sum()),
            "blur_frames": int(g["flags"].str.contains("blur").sum()),
            "exposure_frames": int(g["flags"].str.contains("exposed").sum()),
            "frozen_frames": int(g["flags"].str.contains("frozen").sum()),
            "jump_frames": int(g["flags"].str.contains("jump").sum()),
            "lap_var_p5": float(g["lap_var"].quantile(0.05)),
            "luma_mean": float(g["luma"].mean()),
        })
    summary = {
        "video_key": video_key,
        "frames_audited": len(vm),
        "flagged_frames_total": int((vm["flags"] != "").sum()),
        "lap_var": {"min": float(vm["lap_var"].min()), "mean": float(vm["lap_var"].mean())},
        "luma": {"min": float(vm["luma"].min()), "max": float(vm["luma"].max()), "mean": float(vm["luma"].mean())},
        "interframe_diff_p99": float(vm["diff"].quantile(0.99)),
    }
    return summary, per_ep, vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = download_dataset(args.repo_id, with_videos=not args.skip_video)
    info = load_info(root)
    ep_meta = load_episodes_meta(root)
    df = load_frames(root)

    joint_summary, joint_eps = joint_audit(df, info)
    report = {"repo_id": args.repo_id, "joint": {"summary": joint_summary, "episodes": joint_eps}}

    if not args.skip_video:
        speed_by_key = joint_speed_map(df, info)
        video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
        report["video"] = {}
        vms = []
        for key in video_keys:
            vid_summary, vid_eps, vm = video_audit(root, info, ep_meta, speed_by_key, key)
            report["video"][key] = {"summary": vid_summary, "episodes": vid_eps}
            vms.append(vm)
        pd.concat(vms, ignore_index=True).to_parquet(out / "video_metrics.parquet", index=False)

    with open(out / "audit.json", "w") as f:
        json.dump(report, f, indent=2)
    printable = {"joint": joint_summary}
    if "video" in report:
        printable["video"] = {k: v["summary"] for k, v in report["video"].items()}
    print(json.dumps(printable, indent=2))
    print(f"wrote {out / 'audit.json'}")


if __name__ == "__main__":
    main()
