import cv2
import numpy as np

BLUR_MIN_LAPLACIAN_VAR = 25.0
DARK_LUMA_MAX = 25.0
BRIGHT_LUMA_MIN = 230.0
OCCLUSION_DARK_FRACTION = 0.85
CLIPPED_BRIGHT_FRACTION = 0.5
FREEZE_DIFF_MAX = 0.02
JUMP_DIFF_MIN = 60.0


def frame_metrics(gray, prev_gray=None):
    small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
    luma = float(gray.mean())
    dark_frac = float((gray < 10).mean())
    bright_frac = float((gray > 245).mean())
    diff = float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean()) if prev_gray is not None else None
    return {
        "lap_var": lap_var,
        "luma": luma,
        "dark_frac": dark_frac,
        "bright_frac": bright_frac,
        "diff": diff,
    }


def frame_flags(m):
    flags = []
    if m["lap_var"] < BLUR_MIN_LAPLACIAN_VAR:
        flags.append("blur")
    if m["luma"] < DARK_LUMA_MAX:
        flags.append("underexposed")
    if m["luma"] > BRIGHT_LUMA_MIN or m["bright_frac"] > CLIPPED_BRIGHT_FRACTION:
        flags.append("overexposed")
    if m["dark_frac"] > OCCLUSION_DARK_FRACTION:
        flags.append("occlusion")
    if m["diff"] is not None and m["diff"] < FREEZE_DIFF_MAX:
        flags.append("frozen")
    if m["diff"] is not None and m["diff"] > JUMP_DIFF_MIN:
        flags.append("jump")
    return flags
