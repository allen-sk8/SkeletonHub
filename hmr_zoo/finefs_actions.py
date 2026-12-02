"""Read one action (jump or spin) of the FineFS v2 action lists. numpy only, CPU.

    from hmr_zoo.finefs_actions import load_list, load_action
    rows = load_list("jumps")                       # or "spins", "mix"; list of dicts, one per element
    a = load_action(rows[0])                        # default: the row's own range (jumps: take-off to landing)
    a = load_action(rows[0], before=25, after=25)   # 1 s more on each side (25 fps)
    a = load_action(rows[0], length=50)             # 50 frames centred on the take-off (jumps) / range middle (spins)
    a = load_action(rows[0], length=100, resample=64)   # then stretched to 64 samples
    a["joints"]   # (T,24,3) SMPL joints, GVHMR world of one segment, metres, Y up, ice at y = 0 (variant "image")

Lists: /home/allen/datasets/FineFS/actions/{jumps,spins,mix}.csv (see README.md there). A row's own range is
[range_start, range_end): for a jump with a measured take-off it is first take-off to last landing, otherwise the
annotated time (whole seconds, so up to a second loose on each side). anchor_frame is the take-off for jumps, else
the middle of the annotated range.

World coordinates: every 3D segment has its own world frame, so frames of the window that belong to another segment
than the anchor's are set to NaN (keep_other_segments=True keeps them, but then positions jump at the border).
Frames without 3D are NaN as well; a["valid"] marks the frames that have data.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path("/home/allen/datasets/FineFS")
INT_COLS = ("element_no", "video_frames", "ann_start_frame", "ann_end_frame", "anchor_frame", "range_start", "range_end",
            "segment_id", "no3d_in_range", "no3d_in_ann", "closeup_in_range", "n_parts", "n_parts_measured")
FLOAT_COLS = ("bv", "goe", "score_of_panel", "fps", "takeoff_frame", "landing_frame", "last_landing_frame", "revolutions")
BOOL_COLS = ("crosses_segment", "usable", "vo_failed")


def load_list(name: str = "mix", root: Path | str = ROOT) -> list[dict]:
    """Rows of actions/<name>.csv with numbers converted (empty cells -> None)."""
    rows = []
    with open(Path(root) / "actions" / f"{name}.csv") as fh:
        for r in csv.DictReader(fh):
            for k in INT_COLS:
                r[k] = int(float(r[k])) if r.get(k) not in (None, "") else None
            for k in FLOAT_COLS:
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            for k in BOOL_COLS:
                r[k] = {"True": True, "False": False}.get(r.get(k), None)
            rows.append(r)
    return rows


@lru_cache(maxsize=8)
def _video(vid: str, root: str):
    R = Path(root)
    g = np.load(R / "3_gvhmr" / vid / "gvhmr_fast.npz")
    keys = ("segment_id", "joints24_world", "joints24_cam", "smpl_world_global_orient", "smpl_world_body_pose",
            "smpl_world_betas", "smpl_world_transl", "cam_vo_failed")
    d = {k: g[k] for k in keys}
    w = np.load(R / "6_world" / vid / "world.npz")
    d["offset_image"], d["offset_rotation"] = w["offset_image"], w["offset_rotation"]
    d["kp2d"] = np.load(R / "2_pose2d" / vid / "vitpose_h.npz")["kp2d"]
    d["closeup"] = np.load(R / "4_flags" / vid / "flags.npz")["closeup_face"]
    return d


def frame_window(row: dict, before: int = 0, after: int = 0, length: int | None = None, ref: str = "auto"):
    """(start, end_exclusive) in video frames, may reach outside the video (filled with NaN by load_action).

    ref="auto": the row's range (jumps: take-off to landing when measured, else the annotation);
    ref="annotation": the annotated time. length=N: N frames centred on anchor_frame (ref="auto") or on the middle of
    the annotation (ref="annotation"), before/after ignored."""
    if ref == "annotation":
        a, b = row["ann_start_frame"], row["ann_end_frame"]
        c = (a + b) // 2
    elif ref == "auto":
        a, b, c = row["range_start"], row["range_end"], row["anchor_frame"]
    else:
        raise ValueError(ref)
    if length:
        s = c - length // 2
        return s, s + length
    return a - before, b + after


def _take(arr, s, e):
    n = len(arr)
    out = np.full((e - s,) + arr.shape[1:], np.nan, np.float32)
    lo, hi = max(s, 0), min(e, n)
    if hi > lo:
        out[lo - s:hi - s] = arr[lo:hi]
    return out


def _resample(x, n_out):
    T = len(x)
    if T == n_out:
        return x
    t_in, t_out = np.arange(T), np.linspace(0, T - 1, n_out)
    flat = x.reshape(T, -1)
    o = np.stack([np.interp(t_out, t_in, flat[:, k]) for k in range(flat.shape[1])], 1)
    return o.reshape((n_out,) + x.shape[1:]).astype(np.float32)


def load_action(row: dict, before: int = 0, after: int = 0, length: int | None = None, resample: int | None = None,
                ref: str = "auto", variant: str = "image", keep_other_segments: bool = False,
                root: Path | str = ROOT) -> dict:
    """Skeleton of one list row.

    variant: "image" (6_world offset_image: on the ice, jump height measured in the image; default),
             "rotation" (6_world offset_rotation), "gvhmr" (3_gvhmr joints24_world as they are).
    Returns joints (T,24,3) world, transl (T,3), global_orient (T,3), body_pose (T,63), betas (T,10),
    joints_cam (T,24,3), kp2d (T,17,3), valid (T,) bool, closeup (T,) bool, frames (T,) video frame numbers
    (before resampling; -1 outside the video), segment_id (T,), and the row itself under "row".
    resample=N stretches every array to N samples by linear interpolation (NaN spreads to neighbours; valid is
    resampled with nearest). Rotations (global_orient, body_pose, axis-angle) are interpolated component-wise too,
    which is only approximate between frames far apart; prefer joints when resampling strongly."""
    d = _video(str(row["video_id"]), str(root))
    s, e = frame_window(row, before, after, length, ref)
    seg = _take(d["segment_id"].astype(np.float32), s, e)
    keep = np.isfinite(seg) & (seg >= 0)
    if not keep_other_segments and row.get("segment_id") is not None and row["segment_id"] >= 0:
        keep &= seg == row["segment_id"]
    off = {"image": d["offset_image"], "rotation": d["offset_rotation"], "gvhmr": None}[variant]
    J = _take(d["joints24_world"], s, e)
    tr = _take(d["smpl_world_transl"], s, e)
    if off is not None:
        o = _take(off, s, e)
        J = J + o[:, None, :]
        tr = tr + o
    out = {"joints": J, "transl": tr,
           "global_orient": _take(d["smpl_world_global_orient"], s, e),
           "body_pose": _take(d["smpl_world_body_pose"], s, e),
           "betas": _take(d["smpl_world_betas"], s, e),
           "joints_cam": _take(d["joints24_cam"], s, e),
           "kp2d": _take(d["kp2d"], s, e)}
    for k, v in out.items():
        if k != "kp2d":
            v[~keep] = np.nan
    frames = np.arange(s, e)
    frames[(frames < 0) | (frames >= len(d["segment_id"]))] = -1
    out.update(valid=keep, closeup=_take(d["closeup"].astype(np.float32), s, e) > 0.5,
               frames=frames, segment_id=np.where(np.isfinite(seg), seg, -1).astype(int))
    if resample:
        T = e - s
        near = np.clip(np.round(np.linspace(0, T - 1, resample)).astype(int), 0, T - 1)
        for k in ("joints", "transl", "global_orient", "body_pose", "betas", "joints_cam", "kp2d"):
            out[k] = _resample(out[k], resample)
        for k in ("valid", "closeup", "frames", "segment_id"):
            out[k] = out[k][near]
    out["window"] = (s, e)
    out["fps"] = row.get("fps") or 25.0
    out["row"] = row
    return out


def parts(row: dict) -> list[dict]:
    """Jump parts of a combination (take-off, landing, source, heights) from the row's parts_json."""
    return json.loads(row["parts_json"]) if row.get("parts_json") else []
