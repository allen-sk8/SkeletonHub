"""Jump height measured directly in the image (FineFS v2, prototype, CPU only). Second method next to
scripts/finefs_jump_height.py (flight time from body rotation + parabola); both are kept for comparison / ablation.

For each jump part found by finefs_jump_height.find_flights (which gives the time of fastest rotation):
  1. background homographies between consecutive frames (finefs_ground_track.background_homographies) are chained to
     a reference frame (the fastest-rotation frame), so every frame's ankle position is expressed in that frame's
     pixels with the camera's pan / tilt / zoom removed ("stabilised" image).
  2. lowest ankle (COCO ankles from 2_pose2d, confidence >= 0.3; the larger image y of the two) in stabilised pixels.
  3. the on-ice track: a straight line fitted (least squares) to the stabilised ankle height in 0.25-0.9 s before and
     after the reference frame (the skater glides on the ice there; the line absorbs moving towards / away).
  4. lift(t) = line(t) - ankle_y(t) in pixels -> metres with GVHMR's pelvis depth z at the reference frame:
     m = px * z / (f * cos(elevation)), elevation = ELEV_DEG of finefs_ground_track (camera looks down).
  5. take-off / landing: where lift crosses LIFT_ON (5 cm) around the maximum, linearly interpolated between frames
     (sub-frame). Flight time T_img = landing - take-off. Height h_img = maximum lift (ankle apex above the ice line).
     Also h_from_T = g T_img^2 / 8 (free fall from the measured flight time) as a cross-check.
A jump is marked unreliable when a homography in the window failed, the ankles are missing for > 20% of the frames,
the flight is shorter than 0.2 s or longer than 1.1 s, or the lift does not come back down within the window.

  python scripts/finefs_jump_image.py --ids 0,8,10           # prints one line per jump part
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finefs_ground_track import ELEV_DEG, background_homographies  # noqa: E402
from finefs_jump_height import D, G, find_flights  # noqa: E402

LIFT_ON = 0.05        # m, foot counted as off the ice above this
HALF_WIN = 1.2        # s, window around the fastest-rotation frame


def measure_jump(g, bj, kp, c, fps, video, hom=None, search_from=None):
    """search_from (video frame, optional): the apex is only searched after this frame (used when a combination's
    part locked onto the previous part); None = the original search."""
    f = float(g["K"][0, 0])
    n_all = len(g["present"])
    w = int(HALF_WIN * fps)
    f0, f1 = max(0, c - w), min(n_all, c + w + 1)
    boxes = [bj["tight_clean"][t] if bj["present"][t] else None for t in range(len(bj["present"]))]
    if hom is not None:                                          # precomputed for the whole video
        Hs = hom[0][f0:f1].copy(); Hs[0] = np.nan
    else:
        Hs, _ = background_homographies(video, boxes, f0, f1)
    n = f1 - f0
    r = c - f0
    out = {"ok": False}
    # chain: M[k] maps frame f0+k pixels -> reference frame pixels
    M = np.full((n, 3, 3), np.nan)
    M[r] = np.eye(3)
    for k in range(r + 1, n):                      # H[k]: k-1 -> k ; so k -> ref = M[k-1] @ inv(H[k])
        if np.isfinite(Hs[k]).all() and np.isfinite(M[k - 1]).all():
            M[k] = M[k - 1] @ np.linalg.inv(Hs[k])
    for k in range(r - 1, -1, -1):                 # k -> ref = M[k+1] @ H[k+1]
        if np.isfinite(Hs[k + 1]).all() and np.isfinite(M[k + 1]).all():
            M[k] = M[k + 1] @ Hs[k + 1]
    if not np.isfinite(M).all():
        out["why"] = "background homography failed in the window"
        return out
    a = kp[f0:f1, [15, 16]]                        # (n,2,3) ankles
    y = np.full(n, np.nan); x = np.full(n, np.nan)
    for k in range(n):
        good = [j for j in range(2) if np.isfinite(a[k, j, 0]) and a[k, j, 2] >= 0.3]
        if good:
            j = max(good, key=lambda j: a[k, j, 1])          # lowest ankle in the image
            p = M[k] @ np.array([a[k, j, 0], a[k, j, 1], 1.0])
            x[k], y[k] = p[:2] / p[2]
    if np.isnan(y).mean() > 0.2:
        out["why"] = "ankles missing"
        return out
    t = np.arange(n)
    ok = np.isfinite(y)
    y = np.interp(t, t[ok], y[ok])
    z = float(np.nanmedian(g["joints24_cam"][max(0, c - 3):c + 4, 0, 2]))
    mpp = z / (f * np.cos(np.radians(ELEV_DEG)))  # metres per reference-frame pixel (vertical lift)
    if METHOD == "contact":
        return _contact_method(out, y, t, n, r, mpp, fps, f0, z)
    lo, hi = int(0.25 * fps), int(0.9 * fps)
    base_idx = np.r_[max(0, r - hi):max(0, r - lo), min(n, r + lo):min(n, r + hi)]
    if len(base_idx) < 6:
        out["why"] = "window too short"
        return out
    A = np.c_[base_idx, np.ones(len(base_idx))]
    coef, *_ = np.linalg.lstsq(A, y[base_idx], rcond=None)
    line = coef[0] * t + coef[1]
    lift = (line - y) * mpp
    near = slice(max(0, r - int(0.5 * fps)), min(n, r + int(0.5 * fps)))
    if search_from is not None:
        near = slice(max(near.start, int(np.floor(search_from)) + 1 - f0), near.stop)
        if near.stop <= near.start:
            out["why"] = "no frames after the previous part in the window"
            return out
    pk = near.start + int(np.argmax(lift[near]))
    if lift[pk] < LIFT_ON:
        out["why"] = "no lift above 5 cm near the rotation"
        return out
    i = pk
    while i > 0 and lift[i - 1] > LIFT_ON:
        i -= 1
    j = pk
    while j < n - 1 and lift[j + 1] > LIFT_ON:
        j += 1
    if i == 0 or j == n - 1:
        out["why"] = "lift does not come back down in the window"
        return out
    # sub-frame crossings
    t_off = (i - 1) + (LIFT_ON - lift[i - 1]) / (lift[i] - lift[i - 1])
    t_on = j + (lift[j] - LIFT_ON) / (lift[j] - lift[j + 1])
    T = (t_on - t_off) / fps
    out.update(t_takeoff=f0 + t_off, t_landing=f0 + t_on, T_img=T, h_img=float(lift[pk]), h_from_T=G * T * T / 8,
               apex_frame=f0 + pk, z=z, lift=lift, f0=f0, M=M, ice_y=line, ankle_x=x, mpp=mpp)
    if not 0.2 <= T <= 1.1:
        out["why"] = f"flight {T:.2f} s out of range"
        return out
    out["ok"] = True
    return out


def _rec(m, fps):
    """The image part of a jumps.json record."""
    d = {"ok": bool(m["ok"]), "why": m.get("why")}
    if "T_img" in m:
        d.update(takeoff_frame=round(float(m["t_takeoff"]), 2), landing_frame=round(float(m["t_landing"]), 2),
                 flight_s=round(float(m["T_img"]), 3), apex_height_m=round(float(m["h_img"]), 3),
                 height_from_flight_m=round(float(m["h_from_T"]), 3),
                 height_and_flight_agree=bool(abs(m["h_img"] - m["h_from_T"]) < 0.15))
    return d


def image_flights(g, bj, kp, fps, video, hom, w0, w1, step=6):
    """Every separate flight the image method finds in frames [w0, w1), left to right: the apex search is moved along
    the window and, after each flight found, restarted after its landing. A flight counts only when its apex height
    and the height from its flight time (g T^2 / 8) agree within 15 cm (stage 6's agreement check); others (often a
    slow lift of the foot, e.g. 8 cm over 0.58 s) are skipped. Returns the measure_jump results of the flights."""
    out, after, c = [], w0 - 1, w0 + step
    while c < w1:
        m = measure_jump(g, bj, kp, c, fps, video, hom=hom, search_from=after)
        if m["ok"] and m["t_takeoff"] > after and m["t_landing"] < w1:
            if abs(m["h_img"] - m["h_from_T"]) < 0.15:
                out.append(m)
            after = float(m["t_landing"])
            c = max(c, int(after)) + step
        else:
            c += step
    return out


def measure_parts(g, bj, kp, ann, fps, video, hom=None, keys=None):
    """All jump parts of the annotation, in order: rotation flight (find_flights) and image measurement.
    Returns fl_rot, fl_img (flights for fix_vertical, rotation and image variants), jumps (the jumps.json records)
    and raw (the measure_jump result of each part that has an image measurement). keys: only these element keys.

    Combinations whose parts would overlap (2026-12-03 fix): if find_flights found the parts' rotation flights
    running into each other, or a part's flight in the image variant (image, else rotation) starts before the
    previous part's landing, the element is measured again from the image alone: image_flights lists every separate
    flight in the element's window; when their number equals the number of parts they are the parts, in order
    (rotation "how" = "image_flight": the rotation variant uses the image flight time, height g T^2 / 8), otherwise
    every part of the element is not measured (record found = false, why). Such records carry "repair". Elements
    without a conflict are measured exactly as before."""
    from finefs_jump_height import G
    parts = []
    a_ = ann if keys is None else {k: v for k, v in ann.items() if k in keys}
    find_flights(g, a_, fps, parts=parts)
    fl_rot, fl_img, jumps, raw = [], [], [], []
    groups = []
    for p in parts:
        if groups and groups[-1][0] == p["key"]:
            groups[-1][1].append(p)
        else:
            groups.append((p["key"], [p]))

    def base(p):
        e = ann[p["key"]]
        return {"element": p["element"], "revolutions": p["revolutions"], "goe": e.get("goe"), "annotated_time": e.get("time")}

    for key, ps in groups:
        if ps[0]["window"] is None:                      # time not readable
            jumps += [{"part": None, **base(p), "found": False, "why": p["why"]} for p in ps]
            continue
        conflict = ps[0]["why"] if ps[0]["conflict"] else None
        recs = []
        if not conflict:                                  # the original measurement
            last = None
            for p in ps:
                a, b, revs, how, el = p["flight"]
                m = measure_jump(g, bj, kp, (a + b) // 2, fps, video, hom=hom)
                rec = {"part": None, **base(p),
                       "rotation": {"flight_frames": [int(a), int(b)], "flight_s": round((b - a) / fps, 3),
                                    "how": how, "height_m": round(G * ((b - a) / fps) ** 2 / 8, 3)},
                       "image": _rec(m, fps)}
                if m["ok"]:
                    fr = (int(round(m["t_takeoff"])), int(round(m["t_landing"])) + 1, revs, "image", el, float(m["h_img"]))
                    rec["image_variant_uses"] = "image"
                    t0, t1 = float(m["t_takeoff"]), float(m["t_landing"])
                else:
                    fr = (a, b, revs, how, el)
                    rec["image_variant_uses"] = "rotation (image measurement failed)"
                    t0, t1 = float(a), float(b - 1)
                if last is not None and t0 < last:
                    conflict = "the flight of a part (image variant) started before the previous part's landing"
                    break
                last = t1
                recs.append((rec, p["flight"], fr, m))
        if conflict:
            w0, w1 = ps[0]["window"]
            found = image_flights(g, bj, kp, fps, video, hom, w0, w1)
            if len(found) == len(ps):
                note = (f"{conflict}; the element was measured again from the image: {len(found)} separate flights "
                        f"found in frames {w0}-{w1}, as many as parts")
                recs = []
                for p, m in zip(ps, found):
                    a, b = int(round(m["t_takeoff"])), int(round(m["t_landing"])) + 1
                    T = float(m["T_img"])
                    rec = {"part": None, **base(p),
                           "rotation": {"flight_frames": [a, b], "flight_s": round(T, 3), "how": "image_flight",
                                        "height_m": round(G * T ** 2 / 8, 3)},
                           "image": _rec(m, fps), "image_variant_uses": "image", "repair": note}
                    recs.append((rec, (a, b, p["revolutions"], "image_flight", p["element"]),
                                 (a, b, p["revolutions"], "image", p["element"], float(m["h_img"])), m))
            else:
                why = (f"{conflict}; measured again from the image: {len(found)} separate flights found in frames "
                       f"{w0}-{w1}, expected {len(ps)}, so no part is used")
                jumps += [{"part": None, **base(p), "found": False, "why": why} for p in ps]
                continue
        for rec, fr_rot, fr_img, m in recs:
            rec["part"] = len(fl_rot)
            fl_rot.append(fr_rot)
            fl_img.append(fr_img)
            jumps.append(rec)
            raw.append(m)
    return fl_rot, fl_img, jumps, raw


METHOD = "line"        # "line" (default): straight line fitted 0.25-0.9 s before and after the apex;
                       # "contact": ice line through take-off and landing found from ankle speed (tested 2026-11-24:
                       # worse - flights 0.1-0.2 s too long, height and flight time agree for 26% of jumps vs 59%)
V_FRAC = 0.15          # take-off / landing = where the ankle's vertical speed falls below this fraction of its peak


def _contact_method(out, y, t, n, r, mpp, fps, f0, z):
    """Take-off: going back from the apex, the last frame where the ankle still rises fast; landing: going forward,
    the first frame where it stops coming down. The ice is the straight line between the ankle at those two moments."""
    from scipy.ndimage import uniform_filter1d
    ys = uniform_filter1d(y, 3)
    near = slice(max(0, r - int(0.5 * fps)), min(n, r + int(0.5 * fps)))
    ap = near.start + int(np.argmin(ys[near]))                  # apex: highest ankle in the stabilised image
    up = -np.gradient(ys)                                       # px/frame, positive = moving up
    vmax_up = up[max(0, ap - int(0.5 * fps)):ap + 1].max()
    vmax_dn = (-up[ap:min(n, ap + int(0.5 * fps))]).max()
    if vmax_up <= 0 or vmax_dn <= 0:
        out["why"] = "no rise / fall around the apex"
        return out
    i = ap
    while i > 0 and not (up[i] > V_FRAC * vmax_up and up[i - 1] <= V_FRAC * vmax_up and i < ap - 1):
        i -= 1
    j = ap
    while j < n - 1 and not (-up[j] > V_FRAC * vmax_dn and -up[j + 1] <= V_FRAC * vmax_dn and j > ap + 1):
        j += 1
    if i <= 0 or j >= n - 1:
        out["why"] = "take-off or landing not found in the window"
        return out
    # sub-frame: interpolate the speed threshold crossing
    th_u, th_d = V_FRAC * vmax_up, V_FRAC * vmax_dn
    t_off = (i - 1) + (th_u - up[i - 1]) / (up[i] - up[i - 1])
    t_on = j + (-up[j] - th_d) / ((-up[j]) - (-up[j + 1]))
    line = ys[i - 1] + (ys[j + 1] - ys[i - 1]) * (t - (i - 1)) / ((j + 1) - (i - 1))
    lift = (line - ys) * mpp
    T = (t_on - t_off) / fps
    out.update(t_takeoff=f0 + t_off, t_landing=f0 + t_on, T_img=T, h_img=float(lift[ap]), h_from_T=G * T * T / 8,
               apex_frame=f0 + ap, z=z, lift=lift, f0=f0, method="contact")
    if not 0.2 <= T <= 1.1:
        out["why"] = f"flight {T:.2f} s out of range"
        return out
    if out["h_img"] < 0.1:
        out["why"] = "apex less than 10 cm above the ice line"
        return out
    out["ok"] = True
    return out


def measure_video(vid):
    g = np.load(D / "3_gvhmr" / vid / "gvhmr_fast.npz")
    bj = json.loads((D / "1_tracking" / vid / "boxes.json").read_text())
    kp = np.load(D / "2_pose2d" / vid / "vitpose_h.npz")["kp2d"]
    ann = json.loads((D / "annotation" / f"{vid}.json").read_text())["executed_element"]
    fps = float(g["fps"])
    res = []
    for a, b, revs, how, el in find_flights(g, ann, fps):
        m = measure_jump(g, bj, kp, (a + b) // 2, fps, D / "video" / f"{vid}.mp4")
        for k in ("lift", "M", "ice_y", "ankle_x"):
            m.pop(k, None)
        res.append({"id": vid, "element": el, "revs": revs, "rot_frames": [int(a), int(b)], "rot_how": how,
                    "T_rot": (b - a) / fps, **{k: (float(v) if isinstance(v, (np.floating, np.integer, float, int)) and not isinstance(v, bool) else v) for k, v in m.items()}})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default=None, help="write all results as JSON lines")
    ap.add_argument("--method", default=METHOD, choices=["contact", "line"])
    a = ap.parse_args()
    globals()["METHOD"] = a.method
    rows = []
    for vid in a.ids.split(","):
        for r in measure_video(vid):
            rows.append(r)
            s = (f"T_img {r['T_img']:.2f}s h_img {r['h_img'] * 100:.0f}cm h_from_T {r['h_from_T'] * 100:.0f}cm" if r["ok"]
                 else f"unreliable: {r.get('why')}")
            print(f"{vid:>4} {r['element']:12s} {r['revs']:>3} | rotation {r['T_rot']:.2f}s ({r['rot_how']}) | image {s}", flush=True)
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
