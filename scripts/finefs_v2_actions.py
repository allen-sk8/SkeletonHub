"""FineFS v2 action lists (jumps, spins, both): one row per annotated element, no data copied (CPU only).

Writes <root>/actions/{jumps,spins,mix,all_elements}.csv, extra_jump_measurements.json and summary.json
(described in <root>/README.md).
Read a row's skeleton with hmr_zoo/finefs_actions.py (load_list, load_action).

What a row holds
  - the FineFS annotation of the element (name, base value, GOE, panel score, judges, marks such as "<" or "q"),
    its annotated time ("m-s,m-s", whole seconds) and that time in frames: ann_start_frame = start_s * fps,
    ann_end_frame = (end_s + 1) * fps (end exclusive: the annotation's last second is counted in full).
  - category from the element name (ISU codes: a leading digit = jump, "Sp" = spin, "Sq" = sequence). The annotation's
    coarse_class is empty for 658 elements and wrong for 20; category_source says where the category came from.
  - jumps: take-off and landing frames from 6_world/<id>/jumps.json (image method; rotation method when the image
    method failed). Stage 6 only measured elements whose coarse_class was "jump"; the jumps it skipped (empty or
    wrong class) are measured here with the same code (scripts/finefs_jump_height.find_flights and
    scripts/finefs_jump_image.measure_jump, homographies read from 6_world world.npz) and saved in
    extra_jump_measurements.json. Those jumps have no jump correction in 6_world offsets (flag no_s6_jump_fix).
  - the default range: jumps with a take-off = [first take-off, last landing + 1); otherwise the annotated range.
    anchor_frame = first take-off (jumps), else the middle of the annotated range. The reader cuts windows from these.
  - 3D coverage of the annotated range and of the default range: GVHMR segment ids, frames without 3D, close-up frames,
    whether the range crosses a segment border (different world frames) and quality flags.
  - two splits: split_5s (the old FineFS_5s train / valid / test, matched by video, element and annotated time) and
    split_event (whole competitions, short and free programme together, kept on one side; see info.txt).

  python scripts/finefs_v2_actions.py                 # all videos, 8 worker processes
  python scripts/finefs_v2_actions.py --ids 0,8 --out /tmp/x
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""     # CPU only

import argparse
import csv
import glob
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("/home/allen/datasets/FineFS")
OLD5S = Path("/home/allen/datasets/FineFS_5s/3_final")        # read only
REPO = Path(__file__).resolve().parents[1]

COLUMNS = [
    "action_id", "video_id", "element_key", "element_no", "element", "category", "category_source", "annotation_class",
    "base_type", "first_part", "revolutions", "n_parts", "level",
    "bv", "goe", "score_of_panel", "judge_scores", "marks",
    "competition", "event", "gender", "program", "fps", "video_frames",
    "ann_time", "ann_start_s", "ann_end_s", "ann_start_frame", "ann_end_frame",
    "takeoff_frame", "landing_frame", "last_landing_frame", "takeoff_source", "measured_in", "n_parts_measured",
    "parts_json",
    "anchor_frame", "anchor_source", "range_start", "range_end", "range_source",
    "segment_id", "segments_in_range", "crosses_segment", "no3d_in_range", "no3d_in_ann", "closeup_in_range",
    "vo_failed", "flags", "usable", "drop_reason",
    "split_5s", "clip_5s", "split_5s_note", "split_event",
]


def git_rev():
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip()
    except Exception:
        return "unknown"


def category_of(name: str) -> str:
    if re.search(r"sp", name, re.I):
        return "spin"
    if re.search(r"Sq", name):
        return "sequence"
    if re.match(r"^[1-4](A|T|S|Lo|Lz|F|Eu)", name):
        return "jump"
    return "unknown"


def parse_time(t: str):
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*,\s*(\d+)\s*-\s*(\d+)\s*$", str(t))
    if not m:
        return None
    a, b, c, d = map(int, m.groups())
    return a * 60 + b, c * 60 + d


def event_of(comp: str):
    c = comp.lower()
    c = re.sub(r"^(fs|sp)_", "", c).replace("_", "")
    gender = "men" if c.endswith("men") and not c.endswith("women") else "women"
    return c, gender


def marks_of(e):
    out = []
    for k in ("info", "linfo", "minfo", "rinfo", "finfo"):
        v = e.get(k)
        if isinstance(v, list) and v:
            out.append(f"{k}:" + "".join(str(x) for x in v))
    return " ".join(out)


def jump_parts(name):
    from finefs_jump_height import parts_revs
    return parts_revs(name)


def base_type(name, cat):
    if cat == "jump":
        m = re.match(r"^(\d)([A-Za-z]+)", name)
        return m.group(2) if m else ""
    if cat in ("spin", "sequence"):
        return re.sub(r"[\dBV*]+$", "", name)
    return ""


def old_5s_index():
    """(video id, element, time) -> (split, clip id). Clips whose key appears twice are marked ambiguous."""
    idx, dup = {}, set()
    for sp in ("train", "valid", "test"):
        for f in glob.glob(str(OLD5S / sp / "*" / "*" / "*_info.json")):
            d = json.load(open(f))
            key = (str(d["skater"]), d["element"], str(d["time"]))
            if key in idx:
                dup.add(key)
            idx[key] = (sp, Path(f).parent.name)
    return idx, dup


def measure_extra(vid, ann_extra, R: Path):
    """Stage-6 jump measurement for jumps stage 6 skipped (class empty or wrong). Same code, homographies from world.npz."""
    from finefs_jump_height import G, find_flights
    from finefs_jump_image import measure_jump
    g = np.load(R / "3_gvhmr" / vid / "gvhmr_fast.npz")
    g = {k: g[k] for k in ("present", "segment_id", "smpl_world_global_orient", "joints24_world", "joints24_cam", "K", "fps")}
    bj = json.loads((R / "1_tracking" / vid / "boxes.json").read_text()); bj["id"] = vid
    kp = np.load(R / "2_pose2d" / vid / "vitpose_h.npz")["kp2d"]
    w = np.load(R / "6_world" / vid / "world.npz")
    hom = (w["homography"].astype(np.float64), w["homography_inliers"].astype(np.float64))
    fps = float(g["fps"])
    out = []
    for key, e in ann_extra.items():
        e2 = dict(e, coarse_class="jump")
        for k, (a, b, revs, how, el) in enumerate(find_flights(g, {key: e2}, fps)):
            m = measure_jump(g, bj, kp, (a + b) // 2, fps, R / "video" / f"{vid}.mp4", hom=hom)
            rec = {"element_key": key, "part": k, "element": el, "revolutions": revs, "annotated_time": e.get("time"),
                   "rotation": {"flight_frames": [int(a), int(b)], "flight_s": round((b - a) / fps, 3), "how": how,
                                "height_m": round(G * ((b - a) / fps) ** 2 / 8, 3)},
                   "image": {"ok": bool(m["ok"]), "why": m.get("why")}}
            if "T_img" in m:
                rec["image"].update(takeoff_frame=round(float(m["t_takeoff"]), 2), landing_frame=round(float(m["t_landing"]), 2),
                                    flight_s=round(float(m["T_img"]), 3), apex_height_m=round(float(m["h_img"]), 3),
                                    height_from_flight_m=round(float(m["h_from_T"]), 3),
                                    height_and_flight_agree=bool(abs(m["h_img"] - m["h_from_T"]) < 0.15))
            out.append(rec)
    return out


def part_summary(p):
    """One jump part -> (take-off, landing (exclusive frame), source)."""
    im, ro = p["image"], p["rotation"]
    if im.get("ok"):
        return float(im["takeoff_frame"]), float(im["landing_frame"]), "image"
    a, b = ro["flight_frames"]
    return float(a), float(b - 1), "rotation_" + ro["how"]       # flight_frames end is exclusive


def do_video(args):
    vid, R = args
    R = Path(R)
    ann = json.loads((R / "annotation" / f"{vid}.json").read_text())
    g = np.load(R / "3_gvhmr" / vid / "gvhmr_fast.npz")
    seg = g["segment_id"].astype(int)
    vo_failed = g["cam_vo_failed"].astype(bool)
    fps = float(g["fps"])
    n = len(seg)
    closeup = np.load(R / "4_flags" / vid / "flags.npz")["closeup_face"].astype(bool)
    s6 = json.loads((R / "6_world" / vid / "jumps.json").read_text())["jumps"]
    event, gender = event_of(ann["competition"])
    elems = ann["executed_element"]
    program = "SP" if len(elems) <= 8 else "FS"

    # stage-6 parts grouped by (element, annotated time), in order
    s6_by = defaultdict(list)
    for p in s6:
        s6_by[(p["element"], p["annotated_time"])].append(p)
    # jumps stage 6 skipped: category jump by name, annotation class not "jump"
    extra_ann = {k: e for k, e in elems.items()
                 if category_of(e["element"]) == "jump" and e.get("coarse_class") != "jump" and parse_time(e["time"])}
    extra = measure_extra(vid, extra_ann, R) if extra_ann else []
    extra_by = defaultdict(list)
    for p in extra:
        extra_by[p["element_key"]].append(p)

    rows = []
    for no, (key, e) in enumerate(elems.items(), 1):
        name = str(e["element"]).strip()
        cat = category_of(name)
        acl = e.get("coarse_class")
        if cat == "unknown":
            src = "unknown element name"
        elif acl is None:
            src = "name (annotation class empty)"
        elif acl != cat:
            src = f"name (annotation said {acl})"
        else:
            src = "annotation (agrees with name)"
        r = {"action_id": f"{vid}_{no:02d}", "video_id": vid, "element_key": key, "element_no": no, "element": name,
             "category": cat, "category_source": src, "annotation_class": acl or "",
             "base_type": base_type(name, cat), "bv": e.get("bv"), "goe": e.get("goe"),
             "score_of_panel": e.get("score_of_pannel"), "judge_scores": json.dumps(e.get("judge_score")),
             "marks": marks_of(e), "competition": ann["competition"], "event": event, "gender": gender,
             "program": program, "fps": fps, "video_frames": n, "ann_time": e.get("time")}
        if cat == "jump":
            revs = jump_parts(name)
            r.update(first_part=name.split("+")[0], revolutions=revs[0] if revs else "", n_parts=len(revs))
        elif cat in ("spin", "sequence"):
            m = re.search(r"(\d)[BV*]*$", name)
            r.update(level=m.group(1) if m else "B" if name.endswith("B") else "")
        flags, drop = [], ""
        tt = parse_time(e.get("time"))
        if cat in ("unknown",):
            drop = f"unknown element name {name!r}"
        if tt is None:
            drop = drop or f"annotated time not readable {e.get('time')!r}"
        else:
            s0, s1 = tt
            a0, a1 = int(round(s0 * fps)), int(round((s1 + 1) * fps))
            if s1 < s0:
                drop = drop or "annotated end before start"
            if a0 >= n:
                drop = drop or "annotated time after the end of the video"
            a0, a1 = max(0, min(a0, n)), max(0, min(a1, n))
            r.update(ann_start_s=s0, ann_end_s=s1, ann_start_frame=a0, ann_end_frame=a1)
            if s1 - s0 > 90:
                flags.append("time_suspect")

        parts = []
        if cat == "jump" and not drop:
            if acl == "jump":
                parts = s6_by.get((e["element"], e["time"]), [])
                r["measured_in"] = "6_world/jumps.json"
            else:
                parts = extra_by.get(key, [])
                r["measured_in"] = "actions/extra_jump_measurements.json"
                flags.append("no_s6_jump_fix")
            r["n_parts_measured"] = len(parts)
            r["parts_json"] = json.dumps([{"takeoff": round(t, 2), "landing": round(l, 2), "source": s,
                                           "image_why": p["image"].get("why"),
                                           "apex_height_img_m": p["image"].get("apex_height_m"),
                                           "height_rot_m": p["rotation"]["height_m"],
                                           "heights_agree": p["image"].get("height_and_flight_agree")}
                                          for p in parts for t, l, s in [part_summary(p)]])
            if parts:
                ps = [part_summary(p) for p in parts]
                t0, l0, s0_ = ps[0]
                ll = ps[-1][1]
                if any(b[0] < a[1] for a, b in zip(ps, ps[1:])):
                    # stage 6 found the parts of a combination overlapping or out of order (often the same jump
                    # measured twice); the range then spans all parts and the take-off is the earliest one
                    flags.append("combo_parts_overlap")
                    k0 = int(np.argmin([p[0] for p in ps]))
                    t0, l0, s0_ = ps[k0]
                    ll = max(p[1] for p in ps)
                r.update(takeoff_frame=round(t0, 2), landing_frame=round(l0, 2), last_landing_frame=round(ll, 2),
                         takeoff_source=s0_)
                if s0_ != "image":
                    flags.append("takeoff_not_image")
                if len(parts) < len(jump_parts(name)):
                    flags.append("fewer_parts_measured")
            else:
                r["takeoff_source"] = "none"
                flags.append("no_takeoff")

        if not drop:
            a0, a1 = r["ann_start_frame"], r["ann_end_frame"]
            if parts:
                rs, re_ = int(np.floor(r["takeoff_frame"])), int(np.ceil(r["last_landing_frame"])) + 1
                r.update(range_start=rs, range_end=min(re_, n), range_source="takeoff_to_landing",
                         anchor_frame=int(round(r["takeoff_frame"])), anchor_source="takeoff_" + r["takeoff_source"])
                if rs < a0 - fps or re_ > a1 + fps:
                    flags.append("flight_outside_annotation")
            else:
                r.update(range_start=a0, range_end=a1, range_source="annotation",
                         anchor_frame=(a0 + a1) // 2, anchor_source="annotation_middle")
            rs, re_ = r["range_start"], r["range_end"]
            sg = seg[rs:re_]
            sa = seg[a0:a1]
            ids = sorted(set(sg[sg >= 0].tolist()))
            anc = r["anchor_frame"]
            main = int(seg[anc]) if 0 <= anc < n and seg[anc] >= 0 else (int(np.bincount(sg[sg >= 0]).argmax()) if ids else -1)
            r.update(segment_id=main, segments_in_range=" ".join(map(str, ids)), crosses_segment=len(ids) > 1,
                     no3d_in_range=int((sg < 0).sum()), no3d_in_ann=int((sa < 0).sum()),
                     closeup_in_range=int(closeup[rs:re_].sum()),
                     vo_failed=bool(vo_failed[anc]) if main >= 0 and 0 <= anc < n else "")
            if re_ <= rs:
                drop = "empty range"
            elif not ids:
                drop = "no 3D in the range (skater not tracked)"
            if len(ids) > 1:
                flags.append("crosses_segment")
            if r["no3d_in_range"]:
                flags.append("frames_without_3d")
            if r["closeup_in_range"]:
                flags.append("closeup")
            if r["vo_failed"] is True:
                flags.append("static_camera_assumed")
            if (sa < 0).mean() > 0.5 if len(sa) else True:
                flags.append("annotation_mostly_without_3d")
        r["flags"] = " ".join(flags)
        r["drop_reason"] = drop
        r["usable"] = not drop
        rows.append(r)
    return vid, rows, extra


def event_split(rows, seed=0, frac=(0.8, 0.1, 0.1)):
    """Whole events (competition, both programmes) to train / valid / test, about frac of the jumps and spins each,
    men and women split separately. Greedy fill in a seeded random order."""
    cnt = Counter(r["event"] for r in rows if r["usable"] and r["category"] in ("jump", "spin"))
    out = {}
    for gender in ("men", "women"):
        evs = sorted(e for e in cnt if event_of(e)[1] == gender)
        random.Random(seed).shuffle(evs)
        total = sum(cnt[e] for e in evs)
        target = {"test": frac[2] * total, "valid": frac[1] * total}
        have = {"test": 0, "valid": 0}
        for e in evs:
            for sp in ("test", "valid"):
                if have[sp] + cnt[e] <= target[sp] * 1.15 and have[sp] < target[sp]:
                    out[e] = sp; have[sp] += cnt[e]; break
            else:
                out[e] = "train"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    R = Path(a.root)
    out = Path(a.out) if a.out else R / "actions"
    out.mkdir(parents=True, exist_ok=True)
    ids = a.ids.split(",") if a.ids else sorted([p.stem for p in (R / "annotation").glob("*.json")], key=int)
    t0 = time.time()
    rows, extra = [], {}
    with Pool(a.workers) as pool:
        for k, (vid, rr, ex) in enumerate(pool.imap(do_video, [(v, str(R)) for v in ids], chunksize=2)):
            rows += rr
            if ex:
                extra[vid] = ex
            if k % 50 == 0:
                print(f"{k + 1}/{len(ids)} videos, {time.time() - t0:.0f} s", flush=True)

    idx5, dup5 = old_5s_index()
    used5 = Counter()
    for r in rows:
        if r["category"] != "jump":
            r.update(split_5s="", clip_5s="", split_5s_note="not in FineFS_5s (only jumps were cut)")
            continue
        key = (r["video_id"], r["element"], str(r["ann_time"]))
        if key in idx5:
            r.update(split_5s=idx5[key][0], clip_5s=idx5[key][1],
                     split_5s_note="matched (video, element, time)" + (" AMBIGUOUS: key twice in FineFS_5s" if key in dup5 else ""))
            used5[key] += 1
        elif r["annotation_class"] != "jump":
            r.update(split_5s="", clip_5s="", split_5s_note="not in FineFS_5s (annotation class was not jump, never cut)")
        else:
            r.update(split_5s="", clip_5s="", split_5s_note="not in FineFS_5s 3_final (dropped there, kept the best ~60% by smoothness)")
    sp_ev = event_split(rows)
    for r in rows:
        r["split_event"] = sp_ev.get(r["event"], "") if r["usable"] else ""

    def write(name, rr):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in rr:
                w.writerow({k: r.get(k, "") for k in COLUMNS})

    jumps = [r for r in rows if r["category"] == "jump" and r["usable"]]
    spins = [r for r in rows if r["category"] == "spin" and r["usable"]]
    write("jumps.csv", jumps)
    write("spins.csv", spins)
    write("mix.csv", jumps + spins)
    write("all_elements.csv", rows)
    with open(out / "extra_jump_measurements.json", "w") as fh:
        json.dump({"note": "jumps stage 6 did not measure (annotation class empty or not jump); same code as stage 6",
                   "code": f"SkeletonHub {git_rev()} scripts/finefs_v2_actions.py", "videos": extra}, fh, indent=1)

    summ = {"code": f"SkeletonHub {git_rev()} scripts/finefs_v2_actions.py", "videos": len(ids),
            "elements": len(rows), "by_category": Counter(r["category"] for r in rows),
            "kept": {"jumps": len(jumps), "spins": len(spins), "mix": len(jumps) + len(spins)},
            "dropped": Counter(f"{r['category']}: {r['drop_reason']}" for r in rows if not r["usable"]),
            "category_source": Counter(f"{r['category']}: {r['category_source']}" for r in rows),
            "flags": {c: Counter(f for r in rows if r["category"] == c and r["usable"] for f in r["flags"].split())
                      for c in ("jump", "spin")},
            "takeoff_source": Counter(r.get("takeoff_source", "") for r in jumps),
            "split_5s": {c: Counter(r["split_5s"] or r["split_5s_note"] for r in rr) for c, rr in (("jump", jumps), ("spin", spins))},
            "split_5s_clips_matched": sum(used5.values()), "split_5s_clips_total": len(idx5),
            "split_5s_ambiguous_keys": len(dup5),
            "split_event": {c: Counter(r["split_event"] for r in rr) for c, rr in (("jump", jumps), ("spin", spins))},
            "events": {s: sorted(e for e, v in sp_ev.items() if v == s) for s in ("train", "valid", "test")},
            "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
