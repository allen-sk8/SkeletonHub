# FineFS v2 action lists (jumps, spins) and their reader (2026-12-03)

The full user guide, in Chinese, is the dataset README: `/home/allen/datasets/FineFS/README.md`
(folders, frame rules, coordinates, jump height methods, the lists, the two splits, known limits).
This page is the short version for working on the code.

## Files

- `scripts/finefs_v2_actions.py` builds `/home/allen/datasets/FineFS/actions/`:
  `jumps.csv` (5197), `spins.csv` (3468), `mix.csv` (both, same columns), `all_elements.csv` (all 10359 elements
  with `drop_reason`), `summary.json`. The lists from before the 2026-12-03 stage-6 fix and the old
  `extra_jump_measurements.json` are kept in `actions/legacy/before_2026-12-03_fix/` for comparison only.
  CPU only, about 1.5 minutes with 12 workers:
  `/home/allen/miniconda3/envs/reidtrack/bin/python scripts/finefs_v2_actions.py`
- `hmr_zoo/finefs_actions.py` reads one row: `load_list("jumps")`, `load_action(row, before, after, length,
  resample, ref, variant)`. numpy only. The lists hold ranges, not data; no slicing rule is fixed in the lists.

## Decisions made while building (Allen's instructions via pm, 2026-12-03)

- One row per element; a combination is one row with its parts in `parts_json`. Step sequences not included.
- Category from the ISU element code, not from the annotation's `coarse_class`: 658 elements have an empty class
  (657 are jump codes, one is "0.0") and 20 have a wrong one (11 jumps and 9 sequences marked "spin").
- Annotated time to frames: `start_s * 25` to `(end_s + 1) * 25` exclusive. With the image-measured landings,
  10% land after `end_s * 25`, 6% after `(end_s + 1) * 25`.
- Jumps: range = first take-off to last landing (6_world/jumps.json; image method, else rotation method);
  anchor = take-off; falls back to the annotated range when nothing was measured.
- Every jump now comes from stage 6 (`6_world/<id>/jumps.json`, the flight its image variant uses). Until the
  2026-12-03 fix the 668 jumps stage 6 skipped were measured in this script (`extra_jump_measurements.json`).
- Kept rows with problems, flagged them; dropped only rows with no 3D in the range (54 jumps, 33 spins) and the
  2 unknown names.
- Splits: `split_5s` matches FineFS_5s clips by (video, element, annotated time), 2748 of 2749 found (missing:
  "BO"). `split_event` puts whole competitions (SP and FS together) on one side, about 80/10/10, men and women
  separately. Not athlete-disjoint: the annotation has no skater names.

## Stage 6 fix (2026-12-03, Allen: "修，只重跑有問題的")

Code: SkeletonHub 6fc5af2 (`finefs_jump_height.find_flights`, `finefs_jump_image.measure_parts`, stage 6 `--ids-file
--workers --backup --note`). Three problems fixed:

1. **Jumps skipped.** Stage 6 picked elements with `coarse_class == "jump"`; it now uses the ISU-code rule
   (`finefs_jump_height.category_of`, the same one the lists use). The 668 skipped jumps are measured and get their
   height in world.npz. Of the 667 kept in the list, 609 have a take-off (479 from the image).
2. **Combination parts overlapping.** Was 316 of 1890 combinations. Looking at 5_preview showed that in such
   combinations even the first part found is often the second jump (videos 64 3Lz+3T, 72 3F+3T: the real first jump
   was never found). Rule now: if a part's rotation flight runs back into the previous part (or no time is left for
   a part), or a part's image-variant flight starts before the previous part's landing, no part of the element is
   used (`"found": false`, `why`; no flight in either variant; list flag `combo_not_measured`, range = annotation).
   Elements without a collision are measured exactly as before. Result: 347 of 1859 combinations (19%) not used,
   none overlapping. Tried and dropped: re-finding all flights in the element's window from the image and using
   them when their count equals the parts. Right in 1 of 3 checked (72 right; 1125 and 425 took a landing glide /
   a two-foot crouch for a flight).
3. **Repeated jump names** (e.g. two 2A in one programme; 76 videos): stage 6 wrote the first one's annotated time
   and GOE into both records, so the list merged them. Now each record has its own. 159 of the 162 such rows have a
   take-off, all inside their own annotated time (before: 88). One row (1133_04, 2A) is now dropped: it had
   borrowed the other 2A's flight and its own time has no 3D.

Rerun: 406 videos (265 combinations only, 52 skipped jumps only, 51 both, 38 repeated names only), chosen by a dry run
of the new code on all 1167 videos with the stored homographies: the other 761 give exactly the same jumps.json
(4 more differ only in the last digit of failed measurements, from the float32 homographies; not rerun).
Old files: `6_world/_before_2026-12-03_fix/<id>/` (`ids.txt`, `reasons.json`, README). Rerun files have meta_json
`rerun` and `homography_reused_from`.

**The background homographies are not reproducible**: recomputing them for two unaffected videos (1, 2) moved the
skating path by up to 0.17 m and 2.3 m. The rerun therefore reuses the stored ones; with them, unaffected videos
come out with identical jumps.json and homographies and offsets within 0.03 mm (float32 rounding).

Checks after the rerun:
- The 761 untouched videos: file times older than the rerun start (both files). All 406 backups are the pre-fix
  files (no `found` records, no `rerun` in meta). Rerun jumps.json equal the dry run; homographies equal the backup.
- Offsets moved by more than 1 mm only in segments holding a changed flight (the path is a running sum, so the
  rest of that segment shifts), except 577 frames in 6 videos in a neighbouring segment (mostly horizontal);
  not traced further.
- 5_preview checks: skipped jumps 845 4T (take-off 569, landing 586) and 947 3F (1121, 1138) match the video.
  Collisions: 64, 72, 425, 1125 looked at; in all four stage 6's parts were wrong (see 2.).
- Lists: spins.csv byte-identical; split_event events unchanged (jumps 4055 / 601 / 541, one row dropped).

Left as is (seen while checking): 31 videos / 379 frames have 3D but NaN in `offset_image` (36 / 447 in
`offset_rotation`): `fix_vertical` takes the pelvis height of the frame before / after a flight, which is NaN when
the flight touches a segment border. It was there before the fix.

## Checks done

- Contact sheets from 5_preview of 8 rows (2 single jumps, 1 re-measured jump, 1 typical-time jump, 1 overlapping
  combination, 1 clean combination, 2 spins): every range shows the element. Broadcast captions often lag one
  element and are not a reliable check.
- Independent re-derivation of all 10359 rows from the raw data by a separate agent: category, frames, annotation
  fields, take-off (stage 6 and re-measured), ranges, drops, both splits all match. segment_id = segment at the
  anchor; when the anchor frame has no 3D (145 rows) it is the most common segment in the range.

## Pack file (not made)

All rows, annotated range +- 1 s: about 2.4 million frames. Joints only, float32: about 690 MB; with SMPL
parameters about 1.45 GB; float16 halves it; jumps only, joints only: about 250 MB. Reading through
`load_action`: about 0.4 s a row in random order (about 1 h for all), 0.07 s sorted by video (about 10 min).
A 300-row joints-only test pack (23 MB) reads in 0.07 s.
