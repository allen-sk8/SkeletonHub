# FineFS v2 action lists (jumps, spins) and their reader (2026-12-03)

The full user guide, in Chinese, is the dataset README: `/home/allen/datasets/FineFS/README.md`
(folders, frame rules, coordinates, jump height methods, the lists, the two splits, known limits).
This page is the short version for working on the code.

## Files

- `scripts/finefs_v2_actions.py` builds `/home/allen/datasets/FineFS/actions/`:
  `jumps.csv` (5198), `spins.csv` (3468), `mix.csv` (both, same columns), `all_elements.csv` (all 10359 elements
  with `drop_reason`), `extra_jump_measurements.json`, `summary.json`. CPU only, about 3 minutes with 8 workers:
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
- Stage 6 only measured `coarse_class == "jump"`. The other 668 jumps are measured here with the same functions
  (`find_flights`, `measure_jump`, homographies from world.npz). Check: 33 parts of 5 videos re-measured this way
  equal stage 6 exactly. Their height is NOT in world.npz offsets (flag `no_s6_jump_fix`).
- Kept rows with problems, flagged them; dropped only rows with no 3D in the range (54 jumps, 33 spins) and the
  2 unknown names.
- Splits: `split_5s` matches FineFS_5s clips by (video, element, annotated time), 2748 of 2749 found (missing:
  "BO"). `split_event` puts whole competitions (SP and FS together) on one side, about 80/10/10, men and women
  separately. Not athlete-disjoint: the annotation has no skater names.

## Problems found in stage 6 (not fixed, reported)

- Combinations: in 316 of 1890 (17%) the measured parts overlap or are out of order; 205 measure the same jump
  twice. Cause: the rotation method's flight can grow back over the previous part (`flight_around` extends left
  past `lo`), and the image method searches +-1.2 s around the rotation flight and can lock onto the other part.
  The 6_world height correction of these combinations can be placed on the wrong jump.
- 668 jumps without measurement or height correction (see above).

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
