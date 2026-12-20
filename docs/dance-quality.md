# Dance Quality: Pose Screening, Review, and Auto-Rerender

Every rendered dance section gets screened before a human ever looks at it.

## Pose screening (`dance_quality.py`)

- `download_pose_model(destination)` fetches the pinned MediaPipe `pose_landmarker_lite.task`
  (SHA256-verified; `mm3 dance-quality-setup --directory <dir>`).
- `extract_poses(video, model)` samples section keyframes into 33-landmark normalized coordinates
  with visibility.
- `compare_poses(source, generated, visibility=0.5, error_threshold=0.35, ...)` compares generated
  poses against the reference video's poses **torso-scaled** (distances normalized by torso length, so
  framing differences don't punish good motion). A frame is bad when normalized landmark error exceeds
  the threshold; velocity outliers catch speed mismatch. Verdicts:
  - `pass` — under 15% bad frames and no velocity outliers
  - `fail` — too many bad frames or velocity mismatch
  - `inconclusive` — not enough comparable frames (low visibility/coverage)

## Section review (`dance_reports.py`, `dance_quality.review_section`)

`review_section(source, generated, folder, ...)` writes a side-by-side `review.mp4`
(source left, generated right), runs pose screening, optionally fuses M3 visual QA
(see [m3-director-and-qa.md](m3-director-and-qa.md)), and sets the section status:
`flagged` (pose failed or M3 says rerender), `needs_review`, or approved.

Human sign-off: `mm3 dance-review --report <report.json>` lists statuses; approve with
`mm3 dance-review --report <report.json> --approve 1 3 --note "..."`. `write_review_index` emits a
small HTML index linking every `section-N/review.mp4`.

## Selective rerender (`dance_resume.py`)

`mm3 dance-resume --job-directory output/mm3/dance/<job> --sections 2 5 [--seed N]` rerenders only
the listed sections through the `H3DanceResume` node (the completed ones are kept untouched;
previously rerendered attempts are archived). Approved sections can be assembled instead.

## Closed loop (`AutoRerenderController`)

`mm3 dance-auto-qa --report <report.json> --job-directory <dir> [--max-rounds 2] [--seed 100000]`:

1. Applies M3 visual QA to every incomplete/flagged section (`_flagged_indices` includes rerender
   candidates and incomplete statuses).
2. Rerenders flagged sections via `H3DanceResume` with `seed + round offset`.
3. Re-screens; stops when clean or `max_rounds` is exhausted (validated up front).

The dance nodes fuse this loop directly: `H3DanceSaveSection` reads the section's `prompt.txt`
and runs M3 QA as part of the section save, so a standard pipeline run already carries verdicts in
`report.json`.
