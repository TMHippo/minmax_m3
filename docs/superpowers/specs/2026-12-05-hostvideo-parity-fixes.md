# Spec: hostvideo parity audit and restoration plan

Status: IMPLEMENTED (same day). All section-A fixes restored; verification: `PromptBuilder.build`
and `facial_motion_prompt` byte-identical against the original repo, `canvas(0.7,"16:9") ==
(1152, 640)` and `reference_canvas(720,1280,1312,768) == (704, 1280)` match the original code
exactly. Two extra finds beyond the audit, both fixed: `ReferenceManager.mapping` hardcoded
`<Audio 2>` for standalone audio (original uses `<Audio 1>` without paired audio), and
`prepare_audio` emitted AAC instead of the original PCM s16le. The audit's "0.98 MP gives
1312x768" note was wrong: original and port both give 1344x768 (= MAX_PIXELS); verified by
executing the original module. Tests updated to the restored contracts (real reference files,
three M3 responses across the OOM retry, fake-server output carries native audio).

Date: 2026-12-05. Scope: `~/work/hostvideo` (original, `h3_pipeline`) vs `~/work/minmax_m3`
(port, `m3_pipeline`). Method: three parallel read-only audits (dance core, QA/resume/wan,
base/CLI/server), diffing inputs, outputs, and behavior pair by pair.

## Verdict summary

Same idea and intent: YES — the port reproduces the dance engine, QA loop, resume, and Wan
comparison with the MiniMax-M3 brain layered on top. Same input -> same output: **not yet**.
Eight regressions change generations or drop validation the original had. Everything else is
byte-identical or an intentional documented addition (M3 layer, `mm3/` output prefix, 3:2
aspect, multi-provider deploy).

## A. Must fix (restore original behavior)

1. **Prompt text drift (`m3_pipeline/references.py`)** — highest impact: these strings go to
   the model and change every generation.
   - `facial_motion_prompt`: port replaced the original long per-feature instruction
     (blinks, lip-sync rules) with one short identity sentence. Restore the original text.
   - Role strings: "additional visual style and scene reference" (original) vs "additional
     visual reference" (port); paired-audio and standalone-audio role strings likewise
     rewritten. Restore originals.
   - `PromptBuilder.build` instruction sentences rewritten. Restore originals.
   - `ReferenceManager.images`: original resolves paths and raises `FileNotFoundError`,
     rejects single-string groups. Restore that validation (pipeline callers rely on it,
     and direct node callers currently get none).
2. **Canvas math (`references.py canvas()`)** — original scales in 1024^2 units with
   round-to-grid (`scale = sqrt(mp*1024*1024/(w*h))`); port uses 10^6 with ceil-height /
   floor-width. Same result at 0.98 MP 16:9, different everywhere else (0.7 MP 16:9:
   original 1152x640, port 1088x640). Restore the original basis and rounding.
3. **Canvas validation** — original raises for megapixels > 1.0 (and the out-of-bounds low
   side); port silently clamps to [0.01, 1.0]. Restore raise-on-out-of-range.
4. **`reference_canvas(mode="match")`** — original scales the SOURCE dimensions toward the
   output area then round-grids (source aspect preserved); port returns the output canvas
   floor-gridded. Different reference canvas whenever source aspect differs from output
   aspect. Restore the original computation.
5. **`prepare_video` letterbox (`m3_pipeline/media.py`)** — original computes
   `reference_canvas(iw, ih, width, height)` from rotation-aware source dims and scales to
   that; port scales straight to width:height, so a 9:16 dance video on a 16:9 canvas is
   distorted instead of pillarboxed. Restore `reference_canvas` in the render path (the
   helper already exists in `references.py` and is currently dead code).
6. **`prepare_image` EXIF (`media.py`)** — original applies `ImageOps.exif_transpose`;
   port does not. Phone photos of characters render sideways. Restore.
7. **`verify_output` contract (`media.py`)** — original enforces video + native audio
   present, h264/aac codecs, exactly 24 fps, A/V duration sync <= 150 ms. Port checks only
   video presence + exact frame count. Restore the audio/codec/fps/sync checks alongside
   the exact `count_frames` check.
8. **Pose `inconclusive` flagging (`m3_pipeline/dance_quality.py:177-180`)** — original
   flags when `motion.status != "pass"` (fail AND inconclusive); port flags only `== "fail"`,
   so undecidable pose sections no longer auto-flag. Restore `!= "pass"`.

## B. Keep (intentional differences; document, do not revert)

- `mm3/` output prefix (`output/h3/dance` -> `output/mm3/dance`), `.h3-*.env` -> `.mm3-*.env`.
- M3 additions: director/QA node inputs appended last, `_m3_directed_prompt` fail-soft,
  `AutoRerenderController` (seed = `base_seed + rounds`), storyboard, M3 role additions.
- `3:2` aspect (user request) added to `ASPECTS`.
- `transition_seconds = 0` now honors "0 uses cuts" in the fast node (original coerced to
  1.0; port matches the shared tooltip). Documented fix, keep.
- Exact `count_frames` in `dance_media` (original trusted `nb_frames` metadata that can
  lie). Stricter, keep.
- Attention: sage required on sm80+, PyTorch SDPA below (T4/L4 support). Keep.
- `frame_count` upper bound 15.0833 s (`MAX_FRAMES/FPS`) vs original 15.0: harmless
  superset of model-valid durations; keep, document.
- CLI benchmark forcing `steps=25, turbo=False`: deliberate comparability decision from the
  review pass; noted as a capability loss vs original `setdefault`. Keep, document.
- Dead fast-node branches (`anchor_mode == "supplied"`/"auto") removed — unreachable in
  both repos (fast node constrains `anchor_mode` to `boundary`). No user-visible change.

## Fix plan (TDD order)

| # | File | Change | Test |
| --- | --- | --- | --- |
| 1 | `m3_pipeline/references.py` | restore original prompt strings, roles, `build()` sentences, `ReferenceManager.images` validation | update `test_references.py` to assert the original strings verbatim; path-validation unit test |
| 2 | `m3_pipeline/references.py` | canvas(): 1024^2 basis, round-to-grid, raise outside original bounds | `canvas(0.7, "16:9") == (1152, 640)`; `pytest.raises` for `mp > 1.0` |
| 3 | `m3_pipeline/references.py` | reference_canvas("match") scales source dims to output area, round-gridded | unit test with 9:16 source on 16:9 canvas |
| 4 | `m3_pipeline/media.py` | prepare_image: `ImageOps.exif_transpose` | rotated-EXIF PNG unit test |
| 5 | `m3_pipeline/media.py` | prepare_video: scale to `reference_canvas(iw, ih, w, h)` | 9:16 source -> pillarboxed output, aspect preserved |
| 6 | `m3_pipeline/media.py` | verify_output: + audio presence, h264/aac, 24 fps, A/V sync <= 150 ms | silent-mp4 and wrong-fps fixtures raise |
| 7 | `m3_pipeline/dance_quality.py` | review_section flags `motion.status != "pass"` | inconclusive-motion fixture -> `flagged` |
| 8 | docs | ACCEPTANCE/README note the intentional-diff list above | docs-only |

After fixes: whole suite green, regenerate workflow presets if any widget defaults changed
(none expected), push, and rerun one real render on the Colab VM to confirm identical-size
output at the same seed.
