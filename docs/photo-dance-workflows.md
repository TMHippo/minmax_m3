# Photo Dance and Fast-Join Workflows

Thirteen deterministic workflow presets live in `m3_pipeline/assets/workflows/` (regenerate with
`python scripts/build_workflows.py`). Each is a ComfyUI graph you can load, wire, and queue in the
browser; the Python pipeline produces the API variants of the same graphs at run time.

## Presets

| Preset | Use |
| --- | --- |
| `official_ref2va.json` | MiniMax's stock Ref2VA graph (reference checkout) |
| `ref2va_16gb_ui.json` | Single-clip Ref2VA tuned for a 16 GB GPU (int8-encoder profile) |
| `ref2va_api.json` | API-format variant the Python pipeline submits |
| `ref2va_quality_5s_098mp.json` | 5-second 0.98 MP quality reference render |
| `dance_general_ui.json` | Scene dance: character + clothing + background images, sample video, music |
| `dance_scene_single_outfit_ui.json` / `_multiple_outfit_ui.json` | One or several wardrobe changes across dance sections |
| `dance_scene_*_fast_joins_ui.json` | Same scene variants using fast joins at section boundaries |
| `dance_photo_ui.json` | Photo dance: one photograph (identity + outfit + background already worn) + sample video; clothing changes disabled |
| `dance_photo_fast_joins_ui.json` | Photo dance with fast joins |
| `m3_directed_dance_ui.json` | Dance graph wired to the M3 Director node (prompt enrichment before render) |
| `m3_storyboard_ui.json` | Storyboard UI (M3 plans shots; pipeline renders with continuity) |

## Photo dance vs scene dance

- **Scene dance**: the pipeline slices the music into sections; each section gets the character
  image, the section's outfit image, and (optionally) a background image. Prompt tags fix which
  picture controls identity vs. garments vs. scene (`section_references` in `dance_workflow.py`),
  so a clothing photograph's person and location never leak into the render.
- **Photo dance** (`photo_outfit=True`): a single full-body photograph supplies identity, the
  already-worn outfit, background, lighting, and viewpoint for every section; the sample video only
  supplies motion, expressions, and timing. Wardrobe changes are disabled by construction.

## Fast joins and anchors

Standard section joins re-render bridge transitions from both neighbors' endpoints. Fast joins
instead cut at exact section boundaries and render short anchored bridges: `H3DanceExtractGuide`
pulls bridge anchor images at the very same source timestamps from the adjacent stable renders
(`dance_nodes.py` / `dance_fast_nodes.py`), so each bridge starts and ends on frames that already
exist in the neighbors (`boundary` anchors). Faster and cheaper than full re-renders; the
`_fast_joins` presets use this mode.

## Browser controls

`custom_nodes/m3_dance_fast/web/*.js` and `m3_native_adapters/web/dance_workflow.js` add upload
widgets (character/clothing/background photos, sample video, music), outfit count and duration
controls, and the `H3PhotoDanceFast` variant switch. Upload wiring is covered by
`node tests/dance_uploads.mjs`.

## Output

All dance presets write sections plus a side-by-side `review.mp4` under
`output/mm3/dance/<job>/`, with `report.json` (sections, statuses, quality) next to them.
Start with a short `duration_seconds` excerpt before committing to a full song.
