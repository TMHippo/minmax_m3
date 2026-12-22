#!/usr/bin/env bash
# One-file SCAIL-2 dance setup for a RunPod GPU pod (ComfyUI + models + Claude Code).
#
#   bash setup_scail2.sh                         # dance model only (about 45 GB)
#   bash setup_scail2.sh --with outfit           # + outfit swap: everything for a multi-outfit video (76 GB)
#   bash setup_scail2.sh --with outfit,upscale   # + Full HD upscale (93 GB)
#   bash setup_scail2.sh --files-only            # only (re)write the helper files
#
# Safe to rerun: finished downloads are kept. Rerun it after every pod stop/start,
# because system packages and Claude Code live on the pod's temporary disk.
set -euo pipefail

WORK="${WORK:-/workspace/scail2}"
COMFY_REVISION=e9027f2b30f37bb3052714eb08fcf479542f4fc0   # same revision as this repo's setup_vast.sh
WITH=""
FILES_ONLY=false
INSTALL_CLAUDE=true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with) WITH="${2:?--with needs a value, e.g. outfit,upscale}"; shift 2 ;;
    --files-only) FILES_ONLY=true; shift ;;
    --no-claude) INSTALL_CLAUDE=false; shift ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
for group in ${WITH//,/ }; do
  case "$group" in outfit|upscale) ;; *) echo "Unknown --with group: $group (use outfit, upscale)" >&2; exit 2 ;; esac
done
trap 'echo "FAILED at line $LINENO. Fix the message above, then rerun the same command." >&2' ERR

mkdir -p "$WORK"/{inputs,results,logs}

# ---------------------------------------------------------------- helper files
cat > "$WORK/comfy.sh" <<'EOF'
#!/usr/bin/env bash
# Manage the ComfyUI server: bash comfy.sh start|stop|restart|status|logs
set -euo pipefail
WORK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
URL=http://127.0.0.1:8188
LOG="$WORK/logs/comfy.log"
ready() { curl -sf --max-time 3 -o /dev/null "$URL/system_stats"; }
running() { tmux has-session -t '=comfy' 2>/dev/null; }
start() {
  if ready; then echo "ComfyUI ready: $URL"; return; fi
  if ! running; then
    tmux new-session -d -s comfy -c "$WORK/ComfyUI" \
      "exec '$WORK/venv/bin/python' main.py --listen 127.0.0.1 --port 8188 >> '$LOG' 2>&1"
  fi
  for _ in $(seq 1 150); do
    if ready; then echo "ComfyUI ready: $URL"; return; fi
    running || { echo 'ComfyUI exited during startup:' >&2; tail -n 40 "$LOG" >&2; exit 1; }
    sleep 2
  done
  echo "ComfyUI not ready after 5 minutes; see $LOG" >&2; exit 1
}
stop() { if running; then tmux kill-session -t '=comfy'; sleep 3; fi; echo 'ComfyUI stopped.'; }
case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) if ready; then echo "ComfyUI ready: $URL"; else echo 'ComfyUI is not running.'; exit 1; fi ;;
  logs) tail -n 80 "$LOG" ;;
  *) echo 'Usage: bash comfy.sh start|stop|restart|status|logs' >&2; exit 2 ;;
esac
EOF

cat > "$WORK/render.py" <<'EOF'
#!/usr/bin/env python3
"""SCAIL-2 dance renders through a local ComfyUI server.

  dance    character image + dance video -> the character performing the dance
  outfit   character image + outfit image -> the character wearing the outfit
  medley   several dressed images + dance video -> one video that changes outfit at each cut
  upscale  finished video -> 1080x1920
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK = Path(__file__).resolve().parent
COMFY = Path(os.environ.get("COMFY_DIR", WORK / "ComfyUI"))
URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
SIZES = {"512p": (512, 896), "704p": (704, 1280)}
OVERLAP = 5          # SCAIL-2 was trained with 5 overlapping frames between chunks
FIRST_UNITS = 20     # first chunk: 4 * 20 + 1 = 81 frames
NEXT_UNITS = 19      # later chunks: 4 * 19 = 76 new frames, plus the 5 overlapping ones

DANCE_PROMPT = ("The person in the reference image is dancing, full of energy, with natural body movement. "
                "Their face, hair, clothes and the surrounding scene stay exactly the same as in the reference image.")
OUTFIT_PROMPT = ("Dress the person in image 1 in the complete outfit shown in image 2. Keep the person's face, hair, "
                 "skin tone, body shape, pose and the background of image 1 exactly the same. Match the garment's "
                 "color, fabric, pattern, length and details from image 2. Ignore the person and background in image 2.")


def die(message):
    sys.exit(f"ERROR: {message}")


def run(command):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if result.returncode:
        die(f"{command[0]} failed:\n{result.stderr[-2000:]}")
    return result.stdout


def existing(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        die(f"file not found: {path}")
    return path


def probe(video):
    info = json.loads(run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,nb_read_packets,r_frame_rate", "-of", "json", video]))
    if not info.get("streams"):
        die(f"no video stream in {video}")
    s = info["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return {"width": s["width"], "height": s["height"], "frames": int(s["nb_read_packets"]), "fps": int(num) / int(den)}


def warn_crop(label, width, height, target_w, target_h):
    ratio, target = width / height, target_w / target_h
    lost = 1 - min(ratio, target) / max(ratio, target)
    if lost > 0.08:
        side = "left/right" if ratio > target else "top/bottom"
        print(f"WARNING: {label} loses {lost:.0%} ({side}) when cropped to {target_w}x{target_h}; check hands and feet.", file=sys.stderr)


def plan_chunks(frames):
    """Split 4n+1 frames into chunk lengths; every later chunk repeats OVERLAP frames."""
    units = (frames - 1) // 4
    if units < 1:
        die("the clip is too short; use at least one second")
    count = 1 if units <= FIRST_UNITS else 1 + math.ceil((units - FIRST_UNITS) / NEXT_UNITS)
    base, extra = divmod(units, count)
    shares = [base + (1 if i < extra else 0) for i in range(count)]
    return [4 * shares[0] + 1] + [4 * s + OVERLAP for s in shares[1:]]


# ---------------------------------------------------------------- ComfyUI API
def api(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        die(f"ComfyUI rejected the request ({exc.code}):\n{body[:4000]}")
    except urllib.error.URLError as exc:
        die(f"ComfyUI is not reachable at {URL} ({exc.reason}). Run: bash comfy.sh start")


def submit(graph):
    prompt_id = api("/prompt", {"prompt": graph})["prompt_id"]
    print(f"Queued {prompt_id}. Progress: bash comfy.sh logs", flush=True)
    started = last = time.time()
    while True:
        time.sleep(2)
        entry = api(f"/history/{prompt_id}").get(prompt_id)
        if entry:
            status = entry["status"]
            if status["status_str"] != "success":
                for name, data in status.get("messages", []):
                    if name == "execution_error":
                        die(f"node {data['node_id']} ({data['node_type']}): {data['exception_message']}")
                die(f"render did not finish: {status}")
            files = [f for out in entry["outputs"].values() for kind in out.values() if isinstance(kind, list)
                     for f in kind if isinstance(f, dict) and f.get("type") == "output"]
            if not files:
                die("ComfyUI finished without an output file")
            return [COMFY / "output" / f.get("subfolder", "") / f["filename"] for f in files], time.time() - started
        if time.time() - last > 60:
            last = time.time()
            print(f"  still rendering, {int(last - started)} s", flush=True)


class Graph(dict):
    def add(self, node_type, **inputs):
        key = str(len(self) + 1)
        self[key] = {"class_type": node_type, "inputs": inputs}
        return key


def save_video(graph, images, fps, prefix):
    video = graph.add("CreateVideo", images=images, fps=float(fps))
    graph.add("SaveVideo", **{"video": [video, 0], "filename_prefix": prefix, "format": "mp4",
                              "format.codec": "h264", "format.codec.encoding": "re-encode",
                              "format.codec.encoding.crf": 10.0})


# ---------------------------------------------------------------- graphs
def dance_graph(character, driving, frames, width, height, fps, prompt, mode, quality, seed, model, offset=0):
    g = Graph()
    replace = mode == "replace"
    unet = g.add("UNETLoader", unet_name=model, weight_dtype="default")
    tuned = g.add("LoraLoaderModelOnly", model=[unet, 0], lora_name="wan2.1_SCAIL_2_DPO_lora_bf16.safetensors", strength_model=1.0)
    steps, cfg, scheduler_model = 40, 5.0, tuned
    if quality == "fast":
        tuned = g.add("LoraLoaderModelOnly", model=[tuned, 0], strength_model=0.8,
                      lora_name="lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors")
        steps, cfg, scheduler_model = 6, 1.0, tuned
    sampling = g.add("ModelSamplingSD3", model=[tuned, 0], shift=5.0)
    sigmas = g.add("BasicScheduler", model=[scheduler_model, 0], scheduler="simple", steps=steps, denoise=1.0)
    sampler = g.add("KSamplerSelect", sampler_name="euler")
    clip = g.add("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan", device="default")
    positive = g.add("CLIPTextEncode", clip=[clip, 0], text=prompt)
    negative = g.add("CLIPTextEncode", clip=[clip, 0], text="")
    vae = g.add("VAELoader", vae_name="Wan2_1_VAE_bf16.safetensors")

    image = g.add("LoadImage", image=character)
    vision = g.add("CLIPVisionLoader", clip_name="clip_vision_h.safetensors")
    vision = g.add("CLIPVisionEncode", clip_vision=[vision, 0], image=[image, 0], crop="none")
    video = g.add("LoadVideo", file=driving)
    video = g.add("GetVideoComponents", video=[video, 0])
    pose = g.add("ImageFromBatch", image=[video, 0], batch_index=offset, length=frames)

    sam = g.add("CheckpointLoaderSimple", ckpt_name="sam3.1_multiplex_fp16.safetensors")
    human = g.add("CLIPTextEncode", clip=[sam, 1], text="human")
    tracks = [g.add("SAM3_VideoTrack", images=source, model=[sam, 0], conditioning=[human, 0],
                    detection_threshold=0.5, max_objects=4, detect_interval=1) for source in ([pose, 0], [image, 0])]
    # One dancer: keep only the largest person in each source.
    masks = g.add("SCAIL2ColoredMask", driving_track_data=[tracks[0], 0], ref_track_data=[tracks[1], 0],
                  object_indices="0", sort_by="area", replacement_mode=replace)

    finished = previous = condition = None
    for index, length in enumerate(plan_chunks(frames)):
        inputs = dict(positive=[positive, 0], negative=[negative, 0], vae=[vae, 0], width=width, height=height,
                      length=length, batch_size=1, pose_video=[pose, 0], pose_video_mask=[masks, 0],
                      replacement_mode=replace, pose_strength=1.0, pose_start=0.0, pose_end=1.0,
                      reference_image=[image, 0], reference_image_mask=[masks, 1], clip_vision_output=[vision, 0],
                      video_frame_offset=0, previous_frame_count=OVERLAP)
        if index:
            inputs.update(video_frame_offset=[condition, 3], previous_frames=previous)
        condition = g.add("WanSCAILToVideo", **inputs)
        sample = g.add("SamplerCustom", model=[sampling, 0], add_noise=True, noise_seed=seed + index, cfg=cfg,
                       positive=[condition, 0], negative=[condition, 1], sampler=[sampler, 0], sigmas=[sigmas, 0],
                       latent_image=[condition, 2])
        decoded = g.add("VAEDecode", samples=[sample, 1], vae=[vae, 0])
        if index == 0:
            finished = previous = [decoded, 0]
            continue
        fresh = g.add("ImageFromBatch", image=[decoded, 0], batch_index=OVERLAP, length=4096)
        anchor = g.add("ImageFromBatch", image=previous, batch_index=-1, length=1)
        matched = g.add("ColorTransfer", image_target=[fresh, 0], image_ref=[anchor, 0], method="reinhard_lab",
                        source_stats="per_frame", strength=1.0)
        previous = [matched, 0]
        finished = [g.add("ImageBatch", image1=finished, image2=previous), 0]
    save_video(g, finished, fps, "scail2/dance")
    return g


def outfit_graph(character, outfit, prompt, quality, seed):
    g = Graph()
    model = g.add("UNETLoader", unet_name="qwen_image_edit_2511_fp8mixed.safetensors", weight_dtype="default")
    model = g.add("ModelSamplingAuraFlow", model=[model, 0], shift=3.1)
    model = g.add("CFGNorm", model=[model, 0], strength=1.0)
    steps, cfg = 20, 4.0
    if quality == "fast":
        model = g.add("LoraLoaderModelOnly", model=[model, 0], strength_model=1.0,
                      lora_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
        steps, cfg = 4, 1.0
    clip = g.add("CLIPLoader", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors", type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name="qwen_image_vae.safetensors")
    person = g.add("FluxKontextImageScale", image=[g.add("LoadImage", image=character), 0])
    garment = g.add("LoadImage", image=outfit)
    conditions = []
    for text in (prompt, ""):
        encoded = g.add("TextEncodeQwenImageEditPlus", clip=[clip, 0], prompt=text, vae=[vae, 0],
                        image1=[person, 0], image2=[garment, 0])
        conditions.append(g.add("FluxKontextMultiReferenceLatentMethod", conditioning=[encoded, 0],
                                reference_latents_method="index_timestep_zero"))
    latent = g.add("VAEEncode", pixels=[person, 0], vae=[vae, 0])
    sample = g.add("KSampler", model=[model, 0], seed=seed, steps=steps, cfg=cfg, sampler_name="euler",
                   scheduler="simple", positive=[conditions[0], 0], negative=[conditions[1], 0],
                   latent_image=[latent, 0], denoise=1.0)
    decoded = g.add("VAEDecode", samples=[sample, 0], vae=[vae, 0])
    g.add("SaveImage", images=[decoded, 0], filename_prefix="scail2/outfit")
    return g


def upscale_graph(source, factor, fps, seed):
    g = Graph()
    model = g.add("UNETLoader", unet_name="seedvr2_7b_fp16.safetensors", weight_dtype="default")
    vae = g.add("VAELoader", vae_name="seedvr2_ema_vae_fp16.safetensors")
    video = g.add("GetVideoComponents", video=[g.add("LoadVideo", file=source), 0])
    resized = g.add("ResizeImageMaskNode", **{"input": [video, 0], "resize_type": "scale by multiplier",
                                             "resize_type.multiplier": factor, "scale_method": "lanczos"})
    prepared = g.add("SeedVR2Preprocess", resized_images=[resized, 0])
    tiles = dict(tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8)
    latent = g.add("VAEEncodeTiled", pixels=[prepared, 0], vae=[vae, 0], **tiles)
    chunks = g.add("SeedVR2TemporalChunk", latent=[latent, 0], temporal_overlap=1, chunking_mode="auto")
    condition = g.add("SeedVR2Conditioning", model=[model, 0], vae_conditioning=[chunks, 0])
    sample = g.add("KSampler", model=[model, 0], seed=seed, steps=1, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=[condition, 0], negative=[condition, 1], latent_image=[chunks, 0], denoise=1.0)
    merged = g.add("SeedVR2TemporalMerge", latents=[sample, 0], temporal_overlap=[chunks, 1])
    decoded = g.add("VAEDecodeTiled", samples=[merged, 0], vae=[vae, 0], **tiles)
    final = g.add("SeedVR2PostProcessing", images=[decoded, 0], original_resized_images=[resized, 0],
                  color_correction_method="lab")
    save_video(g, [final, 0], fps, "scail2/upscale")
    return g


# ---------------------------------------------------------------- commands
def input_name(job, name):
    folder = COMFY / "input" / "scail2" / job
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name, f"scail2/{job}/{name}"


def save_photo(source, target, size=None, label="photo"):
    from PIL import Image, ImageOps
    with Image.open(source) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGB")
    if size:
        warn_crop(label, *photo.size, *size)
        photo = ImageOps.fit(photo, size, Image.Resampling.LANCZOS)
    photo.save(target)


def output_path(args, job, suffix):
    path = Path(args.out).expanduser().resolve() if args.out else WORK / "results" / f"{job}{suffix}"
    if path.exists():
        die(f"{path} already exists; choose another --out")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def finish(args, graph, job):
    if args.dry_run:
        print(json.dumps(graph, indent=1))
        sys.exit(0)
    (WORK / "logs").mkdir(exist_ok=True)
    (WORK / "logs" / f"{job}.json").write_text(json.dumps(graph, indent=1))
    return submit(graph)


def prepare_driving(args, job, video, width, height):
    info = probe(video)
    warn_crop("dance video", info["width"], info["height"], width, height)
    path, name = input_name(job, "driving.mp4")
    window = ["-ss", args.start] + (["-t", args.seconds] if args.seconds else [])
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", *window, "-i", video, "-an", "-vf",
         f"fps={args.fps},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
         f"crop={width}:{height},setsar=1", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", path])
    return name, probe(path)["frames"], window


def model_name(args):
    return f"wan2.1_14B_SCAIL_2_{'fp16' if args.precision == 'fp16' else 'int8_convrot'}.safetensors"


def dance(args, job):
    character, video = existing(args.character), existing(args.video)
    width, height = SIZES[args.size]
    out = output_path(args, job, ".mp4")
    photo_path, photo_name = input_name(job, "character.png")
    save_photo(character, photo_path, (width, height), "character photo")
    driving_name, available, window = prepare_driving(args, job, video, width, height)
    frames = (available - 1) // 4 * 4 + 1
    chunks = plan_chunks(frames)
    print(f"{frames} frames at {args.fps} fps ({frames / args.fps:.1f} s), {width}x{height}, "
          f"{len(chunks)} chunk(s) {chunks}, mode {args.mode}, quality {args.quality}", file=sys.stderr)
    graph = dance_graph(photo_name, driving_name, frames, width, height, args.fps, args.prompt or DANCE_PROMPT,
                        args.mode, args.quality, args.seed, model_name(args))
    files, seconds = finish(args, graph, job)
    # The original soundtrack goes back in untouched by the video model.
    run(["ffmpeg", "-nostdin", "-v", "error", "-i", files[0], *window, "-i", video, "-map", "0:v:0", "-map", "1:a:0?",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{frames / args.fps:.4f}", "-movflags", "+faststart", out])
    print(f"DONE in {seconds / 60:.1f} min ({seconds / len(chunks) / 60:.1f} min per chunk): {out}")


def outfit(args, job):
    character, garment = existing(args.character), existing(args.outfit)
    if args.count < 1:
        die("--count must be at least 1")
    names = []
    for source, name in ((character, "character.png"), (garment, "outfit.png")):
        path, comfy_name = input_name(job, name)
        save_photo(source, path)
        names.append(comfy_name)
    for index in range(args.count):
        out = output_path(argparse.Namespace(out=None), f"{job}-{index + 1}", ".png")
        files, seconds = finish(args, outfit_graph(*names, args.prompt or OUTFIT_PROMPT, args.quality, args.seed + index), job)
        shutil.copyfile(files[0], out)
        print(f"DONE in {seconds:.0f} s: {out}")


def plan_sections(available, cuts, count, fps):
    """Return (first frame, frames shown, frames rendered) per outfit.

    SCAIL-2 renders 4n+1 frames. A section renders up to three frames past its cut and
    they are trimmed again, so every cut lands on its exact frame and the music stays in sync.
    """
    if cuts:
        starts = [0] + [round(c * fps) for c in cuts]
    else:
        starts = [round(available * i / count) for i in range(count)]
    last = available - starts[-1]
    total = starts[-1] + (last - 1) // 4 * 4 + 1
    edges = starts + [total]
    sections = []
    for first, end in zip(edges, edges[1:]):
        shown = end - first
        if shown < fps:
            die(f"an outfit section lasts only {shown / fps:.2f} s; every section needs at least one second")
        sections.append((first, shown, math.ceil((shown - 1) / 4) * 4 + 1))
    return sections


def medley(args, job):
    looks, video = [existing(p) for p in args.looks], existing(args.video)
    count = len(looks)
    if count < 2:
        die("medley needs at least two --looks; use dance for a single outfit")
    if args.cuts and len(args.cuts) != count - 1:
        die(f"{count} looks need exactly {count - 1} --cuts")
    if args.cuts and any(b <= a for a, b in zip([0.0] + args.cuts, args.cuts)):
        die("--cuts must be increasing seconds, counted from --start")
    prompts = args.prompts or [DANCE_PROMPT]
    if len(prompts) not in (1, count):
        die(f"give one prompt, or {count} (one per look)")
    prompts = prompts * count if len(prompts) == 1 else prompts
    if any(not 1 <= n <= count for n in args.redo):
        die(f"--redo takes section numbers 1 to {count}")
    job = args.name or job
    if not all(c.isalnum() or c in "-_" for c in job):
        die("--name may only contain letters, digits, - and _")
    width, height = SIZES[args.size]
    folder = WORK / "results" / job
    driving_name, available, window = prepare_driving(args, job, video, width, height)
    sections = plan_sections(available, args.cuts, count, args.fps)

    # Finished sections are reused, but only when they belong to the same timeline.
    plan = {"video": str(video), "start": args.start, "fps": args.fps, "size": args.size, "sections": sections}
    plan_path = folder / "plan.json"
    if not args.dry_run:
        folder.mkdir(parents=True, exist_ok=True)
        if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
            die(f"{folder} holds a different video, timeline or size; choose another --name")
        plan_path.write_text(json.dumps(plan, indent=1))

    graphs, parts = [], []
    for index, (look, prompt, (first, shown, rendered)) in enumerate(zip(looks, prompts, sections), 1):
        part = folder / f"section-{index}.mp4"
        parts.append(part)
        chunks = plan_chunks(rendered)
        print(f"Outfit {index}: {look.name}, {first / args.fps:.2f}-{(first + shown) / args.fps:.2f} s, "
              f"{len(chunks)} chunk(s)", file=sys.stderr)
        settings = {"look": hashlib.sha256(look.read_bytes()).hexdigest(), "prompt": prompt, "mode": args.mode,
                    "quality": args.quality, "precision": args.precision}
        settings_path = folder / f"section-{index}.json"
        if part.exists() and index not in args.redo:
            if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
                die(f"section {index} was rendered with a different photo, prompt or quality; add --redo {index}")
            print(f"  already rendered, reusing {part}", file=sys.stderr)
            continue
        photo_path, photo_name = input_name(job, f"look-{index}.png")
        save_photo(look, photo_path, (width, height), look.name)
        graph = dance_graph(photo_name, driving_name, rendered, width, height, args.fps, prompt, args.mode,
                            args.quality, args.seed, model_name(args), offset=first)
        if args.dry_run:
            graphs.append(graph)
            continue
        files, seconds = finish(args, graph, f"{job}-section-{index}")
        if part.exists():
            part.rename(folder / f"section-{index}-old-{time.strftime('%Y%m%d-%H%M%S')}.mp4")
        shutil.copyfile(files[0], part)
        settings_path.write_text(json.dumps(settings, indent=1))
        print(f"  section {index} done in {seconds / 60:.1f} min ({seconds / len(chunks) / 60:.1f} min per chunk)", flush=True)
    if args.dry_run:
        print(json.dumps(graphs, indent=1))
        return

    out = folder / f"final-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    inputs = [x for part in parts for x in ("-i", part)]
    trims = "".join(f"[{i}:v]trim=end_frame={shown},setpts=PTS-STARTPTS[v{i}];" for i, (_, shown, _) in enumerate(sections))
    joined = "".join(f"[v{i}]" for i in range(count))
    total = sum(shown for _, shown, _ in sections)
    run(["ffmpeg", "-nostdin", "-v", "error", *inputs, *window, "-i", video, "-filter_complex",
         f"{trims}{joined}concat=n={count}:v=1:a=0[v]", "-map", "[v]", "-map", f"{count}:a:0?", "-r", args.fps,
         "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-t", f"{total / args.fps:.4f}", "-movflags", "+faststart", out])
    print(f"DONE: {out} ({total / args.fps:.1f} s, {count} outfits)")


def upscale(args, job):
    video = existing(args.video)
    out = output_path(args, job, ".mp4")
    info = probe(video)
    factor = math.ceil(max(1080 / info["width"], 1920 / info["height"]) * 1000) / 1000
    if factor <= 1:
        die("the video is already Full HD or larger")
    path, name = input_name(job, "source.mp4")
    shutil.copyfile(video, path)
    files, seconds = finish(args, upscale_graph(name, factor, info["fps"], args.seed), job)
    run(["ffmpeg", "-nostdin", "-v", "error", "-i", files[0], "-i", video, "-map", "0:v:0", "-map", "1:a:0?",
         "-vf", "crop=1080:1920,setsar=1", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-movflags", "+faststart", out])
    print(f"DONE in {seconds / 60:.1f} min: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    p = shared
    p.add_argument("--video", required=True, help="dance video to copy")
    p.add_argument("--mode", choices=["scene", "replace"], default="scene",
                   help="scene: dance in the photo's background; replace: keep the dance video's background")
    p.add_argument("--size", choices=list(SIZES), default="512p")
    p.add_argument("--quality", choices=["fast", "full"], default="fast", help="fast: 6 steps; full: 40 steps, far slower")
    p.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    p.add_argument("--start", type=float, default=0.0, help="start second in the dance video")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--seed", type=int, default=1)
    p = commands.add_parser("dance", parents=[shared], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--character", required=True, help="photo of the person, already wearing the outfit")
    p.add_argument("--prompt", help="describe the person, clothes and scene of the RESULT")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--out")
    p.set_defaults(handler=dance)
    p = commands.add_parser("medley", parents=[shared], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--looks", nargs="+", required=True, help="photos of the person in each outfit, in order")
    p.add_argument("--cuts", nargs="+", type=float, help="seconds (from --start) where the outfit changes; default: equal parts")
    p.add_argument("--prompts", nargs="+", help="one description for all looks, or one per look")
    p.add_argument("--seconds", type=float, help="length to use; default: to the end of the video")
    p.add_argument("--name", help="job name; reuse it to continue a job or redo a section")
    p.add_argument("--redo", nargs="+", type=int, default=[], help="section numbers to render again (change --seed too)")
    p.set_defaults(handler=medley)
    p = commands.add_parser("outfit", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--character", required=True)
    p.add_argument("--outfit", required=True)
    p.add_argument("--prompt")
    p.add_argument("--quality", choices=["fast", "full"], default="full")
    p.add_argument("--count", type=int, default=3, help="number of variants to choose from")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(handler=outfit)
    p = commands.add_parser("upscale", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out")
    p.set_defaults(handler=upscale)
    for p in commands.choices.values():
        p.add_argument("--dry-run", action="store_true", help="print the ComfyUI graph without rendering")
    args = parser.parse_args()
    if args.command in ("dance", "medley") and ((args.seconds is not None and args.seconds <= 0) or args.start < 0
                                                or not 8 <= args.fps <= 30):
        die("use --seconds above 0, --start of 0 or more, and --fps between 8 and 30")
    args.handler(args, f"{args.command}-{time.strftime('%Y%m%d-%H%M%S')}")


if __name__ == "__main__":
    main()
EOF

cat > "$WORK/CLAUDE.md" <<'EOF'
# SCAIL-2 dance pod

This folder runs on a rented RunPod GPU that costs money every minute. The user speaks Vietnamese:
reply in Vietnamese, in plain words. Goal: a vertical dance video where the user's character copies a
dance video, keeps their face and outfit, and looks better than the current MiniMax H3 result.

## Files
- `inputs/` user uploads; never modify them. `results/` finished files. `logs/` server log and submitted graphs.
- `comfy.sh start|stop|restart|status|logs` manages ComfyUI on 127.0.0.1:8188.
- `render.py` does every render. Run it with `venv/bin/python render.py <command> --help`.
- Models: SCAIL-2 (dance), SAM 3.1 (person mask); optional Qwen-Image-Edit-2511 (outfit) and SeedVR2 7B (upscale).
  Optional groups are added with `bash setup_scail2.sh --with outfit,upscale`.

## Working order
1. `bash comfy.sh start`, then list `inputs/` and look at the character and outfit images yourself.
2. First test: 5 seconds, defaults (512p, fast). Write `--prompt` as a description of the RESULT: the person's
   look, every garment, the scene, and that they are dancing. Describe only what is visible in the photo.
   `venv/bin/python render.py dance --character inputs/character.png --video inputs/dance.mp4 --prompt "..."`
3. Check the result before telling the user it worked: extract frames with ffmpeg (start, middle, end, and around
   each chunk boundary), compare them with the photo and the dance video, and report face, outfit, motion, hands,
   background and visible joins honestly, with the minutes per chunk that `render.py` printed.
4. Only after the user likes the draft: `--size 704p`, then the full length, then `render.py upscale`.

## Multi-outfit video (the MVP: one dance, three outfits)
Needs the outfit models: `bash setup_scail2.sh --with outfit`.
1. For each outfit: `venv/bin/python render.py outfit --character inputs/character.png --outfit inputs/outfit1.png`
   makes three variants. Look at them, reject any with a changed face, body, background or garment details,
   and let the user pick one per outfit. Never start the dance render before the user has picked.
2. Pick the cut times. Ask the user, or suggest strong beats in the music and say they are a suggestion.
3. Draft: `venv/bin/python render.py medley --name mvp --looks look1.png look2.png look3.png --video inputs/dance.mp4
   --cuts 5 11 --prompts "..." "..." "..."` (one prompt per look, describing that outfit). The outfit changes
   instantly at each cut; there is no morphing effect. Cuts are frame-exact and the original music is kept.
4. A bad section is rendered again alone: same command plus `--redo 2 --seed 7`. Other sections are reused and the
   old one is kept as `section-2-old-*.mp4`. The same `--name` also continues a job that stopped midway.
5. When the draft is approved, use a new `--name` with `--size 704p`, then `render.py upscale`.

## Rules
- Ask before anything that takes over about 15 minutes of GPU time: the full song, `--quality full`, or many variants.
- Long renders: run in the background and poll; `render.py` prints the output path when done.
- Change one setting at a time and keep the seed, so results can be compared.
- `--mode scene` keeps the photo's background; `--mode replace` keeps the dance video's background.
- Out of GPU memory: `bash comfy.sh restart`, then `--precision int8` (needs
  `venv/bin/hf download Comfy-Org/SCAIL-2 diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors --local-dir ComfyUI/models`).
- If a render fails midway, rerun the same command settings without restarting ComfyUI first; read `bash comfy.sh logs`.
- Nothing here has been rendered on a GPU before the user's first run. Treat timings as unknown until measured.
- Do not expose port 8188 publicly; it has no password.
- When the user is done, remind them to download `results/` and stop the pod. You cannot stop billing from in here.
EOF
chmod +x "$WORK/comfy.sh"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
[[ "$SELF" == "$(readlink -f "$WORK")/setup_scail2.sh" ]] || cp "$SELF" "$WORK/setup_scail2.sh"
if $FILES_ONLY; then echo "Helper files written to $WORK"; exit 0; fi

# ---------------------------------------------------------------- checks
echo '[1/6] Checking the machine'
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo 'Run this on the RunPod pod, not on your own computer.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'No NVIDIA GPU found; pick a GPU pod.' >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
[[ "${DRIVER%%.*}" -ge 580 ]] || { echo "Driver $DRIVER is too old for CUDA 13.0 (needs 580+). Deploy again with the CUDA 13.0 filter." >&2; exit 1; }
if command -v mountpoint >/dev/null && [[ "$WORK" == /workspace/* ]] && ! mountpoint -q /workspace; then
  echo 'WARNING: /workspace is not a separate volume; everything here is lost when the pod stops.'
fi

echo '[2/6] Installing system tools'
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git curl ca-certificates ffmpeg tmux python3-venv >/dev/null

echo '[3/6] Installing Claude Code'
if $INSTALL_CLAUDE && ! command -v claude >/dev/null; then
  curl -fsSL https://claude.ai/install.sh | bash
  ln -sf "$HOME/.local/bin/claude" /usr/local/bin/claude
fi
if $INSTALL_CLAUDE; then claude --version; fi

echo '[4/6] Installing ComfyUI'
COMFY="$WORK/ComfyUI"
if [[ "$(git -C "$COMFY" rev-parse HEAD 2>/dev/null || true)" != "$COMFY_REVISION" ]]; then
  mkdir -p "$COMFY"
  git -C "$COMFY" init -q
  git -C "$COMFY" remote get-url origin >/dev/null 2>&1 || git -C "$COMFY" remote add origin https://github.com/Comfy-Org/ComfyUI.git
  git -C "$COMFY" fetch -q --depth 1 origin "$COMFY_REVISION"
  git -C "$COMFY" checkout -q --detach "$COMFY_REVISION"
fi
PY="$WORK/venv/bin/python"
if ! "$PY" -c 'import torch, torchvision, aiohttp, comfy_aimdo, huggingface_hub; assert torch.__version__.startswith("2.13.0")' 2>/dev/null; then
  python3 -m venv --clear "$WORK/venv"
  "$PY" -m pip install -q --no-cache-dir --upgrade pip
  "$PY" -m pip install -q --no-cache-dir torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
  printf 'torch==2.13.0\ntorchvision==0.28.0\n' > "$WORK/logs/constraints.txt"
  "$PY" -m pip install -q --no-cache-dir -c "$WORK/logs/constraints.txt" -r "$COMFY/requirements.txt" huggingface_hub
fi
"$PY" -c 'import torch; x = torch.ones(8, 8, device="cuda"); assert (x @ x).sum().item() == 512; print("GPU works:", torch.cuda.get_device_name(0))'

echo '[5/6] Downloading models (finished files are skipped)'
HF_HOME="$WORK/.hf" "$PY" - "$COMFY/models" "dance,$WITH" <<'EOF'
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

# group: (repository, file in the repository, models subfolder, exact size in bytes)
FILES = {
    "dance": [
        ("Comfy-Org/SCAIL-2", "diffusion_models/wan2.1_14B_SCAIL_2_fp16.safetensors", "diffusion_models", 32794040328),
        ("Comfy-Org/SCAIL-2", "loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors", "loras", 1226936552),
        ("Comfy-Org/Wan-Animate-2", "loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "loras", 738005744),
        ("Comfy-Org/Wan-Animate-2", "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders", 6735906897),
        ("Comfy-Org/Wan-Animate-2", "clip_vision/clip_vision_h.safetensors", "clip_vision", 1264219396),
        ("Comfy-Org/Wan-Animate-2", "vae/Wan2_1_VAE_bf16.safetensors", "vae", 253806278),
        ("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints", 1745546848),
    ],
    "outfit": [
        ("Comfy-Org/Qwen-Image-Edit", "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors", "diffusion_models", 20533762817),
        ("Comfy-Org/Hunyuan-Video-1.5", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders", 9384670680),
        ("Comfy-Org/Qwen-Image", "split_files/vae/qwen_image_vae.safetensors", "vae", 253806246),
        ("lightx2v/Qwen-Image-Edit-2511-Lightning", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "loras", 849608296),
    ],
    "upscale": [
        ("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_fp16.safetensors", "diffusion_models", 16480583960),
        ("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae", 501324814),
    ],
}
models = Path(sys.argv[1])
wanted = [item for group in sys.argv[2].split(",") if group for item in FILES[group]]
missing = []
for item in wanted:
    target = models / item[2] / Path(item[1]).name
    if not (target.is_file() and target.stat().st_size == item[3]):
        missing.append((item, target))
need = sum(item[3] for item, _ in missing)
free = shutil.disk_usage(models).free
print(f"{len(wanted) - len(missing)} file(s) ready, {len(missing)} to download ({need / 1e9:.1f} GB), {free / 1e9:.0f} GB free", flush=True)
if free < need + 5e9:
    sys.exit("Not enough disk space: enlarge the network volume, then rerun.")
staging = models / ".download"
for (repo, name, _, size), target in missing:
    print(f"  {target.name} ({size / 1e9:.1f} GB)", flush=True)
    got = Path(hf_hub_download(repo, name, local_dir=staging))
    if got.stat().st_size != size:
        sys.exit(f"{name}: expected {size} bytes, got {got.stat().st_size}. The file changed upstream; do not use it blindly.")
    target.parent.mkdir(parents=True, exist_ok=True)
    got.replace(target)
shutil.rmtree(staging, ignore_errors=True)
EOF

echo '[6/6] Starting ComfyUI'
bash "$WORK/comfy.sh" start
cat <<DONE

READY.
1. Upload your character photo, outfit photos and dance video into $WORK/inputs
2. cd $WORK && claude
DONE
