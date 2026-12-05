"""Synthetic end-to-end smoke: CLI generate against a fake ComfyUI server, plus repo hygiene."""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from PIL import Image

from m3_pipeline.dance_media import assemble_dance_video, normalize_dance_video, slice_dance_video
from m3_pipeline.dance_quality import compare_poses
from m3_pipeline.dance_resume import AutoRerenderController
from m3_pipeline.media import count_frames, executable, probe
from m3_pipeline.m3_client import M3Client
from m3_pipeline.m3_qa import M3VisualJudge
from m3_pipeline.references import FPS, frame_count


class FakeComfyHandler(BaseHTTPRequestHandler):
    """Minimal /object_info, /upload/image, /prompt, /history, /view server.

    On /prompt it renders a real MP4 with the exact frame count the graph
    requests, so the pipeline's ffmpeg verification runs for real.
    """

    server_version = "FakeComfy/1"

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", content="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        state = self.server.state
        if parsed.path == "/object_info":
            nodes = {name: {"input": {"required": {}}} for name in (
                "H3Begin", "H3ReferenceToVideo", "H3Sampler", "H3Scheduler",
                "H3SaveVideo", "H3LoadReferenceVideo")}
            self._send(200, json.dumps(nodes).encode())
        elif parsed.path == "/view":
            query = parse_qs(parsed.query)
            filename = query["filename"][0]
            path = state["output"] / filename
            if not path.is_file():
                self._send(404, b"missing")
                return
            self._send(200, path.read_bytes(), content="video/mp4")
        elif parsed.path.startswith("/history/"):
            prompt_id = parsed.path.rsplit("/", 1)[-1]
            entry = state["history"].get(prompt_id)
            self._send(200, json.dumps({prompt_id: entry} if entry else {}).encode())
        else:
            self._send(404, b"no route")

    def do_POST(self):
        parsed = urlparse(self.path)
        state = self.server.state
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if parsed.path == "/upload/image":
            name = re.search(rb'filename="([^"]+)"', body).group(1).decode()
            payload = body.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
            subfolder = parse_qs(parsed.query).get("subfolder", [""])[0]
            (state["input"] / subfolder).mkdir(parents=True, exist_ok=True)
            (state["input"] / subfolder / name).write_bytes(payload)
            self._send(200, json.dumps({"name": name, "subfolder": subfolder}).encode())
        elif parsed.path == "/prompt":
            graph = json.loads(json.loads(body)["prompt"]) if isinstance(json.loads(body)["prompt"], str) \
                else json.loads(body)["prompt"]
            state["graphs"].append(graph)
            prompt_id = f"smoke-{len(state['graphs'])}"
            frames = next(int(value) for node in graph.values()
                          for key, value in node.get("inputs", {}).items() if key == "length")
            output = state["output"] / f"{prompt_id}.mp4"
            subprocess.run([
                executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"testsrc=size=64x64:rate={FPS}:duration={frames / FPS:.6f}",
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / FPS:.6f}",
                "-shortest", "-frames:v", str(frames),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2",
                str(output),
            ], check=True, capture_output=True)
            state["history"][prompt_id] = {
                "status": {"status_str": "success", "completed": True,
                           "messages": [["execution_success", {"prompt_id": prompt_id}]]},
                "outputs": {"92": {
                    "video": [{"filename": output.name, "subfolder": "", "type": "output"}],
                    "h3_report": [{"elapsed_time": frames / FPS}],
                }},
            }
            self._send(200, json.dumps({"prompt_id": prompt_id, "node_errors": {}}).encode())
        else:
            self._send(404, b"no route")


class EndToEndSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        work = Path(cls.temp.name)
        cls.state = {"input": work / "input", "output": work / "output",
                     "history": {}, "graphs": []}
        cls.state["input"].mkdir()
        cls.state["output"].mkdir()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeComfyHandler)
        cls.server.state = cls.state
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.port = cls.server.server_address[1]

        # Synthetic inputs: one dancer image, a music track, and a motion clip.
        Image.new("RGB", (96, 96), (180, 40, 40)).save(work / "dancer.png")
        cls.audio = work / "music.m4a"
        subprocess.run([
            executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5", cls.audio,
        ], check=True, capture_output=True)
        cls.motion = work / "motion.mp4"
        subprocess.run([
            executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=96x96:rate=24:duration=0.4",
            "-f", "lavfi", "-i", "sine=frequency=220:duration=0.4",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", cls.motion,
        ], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp.cleanup()

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "m3_pipeline", *args],
            cwd=REPO, text=True, capture_output=True, timeout=300,
            env={**os.environ, "MM3_MODE": "offline"},
        )

    def test_cli_generate_produces_exact_frames_offline(self):
        duration = 0.5
        expected_frames = frame_count(duration)
        root = Path(self.temp.name) / "runtime"
        work = Path(self.temp.name)
        job = work / "smoke-job.json"
        job.write_text(json.dumps({
            "prompt": "A dancer performs a short routine in a studio with soft light.",
            "reference_video": str(self.motion),
            "reference_audio": str(self.audio),
            "character_images": [str(work / "dancer.png")],
            "duration": duration,
            "megapixels": 0.98,
            "seed": 42,
            "steps": 4,
            "turbo": True,
            "oom_fallback": False,
            "use_m3_director": False,
            "use_m3_qa": False,
        }), encoding="utf-8")
        result = self.run_cli("generate", "--job", str(job), "--server",
                              f"http://127.0.0.1:{self.port}", "--root", str(root))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["seed"], 42)
        self.assertTrue(payload["video_path"].endswith("generated.mp4"))
        generated = Path(payload["video_path"])
        self.assertTrue(generated.is_file())
        self.assertEqual(count_frames(generated), expected_frames)
        self.assertEqual(payload["performance_report"]["status"], "completed")
        self.assertFalse(payload["performance_report"]["fallback_used"])
        report = json.loads((Path(payload["report_path"])).read_text())
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["media"]["frame_count"], expected_frames)
        mapping = json.loads(next(Path(payload["report_path"]).parent.glob("attempt-1/references.json"))
                             .read_text())
        roles = {entry["role"] for entry in mapping}
        self.assertIn("character identity and appearance", roles)
        self.assertIn("soundtrack, rhythm and audio atmosphere paired with <Video 1>", roles)
        self.assertIn("standalone sound, music or voice reference", roles)
        workflow = json.loads(Path(payload["workflow_path"]).read_text())
        self.assertTrue(workflow["201"]["inputs"]["reference_mapping"])
        self.assertTrue(self.state["graphs"], "fake server must receive the workflow")

    def test_example_jobs_match_documented_command_signatures(self):
        import inspect

        from m3_pipeline.pipeline import MiniMaxH3Pipeline

        allowed = {
            "ref2va-job.json": set(inspect.signature(MiniMaxH3Pipeline.generate).parameters),
            "m3-directed-dance-job.json": set(inspect.signature(MiniMaxH3Pipeline.generate).parameters),
            "m3-storyboard-job.json": {"concept", "total_duration", "max_shot_duration", "outfit_count",
                                       "aspect_ratio", "character_images", "clothing_images",
                                       "reference_audio", "megapixels", "seed", "continuity",
                                       "max_rerenders", "steps", "turbo", "output"},
            "wan-dance-job.json": {"wan_repository", "checkpoint_directory", "python", "reference_video",
                                   "outfit_character_image", "steps", "seed", "relighting",
                                   "output_directory", "pose_model"},
        }
        for name, signature_keys in allowed.items():
            job = json.loads((REPO / "examples" / name).read_text(encoding="utf-8"))
            unknown = set(job) - signature_keys
            self.assertEqual(unknown, set(), f"{name} carries keys the CLI cannot use: {sorted(unknown)}")

    def test_repo_hygiene_no_foreign_script_and_clean_diff(self):
        import unicodedata

        tracked = subprocess.run(["git", "ls-files"], cwd=REPO, text=True, capture_output=True)
        self.assertEqual(tracked.returncode, 0, tracked.stderr)
        text_suffixes = {".py", ".sh", ".md", ".mjs", ".js", ".json", ".toml", ".txt", ".yml", ".yaml"}
        offenders = []
        for line in tracked.stdout.splitlines():
            path = REPO / line
            if not path.is_file() or path.suffix not in text_suffixes:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            foreign = sorted({char for char in text
                              if ord(char) > 0x024F
                              and unicodedata.category(char).startswith("L")})
            if foreign:
                offenders.append(f"{line}: {''.join(foreign)}")
        self.assertEqual(offenders, [], "non-Latin-script characters found in: %s" % offenders)
        for command in (["git", "diff", "--check"], ["git", "diff", "--cached", "--check"]):
            checked = subprocess.run(command, cwd=REPO, text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(checked.stdout, "", "whitespace errors: %s" % checked.stdout)

    def test_dance_sections_slice_assemble_and_autoqa_loop(self):
        import numpy as np

        from m3_pipeline.config import write_json
        from m3_pipeline.dance_workflow import plan_sections

        work = Path(self.temp.name) / "dance"
        work.mkdir()
        source = work / "source.mp4"
        subprocess.run([
            executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=96x96:rate=24:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source,
        ], check=True, capture_output=True)
        normalized = work / "normalized.mp4"
        normalize_dance_video(source, normalized, 96, 96)
        total = count_frames(normalized)
        sections = plan_sections(total, ["a.png", "b.png"], context_frames=4)
        self.assertEqual(len(sections), 2)
        kept_clips = []
        for section in sections:
            padded = work / f"padded-{section['index']}.mp4"
            slice_dance_video(normalized, padded, section["reference_start_frame"],
                              section["generation_frames"], pad=True)
            kept = work / f"kept-{section['index']}.mp4"
            slice_dance_video(padded, kept, section["trim_start_frame"], section["keep_frames"])
            kept_clips.append(kept)
        assembled = work / "assembled.mp4"
        assemble_dance_video(kept_clips, assembled, total, source_audio=normalized)
        self.assertEqual(count_frames(assembled), total)
        rng = np.random.default_rng(7)
        coords = rng.random((33, 3)) * [0.2, 0.2, 0.0] + [0.4, 0.4, 0.9]
        poses = np.tile(coords, (30, 1, 1))
        self.assertEqual(compare_poses(poses, poses)["status"], "pass")

        # Closed loop: section 0 is flagged by a failed pose screen; the fake
        # rerender fixes it, so the controller stops after exactly one round.
        review = work / "review.mp4"
        subprocess.run([
            executable("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=96x96:rate=24:duration=0.5",
            "-frames:v", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", review,
        ], check=True, capture_output=True)
        report = {
            "sections": [
                {"index": 0, "kind": "core", "outfit_index": 0, "status": "completed",
                 "video_path": str(kept_clips[0]), "review_video": str(review),
                 "quality": {"status": "flagged", "motion": {"status": "fail", "bad_frames": []}}},
                {"index": 1, "kind": "core", "outfit_index": 1, "status": "completed",
                 "video_path": str(kept_clips[1]), "review_video": str(review),
                 "quality": {"status": "pass", "motion": {"status": "pass"}}},
            ],
        }
        report_path = work / "report.json"
        write_json(report_path, report)

        class FakeClient:
            def __init__(self):
                self.graphs = []

            def check(self):
                return {"H3DanceResume": {}}

            def execute(self, graph, timeout=21600, progress=None):
                self.graphs.append(graph)
                data = json.loads(report_path.read_text())
                for section in data["sections"]:
                    if section["quality"].get("status") == "flagged" and not section["quality"].get("approved"):
                        section["quality"] = {"status": "pass", "motion": {"status": "pass"},
                                              "approved": True, "review_note": "auto-rerender clean"}
                write_json(report_path, data)
                return {}

        controller = AutoRerenderController(FakeClient(), judge=M3VisualJudge(M3Client()), max_rounds=2)
        summary = controller.run(report_path, "output/mm3/dance/demo", base_seed=100000)
        self.assertEqual(summary["rounds_executed"], 1)
        self.assertEqual(summary["remaining_flagged"], [])
        self.assertEqual(summary["history"][0]["sections"], [0])
        self.assertEqual(summary["history"][0]["seed"], 100001)
        rerendered = json.loads(report_path.read_text())
        self.assertEqual(rerendered["sections"][0]["quality"]["status"], "pass")

    def test_cli_export_workflows_and_cli_surface(self):
        target = Path(self.temp.name) / "workflows-out"
        result = self.run_cli("export-workflows", "--directory", str(target))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        exported = json.loads(result.stdout)
        self.assertEqual(len(exported["workflows"]), 13)
        for name in exported["workflows"]:
            data = json.loads((target / name).read_text())
            self.assertTrue("nodes" in data or all(
                isinstance(node, dict) and "class_type" in node for node in data.values()
            ), f"{name} is neither a UI graph nor an API graph")
        help_text = self.run_cli("--help")
        self.assertEqual(help_text.returncode, 0, help_text.stderr)
        for command in ("preflight", "download-models", "serve", "serve-m3", "generate", "benchmark",
                        "direct", "storyboard", "dance-quality-setup", "dance-review", "dance-resume",
                        "dance-auto-qa", "dance-wan", "export-workflows"):
            self.assertIn(command, help_text.stdout)


if __name__ == "__main__":
    unittest.main()
