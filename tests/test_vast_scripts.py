"""Exercise the real Bash setup/service/provider flow with local tool substitutes."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The substitutes never install packages or download weights. tmux launches the
# real foreground wrapper, whose mocked Python serves real HTTP health endpoints.
TOOL = r'''import fcntl
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
work = Path(os.environ["MOCK_WORK"])
with (work / "calls.jsonl").open("a") as output:
    output.write(json.dumps([name, *args]) + "\n")

def venv(path):
    directory = Path(path) / "bin"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("python", "uv"):
        target = directory / name
        if not target.exists():
            target.symlink_to(work / "bin" / "driver")
    (directory / "activate").write_text("")

def serve_http(port, body):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(503 if os.environ.get("MOCK_UNHEALTHY") else 200)
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    print("Mock server startup", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()

def remote(command):
    sys.exit(subprocess.run(command).returncode)

if name == "uname":
    print("Linux" if args == ["-s"] else "x86_64")
elif name == "nvidia-smi":
    if "--list-gpus" in args:
        for _ in range(int(os.environ.get("MOCK_GPU_COUNT", "1"))):
            print("GPU 0")
    elif any("memory.total" in arg for arg in args):
        for _ in range(int(os.environ.get("MOCK_GPU_COUNT", "1"))):
            print(os.environ.get("MOCK_GPU_MB", "86016"))
    else:
        print(os.environ.get("MOCK_DRIVER", "580.10"))
elif name == "nvcc":
    print("Cuda compilation tools, release " + os.environ.get("MOCK_CUDA", "13.0"))
elif name == "mountpoint":
    sys.exit(0 if os.environ.get("MOCK_MOUNTED_DATA") else 1)
elif name == "git":
    if args[0] == "clone":
        target = Path(args[-1])
        source = os.environ.get("MOCK_REPO_SOURCE")
        if source and "ComfyUI" not in args[-2]:
            shutil.copytree(source, target, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".git", ".venv", "output", "__pycache__"))
        (target / ".git").mkdir(parents=True, exist_ok=True)
        (target / "custom_nodes").mkdir(exist_ok=True)
        (target / "requirements.txt").touch()
    elif "get-url" in args:
        print("https://github.com/Comfy-Org/ComfyUI.git")
elif name == "flock":
    unlock = args[0] == "-u"
    operand = args[1] if args[0].startswith("-") else args[0]
    descriptor = int(operand) if operand.isdigit() else os.open(operand, os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN if unlock else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(1)
elif name == "tmux":
    state = work / (args[1] + ".session")
    action = args[2]
    if action == "has-session":
        if not state.exists():
            sys.exit(1)
        pid, marker = json.loads(state.read_text())
        sys.exit(1 if Path(marker).exists() else 0)
    elif action == "new-session":
        launcher = args[-1]
        marker = str(state) + ".done"
        Path(marker).unlink(missing_ok=True)
        wrapper = 'import pathlib, subprocess, sys; result = subprocess.run(["bash", sys.argv[1]]); pathlib.Path(sys.argv[2]).touch(); sys.exit(result.returncode)'
        process = subprocess.Popen([sys.executable, "-c", wrapper, launcher, marker],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        state.write_text(json.dumps([process.pid, marker]))
    elif action == "kill-session":
        pid, marker = json.loads(state.read_text())
        try:
            os.killpg(pid, signal.SIGHUP)
        except ProcessLookupError:
            pass
        Path(marker).touch()
        state.unlink()
elif name == "uv":
    if args[0] == "venv":
        venv(args[-1])
elif name == "colab":
    if args[0] == "new":
        (work / "colab-session").write_text("allocated")
    elif args[0] == "status":
        sys.exit(0 if (work / "colab-session").exists() else 1)
    elif args[0] == "stop":
        (work / "colab-session").unlink(missing_ok=True)
    elif args[0] in ("ssh", "exec"):
        command = args[args.index("--") + 1:] if "--" in args else []
        remote(command)
elif name == "runpod":
    if args[:2] == ["whoami"]:
        print("mock-user")
    elif args[:2] == ["pod", "create"]:
        print("pod-mock-123")
    elif args[:2] == ["pod", "ssh"]:
        command = args[args.index("--") + 1:] if "--" in args else []
        remote(command)
    elif args[:2] == ["pod", "stop"]:
        pass
elif name == "vllm":
    if args[0] == "serve":
        serve_http(int(args[args.index("--port") + 1]), b'{"data": []}')
elif name == "sglang":
    if "launch_server" in args or args[0] == "launch_server":
        serve_http(int(args[args.index("--port") + 1]), b'{"data": []}')
elif name in ("python", "python3", "python3.11"):
    if args[:2] == ["-m", "venv"]:
        venv(args[-1])
    elif args[:2] == ["-m", "pip"]:
        if "freeze" in args:
            print("requests==2.32.5")
        if any("sageattention @" in arg for arg in args):
            (work / "sage-built").touch()
    elif args[:2] == ["-m", "m3_pipeline"]:
        known = {"preflight", "download-models", "serve", "serve-m3", "generate", "benchmark", "direct",
                 "storyboard", "dance-quality-setup", "dance-review", "dance-resume", "dance-auto-qa",
                 "dance-wan", "export-workflows"}
        first_positional = next((item for item in args[2:] if not item.startswith("-")), None)
        if first_positional not in known:
            sys.exit(f"mm3: invalid command order: {first_positional!r} (subcommand must come first)")
        if "preflight" in args and os.environ.get("MOCK_PREFLIGHT_FAIL"):
            sys.exit("Mock CUDA preflight failed")
        if "serve" in args:
            if os.environ.get("MOCK_START_FAIL"):
                sys.exit("Mock startup failed")
            port = int(args[args.index("--port") + 1])
            serve_http(port, b'{"system":{}}')
        if "serve-m3" in args:
            port = int(args[args.index("--port") + 1])
            serve_http(port, b'{"data": []}')
        if "download-models" in args:
            (work / "models-downloaded").touch()
        if "export-workflows" in args:
            pass
    elif args and args[0] == "-":
        code = sys.stdin.read()
        if "from m3_pipeline.attention import metadata" in code:
            sys.exit(0 if (work / "sage-built").exists() else 1)
        elif "m3_cluster_spec" in code:
            profile = args[1] if len(args) > 1 else os.environ.get("MM3_CLUSTER_PROFILE", "m3.1-flash-nvfp4")
            specs = {
                "m3.1-flash-nvfp4": {"repo_id": "MiniMaxAI/MiniMax-M3.1-Flash", "min_vram_gb": 250, "default_tp": 4},
                "m3-mxfp8": {"repo_id": "MiniMaxAI/MiniMax-M3-MXFP8", "min_vram_gb": 420, "default_tp": 8},
                "m3-nvfp4": {"repo_id": "nvidia/MiniMax-M3-NVFP4", "min_vram_gb": 250, "default_tp": 4},
            }
            print(json.dumps(specs[profile]))
        elif "shutil.disk_usage" in code and os.environ.get("MOCK_LOW_DISK"):
            sys.exit("Need at least 75 GiB free for remaining models")
        elif "shutil.disk_usage" in code:
            pass
        elif "Wrong source checkout" in code:
            sys.exit(0)
        else:
            sys.exit(subprocess.run([sys.executable, *args], input=code, text=True).returncode)
    elif args[:1] == ["-c"] and args[1] == "import venv, ensurepip" and os.environ.get("MOCK_MISSING_VENV"):
        sys.exit(1)
    elif args[:1] == ["-c"] and ("sys.version_info" in args[1] or "import pathlib, sys, m3_pipeline" in args[1]):
        pass
    elif args[:1] == ["-c"] and "snapshot_download" in args[1]:
        (work / "weights-downloaded").touch()
    elif args[:1] == ["-c"] and "from pathlib import Path" in args[1]:
        sys.exit(subprocess.run([sys.executable, *args]).returncode)
    else:
        sys.exit(subprocess.run([sys.executable, *args]).returncode)
'''


class DeploymentScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.work = Path(self.temp.name)
        self.repo = self.work / "source with spaces"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copytree(REPO / "scripts", self.repo / "scripts", dirs_exist_ok=True)
        shutil.copy2(REPO / "setup.sh", self.repo / "setup.sh")
        self.bin = self.work / "bin"
        self.bin.mkdir()
        driver = self.bin / "driver"
        driver.write_text(f"#!{sys.executable}\n" + TOOL)
        driver.chmod(0o755)
        for name in ("uname", "nvidia-smi", "nvcc", "mountpoint", "git", "flock", "tmux", "python3", "python3.11",
                     "g++", "make", "ffmpeg", "ffprobe", "apt-get", "sudo", "colab", "runpod", "vllm", "sglang"):
            (self.bin / name).symlink_to(driver)
        self.root = self.work / "runtime with spaces"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.env = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                    "MOCK_WORK": str(self.work), "MM3_ROOT": str(self.root),
                    "MM3_PORT": str(self.port), "MM3_PROFILE": "int8-encoder", "MM3_START_TIMEOUT": "10",
                    "MM3_REPO_URL": "https://example.invalid/minmax_m3.git"}
        self.env.pop("MOCK_PREFLIGHT_FAIL", None)

    def tearDown(self):
        if (self.root / "locks").exists():
            self.run_script("scripts/vast.sh", "stop")
        if Path(self.work / "m3-cluster.session").exists() or (self.work / "cluster").exists():
            self.run_script("scripts/vast_m3.sh", "stop")
        self.temp.cleanup()

    def run_script(self, script, *args, env=None):
        return subprocess.run(["bash", str(self.repo / script), *args], cwd=self.repo,
                              env=env or self.env, text=True, capture_output=True, timeout=60)

    def calls(self):
        path = self.work / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def setup_ok(self, *args):
        result = self.run_script("setup.sh", *args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_default_setup_downloads_starts_and_remembers_settings(self):
        self.setup_ok()
        self.assertTrue(any("download-models" in call for call in self.calls()))
        self.assertTrue((self.root / "logs/setup.log").is_file())
        saved = self.repo / ".mm3-vast.env"
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        env = dict(self.env)
        for key in ("MM3_ROOT", "MM3_PORT", "MM3_PROFILE"):
            env.pop(key)
        result = self.run_script("scripts/vast.sh", "status", env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.port), result.stdout)
        result = self.run_script("scripts/vast.sh", "start")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sum("new-session" in call for call in self.calls()), 1)
        result = self.run_script("setup.sh")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Stop ComfyUI", result.stderr)
        self.assertEqual(self.run_script("scripts/vast.sh", "stop").returncode, 0)
        self.assertNotEqual(self.run_script("scripts/vast.sh", "status").returncode, 0)
        self.setup_ok("--no-start")
        builds = [call for call in self.calls() if any("sageattention @" in arg for arg in call)]
        self.assertEqual(len(builds), 1, "matching Sage build should be reused")
        self.assertEqual(self.run_script("scripts/vast.sh", "start").returncode, 0)
        self.assertEqual(self.run_script("scripts/vast.sh", "restart").returncode, 0)

    def test_preflight_failure_never_downloads_or_saves_success(self):
        result = self.run_script("setup.sh", env={**self.env, "MOCK_PREFLIGHT_FAIL": "1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Mock CUDA preflight failed", result.stdout)
        self.assertFalse(any("download-models" in call or "new-session" in call for call in self.calls()))
        self.assertFalse((self.repo / ".mm3-vast.env").exists())

    def test_help_and_bad_arguments_do_not_run_installation(self):
        self.assertEqual(self.run_script("setup.sh", "--help").returncode, 0)
        self.assertEqual(self.run_script("setup.sh", "--root").returncode, 2)
        self.assertEqual(self.run_script("setup.sh", "--unknown").returncode, 2)
        self.assertEqual(self.calls(), [])

    def test_storage_selection_uses_mounted_data_or_container_fallback(self):
        env = dict(self.env)
        env.pop("MM3_ROOT")
        command = ['bash', '-c', 'source "$1"; printf "%s" "$MM3_ROOT"',
                   'bash', str(self.repo / 'scripts/runtime_env.sh')]
        mounted = subprocess.run(command, env={**env, "MOCK_MOUNTED_DATA": "1"}, text=True, capture_output=True)
        self.assertEqual(mounted.returncode, 0, mounted.stderr)
        self.assertEqual(mounted.stdout, "/data/minimax-m3")
        fallback = subprocess.run(command, env=env, text=True, capture_output=True)
        self.assertEqual(fallback.returncode, 0, fallback.stderr)
        expected = "/workspace/minimax-m3" if Path("/workspace").is_dir() else str(self.repo / ".runtime")
        self.assertEqual(fallback.stdout, expected)

    def test_colab_provider_bootstraps_same_setup(self):
        env = {**self.env, "MM3_PROVIDER": "colab", "MM3_REMOTE_ROOT": str(self.work / "colab-root"),
               "MOCK_REPO_SOURCE": str(REPO)}
        result = self.run_script("scripts/setup_colab.sh", env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertTrue(any(call[:2] == ["colab", "new"] and "--gpu" in call and "T4" in call for call in calls))
        self.assertTrue(any(call[:2] == ["colab", "ssh"] for call in calls))
        self.assertTrue(any("download-models" in call for call in calls), "provider bootstrap must reuse setup.sh")
        saved = self.repo / ".mm3-colab.env"
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        env = {**env, "MM3_REPO_URL": self.env["MM3_REPO_URL"]}
        for key in ("MM3_ROOT", "MM3_PORT", "MM3_PROFILE"):
            env.pop(key, None)
        self.assertEqual(self.run_script("scripts/colab.sh", "status", env=env).returncode, 0)
        self.assertEqual(self.run_script("scripts/colab.sh", "stop", env=env).returncode, 0)
        # The in-instance setup itself stays provider-agnostic.
        self.setup_ok("--skip-download")
        self.assertEqual(self.run_script("scripts/colab.sh", "release", env=env).returncode, 0)
        self.assertFalse((self.work / "colab-session").exists())

    def test_runpod_provider_bootstraps_same_setup(self):
        env = {**self.env, "MM3_PROVIDER": "runpod", "MM3_REMOTE_ROOT": str(self.work / "runpod-root"),
               "MOCK_REPO_SOURCE": str(REPO)}
        result = self.run_script("scripts/setup_runpod.sh", env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertTrue(any(call[:2] == ["runpod", "whoami"] for call in calls))
        self.assertTrue(any(call[1:3] == ["pod", "create"] and "RTX 5060 Ti 16GB" in call for call in calls))
        self.assertTrue(any(call[1:3] == ["pod", "ssh"] for call in calls))
        self.assertTrue(any("download-models" in call for call in calls), "provider bootstrap must reuse setup.sh")
        saved = self.repo / ".mm3-runpod.env"
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertIn("pod-mock-123", saved.read_text())
        env = {**env, "MM3_REPO_URL": self.env["MM3_REPO_URL"]}
        for key in ("MM3_ROOT", "MM3_PORT", "MM3_PROFILE"):
            env.pop(key, None)
        self.assertEqual(self.run_script("scripts/runpod.sh", "status", env=env).returncode, 0)
        self.assertEqual(self.run_script("scripts/runpod.sh", "stop", env=env).returncode, 0)

    def test_cluster_setup_verifies_vram_saves_env_and_serves(self):
        env = {**self.env, "MM3_ROOT": str(self.work / "cluster"), "MM3_PROVIDER": "vast",
               "MOCK_GPU_COUNT": "4", "MM3_CLUSTER_PORT": str(self.port)}
        result = self.run_script("scripts/setup_m3_cluster.sh", "--engine", "vllm", "--profile", "m3.1-flash-nvfp4", env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertTrue(any("vllm[vllm-flash-attn]" in call for call in calls))
        self.assertTrue((self.work / "weights-downloaded").exists())
        saved = self.repo / ".mm3-cluster.env"
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        status = self.run_script("scripts/vast_m3.sh", "status", env=env)
        self.assertEqual(status.returncode, 0, status.stdout + status.stderr)
        self.assertIn("/v1/models", status.stdout)
        self.assertEqual(self.run_script("scripts/vast_m3.sh", "stop", env=env).returncode, 0)
        self.assertNotEqual(self.run_script("scripts/vast_m3.sh", "status", env=env).returncode, 0)

    def test_cluster_profile_below_vram_fails_before_installing(self):
        env = {**self.env, "MM3_ROOT": str(self.work / "cluster-small"), "MOCK_GPU_COUNT": "4", "MM3_PROVIDER": "vast"}
        result = self.run_script("scripts/setup_m3_cluster.sh", "--engine", "vllm", "--profile", "m3-mxfp8",
                                 "--tp-size", "4", env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("420", result.stdout + result.stderr)
        self.assertFalse(any("vllm[vllm-flash-attn]" in call for call in self.calls()))


if __name__ == "__main__":
    unittest.main()
