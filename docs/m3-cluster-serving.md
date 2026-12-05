# Self-Hosted MiniMax-M3 Serving

The director/QA/storyboard calls need a MiniMax-M3 endpoint. Three options: the MiniMax API,
any OpenAI-compatible host, or your own multi-GPU vLLM/SGLang cluster (this doc).

## Cluster profiles (`config.m3_cluster_spec`)

| Profile | Weights | Min total VRAM | Default TP |
| --- | --- | --- | --- |
| `m3.1-flash-nvfp4` | `MiniMaxAI/MiniMax-M3.1-Flash` | 250 GiB | 4 |
| `m3-mxfp8` | `MiniMaxAI/MiniMax-M3-MXFP8` | 420 GiB | 8 |
| `m3-nvfp4` | `nvidia/MiniMax-M3-NVFP4` | 250 GiB | 4 |

## One-command setup

```bash
bash scripts/setup_m3_cluster.sh --engine vllm --profile m3.1-flash-nvfp4
# options: --engine vllm|sglang  --tp-size N  --port 8000  --model-dir PATH
#          --no-start (install+download only)  --skip-download (install only)
```

The script: verifies Linux x86-64 + NVIDIA GPUs, sums total VRAM via `nvidia-smi` and **fails
before installing** if the profile minimum is not met, checks `--tp-size <= GPU count`, creates
`$MM3_ROOT/venv`, installs `vllm[vllm-flash-attn]` or `sglang[all]`, downloads weights
(resumable `snapshot_download`), saves `.mm3-cluster.env` (0600), and starts serving.

## Serving (`scripts/vast_m3.sh`)

```bash
bash scripts/vast_m3.sh start|stop|restart|status|logs
```

Runs `python -m m3_pipeline serve-m3 ...` detached in a tmux session (socket name derived from
`MM3_ROOT`, so multiple clusters coexist), waits for `/v1/models` to answer, and prints the log
path on failure. `MM3_START_TIMEOUT` bounds the wait.

Engine flags (`server.py`):

- **vLLM**: `--tensor-parallel-size`, `--block-size 128`,
  `--tool-call-parser minimax_m3 --reasoning-parser minimax_m3 --trust-remote-code`
- **SGLang**: `--watchdog-timeout 3600 --skip-server-warmup --trust-remote-code`

## Pointing the pipeline at the cluster

```bash
export MM3_MODE=api
export MM3_API_BASE=http://<cluster-host>:8000/v1
export MM3_API_KEY=not-needed-for-local
mm3 preflight --check-m3     # probes GET /models on the configured endpoint
mm3 generate --job examples/m3-directed-dance-job.json
```

## Remote providers

The same cluster setup runs on a rented box: `MM3_PROVIDER=vast|runpod|colab` selects the wrapper
(`scripts/setup_vast.sh`, `scripts/setup_runpod.sh`, `scripts/setup_colab.sh`); all three reuse the
provider-agnostic `setup.sh` inside the instance and save `.mm3-<provider>.env` (0600) locally for
`scripts/<provider>.sh start|stop|restart|status|logs`. Colab's T4 (16 GB) fits the **H3 renderer**,
not an M3 cluster; point the Colab runtime's `MM3_API_BASE` at a remote M3 endpoint.
