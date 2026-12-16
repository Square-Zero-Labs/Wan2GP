# Wan2GP RunPod image

This image runs Wan2GP on both NVIDIA A40 (`sm86`) and RTX 5090 (`sm120`) with a single CUDA 12.8 stack. It preserves RunPod SSH, web terminal, nginx, and Jupyter services while keeping build tools and nvcc out of the runtime image.

## Runtime stack

- Ubuntu 24.04 RunPod service base
- Python 3.11
- PyTorch 2.10.0 + CUDA 12.8
- torchvision 0.25.0, torchaudio 2.10.0, TorchCodec 0.10.0
- Triton 3.6.0
- ONNX Runtime GPU 1.26.0
- Gradio 5.29.0 (matches Wan2GP's compiled frontend patch assets)
- Hugging Face Hub 0.36.2 (compatible with the pinned Transformers runtime)
- Decord2 3.4.0 (the maintained `decord` API for Python 3.11)
- hf-xet 1.6.0 with high-performance mode for accelerated Hugging Face model downloads
- SageAttention 2.2.0, installed from a checksum-verified project wheel
- GGUF CUDA kernels 1.0.30+torch210cu128py311, installed from a checksum-verified project wheel
- Ubuntu FFmpeg and Jupyter Lab

The base image intentionally omits Comfy Kitchen's prebuilt CUDA kernels. Its current wheel uses CUDA 13 and requires an R580+ host driver, while many compatible RunPod hosts use R570. Wan2GP uses its Triton or PyTorch fallbacks for INT8 math, H3 RMS/RoPE and VAE operations, and NVFP4. This trades some optional speed for a single image that works on both GPU types with R570. A CUDA 12.8 build of Comfy Kitchen could restore those fusions in a future image after GPU validation on both hosts.

The image also omits the larger optional native-kernel stack: FlashAttention, Nunchaku, and LightX2V.

The [GGUF wheel release](https://github.com/Square-Zero-Labs/Wan2GP-Runpod-Wheels/releases/tag/gguf-1.0.30-torch2.10.0-cu128-py311-sm86-sm120-v1)
targets this image's Python 3.11 / PyTorch 2.10 / CUDA 12.8 stack. All three
extensions include native SM86 (A40) and SM120 (RTX 5090) code, plus SM120 PTX.
Wan2GP automatically uses the installed kernels for supported GGUF operations,
including Deepy/Showrunner planning, without a backend selection or CUDA 13
upgrade. The wheel passed 18 GPU checks and a Qwen 27B Q4 Deepy request on an
A40; RTX 5090 execution testing is pending. Initially use **Speculative Decoding
Disabled**, as in the successful Deepy test; the wheel does not fix the separate
MTP model-lifetime exception.

## Image tags

- `ghcr.io/square-zero-labs/wan2gp:overhaul-docker` — modernization candidate
- `ghcr.io/square-zero-labs/wan2gp:docker` — deployment branch after acceptance
- `ghcr.io/square-zero-labs/wan2gp:sha-<commit>` — immutable rollback image

Do not promote the candidate until the A40 and RTX 5090 acceptance tests pass.

## RunPod configuration

- Container disk: 50 GB or more
- Volume disk or network volume: 75 GB or more, or use a global volume
- Volume mount: `/workspace`
- HTTP ports: `7862,8888`
- Host driver: R570 or newer. CUDA 12.8 does not require an R580 driver.

The image excludes Comfy Kitchen from upstream requirements during both build and live updates. On startup it also refilters dependency manifests saved by older image versions so a recreated pod cannot reinstall the incompatible wheel.

On an existing pod with the older image, selecting Triton under INT8 Math Kernels does not disable the separate H3 RMS/RoPE fusion. Select **Preserve Precision** under **CUDA Kernels Optimized Ops Precision (When Available)** to bypass it until the revised image is deployed.

Wan2GP listens only on `127.0.0.1:7860`. Nginx exposes it with Basic Auth on port 7862; do not expose 7860 directly.

Default login:

- Username: `admin`
- Password: `gpuPoor2025`

Set `WAN2GP_USERNAME` and `WAN2GP_PASSWORD` in the RunPod template to override both values.

Jupyter listens on port 8888. The container generates a random token unless `JUPYTER_PASSWORD` is set. Retrieve the active token from a web terminal or SSH session:

```bash
jupyter server list
```

The default Jupyter interpreter and the `Wan2GP (Python 3.11)` kernel use the same environment as Wan2GP.

## Operations

Follow the application log on any storage type. Supervisor logs to `/workspace/supervisord.log`.

```bash
tail -f /workspace/wan2gp.log
supervisorctl -c /etc/supervisor/wan2gp.conf status
```

Restart only the Wan2GP process and wait for its health check:

```bash
restart-wan2gp.sh
```

Apply a compatible upstream live update:

```bash
update-wan2gp.sh
```

The updater stashes tracked local edits, fast-forwards upstream `main`, filters image-owned and incompatible dependencies, installs source-coupled packages such as Gradio from the updated requirements, validates the frontend assets against that source, and then restarts Wan2GP. On failure it restores the previous source commit and dependency snapshot. Untracked models, outputs, and configuration are not touched. The dependency manifest stays with the checkout. Standard volumes retain both across pod recreation. Global mode starts from the image revision on a new container.

Core Torch, CUDA, Triton, ONNX, Sage, and GGUF kernel versions never change during a live update; updating those requires a new container image.

## Build

The default build pins both the `8-8-2026` SageAttention release and the
`gguf-1.0.30-torch2.10.0-cu128-py311-sm86-sm120-v1` GGUF release to their
verified SHA-256 values:

```bash
docker build \
  --platform linux/amd64 \
  --file Runpod-Docker/Dockerfile \
  --tag wan2gp:local \
  .
```

When advancing to a different wheel release, override the release tag, URLs, and
hash together. The GitHub workflow accepts an optional repository variable named
`SAGEATTENTION_WHEEL_SHA256`; otherwise it uses the verified release hash
committed in the workflow.

The GGUF defaults are in the Dockerfile: `GGUF_WHEEL_RELEASE`, `GGUF_WHEEL_URL`,
and `GGUF_WHEEL_SHA256`. The wheel is installed with `--no-deps` to preserve
the CUDA stack and retained under `/opt/wan2gp-container/gguf-wheels` for
dependency rollback. Runtime validation requires the exact CUDA 12.8 build,
including its local version suffix.

## Acceptance tests

Run these on both an A40 and RTX 5090 candidate pod:

```bash
python /opt/wan2gp-container/validate-runtime.py
python /opt/wan2gp-container/validate-gpu.py
curl -I http://127.0.0.1:7862/
curl -u admin:gpuPoor2025 -I http://127.0.0.1:7862/
jupyter server list
restart-wan2gp.sh
```

The unauthenticated request must return `401`; the authenticated request must reach Gradio. Also run one small Sage2 generation, one H3 generation with the default kernel settings, and a short FlashVSR upscale with its bundled Triton backend on each GPU before merging `overhaul-docker` into `docker`. Include an R570 RTX 5090 host in this check.

`validate-gpu.py` also imports all three GGUF native extensions and runs
Wan2GP's GGUF CUDA numerical self-test. Test a short Deepy/Showrunner planning
request with GGUF Q4 weights and Speculative Decoding Disabled on each GPU.
Confirm `[GGUF][llama.cpp CUDA] kernels available.` and an active Q4_K/Q6_K
linear fast path in `/workspace/wan2gp.log`.

## Storage modes

Keep the primary mount at `/workspace`. The default `WAN2GP_STORAGE=auto` tests permission changes on one temporary file at startup. The pod log prints the selected mode and checkout path. Set the variable explicitly if the filesystem reports unexpected permissions.

| Path or behavior | `standard` (volume disk or network volume) | `global` (global volume) |
|---|---|---|
| Application, Git, live updates | Under `/workspace` as before | Under `/opt/wan2gp-local` on the container disk |
| Default checkpoints, LoRAs, outputs | `/workspace/Wan2GP/{ckpts,loras,outputs}` | `/workspace/{ckpts,loras,outputs}` |
| Main settings | `/workspace/Wan2GP/wgp_config.json` | Local working copy backed up to `/workspace/config/wgp_config.json` |
| Other state, including queued jobs and custom files in the checkout | On the volume | Container lifetime only |

In both modes, `/opt/wan2gp-runtime` points to the active root. Use `/opt/wan2gp-runtime/Wan2GP` to access the running checkout and `/workspace/wan2gp.log` to follow logs. The Python environment and seed stay under `/opt`.

For a [RunPod global volume](https://docs.runpod.io/storage/globalvolume/overview), deploy the new image with the global volume at `/workspace`. A failed older restore under `/workspace/Wan2GP` is ignored and left intact. If that tree contains user data, copy the desired files into the global paths above before starting a new pod. If you attach both volume types, the network volume at `/workspace` uses standard mode. The optional second mount at `/workspace-global` is available for manual use.

Global mode links the three data directories from the local checkout. Use a single writer. For Hugging Face Hub 0.36.2 downloads staged and finalized on the global volume, WanGP skips the temporary permission probe and chmod. Other tools that require file locking or permission changes may still emit warnings or fail on object storage. Preload the affected weights under `/workspace/ckpts` before launch if needed. Settings are copied on change every five seconds and on graceful shutdown. Wait for the copy before terminating a pod. If an interrupted write leaves invalid JSON, startup tries `wgp_config.backup.json` in the same directory. Check `/opt/wan2gp-runtime/config-sync.log` for errors.

Run `python3 -B -m unittest discover -s Runpod-Docker` with rsync installed. On a real global volume, also verify a model download, generation, settings change, and reuse of all three on a new pod. Repeat on a standard volume with a pre-existing checkout and confirm live updates persist.

### Saving videos on global volumes

WanGP can finish encoding a video in `/tmp` and then move it to `outputs/` on another filesystem. In global mode, the container loads `global_volume/sitecustomize.py` for `wgp.py` to skip Python's filesystem metadata copy for destinations resolving under `/workspace`. File contents, including embedded media metadata, still copy normally. Standard mode keeps Python's default behavior.

If an older image reported `PermissionError` in `shutil.copystat`, check `/workspace/outputs` before regenerating. The file may already be playable even if the job failed before WanGP recorded it or added generation settings.

### Log behavior

Standard mode writes both logs directly to `/workspace` with Supervisor rotation. Global mode mirrors new bytes from the local logs every two seconds. Each mirror starts over at 50 MiB. Local rotated files stay on the container disk. Global storage writes incur request charges and visibility can lag. For immediate output or if a mirror fails, use `tail -f /opt/wan2gp-runtime/wan2gp.log` and check `/opt/wan2gp-runtime/log-sync.log`. Use one pod per log destination.

### Vast.ai

Use a writable `/workspace` and keep your existing startup command. A normal Linux filesystem selects standard mode. Set `WAN2GP_STORAGE=standard` to force that layout on a compatible mount. If using [Vast SSH or Jupyter launch mode](https://github.com/vast-ai/docs/blob/main/guides/templates/template-settings.mdx), make sure the on-start script invokes `/usr/local/bin/start-wan2gp.sh` once. Those modes replace the image startup command. Use absolute paths in custom scripts because the image working directory is now `/workspace`.
