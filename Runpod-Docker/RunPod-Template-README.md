# Wan2GP - AI Image and Video Generation Template

#### Last Updated on 12/15/2026 to WanGP v21.33 This ain't Real?

### _This version targets both A40 and RTX 5090 GPUs_

- Python 3.11, PyTorch 2.10, and CUDA 12.8 are installed in the container.
- The prebuilt SageAttention 2.2 wheel includes the native targets needed by both GPUs.
- Comfy Kitchen's prebuilt CUDA 13 wheel is excluded so the template also works on R570 hosts. Wan2GP uses Triton or PyTorch for those optional kernels.

## What is Wan2GP?

WAN2GP (aka "Wan for the GPU Poor") is a free, open-source tool that lets you generate videos using advanced AI models—even on modest GPUs.

## What This Template Provides

This template uses a lean RunPod Ubuntu 24.04 service base with a pinned CUDA 12.8 / PyTorch 2.10 environment. It gives you a fully configured environment with:

- ✅ **Wan2GP Application** - Ready to use on port 7862 (password protected)
- ✅ **Jupyter Lab** - Development environment on port 8888
- ✅ **All Dependencies** - PyTorch, Triton, FFmpeg, ONNX Runtime GPU, SageAttention, and required python libraries pre-installed
- ✅ **Storage** - Your models and outputs saved to `/workspace`

## Quick Start

### 1. Launch Your Pod/Selecting GPU

- **NVIDIA Driver**: Select a machine with an **R570 or newer** NVIDIA driver. CUDA 12.8 is supplied by the container, so the host does not need a separate CUDA 12.8 toolkit.
- **Supported GPUs**: A40 and RTX 5090

Mount your volume at `/workspace`. The template automatically selects storage mode and prints it in the pod logs. To override detection, set `WAN2GP_STORAGE` in the template environment.

- **Volume disk or network volume** (`standard`) keeps the existing checkout and data in `/workspace/Wan2GP`.
- **Global volume** (`global`) keeps checkpoints, LoRAs, outputs and main settings in `/workspace/ckpts`, `/workspace/loras`, `/workspace/outputs` and `/workspace/config`. The checkout, queued jobs and live updates stay on the container disk. Allow five seconds for settings to sync before stopping. Use one writer per volume.

Use `/opt/wan2gp-runtime/Wan2GP` for the active application directory in either mode, including in tutorials that refer to `/workspace/Wan2GP`.

### 2. Wait for Startup (Important!)

- ⏱️ **The application takes a few minutes to fully start**

### 3. Access Your Applications

#### Wan2GP Interface

1. Wait for startup to complete
2. Connect to port **7862** (authenticated proxy)
3. **Login when prompted:**
   - Username: `admin`
   - Password: `gpuPoor2025`
4. Start generating videos! Note that on the first run of a model (when you hit "generate"), the model is downloaded which can take a few additional minutes.

#### Custom Authentication (Optional)

To use your own login credentials, set environment variables in the template:

```
WAN2GP_USERNAME=your_username
WAN2GP_PASSWORD=your_secure_password
```

#### Jupyter Lab (Optional)

1. Connect to port **8888**
2. Get the access token: Connect via SSH or the web terminal and run:
   ```bash
   jupyter server list
   ```

## Troubleshooting

### Can't Login

- Try the default credentials: `admin` / `gpuPoor2025`
- Check if you set custom `WAN2GP_PASSWORD` environment variable
- Wait 30 seconds after pod start for nginx to initialize

### Check logs for issues

On global volumes, both `/workspace/wan2gp.log` and `/workspace/supervisord.log` update in batches about every two seconds. For immediate output, use `tail -f /opt/wan2gp-runtime/wan2gp.log`.

```bash
# Check if services are running
tail -f /workspace/wan2gp.log
```

### Quick Restart Command

- Restart the Wan2GP app without updating code/dependencies:
  - `restart-wan2gp.sh`

### Out of Space?

- Check available space on the volume and container disk
- Clean up old outputs in `/opt/wan2gp-runtime/Wan2GP/outputs`
- Remove unused models from `/opt/wan2gp-runtime/Wan2GP/ckpts`
- Remove old rotated logs only after checking which files are active.

### Running on RTX 5090

SageAttention 2.2 is installed from a wheel built for the PyTorch 2.10 / CUDA 12.8 stack with RTX 5090 / Blackwell support. FlashVSR uses its bundled Triton sparse-attention backend. If an attention mode fails on a specific model, switch to Scale Dot Product Attention.

1. Open the Wan2GP UI and go to the Configuration tab.
2. Find the Attention Type setting.
3. From its dropdown menu, choose Scale Dot Product Attention.
4. Click Apply Changes at the bottom.

## ⚠️ Advanced: Live-Updating the Application ⚠️

If you want to update the Wan2GP application to the latest version of Wan2GP without waiting for a new version of the template, you can use the built-in update script.

> 🛑 **DANGER: This is an advanced feature and can break your pod.**
>
> - **Untested Code:** You are pulling the latest code from the Wan2GP repository, which has not been tested in this specific environment. It may have new dependencies or bugs that cause the application to fail.
> - **Restarting Pod:** Standard mode retains live updates on the volume. In global mode a new container starts with the image version. Core CUDA, PyTorch, Triton, ONNX, and attention packages remain pinned to the container image.

To run the live update:

1.  Connect to your pod using the web terminal or SSH.
2.  Run the following command:
    ```bash
    update-wan2gp.sh
    ```
3.  The script will stop the application, download the latest code, update compatible dependencies, validate the result, and restart the service. If validation fails, it restores the previous version.
4.  You can monitor the progress in the terminal and check the application log once it's complete: `tail -f /workspace/wan2gp.log`

## Walkthroughs and Tutorials

See [Fuzz Puppy on YouTube](https://www.youtube.com/@fuzz_puppy)

---

**You can review the complete code for this template at [Template Code](https://github.com/Square-Zero-Labs/Wan2GP/tree/docker). No hidden Dockerfiles!**

---

**🎬 Go forth and create amazing videos. Just wait for startup and connect to port 7862!**
