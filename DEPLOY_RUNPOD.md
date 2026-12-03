# Deploy YOLO + DINOv3 on RunPod (GPU) and Keep the Web App on Your VPS

This guide explains how to split **`ai-marchup-v2`** so that:

- **Your VPS (CPU-only, always on)** runs the FastAPI web app (`app.py`), frontend (`web/`), login auth (`auth.py`), catalog manager (`catalog.py`), data dashboard (`dashboard.py`), mistake reports (`reports.py`), and the FAISS vector index (`gallery/`).
- **RunPod (GPU)** runs **only** the heavy deep-learning models: **Stage 1 YOLO** (`runs/sku110k_s/weights/best.pt`) and **Stage 2 DINOv3** (`runs/dinov3_ft/`).

This guide is optimized for **demo deployment right now** (fast setup, zero cold starts during live demos, easy on/off to keep costs near $0) and includes a **Production Migration section** for next month (RunPod Serverless + hardening).

---

## Table of Contents

1. [Target Architecture](#1-target-architecture)
2. [Why RunPod GPU Pod for Demo (vs. Serverless for Production)](#2-why-runpod-gpu-pod-for-demo-vs-serverless-for-production)
3. [What Stays on VPS vs. What Moves to RunPod](#3-what-stays-on-vps-vs-what-moves-to-runpod)
4. [How the Split Is Implemented in This Repo](#4-how-the-split-is-implemented-in-this-repo)
5. [Step 1 — Deploy the GPU Worker on RunPod (Demo Pod)](#5-step-1--deploy-the-gpu-worker-on-runpod-demo-pod)
6. [Step 2 — Configure and Restart Your VPS](#6-step-2--configure-and-restart-your-vps)
7. [Step 3 — End-to-End Verification Checklist](#7-step-3--end-to-end-verification-checklist)
8. [Demo-Day Workflow & Cost Control](#8-demo-day-workflow--cost-control)
9. [Troubleshooting](#9-troubleshooting)
10. [Next Month: Moving to Production (RunPod Serverless)](#10-next-month-moving-to-production-runpod-serverless)

---

## 1. Target Architecture

```text
Browser (User)
   │  HTTPS / HTTP (session cookie auth handled by VPS)
   ▼
┌──────────────────────────────────────────────────────────┐
│  VPS (CPU-only, always on, 2–4 GB RAM is enough)         │
│                                                          │
│  nginx ──► uvicorn app:app (--workers 1)                 │
│             ├── web/          (HTML/CSS/JS — unchanged)  │
│             ├── auth.py       (data/auth.db)             │
│             ├── dashboard.py  (KPIs, similarity)         │
│             ├── reports.py    (data/reports/)            │
│             ├── catalog.py    (data/single_products/)    │
│             ├── tmp/web/      (plain, annotated, crops)  │
│             └── gallery/      (FAISS CPU search < 2 ms)  │
└──────────────────────────┬───────────────────────────────┘
                           │ HTTPS + X-API-Key header
                           │ • POST /detect-and-embed (shelf photo)
                           │ • POST /embed            (catalog search / add)
                           │ • GET  /health
                           ▼
┌──────────────────────────────────────────────────────────┐
│  RunPod GPU Pod (on during demos, stopped when idle)     │
│                                                          │
│  uvicorn gpu_worker:app --host 0.0.0.0 --port 8000       │
│   ├── YOLO detector    (runs/sku110k_s/weights/best.pt)  │
│   └── DINOv3 embedder  (runs/dinov3_ft/)                 │
│       Both pinned in GPU VRAM (~1.5–2 GB total)          │
└──────────────────────────────────────────────────────────┘
```

### Why keep FAISS on the VPS?
- Your gallery currently has ~430 vectors × 768 dims (`~1.3 MB` total). Searching it with `faiss-cpu` takes **under 2 milliseconds**.
- Keeping `gallery/` and `data/single_products/` on the VPS means the **VPS remains the single source of truth** for SKUs, catalog edits, reports, dashboard KPIs, and auth.
- You do **not** have to sync catalog changes to RunPod. RunPod is completely **stateless**.
- For `/api/analyze`, the VPS sends the shelf photo to RunPod. RunPod returns **only the bounding boxes, detector confidences, and 768-d embedding vectors** (~300 KB for 100 detections). The VPS already has the original image, so it writes `plain.jpg`, `crops/`, and `annotated.jpg` locally and matches embeddings against FAISS locally.
- Zero changes are needed in `web/` (the frontend stays 100% identical).

### Expected Speedup
- **CPU-only VPS (before):** 30–90 seconds per dense shelf photo.
- **VPS + RunPod GPU (after):** ~1–2.5 seconds end-to-end (upload + ~300–800 ms GPU inference + <5 ms FAISS matching).

---

## 2. Why RunPod GPU Pod for Demo (vs. Serverless for Production)

| Criterion | RunPod **GPU Pod** (Use Now for Demo) | RunPod **Serverless** (Use Next Month for Production) |
|---|---|---|
| Setup time | ~15 minutes (no Docker build required) | ~1–2 hours (Dockerfile + registry + handler) |
| Latency during live demo | **Instant (~1s)** — models stay hot in VRAM | Cold start 5–15s if scaled to 0 (unless `min_workers=1`) |
| Idle cost | **$0/hr for GPU when Stopped** (~$0.07–$0.10/GB/mo for volume) | $0 when idle (billed strictly per active second) |
| Active cost | ~$0.20–$0.44/hr while Pod is running | ~$0.0002–$0.0005 per second of GPU compute |
| Scaling | 1 GPU instance | Auto-scales to multiple concurrent GPUs |
| Best for | Demos, testing, controlled showings | Unpredictable traffic, 24/7 production SLA |

**Demo recommendation:** Use a **RunPod GPU Pod** with a persistent **Volume Disk** (`/workspace`). Turn the Pod **On** 5 minutes before a demo and **Stop** it when done. Even if you run demos for 20 hours this month, total GPU cost is roughly **$5–$8**.

---

## 3. What Stays on VPS vs. What Moves to RunPod

| Component / Path | VPS (Web App) | RunPod (GPU Worker) | Notes |
|---|:---:|:---:|---|
| `app.py`, `auth.py`, `catalog.py`, `dashboard.py`, `reports.py`, `enroll.py` | **Yes** | No | Web API & UI |
| `web/` | **Yes** | No | Frontend HTML/CSS/JS |
| `data/single_products/`, `data/auth.db`, `data/reports/` | **Yes** | No | Persistent app state |
| `gallery/faiss.index`, `gallery/metadata.json` | **Yes** | No | Fast CPU vector search |
| `tmp/web/` | **Yes** | No | Generated locally from boxes returned by RunPod |
| `runs/sku110k_s/weights/best.pt` | **No** (can remove) | **Yes** | Stage 1 YOLO weights |
| `runs/dinov3_ft/` (`model.safetensors`, `config.json`, `preprocessor_config.json`) | **No** (can remove) | **Yes** | Stage 2 DINOv3 embedder (~327 MB) |
| `torch`, `torchvision`, `ultralytics`, `transformers`, `open-clip-torch` | **No** (optional cleanup) | **Yes** (CUDA build) | Removing these drops VPS RAM usage from ~6 GB to ~300 MB |

### Every Web App Feature After the Split

| Feature / Endpoint | Needs RunPod Online? | What Happens |
|---|:---:|---|
| Login / Logout (`auth.py`) | No | Runs 100% on VPS |
| Dashboard (`dashboard.html`, `/api/dashboard/*`) | No | Reads local `data/` and `gallery/` on VPS |
| Browse / Rename / Delete SKUs & Reports | No | Runs 100% on VPS (FAISS updated locally) |
| **Analyze shelf photo** (`POST /api/analyze`) | **Yes** | VPS → RunPod `/detect-and-embed` → VPS writes crops/annotated + FAISS match |
| **Catalog "Find by photo"** (`POST /api/catalog/search-image`) | **Yes** | VPS → RunPod `/embed` → VPS FAISS search |
| **Catalog "Add SKU images"** (`POST /api/catalog/skus/.../images`) | **Yes** | VPS saves image → RunPod `/embed` → VPS appends vector to `faiss.index` |

> If the RunPod Pod is **stopped** between demos, your VPS web app **still starts and stays online** (login, dashboard, catalog browsing, and reports all work). Only the 3 GPU-backed actions return a clean HTTP `503` ("GPU worker is offline").

---

## 4. How the Split Is Implemented in This Repo

All required files are already implemented in the repository:

| File | Runs On | Purpose |
|---|---|---|
| `gpu_worker.py` | **RunPod** | Stateless FastAPI GPU service (`/health`, `/detect-and-embed`, `/embed`) running YOLO (`imgsz=1024, conf=0.45, iou=0.5, max_det=700, pad=0.05`) + DINOv3 (`224×640` canvas, `batch_size=32`) with `X-API-Key` auth. |
| `requirements-gpu.txt` | **RunPod** | Lean GPU worker packages (preserves the RunPod container's CUDA `torch`/`torchvision`). |
| `remote_gpu.py` | **VPS** | Lightweight `httpx` client (`RemoteGpuClient` / `RemoteGpuError`) — zero PyTorch imports. |
| `requirements-vps.txt` | **VPS** | Lean CPU-only web app packages (`fastapi`, `uvicorn`, `httpx`, `faiss-cpu`, `numpy`, `scipy`, `opencv-python-headless`, `Pillow`). **No PyTorch, Ultralytics, Transformers, or OpenCLIP.** |
| `requirements.txt` | **Local PC** | Full local dev + training environment (local inference still works whenever `GPU_WORKER_URL` is unset). |
| `pipeline.py` | **VPS / Local** | Automatically switches to remote GPU mode when `GPU_WORKER_URL` is set; loads only FAISS + metadata on VPS startup (does not fail if RunPod is stopped). |
| `app.py`, `catalog.py` | **VPS** | Returns clean HTTP `503` when RunPod is offline; exposes `GET /api/health?check_gpu=true` to verify both VPS and RunPod compatibility. |

---

## 5. Step 1 — Deploy the GPU Worker on RunPod (Demo Pod)

### 5.1 Create a RunPod Account & Add Demo Credit
1. Sign up at [https://www.runpod.io](https://www.runpod.io).
2. Add **$10–$20** credit under **Billing** (enough for dozens of demo hours).
3. Add your SSH public key under **Settings → SSH Public Keys** (makes uploading weights and SSHing much easier).

### 5.2 Pick a GPU for the Demo
YOLO + DINOv3 ViT-B/16 only uses **~1.5–2 GB of VRAM**, so you do **not** need an expensive A100/H100.

Good cheap choices on RunPod **Community Cloud** or **Secure Cloud**:
- **RTX A4000 (16 GB)** or **RTX 4000 Ada (20 GB)** — ~$0.17–$0.26/hr
- **L4 (24 GB)** or **RTX 3090 (24 GB)** — ~$0.22–$0.44/hr
- **RTX A5000 (24 GB)** — ~$0.22–$0.32/hr

Pick whichever is cheapest and available in a region close to your VPS (e.g., **EU** if your VPS is in Europe, **US** if your VPS is in the US) to minimize image upload latency.

### 5.3 Configure & Deploy the Pod
1. Go to **Pods → + Deploy**.
2. Select your GPU (e.g., RTX 4000 Ada / L4 / RTX A4000).
3. **Template:** Select an official **RunPod PyTorch** template (e.g., `RunPod PyTorch 2.4` with CUDA 12.x and Python 3.10/3.11).
4. Click **Edit Template** (Customize Deployment) and set:
   - **Container Disk:** `20 GB`
   - **Volume Disk (`/workspace`):** `20 GB` — **critical!** Everything inside `/workspace` survives when you Stop and Start the Pod between demos.
   - **Expose HTTP Ports:** `8000` (keep `8888` if you want Jupyter, or remove it).
   - **Environment Variables:**
     - `GPU_API_KEY` = generate a strong random secret (e.g. run `openssl rand -hex 32` locally and paste it here).
     - `YOLO_WEIGHTS` = `/workspace/models/best.pt`
     - `EMBEDDER_MODEL` = `/workspace/models/dinov3_ft`
     - `EMBEDDER_MODEL_ID` = `runs/dinov3_ft`
5. Click **Deploy On-Demand**.
6. Wait ~1–2 minutes until the Pod status is **Running**.

### 5.4 Upload Your Models and `gpu_worker.py` to `/workspace`

Click **Connect** on your Pod to get its SSH command (or open the Web Terminal).

Create the workspace folders on the Pod:

```bash
mkdir -p /workspace/worker /workspace/models/dinov3_ft
```

From your **PC** (or from your **VPS**, which already has the real weights!), copy the files to `/workspace`:

```bash
# Replace PORT and IP/HOST with the SSH details from RunPod's "Connect" modal
# 1) Copy YOLO weights
scp -P <SSH_PORT> runs/sku110k_s/weights/best.pt root@<POD_IP>:/workspace/models/best.pt

# 2) Copy fine-tuned DINOv3 folder (model.safetensors ~327 MB + config.json + preprocessor_config.json)
scp -P <SSH_PORT> -r runs/dinov3_ft/* root@<POD_IP>:/workspace/models/dinov3_ft/

# 3) Copy gpu_worker.py and requirements-gpu.txt
scp -P <SSH_PORT> gpu_worker.py requirements-gpu.txt root@<POD_IP>:/workspace/worker/
```

Verify the weights on the Pod (make sure `model.safetensors` is **~327 MB**, NOT a 130-byte Git LFS pointer!):

```bash
ls -lh /workspace/models/best.pt /workspace/models/dinov3_ft/model.safetensors
```

Expected:
- `best.pt`: ~18–25 MB
- `model.safetensors`: ~327 MB

### 5.5 Install Dependencies Inside `/workspace` (So They Persist Across Restarts)

On the RunPod terminal, install Python packages into a virtualenv on `/workspace` that inherits the container's CUDA PyTorch (`--system-site-packages`):

```bash
cd /workspace/worker
python3 -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip install --no-cache-dir -r requirements-gpu.txt
```

Confirm CUDA is visible and versions match:

```bash
python -c "import torch, torchvision, ultralytics, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You must see `cuda: True` and your GPU name.

### 5.6 Create a Startup Script & Run the Worker

Create `/workspace/start_worker.sh` so restarting after a Pod stop/start is one command (or automatic):

```bash
cat <<'EOF' > /workspace/start_worker.sh
#!/usr/bin/env bash
set -e
source /workspace/venv/bin/activate
cd /workspace/worker
exec uvicorn gpu_worker:app --host 0.0.0.0 --port 8000 --workers 1
EOF
chmod +x /workspace/start_worker.sh
```

Start it inside `tmux` (or `nohup`) so it stays running after you close SSH:

```bash
apt-get update && apt-get install -y tmux   # if tmux isn't installed
tmux new -d -s gpu '/workspace/start_worker.sh 2>&1 | tee /workspace/worker.log'
```

Watch the logs until you see `Warmup complete`:

```bash
tail -f /workspace/worker.log
```

> **Tip (Auto-start on Pod Resume):** In your Pod's **Edit Template → Container Start Command**, you can set:
> `bash -c "/workspace/start_worker.sh"`
> Then whenever you click **Start** on RunPod before a demo, the GPU worker boots automatically in ~15 seconds without you even needing to SSH in!

### 5.7 Find Your RunPod HTTPS Endpoint URL

In RunPod's Pod dashboard, click **Connect → HTTP Service [Port 8000]**.
Your URL will look like:

```text
https://<POD_ID>-8000.proxy.runpod.net
```

### 5.8 Test the RunPod Worker from Your VPS

SSH into your **VPS** and run:

```bash
export GPU_WORKER_URL="https://<POD_ID>-8000.proxy.runpod.net"
export GPU_API_KEY="YOUR_SECRET_KEY"

# 1) Health check (no auth needed)
curl -s "$GPU_WORKER_URL/health"
# Expected: {"status":"ok","device":"cuda","gpu":"NVIDIA ...","model_id":"runs/dinov3_ft","canvas":{"width":224,"height":640}}

# 2) Verify auth rejects requests without key (must return 401)
curl -s -o /dev/null -w "%{http_code}\n" -X POST "$GPU_WORKER_URL/embed"

# 3) Test embedding with a real SKU photo from your VPS
curl -s -H "X-API-Key: $GPU_API_KEY" \
  -F "files=@/home/shelf/ai-marchup-v2/data/single_products/bottle/$(ls /home/shelf/ai-marchup-v2/data/single_products/bottle | head -n1)/$(ls /home/shelf/ai-marchup-v2/data/single_products/bottle/$(ls /home/shelf/ai-marchup-v2/data/single_products/bottle | head -n1) | head -n1)" \
  "$GPU_WORKER_URL/embed" | head -c 300
echo ""
```

You should see JSON with `"count": 1`, `"embedding_dim": 768`, and `"embed_ms"` under ~50 ms!

---

## 6. Step 2 — Configure and Restart Your VPS

### 6.1 Pull the Latest Code & Install `requirements-vps.txt`

SSH into your VPS:

```bash
cd /home/shelf/ai-marchup-v2
git pull
```

**Recommended (clean, tiny VPS virtualenv — no PyTorch, ~300 MB RAM):**

```bash
rm -rf .venv
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -r requirements-vps.txt
```

*(Quick alternative if you want to keep your existing `.venv`: just run `source .venv/bin/activate && pip install httpx`.)*

Once running in remote mode, you can also delete `runs/sku110k_s/weights/best.pt` and `runs/dinov3_ft/` from the VPS disk to free space.

### 6.2 Update `/etc/systemd/system/shelf.service`

Edit the systemd unit on your VPS:

```bash
sudo nano /etc/systemd/system/shelf.service
```

Add `GPU_WORKER_URL` and `GPU_API_KEY` (and note you can reduce `MemoryMax` since models are no longer in VPS RAM):

```ini
[Unit]
Description=Shelf product recognition web app (RunPod GPU backend)
After=network.target

[Service]
User=shelf
Group=shelf
WorkingDirectory=/home/shelf/ai-marchup-v2
Environment=PATH=/home/shelf/ai-marchup-v2/.venv/bin
Environment=GPU_WORKER_URL=https://<POD_ID>-8000.proxy.runpod.net
Environment=GPU_API_KEY=YOUR_SECRET_KEY
ExecStart=/home/shelf/ai-marchup-v2/.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
Restart=on-failure
RestartSec=5
TimeoutStartSec=30
MemoryMax=2G

[Install]
WantedBy=multi-user.target
```

> **Keep `--workers 1`!** Even though models are offloaded to RunPod, `ShelfPipeline` keeps the FAISS index in process memory and updates it live when you add/delete/rename SKUs in `catalog.html`. Multiple workers would cause their in-memory FAISS copies to drift out of sync.

Protect the unit file so other local users cannot read `GPU_API_KEY`:

```bash
sudo chmod 600 /etc/systemd/system/shelf.service
sudo systemctl daemon-reload
sudo systemctl restart shelf
sudo journalctl -u shelf -f
```

Startup on the VPS should now take **~1–2 seconds** instead of 1–3 minutes!

### 6.3 Check nginx Settings

Your existing `/etc/nginx/sites-available/shelf` from `DEPLOY.md` already works as-is. Keep:
- `client_max_body_size 25M;`
- `proxy_read_timeout 120s;` (plenty for GPU responses, even with large shelf photos)

---

## 7. Step 3 — End-to-End Verification Checklist

First check the VPS + RunPod health endpoint (after logging in, or from your VPS):

```bash
curl -s "http://127.0.0.1:8000/api/health?check_gpu=true"
```

Open your VPS URL in a browser and verify all flows:

1. **Login** (`https://YOUR_VPS/login.html`) — signs in via VPS SQLite auth (`auth.py`).
2. **Shelf Recognition** (`https://YOUR_VPS/`) — upload a dense shelf photo.
   - Should finish in **~1–3 seconds** (down from 30–90s).
   - Check the returned timings: `detect` + `recognize` should be under ~1–2 seconds.
   - Verify boxes, SKU cards, facing counts, and crop thumbnails all render.
3. **Catalog — Find by photo** (`https://YOUR_VPS/catalog.html`) — upload a product photo; verify visual search returns ranked SKUs quickly.
4. **Catalog — Add SKU photo** — add a test photo to a SKU; confirm it saves to `data/single_products/` on the VPS and updates `gallery/faiss.index` + `gallery/metadata.json` (`"indexed": true`).
5. **Data Dashboard & Mistake Reports** (`https://YOUR_VPS/dashboard.html`) — confirm KPIs, similarity matrix, and reporting a crop/shelf all work normally.
6. **Offline GPU Test** — temporarily stop the RunPod Pod, then:
   - Refresh `dashboard.html` and `catalog.html` → **still works!**
   - Try uploading a shelf photo → returns a clean **503** error message (VPS does **not** crash).

---

## 8. Demo-Day Workflow & Cost Control

### Before a Demo (5 minutes prior)
1. Open RunPod → **Pods** → click **Start** on your GPU Pod.
2. Wait ~30–60 seconds (if you set the Container Start Command, `gpu_worker.py` starts and warms up automatically; otherwise SSH in and run `/workspace/start_worker.sh`).
3. Verify from your VPS (or browser):
   ```bash
   curl -s https://<POD_ID>-8000.proxy.runpod.net/health
   ```
   Wait until `"status": "ok"`.
4. Run one test shelf photo on your VPS to confirm end-to-end speed.

### After the Demo
1. Open RunPod → **Pods** → click **Stop** (NOT **Terminate**!).
   - **Stop** = GPU billing drops to **$0/hr**; your `/workspace` disk and Pod ID stay intact.
   - **Terminate** = permanently deletes the Pod and its Pod ID.
2. If you ever do terminate and create a new Pod, just update `GPU_WORKER_URL` in `/etc/systemd/system/shelf.service` and run `sudo systemctl daemon-reload && sudo systemctl restart shelf`.

### Rough Demo Cost Estimate
- 20 GB Volume Disk: **~$2.00 / month**
- RTX A4000 / L4 GPU at ~$0.25/hr × 20 demo hours: **~$5.00 / month**
- Cheap CPU VPS (2–4 GB RAM): **~$5–$10 / month**
- **Total demo cost: ~$12–$17 / month**

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| VPS returns `503 GPU worker unavailable` | RunPod Pod is stopped, still booting, or `gpu_worker.py` isn't running | Check RunPod Pod status, check `/workspace/worker.log`, test `curl $GPU_WORKER_URL/health` |
| RunPod returns `401 Unauthorized` | `GPU_API_KEY` mismatch between VPS `shelf.service` and RunPod env vars | Verify both match exactly, then restart the service |
| RunPod returns `502 Bad Gateway` | `uvicorn` is not listening on `0.0.0.0:8000` (e.g., bound to `127.0.0.1` or crashed) | Run with `--host 0.0.0.0 --port 8000` and inspect `/workspace/worker.log` |
| `SafetensorError: header too large` on RunPod | `model.safetensors` is a ~130-byte Git LFS pointer instead of the 327 MB weights | Re-copy the real 327 MB file via `scp` or run `git lfs pull` |
| `Gallery index does not match this embedder` | `EMBEDDER_MODEL_ID` on RunPod doesn't match `"model"` in `gallery/metadata.json` (`"runs/dinov3_ft"`) | Set `EMBEDDER_MODEL_ID=runs/dinov3_ft` on RunPod |
| `torch.cuda.is_available()` is `False` on RunPod | `pip install` overwrote the container's CUDA PyTorch with CPU PyTorch | Recreate `/workspace/venv` using `--system-site-packages` and do not put `torch`/`torchvision` in `requirements-gpu.txt` |
| `ModuleNotFoundError: No module named 'torch'` on VPS | Uninstalled `torch` on VPS while `pipeline.py`/`recognize.py`/`embed_gallery.py` still have top-level `import torch` | Move `torch`/`open_clip`/`ultralytics` imports inside local-only functions, or keep existing venv for the demo |
| Slow upload (> 5s) before GPU runs | VPS and RunPod are on different continents, or raw 15 MB phone photo uploaded uncompressed | Pick a RunPod region near your VPS (e.g. EU-RO / EU-CZ / EU-SE for EU VPS) |
| Pod URL changed after recreating Pod | Terminating a Pod assigns a new `<POD_ID>` | Update `GPU_WORKER_URL` in `shelf.service`, then `daemon-reload` + `restart shelf` |

---

## 10. Next Month: Moving to Production (RunPod Serverless)

When you move from demos to **production next month**, you do **not** want to manually start/stop a Pod or rely on a single GPU instance. Switch the GPU backend from a **RunPod Pod** to **RunPod Serverless**.

### What Changes (and What Stays the Same)
- **VPS web app, frontend, FAISS gallery, auth, catalog, dashboard, reports:** **No architectural change.**
- **Only two things change:**
  1. **Package the GPU worker as a Docker image** with a RunPod Serverless handler (`rp_handler.py`) instead of a manually started Pod.
  2. **Swap `RemoteGpuClient` on the VPS** to call RunPod Serverless (`POST https://api.runpod.ai/v2/<ENDPOINT_ID>/runsync` with `Authorization: Bearer <RUNPOD_API_KEY>`).

### Serverless Architecture Sketch

1. **`Dockerfile.gpu`** (base image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`):
   - Installs `requirements-gpu.txt` + `runpod` SDK.
   - Either bakes `best.pt` + `runs/dinov3_ft/` into the image (fastest boot with RunPod **FlashBoot**) or mounts them from a **RunPod Network Volume** (easier model updates without rebuilding the image).
2. **`rp_handler.py`**:
   - Loads `GpuEngine()` once at container startup (outside the handler function).
   - Routes `job["input"]["task"]` (`"detect_and_embed"` vs `"embed"`) using base64-encoded image payloads (or presigned S3/R2 URLs if images exceed RunPod's payload limit).
   - Starts with `runpod.serverless.start({"handler": handler})`.
3. **RunPod Serverless Endpoint settings:**
   - **Active Workers (`min_workers`):** `0` for lowest cost (pay only per request, ~5–10s cold start with FlashBoot) or `1` for guaranteed sub-second production latency.
   - **Max Workers:** e.g. `3–5` for concurrent shelf uploads.
   - **Idle Timeout:** `5–15 seconds`.

### Production Hardening Checklist (Next Month)

- [ ] **Change default login credentials** (`ramy` / `r`) in `auth.py` using `python auth.py update-user ramy --username ... --password ...`.
- [ ] **Enable HTTPS on the VPS** with Let's Encrypt (`certbot --nginx -d yourdomain.com`).
- [ ] **Check detector license:** Ultralytics YOLO is **AGPL-3.0** unless you buy a commercial license. As noted in `README.md`, consider migrating Stage 1 to a permissively licensed detector (e.g., **RT-DETR**, Apache-2.0) before commercial production.
- [ ] **Automated backups on VPS** for `data/single_products/`, `data/auth.db`, `data/reports/`, and `gallery/` (e.g., daily sync to S3 / Cloudflare R2 / Backblaze B2).
- [ ] **Retries & timeouts** in `RemoteGpuClient` (handle transient 502/504 or Serverless cold-start waits gracefully).
- [ ] **Concurrency & persistence:** If you scale the VPS beyond 1 worker later, move gallery state / locking out of single-process memory (e.g., SQLite/Postgres + reloadable index or a dedicated vector DB like Qdrant/pgvector).
- [ ] **Monitoring & spend caps:** Set a monthly spending alert/limit in RunPod Billing and log GPU latency + failure rates on the VPS.
