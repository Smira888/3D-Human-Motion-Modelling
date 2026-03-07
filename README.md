# MotionPlex — Complete Step-by-Step Guide

> **Last updated:** February 2026  
> End-to-end guide: hardware setup → data → preprocessing → training → evaluation → API → Unity.  
> Includes estimated runtimes for **NVIDIA RTX 4050 (local)** and **2× NVIDIA H100 80 GB (cloud)**.

---

## Table of Contents

1. [Compute Recommendations](#1-compute-recommendations)
2. [Environment Setup](#2-environment-setup)
3. [External Data Downloads](#3-external-data-downloads)
4. [Dataset Preprocessing](#4-dataset-preprocessing)
5. [SPS Anchor Pre-computation](#5-sps-anchor-pre-computation)
6. [CSPR (CLIP) Pre-training](#6-cspr-clip-pre-training)
7. [Training MotionPlex](#7-training-motionplex)
8. [Running Ablations](#8-running-ablations)
9. [Evaluation](#9-evaluation)
10. [Inference via REST API](#10-inference-via-rest-api)
11. [Visualisation & BVH Export](#11-visualisation--bvh-export)
12. [Unity Integration](#12-unity-integration)
13. [Running Tests](#13-running-tests)
14. [Full Runtime Reference Table](#14-full-runtime-reference-table)

---

## 1. Compute Recommendations

### Your Hardware

| Device | Role | VRAM | Notes |
|--------|------|------|-------|
| **RTX 4050 (local)** | Development / quick experiments | 6 GB | Laptop GPU; AMP mandatory; `batch_size ≤ 8` |
| **2× H100 80 GB (cloud)** | Full training / ablations | 80 GB each | DDP via `torchrun`; 160 GB total VRAM |

> [!IMPORTANT]
> The RTX 4050 has **6 GB VRAM**. To run any forward/backward pass you **must** use:  
> - `training.amp: true` (already on by default)  
> - `model.K_layers: 4` (half the default 8)  
> - `data.batch_size: 8` or lower  
> The H100 can run the full config with no changes.

### Cloud Options (if you don't own H100s)

| Provider | Instance | GPUs | Cost ~/ hr |
|----------|----------|------|------------|
| AWS | `p4d.24xlarge` | 8× A100 40 GB | $32 |
| AWS | `p5.48xlarge` | 8× H100 80 GB | $100 |
| Lambda Labs | 2× H100 80 GB | 2× H100 | ~$6.50 |
| RunPod | 2× H100 SXM5 | 2× H100 | ~$7.00 |
| Google Cloud | `a3-highgpu-2g` | 2× H100 | ~$10 |

> **Recommendation:** Lambda Labs or RunPod for 2× H100 gives the best value. Reserve instances to save ~30%.

---

## 2. Environment Setup

### Step 2.1 — Create conda environment

```bash
conda create -n motionplex python=3.10 -y
conda activate motionplex
```

**Estimated time:** ~1 min

### Step 2.2 — Install PyTorch

```bash
# Check your CUDA version first:
nvidia-smi | head -1

# CUDA 12.1 (H100 and modern RTX 40-series):
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

# CUDA 11.8 (older drivers):
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
```

**Estimated time:** ~3–5 min (download ~2.5 GB)

### Step 2.3 — Install project dependencies

```bash
cd /home/archisman/Documents/human_motion_modelling/motionplex
pip install -r requirements.txt
pip install -e .
```

**Estimated time:** ~5–8 min

### Step 2.4 — Verify

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import motionplex; print('OK')"
```

### Step 2.5 — (Optional) Weights & Biases

```bash
pip install wandb && wandb login
```

### ⏱️ Total estimated time (Step 2): ~10–15 min on any hardware

---

## 3. External Data Downloads

### 3.1 AMASS (~60 GB starter subset)

1. Register at **https://amass.is.tue.mpg.de**
2. Log in → **Downloads** → download these sub-datasets:

| Sub-dataset | Size |
|-------------|------|
| CMU | 7.5 GB |
| MPI_Limits | 4.5 GB |
| TotalCapture | 14 GB |
| Eyes_Japan_Dataset | 17 GB |
| EKUT | 5.5 GB |

3. Extract:

```bash
mkdir -p /data/amass
for f in CMU.tar.bz2 MPI_Limits.tar.bz2 TotalCapture.tar.bz2 Eyes_Japan_Dataset.tar.bz2 EKUT.tar.bz2; do
    tar -xjf "$f" -C /data/amass/
done
```

| Connection | ~60 GB download time |
|------------|---------------------|
| 100 Mbps | ~80 min |
| 1 Gbps | ~8 min |
| H100 cloud (10 Gbps) | < 1 min |

### 3.2 Human3.6M preprocessed annotations (~500 MB)

```bash
mkdir -p /data/h36m
wget https://github.com/nkolot/SPIN/raw/master/dataset/h36m_train.npz -P /data/h36m/
wget https://github.com/nkolot/SPIN/raw/master/dataset/h36m_valid_protocol2.npz -P /data/h36m/
```

**Estimated time:** < 5 min

> Full images (32 GB) only required for image-based PE/MR tasks.  
> For motion-only training, only the `.npz` annotation files are needed.

### 3.3 SMPL Body Model (~150 MB)

1. Register at **https://smpl.is.tue.mpg.de**
2. Download **SMPL for Python v1.1.0**
3. Extract and place:

```bash
mkdir -p /data/smpl_models
cp smpl/models/SMPL_NEUTRAL.pkl /data/smpl_models/
cp smpl/models/SMPL_MALE.pkl    /data/smpl_models/
cp smpl/models/SMPL_FEMALE.pkl  /data/smpl_models/
```

**Estimated time:** < 2 min

### 3.4 CLIP Weights (auto-download)

No manual step needed — downloaded automatically on first CSPR run (~350 MB).

### 3.5 Update your config

Edit `configs/base.yaml`:

```yaml
paths:
  data_root: /data/          # <-- set this to your actual data path
  checkpoint_dir: checkpoints/
  output_dir: outputs/
```

---

## 4. Dataset Preprocessing

### Step 4.1 — Preprocess AMASS

```bash
python scripts/preprocess_datasets.py \
    --amass_root /data/amass \
    --out_root   data/processed/amass \
    --fps 30
```

| Hardware | Estimated time |
|----------|---------------|
| RTX 4050 (local, CPU-bound) | **40–60 min** |
| H100 cloud server (32-core CPU) | **10–20 min** |

Output: `data/processed/amass/**/*.pt` (one `.pt` per original `.npz`)

### Step 4.2 — Preprocess Human3.6M

```bash
python scripts/preprocess_datasets.py \
    --h36m_root /data/h36m \
    --out_root  data/processed/h36m
```

| Hardware | Estimated time |
|----------|---------------|
| Any | **3–5 min** |

Output: `data/processed/h36m/annotations.json`

---

## 5. SPS Anchor Pre-computation

Selects 800 maximally diverse motion anchors from AMASS (Algorithm 1).

```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch, glob
from src.sampling.sps import load_or_compute_sps

files = sorted(glob.glob('data/processed/amass/**/*.pt', recursive=True))[:5000]
seqs  = []
for f in files:
    d = torch.load(f)
    p = d['pose'].view(-1, 24, 3)
    if p.shape[0] >= 16:
        seqs.append(p[:16])

anchor_idx, anchor_data = load_or_compute_sps(
    seqs, K=800, cache_path='data/sps_anchors.pkl'
)
print(f'Done. {len(anchor_idx)} anchors saved.')
"
```

| Hardware | Estimated time (K=800, 5000 seqs) |
|----------|----------------------------------|
| RTX 4050 (6 GB, CPU fallback) | **90–150 min** |
| 2× H100 (vectorised, CUDA) | **20–35 min** |

Output: `data/sps_anchors.pkl` — cached, instant on subsequent runs.

> [!TIP]
> Use `K=100` for quick experiments on the RTX 4050:  
> `... load_or_compute_sps(seqs, K=100, cache_path='data/sps_anchors_quick.pkl')`

---

## 6. CSPR (CLIP) Pre-training

Trains the motion encoder to align with text descriptions (optional — skip to use geometry-only retrieval).

```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch
from omegaconf import OmegaConf
from src.data.unified_dataset import MotionDataModule
from src.innovations.cspr import MotionCLIPEncoder

cfg = OmegaConf.load('configs/base.yaml')
dm  = MotionDataModule(cfg)
loader = dm.build_train_loader()

enc = MotionCLIPEncoder(J=cfg.data.J, C=cfg.data.C, clip_dim=512).cuda()
opt = torch.optim.Adam(enc.parameters(), lr=1e-4)
# ... training loop (see cspr.py for CSPRTrainer)
torch.save(enc.state_dict(), 'checkpoints/motion_clip_encoder.pt')
print('CSPR done.')
"
```

| Hardware | Estimated time (50 epochs) |
|----------|---------------------------|
| RTX 4050 (batch_size=8) | **8–12 hours** |
| 2× H100 (batch_size=256) | **45–75 min** |

> Skip CSPR entirely by setting `innovations.cspr.enabled: false` in your config. Saves significant time.

---

## 7. Training MotionPlex

### Quick smoke test (any hardware, no real data)

```bash
python scripts/train.py \
    --config configs/base.yaml \
    training.epochs=2 \
    model.K_layers=2 \
    model.H=32 \
    model.n_anchors=10 \
    data.batch_size=4 \
    innovations.cspr.enabled=false \
    innovations.masb.enabled=false \
    innovations.htp.enabled=false
```

| Hardware | Estimated time (2 epochs) |
|----------|--------------------------|
| RTX 4050 | **3–5 min** |
| H100 | **< 1 min** |

---

### Full single-GPU training on RTX 4050 (local dev)

> [!WARNING]
> The RTX 4050 has only 6 GB VRAM. Use these reduced settings or you will run out of memory.

```bash
python scripts/train.py \
    --config configs/base.yaml \
    model.K_layers=4 \
    model.H=64 \
    model.n_anchors=200 \
    data.batch_size=8 \
    training.epochs=120 \
    training.amp=true \
    innovations.htp.enabled=false \
    innovations.cspr.enabled=false
```

| Metric | RTX 4050 estimate |
|--------|------------------|
| VRAM usage | ~4.5–5.5 GB |
| Time per epoch | ~35–50 min |
| **Total (120 epochs)** | **~70–100 hours** |

> [!CAUTION]
> Training 120 epochs on an RTX 4050 will take 3–4 days. Consider training to 30 epochs locally (for prototyping), then finishing on H100s.

---

### Full DDP training on 2× H100 (recommended)

**This requires `torchrun` (included with PyTorch ≥ 1.10).**

```bash
# Activate your environment first
conda activate motionplex
cd /home/archisman/Documents/human_motion_modelling/motionplex

# Launch with 2 GPUs — torchrun auto-sets LOCAL_RANK, WORLD_SIZE, MASTER_ADDR
torchrun --nproc_per_node=2 \
    --master_port=29500 \
    scripts/train.py \
    --config configs/experiment/full_motionplex.yaml
```

**What happens:**
- Each H100 receives half the global batch (`batch_size=64` → 32 per GPU)
- Gradients are all-reduced across both GPUs via NCCL over NVLink
- Checkpoints are saved only by rank 0 (GPU 0)
- Validation metrics are averaged across both GPUs

| Metric | 2× H100 80 GB |
|--------|--------------|
| VRAM per GPU | ~22–35 GB |
| Time per epoch | **~4–6 min** |
| **Total (120 epochs)** | **~8–12 hours** |

> [!TIP]
> Run in the background with logging:
> ```bash
> mkdir -p logs
> nohup torchrun --nproc_per_node=2 --master_port=29500 scripts/train.py \
>     --config configs/experiment/full_motionplex.yaml \
>     > logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
> echo "Training PID: $!"
> ```
> Monitor: `tail -f logs/train_*.log`

---

### Resume a checkpoint

```bash
torchrun --nproc_per_node=2 --master_port=29500 scripts/train.py \
    --config configs/experiment/full_motionplex.yaml \
    --resume checkpoints/full_run/motionplex_epoch030.pt
```

---

### Training time summary

| Config | Hardware | Batch size (global) | Time/epoch | Total (120 ep) |
|--------|----------|--------------------:|------------|---------------|
| Reduced (K=4, H=64) | RTX 4050 | 8 | ~40 min | ~80 hrs |
| Full config | Single H100 | 64 | ~7 min | ~14 hrs |
| **Full config DDP** | **2× H100** | **128** | **~4 min** | **~8 hrs** |
| Ablation config | 2× H100 | 128 | ~4 min | ~8 hrs each |

---

## 8. Running Ablations

Each ablation disables exactly one of the four innovations:

```bash
# On 2× H100
torchrun --nproc_per_node=2 --master_port=29501 scripts/train.py \
    --config configs/experiment/ablation_c1.yaml    # No MASB

torchrun --nproc_per_node=2 --master_port=29502 scripts/train.py \
    --config configs/experiment/ablation_c2.yaml    # No PCVAL

torchrun --nproc_per_node=2 --master_port=29503 scripts/train.py \
    --config configs/experiment/ablation_c3.yaml    # No CSPR

torchrun --nproc_per_node=2 --master_port=29504 scripts/train.py \
    --config configs/experiment/ablation_c4.yaml    # No HTP
```

> Note: each ablation run uses a different `--master_port` so they can run concurrently on different machine allocations.

**Estimated time per ablation:** same as full training (~8 hrs on 2× H100).

---

## 9. Evaluation

### Step 9.1 — Evaluate best checkpoint

```bash
python scripts/evaluate.py \
    --config configs/experiment/full_motionplex.yaml \
    --ckpt   checkpoints/full_run/motionplex_best.pt \
    --split  test
```

Sample output:
```
=== Evaluation on test split ===
Task        MPJPE    PA-MPJPE
---------------------------------
MP_P        48.3       38.1
PE          62.2       49.8
MC          52.4       41.2
...
```

| Hardware | H3.6M test set | AMASS test |
|----------|---------------|------------|
| RTX 4050 | **5–8 min** | **30–45 min** |
| 2× H100 | **< 1 min** | **2–3 min** |
| CPU only | ~90 min | ~5 hrs |

### Step 9.2 — Quick val split check

```bash
python scripts/evaluate.py \
    --config configs/base.yaml \
    --ckpt   checkpoints/full_run/motionplex_epoch010.pt \
    --split  val
```

---

## 10. Inference via REST API

### Step 10.1 — Start the server

```bash
MOTIONPLEX_CONFIG=configs/experiment/full_motionplex.yaml \
MOTIONPLEX_CKPT=checkpoints/full_run/motionplex_best.pt \
MOTIONPLEX_DEVICE=cuda \
uvicorn api.server:app --host 0.0.0.0 --port 8000 --workers 1
```

Interactive docs: **http://localhost:8000/docs**

### Step 10.2 — Health check

```bash
curl http://localhost:8000/health
# → {"status":"ok","model_loaded":true,"device":"cuda"}
```

### Step 10.3 — List supported tasks

```bash
curl http://localhost:8000/tasks
# → ["MP_P","MP_S","MC","PE","MR_P","MR_S","TM","MA","NG","MC_J"]
```

### Step 10.4 — 3D pose estimation

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pose_2d": [
      [[320,240],[310,210],[330,210],[300,190],[280,155],[350,155],
       [305,290],[285,340],[320,395],[295,340],[335,390],[255,395],
       [345,395],[310,175],[315,170],[312,142],[285,165],[340,165],
       [270,195],[355,195],[265,225],[360,225],[260,235],[365,235]]
    ],
    "task": "PE"
  }'
```

### Step 10.5 — Text-to-motion

```bash
curl -X POST http://localhost:8000/text2motion \
  -H "Content-Type: application/json" \
  -d '{"text_prompt": "a person waving their right hand", "num_frames": 32}'
```

### Inference latency

| Hardware | Single frame (F=1) | Sequence (F=16) |
|----------|-------------------|----------------|
| RTX 4050 (6 GB) | ~25–40 ms | ~45–70 ms |
| H100 (80 GB) | ~5 ms | ~8 ms |
| CPU (8-core) | ~250 ms | ~1.2 sec |

---

## 11. Visualisation & BVH Export

### Plot a skeleton frame

```python
import sys; sys.path.insert(0, '.')
import torch, matplotlib.pyplot as plt
from src.utils.visualise import plot_skeleton_3d
from src.innovations.pcval import SMPL_EDGES

joints = torch.randn(24, 3).numpy()
plot_skeleton_3d(joints, edges=SMPL_EDGES, title="MotionPlex Output")
plt.show()
```

### Animate a predicted sequence

```python
from src.utils.visualise import animate_motion
from src.innovations.pcval import SMPL_EDGES
import numpy as np

joint_seq = np.random.randn(32, 24, 3)   # replace with real model output
animate_motion(joint_seq, edges=SMPL_EDGES, fps=20, save_path="outputs/motion.gif")
```

**Estimated time:** < 5 sec per animation

### Export to BVH (for Blender / Unity / MotionBuilder)

```python
from src.utils.bvh_exporter import write_bvh
import numpy as np

thetas = np.zeros((60, 72))   # (frames, 72 SMPL params)
write_bvh("outputs/motion.bvh", thetas=thetas, fps=30)
```

**Estimated time:** < 1 sec per file

Import `outputs/motion.bvh` into:
- **Blender**: File → Import → BVH
- **Unity**: Drag into Assets panel, use with Animator
- **MotionBuilder**: File → Import

---

## 12. Unity Integration

### Step 12.1 — Add the C# component

```
Copy:  unity/MotionReceiver.cs
Into:  <YourUnityProject>/Assets/MotionPlex/MotionReceiver.cs
```

### Step 12.2 — Configure in Unity Inspector

| Field | Value |
|-------|-------|
| Server Url | `http://localhost:8000` |
| Task | `PE` (or any HiC task name) |
| Poll Interval Sec | `0.033` (≈ 30 FPS) |
| Auto Stream | ✅ |
| Joint Transforms | 24 transforms in SMPL joint order |

### Step 12.3 — SMPL joint order for rig mapping

```
 0 Pelvis      8 R_Ankle    16 L_Shoulder
 1 L_Hip       9 Spine3     17 R_Shoulder
 2 R_Hip      10 L_Foot     18 L_Elbow
 3 Spine1     11 R_Foot     19 R_Elbow
 4 L_Knee     12 Neck       20 L_Wrist
 5 R_Knee     13 L_Collar   21 R_Wrist
 6 Spine2     14 R_Collar   22 L_Hand
 7 L_Ankle    15 Head       23 R_Hand
```

### Step 12.4 — Start API before Play Mode, then press Play

Unity streams real-time motion at ~30 FPS.

**Streaming latency:**
- RTX 4050 local: ~40–80 ms round-trip
- H100 server → Unity client: ~10–20 ms round-trip

### Step 12.5 — Text-to-motion from a Unity script

```csharp
var receiver = GetComponent<MotionPlex.MotionReceiver>();
receiver.FetchTextToMotion("a person jumping and clapping", numFrames: 32);
```

---

## 13. Running Tests

```bash
pip install pytest
cd /home/archisman/Documents/human_motion_modelling/motionplex

# All tests
pytest tests/ -v

# Specific modules
pytest tests/test_integration.py::TestMotionPlex -v
pytest tests/test_integration.py::TestPCVAL -v
pytest tests/test_integration.py::TestSPS -v

# With coverage
pip install pytest-cov
pytest tests/ --cov=src --cov-report=term-missing
```

| Hardware | ~20 tests | With coverage |
|----------|-----------|--------------|
| RTX 4050 | **2–4 min** | **4–6 min** |
| H100 | **< 1 min** | **1–2 min** |
| CPU only | **4–7 min** | **7–10 min** |

---

## 14. Full Runtime Reference Table

| Step | Script / Command | RTX 4050 (local) | 2× H100 (cloud) |
|------|-----------------|:----------------:|:---------------:|
| Env setup | `pip install` | ~12 min | ~5 min |
| AMASS download (60 GB) | `wget` / browser | ~80 min @ 100 Mbps | ~8 min @ 1 Gbps |
| AMASS preprocessing | `preprocess_datasets.py` | **50 min** | **15 min** |
| H3.6M preprocessing | `preprocess_datasets.py` | **4 min** | **2 min** |
| SPS K=800 | inline script | **2 hrs** | **30 min** |
| CSPR pre-train (50 ep) | inline script | **10 hrs** | **60 min** |
| Physics MLP warm-up | inline script | **30 min** | **8 min** |
| **Full train (120 ep, reduced cfg)** | `python scripts/train.py` | **~80 hrs** | — |
| **Full train (120 ep, full cfg) single GPU** | `python scripts/train.py` | OOM | **~14 hrs** |
| **Full train (120 ep, DDP)** | `torchrun --nproc_per_node=2` | N/A | **~8 hrs ✓** |
| Ablation run (each) | `torchrun --nproc_per_node=2` | N/A | **~8 hrs** |
| Evaluation (H3.6M test) | `scripts/evaluate.py` | **6 min** | **< 1 min** |
| API inference (single frame) | `curl /predict` | **~35 ms** | **~5 ms** |
| BVH export (60 frames) | `write_bvh()` | **< 1 sec** | **< 1 sec** |
| Pytest suite | `pytest tests/ -v` | **3 min** | **< 1 min** |

---

## Quick Reference — All Commands

```bash
# === Environment ===
conda create -n motionplex python=3.10 -y && conda activate motionplex
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt && pip install -e .

# === Preprocess ===
python scripts/preprocess_datasets.py --amass_root /data/amass --out_root data/processed/amass
python scripts/preprocess_datasets.py --h36m_root  /data/h36m  --out_root data/processed/h36m

# === Train (local RTX 4050) ===
python scripts/train.py --config configs/base.yaml \
    model.K_layers=4 model.H=64 data.batch_size=8 training.epochs=30

# === Train (2× H100, DDP) ===
torchrun --nproc_per_node=2 --master_port=29500 scripts/train.py \
    --config configs/experiment/full_motionplex.yaml

# === Evaluate ===
python scripts/evaluate.py \
    --config configs/experiment/full_motionplex.yaml \
    --ckpt checkpoints/full_run/motionplex_best.pt --split test

# === API ===
MOTIONPLEX_CONFIG=configs/experiment/full_motionplex.yaml \
MOTIONPLEX_CKPT=checkpoints/full_run/motionplex_best.pt \
uvicorn api.server:app --host 0.0.0.0 --port 8000

# === Tests ===
pytest tests/ -v
```

---

## HiC Task Reference

| Task | Description |
|------|-------------|
| `MP_P` | Motion prediction (pose) |
| `MP_S` | Motion prediction (smooth) |
| `MC` | Motion completion |
| `PE` | Pose estimation from 2D |
| `MR_P` | Mesh recovery (pose) |
| `MR_S` | Mesh recovery (shape) |
| `TM` | Text-driven motion generation |
| `MA` | Motion assembly |
| `NG` | Noise removal + generation |
| `MC_J` | Joint-masked completion |

---

## Innovation Config Reference

| Innovation | `configs/base.yaml` key | What it does |
|-----------|------------------------|-------------|
| C1 MASB | `innovations.masb.enabled` | Blend top-Kr anchors (default Kr=5) |
| C2 PCVAL | `innovations.pcval.enabled` | Physics loss (vel + acc MLP + bone var) |
| C3 CSPR | `innovations.cspr.enabled` | CLIP-guided anchor retrieval |
| C4 HTP | `innovations.htp.enabled` | Multi-scale ×1/×2/×4 temporal branches |
