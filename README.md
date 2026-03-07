# MotionPlex

MotionPlex is a 3D human motion modelling system built on top of the HiC in-context learning framework. It adds four improvements — multi-anchor blending, physics-based losses, CLIP-guided retrieval, and a hierarchical temporal pyramid — to handle tasks like pose estimation, motion prediction, mesh recovery, and text-driven motion generation.

---

## Setup

```bash
conda create -n motionplex python=3.10 -y
conda activate motionplex

# Install PyTorch (adjust for your CUDA version)
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
pip install -e .
```

---

## Data

You'll need to download the datasets manually since they require registration.

**AMASS** — https://amass.is.tue.mpg.de  
Download any sub-datasets (CMU, TotalCapture, etc.) and extract them into a common folder:
```bash
mkdir -p /data/amass
tar -xjf CMU.tar.bz2 -C /data/amass/
# repeat for other sub-datasets
```

**Human3.6M** — preprocessed annotations from SPIN work fine for most tasks:
```bash
mkdir -p /data/h36m
wget https://github.com/nkolot/SPIN/raw/master/dataset/h36m_train.npz -P /data/h36m/
wget https://github.com/nkolot/SPIN/raw/master/dataset/h36m_valid_protocol2.npz -P /data/h36m/
```

**SMPL body model** — https://smpl.is.tue.mpg.de  
Place the `.pkl` files in `/data/smpl_models/`.

Once downloaded, update `configs/base.yaml`:
```yaml
paths:
  data_root: /data/
```

---

## Preprocessing

Convert raw files into the format the dataloaders expect:

```bash
# AMASS
python scripts/preprocess_datasets.py \
    --amass_root /data/amass \
    --out_root   data/processed/amass \
    --fps 30

# Human3.6M
python scripts/preprocess_datasets.py \
    --h36m_root /data/h36m \
    --out_root  data/processed/h36m
```

---

## Training

**Single GPU:**
```bash
python scripts/train.py --config configs/experiment/full_motionplex.yaml
```

**Two GPUs (e.g. 2× H100):**
```bash
torchrun --nproc_per_node=2 scripts/train.py \
    --config configs/experiment/full_motionplex.yaml
```

**Resume from a checkpoint:**
```bash
torchrun --nproc_per_node=2 scripts/train.py \
    --config configs/experiment/full_motionplex.yaml \
    --resume checkpoints/motionplex_epoch030.pt
```

You can override any config value on the command line:
```bash
python scripts/train.py --config configs/base.yaml training.epochs=50 model.K_layers=4
```

**Ablations** (one per innovation):
```bash
python scripts/train.py --config configs/experiment/ablation_c1.yaml  # no MASB
python scripts/train.py --config configs/experiment/ablation_c2.yaml  # no PCVAL
python scripts/train.py --config configs/experiment/ablation_c3.yaml  # no CSPR
python scripts/train.py --config configs/experiment/ablation_c4.yaml  # no HTP
```

---

## Evaluation

```bash
python scripts/evaluate.py \
    --config configs/experiment/full_motionplex.yaml \
    --ckpt   checkpoints/motionplex_best.pt \
    --split  test
```

This prints a per-task MPJPE / PA-MPJPE table. Use `--split val` for a quick check during training.

---

## Inference API

Start the server:
```bash
MOTIONPLEX_CONFIG=configs/experiment/full_motionplex.yaml \
MOTIONPLEX_CKPT=checkpoints/motionplex_best.pt \
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Interactive docs are at `http://localhost:8000/docs`.

**Pose estimation from 2D keypoints:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pose_2d": [[[320,240], ...]], "task": "PE"}'
```

**Text-to-motion:**
```bash
curl -X POST http://localhost:8000/text2motion \
  -H "Content-Type: application/json" \
  -d '{"text_prompt": "a person waving their hand", "num_frames": 32}'
```

---

## Exporting to BVH

To use predicted motion in Blender, Unity, or MotionBuilder, export to BVH:

```python
from src.utils.bvh_exporter import write_bvh
import numpy as np

thetas = np.zeros((60, 72))  # (frames, SMPL pose params)
write_bvh("outputs/motion.bvh", thetas=thetas, fps=30)
```

---

## Unity

Copy `unity/MotionReceiver.cs` into your Unity project. Attach it to your character, assign the 24 SMPL joint transforms in the Inspector, point `Server Url` at your running API, and enable `Auto Stream`.

SMPL joint order (0–23): Pelvis, L_Hip, R_Hip, Spine1, L_Knee, R_Knee, Spine2, L_Ankle, R_Ankle, Spine3, L_Foot, R_Foot, Neck, L_Collar, R_Collar, Head, L_Shoulder, R_Shoulder, L_Elbow, R_Elbow, L_Wrist, R_Wrist, L_Hand, R_Hand.

---

## Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Supported Tasks

| Task | Description |
|------|-------------|
| `MP_P` | Motion prediction (pose) |
| `MP_S` | Motion prediction (smooth) |
| `MC` | Motion completion |
| `PE` | Pose estimation |
| `MR_P` | Mesh recovery (pose) |
| `MR_S` | Mesh recovery (shape) |
| `TM` | Text-driven motion generation |
| `MA` | Motion assembly |
| `NG` | Noise removal / generation |
| `MC_J` | Joint-masked completion |

---

## Project Structure

```
motionplex/
├── configs/                  # Training configs
├── src/
│   ├── data/                 # Dataset loaders + preprocessing
│   ├── models/core/          # XFusionNet + MotionPlex
│   ├── models/hmr/           # Human Mesh Recovery
│   ├── innovations/          # MASB, PCVAL, CSPR, HTP
│   ├── sampling/             # SPS anchor selection
│   ├── training/             # Trainer, losses, scheduler
│   └── utils/                # Metrics, visualisation, BVH export
├── scripts/                  # train.py, evaluate.py, preprocess_datasets.py
├── api/                      # FastAPI server
├── unity/                    # Unity C# bridge
└── tests/                    # Integration tests
```
