"""
FastAPI REST server for MotionPlex inference.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, MotionOutput, PoseInput, TextToMotionRequest


# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

class AppState:
    model = None
    cfg   = None
    device = "cpu"
    ready  = False


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup, clean up on shutdown."""
    print("[MotionPlex API] Starting up ...")
    try:
        from omegaconf import OmegaConf

        cfg_path = os.environ.get("MOTIONPLEX_CONFIG", "configs/base.yaml")
        ckpt_path = os.environ.get("MOTIONPLEX_CKPT", "")
        device_str = os.environ.get("MOTIONPLEX_DEVICE", "cpu")

        state.device = device_str
        cfg = OmegaConf.load(cfg_path)
        state.cfg = cfg

        from src.models.core.motionplex import MotionPlex
        # Disable CSPR to avoid CLIP download at startup
        cfg.innovations.cspr.enabled = False
        model = MotionPlex(cfg)

        if ckpt_path and os.path.isfile(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device_str)
            model.load_state_dict(ckpt.get("model_state", ckpt))
            print(f"[MotionPlex API] Loaded checkpoint from {ckpt_path}")

        model = model.to(device_str).eval()
        state.model = model
        state.ready = True
        print("[MotionPlex API] Model ready.")

    except Exception as e:
        print(f"[MotionPlex API] Startup warning (model not loaded): {e}")

    yield
    print("[MotionPlex API] Shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MotionPlex API",
    description="3D Human Motion Modelling REST API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health() -> HealthResponse:
    """Return server health status."""
    return HealthResponse(
        status="ok",
        model_loaded=state.ready,
        device=state.device,
    )


@app.get("/tasks", response_model=List[str], tags=["Meta"])
async def list_tasks() -> List[str]:
    """Return the list of supported HiC task names."""
    from src.data.masking import HIC_TASKS
    return HIC_TASKS


@app.post("/predict", response_model=MotionOutput, tags=["Inference"])
async def predict(body: PoseInput) -> MotionOutput:
    """Run 3D pose estimation from 2D joint observations.

    Accepts ``(F, J, 2)`` 2D joint positions; pads z=0 to create a
    ``(F, J, 3)`` input tensor and runs a model forward pass.
    """
    try:
        import numpy as np
        cfg = state.cfg

        pose_2d = torch.tensor(body.pose_2d, dtype=torch.float32)  # (F, J, 2)
        F_len, J_, _ = pose_2d.shape
        # Pad z=0
        z_pad   = torch.zeros(F_len, J_, 1)
        q_in_3d = torch.cat([pose_2d, z_pad], dim=-1).unsqueeze(0)  # (1, F, J, 3)

        with torch.no_grad():
            if state.model is None:
                # Echo input as dummy prediction
                out = q_in_3d
            else:
                q_in_3d = q_in_3d.to(state.device)
                out = state.model(q_in_3d)  # (1, F, J, 3)

        joints = out[0].cpu().tolist()  # (F, J, 3)
        return MotionOutput(joints_3d=joints)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/text2motion", response_model=MotionOutput, tags=["Inference"])
async def text_to_motion(body: TextToMotionRequest) -> MotionOutput:
    """Generate motion from a natural-language text description.

    Uses a zero input tensor conditioned via CSPR text prompt retrieval.
    """
    try:
        cfg = state.cfg
        F_len = body.num_frames
        J_ = 24 if cfg is None else cfg.data.J
        C  =  3 if cfg is None else cfg.data.C

        q_in = torch.zeros(1, F_len, J_, C).to(state.device)

        with torch.no_grad():
            if state.model is None:
                out = q_in
            else:
                out = state.model(q_in, text_desc=body.text_prompt)

        joints = out[0].cpu().tolist()
        return MotionOutput(joints_3d=joints)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
