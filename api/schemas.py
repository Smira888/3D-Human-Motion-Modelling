"""
Pydantic v2 request/response schemas for the MotionPlex API.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class PoseInput(BaseModel):
    """Input for single-pose or multi-frame estimation."""
    pose_2d: List[List[List[float]]] = Field(
        ..., description="(F, J, 2) 2D joint positions"
    )
    task: str = Field(default="PE", description="HiC task name")
    text_label: str = Field(default="", description="Optional text description")


class MotionOutput(BaseModel):
    """3D motion prediction output."""
    joints_3d: List[List[List[float]]] = Field(
        ..., description="(F, J, 3) predicted 3D joint positions"
    )
    confidence: Optional[List[float]] = Field(
        default=None, description="Per-frame confidence scores"
    )


class TextToMotionRequest(BaseModel):
    """Request to generate motion from a text description."""
    text_prompt: str = Field(..., description="Natural language motion description")
    num_frames:  int = Field(default=16, description="Number of frames to generate")


class HealthResponse(BaseModel):
    """Server health check response."""
    status: str
    model_loaded: bool
    device: str
