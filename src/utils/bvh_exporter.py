"""
BVH exporter: converts SMPL axis-angle parameters to BVH motion capture files
for use in Unity and other 3D engines.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# SMPL 24-joint hierarchy with anatomical T-pose offsets (in metres)
# ---------------------------------------------------------------------------

SMPL_HIERARCHY: Dict[str, Tuple[Optional[str], List[float]]] = {
    "Pelvis":          (None,           [0.000,  0.000,  0.000]),
    "L_Hip":           ("Pelvis",       [-0.086, -0.073, -0.000]),
    "R_Hip":           ("Pelvis",       [ 0.086, -0.073, -0.000]),
    "Spine1":          ("Pelvis",       [ 0.000,  0.115,  0.000]),
    "L_Knee":          ("L_Hip",        [-0.000, -0.388,  0.000]),
    "R_Knee":          ("R_Hip",        [ 0.000, -0.388,  0.000]),
    "Spine2":          ("Spine1",       [ 0.000,  0.110,  0.000]),
    "L_Ankle":         ("L_Knee",       [-0.000, -0.382,  0.000]),
    "R_Ankle":         ("R_Knee",       [ 0.000, -0.382,  0.000]),
    "Spine3":          ("Spine2",       [ 0.000,  0.085,  0.000]),
    "L_Foot":          ("L_Ankle",      [-0.000, -0.055,  0.097]),
    "R_Foot":          ("R_Ankle",      [ 0.000, -0.055,  0.097]),
    "Neck":            ("Spine3",       [ 0.000,  0.228,  0.000]),
    "L_Collar":        ("Spine3",       [-0.115,  0.145, -0.000]),
    "R_Collar":        ("Spine3",       [ 0.115,  0.145, -0.000]),
    "Head":            ("Neck",         [ 0.000,  0.109,  0.000]),
    "L_Shoulder":      ("L_Collar",     [-0.097,  0.000,  0.000]),
    "R_Shoulder":      ("R_Collar",     [ 0.097,  0.000,  0.000]),
    "L_Elbow":         ("L_Shoulder",   [-0.270,  0.000,  0.000]),
    "R_Elbow":         ("R_Shoulder",   [ 0.270,  0.000,  0.000]),
    "L_Wrist":         ("L_Elbow",      [-0.253,  0.000,  0.000]),
    "R_Wrist":         ("R_Elbow",      [ 0.253,  0.000,  0.000]),
    "L_Hand":          ("L_Wrist",      [-0.070,  0.000,  0.000]),
    "R_Hand":          ("R_Wrist",      [ 0.070,  0.000,  0.000]),
}

JOINT_ORDER: List[str] = list(SMPL_HIERARCHY.keys())


# ---------------------------------------------------------------------------
# Rotation conversion utilities
# ---------------------------------------------------------------------------

def axis_angle_to_euler_zxy(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle to ZXY Euler angles (degrees).

    Args:
        aa: ``(3,)`` axis-angle vector.

    Returns:
        ``(3,)`` ZXY Euler angles in degrees ``[ez, ex, ey]``.
    """
    from scipy.spatial.transform import Rotation  # type: ignore
    r = Rotation.from_rotvec(aa)
    # scipy uses 'ZXY' = extrinsic Z→X→Y
    euler = r.as_euler("ZXY", degrees=True)  # [z, x, y]
    return euler


def theta_sequence_to_euler(thetas: np.ndarray) -> np.ndarray:
    """Convert a full pose sequence to Euler angles.

    Args:
        thetas: ``(F, 72)`` axis-angle pose sequence.

    Returns:
        ``(F, 24, 3)`` ZXY Euler angles in degrees.
    """
    F, _ = thetas.shape
    eulers = np.zeros((F, 24, 3), dtype=np.float32)
    for f in range(F):
        for j in range(24):
            aa = thetas[f, j * 3: j * 3 + 3]
            eulers[f, j] = axis_angle_to_euler_zxy(aa)
    return eulers


# ---------------------------------------------------------------------------
# BVH writer
# ---------------------------------------------------------------------------

def write_bvh(
    output_path: str,
    thetas: np.ndarray,
    trans: Optional[np.ndarray] = None,
    fps: int = 30,
) -> None:
    """Write a BVH file from SMPL axis-angle parameters.

    Args:
        output_path: Destination ``.bvh`` file path.
        thetas:      ``(F, 72)`` SMPL pose parameters (axis-angle).
        trans:       Optional ``(F, 3)`` root translation in metres.
        fps:         Frame rate for the MOTION section.
    """
    F = thetas.shape[0]
    if trans is None:
        trans = np.zeros((F, 3), dtype=np.float32)

    eulers = theta_sequence_to_euler(thetas)  # (F, 24, 3) degrees ZXY

    def _channel_str(j_name: str, is_root: bool) -> str:
        if is_root:
            return "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
        return "CHANNELS 3 Zrotation Xrotation Yrotation"

    def _write_joint(lines: list, name: str, depth: int) -> None:
        parent, offset = SMPL_HIERARCHY[name]
        indent = "\t" * depth
        is_root = parent is None
        tag = "ROOT" if is_root else "JOINT"
        lines.append(f"{indent}{tag} {name}")
        lines.append(f"{indent}{{")
        lines.append(f"{indent}\tOFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}")
        lines.append(f"{indent}\t{_channel_str(name, is_root)}")

        # Find children
        children = [n for n, (p, _) in SMPL_HIERARCHY.items() if p == name]
        if children:
            for child in children:
                _write_joint(lines, child, depth + 1)
        else:
            lines.append(f"{indent}\tEnd Site")
            lines.append(f"{indent}\t{{")
            lines.append(f"{indent}\t\tOFFSET 0.000000 0.050000 0.000000")
            lines.append(f"{indent}\t}}")
        lines.append(f"{indent}}}")

    # --- HIERARCHY section ---
    hier_lines: list = ["HIERARCHY"]
    _write_joint(hier_lines, "Pelvis", 0)

    # --- MOTION section ---
    motion_lines = ["MOTION", f"Frames: {F}", f"Frame Time: {1.0/fps:.8f}"]

    for f in range(F):
        values: list = []
        # Root: translation (cm for some tools, but we use metres here) + rotation
        tx, ty, tz = trans[f] * 100.0  # convert metres → cm
        rz, rx, ry = eulers[f, 0]      # ZXY
        values += [tx, ty, tz, rz, rx, ry]
        # Remaining 23 joints
        for j in range(1, 24):
            rz_, rx_, ry_ = eulers[f, j]
            values += [rz_, rx_, ry_]

        motion_lines.append(" ".join(f"{v:.6f}" for v in values))

    bvh_content = "\n".join(hier_lines + motion_lines) + "\n"

    with open(output_path, "w") as fh:
        fh.write(bvh_content)

    print(f"[BVH] Written {F} frames to {output_path}")
