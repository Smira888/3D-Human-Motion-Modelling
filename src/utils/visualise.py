"""
3D visualisation utilities for MotionPlex.

Provides matplotlib-based skeleton plotting, motion animation,
side-by-side multi-sequence comparison, and SMPL mesh rendering.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import matplotlib.animation as animation


def plot_skeleton_3d(
    joints: np.ndarray,
    edges: list,
    title: str = "",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot a single-frame 3D skeleton.

    Args:
        joints: ``(J, 3)`` joint positions.
        edges:  List of ``(parent, child)`` index pairs.
        title:  Plot title.
        ax:     Existing 3D axes (created if None).

    Returns:
        The axes object with the skeleton drawn.
    """
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")

    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c="dodgerblue", s=40, zorder=5)
    for (i, j) in edges:
        ax.plot(
            [joints[i, 0], joints[j, 0]],
            [joints[i, 1], joints[j, 1]],
            [joints[i, 2], joints[j, 2]],
            c="tomato", linewidth=2,
        )

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    return ax


def animate_motion(
    joint_seq: np.ndarray,
    edges: list,
    fps: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Animate a motion sequence as an interactive or saved animation.

    Args:
        joint_seq: ``(F, J, 3)`` joint position sequence.
        edges:     Skeleton edge list.
        fps:       Playback frames per second.
        save_path: Path to save (``'.gif'`` or ``'.mp4'``). If None, show.
    """
    fig = plt.figure(figsize=(6, 6))
    ax  = fig.add_subplot(111, projection="3d")

    # Set axis limits from data range
    xyz_min = joint_seq.min(axis=(0, 1))
    xyz_max = joint_seq.max(axis=(0, 1))
    margin  = 0.2 * (xyz_max - xyz_min).max()

    ax.set_xlim(xyz_min[0] - margin, xyz_max[0] + margin)
    ax.set_ylim(xyz_min[1] - margin, xyz_max[1] + margin)
    ax.set_zlim(xyz_min[2] - margin, xyz_max[2] + margin)

    scatter = ax.scatter([], [], [], c="dodgerblue", s=40)
    lines   = [ax.plot([], [], [], c="tomato", lw=2)[0] for _ in edges]

    def update(f: int):
        pts = joint_seq[f]
        scatter._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        for ln, (i, j) in zip(lines, edges):
            ln.set_data_3d(
                [pts[i, 0], pts[j, 0]],
                [pts[i, 1], pts[j, 1]],
                [pts[i, 2], pts[j, 2]],
            )
        ax.set_title(f"Frame {f}")
        return [scatter] + lines

    ani = animation.FuncAnimation(
        fig, update, frames=joint_seq.shape[0],
        interval=1000 // fps, blit=False,
    )

    if save_path:
        if save_path.endswith(".gif"):
            ani.save(save_path, writer="pillow", fps=fps)
        else:
            ani.save(save_path, fps=fps)
    else:
        plt.show()

    plt.close(fig)


def compare_motions(
    sequences: Dict[str, np.ndarray],
    edges: list,
    fps: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side motion animation panel.

    Args:
        sequences: Dict mapping label → ``(F, J, 3)`` sequence.
        edges:     Skeleton edge list.
        fps:       Playback frames per second.
        save_path: Save path or None for interactive display.
    """
    n = len(sequences)
    fig = plt.figure(figsize=(5 * n, 5))
    axes = [fig.add_subplot(1, n, i + 1, projection="3d") for i in range(n)]

    labels = list(sequences.keys())
    seqs   = [sequences[l] for l in labels]
    F_max  = max(s.shape[0] for s in seqs)

    scatters = []
    all_lines = []
    for ax, seq, label in zip(axes, seqs, labels):
        ax.set_title(label)
        sc = ax.scatter([], [], [], c="dodgerblue", s=30)
        scatters.append(sc)
        lns = [ax.plot([], [], [], c="tomato", lw=1.5)[0] for _ in edges]
        all_lines.append(lns)

    def update(f: int):
        artists = []
        for ax, sc, lns, label, seq in zip(axes, scatters, all_lines, labels, seqs):
            fi = min(f, seq.shape[0] - 1)
            pts = seq[fi]
            sc._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
            for ln, (i, j) in zip(lns, edges):
                ln.set_data_3d(
                    [pts[i, 0], pts[j, 0]],
                    [pts[i, 1], pts[j, 1]],
                    [pts[i, 2], pts[j, 2]],
                )
            artists += [sc] + lns
        return artists

    ani = animation.FuncAnimation(fig, update, frames=F_max, interval=1000 // fps, blit=False)

    if save_path:
        ani.save(save_path, writer="pillow" if save_path.endswith(".gif") else "ffmpeg", fps=fps)
    else:
        plt.show()
    plt.close(fig)


def render_smpl_sequence(
    thetas: np.ndarray,
    betas: np.ndarray,
    smpl_model_path: str,
    save_path: str,
    fps: int = 20,
) -> None:
    """Render SMPL mesh frames and save as GIF (requires Open3D).

    Args:
        thetas:          ``(F, 72)`` axis-angle pose parameters.
        betas:           ``(10,)`` shape parameters.
        smpl_model_path: Path to SMPL model directory.
        save_path:       Output GIF path.
        fps:             Frames per second.
    """
    try:
        import open3d as o3d  # type: ignore
    except ImportError:
        print("[render_smpl_sequence] Open3D not available. Skipping render.")
        return

    try:
        import torch
        from src.data.smpl_utils import load_smpl_model, smpl_forward

        smpl = load_smpl_model(smpl_model_path)
        F_len = thetas.shape[0]
        frames_images = []

        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)

        for f in range(F_len):
            theta_t = torch.from_numpy(thetas[f:f+1]).float()
            beta_t  = torch.from_numpy(betas[None]).float()
            out     = smpl_forward(smpl, theta_t, beta_t)
            verts   = out["vertices"][0].numpy()
            faces   = out["faces"]

            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts)
            mesh.triangles = o3d.utility.Vector3iVector(faces)
            mesh.compute_vertex_normals()

            vis.clear_geometries()
            vis.add_geometry(mesh)
            vis.poll_events()
            vis.update_renderer()
            frame = np.asarray(vis.capture_screen_float_buffer(do_render=True))
            frames_images.append((frame * 255).astype(np.uint8))

        vis.destroy_window()

        import imageio
        imageio.mimsave(save_path, frames_images, fps=fps)
        print(f"[render_smpl_sequence] Saved to {save_path}")

    except Exception as e:
        print(f"[render_smpl_sequence] Error: {e}")
