from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable

import numpy as np


VIEW_SPECS = {
    "sideXZ": (0, -90),
    "side2XZ": (0, 90),
    "topXY": (90, -90),
    "topYZ": (0, 0),
    "isometric": (28, -55),
    "isometric2": (28, 125),
}


def make_target_positions(initial_positions: np.ndarray, target_z: np.ndarray) -> np.ndarray:
    target_positions = initial_positions.copy()
    for i in range(initial_positions.shape[0]):
        target_positions[i, :, :, 2] = target_z[i]
    return target_positions


def render_views(
    points: np.ndarray,
    output_dir: str | Path,
    prefix: str,
    target_points: np.ndarray | None = None,
    initial_points: np.ndarray | None = None,
    title: str | None = None,
    view_names: Iterable[str] | None = None,
) -> None:
    """Render point-cloud images matching the old project view names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(points, dtype=float).reshape((-1, 3))
    init = None if initial_points is None else np.asarray(initial_points, dtype=float).reshape((-1, 3))
    target = None if target_points is None else np.asarray(target_points, dtype=float).reshape((-1, 3))
    all_pts = [pts]
    if init is not None:
        all_pts.append(init)
    if target is not None:
        all_pts.append(target)
    limits_pts = np.vstack(all_pts)

    selected_views = VIEW_SPECS if view_names is None else {name: VIEW_SPECS[name] for name in view_names}

    for view_name, (elev, azim) in selected_views.items():
        fig = plt.figure(figsize=(6.4, 5.2))
        ax = fig.add_subplot(111, projection="3d")

        if init is not None:
            ax.scatter(init[:, 0], init[:, 1], init[:, 2], color="lightgray", s=12, alpha=0.35, label="initial")

        if target is not None:
            ax.scatter(
                target[:, 0],
                target[:, 1],
                target[:, 2],
                color="crimson",
                s=24,
                alpha=0.72,
                depthshade=True,
                label="desired",
            )

        scatter = ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c=pts[:, 2],
            cmap="viridis",
            s=34,
            depthshade=True,
            label="simulated" if init is not None else "target",
        )

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        if title:
            ax.set_title(title)
        _set_axes_equal(ax, limits_pts)
        ax.legend(loc="upper left")
        fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.08, label="z")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{view_name}.png", dpi=220)
        plt.close(fig)


def _set_axes_equal(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = max(float(np.max(maxs - mins)) / 2.0, 1e-9)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
